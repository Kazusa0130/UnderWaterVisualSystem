"""Stereo frame splitting, rectification geometry, and signed-disparity view shifting."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import cv2
import numpy as np
import yaml


ImageMaps = tuple[np.ndarray, np.ndarray]


@dataclass(frozen=True, eq=False)
class StereoGeometry:
    image_size: tuple[int, int]
    fx: float
    cx: float
    tx_m: float
    disparity_offset_px: float
    description: str
    verified: bool = False
    swap_views: bool = False
    left_maps: ImageMaps | None = None
    right_maps: ImageMaps | None = None
    fy: float | None = None
    cy: float | None = None

    def __post_init__(self) -> None:
        if not isfinite(self.fx) or self.fx <= 0 or not isfinite(self.cx):
            raise ValueError("Expected a positive focal length and a finite principal point")
        if not isfinite(self.tx_m) or self.tx_m == 0 or not isfinite(self.disparity_offset_px):
            raise ValueError("Expected a finite nonzero signed baseline and finite disparity offset")
        resolved_fy = self.fx if self.fy is None else float(self.fy)
        resolved_cy = (self.image_size[1] - 1) / 2.0 if self.cy is None else float(self.cy)
        if not isfinite(resolved_fy) or resolved_fy <= 0 or not isfinite(resolved_cy):
            raise ValueError("Expected a positive vertical focal length and finite vertical principal point")
        object.__setattr__(self, "fy", resolved_fy)
        object.__setattr__(self, "cy", resolved_cy)

    def project_points(self, points_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project 3D camera-frame points (X right, Y down, Z forward) onto rectified pixels."""
        points = np.asarray(points_xyz, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("Expected an N x 3 array of 3D camera-frame points")
        depth_z = points[:, 2]
        in_front = np.isfinite(points).all(axis=1) & (depth_z > 1e-6)
        safe_z = np.where(in_front, depth_z, 1.0)
        pixel_u = np.where(in_front, self.fx * (points[:, 0] / safe_z) + self.cx, np.nan)
        pixel_v = np.where(in_front, self.fy * (points[:, 1] / safe_z) + self.cy, np.nan)
        return pixel_u, pixel_v, in_front

    def backproject_depth(
        self,
        depth_m: np.ndarray,
        valid_mask: np.ndarray | None = None,
        *,
        min_depth_m: float = 0.20,
        max_depth_m: float = 5.0,
        stride: int = 1,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Backproject a rectified depth map into 3D camera-frame points (X right, Y down, Z forward)."""
        depth = np.asarray(depth_m, dtype=np.float32)
        if depth.ndim != 2:
            raise ValueError("Expected a 2D depth map")
        if stride < 1:
            raise ValueError("stride must be >= 1")
        if not isfinite(min_depth_m) or not isfinite(max_depth_m) or min_depth_m <= 0 or max_depth_m <= min_depth_m:
            raise ValueError("Invalid depth range for backprojection")
        height, width = depth.shape
        if valid_mask is None:
            mask = np.ones((height, width), dtype=bool)
        else:
            mask = np.asarray(valid_mask, dtype=bool)
            if mask.shape != depth.shape:
                raise ValueError("valid_mask shape must match depth_m shape")
        sampled_depth = depth[::stride, ::stride]
        sampled_valid = (
            mask[::stride, ::stride]
            & np.isfinite(sampled_depth)
            & (sampled_depth >= float(min_depth_m))
            & (sampled_depth <= float(max_depth_m))
        )
        rows_idx, cols_idx = np.nonzero(sampled_valid)
        if rows_idx.size == 0:
            return (
                np.empty((0, 3), dtype=np.float32),
                np.empty((0,), dtype=np.int32),
                np.empty((0,), dtype=np.int32),
            )
        pixel_u = (cols_idx * stride).astype(np.float32)
        pixel_v = (rows_idx * stride).astype(np.float32)
        coord_z = sampled_depth[rows_idx, cols_idx].astype(np.float32)
        coord_x = (pixel_u - float(self.cx)) * coord_z / float(self.fx)
        coord_y = (pixel_v - float(self.cy)) * coord_z / float(self.fy)
        points_xyz = np.stack((coord_x, coord_y, coord_z), axis=-1).astype(np.float32)
        return points_xyz, (cols_idx * stride).astype(np.int32), (rows_idx * stride).astype(np.int32)


def split_stereo_frame(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split a side-by-side uint8 BGR image into equal left and right views."""
    if (
        frame.ndim != 3
        or frame.shape[2] != 3
        or frame.dtype != np.uint8
        or frame.size == 0
        or frame.shape[1] % 2
    ):
        raise ValueError("Expected a nonempty H x 2W x 3 uint8 BGR frame")
    midpoint = frame.shape[1] // 2
    return frame[:, :midpoint], frame[:, midpoint:]


def shift_right_view_for_signed_disparity(right: np.ndarray, shift_px: int) -> np.ndarray:
    """Shift the right view left by shift_px so negative disparities become non-negative."""
    if shift_px == 0:
        return right
    width = right.shape[1]
    if abs(shift_px) >= width:
        raise ValueError(
            f"shift_px magnitude ({shift_px}) must be smaller than image width ({width})"
        )
    if shift_px > 0:
        return cv2.copyMakeBorder(
            right[:, shift_px:], 0, 0, 0, shift_px, cv2.BORDER_REPLICATE
        )
    pad = -shift_px
    return cv2.copyMakeBorder(
        right[:, :width - pad], 0, 0, pad, 0, cv2.BORDER_REPLICATE
    )


def _matrix(parent: Mapping, name: str, shape: tuple[int, int]) -> np.ndarray:
    entry = parent[name]
    values = np.asarray(entry["data"], dtype=np.float64)
    if (entry["rows"], entry["cols"]) != shape or values.size != shape[0] * shape[1]:
        raise ValueError(f"Invalid dimensions for calibration matrix {name}")
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite values in calibration matrix {name}")
    return values.reshape(shape)


def _intrinsics(camera: Mapping) -> tuple[np.ndarray, np.ndarray]:
    if camera.get("distortion_model") != "plumb_bob":
        raise ValueError("Calibration requires the plumb_bob distortion model")
    intrinsic = _matrix(camera, "CameraMatrix", (3, 3))
    if intrinsic[0, 0] <= 0 or intrinsic[1, 1] <= 0:
        raise ValueError("Camera focal lengths must be positive")
    return intrinsic, _matrix(camera, "distortion_coefficients", (1, 5))


def _geometry_from_calibration(
    settings: Mapping, image_size: tuple[int, int], base_dir: Path
) -> StereoGeometry:
    if tuple(settings["image_size"]) != image_size:
        raise ValueError("Stereo view dimensions do not match the calibration image_size")
    calibration_path = base_dir / settings["path"]
    calibration = yaml.safe_load(calibration_path.read_text(encoding="utf-8").replace("\t", " "))
    left_intrinsic, left_distortion = _intrinsics(calibration["Left"])
    right_intrinsic, right_distortion = _intrinsics(calibration["Right"])
    rotation = _matrix(calibration, "RotationMatrix", (3, 3))
    convention = settings["rotation_convention"]
    if convention == "matlab":
        rotation = rotation.T
    elif convention != "opencv":
        raise ValueError("rotation_convention must be opencv or matlab")
    if (
        not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-3)
        or not np.isclose(np.linalg.det(rotation), 1, atol=1e-3)
    ):
        raise ValueError("Calibration rotation is not a proper rotation matrix")
    translation = _matrix(calibration, "TranslationVector", (3, 1))
    unit = settings["translation_unit"]
    if unit not in {"mm", "m"}:
        raise ValueError("translation_unit must be m or mm")
    translation *= 0.001 if unit == "mm" else 1.0
    if np.linalg.norm(translation) == 0:
        raise ValueError("Stereo calibration baseline is zero")

    rect_left, rect_right, proj_left, proj_right, _, _, _ = cv2.stereoRectify(
        left_intrinsic,
        left_distortion,
        right_intrinsic,
        right_distortion,
        image_size,
        rotation,
        translation,
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=0,
    )
    if abs(proj_right[1, 3]) > abs(proj_right[0, 3]):
        raise ValueError("Horizontal rectified stereo geometry is required")
    left_maps = cv2.initUndistortRectifyMap(
        left_intrinsic, left_distortion, rect_left, proj_left, image_size, cv2.CV_32FC1,
    )
    right_maps = cv2.initUndistortRectifyMap(
        right_intrinsic, right_distortion, rect_right, proj_right, image_size, cv2.CV_32FC1,
    )
    return StereoGeometry(
        image_size,
        float(proj_left[0, 0]),
        float(proj_left[0, 2]),
        float(proj_right[0, 3] / proj_right[0, 0]),
        float(proj_left[0, 2] - proj_right[0, 2]),
        f"calibration:{calibration_path.name}",
        verified=settings.get("verified", False) is True,
        swap_views=settings.get("swap_views", False),
        left_maps=left_maps,
        right_maps=right_maps,
        fy=float(proj_left[1, 1]),
        cy=float(proj_left[1, 2]),
    )


def build_stereo_geometry(
    settings: Mapping, image_size: tuple[int, int], *, base_dir: Path = Path(".")
) -> StereoGeometry:
    """Load calibration, declared rectified geometry, or empirical replay geometry."""
    mode = settings["mode"]
    if mode == "calibration":
        return _geometry_from_calibration(settings, image_size, base_dir)
    if mode not in {"rectified", "replay_approximate"}:
        raise ValueError(f"Unsupported geometry mode: {mode!r}")
    if tuple(settings.get("image_size", image_size)) != image_size:
        raise ValueError("Stereo view dimensions do not match the configured image_size")

    right_maps = None
    if mode == "replay_approximate":
        affine = np.asarray(settings["right_affine"], dtype=np.float64)
        if affine.shape != (2, 3) or not np.isfinite(affine).all():
            raise ValueError("right_affine must be a finite 2x3 matrix")
        if abs(np.linalg.det(affine[:, :2])) < 1e-12:
            raise ValueError("right_affine must be invertible")
        inverse = cv2.invertAffineTransform(affine)
        width, height = image_size
        rows, columns = np.indices((height, width), dtype=np.float32)
        right_maps = tuple(
            (coeff_x * columns + coeff_y * rows + shift).astype(np.float32)
            for coeff_x, coeff_y, shift in inverse
        )
    return StereoGeometry(
        image_size,
        float(settings["fx"]),
        float(settings["cx"]),
        float(settings["tx_m"]),
        float(settings.get("disparity_offset_px", 0)),
        mode,
        verified=mode == "rectified" and settings.get("verified", False) is True,
        swap_views=settings.get("swap_views", False),
        right_maps=right_maps,
        fy=float(settings.get("fy", settings["fx"])),
        cy=float(settings.get("cy", (image_size[1] - 1) / 2.0)),
    )
