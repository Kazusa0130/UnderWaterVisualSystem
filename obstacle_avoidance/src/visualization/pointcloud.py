"""Camera-intrinsic 3D point cloud backprojection and Z-buffered visualization with 3D waypoints."""

from __future__ import annotations

from dataclasses import dataclass
from math import degrees, isfinite
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

from algorithms.waypoint_planner import WaypointPlan
from visualization.depth_report import (
    _FAR_COLOR_INDEX,
    _NEAR_COLOR_INDEX,
)


_BG_COLOR = (16, 19, 24)
_HEADER_BG = (22, 26, 32)
_FLOOR_LINE_COLOR = (46, 52, 62)
_FLOOR_AXIS_COLOR = (68, 78, 92)
_FRUSTUM_COLOR = (175, 200, 225)
_TRAJ_COLOR = (95, 255, 165)
_TRAJ_OUTLINE = (16, 40, 28)
_WP_FILL = (90, 245, 255)
_WP0_FILL = (220, 90, 255)
_WP_BORDER = (255, 255, 255)
_DROP_STEM_COLOR = (120, 210, 175)
_OBSTACLE_COLOR_BGR = (30, 110, 255)
_GLASS_COLOR_BGR = (220, 85, 215)
_ZBUF_SENTINEL = (1 << 61)


@dataclass(frozen=True)
class PointCloudViewConfig:
    """Parameters controlling depth-to-pointcloud backprojection and 3D perspective rendering."""

    device: str = "cuda:0"
    panel_width: int = 640
    panel_height: int = 480
    stride: int = 1
    min_depth_m: float = 0.20
    max_depth_m: float = 4.50
    color_mode: str = "rgb"
    camera_pos_m: tuple[float, float, float] = (0.0, -1.95, -2.05)
    look_at_m: tuple[float, float, float] = (0.0, 0.05, 1.75)
    virtual_focal_px: float = 440.0
    floor_y_m: float = 0.55
    splat_near_z_m: float = 3.20
    show_frustum: bool = True
    show_floor_reference: bool = True
    show_colorbar: bool = False
    only_semantic_targets: bool = True
    highlight_obstacles: bool = True
    highlight_glass: bool = True
    obstacle_color_bgr: tuple[int, int, int] = _OBSTACLE_COLOR_BGR
    glass_color_bgr: tuple[int, int, int] = _GLASS_COLOR_BGR
    obstacle_blend_alpha: float = 0.65
    glass_blend_alpha: float = 0.72

    def __post_init__(self) -> None:
        if self.panel_width < 160 or self.panel_height < 120:
            raise ValueError("panel_width must be >= 160 and panel_height >= 120")
        if self.stride < 1:
            raise ValueError("stride must be >= 1")
        if (
            not isfinite(self.min_depth_m)
            or not isfinite(self.max_depth_m)
            or self.min_depth_m <= 0
            or self.max_depth_m <= self.min_depth_m
        ):
            raise ValueError("Invalid depth bounds for point cloud visualization")
        if self.color_mode not in ("depth", "depth_shaded", "rgb"):
            raise ValueError(
                f"color_mode must be 'depth', 'depth_shaded', or 'rgb', got {self.color_mode!r}"
            )
        if not isfinite(self.virtual_focal_px) or self.virtual_focal_px <= 0:
            raise ValueError("virtual_focal_px must be positive")
        if len(self.camera_pos_m) != 3 or len(self.look_at_m) != 3:
            raise ValueError("camera_pos_m and look_at_m must be 3-element tuples")
        if len(self.obstacle_color_bgr) != 3 or any(not (0 <= int(c) <= 255) for c in self.obstacle_color_bgr):
            raise ValueError("obstacle_color_bgr must be a 3-tuple of integers in [0, 255]")
        if len(self.glass_color_bgr) != 3 or any(not (0 <= int(c) <= 255) for c in self.glass_color_bgr):
            raise ValueError("glass_color_bgr must be a 3-tuple of integers in [0, 255]")
        if not isfinite(self.obstacle_blend_alpha) or not (0.0 <= self.obstacle_blend_alpha <= 1.0):
            raise ValueError("obstacle_blend_alpha must be within [0.0, 1.0]")
        if not isfinite(self.glass_blend_alpha) or not (0.0 <= self.glass_blend_alpha <= 1.0):
            raise ValueError("glass_blend_alpha must be within [0.0, 1.0]")


@dataclass(frozen=True, eq=False)
class PointCloudData:
    """3D camera-frame point cloud backprojected from a rectified depth map."""

    points_xyz: np.ndarray
    colors_bgr: np.ndarray
    depth_m: np.ndarray
    point_count: int
    valid_ratio: float
    obstacle_point_count: int = 0
    obstacle_mask: np.ndarray | None = None
    glass_point_count: int = 0
    glass_mask: np.ndarray | None = None


@dataclass(frozen=True)
class PointCloudRenderStats:
    """Per-frame statistics from 3D point cloud backprojection and rendering."""

    point_count: int
    valid_ratio: float
    min_z_m: float | None
    median_z_m: float | None
    max_z_m: float | None
    render_ms: float
    device: str
    obstacle_point_count: int = 0
    glass_point_count: int = 0


def _build_turbo_lut_bgr() -> np.ndarray:
    indices = np.arange(256, dtype=np.uint8).reshape(256, 1)
    return cv2.applyColorMap(indices, cv2.COLORMAP_TURBO).reshape(256, 3)


_TURBO_LUT_BGR = _build_turbo_lut_bgr()


def _depth_to_bgr(
    depth_values: np.ndarray,
    *,
    min_depth_m: float,
    max_depth_m: float,
    left_bgr_samples: np.ndarray | None = None,
    color_mode: str = "depth_shaded",
) -> np.ndarray:
    if depth_values.size == 0:
        return np.empty((0, 3), dtype=np.uint8)
    if color_mode == "rgb" and left_bgr_samples is not None:
        return left_bgr_samples.astype(np.uint8, copy=False)
    span = max(max_depth_m - min_depth_m, 1e-6)
    frac = np.clip((depth_values - min_depth_m) / span, 0.0, 1.0)
    lut_idx = np.rint(
        _NEAR_COLOR_INDEX - (_NEAR_COLOR_INDEX - _FAR_COLOR_INDEX) * frac
    ).astype(np.int32)
    lut_idx = np.clip(lut_idx, 0, 255)
    colors = _TURBO_LUT_BGR[lut_idx]
    if color_mode == "depth_shaded" and left_bgr_samples is not None:
        luma = (
            0.114 * left_bgr_samples[:, 0].astype(np.float32)
            + 0.587 * left_bgr_samples[:, 1].astype(np.float32)
            + 0.299 * left_bgr_samples[:, 2].astype(np.float32)
        ) / 255.0
        shade = (0.72 + 0.28 * np.clip(luma, 0.0, 1.0))[:, None]
        colors = np.clip(np.rint(colors.astype(np.float32) * shade), 0, 255).astype(np.uint8)
    return colors


def _apply_obstacle_tint_np(
    colors_bgr: np.ndarray,
    obstacle_flags: np.ndarray | None,
    *,
    obstacle_color_bgr: tuple[int, int, int],
    alpha: float,
) -> np.ndarray:
    if obstacle_flags is None or alpha <= 0.0 or not np.any(obstacle_flags):
        return colors_bgr
    tinted = colors_bgr.copy()
    tint = np.array(obstacle_color_bgr, dtype=np.float32)
    blended = tinted[obstacle_flags].astype(np.float32) * (1.0 - float(alpha)) + tint * float(alpha)
    tinted[obstacle_flags] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
    return tinted


def backproject_depth_to_pointcloud(
    depth_m: np.ndarray,
    valid_mask: np.ndarray | None,
    *,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    left_bgr: np.ndarray | None = None,
    min_depth_m: float = 0.20,
    max_depth_m: float = 4.50,
    stride: int = 1,
    color_mode: str = "rgb",
    obstacle_mask: np.ndarray | None = None,
    glass_mask: np.ndarray | None = None,
    only_semantic_targets: bool = True,
    highlight_obstacles: bool = True,
    highlight_glass: bool = True,
    obstacle_color_bgr: tuple[int, int, int] = _OBSTACLE_COLOR_BGR,
    glass_color_bgr: tuple[int, int, int] = _GLASS_COLOR_BGR,
    obstacle_blend_alpha: float = 0.65,
    glass_blend_alpha: float = 0.72,
) -> PointCloudData:
    """Backproject a rectified depth map to a 3D camera-frame point cloud using camera intrinsics."""
    depth = np.asarray(depth_m, dtype=np.float32)
    if depth.ndim != 2:
        raise ValueError("Expected a 2D depth map")
    height, width = depth.shape
    if valid_mask is None:
        mask = np.ones((height, width), dtype=bool)
    else:
        mask = np.asarray(valid_mask, dtype=bool)
        if mask.shape != depth.shape:
            raise ValueError("valid_mask shape must match depth_m shape")
    obs_full: np.ndarray | None = None
    if obstacle_mask is not None:
        obs_full = np.asarray(obstacle_mask, dtype=bool)
        if obs_full.shape != depth.shape:
            raise ValueError("obstacle_mask shape must match depth_m shape")
    glass_full: np.ndarray | None = None
    if glass_mask is not None:
        glass_full = np.asarray(glass_mask, dtype=bool)
        if glass_full.shape != depth.shape:
            raise ValueError("glass_mask shape must match depth_m shape")

    sampled_depth = depth[::stride, ::stride]
    sampled_valid = (
        mask[::stride, ::stride]
        & np.isfinite(sampled_depth)
        & (sampled_depth >= float(min_depth_m))
        & (sampled_depth <= float(max_depth_m))
    )
    if only_semantic_targets and (obs_full is not None or glass_full is not None):
        target_mask = np.zeros_like(sampled_valid, dtype=bool)
        if obs_full is not None:
            target_mask |= obs_full[::stride, ::stride]
        if glass_full is not None:
            target_mask |= glass_full[::stride, ::stride]
        sampled_valid = sampled_valid & target_mask

    total_sampled = int(sampled_depth.size)
    rows_idx, cols_idx = np.nonzero(sampled_valid)
    if rows_idx.size == 0:
        return PointCloudData(
            points_xyz=np.empty((0, 3), dtype=np.float32),
            colors_bgr=np.empty((0, 3), dtype=np.uint8),
            depth_m=np.empty((0,), dtype=np.float32),
            point_count=0,
            valid_ratio=0.0,
            obstacle_point_count=0,
            obstacle_mask=np.empty((0,), dtype=bool) if obs_full is not None else None,
            glass_point_count=0,
            glass_mask=np.empty((0,), dtype=bool) if glass_full is not None else None,
        )
    pixel_u = (cols_idx * stride).astype(np.float32)
    pixel_v = (rows_idx * stride).astype(np.float32)
    coord_z = sampled_depth[rows_idx, cols_idx].astype(np.float32)
    coord_x = (pixel_u - float(cx)) * coord_z / float(fx)
    coord_y = (pixel_v - float(cy)) * coord_z / float(fy)
    points_xyz = np.stack((coord_x, coord_y, coord_z), axis=-1).astype(np.float32)

    left_samples = None
    if left_bgr is not None and left_bgr.shape[:2] == (height, width):
        left_samples = left_bgr[rows_idx * stride, cols_idx * stride]
    colors_bgr = _depth_to_bgr(
        coord_z,
        min_depth_m=min_depth_m,
        max_depth_m=max_depth_m,
        left_bgr_samples=left_samples,
        color_mode=color_mode,
    )
    obs_flags: np.ndarray | None = None
    obstacle_point_count = 0
    if obs_full is not None:
        obs_flags = obs_full[rows_idx * stride, cols_idx * stride]
        obstacle_point_count = int(np.count_nonzero(obs_flags))
        if highlight_obstacles and obstacle_point_count > 0:
            colors_bgr = _apply_obstacle_tint_np(
                colors_bgr,
                obs_flags,
                obstacle_color_bgr=obstacle_color_bgr,
                alpha=obstacle_blend_alpha,
            )
    glass_flags: np.ndarray | None = None
    glass_point_count = 0
    if glass_full is not None:
        glass_flags = glass_full[rows_idx * stride, cols_idx * stride]
        if obs_flags is not None:
            glass_flags = glass_flags & ~obs_flags
        glass_point_count = int(np.count_nonzero(glass_flags))
        if highlight_glass and glass_point_count > 0:
            colors_bgr = _apply_obstacle_tint_np(
                colors_bgr,
                glass_flags,
                obstacle_color_bgr=glass_color_bgr,
                alpha=glass_blend_alpha,
            )
    return PointCloudData(
        points_xyz=points_xyz,
        colors_bgr=colors_bgr,
        depth_m=coord_z,
        point_count=int(points_xyz.shape[0]),
        valid_ratio=float(points_xyz.shape[0] / max(total_sampled, 1)),
        obstacle_point_count=obstacle_point_count,
        obstacle_mask=obs_flags,
        glass_point_count=glass_point_count,
        glass_mask=glass_flags,
    )


def save_pointcloud_ply(path: Path, cloud: PointCloudData) -> None:
    """Save a backprojected 3D point cloud to standard binary little-endian PLY format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = int(cloud.points_xyz.shape[0])
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {count}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    dtype = np.dtype(
        [
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ]
    )
    vertices = np.empty(count, dtype=dtype)
    if count > 0:
        vertices["x"] = cloud.points_xyz[:, 0]
        vertices["y"] = cloud.points_xyz[:, 1]
        vertices["z"] = cloud.points_xyz[:, 2]
        vertices["red"] = cloud.colors_bgr[:, 2]
        vertices["green"] = cloud.colors_bgr[:, 1]
        vertices["blue"] = cloud.colors_bgr[:, 0]
    with path.open("wb") as stream:
        stream.write(header)
        if count > 0:
            stream.write(vertices.tobytes())


def _build_virtual_camera_basis(
    cam_pos: np.ndarray, look_at: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return (R_virt, cam_pos) mapping camera-frame points to virtual observer coordinates."""
    forward = look_at - cam_pos
    norm_f = float(np.linalg.norm(forward))
    if norm_f < 1e-6:
        raise ValueError("camera_pos_m and look_at_m must be distinct points")
    forward = forward / norm_f
    # Robot camera frame has +Y down, so world up is (0, -1, 0).
    world_up = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    norm_r = float(np.linalg.norm(right))
    if norm_r < 1e-6:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        right = right / norm_r
    down = np.cross(forward, right)
    down = down / max(float(np.linalg.norm(down)), 1e-6)
    rotation = np.stack((right, down, forward), axis=0).astype(np.float32)
    return rotation, cam_pos.astype(np.float32)


class PointCloudVisualizer:
    """GPU/CPU Z-buffered 3D point cloud renderer from depth maps + camera intrinsics."""

    def __init__(self, config: PointCloudViewConfig | None = None) -> None:
        self.config = config or PointCloudViewConfig()
        use_cuda = (
            torch is not None
            and str(self.config.device).startswith("cuda")
            and torch.cuda.is_available()
        )
        self.device_str = self.config.device if use_cuda else "cpu"
        self._use_cuda = use_cuda

        cam_pos = np.asarray(self.config.camera_pos_m, dtype=np.float64)
        look_at = np.asarray(self.config.look_at_m, dtype=np.float64)
        self._rot_np, self._cam_pos_np = _build_virtual_camera_basis(cam_pos, look_at)

        self._header_h = 34
        self._footer_h = 56
        self._show_colorbar_effective = bool(
            self.config.show_colorbar and self.config.color_mode != "rgb"
        )
        self._cbar_w = 54 if self._show_colorbar_effective else 10
        self._vp_x0 = 8
        self._vp_y0 = self._header_h
        self._vp_w = max(64, self.config.panel_width - self._vp_x0 - self._cbar_w - 6)
        self._vp_h = max(64, self.config.panel_height - self._header_h - self._footer_h)
        self._vfx = float(self.config.virtual_focal_px) * (self._vp_h / 390.0)
        self._vfy = self._vfx
        self._vcx = self._vp_w * 0.50
        self._vcy = self._vp_h * 0.50

        self._cached_shape: tuple[int, int] | None = None
        self._grid_u_t = None
        self._grid_v_t = None
        self._rot_t = None
        self._cam_pos_t = None
        self._lut_t = None
        self._obs_color_t = None
        self._glass_color_t = None
        self._zbuf_t = None
        if self._use_cuda:
            dev = torch.device(self.device_str)
            self._rot_t = torch.as_tensor(self._rot_np, dtype=torch.float32, device=dev)
            self._cam_pos_t = torch.as_tensor(self._cam_pos_np, dtype=torch.float32, device=dev)
            self._lut_t = torch.as_tensor(_TURBO_LUT_BGR, dtype=torch.uint8, device=dev)
            self._obs_color_t = torch.tensor(
                self.config.obstacle_color_bgr, dtype=torch.float32, device=dev
            )
            self._glass_color_t = torch.tensor(
                self.config.glass_color_bgr, dtype=torch.float32, device=dev
            )
            self._zbuf_t = torch.empty(self._vp_h * self._vp_w, dtype=torch.int64, device=dev)

    def _project_world_points(self, points_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project camera-frame 3D points into viewport-local pixel coordinates."""
        pts = np.asarray(points_xyz, dtype=np.float32)
        if pts.ndim == 1:
            pts = pts.reshape(1, 3)
        rel = pts - self._cam_pos_np[None, :]
        cam = rel @ self._rot_np.T
        z = cam[:, 2]
        valid = np.isfinite(cam).all(axis=1) & (z > 0.12)
        safe_z = np.where(valid, z, 1.0)
        u = self._vfx * (cam[:, 0] / safe_z) + self._vcx
        v = self._vfy * (cam[:, 1] / safe_z) + self._vcy
        return u, v, valid

    def _draw_line_3d(
        self,
        canvas: np.ndarray,
        p0: tuple[float, float, float],
        p1: tuple[float, float, float],
        color: tuple[int, int, int],
        thickness: int = 1,
    ) -> None:
        u, v, valid = self._project_world_points(np.array([p0, p1], dtype=np.float32))
        if not (valid[0] and valid[1]):
            return
        pt0 = (int(round(float(u[0]))), int(round(float(v[0]))))
        pt1 = (int(round(float(u[1]))), int(round(float(v[1]))))
        cv2.line(canvas, pt0, pt1, color, thickness, cv2.LINE_AA)

    def _draw_floor_reference(self, vp_canvas: np.ndarray) -> None:
        if not self.config.show_floor_reference:
            return
        y_floor = float(self.config.floor_y_m)
        z_max = min(5.0, max(4.0, float(self.config.max_depth_m)))
        x_half = 2.5
        for gx in np.arange(-2.0, 2.01, 1.0):
            color = _FLOOR_AXIS_COLOR if abs(gx) < 1e-6 else _FLOOR_LINE_COLOR
            self._draw_line_3d(vp_canvas, (float(gx), y_floor, 0.0), (float(gx), y_floor, z_max), color, 1)
        for gz in np.arange(0.0, z_max + 0.01, 1.0):
            color = _FLOOR_AXIS_COLOR if gz == 0.0 else _FLOOR_LINE_COLOR
            self._draw_line_3d(vp_canvas, (-x_half, y_floor, float(gz)), (x_half, y_floor, float(gz)), color, 1)
            if gz >= 1.0:
                for label_x in (-2.05, -1.55, -1.05):
                    u, v, valid = self._project_world_points(
                        np.array([[label_x, y_floor, float(gz)]], dtype=np.float32)
                    )
                    if valid[0]:
                        tx, ty = int(round(float(u[0]))), int(round(float(v[0])))
                        if 6 <= tx < self._vp_w - 28 and 14 <= ty < self._vp_h - 6:
                            cv2.putText(
                                vp_canvas,
                                f"{gz:.0f}m",
                                (tx, ty - 2),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.36,
                                (145, 158, 174),
                                1,
                                cv2.LINE_AA,
                            )
                            break

    def _draw_camera_frustum(
        self,
        canvas: np.ndarray,
        *,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        image_w: int,
        image_h: int,
    ) -> None:
        if not self.config.show_frustum:
            return
        z_f = 0.48
        corners_uv = [(0.0, 0.0), (image_w - 1.0, 0.0), (image_w - 1.0, image_h - 1.0), (0.0, image_h - 1.0)]
        corners_3d = [
            ((u - cx) * z_f / fx, (v - cy) * z_f / fy, z_f)
            for u, v in corners_uv
        ]
        origin = (0.0, 0.0, 0.0)
        for corner in corners_3d:
            self._draw_line_3d(canvas, origin, corner, _FRUSTUM_COLOR, 1)
        for idx in range(4):
            self._draw_line_3d(canvas, corners_3d[idx], corners_3d[(idx + 1) % 4], _FRUSTUM_COLOR, 1)
        # Camera XYZ axis triad (X right=red, Y down=green, Z forward=blue).
        axis_len = 0.24
        self._draw_line_3d(canvas, origin, (axis_len, 0.0, 0.0), (70, 80, 245), 2)
        self._draw_line_3d(canvas, origin, (0.0, axis_len, 0.0), (80, 235, 110), 2)
        self._draw_line_3d(canvas, origin, (0.0, 0.0, axis_len), (245, 160, 60), 2)
        u0, v0, ok0 = self._project_world_points(np.array([[0.0, 0.0, 0.0]], dtype=np.float32))
        if ok0[0]:
            px, py = int(round(float(u0[0]))), int(round(float(v0[0])))
            cv2.circle(canvas, (px, py), 4, (255, 255, 255), -1, cv2.LINE_AA)

    def _draw_waypoints_3d(self, vp_canvas: np.ndarray, waypoint_plan: WaypointPlan | None) -> None:
        if waypoint_plan is None or waypoint_plan.heading_rad is None or not waypoint_plan.waypoints:
            return
        y_floor = float(self.config.floor_y_m)
        clip_x1 = 0
        clip_y1 = 0
        clip_x2 = self._vp_w
        clip_y2 = self._vp_h

        # Draw 3D trajectory curve.
        traj_xyz = waypoint_plan.trajectory_xyz
        if traj_xyz is not None and traj_xyz.shape[0] >= 2:
            tu, tv, tok = self._project_world_points(traj_xyz)
            if np.count_nonzero(tok) >= 2:
                pts = np.column_stack((tu[tok], tv[tok]))
                pts_i = np.rint(pts).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(vp_canvas, [pts_i], False, _TRAJ_OUTLINE, 6, cv2.LINE_AA)
                cv2.polylines(vp_canvas, [pts_i], False, _TRAJ_COLOR, 2, cv2.LINE_AA)
                tail = tuple(int(v) for v in pts_i[-2, 0])
                tip = tuple(int(v) for v in pts_i[-1, 0])
                if tail != tip:
                    cv2.arrowedLine(vp_canvas, tail, tip, _TRAJ_OUTLINE, 6, cv2.LINE_AA, tipLength=0.45)
                    cv2.arrowedLine(vp_canvas, tail, tip, _TRAJ_COLOR, 2, cv2.LINE_AA, tipLength=0.45)

        # Draw heading vector from robot plane origin to WP0.
        wp0 = waypoint_plan.waypoints[0]
        u_vec, v_vec, ok_vec = self._project_world_points(
            np.array([[0.0, wp0.y_m, 0.0], [wp0.x_m, wp0.y_m, wp0.z_m]], dtype=np.float32)
        )
        if ok_vec[0] and ok_vec[1]:
            p_start = (int(round(float(u_vec[0]))), int(round(float(v_vec[0]))))
            p_end = (int(round(float(u_vec[1]))), int(round(float(v_vec[1]))))
            cv2.arrowedLine(vp_canvas, p_start, p_end, _TRAJ_OUTLINE, 5, cv2.LINE_AA, tipLength=0.28)
            cv2.arrowedLine(vp_canvas, p_start, p_end, _WP0_FILL, 2, cv2.LINE_AA, tipLength=0.28)

        # Draw each 3D waypoint with vertical drop-stem to floor reference plane.
        num_wp = len(waypoint_plan.waypoints)
        for idx, wp in enumerate(waypoint_plan.waypoints):
            pts_pair = np.array(
                [[wp.x_m, wp.y_m, wp.z_m], [wp.x_m, y_floor, wp.z_m]], dtype=np.float32
            )
            wu, wv, wok = self._project_world_points(pts_pair)
            if not wok[0]:
                continue
            px = int(round(float(wu[0])))
            py = int(round(float(wv[0])))
            if not (clip_x1 <= px < clip_x2 and clip_y1 <= py < clip_y2):
                continue
            if wok[1]:
                fx_px = int(round(float(wu[1])))
                fy_px = int(round(float(wv[1])))
                if clip_x1 <= fx_px < clip_x2 and clip_y1 <= fy_px < clip_y2:
                    cv2.line(vp_canvas, (px, py), (fx_px, fy_px), _DROP_STEM_COLOR, 1, cv2.LINE_AA)
                    cv2.circle(vp_canvas, (fx_px, fy_px), 2, _DROP_STEM_COLOR, -1, cv2.LINE_AA)

            is_first = idx == 0
            is_goal = idx == num_wp - 1
            radius = 6 if is_first else (5 if is_goal else 4)
            fill = _WP0_FILL if is_first else _WP_FILL
            if is_goal:
                cv2.circle(vp_canvas, (px, py), radius + 4, _TRAJ_OUTLINE, 2, cv2.LINE_AA)
                cv2.circle(vp_canvas, (px, py), radius + 3, _TRAJ_COLOR, 2, cv2.LINE_AA)
            if is_first:
                cv2.circle(vp_canvas, (px, py), radius + 3, _WP0_FILL, 1, cv2.LINE_AA)
            cv2.circle(vp_canvas, (px, py), radius + 1, _TRAJ_OUTLINE, -1, cv2.LINE_AA)
            cv2.circle(vp_canvas, (px, py), radius, fill, -1, cv2.LINE_AA)
            cv2.circle(vp_canvas, (px, py), radius, _WP_BORDER, 1, cv2.LINE_AA)

            if is_first:
                tx = min(max(px + 9, clip_x1 + 4), clip_x2 - 42)
                ty = min(max(py + 4, clip_y1 + 14), clip_y2 - 6)
                cv2.putText(vp_canvas, "WP0", (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.42, _TRAJ_OUTLINE, 3, cv2.LINE_AA)
                cv2.putText(vp_canvas, "WP0", (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 210, 255), 1, cv2.LINE_AA)
            elif is_goal:
                label = f"{wp.z_m:.1f}m"
                tx = min(max(px + 9, clip_x1 + 4), clip_x2 - 48)
                ty = min(max(py + 4, clip_y1 + 14), clip_y2 - 6)
                cv2.putText(vp_canvas, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.42, _TRAJ_OUTLINE, 3, cv2.LINE_AA)
                cv2.putText(vp_canvas, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.42, _WP_BORDER, 1, cv2.LINE_AA)

    def _draw_colorbar(self, canvas: np.ndarray) -> None:
        if not self._show_colorbar_effective:
            return
        bar_x = self._vp_x0 + self._vp_w + 10
        bar_w = 12
        bar_y0 = self._vp_y0 + 26
        bar_h = max(40, self._vp_h - 52)
        indices = np.linspace(_NEAR_COLOR_INDEX, _FAR_COLOR_INDEX, bar_h, dtype=np.uint8)
        strip = cv2.applyColorMap(indices.reshape(bar_h, 1), cv2.COLORMAP_TURBO)
        canvas[bar_y0 : bar_y0 + bar_h, bar_x : bar_x + bar_w] = np.repeat(strip, bar_w, axis=1)
        cv2.rectangle(canvas, (bar_x, bar_y0), (bar_x + bar_w - 1, bar_y0 + bar_h - 1), (105, 115, 128), 1)

        cv2.putText(canvas, "Depth", (bar_x - 4, bar_y0 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (205, 212, 220), 1, cv2.LINE_AA)
        ticks = [
            (0.0, f"{self.config.min_depth_m:.1f}m"),
            (0.5, f"{0.5 * (self.config.min_depth_m + self.config.max_depth_m):.1f}m"),
            (1.0, f"{self.config.max_depth_m:.1f}m"),
        ]
        for frac, text in ticks:
            ty = int(round(bar_y0 + frac * (bar_h - 1))) + 4
            cv2.putText(canvas, text, (bar_x + bar_w + 4, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (190, 198, 210), 1, cv2.LINE_AA)

    def _rasterize_cuda(
        self,
        depth_m: np.ndarray,
        valid_mask: np.ndarray,
        *,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        left_bgr: np.ndarray | None,
        obstacle_mask: np.ndarray | None = None,
        glass_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, int, int, int, float, float | None, float | None, float | None]:
        dev = torch.device(self.device_str)
        height, width = depth_m.shape
        stride = self.config.stride
        sampled_h = (height + stride - 1) // stride
        sampled_w = (width + stride - 1) // stride
        if self._cached_shape != (height, width):
            cols = torch.arange(0, width, stride, dtype=torch.float32, device=dev)
            rows = torch.arange(0, height, stride, dtype=torch.float32, device=dev)
            grid_v, grid_u = torch.meshgrid(rows, cols, indexing="ij")
            self._grid_u_t = grid_u.reshape(-1)
            self._grid_v_t = grid_v.reshape(-1)
            self._cached_shape = (height, width)

        depth_t = torch.as_tensor(
            np.ascontiguousarray(depth_m[::stride, ::stride], dtype=np.float32),
            dtype=torch.float32,
            device=dev,
        ).reshape(-1)
        valid_t = torch.as_tensor(
            np.ascontiguousarray(valid_mask[::stride, ::stride], dtype=np.bool_),
            dtype=torch.bool,
            device=dev,
        ).reshape(-1)
        obs_t = None
        if obstacle_mask is not None:
            obs_arr = np.asarray(obstacle_mask, dtype=bool)
            if obs_arr.shape != (height, width):
                raise ValueError("obstacle_mask shape must match depth_m shape")
            obs_t = torch.as_tensor(
                np.ascontiguousarray(obs_arr[::stride, ::stride], dtype=np.bool_),
                dtype=torch.bool,
                device=dev,
            ).reshape(-1)
        glass_t = None
        if glass_mask is not None:
            glass_arr = np.asarray(glass_mask, dtype=bool)
            if glass_arr.shape != (height, width):
                raise ValueError("glass_mask shape must match depth_m shape")
            glass_t = torch.as_tensor(
                np.ascontiguousarray(glass_arr[::stride, ::stride], dtype=np.bool_),
                dtype=torch.bool,
                device=dev,
            ).reshape(-1)

        min_d = float(self.config.min_depth_m)
        max_d = float(self.config.max_depth_m)
        keep = valid_t & torch.isfinite(depth_t) & (depth_t >= min_d) & (depth_t <= max_d)
        if self.config.only_semantic_targets and (obs_t is not None or glass_t is not None):
            target_t = torch.zeros_like(keep, dtype=torch.bool)
            if obs_t is not None:
                target_t = target_t | obs_t
            if glass_t is not None:
                target_t = target_t | glass_t
            keep = keep & target_t

        point_count = int(keep.sum().item())
        valid_ratio = float(point_count / max(sampled_h * sampled_w, 1))
        if point_count == 0:
            return (
                np.zeros((self._vp_h, self._vp_w, 3), dtype=np.uint8),
                np.zeros((self._vp_h, self._vp_w), dtype=bool),
                0,
                0,
                0,
                0.0,
                None,
                None,
                None,
            )

        z = depth_t[keep]
        u_img = self._grid_u_t[keep]
        v_img = self._grid_v_t[keep]
        x = (u_img - float(cx)) * z / float(fx)
        y = (v_img - float(cy)) * z / float(fy)

        z_sub = z[::32] if point_count > 1024 else z
        z_stats = torch.stack((z.min(), z_sub.median(), z.max())).cpu().numpy()
        min_z_m, median_z_m, max_z_m = float(z_stats[0]), float(z_stats[1]), float(z_stats[2])

        pts = torch.stack((x, y, z), dim=1)
        rel = pts - self._cam_pos_t.unsqueeze(0)
        cam = rel @ self._rot_t.transpose(0, 1)
        z_v = cam[:, 2]
        safe_zv = torch.where(z_v > 0.15, z_v, torch.ones_like(z_v))
        px_all = torch.round(self._vfx * (cam[:, 0] / safe_zv) + self._vcx).to(torch.int64)
        py_all = torch.round(self._vfy * (cam[:, 1] / safe_zv) + self._vcy).to(torch.int64)
        in_vp = (z_v > 0.15) & (px_all >= 0) & (px_all < self._vp_w) & (py_all >= 0) & (py_all < self._vp_h)

        px = px_all[in_vp]
        py = py_all[in_vp]
        z_v = z_v[in_vp]
        z_kept = z[in_vp]

        obstacle_point_count = 0
        obs_kept = None
        obs_in_vp = None
        if obs_t is not None:
            obs_kept = obs_t[keep]
            obstacle_point_count = int(obs_kept.sum().item())
            obs_in_vp = obs_kept[in_vp]

        glass_point_count = 0
        glass_in_vp = None
        if glass_t is not None:
            glass_kept = glass_t[keep]
            if obs_kept is not None:
                glass_kept = glass_kept & ~obs_kept
            glass_point_count = int(glass_kept.sum().item())
            glass_in_vp = glass_kept[in_vp]

        color_mode = self.config.color_mode
        left_rgb_samples = None
        if left_bgr is not None and left_bgr.shape[:2] == (height, width) and color_mode in ("depth_shaded", "rgb"):
            left_t = torch.as_tensor(
                np.ascontiguousarray(left_bgr[::stride, ::stride], dtype=np.uint8),
                dtype=torch.uint8,
                device=dev,
            ).reshape(-1, 3)
            left_rgb_samples = left_t[keep][in_vp]

        if color_mode == "rgb" and left_rgb_samples is not None:
            colors = left_rgb_samples.clone()
        else:
            span = max(max_d - min_d, 1e-6)
            frac = ((z_kept - min_d) / span).clamp(0.0, 1.0)
            lut_idx = torch.round(
                float(_NEAR_COLOR_INDEX) - float(_NEAR_COLOR_INDEX - _FAR_COLOR_INDEX) * frac
            ).to(torch.int64).clamp(0, 255)
            colors = self._lut_t[lut_idx]
            if color_mode == "depth_shaded" and left_rgb_samples is not None:
                lf = left_rgb_samples.to(torch.float32)
                luma = (0.114 * lf[:, 0] + 0.587 * lf[:, 1] + 0.299 * lf[:, 2]) * (1.0 / 255.0)
                shade = (0.72 + 0.28 * luma.clamp(0.0, 1.0)).unsqueeze(1)
                colors = torch.round(colors.to(torch.float32) * shade).clamp(0, 255).to(torch.uint8)

        alpha = float(self.config.obstacle_blend_alpha)
        if self.config.highlight_obstacles and obs_in_vp is not None and alpha > 0.0 and bool(obs_in_vp.any().item()):
            obs_colors = colors[obs_in_vp].to(torch.float32)
            blended = obs_colors * (1.0 - alpha) + self._obs_color_t.unsqueeze(0) * alpha
            colors[obs_in_vp] = torch.round(blended).clamp(0, 255).to(torch.uint8)

        glass_alpha = float(self.config.glass_blend_alpha)
        if self.config.highlight_glass and glass_in_vp is not None and glass_alpha > 0.0 and bool(glass_in_vp.any().item()):
            glass_colors = colors[glass_in_vp].to(torch.float32)
            blended_g = glass_colors * (1.0 - glass_alpha) + self._glass_color_t.unsqueeze(0) * glass_alpha
            colors[glass_in_vp] = torch.round(blended_g).clamp(0, 255).to(torch.uint8)

        z_key = torch.round(z_v * 10000.0).clamp(0, (1 << 36) - 2).to(torch.int64)
        bgr24 = (
            (colors[:, 0].to(torch.int64) << 16)
            | (colors[:, 1].to(torch.int64) << 8)
            | colors[:, 2].to(torch.int64)
        )
        packed = (z_key << 24) | bgr24

        self._zbuf_t.fill_(_ZBUF_SENTINEL)
        base_idx = py * self._vp_w + px
        self._zbuf_t.scatter_reduce_(0, base_idx, packed, reduce="amin", include_self=True)

        # 2x2 splatting for closer points and semantic obstacle/glass points so surfaces look solid.
        near_mask = z_v < float(self.config.splat_near_z_m)
        if self.config.highlight_obstacles and obs_in_vp is not None:
            near_mask = near_mask | obs_in_vp
        if self.config.highlight_glass and glass_in_vp is not None:
            near_mask = near_mask | glass_in_vp
        npx = px[near_mask]
        npy = py[near_mask]
        npack = ((z_key[near_mask] + 1) << 24) | bgr24[near_mask]
        for dx, dy in ((1, 0), (0, 1), (1, 1)):
            sx = (npx + dx).clamp(max=self._vp_w - 1)
            sy = (npy + dy).clamp(max=self._vp_h - 1)
            sidx = sy * self._vp_w + sx
            self._zbuf_t.scatter_reduce_(0, sidx, npack, reduce="amin", include_self=True)

        hit_t = self._zbuf_t < _ZBUF_SENTINEL
        b_ch = ((self._zbuf_t >> 16) & 0xFF).to(torch.uint8)
        g_ch = ((self._zbuf_t >> 8) & 0xFF).to(torch.uint8)
        r_ch = (self._zbuf_t & 0xFF).to(torch.uint8)
        img_t = torch.stack((b_ch, g_ch, r_ch), dim=1).reshape(self._vp_h, self._vp_w, 3)
        return (
            img_t.cpu().numpy(),
            hit_t.reshape(self._vp_h, self._vp_w).cpu().numpy(),
            point_count,
            obstacle_point_count,
            glass_point_count,
            valid_ratio,
            min_z_m,
            median_z_m,
            max_z_m,
        )

    def _rasterize_cpu(
        self,
        depth_m: np.ndarray,
        valid_mask: np.ndarray,
        *,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        left_bgr: np.ndarray | None,
        obstacle_mask: np.ndarray | None = None,
        glass_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, int, int, int, float, float | None, float | None, float | None]:
        cloud = backproject_depth_to_pointcloud(
            depth_m,
            valid_mask,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            left_bgr=left_bgr,
            min_depth_m=self.config.min_depth_m,
            max_depth_m=self.config.max_depth_m,
            stride=self.config.stride,
            color_mode=self.config.color_mode,
            obstacle_mask=obstacle_mask,
            glass_mask=glass_mask,
            only_semantic_targets=self.config.only_semantic_targets,
            highlight_obstacles=self.config.highlight_obstacles,
            highlight_glass=self.config.highlight_glass,
            obstacle_color_bgr=self.config.obstacle_color_bgr,
            glass_color_bgr=self.config.glass_color_bgr,
            obstacle_blend_alpha=self.config.obstacle_blend_alpha,
            glass_blend_alpha=self.config.glass_blend_alpha,
        )
        if cloud.point_count == 0:
            return (
                np.zeros((self._vp_h, self._vp_w, 3), dtype=np.uint8),
                np.zeros((self._vp_h, self._vp_w), dtype=bool),
                0,
                0,
                0,
                0.0,
                None,
                None,
                None,
            )
        min_z_m = float(np.min(cloud.depth_m))
        median_z_m = float(np.median(cloud.depth_m))
        max_z_m = float(np.max(cloud.depth_m))

        rel = cloud.points_xyz - self._cam_pos_np[None, :]
        cam = rel @ self._rot_np.T
        z_v = cam[:, 2]
        in_front = z_v > 0.15
        if not np.any(in_front):
            return (
                np.zeros((self._vp_h, self._vp_w, 3), dtype=np.uint8),
                np.zeros((self._vp_h, self._vp_w), dtype=bool),
                cloud.point_count,
                cloud.obstacle_point_count,
                cloud.glass_point_count,
                cloud.valid_ratio,
                min_z_m,
                median_z_m,
                max_z_m,
            )
        cam = cam[in_front]
        colors = cloud.colors_bgr[in_front]
        obs_front = cloud.obstacle_mask[in_front] if cloud.obstacle_mask is not None else None
        glass_front = cloud.glass_mask[in_front] if cloud.glass_mask is not None else None
        z_v = cam[:, 2]
        px = np.rint(self._vfx * (cam[:, 0] / z_v) + self._vcx).astype(np.int64)
        py = np.rint(self._vfy * (cam[:, 1] / z_v) + self._vcy).astype(np.int64)
        in_vp = (px >= 0) & (px < self._vp_w) & (py >= 0) & (py < self._vp_h)
        if not np.any(in_vp):
            return (
                np.zeros((self._vp_h, self._vp_w, 3), dtype=np.uint8),
                np.zeros((self._vp_h, self._vp_w), dtype=bool),
                cloud.point_count,
                cloud.obstacle_point_count,
                cloud.glass_point_count,
                cloud.valid_ratio,
                min_z_m,
                median_z_m,
                max_z_m,
            )
        px = px[in_vp]
        py = py[in_vp]
        z_v = z_v[in_vp]
        colors = colors[in_vp]
        obs_in_vp = obs_front[in_vp] if obs_front is not None else None
        glass_in_vp = glass_front[in_vp] if glass_front is not None else None

        z_key = np.clip(np.rint(z_v * 10000.0), 0, (1 << 36) - 2).astype(np.int64)
        bgr24 = (
            (colors[:, 0].astype(np.int64) << 16)
            | (colors[:, 1].astype(np.int64) << 8)
            | colors[:, 2].astype(np.int64)
        )
        packed = (z_key << 24) | bgr24

        zbuf = np.full(self._vp_h * self._vp_w, _ZBUF_SENTINEL, dtype=np.int64)
        np.minimum.at(zbuf, py * self._vp_w + px, packed)

        near_mask = z_v < float(self.config.splat_near_z_m)
        if self.config.highlight_obstacles and obs_in_vp is not None:
            near_mask = near_mask | obs_in_vp
        if self.config.highlight_glass and glass_in_vp is not None:
            near_mask = near_mask | glass_in_vp
        if np.any(near_mask):
            npx = px[near_mask]
            npy = py[near_mask]
            npack = ((z_key[near_mask] + 1) << 24) | bgr24[near_mask]
            for dx, dy in ((1, 0), (0, 1), (1, 1)):
                sx = npx + dx
                sy = npy + dy
                ok = (sx < self._vp_w) & (sy < self._vp_h)
                if np.any(ok):
                    np.minimum.at(zbuf, sy[ok] * self._vp_w + sx[ok], npack[ok])

        hit = (zbuf < _ZBUF_SENTINEL).reshape(self._vp_h, self._vp_w)
        img = np.zeros((self._vp_h, self._vp_w, 3), dtype=np.uint8)
        img[..., 0] = ((zbuf >> 16) & 0xFF).astype(np.uint8).reshape(self._vp_h, self._vp_w)
        img[..., 1] = ((zbuf >> 8) & 0xFF).astype(np.uint8).reshape(self._vp_h, self._vp_w)
        img[..., 2] = (zbuf & 0xFF).astype(np.uint8).reshape(self._vp_h, self._vp_w)
        return (
            img,
            hit,
            cloud.point_count,
            cloud.obstacle_point_count,
            cloud.glass_point_count,
            cloud.valid_ratio,
            min_z_m,
            median_z_m,
            max_z_m,
        )

    def render(
        self,
        depth_m: np.ndarray,
        valid_mask: np.ndarray | None,
        *,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        left_bgr: np.ndarray | None = None,
        obstacle_mask: np.ndarray | None = None,
        glass_mask: np.ndarray | None = None,
        waypoint_plan: WaypointPlan | None = None,
        frame_id: int | None = None,
    ) -> tuple[np.ndarray, PointCloudRenderStats]:
        """Backproject target/depth points with camera intrinsics and render 3D cloud + waypoints."""
        t0 = perf_counter()
        depth = np.asarray(depth_m, dtype=np.float32)
        height, width = depth.shape
        mask = np.ones((height, width), dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
        is_blank_rgb = left_bgr is not None and int(left_bgr.max()) == 0
        if is_blank_rgb:
            mask = np.zeros((height, width), dtype=bool)

        target_only_active = bool(
            self.config.only_semantic_targets
            and (obstacle_mask is not None or glass_mask is not None)
        )

        if self._use_cuda:
            vp_img, vp_hit, pt_count, obs_count, glass_count, valid_ratio, min_z, med_z, max_z = self._rasterize_cuda(
                depth,
                mask,
                fx=fx,
                fy=fy,
                cx=cx,
                cy=cy,
                left_bgr=left_bgr,
                obstacle_mask=obstacle_mask,
                glass_mask=glass_mask,
            )
        else:
            vp_img, vp_hit, pt_count, obs_count, glass_count, valid_ratio, min_z, med_z, max_z = self._rasterize_cpu(
                depth,
                mask,
                fx=fx,
                fy=fy,
                cx=cx,
                cy=cy,
                left_bgr=left_bgr,
                obstacle_mask=obstacle_mask,
                glass_mask=glass_mask,
            )

        canvas = np.full((self.config.panel_height, self.config.panel_width, 3), _BG_COLOR, dtype=np.uint8)
        canvas[: self._header_h, :] = _HEADER_BG
        canvas[self.config.panel_height - self._footer_h :, :] = _HEADER_BG

        # Render all 3D scene elements strictly inside the clipped viewport sub-image.
        vp_roi = np.full((self._vp_h, self._vp_w, 3), _BG_COLOR, dtype=np.uint8)
        self._draw_floor_reference(vp_roi)
        vp_roi[vp_hit] = vp_img[vp_hit]
        self._draw_camera_frustum(
            vp_roi, fx=fx, fy=fy, cx=cx, cy=cy, image_w=width, image_h=height
        )
        self._draw_waypoints_3d(vp_roi, waypoint_plan)
        canvas[
            self._vp_y0 : self._vp_y0 + self._vp_h,
            self._vp_x0 : self._vp_x0 + self._vp_w,
        ] = vp_roi
        cv2.rectangle(
            canvas,
            (self._vp_x0, self._vp_y0),
            (self._vp_x0 + self._vp_w - 1, self._vp_y0 + self._vp_h - 1),
            (54, 62, 72),
            1,
        )
        self._draw_colorbar(canvas)

        if pt_count == 0:
            empty_msg = (
                "NO OBSTACLE / GLASS POINTS"
                if (target_only_active and not is_blank_rgb)
                else "NO VALID DEPTH POINTS"
            )
            (ew, _), _ = cv2.getTextSize(empty_msg, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
            cv2.putText(
                canvas,
                empty_msg,
                (self._vp_x0 + max(8, (self._vp_w - ew) // 2), self._vp_y0 + self._vp_h // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (155, 165, 180),
                1,
                cv2.LINE_AA,
            )

        render_ms = (perf_counter() - t0) * 1000.0

        # Header HUD.
        if target_only_active:
            base_title = "3D OBSTACLE & GLASS CLOUD"
        else:
            base_title = "3D RGB-D POINT CLOUD" if self.config.color_mode == "rgb" else "3D DEPTH POINT CLOUD"
        title = base_title if frame_id is None else f"{base_title} | F{frame_id:04d}"
        cv2.putText(canvas, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 240, 246), 1, cv2.LINE_AA)
        if waypoint_plan is not None and waypoint_plan.heading_rad is not None:
            h_deg = degrees(waypoint_plan.heading_rad)
            if abs(h_deg) < 0.05:
                h_deg = 0.0
            h_text = f"Heading: {h_deg:+.1f} deg"
            h_color = (110, 255, 180)
        else:
            h_text = "Heading: N/A"
            h_color = (160, 165, 245)
        (tw, _), _ = cv2.getTextSize(h_text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        cv2.putText(
            canvas,
            h_text,
            (self.config.panel_width - tw - 12, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            h_color,
            1,
            cv2.LINE_AA,
        )

        # Footer HUD: camera intrinsics, point cloud count, depth stats, legend.
        fy_y1 = self.config.panel_height - self._footer_h + 18
        fy_y2 = self.config.panel_height - 14
        z_str = f"Z:{min_z:.2f}-{max_z:.2f}m" if min_z is not None and max_z is not None else "Z:N/A"
        if self.config.highlight_obstacles or self.config.highlight_glass:
            info_line = (
                f"K:{fx:.0f}/{fy:.0f} | Pts:{pt_count:,} | "
                f"Obs:{obs_count:,} | Glass:{glass_count:,} | {z_str} | {render_ms:.1f}ms"
            )
        else:
            info_line = (
                f"K: fx={fx:.1f} fy={fy:.1f} cx={cx:.1f} cy={cy:.1f} | "
                f"Pts:{pt_count:,} ({valid_ratio * 100.0:.0f}%) | {z_str} | {render_ms:.1f}ms"
            )
        cv2.putText(canvas, info_line, (10, fy_y1), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (205, 214, 224), 1, cv2.LINE_AA)

        # Legend row.
        lx = 10
        legend_items: list[tuple[tuple[int, int, int], str]] = []
        if self.config.highlight_obstacles:
            legend_items.append((self.config.obstacle_color_bgr, "Obs"))
        if self.config.highlight_glass:
            legend_items.append((self.config.glass_color_bgr, "Glass"))
        legend_items.extend(
            [
                (_TRAJ_COLOR, "Path"),
                (_WP0_FILL, "WP0"),
                (_WP_FILL, "WP"),
                (_FRUSTUM_COLOR, "Cam"),
            ]
        )
        for color, label in legend_items:
            cv2.rectangle(canvas, (lx, fy_y2 - 8), (lx + 9, fy_y2 + 1), color, -1)
            cv2.rectangle(canvas, (lx, fy_y2 - 8), (lx + 9, fy_y2 + 1), (220, 226, 232), 1)
            cv2.putText(canvas, label, (lx + 13, fy_y2), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (212, 218, 226), 1, cv2.LINE_AA)
            (lw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)
            lx += lw + 19

        if waypoint_plan is not None and waypoint_plan.heading_rad is not None:
            reach_text = f"Reach:{waypoint_plan.free_reach_m:.2f}m | Clear:{waypoint_plan.min_clearance_m:+.2f}m | {waypoint_plan.mode}"
            (rw, _), _ = cv2.getTextSize(reach_text, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)
            cv2.putText(
                canvas,
                reach_text,
                (max(lx + 6, self.config.panel_width - rw - 10), fy_y2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (180, 225, 200),
                1,
                cv2.LINE_AA,
            )

        stats = PointCloudRenderStats(
            point_count=pt_count,
            valid_ratio=valid_ratio,
            min_z_m=min_z,
            median_z_m=med_z,
            max_z_m=max_z,
            render_ms=render_ms,
            device=self.device_str,
            obstacle_point_count=obs_count,
            glass_point_count=glass_count,
        )
        return canvas, stats


def render_pointcloud_depth(
    depth_m: np.ndarray,
    valid_mask: np.ndarray | None,
    *,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    left_bgr: np.ndarray | None = None,
    obstacle_mask: np.ndarray | None = None,
    glass_mask: np.ndarray | None = None,
    waypoint_plan: WaypointPlan | None = None,
    frame_id: int | None = None,
    config: PointCloudViewConfig | None = None,
    visualizer: PointCloudVisualizer | None = None,
) -> tuple[np.ndarray, PointCloudRenderStats]:
    """Convenience wrapper to render the 3D backprojected depth point cloud panel."""
    renderer = visualizer or PointCloudVisualizer(config)
    return renderer.render(
        depth_m,
        valid_mask,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        left_bgr=left_bgr,
        obstacle_mask=obstacle_mask,
        glass_mask=glass_mask,
        waypoint_plan=waypoint_plan,
        frame_id=frame_id,
    )


def render_rgb_and_pointcloud(
    rgb_waypoint_panel: np.ndarray,
    pointcloud_panel: np.ndarray,
) -> np.ndarray:
    """Compose side-by-side rectified left RGB+waypoints and 3D backprojected depth point cloud."""
    rgb_h = rgb_waypoint_panel.shape[0]
    if pointcloud_panel.shape[0] != rgb_h:
        new_w = max(64, int(round(pointcloud_panel.shape[1] * (rgb_h / pointcloud_panel.shape[0]))))
        pointcloud_panel = cv2.resize(pointcloud_panel, (new_w, rgb_h), interpolation=cv2.INTER_AREA)
    divider = np.full((rgb_h, 4, 3), (52, 58, 66), dtype=np.uint8)
    return np.hstack((rgb_waypoint_panel, divider, pointcloud_panel))
