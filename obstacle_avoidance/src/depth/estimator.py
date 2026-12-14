"""Stereo depth projection, estimator orchestration, and matcher factory."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib import import_module

import cv2
import numpy as np

from depth.geometry import ImageMaps, StereoGeometry


DisparityMatcher = Callable[[np.ndarray, np.ndarray], np.ndarray]

PRIMARY_MATCHER_TYPE = "liteanystereo"
FOUNDATION_STEREO_MATCHER_TYPE = "foundation_stereo"
COMPARISON_MATCHER_TYPE = FOUNDATION_STEREO_MATCHER_TYPE
COMPARISON_MATCHER_TYPES: tuple[str, ...] = (
    FOUNDATION_STEREO_MATCHER_TYPE,
)
SUPPORTED_MATCHER_TYPES: tuple[str, ...] = (
    PRIMARY_MATCHER_TYPE,
    *COMPARISON_MATCHER_TYPES,
)


@dataclass(frozen=True, eq=False)
class StereoDepth:
    left: np.ndarray
    right: np.ndarray
    disparity_px: np.ndarray
    depth_m: np.ndarray
    valid_mask: np.ndarray


def resolve_matcher_settings(
    config: Mapping, profile: str | None = None
) -> tuple[dict, str]:
    """Resolve primary or comparison depth matcher config and return (settings, role)."""
    depth_section = config.get("depth")
    if isinstance(depth_section, Mapping):
        if profile is None or profile in {"primary", PRIMARY_MATCHER_TYPE}:
            primary = depth_section.get("primary")
            if not isinstance(primary, Mapping):
                raise ValueError("Config section 'depth.primary' must contain a mapping")
            return dict(primary), "primary"
        comparison = depth_section.get("comparison", {})
        if not isinstance(comparison, Mapping) or profile not in comparison:
            available = ", ".join(comparison.keys()) if isinstance(comparison, Mapping) else "none"
            raise ValueError(
                f"Unknown comparison depth profile {profile!r}; available: {available}"
            )
        entry = comparison[profile]
        if not isinstance(entry, Mapping):
            raise ValueError(f"Comparison profile {profile!r} must contain a mapping")
        return dict(entry), "comparison"

    if profile is None:
        matcher = config.get("matcher")
        if not isinstance(matcher, Mapping):
            raise ValueError("Config must contain a 'depth.primary' or 'matcher' mapping")
        return dict(matcher), "primary"
    profiles = config.get("matcher_profiles", {})
    if not isinstance(profiles, Mapping) or profile not in profiles:
        raise ValueError(f"Unknown matcher profile {profile!r}")
    return dict(profiles[profile]), "comparison"


def build_primary_matcher(settings: Mapping | None = None) -> DisparityMatcher:
    """Build the primary LiteAnyStereo V2-M depth matcher."""
    from depth.liteanystereo import LiteAnyStereoMatcher

    params = dict((settings or {}).get("parameters", {}))
    return LiteAnyStereoMatcher(**params)


def build_comparison_matcher(settings: Mapping | None = None) -> DisparityMatcher:
    """Build the comparison depth reconstruction module (FoundationStereo)."""
    cfg = settings or {}
    matcher_type = str(cfg.get("type", COMPARISON_MATCHER_TYPE)).lower()
    params = dict(cfg.get("parameters", {}))
    if matcher_type == FOUNDATION_STEREO_MATCHER_TYPE:
        from depth.comparison.foundation_stereo import (
            FoundationStereoReconstructor,
        )

        return FoundationStereoReconstructor(**params)
    allowed = ", ".join(COMPARISON_MATCHER_TYPES)
    raise ValueError(
        f"Unsupported comparison matcher type {matcher_type!r}; expected one of: {allowed}"
    )


def build_matcher(settings: Mapping, override: str | None = None) -> DisparityMatcher:
    """Build LiteAnyStereo V2 (primary), a comparison reconstructor, or an entry_point callable."""
    entry = override if override is not None else settings.get("entry_point")
    if entry is not None:
        module, delimiter, name = entry.partition(":")
        if not delimiter or not module or not name:
            raise ValueError("Matcher entry point must use module:function syntax")
        matcher = getattr(import_module(module), name)
        if not callable(matcher):
            raise TypeError(f"Matcher {entry!r} is not callable")
        return matcher

    matcher_type = str(settings.get("type", PRIMARY_MATCHER_TYPE)).lower()
    if matcher_type == PRIMARY_MATCHER_TYPE:
        return build_primary_matcher(settings)
    if matcher_type in COMPARISON_MATCHER_TYPES:
        return build_comparison_matcher(settings)
    allowed = ", ".join(SUPPORTED_MATCHER_TYPES)
    raise ValueError(
        f"Unsupported matcher type {matcher_type!r}; "
        f"supported depth methods are ({allowed}) or a matcher entry point"
    )


def _image_coverage(maps: ImageMaps | None, width: int, height: int) -> np.ndarray:
    if maps is None:
        return np.ones((height, width), dtype=bool)
    map_x, map_y = maps
    return (map_x >= 0) & (map_x <= width - 1) & (map_y >= 0) & (map_y <= height - 1)


def build_stereo_depth_projector_module(
    geometry: StereoGeometry,
    *,
    left_coverage: np.ndarray | None = None,
    right_coverage: np.ndarray | None = None,
    device: str = "cpu",
):
    """Build an ONNX/TensorRT-exportable PyTorch module performing GPU disparity->depth projection."""
    import torch
    import torch.nn as nn

    width, height = geometry.image_size
    left_cov = (
        _image_coverage(geometry.left_maps, width, height)
        if left_coverage is None
        else np.asarray(left_coverage, dtype=bool)
    )
    right_cov = (
        _image_coverage(geometry.right_maps, width, height)
        if right_coverage is None
        else np.asarray(right_coverage, dtype=bool)
    )

    class StereoDepthProjectorModule(nn.Module):
        """Exact GPU & ONNX-exportable equivalent of StereoDepthEstimator._project."""

        def __init__(self) -> None:
            super().__init__()
            self.width = int(width)
            self.height = int(height)
            self.register_buffer("columns", torch.arange(width, dtype=torch.float32).view(1, width))
            self.register_buffer("left_coverage_f", torch.from_numpy(left_cov.astype(np.float32)))
            self.register_buffer("right_coverage_f", torch.from_numpy(right_cov.astype(np.float32)))
            self.register_buffer("disp_offset", torch.tensor(float(geometry.disparity_offset_px), dtype=torch.float32))
            self.register_buffer("fx_neg_tx", torch.tensor(float(-geometry.fx * geometry.tx_m), dtype=torch.float32))
            self.register_buffer("sign_neg_tx", torch.tensor(float(np.sign(-geometry.tx_m)), dtype=torch.float32))
            self.register_buffer("max_col", torch.tensor(float(width - 1), dtype=torch.float32))
            self.register_buffer("zero", torch.tensor(0.0, dtype=torch.float32))
            self.register_buffer("one", torch.tensor(1.0, dtype=torch.float32))
            self.register_buffer("nan_val", torch.tensor(float("nan"), dtype=torch.float32))

        def forward(self, disparity: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            squeeze_dims = disparity.dim()
            if squeeze_dims == 4:
                disp2d = disparity[0, 0].to(torch.float32)
            elif squeeze_dims == 3:
                disp2d = disparity[0].to(torch.float32)
            else:
                disp2d = disparity.to(torch.float32)

            finite = torch.isfinite(disp2d)
            effective = disp2d - self.disp_offset
            right_columns = self.columns - torch.where(finite, disp2d, self.zero)
            clipped = torch.clamp(right_columns, min=0.0, max=float(self.width - 1))
            idx_before = torch.floor(clipped).to(torch.int64)
            idx_after = torch.ceil(clipped).to(torch.int64)
            right_before = torch.gather(self.right_coverage_f, 1, idx_before) > 0.5
            right_after = torch.gather(self.right_coverage_f, 1, idx_after) > 0.5

            valid = (
                finite
                & (self.left_coverage_f > 0.5)
                & right_before
                & right_after
                & (right_columns >= 0.0)
                & (right_columns <= self.max_col)
                & ((effective * self.sign_neg_tx) > 0.0)
            )
            safe_eff = torch.where(valid, effective, self.one)
            raw_depth = self.fx_neg_tx / safe_eff
            valid = valid & torch.isfinite(raw_depth) & (raw_depth > 0.0)
            depth = torch.where(valid, raw_depth, self.nan_val)
            clean_disp = torch.where(valid, disp2d, self.nan_val)

            if squeeze_dims == 4:
                return (
                    clean_disp.unsqueeze(0).unsqueeze(0),
                    depth.unsqueeze(0).unsqueeze(0),
                    valid.unsqueeze(0).unsqueeze(0),
                )
            if squeeze_dims == 3:
                return clean_disp.unsqueeze(0), depth.unsqueeze(0), valid.unsqueeze(0)
            return clean_disp, depth, valid

    return StereoDepthProjectorModule().to(device).eval()


class StereoDepthEstimator:
    """Rectify stereo views, run a depth matcher, and project to metric depth."""

    def __init__(
        self,
        geometry: StereoGeometry,
        matcher: DisparityMatcher,
    ) -> None:
        self.geometry = geometry
        self.matcher = matcher
        width, height = geometry.image_size
        self._columns = np.arange(width, dtype=np.float32)
        self._left_coverage = _image_coverage(geometry.left_maps, width, height)
        self._right_coverage = _image_coverage(geometry.right_maps, width, height)
        self._gpu_projector = None
        self._gpu_projector_device: str | None = None

    def build_projector_module(self, device: str = "cpu"):
        """Return an ONNX/TensorRT-exportable StereoDepthProjectorModule for this geometry."""
        return build_stereo_depth_projector_module(
            self.geometry,
            left_coverage=self._left_coverage,
            right_coverage=self._right_coverage,
            device=device,
        )

    def _get_gpu_projector(self, device_str: str):
        if self._gpu_projector is None or self._gpu_projector_device != device_str:
            self._gpu_projector = self.build_projector_module(device=device_str)
            self._gpu_projector_device = device_str
        return self._gpu_projector

    def rectify_pair(self, left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        geometry = self.geometry
        width, height = geometry.image_size
        if any(
            view.shape != (height, width, 3) or view.dtype != np.uint8
            for view in (left, right)
        ):
            raise ValueError(
                "Stereo views must match the configured image size and uint8 BGR format"
            )
        if geometry.swap_views:
            left, right = right, left
        if geometry.left_maps is not None:
            left = cv2.remap(left, *geometry.left_maps, cv2.INTER_LINEAR)
        if geometry.right_maps is not None:
            right = cv2.remap(right, *geometry.right_maps, cv2.INTER_LINEAR)
        left = np.ascontiguousarray(left)
        right = np.ascontiguousarray(right)
        return left, right

    def estimate(self, left: np.ndarray, right: np.ndarray) -> StereoDepth:
        left, right = self.rectify_pair(left, right)
        return self.estimate_rectified(left, right)

    def estimate_rectified(self, left: np.ndarray, right: np.ndarray) -> StereoDepth:
        """Estimate in the shared rectified pixel coordinate system without remapping again."""
        width, height = self.geometry.image_size
        if any(
            view.shape != (height, width, 3) or view.dtype != np.uint8
            for view in (left, right)
        ):
            raise ValueError("Rectified views must match the configured image size and uint8 BGR format")

        infer_tensor = getattr(self.matcher, "infer_disparity_tensor", None)
        matcher_device = str(getattr(self.matcher, "device", "cpu"))
        if callable(infer_tensor) and matcher_device.startswith("cuda"):
            disp_t = infer_tensor(left, right)
            if disp_t is not None:
                if tuple(disp_t.shape) != (height, width):
                    raise ValueError("Matcher must return one H x W disparity map in pixel units")
                projector = self._get_gpu_projector(str(disp_t.device))
                import torch

                with torch.inference_mode():
                    clean_disp_t, depth_t, valid_t = projector(disp_t)
                disparity = clean_disp_t.cpu().numpy()
                depth = depth_t.cpu().numpy()
                valid = valid_t.cpu().numpy()
                return StereoDepth(left, right, disparity, depth, valid)

        disparity = np.array(self.matcher(left, right), dtype=np.float32, copy=True)
        if disparity.shape != (height, width):
            raise ValueError("Matcher must return one H x W disparity map in pixel units")

        depth, valid = self._project(disparity)
        return StereoDepth(left, right, disparity, depth, valid)

    def _project(self, disparity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        geometry = self.geometry
        width, height = geometry.image_size
        effective = disparity - geometry.disparity_offset_px
        depth = np.full((height, width), np.nan, dtype=np.float32)
        finite = np.isfinite(disparity)
        right_columns = self._columns - np.where(finite, disparity, 0)
        clipped_columns = right_columns.clip(0, width - 1)
        right_before = np.take_along_axis(
            self._right_coverage, np.floor(clipped_columns).astype(np.int32), axis=1
        )
        right_after = np.take_along_axis(
            self._right_coverage, np.ceil(clipped_columns).astype(np.int32), axis=1
        )
        valid = (
            finite
            & self._left_coverage
            & right_before
            & right_after
            & (right_columns >= 0)
            & (right_columns <= width - 1)
            & (effective * np.sign(-geometry.tx_m) > 0)
        )
        with np.errstate(over="ignore", divide="ignore"):
            np.divide(-geometry.fx * geometry.tx_m, effective, out=depth, where=valid)
        valid &= np.isfinite(depth) & (depth > 0)
        disparity[~valid] = np.nan
        depth[~valid] = np.nan
        return depth, valid
