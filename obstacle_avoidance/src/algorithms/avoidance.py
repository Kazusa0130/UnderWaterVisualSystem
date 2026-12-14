"""Column occupancy and perspective clearance for a rectified depth image."""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, ceil, floor, isfinite

import numpy as np


@dataclass(frozen=True)
class AvoidanceConfig:
    """Use the fish's design width or body length proxy, including any margin."""

    clearance_width_m: float
    lookahead_m: float
    roi_start_fraction: float = 0.2
    occupancy_threshold: float = 0.2
    min_valid_fraction: float = 0.2

    def __post_init__(self) -> None:
        if not isfinite(self.clearance_width_m) or self.clearance_width_m <= 0:
            raise ValueError("clearance_width_m must be finite and positive")
        if not isfinite(self.lookahead_m) or self.lookahead_m <= 0:
            raise ValueError("lookahead_m must be finite and positive")
        if not 0 <= self.roi_start_fraction < 1:
            raise ValueError("roi_start_fraction must be in [0, 1)")
        if not 0 <= self.occupancy_threshold <= 1:
            raise ValueError("occupancy_threshold must be in [0, 1]")
        if not 0 <= self.min_valid_fraction <= 1:
            raise ValueError("min_valid_fraction must be in [0, 1]")


@dataclass(frozen=True)
class Corridor:
    """A viable half-open column interval [start_col, stop_col)."""

    start_col: int
    stop_col: int
    center_col: float
    min_columns: int
    passage_depth_m: float

    @property
    def width_columns(self) -> int:
        return self.stop_col - self.start_col


@dataclass(frozen=True, eq=False)
class AvoidanceResult:
    """Column diagnostics and the camera-relative heading, positive to the right."""

    roi_start_row: int
    occupied_fraction: np.ndarray
    valid_fraction: np.ndarray
    occupied_columns: np.ndarray
    unknown_columns: np.ndarray
    corridors: tuple[Corridor, ...]
    selected: Corridor | None
    heading_rad: float | None
    stop_reason: str | None


class ColumnAvoidancePlanner:
    """Choose the viable interval whose midpoint is nearest the image centerline."""

    def __init__(self, config: AvoidanceConfig) -> None:
        self.config = config

    def plan(
        self,
        depth_m: np.ndarray,
        *,
        fx: float,
        cx: float,
        valid_mask: np.ndarray | None = None,
    ) -> AvoidanceResult:
        depth_m = np.asarray(depth_m)
        if depth_m.ndim != 2 or depth_m.size == 0:
            raise ValueError("depth_m must be a nonempty H×W depth image")
        if not isfinite(fx) or fx <= 0 or not isfinite(cx):
            raise ValueError("fx must be positive and fx and cx must be finite")

        height, width = depth_m.shape
        roi_start = floor(height * self.config.roi_start_fraction)
        roi = depth_m[roi_start:]
        roi_rows = max(roi.shape[0], 1)
        if valid_mask is not None:
            valid = np.asarray(valid_mask[roi_start:], dtype=bool)
        else:
            valid = np.isfinite(roi) & (roi > 0)
        near = valid & (roi <= self.config.lookahead_m)
        inv_rows = 1.0 / float(roi_rows)
        valid_fraction = np.count_nonzero(valid, axis=0) * inv_rows
        occupied_fraction = np.count_nonzero(near, axis=0) * inv_rows
        occupied = occupied_fraction > self.config.occupancy_threshold
        insufficient = (valid_fraction == 0) | (valid_fraction < self.config.min_valid_fraction)
        unknown = insufficient & ~occupied
        free = ~(occupied | unknown)
        boundaries = np.flatnonzero(np.diff(np.r_[False, free, False])).reshape(-1, 2)

        corridors = []
        for start, stop in boundaries:
            passage_depth = self.config.lookahead_m
            for edge_col in (start - 1, stop):
                if 0 <= edge_col < width and occupied[edge_col]:
                    edge_depth = float(np.median(roi[near[:, edge_col], edge_col]))
                    passage_depth = min(passage_depth, edge_depth)
            projected_width = fx * self.config.clearance_width_m / passage_depth
            if projected_width <= stop - start:
                corridors.append(
                    Corridor(
                        start_col=int(start),
                        stop_col=int(stop),
                        center_col=(int(start) + int(stop) - 1) / 2,
                        min_columns=ceil(projected_width),
                        passage_depth_m=passage_depth,
                    )
                )

        image_center = (width - 1) / 2
        selected = min(
            corridors,
            key=lambda corridor: (
                abs(corridor.center_col - image_center),
                -corridor.width_columns,
                corridor.start_col,
            ),
            default=None,
        )
        heading = None
        stop_reason = None
        if selected is None:
            stop_reason = "insufficient_depth" if unknown.all() else "no_safe_corridor"
        else:
            heading = atan2(selected.center_col - cx, fx)
        return AvoidanceResult(
            roi_start_row=roi_start,
            occupied_fraction=occupied_fraction,
            valid_fraction=valid_fraction,
            occupied_columns=occupied,
            unknown_columns=unknown,
            corridors=tuple(corridors),
            selected=selected,
            heading_rad=heading,
            stop_reason=stop_reason,
        )
