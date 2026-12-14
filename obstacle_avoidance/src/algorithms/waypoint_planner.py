"""Continuous-forward 3D RGB-D obstacle avoidance and 3D waypoint generation."""

from __future__ import annotations

from dataclasses import dataclass
from math import degrees, isfinite, radians

import cv2
import numpy as np


@dataclass(frozen=True)
class WaypointPlannerConfig:
    """Parameters for 3D RGB-D obstacle avoidance with continuous forward motion."""

    robot_radius_m: float = 0.22
    semantic_margin_m: float = 0.14
    lookahead_m: float = 2.2
    min_waypoint_arc_m: float = 0.55
    max_heading_deg: float = 32.0
    heading_step_deg: float = 2.0
    turn_arc_length_m: float = 0.90
    num_waypoints: int = 5
    waypoint_y_m: float = 0.22
    min_depth_m: float = 0.25
    max_cloud_depth_m: float = 4.5
    vertical_up_m: float = 0.35
    vertical_down_m: float = 0.24
    semantic_vertical_up_m: float = 0.55
    semantic_vertical_down_m: float = 0.60
    grid_resolution_m: float = 0.05
    grid_half_width_m: float = 2.6
    grid_max_z_m: float = 3.2
    cloud_stride: int = 4
    temporal_alpha: float = 0.45
    max_heading_delta_deg: float = 12.0
    device: str = "cpu"

    def __post_init__(self) -> None:
        if not isfinite(self.robot_radius_m) or self.robot_radius_m <= 0:
            raise ValueError("robot_radius_m must be finite and positive")
        if not isfinite(self.semantic_margin_m) or self.semantic_margin_m < 0:
            raise ValueError("semantic_margin_m must be finite and nonnegative")
        if not isfinite(self.lookahead_m) or self.lookahead_m <= self.min_waypoint_arc_m:
            raise ValueError("lookahead_m must exceed min_waypoint_arc_m")
        if not isfinite(self.max_heading_deg) or not 0 < self.max_heading_deg <= 60:
            raise ValueError("max_heading_deg must be in (0, 60]")
        if not isfinite(self.heading_step_deg) or self.heading_step_deg <= 0:
            raise ValueError("heading_step_deg must be positive")
        if self.num_waypoints < 2:
            raise ValueError("num_waypoints must be at least 2")
        if self.grid_resolution_m <= 0 or self.cloud_stride < 1:
            raise ValueError("grid_resolution_m and cloud_stride must be positive")


@dataclass(frozen=True)
class Waypoint3D:
    """A 3D camera-frame waypoint (X right, Y down, Z forward) and its RGB projection."""

    x_m: float
    y_m: float
    z_m: float
    arc_length_m: float
    clearance_m: float
    u_px: float | None
    v_px: float | None


@dataclass(frozen=True, eq=False)
class WaypointPlan:
    """Planned continuous-forward relative heading and 3D waypoints reprojected to RGB."""

    heading_rad: float | None
    waypoints: tuple[Waypoint3D, ...]
    trajectory_xyz: np.ndarray
    trajectory_uv: np.ndarray
    free_reach_m: float
    min_clearance_m: float
    mode: str
    obstacle_point_count: int


def sample_forward_arc_3d(
    heading_rad: float,
    arc_lengths: np.ndarray,
    *,
    turn_arc_length_m: float,
    waypoint_y_m: float,
) -> np.ndarray:
    """Sample a C1-smooth forward arc turning from 0 to heading_rad in camera frame."""
    lengths = np.asarray(arc_lengths, dtype=np.float64)
    if abs(heading_rad) < 1e-6:
        coord_x = np.zeros_like(lengths)
        coord_z = lengths.copy()
    else:
        curvature = heading_rad / turn_arc_length_m
        arc_part = np.minimum(lengths, turn_arc_length_m)
        linear_part = np.maximum(0.0, lengths - turn_arc_length_m)
        coord_x = (1.0 - np.cos(curvature * arc_part)) / curvature + linear_part * np.sin(heading_rad)
        coord_z = np.sin(curvature * arc_part) / curvature + linear_part * np.cos(heading_rad)
    coord_y = np.full_like(lengths, float(waypoint_y_m))
    return np.stack((coord_x, coord_y, coord_z), axis=-1)


def project_camera_points(
    points_xyz: np.ndarray,
    *,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project 3D camera-frame points onto the rectified RGB image plane."""
    points = np.asarray(points_xyz, dtype=np.float64)
    if points.size == 0:
        empty = np.empty((0,), dtype=np.float64)
        return empty, empty, np.empty((0,), dtype=bool)
    depth_z = points[:, 2]
    in_front = np.isfinite(points).all(axis=1) & (depth_z > 1e-6)
    safe_z = np.where(in_front, depth_z, 1.0)
    pixel_u = np.where(in_front, fx * (points[:, 0] / safe_z) + cx, np.nan)
    pixel_v = np.where(in_front, fy * (points[:, 1] / safe_z) + cy, np.nan)
    return pixel_u, pixel_v, in_front


class RGBDWaypointPlanner:
    """Plan a continuous-forward relative heading and 3D waypoints from aligned RGB-D.

    Uses precomputed spatial ray LUTs, precomputed integer candidate-arc grid indices, and
    vectorized scoring on CPU, plus an optional CUDA exact separable L2-EDT backend
    (``WaypointPlannerConfig(device="cuda:0")``).
    """

    def __init__(self, config: WaypointPlannerConfig | None = None) -> None:
        self.config = config or WaypointPlannerConfig()
        max_deg = self.config.max_heading_deg
        step_deg = self.config.heading_step_deg
        count = int(round(2.0 * max_deg / step_deg)) + 1
        self._candidate_headings = np.radians(np.linspace(-max_deg, max_deg, count))
        self._abs_headings = np.abs(self._candidate_headings)
        self._eval_arcs = np.arange(0.30, self.config.lookahead_m + 0.45, 0.10, dtype=np.float64)
        self._candidate_arcs_xyz = np.stack(
            [
                sample_forward_arc_3d(
                    float(heading_rad),
                    self._eval_arcs,
                    turn_arc_length_m=self.config.turn_arc_length_m,
                    waypoint_y_m=self.config.waypoint_y_m,
                )
                for heading_rad in self._candidate_headings
            ],
            axis=0,
        )

        # Precompute static clearance-grid geometry and candidate arc index LUTs.
        resolution = float(self.config.grid_resolution_m)
        half_width = float(self.config.grid_half_width_m)
        max_z = float(self.config.grid_max_z_m)
        self._inv_res = np.float32(1.0 / resolution)
        self._grid_cols = int(round((2.0 * half_width) / resolution)) + 1
        self._grid_rows = int(round(max_z / resolution)) + 1
        self._empty_dist = np.full((self._grid_rows, self._grid_cols), max_z + half_width, dtype=np.float32)
        self._free_grid_buf = np.ones((self._grid_rows, self._grid_cols), dtype=np.uint8)

        cand_cols = np.clip(
            np.rint((self._candidate_arcs_xyz[..., 0] + half_width) / resolution).astype(np.int32),
            0,
            self._grid_cols - 1,
        )
        cand_rows = np.clip(
            np.rint(self._candidate_arcs_xyz[..., 2] / resolution).astype(np.int32),
            0,
            self._grid_rows - 1,
        )
        self._cand_flat_idx = (cand_rows * self._grid_cols + cand_cols).astype(np.intp)
        self._lookahead_count = int(np.count_nonzero(self._eval_arcs <= self.config.lookahead_m))
        self._arc_col_idx = np.arange(self._eval_arcs.size, dtype=np.int32)[None, :]

        # Cached camera-intrinsic ray LUTs (keyed by (h, w, stride, fx, fy, cx, cy))
        self._ray_cache_key: tuple | None = None
        self._ray_x_lut: np.ndarray | None = None
        self._ray_y_lut: np.ndarray | None = None

        # Optional CUDA backend state (lazily initialized when device="cuda...")
        self._use_cuda = False
        self._cuda_device: str = "cpu"
        self._torch = None
        self._dr2_t = None
        self._dc2_t = None
        self._ray_x_t = None
        self._ray_y_t = None
        self._ray_cuda_key: tuple | None = None
        self._cand_flat_t = None
        if str(self.config.device).startswith("cuda"):
            try:
                import torch

                if torch.cuda.is_available():
                    self._torch = torch
                    self._use_cuda = True
                    self._cuda_device = str(self.config.device)
                    dev = torch.device(self._cuda_device)
                    rows_t = torch.arange(self._grid_rows, dtype=torch.float32, device=dev)
                    cols_t = torch.arange(self._grid_cols, dtype=torch.float32, device=dev)
                    self._dr2_t = (rows_t[:, None] - rows_t[None, :]).square().unsqueeze(2)  # (R, R, 1)
                    self._dc2_t = (cols_t[:, None] - cols_t[None, :]).square().unsqueeze(0)  # (1, C, C)
                    self._cand_flat_t = torch.from_numpy(self._cand_flat_idx.astype(np.int64)).to(dev)
            except ImportError:
                pass

    def _get_ray_luts(
        self, height: int, width: int, stride: int, fx: float, fy: float, cx: float, cy: float
    ) -> tuple[np.ndarray, np.ndarray]:
        key = (height, width, stride, fx, fy, cx, cy)
        if self._ray_cache_key != key:
            cols = np.arange(0, width, stride, dtype=np.float32)
            rows = np.arange(0, height, stride, dtype=np.float32)
            self._ray_x_lut = ((cols - np.float32(cx)) / np.float32(fx))[None, :]
            self._ray_y_lut = ((rows - np.float32(cy)) / np.float32(fy))[:, None]
            self._ray_cache_key = key
        assert self._ray_x_lut is not None and self._ray_y_lut is not None
        return self._ray_x_lut, self._ray_y_lut

    def _build_clearance_field_cuda(
        self,
        sampled_depth: np.ndarray,
        sampled_valid: np.ndarray,
        obstacle_mask: np.ndarray | None,
        glass_mask: np.ndarray | None,
        *,
        height: int,
        width: int,
        stride: int,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
    ) -> tuple[np.ndarray, int]:
        """Build exact L2 clearance grid on GPU via separable 1D squared-distance broadcast."""
        torch = self._torch
        assert torch is not None
        dev = torch.device(self._cuda_device)

        key = (height, width, stride, fx, fy, cx, cy)
        if self._ray_cuda_key != key:
            ray_x, ray_y = self._get_ray_luts(height, width, stride, fx, fy, cx, cy)
            self._ray_x_t = torch.from_numpy(np.ascontiguousarray(ray_x)).to(dev)
            self._ray_y_t = torch.from_numpy(np.ascontiguousarray(ray_y)).to(dev)
            self._ray_cuda_key = key

        with torch.inference_mode():
            depth_t = torch.from_numpy(np.ascontiguousarray(sampled_depth, dtype=np.float32)).to(dev)
            valid_t = torch.from_numpy(np.ascontiguousarray(sampled_valid, dtype=np.bool_)).to(dev)
            coord_x = self._ray_x_t * depth_t
            coord_y = self._ray_y_t * depth_t
            coord_z = depth_t

            geo_mask = (
                valid_t
                & (coord_y >= -float(self.config.vertical_up_m))
                & (coord_y <= float(self.config.vertical_down_m))
            )
            if glass_mask is not None:
                g_t = torch.from_numpy(np.ascontiguousarray(glass_mask[::stride, ::stride], dtype=np.bool_)).to(dev)
                geo_mask = geo_mask | (
                    valid_t
                    & g_t
                    & (coord_z <= float(self.config.lookahead_m))
                    & (coord_y >= -float(self.config.vertical_up_m))
                    & (coord_y <= float(self.config.vertical_down_m))
                )

            sem_mask = None
            if obstacle_mask is not None:
                o_t = torch.from_numpy(np.ascontiguousarray(obstacle_mask[::stride, ::stride], dtype=np.bool_)).to(dev)
                sem_mask = (
                    valid_t
                    & o_t
                    & (coord_y >= -float(self.config.semantic_vertical_up_m))
                    & (coord_y <= float(self.config.semantic_vertical_down_m))
                )

            resolution = float(self.config.grid_resolution_m)
            half_width = float(self.config.grid_half_width_m)
            max_z = float(self.config.grid_max_z_m)
            inv_res = 1.0 / resolution
            grid_rows, grid_cols = self._grid_rows, self._grid_cols
            in_bounds = (
                (coord_x >= -half_width)
                & (coord_x <= half_width)
                & (coord_z >= 0.0)
                & (coord_z <= max_z)
            )
            big_inf = 1e9

            def _edt_gpu(mask_t) -> tuple[object, int]:
                active = mask_t & in_bounds
                cnt = int(active.sum().item())
                if cnt == 0:
                    return torch.full((grid_rows, grid_cols), max_z + half_width, dtype=torch.float32, device=dev), 0
                px = coord_x[active]
                pz = coord_z[active]
                cc = torch.round((px + half_width) * inv_res).to(torch.long).clamp_(0, grid_cols - 1)
                cr = torch.round(pz * inv_res).to(torch.long).clamp_(0, grid_rows - 1)
                occ = torch.full((grid_rows * grid_cols,), big_inf, dtype=torch.float32, device=dev)
                occ.index_fill_(0, cr * grid_cols + cc, 0.0)
                occ2d = occ.view(grid_rows, grid_cols)
                # Separable exact 2D L2 Euclidean Distance Transform via cached squared offsets
                d1 = (self._dr2_t + occ2d.unsqueeze(0)).amin(dim=1)  # (R, C)
                d2 = (self._dc2_t + d1.unsqueeze(2)).amin(dim=1)     # (R, C)
                return torch.sqrt(d2.clamp_(min=0.0)) * resolution, cnt

            geo_dist_t, geo_cnt = _edt_gpu(geo_mask)
            if sem_mask is not None:
                sem_dist_t, sem_cnt = _edt_gpu(sem_mask)
            else:
                sem_dist_t = torch.full((grid_rows, grid_cols), max_z + half_width, dtype=torch.float32, device=dev)
                sem_cnt = 0

            clearance_t = torch.minimum(
                geo_dist_t - float(self.config.robot_radius_m),
                sem_dist_t - float(self.config.robot_radius_m + self.config.semantic_margin_m),
            )
            return clearance_t.cpu().numpy(), geo_cnt + sem_cnt

    def _build_clearance_field(
        self,
        depth_m: np.ndarray,
        valid_mask: np.ndarray,
        obstacle_mask: np.ndarray | None,
        glass_mask: np.ndarray | None,
        *,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
    ) -> tuple[np.ndarray, int]:
        height, width = depth_m.shape
        stride = 1 if min(height, width) < 64 else self.config.cloud_stride
        sampled_depth = depth_m[::stride, ::stride]
        sampled_valid = (
            valid_mask[::stride, ::stride]
            & np.isfinite(sampled_depth)
            & (sampled_depth >= self.config.min_depth_m)
            & (sampled_depth <= self.config.max_cloud_depth_m)
        )
        if self._use_cuda:
            return self._build_clearance_field_cuda(
                sampled_depth,
                sampled_valid,
                obstacle_mask,
                glass_mask,
                height=height,
                width=width,
                stride=stride,
                fx=fx,
                fy=fy,
                cx=cx,
                cy=cy,
            )

        ray_x, ray_y = self._get_ray_luts(height, width, stride, fx, fy, cx, cy)
        coord_x = ray_x * sampled_depth
        coord_y = ray_y * sampled_depth
        coord_z = sampled_depth

        geo_mask = (
            sampled_valid
            & (coord_y >= -self.config.vertical_up_m)
            & (coord_y <= self.config.vertical_down_m)
        )
        if glass_mask is not None:
            sampled_glass = glass_mask[::stride, ::stride]
            near_glass = (
                sampled_valid
                & sampled_glass
                & (coord_z <= self.config.lookahead_m)
                & (coord_y >= -self.config.vertical_up_m)
                & (coord_y <= self.config.vertical_down_m)
            )
            geo_mask |= near_glass

        sem_mask = None
        if obstacle_mask is not None:
            sampled_obs = obstacle_mask[::stride, ::stride]
            sem_mask = (
                sampled_valid
                & sampled_obs
                & (coord_y >= -self.config.semantic_vertical_up_m)
                & (coord_y <= self.config.semantic_vertical_down_m)
            )

        resolution = float(self.config.grid_resolution_m)
        half_width = float(self.config.grid_half_width_m)
        max_z = float(self.config.grid_max_z_m)
        inv_res = self._inv_res
        grid_cols = self._grid_cols
        grid_rows = self._grid_rows
        free_grid = self._free_grid_buf

        def _distance_field(mask: np.ndarray | None) -> tuple[np.ndarray, int]:
            if mask is None or not np.any(mask):
                return self._empty_dist, 0
            pts_x = coord_x[mask]
            pts_z = coord_z[mask]
            in_grid = (
                (pts_x >= -half_width)
                & (pts_x <= half_width)
                & (pts_z >= 0.0)
                & (pts_z <= max_z)
            )
            pts_x = pts_x[in_grid]
            pts_z = pts_z[in_grid]
            if pts_x.size == 0:
                return self._empty_dist, 0
            cell_col = np.clip(np.rint((pts_x + half_width) * inv_res).astype(np.int32), 0, grid_cols - 1)
            cell_row = np.clip(np.rint(pts_z * inv_res).astype(np.int32), 0, grid_rows - 1)
            free_grid.fill(1)
            free_grid[cell_row, cell_col] = 0
            dist_m = cv2.distanceTransform(free_grid, cv2.DIST_L2, 5) * resolution
            return dist_m.astype(np.float32), int(pts_x.size)

        geo_dist, geo_count = _distance_field(geo_mask)
        sem_dist, sem_count = _distance_field(sem_mask)
        clearance_grid = np.minimum(
            geo_dist - self.config.robot_radius_m,
            sem_dist - (self.config.robot_radius_m + self.config.semantic_margin_m),
        )
        return clearance_grid, geo_count + sem_count

    def _lookup_clearance(self, clearance_grid: np.ndarray, points_xyz: np.ndarray) -> np.ndarray:
        resolution = self.config.grid_resolution_m
        half_width = self.config.grid_half_width_m
        grid_rows, grid_cols = clearance_grid.shape
        cell_col = np.clip(
            np.rint((points_xyz[..., 0] + half_width) / resolution).astype(np.int32),
            0,
            grid_cols - 1,
        )
        cell_row = np.clip(
            np.rint(points_xyz[..., 2] / resolution).astype(np.int32),
            0,
            grid_rows - 1,
        )
        return clearance_grid[cell_row, cell_col]

    def _evaluate_trajectory(
        self, clearance_grid: np.ndarray, points_xyz: np.ndarray
    ) -> tuple[float, float, float]:
        clearances = self._lookup_clearance(clearance_grid, points_xyz)
        blocked = np.flatnonzero(clearances < 0.0)
        if blocked.size == 0:
            free_reach = float(self._eval_arcs[-1])
            eval_slice = clearances[self._eval_arcs <= self.config.lookahead_m]
        else:
            first_hit = int(blocked[0])
            free_reach = 0.0 if first_hit == 0 else float(self._eval_arcs[first_hit - 1])
            cutoff = max(first_hit, 4)
            eval_slice = clearances[:cutoff]
        min_clear = float(np.min(eval_slice))
        mean_clear = float(np.mean(eval_slice))
        return free_reach, min_clear, mean_clear

    def plan(
        self,
        depth_m: np.ndarray,
        valid_mask: np.ndarray,
        *,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        obstacle_mask: np.ndarray | None = None,
        glass_mask: np.ndarray | None = None,
        prev_heading_rad: float | None = None,
        left_rgb: np.ndarray | None = None,
    ) -> WaypointPlan:
        """Compute continuous-forward heading and reprojected 3D waypoints."""
        empty_xyz = np.empty((0, 3), dtype=np.float32)
        empty_uv = np.empty((0, 2), dtype=np.float32)
        if left_rgb is not None:
            step = max(1, min(left_rgb.shape[0], left_rgb.shape[1]) // 60)
            rgb_sample = left_rgb[::step, ::step]
            if float(rgb_sample.mean()) < 2.0 and float(rgb_sample.std()) < 1.0:
                return WaypointPlan(None, (), empty_xyz, empty_uv, 0.0, 0.0, "no_valid_input", 0)
        v_stride = 1 if min(depth_m.shape[0], depth_m.shape[1]) < 64 else self.config.cloud_stride
        d_sub = depth_m[::v_stride, ::v_stride]
        v_sub = valid_mask[::v_stride, ::v_stride] & np.isfinite(d_sub) & (d_sub > 0.0)
        if float(np.count_nonzero(v_sub)) < 0.01 * float(v_sub.size):
            return WaypointPlan(None, (), empty_xyz, empty_uv, 0.0, 0.0, "no_valid_input", 0)

        clearance_grid, obstacle_count = self._build_clearance_field(
            depth_m,
            valid_mask,
            obstacle_mask,
            glass_mask,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
        )
        # Precomputed integer LUT gather + pure vectorized candidate arc scoring.
        candidate_clearances = clearance_grid.ravel()[self._cand_flat_idx]
        lookahead = float(self.config.lookahead_m)
        blocked = candidate_clearances < 0.0
        has_block = np.any(blocked, axis=1)
        first_hit = np.argmax(blocked, axis=1)
        reaches = np.where(
            ~has_block,
            self._eval_arcs[-1],
            np.where(first_hit == 0, 0.0, self._eval_arcs[np.maximum(first_hit - 1, 0)]),
        )
        cutoff = np.where(has_block, np.maximum(first_hit, 4), self._lookahead_count)[:, None]
        in_slice = self._arc_col_idx < cutoff
        min_clears = np.where(in_slice, candidate_clearances, np.inf).min(axis=1)
        mean_clears = np.where(in_slice, candidate_clearances, 0.0).sum(axis=1) / np.maximum(
            np.count_nonzero(in_slice, axis=1), 1
        )
        smooth_penalty = (
            0.45 * np.abs(self._candidate_headings - float(prev_heading_rad))
            if prev_heading_rad is not None
            else 0.0
        )
        scores = (
            3.2 * np.minimum(reaches, lookahead)
            + 1.4 * np.clip(min_clears, -0.5, 0.45)
            + 0.5 * np.clip(mean_clears, -0.5, 0.45)
            - np.where(reaches >= 1.2, 0.85, 0.15) * self._abs_headings
            - smooth_penalty
        )

        best_index = int(np.argmax(scores))
        selected_heading = float(self._candidate_headings[best_index])
        best_reach = float(reaches[best_index])

        if prev_heading_rad is not None and isfinite(prev_heading_rad):
            max_delta = radians(self.config.max_heading_delta_deg)
            blended = prev_heading_rad + self.config.temporal_alpha * (
                selected_heading - prev_heading_rad
            )
            blended = float(
                np.clip(blended, prev_heading_rad - max_delta, prev_heading_rad + max_delta)
            )
            blended_xyz = sample_forward_arc_3d(
                blended,
                self._eval_arcs,
                turn_arc_length_m=self.config.turn_arc_length_m,
                waypoint_y_m=self.config.waypoint_y_m,
            )
            blended_reach, _, _ = self._evaluate_trajectory(clearance_grid, blended_xyz)
            if blended_reach + 0.25 >= min(best_reach, lookahead):
                selected_heading = blended

        final_eval_xyz = sample_forward_arc_3d(
            selected_heading,
            self._eval_arcs,
            turn_arc_length_m=self.config.turn_arc_length_m,
            waypoint_y_m=self.config.waypoint_y_m,
        )
        final_reach, final_min_clear, _ = self._evaluate_trajectory(clearance_grid, final_eval_xyz)

        waypoint_horizon = float(np.clip(final_reach, 0.85, lookahead))
        start_arc = min(self.config.min_waypoint_arc_m, waypoint_horizon * 0.45)
        waypoint_arcs = np.linspace(start_arc, waypoint_horizon, self.config.num_waypoints)
        waypoints_xyz = sample_forward_arc_3d(
            selected_heading,
            waypoint_arcs,
            turn_arc_length_m=self.config.turn_arc_length_m,
            waypoint_y_m=self.config.waypoint_y_m,
        )
        waypoint_clears = self._lookup_clearance(clearance_grid, waypoints_xyz)
        wp_u, wp_v, wp_in_front = project_camera_points(
            waypoints_xyz, fx=fx, fy=fy, cx=cx, cy=cy
        )
        waypoints = tuple(
            Waypoint3D(
                x_m=float(waypoints_xyz[idx, 0]),
                y_m=float(waypoints_xyz[idx, 1]),
                z_m=float(waypoints_xyz[idx, 2]),
                arc_length_m=float(waypoint_arcs[idx]),
                clearance_m=float(waypoint_clears[idx]),
                u_px=float(wp_u[idx]) if wp_in_front[idx] else None,
                v_px=float(wp_v[idx]) if wp_in_front[idx] else None,
            )
            for idx in range(self.config.num_waypoints)
        )

        dense_arcs = np.linspace(0.35, waypoint_horizon, 28)
        trajectory_xyz = sample_forward_arc_3d(
            selected_heading,
            dense_arcs,
            turn_arc_length_m=self.config.turn_arc_length_m,
            waypoint_y_m=self.config.waypoint_y_m,
        )
        traj_u, traj_v, traj_in_front = project_camera_points(
            trajectory_xyz, fx=fx, fy=fy, cx=cx, cy=cy
        )
        trajectory_uv = np.column_stack((traj_u[traj_in_front], traj_v[traj_in_front])).astype(
            np.float32
        )

        if final_reach < 0.85:
            mode = "tight_evasion"
        elif abs(degrees(selected_heading)) < 5.0:
            mode = "forward_clear"
        else:
            mode = "avoid_obstacle"

        return WaypointPlan(
            heading_rad=selected_heading,
            waypoints=waypoints,
            trajectory_xyz=trajectory_xyz.astype(np.float32),
            trajectory_uv=trajectory_uv,
            free_reach_m=final_reach,
            min_clearance_m=final_min_clear,
            mode=mode,
            obstacle_point_count=obstacle_count,
        )
