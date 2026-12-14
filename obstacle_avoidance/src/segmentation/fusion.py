"""Fuse raw multi-class semantic masks with stereo depth and neighborhood-reconstructed glass depth."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from algorithms.avoidance import AvoidanceResult, ColumnAvoidancePlanner
from algorithms.waypoint_planner import RGBDWaypointPlanner, WaypointPlan
from depth import StereoDepth
from segmentation.base import (
    SemanticResult,
    resolve_default_detection_ids,
    resolve_glass_class_ids,
    resolve_reflection_class_ids,
)


@lru_cache(maxsize=64)
def _role_lut(
    physical_obstacle_ids: frozenset[int],
    glass_ids: frozenset[int],
    reflection_ids: frozenset[int],
) -> np.ndarray:
    """Single 256-entry uint8 LUT mapping class ID -> role code (0=bg, 1=glass, 2=obstacle, 3=reflection)."""
    lut = np.zeros(256, dtype=np.uint8)
    for cid in reflection_ids:
        if 0 <= int(cid) < 256:
            lut[int(cid)] = 3
    for cid in glass_ids:
        if 0 <= int(cid) < 256:
            lut[int(cid)] = 1
    for cid in physical_obstacle_ids:
        if 0 <= int(cid) < 256:
            lut[int(cid)] = 2
    return lut


@lru_cache(maxsize=64)
def _class_id_lut(class_ids: frozenset[int]) -> np.ndarray:
    """256-entry bool LUT replacing slow per-frame np.isin on uint8 semantic label maps."""
    lut = np.zeros(256, dtype=bool)
    for cid in class_ids:
        if 0 <= int(cid) < 256:
            lut[int(cid)] = True
    return lut


def _match_class_ids(labels: np.ndarray, class_ids: frozenset[int]) -> np.ndarray:
    if not class_ids:
        return np.zeros(labels.shape, dtype=bool)
    if len(class_ids) == 1:
        only_id = next(iter(class_ids))
        return labels == only_id
    if labels.dtype == np.uint8:
        return _class_id_lut(class_ids)[labels]
    return np.isin(labels, tuple(class_ids))


@dataclass(frozen=True)
class SemanticObject:
    class_name: str
    bbox_xyxy: tuple[int, int, int, int]
    pixel_count: int
    depth_valid_ratio: float
    median_depth_m: float | None
    near_depth_m: float | None


@dataclass(frozen=True, eq=False)
class FusionResult:
    semantics: SemanticResult
    objects: tuple[SemanticObject, ...]
    traversable_mask: np.ndarray
    semantic_obstacle_mask: np.ndarray
    semantic_unknown_mask: np.ndarray
    plan: AvoidanceResult
    waypoint_plan: WaypointPlan | None = None
    obstacle_only_mask: np.ndarray | None = None
    glass_mask: np.ndarray | None = None
    effective_depth_m: np.ndarray | None = None
    effective_valid_mask: np.ndarray | None = None
    confidence_threshold: float = 0.30


def _fit_inverse_depth_plane_irls(
    ref_u: np.ndarray,
    ref_v: np.ndarray,
    ref_z: np.ndarray,
    query_u: np.ndarray,
    query_v: np.ndarray,
    *,
    center_u: float,
    center_v: float,
    scale: float,
    ridge_u: float = 0.005,
    ridge_v: float = 0.04,
    iterations: int = 4,
) -> np.ndarray:
    """Fit a ridge-regularized Huber IRLS inverse-depth plane 1/Z = w0 + a*u' + b*v' + d."""
    inv_z = 1.0 / np.maximum(ref_z.astype(np.float64), 1e-3)
    w0 = float(np.median(inv_z))
    if ref_z.size < 6:
        return np.full(query_u.shape, 1.0 / max(w0, 1e-4), dtype=np.float32)

    if ref_z.size > 512:
        step = max(1, ref_z.size // 512)
        ref_u = ref_u[::step]
        ref_v = ref_v[::step]
        inv_z = inv_z[::step]

    inv_scale = 1.0 / max(float(scale), 32.0)
    u_n = (ref_u.astype(np.float64) - center_u) * inv_scale
    v_n = (ref_v.astype(np.float64) - center_v) * inv_scale
    design = np.column_stack((u_n, v_n, np.ones_like(u_n)))
    target = inv_z - w0
    n_pts = float(design.shape[0])
    # Scale ridge prior with sample count so regularization stays consistent across component sizes.
    reg = np.diag([ridge_u * n_pts, ridge_v * n_pts, 1e-6 * n_pts])

    weights = np.ones(design.shape[0], dtype=np.float64)
    params = np.zeros(3, dtype=np.float64)
    for _ in range(iterations):
        weighted_design = design * weights[:, None]
        lhs = weighted_design.T @ design + reg
        rhs = weighted_design.T @ target
        try:
            params = np.linalg.solve(lhs, rhs)
        except np.linalg.LinAlgError:
            params = np.zeros(3, dtype=np.float64)
            break
        residual = design @ params - target
        abs_res = np.abs(residual)
        mad = float(np.median(abs_res))
        delta = max(0.04, 1.5 * 1.4826 * mad)
        weights = np.where(abs_res <= delta, 1.0, delta / np.maximum(abs_res, 1e-9))

    qu_n = (query_u.astype(np.float64) - center_u) * inv_scale
    qv_n = (query_v.astype(np.float64) - center_v) * inv_scale
    pred_inv_z = w0 + params[0] * qu_n + params[1] * qv_n + params[2]
    pred_z = 1.0 / np.maximum(pred_inv_z, 1e-4)
    return pred_z.astype(np.float32)


def reconstruct_glass_depth(
    depth_m: np.ndarray,
    valid_mask: np.ndarray,
    glass_mask: np.ndarray | None,
    *,
    exclude_mask: np.ndarray | None = None,
    min_depth_m: float = 0.20,
    max_depth_m: float = 6.0,
    inner_margin_px: int = 4,
    ring_radii_px: tuple[int, ...] = (20, 40, 72),
    min_ref_samples: int = 24,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct glass (mirror) depth from surrounding non-glass neighborhood depths.

    Stereo matching fails on transparent/reflective underwater glass windows (producing either
    see-through far depth, mirror reflection depth, or NaN). For each connected glass region,
    this samples valid surrounding non-glass pixels (preferring pool wall/floor over foreground
    obstacles or water reflections), rejects far-water background bleed, and fits a robust
    ridge-regularized inverse-depth plane to backproject the glass at its true physical surface.
    """
    out_depth = np.array(depth_m, dtype=np.float32, copy=True)
    out_valid = (
        np.array(valid_mask, dtype=bool, copy=True)
        & np.isfinite(out_depth)
        & (out_depth > 0.0)
    )
    if glass_mask is None:
        return out_depth, out_valid

    glass = np.asarray(glass_mask, dtype=bool)
    if glass.shape != out_depth.shape:
        raise ValueError("glass_mask shape must match depth_m shape")
    if not np.any(glass):
        return out_depth, out_valid

    height, width = out_depth.shape
    base_valid = out_valid & (out_depth >= float(min_depth_m))
    preferred_pool = base_valid & ~glass
    if exclude_mask is not None:
        excl = np.asarray(exclude_mask, dtype=bool)
        if excl.shape != out_depth.shape:
            raise ValueError("exclude_mask shape must match depth_m shape")
        preferred_clean = preferred_pool & ~excl
    else:
        preferred_clean = preferred_pool

    global_fallback_z_computed = False
    global_fallback_z: float | None = None

    def _get_global_fallback() -> float | None:
        nonlocal global_fallback_z_computed, global_fallback_z
        if not global_fallback_z_computed:
            global_fallback_z_computed = True
            global_clean_near = out_depth[preferred_clean & (out_depth <= float(max_depth_m))]
            if global_clean_near.size > 0:
                global_fallback_z = float(np.median(global_clean_near))
            else:
                global_pool_near = out_depth[preferred_pool & (out_depth <= float(max_depth_m))]
                if global_pool_near.size > 0:
                    global_fallback_z = float(np.median(global_pool_near))
                else:
                    global_pool_any = out_depth[preferred_pool]
                    if global_pool_any.size > 0:
                        global_fallback_z = float(np.median(global_pool_any))
        return global_fallback_z

    num_labels, components, stats, _ = cv2.connectedComponentsWithStats(
        glass.astype(np.uint8), connectivity=8
    )
    max_pad = max(ring_radii_px) + inner_margin_px + 2 if ring_radii_px else 24

    for comp_id in range(1, num_labels):
        left = int(stats[comp_id, cv2.CC_STAT_LEFT])
        top = int(stats[comp_id, cv2.CC_STAT_TOP])
        comp_w = int(stats[comp_id, cv2.CC_STAT_WIDTH])
        comp_h = int(stats[comp_id, cv2.CC_STAT_HEIGHT])
        area = int(stats[comp_id, cv2.CC_STAT_AREA])

        y0 = max(0, top - max_pad)
        y1 = min(height, top + comp_h + max_pad)
        x0 = max(0, left - max_pad)
        x1 = min(width, left + comp_w + max_pad)

        comp_roi = components[y0:y1, x0:x1] == comp_id
        glass_roi = glass[y0:y1, x0:x1]
        depth_roi = out_depth[y0:y1, x0:x1]
        clean_roi = preferred_clean[y0:y1, x0:x1]
        pool_roi = preferred_pool[y0:y1, x0:x1]

        roi_h, roi_w = comp_roi.shape
        # Compute ring neighborhood on 2x downsampled ROI when large (4x faster EDT; IRLS caps at 512 refs anyway).
        ring_step = 2 if (roi_h >= 96 and roi_w >= 96) else 1
        if ring_step == 2:
            comp_s = comp_roi[::2, ::2]
            glass_s = glass_roi[::2, ::2]
            depth_s = depth_roi[::2, ::2]
            clean_s = clean_roi[::2, ::2]
            pool_s = pool_roi[::2, ::2]
            dist_px = cv2.distanceTransform((~comp_s).astype(np.uint8), cv2.DIST_L2, 3) * 2.0
            non_glass_s = ~glass_s
            inner_s = (dist_px <= float(inner_margin_px)) if inner_margin_px > 0 else comp_s
        else:
            comp_s = comp_roi
            depth_s = depth_roi
            clean_s = clean_roi
            pool_s = pool_roi
            dist_px = cv2.distanceTransform((~comp_roi).astype(np.uint8), cv2.DIST_L2, 3)
            non_glass_s = ~glass_roi
            inner_s = (dist_px <= float(inner_margin_px)) if inner_margin_px > 0 else comp_roi

        clean_near = clean_s & (depth_s <= float(max_depth_m))
        clean_far = clean_s & (depth_s <= float(max_depth_m) * 2.0)
        pool_near = pool_s & (depth_s <= float(max_depth_m))
        eff_min_refs = max(6, min_ref_samples // (ring_step * ring_step)) if ring_step > 1 else min_ref_samples

        ref_mask: np.ndarray | None = None
        for radius in ring_radii_px:
            outer_s = dist_px <= float(radius)
            ring = outer_s & ~inner_s & non_glass_s

            candidates = (
                ring & clean_near,
                ring & clean_far,
                ring & pool_near,
                ring & pool_s,
                outer_s & non_glass_s & pool_s,
            )
            best_cand = None
            best_count = 0
            for cand in candidates:
                cnt = int(np.count_nonzero(cand))
                if cnt >= eff_min_refs:
                    best_cand = cand
                    best_count = cnt
                    break
                if cnt > best_count:
                    best_cand = cand
                    best_count = cnt
            if best_cand is not None and best_count >= eff_min_refs:
                ref_mask = best_cand
                break
            if best_cand is not None and best_count > 0:
                ref_mask = best_cand

        gv_roi, gu_roi = np.nonzero(comp_roi)
        if ref_mask is None or not np.any(ref_mask):
            fb_z = _get_global_fallback()
            if fb_z is not None:
                out_depth[y0:y1, x0:x1][comp_roi] = np.float32(fb_z)
                out_valid[y0:y1, x0:x1][comp_roi] = True
            continue

        rv_s, ru_s = np.nonzero(ref_mask)
        ref_z = depth_s[rv_s, ru_s].astype(np.float32)
        rv_roi = rv_s * ring_step
        ru_roi = ru_s * ring_step

        # Reject far-water background bleed when the ring spans a large depth discontinuity.
        if ref_z.size >= 16:
            p25, p50, p85 = np.percentile(ref_z, [25.0, 50.0, 85.0])
            if p85 > p25 * 1.80:
                cutoff = max(float(p50) * 1.35, float(p25) * 1.65)
                inlier = ref_z <= cutoff
                if int(np.count_nonzero(inlier)) >= min(min_ref_samples, max(6, ref_z.size // 3)):
                    rv_roi = rv_roi[inlier]
                    ru_roi = ru_roi[inlier]
                    ref_z = ref_z[inlier]

        if area < 16 or ref_z.size < 6:
            pred_z = np.full(gv_roi.shape, float(np.median(ref_z)), dtype=np.float32)
        else:
            p10, p90 = np.percentile(ref_z, [10.0, 90.0])
            z_lo = max(float(min_depth_m), float(p10) * 0.85)
            z_hi = max(z_lo, min(float(max_depth_m) * 2.0, float(p90) * 1.15))
            center_u = float(left - x0) + 0.5 * float(comp_w)
            center_v = float(top - y0) + 0.5 * float(comp_h)
            scale = float(max(comp_w, comp_h, 32))
            pred_z = _fit_inverse_depth_plane_irls(
                ru_roi,
                rv_roi,
                ref_z,
                gu_roi,
                gv_roi,
                center_u=center_u,
                center_v=center_v,
                scale=scale,
            )
            pred_z = np.clip(pred_z, z_lo, z_hi).astype(np.float32)

        out_depth[y0:y1, x0:x1][gv_roi, gu_roi] = pred_z
        out_valid[y0:y1, x0:x1][gv_roi, gu_roi] = True

    return out_depth, out_valid


def fuse_semantic_depth(
    depth: StereoDepth,
    semantics: SemanticResult,
    planner: ColumnAvoidancePlanner,
    *,
    fx: float,
    cx: float,
    fy: float | None = None,
    cy: float | None = None,
    confidence_threshold: float = 0.30,
    min_component_pixels: int = 32,
    obstacle_class_ids: frozenset[int] | None = None,
    glass_class_ids: frozenset[int] | None = None,
    waypoint_planner: RGBDWaypointPlanner | None = None,
    prev_heading_rad: float | None = None,
    left_rgb: np.ndarray | None = None,
    extract_objects: bool = True,
) -> FusionResult:
    """Fuse raw semantic predictions with stereo depth, glass neighborhood depth, and avoidance."""
    if not 0 <= confidence_threshold <= 1 or min_component_pixels < 1:
        raise ValueError("Invalid semantic confidence or component size threshold")
    semantics.validate(depth.depth_m.shape)
    class_names = semantics.class_names
    resolved_obstacle_ids = (
        resolve_default_detection_ids(class_names)
        if obstacle_class_ids is None
        else frozenset(obstacle_class_ids)
    )
    if not resolved_obstacle_ids or not resolved_obstacle_ids <= set(range(1, len(class_names))):
        raise ValueError("Detection classes must be valid foreground class IDs")

    resolved_glass_ids = (
        resolve_glass_class_ids(class_names) & resolved_obstacle_ids
        if glass_class_ids is None
        else frozenset(glass_class_ids) & resolved_obstacle_ids
    )
    physical_obstacle_ids = resolved_obstacle_ids - resolved_glass_ids
    reflection_ids = resolve_reflection_class_ids(class_names)

    confident = semantics.confidence >= confidence_threshold
    raw_valid = depth.valid_mask & np.isfinite(depth.depth_m) & (depth.depth_m > 0)

    # Single-pass 256-entry role LUT lookup (0=bg, 1=glass, 2=obstacle, 3=reflection).
    if semantics.labels.dtype == np.uint8:
        roles = _role_lut(physical_obstacle_ids, resolved_glass_ids, reflection_ids)[semantics.labels]
        obstacle_only_mask = confident & (roles == 2)
        glass_mask = confident & (roles == 1)
        has_glass = bool(np.any(glass_mask))
        exclude_for_glass = (obstacle_only_mask | (confident & (roles == 3))) if (has_glass and reflection_ids) else obstacle_only_mask
    else:
        obstacle_only_mask = confident & _match_class_ids(semantics.labels, physical_obstacle_ids)
        glass_mask = confident & _match_class_ids(semantics.labels, resolved_glass_ids)
        has_glass = bool(np.any(glass_mask))
        if has_glass and reflection_ids:
            exclude_for_glass = obstacle_only_mask | (confident & _match_class_ids(semantics.labels, reflection_ids))
        else:
            exclude_for_glass = obstacle_only_mask
    semantic_obstacle = obstacle_only_mask | glass_mask
    semantic_unknown = (semantics.labels == 0) | ~confident

    if has_glass:
        effective_depth_m, effective_valid_mask = reconstruct_glass_depth(
            depth.depth_m,
            raw_valid,
            glass_mask,
            exclude_mask=exclude_for_glass,
        )
    else:
        effective_depth_m = depth.depth_m
        effective_valid_mask = raw_valid

    nav_valid = raw_valid & ~semantic_obstacle
    plan = planner.plan(depth.depth_m, fx=fx, cx=cx, valid_mask=nav_valid)
    height, _ = depth.depth_m.shape
    resolved_fy = fx if fy is None else fy
    resolved_cy = (height - 1) / 2.0 if cy is None else cy
    active_waypoint_planner = waypoint_planner or RGBDWaypointPlanner()
    waypoint_plan = active_waypoint_planner.plan(
        effective_depth_m,
        effective_valid_mask,
        fx=fx,
        fy=resolved_fy,
        cx=cx,
        cy=resolved_cy,
        obstacle_mask=obstacle_only_mask if physical_obstacle_ids else semantic_obstacle,
        glass_mask=glass_mask if has_glass else None,
        prev_heading_rad=prev_heading_rad,
        left_rgb=left_rgb,
    )

    traversable = nav_valid.copy()
    traversable[:plan.roi_start_row] = False
    traversable[:, plan.occupied_columns | plan.unknown_columns] = False

    objects: list[SemanticObject] = []
    if extract_objects and np.any(semantic_obstacle):
        # O(N) bincount avoids full O(N log N) np.unique sort over tens of thousands of pixels.
        obs_label_vals = semantics.labels[semantic_obstacle]
        present_ids = set(int(v) for v in np.flatnonzero(np.bincount(obs_label_vals, minlength=len(class_names))))
        for class_id in sorted(resolved_obstacle_ids & present_ids):
            mask = ((semantics.labels == class_id) & confident).astype(np.uint8)
            bx, by, bw, bh = cv2.boundingRect(mask)
            if bw * bh < min_component_pixels:
                continue
            sub_mask = mask[by : by + bh, bx : bx + bw]
            count, components, stats, _ = cv2.connectedComponentsWithStats(sub_mask, connectivity=8)
            for component_id in range(1, count):
                c_left, c_top, width, comp_h, area = (int(value) for value in stats[component_id])
                if area < min_component_pixels:
                    continue
                left = bx + c_left
                top = by + c_top
                y1 = top + comp_h
                x1 = left + width
                comp_crop = components[c_top : c_top + comp_h, c_left : c_left + width] == component_id
                valid_crop = effective_valid_mask[top:y1, left:x1]
                ranges = effective_depth_m[top:y1, left:x1][comp_crop & valid_crop]
                if ranges.size:
                    sample_ranges = ranges[:: max(1, ranges.size // 2048)] if ranges.size > 4096 else ranges
                    near_val, median_val = np.percentile(sample_ranges, (10.0, 50.0))
                    near_depth_m: float | None = float(near_val)
                    median_depth_m: float | None = float(median_val)
                else:
                    near_depth_m = None
                    median_depth_m = None
                objects.append(
                    SemanticObject(
                        class_name=class_names[class_id],
                        bbox_xyxy=(left, top, x1, y1),
                        pixel_count=area,
                        depth_valid_ratio=float(ranges.size / area),
                        median_depth_m=median_depth_m,
                        near_depth_m=near_depth_m,
                    )
                )
    return FusionResult(
        semantics=semantics,
        objects=tuple(objects),
        traversable_mask=traversable,
        semantic_obstacle_mask=semantic_obstacle,
        semantic_unknown_mask=semantic_unknown,
        plan=plan,
        waypoint_plan=waypoint_plan,
        obstacle_only_mask=obstacle_only_mask,
        glass_mask=glass_mask,
        effective_depth_m=effective_depth_m,
        effective_valid_mask=effective_valid_mask,
        confidence_threshold=float(confidence_threshold),
    )
