"""Overlay multi-class semantic masks, reprojected 3D waypoints, and heading on RGB and depth."""

from __future__ import annotations

from math import degrees

import cv2
import numpy as np

from algorithms.waypoint_planner import WaypointPlan
from segmentation.base import class_color_bgr, class_display_name
from segmentation.pipeline import PerceptionResult
from visualization.depth_report import _colored_depth


OBSTACLE_MASK_COLOR = (30, 110, 255)
GLASS_MASK_COLOR = (220, 85, 215)
TRAJECTORY_COLOR = (95, 255, 165)
TRAJECTORY_OUTLINE = (16, 40, 28)
WAYPOINT_FILL = (90, 245, 255)
NEAREST_WAYPOINT_FILL = (220, 90, 255)
WAYPOINT_BORDER = (255, 255, 255)
OBJECT_DEPTH_MAX_M = 5.0
MIN_DEPTH_PIXELS = 12
MIN_DEPTH_RATIO = 0.10


def _draw_reprojected_waypoints(panel: np.ndarray, waypoint_plan: WaypointPlan | None) -> None:
    if waypoint_plan is None or waypoint_plan.heading_rad is None:
        return
    height, width = panel.shape[:2]
    traj_uv = waypoint_plan.trajectory_uv
    if traj_uv.shape[0] >= 2:
        points = np.rint(traj_uv).astype(np.int32)
        in_bounds = (
            (points[:, 0] >= -width)
            & (points[:, 0] <= width * 2)
            & (points[:, 1] >= -height)
            & (points[:, 1] <= height * 2)
        )
        valid_points = points[in_bounds]
        if valid_points.shape[0] >= 2:
            polyline = valid_points.reshape(-1, 1, 2)
            cv2.polylines(panel, [polyline], False, TRAJECTORY_OUTLINE, 5, cv2.LINE_AA)
            cv2.polylines(panel, [polyline], False, TRAJECTORY_COLOR, 2, cv2.LINE_AA)
            tail = tuple(int(value) for value in valid_points[-2])
            tip = tuple(int(value) for value in valid_points[-1])
            if tail != tip:
                cv2.arrowedLine(panel, tail, tip, TRAJECTORY_OUTLINE, 5, cv2.LINE_AA, tipLength=0.55)
                cv2.arrowedLine(panel, tail, tip, TRAJECTORY_COLOR, 2, cv2.LINE_AA, tipLength=0.55)

    waypoints = waypoint_plan.waypoints
    for index, waypoint in enumerate(waypoints):
        if waypoint.u_px is None or waypoint.v_px is None:
            continue
        center_u = int(round(waypoint.u_px))
        center_v = int(round(waypoint.v_px))
        if not (0 <= center_u < width and 0 <= center_v < height):
            continue
        radius = int(np.clip(round(8.5 / max(waypoint.z_m, 0.45)), 4, 9))
        is_first = index == 0
        is_goal = index == len(waypoints) - 1
        fill_color = NEAREST_WAYPOINT_FILL if is_first else WAYPOINT_FILL
        if is_goal:
            cv2.circle(panel, (center_u, center_v), radius + 4, TRAJECTORY_OUTLINE, 2, cv2.LINE_AA)
            cv2.circle(panel, (center_u, center_v), radius + 3, TRAJECTORY_COLOR, 2, cv2.LINE_AA)
        if is_first:
            cv2.circle(panel, (center_u, center_v), radius + 3, NEAREST_WAYPOINT_FILL, 1, cv2.LINE_AA)
        cv2.circle(panel, (center_u, center_v), radius + 1, TRAJECTORY_OUTLINE, -1, cv2.LINE_AA)
        cv2.circle(panel, (center_u, center_v), radius, fill_color, -1, cv2.LINE_AA)
        cv2.circle(panel, (center_u, center_v), radius, WAYPOINT_BORDER, 1, cv2.LINE_AA)
        if (is_first or is_goal) and height >= 120 and width >= 200:
            label = f"{'WP0' if is_first else 'Goal'} Z={waypoint.z_m:.1f}m"
            text_w = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)[0][0]
            # Put the endpoints on opposite sides to separate dense projected paths.
            text_x = center_u + radius + 6 if is_first else center_u - radius - text_w - 6
            text_x = min(max(text_x, 8), width - text_w - 8)
            text_y = min(max(center_v + (16 if is_first else -12), 18), height - 70)
            cv2.putText(panel, label, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.44, TRAJECTORY_OUTLINE, 3, cv2.LINE_AA)
            cv2.putText(panel, label, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.44, WAYPOINT_BORDER, 1, cv2.LINE_AA)


def _draw_top_left_heading(panel: np.ndarray, heading_rad: float | None) -> None:
    height, width = panel.shape[:2]
    if height < 48 or width < 140:
        return
    if heading_rad is None:
        heading_text = "Heading: N/A"
        accent_color = (160, 160, 255)
    else:
        heading_deg = degrees(heading_rad)
        if abs(heading_deg) < 0.05:
            heading_deg = 0.0
        if heading_deg > 1.0:
            direction = "RIGHT"
        elif heading_deg < -1.0:
            direction = "LEFT"
        else:
            direction = "STRAIGHT"
        heading_text = f"Heading: {heading_deg:+.1f} deg ({direction})"
        accent_color = (110, 255, 180)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.62 if width >= 480 else 0.45
    thickness = 2 if width >= 480 else 1
    (text_w, text_h), baseline = cv2.getTextSize(heading_text, font, font_scale, thickness)
    pad_x, pad_y = 10, 8
    box_x1, box_y1 = 10, 10
    box_x2 = min(width - 6, box_x1 + text_w + pad_x * 2)
    box_y2 = min(height - 6, box_y1 + text_h + baseline + pad_y * 2)
    roi = panel[box_y1:box_y2, box_x1:box_x2]
    if roi.size > 0:
        backdrop = np.full_like(roi, (18, 22, 26))
        panel[box_y1:box_y2, box_x1:box_x2] = cv2.addWeighted(roi, 0.30, backdrop, 0.70, 0)
        cv2.rectangle(panel, (box_x1, box_y1), (box_x2 - 1, box_y2 - 1), accent_color, 1, cv2.LINE_AA)
    text_origin = (box_x1 + pad_x, box_y1 + pad_y + text_h)
    cv2.putText(panel, heading_text, text_origin, font, font_scale, accent_color, thickness, cv2.LINE_AA)


def _draw_bottom_class_legend(
    panel: np.ndarray,
    present_items: list[tuple[tuple[int, int, int], str]],
) -> None:
    height, width = panel.shape[:2]
    if not present_items or height < 80 or width < 160:
        return
    bar_h = 24
    y0 = height - bar_h
    roi = panel[y0:height, :]
    backdrop = np.full_like(roi, (18, 22, 26))
    panel[y0:height, :] = cv2.addWeighted(roi, 0.25, backdrop, 0.75, 0)
    lx = 8
    ly = height - 7
    for color_bgr, label in present_items:
        (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)
        if lx + tw + 20 > width - 4:
            break
        cv2.rectangle(panel, (lx, ly - 9), (lx + 9, ly), color_bgr, -1)
        cv2.rectangle(panel, (lx, ly - 9), (lx + 9, ly), (220, 225, 232), 1)
        cv2.putText(
            panel,
            label,
            (lx + 13, ly),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            (230, 235, 240),
            1,
            cv2.LINE_AA,
        )
        lx += tw + 20


def _region_depth_label(
    display_name: str,
    region: np.ndarray,
    depth: np.ndarray,
    valid: np.ndarray,
    *,
    estimated: bool = False,
    min_depth_pixels: int = MIN_DEPTH_PIXELS,
    min_depth_ratio: float = MIN_DEPTH_RATIO,
) -> str:
    """Return median camera-forward Z, or N/A when valid support is too small."""
    usable = region & valid & np.isfinite(depth) & (depth > 0)
    count = int(np.count_nonzero(usable))
    support = max(min_depth_pixels, int(np.ceil(np.count_nonzero(region) * min_depth_ratio)))
    value = f"{float(np.median(depth[usable])):.2f}m" if count >= support else "N/A"
    return f"{display_name} Z={value}" + (" (est.)" if estimated and value != "N/A" else "")


def _draw_region_labels(
    panel: np.ndarray,
    class_mask: np.ndarray,
    display_name: str,
    color_bgr: tuple[int, int, int],
    *,
    min_area: float,
    depth: np.ndarray | None = None,
    valid: np.ndarray | None = None,
    estimated: bool = False,
) -> None:
    """Draw one label per connected component, optionally including median depth."""
    height, width = panel.shape[:2]
    count, components, stats, _ = cv2.connectedComponentsWithStats(class_mask.astype(np.uint8), 8)
    font, scale = cv2.FONT_HERSHEY_SIMPLEX, 0.45
    for component_id in range(1, count):
        area = int(stats[component_id, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x = int(stats[component_id, cv2.CC_STAT_LEFT])
        y = int(stats[component_id, cv2.CC_STAT_TOP])
        region = components == component_id
        label = (
            _region_depth_label(display_name, region, depth, valid, estimated=estimated)
            if depth is not None and valid is not None
            else display_name
        )
        (text_w, text_h), baseline = cv2.getTextSize(label, font, scale, 1)
        box_w, box_h = text_w + 8, text_h + baseline + 6
        if width < box_w or height < box_h:
            continue
        x = min(max(x, 0), width - box_w)
        max_y = max(0, height - box_h - 40) if height >= 180 else height - box_h
        y = min(max(y - box_h, 50 if height >= 180 else 0), max_y)
        cv2.rectangle(panel, (x, y), (x + box_w - 1, y + box_h - 1), color_bgr, -1)
        cv2.rectangle(panel, (x, y), (x + box_w - 1, y + box_h - 1), (25, 25, 25), 1)
        luminance = 0.114 * color_bgr[0] + 0.587 * color_bgr[1] + 0.299 * color_bgr[2]
        text_color = (15, 15, 15) if luminance > 150 else (255, 255, 255)
        cv2.putText(panel, label, (x + 4, y + text_h + 3), font, scale, text_color, 1, cv2.LINE_AA)


def render_rgb_waypoint_debug(result: PerceptionResult) -> np.ndarray:
    """Render RGB with semantic contours, object Z labels, and planned waypoints."""
    semantics = result.fusion.semantics
    labels = semantics.labels
    confidence = semantics.confidence
    class_names = semantics.class_names
    conf_thresh = float(result.fusion.confidence_threshold)
    left = result.depth.left.copy()

    confident_fg = (labels > 0) & (labels < len(class_names)) & (confidence >= conf_thresh)
    palette = np.array([class_color_bgr(name, cid) for cid, name in enumerate(class_names)], dtype=np.float32)
    if np.any(confident_fg):
        left[confident_fg] = np.clip(
            left[confident_fg].astype(np.float32) * 0.55
            + palette[labels[confident_fg]] * 0.45,
            0,
            255,
        ).astype(np.uint8)

    depth = result.fusion.effective_depth_m
    valid = result.fusion.effective_valid_mask
    depth = result.depth.depth_m if depth is None else depth
    valid = result.depth.valid_mask if valid is None else valid
    valid = valid & np.isfinite(depth) & (depth > 0)
    obstacle_mask = result.fusion.obstacle_only_mask
    if obstacle_mask is None:
        obstacle_mask = result.fusion.semantic_obstacle_mask
    glass_mask = result.fusion.glass_mask

    present_legend: list[tuple[tuple[int, int, int], str]] = []
    min_component_px = 25 if min(left.shape[:2]) >= 120 else 4
    for cid in range(1, len(class_names)):
        cls_mask = (labels == cid) & confident_fg
        if int(np.count_nonzero(cls_mask)) < min_component_px:
            continue
        color_bgr = class_color_bgr(class_names[cid], cid)
        contours, _ = cv2.findContours(
            cls_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(left, contours, -1, color_bgr, 1, cv2.LINE_AA)
        display_name = class_display_name(class_names[cid])
        is_glass = glass_mask is not None and bool(np.any(cls_mask & glass_mask))
        is_obstacle = obstacle_mask is not None and bool(np.any(cls_mask & obstacle_mask))
        show_depth = is_obstacle or is_glass
        _draw_region_labels(
            left,
            cls_mask,
            display_name,
            color_bgr,
            min_area=min_component_px,
            depth=depth if show_depth else None,
            valid=valid if show_depth else None,
            estimated=is_glass,
        )
        present_legend.append((color_bgr, display_name))

    waypoint_plan = result.fusion.waypoint_plan
    heading_rad = (
        waypoint_plan.heading_rad
        if waypoint_plan is not None
        else result.fusion.plan.heading_rad
    )
    _draw_reprojected_waypoints(left, waypoint_plan)
    _draw_top_left_heading(left, heading_rad)
    _draw_bottom_class_legend(left, present_legend)
    return left


def render_semantic_depth(
    result: PerceptionResult,
    *,
    domain_validated: bool = False,
    geometry_verified: bool = False,
) -> np.ndarray:
    height, width = result.depth.depth_m.shape
    left = render_rgb_waypoint_debug(result)

    eff_depth = (
        result.fusion.effective_depth_m
        if result.fusion.effective_depth_m is not None
        else result.depth.depth_m
    )
    eff_valid = (
        result.fusion.effective_valid_mask
        if result.fusion.effective_valid_mask is not None
        else result.depth.valid_mask
    )
    depth = _colored_depth(eff_depth, eff_valid, 5.0)

    obs_mask = (
        result.fusion.obstacle_only_mask
        if result.fusion.obstacle_only_mask is not None
        else result.fusion.semantic_obstacle_mask
    )
    glass_mask = result.fusion.glass_mask

    if obs_mask is not None and np.any(obs_mask):
        obs_col = np.array(OBSTACLE_MASK_COLOR, dtype=np.float32)
        depth[obs_mask] = np.clip(
            depth[obs_mask].astype(np.float32) * 0.55 + obs_col * 0.45,
            0,
            255,
        ).astype(np.uint8)
        contours, _ = cv2.findContours(
            obs_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(depth, contours, -1, OBSTACLE_MASK_COLOR, 1, cv2.LINE_AA)

    if glass_mask is not None and np.any(glass_mask):
        glass_col = np.array(GLASS_MASK_COLOR, dtype=np.float32)
        depth[glass_mask] = np.clip(
            depth[glass_mask].astype(np.float32) * 0.50 + glass_col * 0.50,
            0,
            255,
        ).astype(np.uint8)
        contours, _ = cv2.findContours(
            glass_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(depth, contours, -1, GLASS_MASK_COLOR, 1, cv2.LINE_AA)

    waypoint_plan = result.fusion.waypoint_plan
    _draw_reprojected_waypoints(depth, waypoint_plan)

    if waypoint_plan is not None and waypoint_plan.heading_rad is not None:
        heading_deg = degrees(waypoint_plan.heading_rad)
        if abs(heading_deg) < 0.05:
            heading_deg = 0.0
        status = (
            f"3D WAYPOINTS: {len(waypoint_plan.waypoints)} | "
            f"HEADING {heading_deg:+.1f} deg (right positive) | "
            f"REACH {waypoint_plan.free_reach_m:.2f}m | "
            f"CLEARANCE {waypoint_plan.min_clearance_m:+.2f}m | MODE {waypoint_plan.mode}"
        )
    else:
        status = "3D WAYPOINTS: N/A (insufficient valid RGB-D input)"
    canvas = np.full((height + 116, width * 2, 3), (24, 24, 24), dtype=np.uint8)
    canvas[34:height + 34] = np.hstack((left, depth))
    lines = [
        (f"FRAME {result.frame_id} | RGB + MULTI-CLASS SEMANTICS + 3D WAYPOINTS", (10, 23)),
        ("LITEANYSTEREO V2-M + GLASS NEIGHBORHOOD DEPTH + 3D WAYPOINTS", (width + 10, 23)),
        (status, (10, height + 55)),
        (
            f"Depth {result.depth_ms:.1f}ms | Sem {result.segmentation_ms:.1f}ms | "
            f"Total {result.total_ms:.1f}ms | Conf >= {result.fusion.confidence_threshold:.2f} | "
            f"Orange=Obstacle Magenta=Glass",
            (10, height + 77),
        ),
        (
            f"Raw {len(result.fusion.semantics.class_names)}-class semantic output | "
            f"Domain validated: {domain_validated} | Geometry verified: {geometry_verified}",
            (10, height + 100),
        ),
    ]
    for text, origin in lines:
        cv2.putText(canvas, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 230, 230), 1)
    return canvas
