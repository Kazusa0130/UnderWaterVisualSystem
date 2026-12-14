"""Render the depth and avoidance diagnostics for offline video replay."""

from __future__ import annotations

from math import degrees

import cv2
import numpy as np

from algorithms.avoidance import AvoidanceResult

_BACKGROUND = (26, 25, 21)
_TEXT = (240, 239, 227)
_FREE = (113, 195, 70)
_OCCUPIED = (57, 69, 240)
_UNKNOWN = (123, 119, 114)
_SELECTED = (69, 219, 254)


def render_preview(
    left: np.ndarray,
    depth_m: np.ndarray,
    result: AvoidanceResult,
    *,
    lookahead_m: float,
    frame_id: int,
    geometry_verified: bool,
) -> np.ndarray:
    """Return a BGR preview with the rectified left view and metric depth."""
    height, width = depth_m.shape
    top_margin, bottom_margin = 30, 26
    canvas = np.full(
        (height + top_margin + bottom_margin, width * 2, 3), _BACKGROUND, dtype=np.uint8
    )
    left_panel = canvas[top_margin:top_margin + height, :width]
    depth_panel = canvas[top_margin:top_margin + height, width:]
    left_panel[:] = left

    valid = np.isfinite(depth_m) & (depth_m > 0)
    depth_scale = np.zeros((height, width), dtype=np.uint8)
    range_m = lookahead_m * 2
    depth_scale[valid] = np.clip(1 - depth_m[valid] / range_m, 0, 1) * 255
    depth_panel[:] = cv2.applyColorMap(depth_scale, cv2.COLORMAP_TURBO)
    depth_panel[~valid] = _BACKGROUND

    roi_row = result.roi_start_row
    cv2.line(canvas, (0, top_margin + roi_row), (width * 2 - 1, top_margin + roi_row), _TEXT, 1)
    states = np.full((width, 3), _FREE, dtype=np.uint8)
    states[result.unknown_columns] = _UNKNOWN
    states[result.occupied_columns] = _OCCUPIED
    left_panel[-8:] = states
    depth_panel[-8:] = states

    selected = result.selected
    if selected is None or result.heading_rad is None:
        status = f"STOP  {result.stop_reason or 'no_safe_corridor'}"
        status_color = _OCCUPIED
    else:
        center_col = round(selected.center_col)
        panel_top = top_margin + roi_row
        panel_bottom = top_margin + height - 1
        cv2.rectangle(
            canvas,
            (selected.start_col, panel_top),
            (selected.stop_col - 1, panel_bottom),
            _SELECTED,
            1,
        )
        cv2.line(canvas, (center_col, panel_top), (center_col, panel_bottom), _SELECTED, 1)
        status = (
            f"Heading {degrees(result.heading_rad):+.1f} deg  |  "
            f"gap {selected.width_columns}/{selected.min_columns} px  |  "
            f"{selected.passage_depth_m:.2f} m"
        )
        status_color = _SELECTED

    _draw_label(canvas, f"#{frame_id}  RECTIFIED LEFT", (10, 20), _TEXT)
    _draw_label(canvas, f"DEPTH  near <= {lookahead_m:.2f} m", (width + 10, 20), _TEXT)
    footer_y = height + top_margin + 17
    _draw_label(canvas, status, (10, footer_y), status_color)
    _draw_label(canvas, "FREE", (width + 10, footer_y), _FREE)
    _draw_label(canvas, "OCCUPIED", (width + 58, footer_y), _OCCUPIED)
    _draw_label(canvas, "UNKNOWN", (width + 138, footer_y), _UNKNOWN)
    geometry = "REPLAY" if geometry_verified else "REPLAY  /  GEOMETRY UNVERIFIED"
    _draw_label(canvas, geometry, (width + 230, footer_y), _TEXT)
    return canvas


def _draw_label(
    canvas: np.ndarray,
    label: str,
    origin: tuple[int, int],
    color: tuple[int, int, int],
) -> None:
    cv2.putText(canvas, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)
