"""Shared depth colormap and HUD drawing helpers."""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np


_BACKGROUND = (26, 21, 17)
_FOOTER = (34, 28, 23)
_UNAVAILABLE = (41, 36, 34)
_DIVIDER = (74, 65, 53)
_TEXT = (249, 247, 239)
_TEXT_MUTED = (186, 174, 158)
_ACCENT = (224, 202, 88)
_WARNING = (100, 192, 250)
_NEAR_COLOR_INDEX = 226
_FAR_COLOR_INDEX = 20


def _label(
    canvas: np.ndarray,
    label: str,
    origin: tuple[int, int],
    *,
    scale: float = 0.54,
    color: tuple[int, int, int] = _TEXT,
    bold: bool = False,
    right_aligned: bool = False,
) -> None:
    font = cv2.FONT_HERSHEY_DUPLEX if bold else cv2.FONT_HERSHEY_SIMPLEX
    if right_aligned:
        width = cv2.getTextSize(label, font, scale, 1)[0][0]
        origin = (origin[0] - width, origin[1])
    cv2.putText(canvas, label, origin, font, scale, color, 1, cv2.LINE_AA)


def _colored_depth(
    depth_m: np.ndarray, valid: np.ndarray, display_max_m: float
) -> np.ndarray:
    depth_fraction = np.clip(depth_m, 0, display_max_m) / display_max_m
    color_index = np.full(depth_m.shape, _FAR_COLOR_INDEX, dtype=np.uint8)
    color_index[valid] = (
        _NEAR_COLOR_INDEX - (_NEAR_COLOR_INDEX - _FAR_COLOR_INDEX) * depth_fraction[valid]
    )
    depth_panel = cv2.applyColorMap(color_index, cv2.COLORMAP_TURBO)
    depth_panel[~valid] = _UNAVAILABLE
    return depth_panel


@lru_cache(maxsize=8)
def _color_scale(width: int) -> np.ndarray:
    indices = np.linspace(_NEAR_COLOR_INDEX, _FAR_COLOR_INDEX, width, dtype=np.uint8)
    return cv2.applyColorMap(indices.reshape(1, width), cv2.COLORMAP_TURBO)
