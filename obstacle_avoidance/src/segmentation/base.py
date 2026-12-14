"""Semantic labels, palettes, and role resolvers shared by models, fusion, and visualization."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


CLASS_NAMES: tuple[str, ...] = (
    "background",
    "floor",
    "reflection",
    "mirror",
    "door",
    "coral",
    "mountain",
    "circle",
    "aruco",
    "camera",
    "硅胶样机",
    "产品样机",
)

CLASS_DISPLAY_NAMES: tuple[str, ...] = (
    "background",
    "floor",
    "reflection",
    "mirror",
    "door",
    "coral",
    "mountain",
    "circle",
    "aruco",
    "camera",
    "silicone_bot",
    "product_bot",
)

CLASS_PALETTE_BGR: tuple[tuple[int, int, int], ...] = (
    (24, 28, 34),     # 0 background
    (70, 210, 110),   # 1 floor
    (215, 200, 45),   # 2 reflection
    (220, 85, 215),   # 3 mirror (glass)
    (245, 150, 45),   # 4 door
    (35, 95, 255),    # 5 coral
    (30, 155, 255),   # 6 mountain
    (80, 245, 255),   # 7 circle
    (40, 255, 195),   # 8 aruco
    (225, 225, 235),  # 9 camera
    (200, 125, 255),  # 10 硅胶样机
    (110, 210, 255),  # 11 产品样机
)

LEGACY_3CLASS_NAMES: tuple[str, ...] = ("background", "glass", "obstacle")

GLASS_CLASS_NAMES: tuple[str, ...] = ("mirror",)
OBSTACLE_ONLY_CLASS_NAMES: tuple[str, ...] = (
    "door",
    "coral",
    "mountain",
    "circle",
    "硅胶样机",
    "产品样机",
)
DETECTION_CLASS_NAMES: tuple[str, ...] = GLASS_CLASS_NAMES + OBSTACLE_ONLY_CLASS_NAMES

_DISPLAY_NAME_MAP: dict[str, str] = {
    **dict(zip(CLASS_NAMES, CLASS_DISPLAY_NAMES)),
    "glass": "glass",
    "obstacle": "obstacle",
}

_COLOR_BGR_MAP: dict[str, tuple[int, int, int]] = {
    **dict(zip(CLASS_NAMES, CLASS_PALETTE_BGR)),
    "glass": (220, 85, 215),
    "obstacle": (30, 110, 255),
}

_FALLBACK_PALETTE_BGR: tuple[tuple[int, int, int], ...] = CLASS_PALETTE_BGR

TRAVERSABLE_CLASS_IDS: frozenset[int] = frozenset({1})
REFLECTION_CLASS_IDS: frozenset[int] = frozenset({2})
GLASS_CLASS_IDS: frozenset[int] = frozenset({3})
OBSTACLE_ONLY_CLASS_IDS: frozenset[int] = frozenset({4, 5, 6, 7, 10, 11})
OBSTACLE_CLASS_IDS: frozenset[int] = GLASS_CLASS_IDS | OBSTACLE_ONLY_CLASS_IDS


def class_display_name(class_name: str) -> str:
    """Return an OpenCV-safe ASCII label for a raw semantic class name."""
    return _DISPLAY_NAME_MAP.get(class_name, class_name)


def class_color_bgr(class_name: str, class_id: int = 0) -> tuple[int, int, int]:
    """Return the canonical BGR visualization color for a semantic class."""
    if class_name in _COLOR_BGR_MAP:
        return _COLOR_BGR_MAP[class_name]
    return _FALLBACK_PALETTE_BGR[int(class_id) % len(_FALLBACK_PALETTE_BGR)]


def resolve_class_ids(
    class_names: Sequence[str], target_names: Sequence[str]
) -> frozenset[int]:
    """Resolve class names to integer IDs in ``class_names``, raising on unknown names."""
    index_map = {str(name): idx for idx, name in enumerate(class_names)}
    resolved: set[int] = set()
    for name in target_names:
        key = str(name)
        if key not in index_map:
            raise ValueError(
                f"Unknown semantic class {key!r}; available classes: {tuple(class_names)}"
            )
        resolved.add(index_map[key])
    return frozenset(resolved)


def resolve_default_detection_ids(class_names: Sequence[str]) -> frozenset[int]:
    """Resolve default obstacle + glass detection IDs for 12-class or legacy 3-class schemas."""
    defaults = set(DETECTION_CLASS_NAMES) | {"glass", "obstacle"}
    return frozenset(
        idx for idx, name in enumerate(class_names) if idx > 0 and str(name) in defaults
    )


def resolve_glass_class_ids(
    class_names: Sequence[str],
    glass_names: Sequence[str] | None = None,
) -> frozenset[int]:
    """Resolve glass/mirror class IDs in ``class_names``."""
    if glass_names is not None:
        return resolve_class_ids(class_names, glass_names)
    candidates = set(GLASS_CLASS_NAMES) | {"glass"}
    return frozenset(
        idx for idx, name in enumerate(class_names) if idx > 0 and str(name) in candidates
    )


def resolve_reflection_class_ids(class_names: Sequence[str]) -> frozenset[int]:
    """Resolve water-surface reflection class IDs in ``class_names``."""
    return frozenset(
        idx for idx, name in enumerate(class_names) if idx > 0 and str(name) == "reflection"
    )


@dataclass(frozen=True, eq=False)
class SemanticResult:
    labels: np.ndarray
    confidence: np.ndarray
    class_names: tuple[str, ...] = CLASS_NAMES

    def validate(self, shape: tuple[int, int]) -> None:
        if self.labels.shape != shape or self.confidence.shape != shape:
            raise ValueError("Semantic labels and confidence must match rectified depth H x W")
        if not np.issubdtype(self.labels.dtype, np.integer):
            raise ValueError("Semantic labels must be integer class IDs")
        if not self.class_names:
            raise ValueError("Semantic class_names must be nonempty")
        if np.any((self.labels < 0) | (self.labels >= len(self.class_names))):
            raise ValueError("Unknown semantic class ID")
        if not np.isfinite(self.confidence).all() or np.any(
            (self.confidence < 0) | (self.confidence > 1)
        ):
            raise ValueError("Semantic confidence must be finite probabilities")
