"""Light-spot feature extractor used by ``main.py`` in place of the YOLO detector.

``SpotDetector`` keeps the two-step interface of ``detector.ObjectDetector``
(``detect`` then ``get_points``).  It needs neither a model file nor a GPU,
and it is the only detector of the pipeline: both the far layer (five-point
PnP) and the near layer (``near_range.NearRangeTracker``) use the spots of
its single ``detect.py`` call per frame.

Pipeline:

1. :func:`detect.detect_with_areas` finds every LED light spot in the frame
   and its core area (``spots``, ``areas``; the near layer uses both).
2. :func:`spot_selector.select_target_points` removes the mirror points (the
   reflection of the LED array in the water surface or in walls) with the
   original "bottom-most points" rule and caps the number of candidates.
3. The remaining points go to the five-point search
   (``Solver._solve_pnp_5p_search``), which tries every five-point reading
   and keeps the one with the smallest reprojection error, so no centre LED
   is chosen here.
"""

from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np

from config import (
    MIRROR_MODULE,
    SPOT_CLUSTER_EDGE_FACTOR,
    SPOT_CLUSTER_MIN_EDGE_PX,
    SPOT_MAX_CANDIDATES,
    SPOT_MIN_AREA_RATIO,
    SPOT_MIN_GROUP_AREA_RATIO,
)
from detect import detect_with_areas
from spot_selector import Selection, select_target_points

_CANDIDATE_COLOUR = (255, 0, 0)  # blue box: candidate sent to PnP (as ObjectDetector drew)
_MIRROR_COLOUR = (0, 140, 255)   # orange cross: mirror or stray spot
_CORNER_COLOUR = (0, 255, 0)     # green: corner chosen by the PnP search
_CENTRE_COLOUR = (0, 0, 255)     # red: centre LED chosen by the PnP search


class SpotDetector:
    """Finds the real target's LED spots without YOLO.

    Args:
        debug: Print how many spots were found and kept.
        remove_mirror: Override of ``config.MIRROR_MODULE``; ``None`` uses it.
    """

    def __init__(self, debug: bool = False, remove_mirror: bool | None = None) -> None:
        self.debug = debug
        self.remove_mirror = bool(MIRROR_MODULE) if remove_mirror is None else remove_mirror
        self.spots = np.zeros((0, 2))
        self.areas = np.zeros(0)
        self.selection = Selection(np.zeros(0, int), np.zeros(0, int), 0)

    def detect(self, image: np.ndarray) -> None:
        """Detects all light spots and picks the real target's candidates.

        Sets ``spots`` (every spot, brightest first), ``areas`` (their core
        areas in pixels) and ``selection``.

        Args:
            image: Input BGR image.
        """
        self.spots, self.areas = detect_with_areas(image)
        self.selection = select_target_points(
            self.spots,
            remove_mirror=self.remove_mirror,
            min_group=4,
            max_points=SPOT_MAX_CANDIDATES,
            edge_factor=SPOT_CLUSTER_EDGE_FACTOR,
            min_edge=SPOT_CLUSTER_MIN_EDGE_PX,
            areas=self.areas,
            min_spot_area_ratio=SPOT_MIN_AREA_RATIO,
            min_group_area_ratio=SPOT_MIN_GROUP_AREA_RATIO,
        )
        if self.debug:
            sel = self.selection
            print(
                f"Spots: {len(self.spots)} found, {len(sel.kept)} kept, "
                f"{len(sel.mirror)} mirror/stray, {sel.n_groups} group(s)."
            )

    def get_points(
        self,
        image: np.ndarray,
        vis_frame: np.ndarray,
    ) -> Tuple[List[Tuple[float, float]], int, np.ndarray]:
        """Returns the candidate points for PnP and an annotated frame.

        Args:
            image: Original BGR image (kept for API compatibility).
            vis_frame: Frame to draw annotations on.

        Returns:
            A tuple of:
                - points: Candidate ``(x, y)`` pixel coordinates of the real
                  target, mirror points removed, ordered top to bottom.
                - mode: 1 if there are at least five points (five-point PnP),
                  0 for exactly four, -1 if there are too few.
                - vis_frame: Annotated copy of ``vis_frame``.
        """
        sel = self.selection
        points = [(float(x), float(y)) for x, y in self.spots[sel.kept]]
        mode = 1 if len(points) >= 5 else (0 if len(points) == 4 else -1)

        vis = vis_frame.copy()
        for x, y in self.spots[sel.mirror]:
            cv2.drawMarker(
                vis, (int(round(x)), int(round(y))), _MIRROR_COLOUR,
                cv2.MARKER_TILTED_CROSS, 10, 1, cv2.LINE_AA,
            )
        for x, y in self.spots[sel.kept]:
            cx, cy = int(round(x)), int(round(y))
            cv2.rectangle(vis, (cx - 6, cy - 6), (cx + 6, cy + 6), _CANDIDATE_COLOUR, 2, cv2.LINE_AA)
        return points, mode, vis

    @staticmethod
    def draw_final_points(frame: np.ndarray, five: np.ndarray) -> np.ndarray:
        """Marks the five points the PnP search settled on.

        Args:
            frame: BGR frame to draw on (not modified).
            five: ``(5, 2)`` points in model order: top-left, top-right,
                bottom-right, bottom-left corners, then the centre LED.

        Returns:
            Annotated copy: corners numbered 1-4 and joined, the centre as 5.
        """
        vis = frame.copy()
        pts = np.round(np.asarray(five, dtype=float)).astype(int)
        cv2.polylines(vis, [pts[:4].reshape(-1, 1, 2)], True, _CORNER_COLOUR, 1, cv2.LINE_AA)
        for k, (x, y) in enumerate(pts, start=1):
            colour = _CENTRE_COLOUR if k == 5 else _CORNER_COLOUR
            if k == 5:
                cv2.circle(vis, (int(x), int(y)), 8, colour, 2, cv2.LINE_AA)
            cv2.putText(
                vis, str(k), (int(x) + 8, int(y) - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2, cv2.LINE_AA,
            )
        return vis
