"""Close-range output built on the light spots of the same ``detect.py`` pass.

Far from the target the pose comes from the five-point PnP search
(``Solver._solve_pnp_5p_search``).  Close to it that search fails more and
more often, because LEDs leave the view, merge or are lost.  The old design
then switched to a second, threshold-based detector for the rest of the run.
Now every frame is decided on its own by two gates, and the near layer reuses
the spots (and core areas) of the frame's single ``detect.detect_with_areas``
call:

1. Five-point gate: a frame whose five-point search succeeds outputs that
   pose (mode 0).  Only frames without a five-point pose may use the near
   layer, and only after more than ``lost_frames`` of them in a row.
2. Distance gate: open while the last accepted five-point pose is nearer
   than ``close_distance_m``.  A pose is accepted when its mean reprojection
   error is at most ``max_reproj_px`` (looser poses are often wrong
   correspondences) and its distance is within ``max_jump`` (relative) of the
   previous such pose: among reflections and pool lights the search sometimes
   returns a single wrong pose far off its neighbours.

Near-layer output (mode 1), on frames where both gates are open:

- Tracked spot: the LED nearest the image centre of the last accepted close
  five-point pose, followed from frame to frame through the frames without a
  pose (nearest spot within ``gate_px``).  When it is lost, the spot nearest
  the image centre is taken instead.
- ``dx, dy`` = tracked spot minus image centre in pixels (x to the right,
  y down), ``z = sqrt(K / area)`` from the spot's core area, roll, pitch and
  yaw 0.  The ratio ``K`` (px * m^2) is ``area * z**2`` of the tracked LED on
  the last accepted close five-point pose, unless ``area_ratio`` fixes it.

The output can change between mode 0 and mode 1 from frame to frame; the
mode field says which one a message holds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

_SPOT_COLOUR = (0, 140, 255)    # orange: every detected spot
_TRACK_COLOUR = (0, 0, 255)     # red: tracked spot
_CENTRE_COLOUR = (255, 255, 255)
_TEXT_COLOUR = (0, 255, 255)


@dataclass(frozen=True)
class NearEstimate:
    """Near-layer output for one frame.

    Attributes:
        dx_px, dy_px: Tracked spot minus image centre in pixels (x right,
            y down).
        z_m: Distance estimated from the spot's core area, in meters.
        spot: Tracked spot ``(x, y)`` in pixels.
        area_px: Core area of the tracked spot in pixels.
    """

    dx_px: float
    dy_px: float
    z_m: float
    spot: Tuple[float, float]
    area_px: float


def image_centre(image_size: Tuple[int, int]) -> np.ndarray:
    """Centre ``((W - 1) / 2, (H - 1) / 2)`` of a ``(W, H)`` image.

    Pixel centres are at integer coordinates (the convention of
    ``detect.detect``), so a 640x480 image has its centre at (319.5, 239.5).
    """
    w, h = image_size
    return np.array([(w - 1) / 2.0, (h - 1) / 2.0])


class NearRangeTracker:
    """Per-frame gates and estimate of the near layer.

    Call :meth:`step` once per frame, after the frame's five-point search.

    Args:
        close_distance_m: Distance gate: five-point distance (output-frame Z)
            below which the gate opens.
        max_jump: Largest relative change of the distance between two
            confident five-point poses for the second one to move the distance
            gate.
        lost_frames: Frames in a row without a five-point pose that still
            output nothing; the next one may use the near layer.
        max_reproj_px: Largest mean reprojection error of a confident
            five-point pose.
        gate_px: Largest frame-to-frame jump of the tracked spot.
        area_ratio: Fixed ratio ``K`` in ``z = sqrt(K / area)`` (px * m^2).
            ``None`` calibrates it on the last close five-point pose.
    """

    def __init__(
        self,
        close_distance_m: float,
        max_jump: float,
        lost_frames: int,
        max_reproj_px: float,
        gate_px: float,
        area_ratio: Optional[float] = None,
    ) -> None:
        self.close_distance_m = float(close_distance_m)
        self.max_jump = float(max_jump)
        self.lost_frames = int(lost_frames)
        self.max_reproj_px = float(max_reproj_px)
        self.gate_px = float(gate_px)
        self.fixed_ratio = None if area_ratio is None else float(area_ratio)
        self.ratio: Optional[float] = self.fixed_ratio
        self.close = False  # distance gate
        self.last_z: Optional[float] = None  # distance of the last confident pose
        self.lost = 0  # frames in a row without a five-point pose
        self.spot: Optional[np.ndarray] = None  # last tracked position

    @property
    def active(self) -> bool:
        """Both gates open: the last frame passed to :meth:`step` is a near-layer frame."""
        return self.close and self.lost > self.lost_frames

    def step(
        self,
        spots: np.ndarray,
        areas: np.ndarray,
        image_size: Tuple[int, int],
        pose_z: Optional[float] = None,
        reproj_px: Optional[float] = None,
        five_points: Optional[np.ndarray] = None,
    ) -> Optional[NearEstimate]:
        """Feed one frame and return its near-layer output, if any.

        Args:
            spots: ``(N, 2)`` spot centres of the frame (every spot).
            areas: ``(N,)`` core areas of ``spots``.
            image_size: ``(W, H)`` of the frame.
            pose_z: Output-frame Z of this frame's five-point pose, or
                ``None`` if the five-point search found none.
            reproj_px: Mean reprojection error of that pose.
            five_points: ``(5, 2)`` image points of that pose (model order).

        Returns:
            The near-layer estimate when both gates are open (no five-point
            pose on this frame or on the ``lost_frames`` before it, distance
            gate open) and the frame has a spot; otherwise ``None``.
        """
        spots = np.asarray(spots, dtype=float).reshape(-1, 2)
        if pose_z is not None:
            self.lost = 0
            if reproj_px is not None and reproj_px <= self.max_reproj_px:
                self._update_distance(spots, areas, image_size, pose_z, five_points)
            return None
        self.lost += 1
        if not self.close:
            return None
        j = self._pick(spots, image_size)
        if j is None:
            return None
        self.spot = spots[j].copy()  # follow the spot through the waiting frames
        area = float(areas[j])
        if self.lost <= self.lost_frames or area <= 0.0 or self.ratio is None:
            return None
        cx, cy = image_centre(image_size)
        return NearEstimate(
            dx_px=float(spots[j, 0] - cx),
            dy_px=float(spots[j, 1] - cy),
            z_m=math.sqrt(self.ratio / area),
            spot=(float(spots[j, 0]), float(spots[j, 1])),
            area_px=area,
        )

    def _pick(self, spots: np.ndarray, image_size: Tuple[int, int]) -> Optional[int]:
        """Index of the tracked spot: the one within the gate, else the centre-most."""
        if len(spots) == 0:
            return None
        if self.spot is not None:
            dist = np.linalg.norm(spots - self.spot, axis=1)
            j = int(np.argmin(dist))
            if dist[j] <= self.gate_px:
                return j
        dist = np.linalg.norm(spots - image_centre(image_size), axis=1)
        return int(np.argmin(dist))

    def _update_distance(
        self,
        spots: np.ndarray,
        areas: np.ndarray,
        image_size: Tuple[int, int],
        z: float,
        five_points: Optional[np.ndarray],
    ) -> None:
        """Move the distance gate with a confident five-point pose.

        The pose only counts if its distance is within ``max_jump`` of the
        previous confident pose: among reflections and pool lights the search
        sometimes returns a single wrong pose far off its neighbours.
        """
        prev, self.last_z = self.last_z, z
        if prev is None or abs(z - prev) > self.max_jump * prev:
            return
        self.close = z < self.close_distance_m
        if self.close and five_points is not None:
            self._calibrate(spots, areas, image_size, z, five_points)

    def _calibrate(
        self,
        spots: np.ndarray,
        areas: np.ndarray,
        image_size: Tuple[int, int],
        z: float,
        five_points: np.ndarray,
    ) -> None:
        """Track the pose's LED nearest the image centre and measure ``K``."""
        if len(spots) == 0:
            return
        pts = np.asarray(five_points, dtype=float).reshape(-1, 2)
        led = pts[np.argmin(np.linalg.norm(pts - image_centre(image_size), axis=1))]
        j = int(np.argmin(np.linalg.norm(spots - led, axis=1)))
        self.spot = spots[j].copy()
        if self.fixed_ratio is None and areas[j] > 0:
            self.ratio = float(areas[j]) * z * z

    @staticmethod
    def draw(
        frame: np.ndarray, spots: np.ndarray, est: Optional[NearEstimate]
    ) -> np.ndarray:
        """Annotated copy for a near-layer frame: every spot, the image centre
        and the tracked spot."""
        vis = frame.copy()
        h, w = vis.shape[:2]
        for x, y in np.asarray(spots, dtype=float).reshape(-1, 2):
            cv2.drawMarker(vis, (int(round(x)), int(round(y))), _SPOT_COLOUR,
                           cv2.MARKER_TILTED_CROSS, 10, 1, cv2.LINE_AA)
        cx, cy = (int(round(v)) for v in image_centre((w, h)))
        cv2.drawMarker(vis, (cx, cy), _CENTRE_COLOUR, cv2.MARKER_CROSS, 24, 1, cv2.LINE_AA)
        if est is None:
            lines = ["NEAR: no spot"]
        else:
            sx, sy = int(round(est.spot[0])), int(round(est.spot[1]))
            cv2.line(vis, (cx, cy), (sx, sy), _TEXT_COLOUR, 1, cv2.LINE_AA)
            cv2.circle(vis, (sx, sy), 10, _TRACK_COLOUR, 2, cv2.LINE_AA)
            lines = [
                "NEAR (mode 1)",
                f"dx: {est.dx_px:+.1f} px",
                f"dy: {est.dy_px:+.1f} px",
                f"z: {est.z_m:.2f} m (area {est.area_px:.0f} px)",
            ]
        for k, text in enumerate(lines):
            cv2.putText(vis, text, (20, 35 + 30 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        _TEXT_COLOUR, 2, cv2.LINE_AA)
        return vis
