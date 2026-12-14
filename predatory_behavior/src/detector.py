# -*- coding: utf-8 -*-
"""Two-stage GPU YOLO ROI + sub-pixel light-spot detector and 3-spot assembler.

Pipeline:
  1. **Stage 1 (GPU YOLO Large-ROI Detection, ``roi_detector.py``)**:
     Runs Ultralytics YOLO (``.pt`` / ``.onnx`` / Jetson Orin NX TensorRT
     ``.engine``) on GPU to propose generous cluster ROI boxes with minimal CPU
     usage.
  2. **Stage 2 (ROI-scoped Feature Extraction, ``detect.detect_in_rois``)**:
     Runs the traditional LED spot extractor migrated from ``lateral_docking``
     ONLY inside each proposed ROI crop, preserving full sub-pixel accuracy
     while skipping dark/irrelevant background pixels.
  3. **Stage 3 (Multi-cluster 3-spot Scalene Assembly & Mirror Filtering)**:
     Assembles 3-spot scalene marker groups independently inside each ROI first
     (preventing cross-cluster mixing), with a fallback pass on unassigned
     sub-ROI fragments, followed by dim-ghost and water-surface mirror rejection.
"""

from __future__ import annotations

import itertools
from dataclasses import replace
from typing import List, Optional, Tuple

import cv2
import numpy as np

from config import (
    MAX_GROUPS,
    MIRROR_MODULE,
    ROI_CONF,
    ROI_DEVICE,
    ROI_ENABLED,
    ROI_HALF,
    ROI_IMGSZ,
    ROI_IOU,
    ROI_MAX_BOXES,
    ROI_MERGE_GAP_PX,
    ROI_MODEL_PATH,
    ROI_PAD_PX,
    ROI_PAD_RATIO,
    SPOT_CLUSTER_EDGE_FACTOR,
    SPOT_CLUSTER_MIN_EDGE_PX,
    SPOT_MAX_BG_RATIO,
    SPOT_MAX_CANDIDATES,
    SPOT_MAX_EDGE_COST,
    SPOT_MAX_ELONG,
    SPOT_MIN_AREA_RATIO,
    SPOT_MIN_GREEN_SHARE,
    SPOT_MIN_GROUP_AREA_RATIO,
)
from detect import DEFAULT_PARAMS, SpotParams, detect_in_rois, detect_with_areas, draw_rois
from roi_detector import ROIBox, ROIDetector
from solver import GroupSolver, _cents_ok, order_points_ccw_from_top
from spot_selector import cluster_spots

_CANDIDATE_COLOUR = (255, 0, 0)  # blue box: kept spot belonging to a valid group
_MIRROR_COLOUR = (0, 140, 255)   # orange cross: rejected mirror or stray spot


def build_default_spot_params() -> SpotParams:
    """Build :class:`SpotParams` from ``DEFAULT_PARAMS`` and ``config.py``."""
    return replace(
        DEFAULT_PARAMS,
        min_green_share=SPOT_MIN_GREEN_SHARE,
        max_bg_ratio=SPOT_MAX_BG_RATIO,
        max_elong=SPOT_MAX_ELONG,
    )


def build_default_roi_detector(
    debug: bool = False,
    model_path: Optional[str] = None,
    conf: Optional[float] = None,
    device: Optional[str] = None,
    enabled: Optional[bool] = None,
) -> ROIDetector:
    """Build YOLO :class:`ROIDetector` from ``config.py``."""
    return ROIDetector(
        model_path=ROI_MODEL_PATH if model_path is None else model_path,
        device=ROI_DEVICE if device is None else device,
        conf=ROI_CONF if conf is None else conf,
        iou=ROI_IOU,
        imgsz=ROI_IMGSZ,
        half=ROI_HALF,
        pad_px=ROI_PAD_PX,
        pad_ratio=ROI_PAD_RATIO,
        merge_gap_px=ROI_MERGE_GAP_PX,
        max_boxes=ROI_MAX_BOXES,
        enabled=ROI_ENABLED if enabled is None else bool(enabled),
        debug=debug,
    )


class GroupDetector:
    """Detects underwater 3-LED scalene light groups using GPU ROI + detect.py.

    Keeps the two-step interface (``detect(image)`` then ``get_detections()``)
    expected by ``main.py`` and offline tools.
    """

    def __init__(
        self,
        max_groups: int = MAX_GROUPS,
        debug: bool = False,
        remove_mirror: Optional[bool] = None,
        spot_params: Optional[SpotParams] = None,
        roi_detector: Optional[ROIDetector] = None,
        roi_enabled: Optional[bool] = None,
        edge_factor: float = SPOT_CLUSTER_EDGE_FACTOR,
        min_edge: float = SPOT_CLUSTER_MIN_EDGE_PX,
        max_candidates: int = SPOT_MAX_CANDIDATES,
        min_spot_area_ratio: float = SPOT_MIN_AREA_RATIO,
        min_group_area_ratio: float = SPOT_MIN_GROUP_AREA_RATIO,
        max_edge_cost: float = SPOT_MAX_EDGE_COST,
        model_path: Optional[str] = None,
        conf: Optional[float] = None,
        device: Optional[str] = None,
    ) -> None:
        self.max_groups = int(max_groups)
        self.debug = bool(debug)
        self.remove_mirror = bool(MIRROR_MODULE) if remove_mirror is None else bool(remove_mirror)
        self.spot_params = spot_params if spot_params is not None else build_default_spot_params()
        if roi_detector is not None:
            self.roi_detector = roi_detector
        else:
            enabled = ROI_ENABLED if roi_enabled is None else bool(roi_enabled)
            self.roi_detector = build_default_roi_detector(
                debug=self.debug,
                model_path=model_path,
                conf=conf,
                device=device,
                enabled=enabled,
            )
        self.edge_factor = float(edge_factor)
        self.min_edge = float(min_edge)
        self.max_candidates = int(max_candidates)
        self.min_spot_area_ratio = float(min_spot_area_ratio)
        self.min_group_area_ratio = float(min_group_area_ratio)
        self.max_edge_cost = float(max_edge_cost)

        self.rois: List[ROIBox] = []
        self.spots: np.ndarray = np.zeros((0, 2), dtype=np.float64)
        self.areas: np.ndarray = np.zeros(0, dtype=np.float64)
        self._roi_spot_indices: List[np.ndarray] = []
        self.kept_indices: np.ndarray = np.zeros(0, dtype=int)
        self.rejected_indices: np.ndarray = np.zeros(0, dtype=int)
        self._groups: List[dict] = []

    @property
    def roi_backend(self) -> str:
        return self.roi_detector.active_backend

    def detect(self, image: np.ndarray) -> None:
        """Run GPU YOLO ROI proposal -> ROI-scoped detect.py -> 3-spot assembly."""
        if self.roi_detector.enabled:
            self.rois = self.roi_detector.detect(image)
            self.spots, self.areas, self._roi_spot_indices = detect_in_rois(
                image, self.rois, params=self.spot_params
            )
            self._groups, self.kept_indices, self.rejected_indices = (
                self._assemble_from_roi_spots(
                    self.spots, self.areas, self._roi_spot_indices
                )
            )
        else:
            self.rois = []
            self._roi_spot_indices = []
            self.spots, self.areas = detect_with_areas(image, params=self.spot_params)
            self._groups, self.kept_indices, self.rejected_indices = (
                self.assemble_groups(self.spots, self.areas)
            )

    @staticmethod
    def _box_from_points(points, pad: float = 10.0) -> List[float]:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        return [
            max(0.0, float(pts[:, 0].min() - pad)),
            max(0.0, float(pts[:, 1].min() - pad)),
            float(pts[:, 0].max() + pad),
            float(pts[:, 1].max() + pad),
        ]

    def _prune_cluster(
        self, pool: np.ndarray, spots: np.ndarray, areas: np.ndarray
    ) -> np.ndarray:
        """Cap a crowded cluster using lateral_docking's area + bottom-most rule."""
        if len(pool) <= self.max_candidates:
            return pool
        pool_areas = areas[pool]
        if self.min_spot_area_ratio > 0.0 and pool_areas.size > 0:
            ref_count = min(5, len(pool_areas))
            ref_area = float(np.median(np.sort(pool_areas)[-ref_count:]))
            if ref_area > 0.0:
                strong = pool[pool_areas >= self.min_spot_area_ratio * ref_area]
                if len(strong) >= self.max_candidates:
                    pool = strong
                elif len(strong) > 0:
                    weak = pool[pool_areas < self.min_spot_area_ratio * ref_area]
                    weak_order = np.lexsort((spots[weak, 1], areas[weak]))
                    keep_weak = weak[weak_order[-(self.max_candidates - len(strong)):]]
                    pool = np.concatenate([strong, keep_weak])
        if len(pool) > self.max_candidates:
            order = np.lexsort((areas[pool], spots[pool, 1]))
            pool = pool[order[-self.max_candidates:]]
        return pool

    def _extract_groups_from_pool(
        self, pool: np.ndarray, pts: np.ndarray, area_arr: np.ndarray
    ) -> List[dict]:
        """Extract disjoint 3-spot scalene groups from one spot index pool."""
        if len(pool) < 3:
            return []
        pool = self._prune_cluster(pool, pts, area_arr)
        combos = []
        for idx3 in itertools.combinations(pool.tolist(), 3):
            tri_areas = area_arr[list(idx3)]
            max_a = float(tri_areas.max())
            if (
                self.min_spot_area_ratio > 0.0
                and max_a > 0.0
                and float(tri_areas.min()) < self.min_spot_area_ratio * max_a
            ):
                # Reject mixed triangles combining full LEDs with tiny (<10%)
                # specular specks, while keeping separate far/close groups intact.
                continue
            cents = [(float(pts[i, 0]), float(pts[i, 1])) for i in idx3]
            if not _cents_ok(cents):
                continue
            order = order_points_ccw_from_top(cents)
            ordered_idx3 = tuple(idx3[k] for k in order)
            ordered_cents = [cents[k] for k in order]
            p3 = pts[list(ordered_idx3)]
            perimeter = (
                float(np.linalg.norm(p3[0] - p3[1]))
                + float(np.linalg.norm(p3[1] - p3[2]))
                + float(np.linalg.norm(p3[0] - p3[2]))
            )
            mean_area = float(np.mean(tri_areas))
            mean_y = float(np.mean(p3[:, 1]))
            combos.append((perimeter, 0.0, -mean_area, -mean_y, ordered_idx3, ordered_cents))
        if not combos:
            return []
        min_perim = min(item[0] for item in combos)
        combos.sort(
            key=lambda t: (
                t[0] / max(min_perim, 1.0),
                t[2],
                t[3],
            )
        )
        used = set()
        found: List[dict] = []
        for _, edge_cost, _, _, idx3, cents in combos:
            if any(i in used for i in idx3):
                continue
            used.update(idx3)
            p3 = pts[list(idx3)]
            found.append({
                "indices": tuple(idx3),
                "cents": cents,
                "bbox": self._box_from_points(cents, pad=10.0),
                "cx": float(p3[:, 0].mean()),
                "cy": float(p3[:, 1].mean()),
                "span_x": float(p3[:, 0].max() - p3[:, 0].min()),
                "span_y": float(p3[:, 1].max() - p3[:, 1].min()),
                "area": float(np.mean(area_arr[list(idx3)])),
                "edge_cost": float(edge_cost),
                "conf": float(max(0.0, min(1.0, 1.0 - edge_cost))),
            })
        return found

    def _finalize_candidates(
        self, candidates: List[dict], total_spots: int
    ) -> Tuple[List[dict], np.ndarray, np.ndarray]:
        """Apply ghost/mirror rejection, max_groups cap, and left-to-right sort."""
        if self.remove_mirror and len(candidates) > 1 and self.min_group_area_ratio > 0.0:
            best_area = max(grp["area"] for grp in candidates)
            if best_area > 0.0:
                strong = [
                    grp for grp in candidates
                    if grp["area"] >= self.min_group_area_ratio * best_area
                ]
                if strong:
                    candidates = strong

        if self.remove_mirror and len(candidates) > 1:
            filtered: List[dict] = []
            for i, grp in enumerate(candidates):
                is_mirror = False
                for j, other in enumerate(candidates):
                    if i == j:
                        continue
                    dy = other["cy"] - grp["cy"]  # > 0 means other sits below grp
                    if dy <= 0.0:
                        continue
                    dx = abs(other["cx"] - grp["cx"])
                    horiz_tol = max(other["span_x"], grp["span_x"], 30.0) * 1.2
                    vert_tol = max(other["span_y"], grp["span_y"], 15.0) * 0.8
                    if dx <= horiz_tol and dy >= vert_tol:
                        is_mirror = True
                        break
                if not is_mirror:
                    filtered.append(grp)
            candidates = filtered

        candidates.sort(key=lambda item: (item["edge_cost"], -item["area"]))
        kept_groups = candidates[:self.max_groups]
        kept_groups.sort(key=lambda item: item["cx"])

        used_all = sorted({i for grp in kept_groups for i in grp["indices"]})
        used_set = set(used_all)
        rejected = [i for i in range(total_spots) if i not in used_set]
        return (
            kept_groups,
            np.asarray(used_all, dtype=int),
            np.asarray(rejected, dtype=int),
        )

    def _assemble_from_roi_spots(
        self,
        spots: np.ndarray,
        areas: np.ndarray,
        per_roi_indices: List[np.ndarray],
    ) -> Tuple[List[dict], np.ndarray, np.ndarray]:
        """Assemble groups independently inside each ROI, then handle leftover spots."""
        pts = np.asarray(spots, dtype=np.float64).reshape(-1, 2)
        n = len(pts)
        if n < 3:
            return [], np.zeros(0, dtype=int), np.arange(n, dtype=int)
        area_arr = np.asarray(areas, dtype=np.float64).reshape(-1)

        candidates: List[dict] = []
        used_spots = set()

        # Pass 1: solve each ROI independently so separate clusters stay isolated.
        for roi_idx in per_roi_indices:
            avail = np.asarray([i for i in roi_idx.tolist() if i not in used_spots], dtype=int)
            if len(avail) < 3:
                continue
            if len(avail) > 3:
                sub_groups, _, _ = self.assemble_groups(pts[avail], area_arr[avail])
                found = []
                for grp in sub_groups:
                    grp_copy = dict(grp)
                    grp_copy["indices"] = tuple(int(avail[i]) for i in grp["indices"])
                    found.append(grp_copy)
            else:
                found = self._extract_groups_from_pool(avail, pts, area_arr)
            for grp in found:
                if any(i in used_spots for i in grp["indices"]):
                    continue
                used_spots.update(grp["indices"])
                candidates.append(grp)

        # Pass 2: fallback on leftover unassigned spots (e.g. a very close
        # cluster whose LEDs fell into two adjacent sub-ROIs).
        leftover = np.asarray([i for i in range(n) if i not in used_spots], dtype=int)
        if len(leftover) >= 3:
            sub_groups, _, _ = self.assemble_groups(pts[leftover], area_arr[leftover])
            for grp in sub_groups:
                mapped_indices = tuple(int(leftover[i]) for i in grp["indices"])
                if any(i in used_spots for i in mapped_indices):
                    continue
                used_spots.update(mapped_indices)
                grp_copy = dict(grp)
                grp_copy["indices"] = mapped_indices
                candidates.append(grp_copy)

        return self._finalize_candidates(candidates, n)

    def assemble_groups(
        self, spots: np.ndarray, areas: Optional[np.ndarray] = None
    ) -> Tuple[List[dict], np.ndarray, np.ndarray]:
        """Group unlabelled LED spots into disjoint 3-spot scalene targets."""
        pts = np.asarray(spots, dtype=np.float64).reshape(-1, 2)
        n = len(pts)
        if n < 3:
            return [], np.zeros(0, dtype=int), np.arange(n, dtype=int)
        if areas is None:
            area_arr = np.ones(n, dtype=np.float64)
        else:
            area_arr = np.asarray(areas, dtype=np.float64).reshape(-1)
            if len(area_arr) != n:
                raise ValueError(f"areas length ({len(area_arr)}) must match spots ({n})")

        # 1. MST spatial clustering (from lateral_docking/spot_selector)
        clusters = cluster_spots(pts, edge_factor=self.edge_factor, min_edge=self.min_edge)
        valid_clusters = [c for c in clusters if len(c) >= 3]

        # A scalene triangle's 3.1x edge ratio can occasionally be cut by a tight
        # MST threshold when extra pairs exist; re-cluster leftover spots loosely.
        small = [c for c in clusters if len(c) < 3]
        if small:
            leftovers = np.concatenate(small)
            if len(leftovers) >= 3:
                sub = cluster_spots(
                    pts[leftovers],
                    edge_factor=max(self.edge_factor, 4.0),
                    min_edge=self.min_edge,
                )
                for sc in sub:
                    if len(sc) >= 3:
                        valid_clusters.append(leftovers[sc])

        if not valid_clusters:
            return [], np.zeros(0, dtype=int), np.arange(n, dtype=int)

        # 2. Discard dim ghost clusters (from lateral_docking/spot_selector)
        if self.remove_mirror and len(valid_clusters) > 1 and self.min_group_area_ratio > 0.0:
            medians = [float(np.median(area_arr[c])) for c in valid_clusters]
            best_median = max(medians)
            if best_median > 0.0:
                strong = [
                    c for c, med in zip(valid_clusters, medians)
                    if med >= self.min_group_area_ratio * best_median
                ]
                if strong:
                    valid_clusters = strong

        # 3. Extract disjoint 3-spot scalene groups inside each cluster
        candidates: List[dict] = []
        for cluster in valid_clusters:
            candidates.extend(self._extract_groups_from_pool(cluster, pts, area_arr))

        # 4. Fallback if a tiny specular speck beside a close-range LED shrank
        # the MST median edge and split a valid 3-spot marker across clusters.
        if not candidates and 3 <= n <= self.max_candidates:
            candidates.extend(
                self._extract_groups_from_pool(np.arange(n, dtype=int), pts, area_arr)
            )

        return self._finalize_candidates(candidates, n)

    def draw_spots(self, frame: np.ndarray) -> np.ndarray:
        """Overlay large ROI boxes and detected spots (kept vs rejected/mirror)."""
        vis = draw_rois(frame, self.rois) if self.rois else frame.copy()
        for idx in self.rejected_indices:
            x, y = self.spots[idx]
            cv2.drawMarker(
                vis,
                (int(round(x)), int(round(y))),
                _MIRROR_COLOUR,
                cv2.MARKER_TILTED_CROSS,
                10,
                1,
                cv2.LINE_AA,
            )
        for idx in self.kept_indices:
            x, y = self.spots[idx]
            cx, cy = int(round(x)), int(round(y))
            cv2.rectangle(
                vis, (cx - 6, cy - 6), (cx + 6, cy + 6),
                _CANDIDATE_COLOUR, 1, cv2.LINE_AA,
            )
        return vis

    def get_detections(self) -> List[dict]:
        """Return detected 3-spot groups ordered left-to-right by ``cx``."""
        return [
            {
                "cx": item["cx"],
                "cy": item["cy"],
                "bbox": item["bbox"],
                "conf": item["conf"],
                "cents": item["cents"],
                "edge_cost": item["edge_cost"],
                "area": item["area"],
            }
            for item in self._groups
        ]
