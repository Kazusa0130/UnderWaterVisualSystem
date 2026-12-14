# -*- coding: utf-8 -*-
"""GPU-accelerated YOLO large-ROI detector for multi-cluster 3-spot targets.

Designed for NVIDIA Jetson Orin NX (and CUDA desktop GPUs) to offload
multi-cluster ROI localization onto the GPU via Ultralytics YOLO (supporting
TensorRT ``.engine`` FP16, ``.onnx``, and PyTorch ``.pt``) while restricting
CPU pixel work in ``detect.py`` strictly to the cropped ROI regions.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import sys
import tempfile
from typing import List, Sequence, Tuple

# Disable Ultralytics AutoUpdate before ultralytics can be imported so locked
# uv virtual environments (e.g. onnx 1.20.x, onnxruntime-gpu) are never mutated.
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import numpy as np


def _ensure_writable_yolo_config_dir() -> None:
    """Keep Ultralytics settings writable and prevent auto-modifying locked venvs."""
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    for mod_name in ("ultralytics.utils", "ultralytics.utils.checks"):
        mod = sys.modules.get(mod_name)
        if mod is not None and hasattr(mod, "AUTOINSTALL"):
            setattr(mod, "AUTOINSTALL", False)
    if os.environ.get("YOLO_CONFIG_DIR"):
        return
    cfg_dir = os.path.join(tempfile.gettempdir(), "ultralytics_cfg")
    try:
        os.makedirs(cfg_dir, exist_ok=True)
        os.environ["YOLO_CONFIG_DIR"] = cfg_dir
    except OSError:
        pass


@dataclass(frozen=True)
class ROIBox:
    """Axis-aligned large ROI box in full-frame integer pixel coordinates."""

    x1: int
    y1: int
    x2: int
    y2: int
    score: float = 1.0
    source: str = "yolo"

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    @property
    def area(self) -> int:
        return self.width * self.height

    def as_tuple(self) -> Tuple[int, int, int, int]:
        return (self.x1, self.y1, self.x2, self.y2)


def _overlap_ratio_min(a: ROIBox, b: ROIBox) -> float:
    """Intersection area divided by the smaller box area."""
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    denom = min(max(1, a.area), max(1, b.area))
    return float(inter) / float(denom)


def merge_rois(
    rois: Sequence[ROIBox],
    frame_shape: Tuple[int, int],
    gap_px: int = 4,
    max_boxes: int = 12,
    min_overlap_ratio: float = 0.0,
) -> List[ROIBox]:
    """Merge duplicate/overlapping ROI boxes into clean tight ROIs.

    When ``min_overlap_ratio > 0``, two boxes are merged only if their
    intersection covers at least that fraction of the smaller box area.
    This prevents a tight real-marker ROI from being ballooned by a merely
    corner-touching floor reflection or neighboring cluster box.
    """
    if not rois:
        return []
    h, w = frame_shape[:2]
    items = list(rois)
    changed = True
    while changed and len(items) > 1:
        changed = False
        merged: List[ROIBox] = []
        used = [False] * len(items)
        for i in range(len(items)):
            if used[i]:
                continue
            cur = items[i]
            used[i] = True
            for j in range(i + 1, len(items)):
                if used[j]:
                    continue
                other = items[j]
                if min_overlap_ratio > 0.0:
                    should_merge = _overlap_ratio_min(cur, other) >= min_overlap_ratio
                else:
                    should_merge = (
                        cur.x1 - gap_px <= other.x2
                        and other.x1 - gap_px <= cur.x2
                        and cur.y1 - gap_px <= other.y2
                        and other.y1 - gap_px <= cur.y2
                    )
                if should_merge:
                    cur = ROIBox(
                        x1=max(0, min(cur.x1, other.x1)),
                        y1=max(0, min(cur.y1, other.y1)),
                        x2=min(w, max(cur.x2, other.x2)),
                        y2=min(h, max(cur.y2, other.y2)),
                        score=max(cur.score, other.score),
                        source=cur.source,
                    )
                    used[j] = True
                    changed = True
            merged.append(cur)
        items = merged
    items.sort(key=lambda b: (-b.score, -b.area, b.x1))
    items = items[:max_boxes]
    items.sort(key=lambda b: (b.x1 + b.x2) * 0.5)
    return items


class ROIDetector:
    """YOLO-based GPU ROI detector proposing large boxes for ``detect.py``."""

    def __init__(
        self,
        model_path: str = "",
        device: str = "cuda",
        conf: float = 0.25,
        iou: float = 0.5,
        imgsz: int = 640,
        half: bool = True,
        pad_px: int = 4,
        pad_ratio: float = 0.02,
        merge_gap_px: int = 4,
        min_box_px: int = 16,
        max_boxes: int = 12,
        enabled: bool = True,
        debug: bool = False,
    ) -> None:
        self.enabled = bool(enabled)
        self.model_path = str(model_path)
        self.requested_device = str(device)
        self.conf = float(conf)
        self.iou = float(iou)
        self.imgsz = int(imgsz)
        self.half = bool(half)
        self.pad_px = max(0, int(pad_px))
        self.pad_ratio = max(0.0, float(pad_ratio))
        self.merge_gap_px = max(0, int(merge_gap_px))
        self.min_box_px = max(4, int(min_box_px))
        self.max_boxes = max(1, int(max_boxes))
        self.debug = bool(debug)

        self._yolo_model = None
        self._yolo_device: str | int = "cpu"
        self._use_half: bool = False
        self.active_backend = "off"

        if self.enabled:
            self._init_yolo()

    @property
    def backend(self) -> str:
        return "yolo" if self.enabled else "off"

    def _init_yolo(self) -> None:
        if not self.model_path or not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"YOLO ROI model not found (.pt/.onnx/.engine): {self.model_path!r}"
            )
        _ensure_writable_yolo_config_dir()
        import torch
        from ultralytics import YOLO

        self._yolo_model = YOLO(self.model_path, task="detect")
        use_cuda = (
            self.requested_device.lower() != "cpu" and torch.cuda.is_available()
        )
        self._yolo_device = 0 if use_cuda else "cpu"
        # Let Ultralytics AutoBackend fuse Conv+BN in FP32 before casting to FP16
        # via predict(..., half=...) instead of calling model.half() prematurely
        # (which breaks fuse_conv_and_bn under PyTorch 2.8 + Ultralytics 8.3.x).
        self._use_half = bool(use_cuda and self.half)
        fmt = os.path.splitext(self.model_path)[1].lstrip(".").lower() or "pt"
        self.active_backend = f"yolo/{fmt}({'cuda' if use_cuda else 'cpu'})"

    def detect(self, frame: np.ndarray) -> List[ROIBox]:
        """Return large cluster ROI boxes for one BGR ``(H, W, 3)`` frame."""
        if not self.enabled or self._yolo_model is None or frame is None or frame.size == 0:
            return []
        h, w = frame.shape[:2]
        results = self._yolo_model.predict(
            source=frame,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            device=self._yolo_device,
            half=self._use_half,
            verbose=False,
        )
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return []

        raw: List[ROIBox] = []
        boxes_xyxy = results[0].boxes.xyxy.cpu().numpy()
        confs = results[0].boxes.conf.cpu().numpy()
        for (fx1, fy1, fx2, fy2), score in zip(boxes_xyxy, confs):
            bx1 = max(0, int(round(float(fx1))))
            by1 = max(0, int(round(float(fy1))))
            bx2 = min(w, int(round(float(fx2))))
            by2 = min(h, int(round(float(fy2))))
            if (bx2 - bx1) < 4 or (by2 - by1) < 4:
                continue
            raw.append(ROIBox(bx1, by1, bx2, by2, score=float(score), source="yolo"))

        if not raw:
            return []
        # Merge genuinely overlapping duplicate detections (same cluster), without
        # fusing corner-touching reflections or neighboring multi-cluster boxes.
        merged = merge_rois(
            raw,
            frame_shape=(h, w),
            gap_px=self.merge_gap_px,
            max_boxes=self.max_boxes,
            min_overlap_ratio=0.35,
        )
        padded: List[ROIBox] = []
        for b in merged:
            bw, bh = b.width, b.height
            pad_x = max(self.pad_px, int(round(bw * self.pad_ratio)))
            pad_y = max(self.pad_px, int(round(bh * self.pad_ratio)))
            x1 = max(0, b.x1 - pad_x)
            y1 = max(0, b.y1 - pad_y)
            x2 = min(w, b.x2 + pad_x)
            y2 = min(h, b.y2 + pad_y)
            if (x2 - x1) < self.min_box_px or (y2 - y1) < self.min_box_px:
                continue
            padded.append(ROIBox(x1, y1, x2, y2, score=b.score, source="yolo"))
        return padded
