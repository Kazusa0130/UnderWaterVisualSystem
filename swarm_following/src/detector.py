"""主线 YOLO11s 检测前端：输出统一 Detection 数据契约。"""

import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

import config as cfg

# 接入项目根目录下的 track 模块（与 pipeline.py:17-19 同法）
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from track import Detection  # noqa: E402


@dataclass
class DetectResult:
    """单帧检测输出。

    detections: 与 track.Detection 同构的检测列表（契约 1，直接喂 tracker.update）；
    raw:        后端原生结果（ultralytics 为 Results 列表，供 results[0].plot() 标注；
                非 ultralytics 后端为 None，annotate 走 cv2 兜底）。
    """

    detections: list = field(default_factory=list)
    raw: Any = None


class BaseDetector:
    """检测前端接口：每帧 predict 一次，输出 DetectResult。"""

    names: dict = {}          # {class_id: 类别名}，首次推理后填充
    last_ms: float = 0.0      # 最近一次 predict 的推理耗时（ms，含 letterbox/NMS）

    def predict(self, img: np.ndarray) -> DetectResult:
        raise NotImplementedError

    def annotate(self, img: np.ndarray, result: DetectResult) -> np.ndarray:
        """在帧上标注检测框：有后端原生结果用原生 plot()，否则 cv2 兜底。"""
        if result.raw is not None:
            return result.raw[0].plot()  # ultralytics Results.plot()，与原 pipeline.py:127 一致
        out = img.copy()
        for d in result.detections:
            p1, p2 = (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2))
            cv2.rectangle(out, p1, p2, (0, 255, 0), 2)
            cv2.putText(out, f"{self.names.get(d.class_id, d.class_id)} {d.score:.2f}",
                        (p1[0], max(0, p1[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
        return out


class UltralyticsDetector(BaseDetector):
    """主线 YOLO11s 的 DetectionPredictor 封装。

    构造 overrides 与原 pipeline.py:42-45 同参（model/device/conf/iou/verbose/save），
    仅显式补充 imgsz（数值与 predictor 默认一致，写明以免隐式依赖）；
    模型懒加载，构造后先做一次不计时的
    预热，保证首帧耗时不污染逐帧统计。
    """

    def __init__(self, weights: str, device: str, conf: float, iou: float = 0.45,
                 imgsz: int = None, label: str = "", object_features: bool = False):
        from ultralytics.models.yolo.detect.predict import DetectionPredictor

        self.weights = weights
        self.label = label or Path(weights).stem
        self._predictor = DetectionPredictor(overrides=dict(
            model=weights, device=device, conf=conf, iou=iou,
            verbose=False, save=False, imgsz=imgsz if imgsz is not None else cfg.DETECT_IMGSZ,
        ))
        self.names = {}
        self.last_ms = 0.0
        self._warmup()
        if object_features:
            head = self._predictor.model.model.model[-1]
            if getattr(head, "end2end", False) or not hasattr(self._predictor, "get_obj_feats"):
                raise RuntimeError("Object features require a supported non-end-to-end Ultralytics detector")
            self._feature_hook = head.register_forward_pre_hook(self._capture_object_features)

    def _capture_object_features(self, _head, inputs) -> None:
        self._predictor._feats = list(inputs[0])

    def _warmup(self) -> None:
        self._predictor(np.zeros((cfg.HEIGHT, cfg.WIDTH, 3), dtype=np.uint8))

    def predict(self, img: np.ndarray) -> DetectResult:
        t0 = time.perf_counter()
        results = self._predictor(img)
        self.last_ms = (time.perf_counter() - t0) * 1000.0
        res0 = results[0] if results else None
        rows = res0.boxes.data.tolist() if res0 is not None and res0.boxes is not None else []
        detections = [
            Detection(x1=b[0], y1=b[1], x2=b[2], y2=b[3], score=b[4], class_id=int(b[5]))
            for b in rows
        ]
        if not self.names and res0 is not None:
            self.names = {int(k): str(v) for k, v in self._predictor.model.names.items()}
        return DetectResult(detections=detections, raw=results)


# backend 名 → 标注用显示名（仅影响日志/标注文字，不影响推理参数）
_BACKEND_LABELS = {
    "yolo11": "yolo11s_manta",
}


def resolve_backend_imgsz(name: str) -> int:
    """backend 的推理分辨率：cfg.BACKEND_IMGSZ 优先，缺省 cfg.DETECT_IMGSZ。"""
    return int(getattr(cfg, "BACKEND_IMGSZ", {}).get(name, cfg.DETECT_IMGSZ))


def create_detector(backend: Optional[str] = None, conf: float = None,
                    imgsz: int = None, iou: float = 0.45, *, object_features: bool = False) -> BaseDetector:
    """按 backend 名构造检测前端（默认读 cfg.DETECTOR_BACKEND）。

    conf/imgsz/iou 可由评测脚本覆盖；未指定的参数全部走 config 默认值，
    保证默认装配与主线行为一致（iou=0.45 与原 pipeline.py:43 相同）。
    imgsz 未显式给出时读取主线配置。
    权重一律取 cfg.BACKEND_WEIGHTS[name]，因此新增训练的模型只需在 config 注册。
    """
    name = (backend or cfg.DETECTOR_BACKEND).strip().lower()
    conf = cfg.CONF_DET if conf is None else conf
    weights = cfg.BACKEND_WEIGHTS.get(name)
    if weights is None:
        raise ValueError(
            f"未知检测后端 '{name}'。可选：{sorted(cfg.BACKEND_WEIGHTS)}；"
            "如需接入非 ultralytics 后端，请在 src/detector.py 中实现 BaseDetector 并注册。"
        )
    if imgsz is None:
        imgsz = resolve_backend_imgsz(name)
    return UltralyticsDetector(weights, cfg.DEVICE, conf=conf, iou=iou, imgsz=imgsz,
                               label=_BACKEND_LABELS.get(name, Path(weights).stem),
                               object_features=object_features)
