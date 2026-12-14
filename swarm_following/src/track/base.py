"""track 模块的数据结构与追踪器接口。

设计约定：
- 检测端（YOLO predictor 模式）每帧产出若干 Detection（目标框 + 置信度 + 类别，
  可选外观特征向量），送入 BaseTracker.update()；
- 追踪器维护轨迹状态机，返回当前帧"激活且本帧有观测匹配"的 TrackedTarget 列表，
  每个 TrackedTarget 带有稳定的 track_id，供下游（深度采样、串口下发）绑定同一目标。
"""

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np


@dataclass
class Detection:
    """检测器输出的单个目标，对应 predictor 一行 boxes.data [x1,y1,x2,y2,score,cls]。"""

    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    class_id: int
    """预留：外观特征向量（ReID/StrongSORT 类算法需要），当前 YOLO 端不产出，为 None。"""
    feature: Optional[np.ndarray] = None
    """双目深度（src/depth_module.py 附着；None=未计算/未启用）。单位 mm，相机系 Z。"""
    depth_mm: Optional[float] = None
    """本框深度是否可信（框内有效视差占比/量程门槛通过；尺度已验证见 cfg.DEPTH_SCALE_VERIFIED）。"""
    depth_valid: bool = False
    """框内有效视差像素占比（0~1），作为深度置信度。"""
    depth_conf: float = 0.0

    def to_xyah(self) -> np.ndarray:
        """转 SORT 系状态表示 [中心x, 中心y, 宽高比, 高]。"""
        w = max(self.x2 - self.x1, 1e-3)
        h = max(self.y2 - self.y1, 1e-3)
        return np.array([(self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2, w / h, h], dtype=np.float64)


@dataclass
class TrackedTarget:
    """追踪器输出的单个被跟踪目标。"""

    track_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    class_id: int
    """本帧是否有检测匹配：False 表示该输出为卡尔曼外推（coast）。"""
    is_matched: bool = True
    """该轨迹绑定的深度（mm，相机系 Z）。coast 帧沿用最近一次有效值但 depth_valid=False。"""
    depth_mm: Optional[float] = None
    depth_valid: bool = False
    depth_conf: float = 0.0
    """该轨迹的相机系三维欧氏距离（mm，sqrt(X^2+Y^2+Z^2)）与三维坐标、近端深度。"""
    distance_mm: Optional[float] = None
    cam_x_mm: Optional[float] = None
    cam_y_mm: Optional[float] = None
    depth_near_mm: Optional[float] = None
    # 图像中心的卡尔曼速度 (vx, vy)，单位像素/帧。后端不提供时为 None。
    velocity_xy: Optional[tuple[float, float]] = None


class BaseTracker:
    """在线多目标追踪器接口：每帧喂入检测，返回带稳定 id 的目标。"""

    def update(self, detections: Sequence[Detection], frame: Optional[np.ndarray] = None) -> list[TrackedTarget]:
        raise NotImplementedError

    def reset(self) -> None:
        raise NotImplementedError


def iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """两组 [x1,y1,x2,y2] 框的 IoU 矩阵，形状 (len(a), len(b))。"""
    if boxes_a.size == 0 or boxes_b.size == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    a = boxes_a[:, None, :]  # (n,1,4)
    b = boxes_b[None, :, :]  # (1,m,4)
    ix1 = np.maximum(a[..., 0], b[..., 0])
    iy1 = np.maximum(a[..., 1], b[..., 1])
    ix2 = np.minimum(a[..., 2], b[..., 2])
    iy2 = np.minimum(a[..., 3], b[..., 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = np.clip(a[..., 2] - a[..., 0], 0, None) * np.clip(a[..., 3] - a[..., 1], 0, None)
    area_b = np.clip(b[..., 2] - b[..., 0], 0, None) * np.clip(b[..., 3] - b[..., 1], 0, None)
    union = area_a + area_b - inter
    return np.where(union > 0, inter / union, 0.0)
