"""主线跟踪契约与 HybridSORT 工厂。"""

from .base import BaseTracker, Detection, TrackedTarget, iou_matrix


def create_tracker(
    name: str,
    high_thresh: float = 0.7,
    low_thresh: float = 0.1,
    max_age: int = 30,
    min_hits: int = 3,
    iou_thresh: float = 0.3,
    device=None,
) -> BaseTracker:
    """构造主线 HybridSORT；依赖缺失时报错，不切换算法。"""
    if name != "hybridsort":
        raise ValueError(f"主线仅支持 hybridsort，收到 {name!r}")
    try:
        from .adapters import create_adapter_tracker
        return create_adapter_tracker(
            name, high_thresh=high_thresh, low_thresh=low_thresh, max_age=max_age,
            min_hits=min_hits, iou_thresh=iou_thresh, device=device,
        )
    except ImportError as exc:
        raise ImportError("HybridSORT 需要 track/envs/mot 环境中的 BoxMOT") from exc



__all__ = [
    "BaseTracker",
    "Detection",
    "TrackedTarget",
    "create_tracker",
    "iou_matrix",
]
