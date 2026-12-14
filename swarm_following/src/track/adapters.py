"""主线 HybridSORT 的 BoxMOT 适配层，输入 Detection，输出 TrackedTarget。"""

from typing import Any, Optional, Sequence

import json as _json
import os as _os

import numpy as np

from .base import BaseTracker, Detection, TrackedTarget

def _track_cfg(name: str, default: Any) -> Any:
    """读 src/config.py 里的 track 参数（src/ 在 sys.path 时生效，否则用本文件默认值）。

    追踪器层不反向依赖 config：只有主管线 / bench / 评测脚本会把 src/ 前置到 sys.path；
    独立导入 track（如单测）时自动回落默认值，保证模块可单独使用。
    """
    try:
        import config as _cfg  # noqa: WPS433 (延迟导入，避免 track 对 src/ 的硬依赖)
    except ImportError:
        return default
    return getattr(_cfg, name, default)


def _resolve_reid_device(device: Any) -> Any:
    """解析外观（ReID）推理设备：显式传参 > config.TRACK_REID_DEVICE > "cpu"。

    传的是 CUDA 设备（"cuda"/"cuda:0"/整数 0）但本环境 torch 看不到 GPU 时回落 cpu，
    避免在生产机上因缺 CUDA 直接抛错（追踪器本身仍可纯 CPU 运行）。
    """
    if device is None:
        device = _track_cfg("TRACK_REID_DEVICE", "cpu")
    if isinstance(device, int):
        is_cuda = True
    else:
        is_cuda = str(device).strip().lower() not in ("", "cpu", "none")
    if not is_cuda:
        return "cpu"
    try:
        import torch
        return device if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


# boxmot 各追踪器构造参数名不一致，这里做统一映射
_KWARGS_BUILDERS = {
    "hybridsort": lambda hi, lo, age, hits, iou, fps, device: {
        **dict(low_thresh=lo, track_thresh=hi, device=device,
               max_age=age, min_hits=hits, iou_threshold=iou,
               asso_func=_track_cfg("TRACK_HYBRIDSORT_ASSO_FUNC", "diou"),
               inertia=_track_cfg("TRACK_HYBRIDSORT_INERTIA", 0.15),
               det_thresh=_track_cfg("TRACK_HYBRIDSORT_DET_THRESH", 0.386)),
        **_hybridsort_tune_overrides()},
}


def _hybridsort_tune_overrides() -> dict:
    """读 HYBRIDSORT_TUNE_KWARGS 环境变量（JSON dict）作为 HybridSort 构造覆盖。

    仅调优实验用；未设置或非法 JSON 时返回 {}（零影响）。启动时解析一次，
    非法值直接抛错（宁可失败也不要静默回落到错误口径）。
    覆盖项与生产固定参数同名时以覆盖为准（2026-11-03 修复：原 `dict(固定…, **覆盖)`
    写法在覆盖 det_thresh/max_age 等同名键时直接 TypeError，钩子对调优主参数失效；
    改为两段 dict 合并后覆盖在后，未设环境变量时合并结果与原 dict 逐键相同）。
    """
    raw = _os.environ.get("HYBRIDSORT_TUNE_KWARGS")
    if not raw:
        return {}
    try:
        overrides = _json.loads(raw)
    except _json.JSONDecodeError as e:
        raise ValueError(f"HYBRIDSORT_TUNE_KWARGS 不是合法 JSON: {raw!r} ({e})") from e
    if not isinstance(overrides, dict):
        raise ValueError(f"HYBRIDSORT_TUNE_KWARGS 须为 JSON 对象: {raw!r}")
    return overrides


class BoxmotTracker(BaseTracker):
    """boxmot 追踪器的 BaseTracker 适配器。

    update 输入输出契约：
    - 输入：detections（每行 [x1,y1,x2,y2,score,cls]）+ 原始 BGR frame；
    - 输出：boxmot 返回 (N,8) [x1,y1,x2,y2,track_id,score,cls,det_ind]。
    """

    def __init__(self, name: str, inner: Any):
        self.name = name
        self.inner = inner
        self._last_depth: dict[int, tuple] = {}   # track_id -> (depth_mm, depth_conf)

    def _center_velocities(self) -> dict[int, tuple[float, float]]:
        if self.name != "hybridsort":
            return {}
        velocities = {}
        for track in getattr(self.inner, "active_tracks", ()):
            kf = getattr(track, "kf", None)
            # BoxMOT HybridSORT XYSCR: [x, y, s, c, r, vx, vy, vs, vc]。
            if (type(kf).__name__ != "KalmanFilterXYSCR" or track.time_since_update != 0
                    or track.hit_streak < 2):
                continue
            state = np.asarray(kf.x).reshape(-1)
            if state.size == 9 and np.isfinite(state[5:7]).all():
                velocities[int(track.id)] = (float(state[5]), float(state[6]))
        return velocities

    def update(self, detections: Sequence[Detection], frame: Optional[np.ndarray] = None) -> list[TrackedTarget]:
        if frame is None:
            raise ValueError(f"追踪器 '{self.name}' 需要图像帧（外观特征/GMC），update() 请传入 frame")
        arr = np.array(
            [[d.x1, d.y1, d.x2, d.y2, d.score, d.class_id] for d in detections],
            dtype=np.float64,
        ).reshape(-1, 6)
        out = self.inner.update(arr, frame)
        out = np.asarray(out).reshape(-1, 8)
        velocities = self._center_velocities() if out.size else {}
        # 深度透传：boxmot 每行第 7 列是本帧检测索引 det_ind；据此取该检测的深度。
        # coast 行（det_ind=-1 或对应检测无深度）沿用该轨迹最近一次深度，但标记 valid=False。
        det_depth = [(getattr(d, "depth_mm", None), getattr(d, "depth_conf", 0.0)) for d in detections]
        targets: list[TrackedTarget] = []
        for row in out:
            tid = int(row[4])
            det_ind = int(row[7])
            depth_mm, depth_valid, depth_conf = None, False, 0.0
            if 0 <= det_ind < len(det_depth) and det_depth[det_ind][0] is not None:
                depth_mm = float(det_depth[det_ind][0])
                depth_conf = float(det_depth[det_ind][1])
                depth_valid = True
                self._last_depth[tid] = (depth_mm, depth_conf)
            elif tid in self._last_depth:
                depth_mm, depth_conf = self._last_depth[tid]     # 外推帧：保留数值但标记无效
            targets.append(
                TrackedTarget(
                    track_id=tid,
                    x1=float(row[0]), y1=float(row[1]), x2=float(row[2]), y2=float(row[3]),
                    score=float(row[5]), class_id=int(row[6]), is_matched=True,
                    depth_mm=depth_mm, depth_valid=depth_valid, depth_conf=depth_conf,
                    velocity_xy=velocities.get(tid),
                )
            )
        return targets

    def reset(self) -> None:
        # boxmot 追踪器大多无显式 reset，重建实例
        self.inner.__init__(**self._init_kwargs) if hasattr(self, "_init_kwargs") else None


def create_adapter_tracker(
    name: str,
    high_thresh: float = 0.7,
    low_thresh: float = 0.1,
    max_age: int = 30,
    min_hits: int = 3,
    iou_thresh: float = 0.3,
    frame_rate: int = 20,
    device: Any = None,
) -> BaseTracker:
    try:
        import boxmot
    except ImportError as e:
        raise ImportError(
            "boxmot 未安装。请在根目录运行 `uv sync` 安装依赖（含 boxmot==25.0.0）"
        ) from e

    if name not in _KWARGS_BUILDERS:
        raise ValueError(
            f"未知 boxmot 追踪器 '{name}'，可选：{sorted(_KWARGS_BUILDERS)}"
        )
    device = _resolve_reid_device(device)
    cls = boxmot.HybridSort
    kwargs = _KWARGS_BUILDERS[name](high_thresh, low_thresh, max_age, min_hits, iou_thresh, frame_rate, device)
    tracker = BoxmotTracker(name, cls(**kwargs))
    tracker._init_kwargs = kwargs
    return tracker
