# -*- coding: utf-8 -*-
"""跟踪后的倒影识别模块。

该模块只接收 tracker 输出，不参与检测、几何倒影过滤或可视化。底层运动
匹配器保留在 ``track_motion_guard``，这里提供主线使用的 post-track 识别
接口，并把识别结果整理成可直接交给下游的轨迹角色映射。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

from track_motion_guard import MotionMirrorConfig, TrackMotionMirrorGuard, reflection_roles


@dataclass(frozen=True)
class MotionMirrorResult:
    """单帧倒影识别结果。"""

    tracked: list
    info: dict
    roles: dict[int, int]


class MotionMirrorRecognizer(TrackMotionMirrorGuard):
    """在 tracker 输出之后识别原像与倒影轨迹。

    ``update`` 保留底层守卫的兼容接口。主线代码使用 ``recognize``，获得
    tracker 输出、原始识别信息和 ``{reflection_id: source_id}`` 角色映射。
    """

    def recognize(self, tracked: Sequence, frame_idx: Optional[int] = None,
                  t: Optional[float] = None) -> MotionMirrorResult:
        visible = list(tracked)
        updated, info = self.update(visible, frame_idx=frame_idx, t=t, suppress=False)
        roles = reflection_roles(info, {int(target.track_id) for target in updated})
        return MotionMirrorResult(tracked=updated, info=info, roles=roles)


__all__ = [
    "MotionMirrorConfig",
    "MotionMirrorRecognizer",
    "MotionMirrorResult",
    "reflection_roles",
]
