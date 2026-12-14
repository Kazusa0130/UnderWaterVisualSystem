# -*- coding: utf-8 -*-
"""低分救援距离门（倒影诊断修复③，见 report_diag_id_switch.md §根因②）。

问题：hybridsort 的低分救援段（use_byte）会把"离所有轨迹都很远"的低分检出
远距离捕获进既有轨迹——诊断实测 id1 在 coasting 期把 242px 外的带内幽灵碎片
（conf 0.30）拖上轨迹链，随后贴上 conf 0.7-0.8 的镜像串，形成用户所见
"id1 跑到幽灵位置"的错位。反事实：关 ReID（use_embeddings=False）虽消除该
捕获，但换出"既有轨迹复活时吞掉新目标"的替代错误——不能一刀切。

本门在检测后、跟踪前过滤：低分检出（conf < CONF_MAX）若与上一帧所有轨迹
中心的距离均超过 MAX_DIST_PX，则丢弃；高分检出不受限（新目标合法新生，
如诊断中 id7 conf0.8 独立新生不受影响）。逐帧无状态，只依赖上一帧轨迹框。

接口：update(tracked) 每帧在 tracker.update 之后调用；filter(detections) 在
tracker.update 之前调用，返回 (kept, dropped_n)。
"""

from typing import Optional

import numpy as np

import config as cfg


class RescueGate:
    """低分救援距离门：防止 coasting 轨迹远距离捕获幽灵碎片。"""

    def __init__(self, max_dist_px: Optional[float] = None,
                 conf_max: Optional[float] = None, enabled: Optional[bool] = None):
        self.enabled = cfg.RESCUE_GATE_ENABLED if enabled is None else enabled
        self.max_dist = cfg.RESCUE_GATE_MAX_DIST_PX if max_dist_px is None else max_dist_px
        self.conf_max = cfg.RESCUE_GATE_CONF_MAX if conf_max is None else conf_max
        self._prev_centers = []       # 上一帧轨迹中心 [(cx, cy)]
        self.total_dropped = 0        # 诊断计数

    def update(self, tracked):
        """tracker.update 之后调用：记录本帧轨迹中心（TrackedTarget 同构，x1..y2）。"""
        if not self.enabled:
            return
        self._prev_centers = [((t.x1 + t.x2) / 2.0, (t.y1 + t.y2) / 2.0) for t in tracked]

    def filter(self, detections):
        """tracker.update 之前调用：返回 (kept, dropped_n)。"""
        if not self.enabled or not self._prev_centers:
            return list(detections), 0
        kept, dropped = [], 0
        for d in detections:
            if d.score >= self.conf_max:
                kept.append(d)
                continue
            cx, cy = (d.x1 + d.x2) / 2.0, (d.y1 + d.y2) / 2.0
            dists = [float(np.hypot(cx - px, cy - py)) for (px, py) in self._prev_centers]
            if dists and min(dists) > self.max_dist:
                dropped += 1
                self.total_dropped += 1
                continue
            kept.append(d)
        return kept, dropped
