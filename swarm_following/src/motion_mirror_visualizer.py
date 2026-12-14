# -*- coding: utf-8 -*-
"""倒影可视化子模块。

可视化只消费 tracker 输出和 post-track 识别得到的角色映射，不参与任何
识别、过滤或控制决策。``MotionMirrorVisualizer`` 可以叠加到主线已有画面，
``CleanRenderer`` 提供效果视频和独立 demo 使用的完整轨迹渲染。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

import cv2
import numpy as np


FONT = cv2.FONT_HERSHEY_SIMPLEX
TRAIL_LEN = 60
TRAIL_GAP_PX = 80.0
TRAIL_PRUNE_FRAMES = 120
HUE_STEP = 111
LABEL_SCALE = 0.6
INFO_SCALE = 0.5


@dataclass(frozen=True)
class MotionMirrorVisualizationConfig:
    """倒影可视化参数。"""

    trail_len: int = TRAIL_LEN
    trail_gap_px: float = TRAIL_GAP_PX
    trail_prune_frames: int = TRAIL_PRUNE_FRAMES
    hue_step: int = HUE_STEP
    label_scale: float = LABEL_SCALE
    info_scale: float = INFO_SCALE
    show_trails: bool = True
    show_labels: bool = True
    show_boxes: bool = True


def center(target) -> tuple[int, int]:
    """返回 tracker 目标的中心点。"""
    return (int(round((float(target.x1) + float(target.x2)) * 0.5)),
            int(round((float(target.y1) + float(target.y2)) * 0.5)))


def id_color(track_id: int, hue_step: int = HUE_STEP) -> tuple[int, int, int]:
    """为轨迹 ID 生成稳定的 BGR 颜色。"""
    hue = (int(track_id) * int(hue_step)) % 180
    bgr = cv2.cvtColor(np.array([[[hue, 235, 255]]], dtype=np.uint8), cv2.COLOR_HSV2BGR)
    return tuple(int(value) for value in bgr[0, 0])


class MotionMirrorVisualizer:
    """可叠加到任意主线画面的倒影可视化器。

    ``roles`` 的键是倒影轨迹 ID，值是对应原像轨迹 ID。倒影与原像共享
    原像颜色，便于在遮挡和重新出现时保持同一身份视觉提示。
    """

    def __init__(self, config: Optional[MotionMirrorVisualizationConfig] = None):
        self.config = config or MotionMirrorVisualizationConfig()
        self._trails: dict[int, deque[tuple[float, float]]] = {}
        self._unseen: dict[int, int] = {}

    def reset(self) -> None:
        self._trails.clear()
        self._unseen.clear()

    def _update_trails(self, tracked: Sequence) -> None:
        seen: set[int] = set()
        for target in tracked:
            tid = int(target.track_id)
            seen.add(tid)
            if self._unseen.get(tid, 0) > self.config.trail_len:
                self._trails.pop(tid, None)
            trail = self._trails.setdefault(tid, deque(maxlen=max(2, self.config.trail_len)))
            cx, cy = center(target)
            trail.append((float(cx), float(cy)))
            self._unseen[tid] = 0
        for tid in list(self._trails):
            if tid in seen:
                continue
            self._unseen[tid] = self._unseen.get(tid, 0) + 1
            if self._unseen[tid] > self.config.trail_prune_frames:
                self._trails.pop(tid, None)
                self._unseen.pop(tid, None)

    @staticmethod
    def _role_color(tid: int, roles: Mapping[int, int], hue_step: int) -> tuple[int, int, int]:
        return id_color(int(roles.get(int(tid), int(tid))), hue_step=hue_step)

    def _draw_trails(self, frame: np.ndarray, tracked: Sequence,
                     roles: Mapping[int, int]) -> None:
        if not self.config.show_trails:
            return
        visible_ids = {int(target.track_id) for target in tracked}
        for tid, trail in self._trails.items():
            if tid not in visible_ids or len(trail) < 2:
                continue
            points = list(trail)
            color = self._role_color(tid, roles, self.config.hue_step)
            n_points = len(points)
            for index in range(1, n_points):
                ax, ay = points[index - 1]
                bx, by = points[index]
                if np.hypot(bx - ax, by - ay) > self.config.trail_gap_px:
                    continue
                fraction = index / float(n_points - 1)
                faded = tuple(int(value * (0.35 + 0.65 * fraction)) for value in color)
                thickness = 1 if fraction < 0.5 else 2
                cv2.line(frame, (int(ax), int(ay)), (int(bx), int(by)), faded,
                         thickness, cv2.LINE_AA)

    @staticmethod
    def _label_position(x1: int, y1: int, text: str, scale: float,
                        width: int, height: int) -> tuple[int, int, int, int]:
        (text_width, text_height), baseline = cv2.getTextSize(text, FONT, scale, 1)
        label_x = min(max(2, x1), max(2, width - text_width - 8))
        label_y = y1 - text_height - baseline - 6
        if label_y < 2:
            label_y = min(y1 + 2, max(2, height - text_height - baseline - 4))
        return label_x, label_y, text_width, text_height + baseline

    def _draw_target(self, frame: np.ndarray, target, roles: Mapping[int, int],
                     *, draw_box: bool, draw_label: bool) -> None:
        height, width = frame.shape[:2]
        x1, y1 = max(0, int(target.x1)), max(0, int(target.y1))
        x2, y2 = min(width - 1, int(target.x2)), min(height - 1, int(target.y2))
        tid = int(target.track_id)
        reflection_source = roles.get(tid)
        color = self._role_color(tid, roles, self.config.hue_step)
        if draw_box:
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
            cx, cy = center(target)
            cv2.circle(frame, (cx, cy), 4, (16, 24, 30), -1, cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), 2, color, -1, cv2.LINE_AA)
        if not draw_label or not self.config.show_labels:
            return
        text = (f"Mirror: id {reflection_source}" if reflection_source is not None
                else f"Track: id {tid}")
        label_x, label_y, text_width, text_height = self._label_position(
            x1, y1, text, self.config.label_scale, width, height)
        cv2.rectangle(frame, (label_x, label_y),
                      (label_x + text_width + 6, label_y + text_height + 6),
                      color, -1)
        cv2.putText(frame, text, (label_x + 3, label_y + text_height + 3),
                    FONT, self.config.label_scale, (255, 255, 255), 1, cv2.LINE_AA)

    def render(self, frame: np.ndarray, tracked: Sequence,
               roles: Optional[Mapping[int, int]] = None,
               frame_idx: Optional[int] = None, t_s: Optional[float] = None,
               *, draw_tracks: bool = True, draw_info: bool = False,
               info_text: Optional[str] = None) -> tuple[np.ndarray, dict[str, int]]:
        """更新状态并渲染，返回画面和当前角色计数。"""
        normalized_roles = {int(key): int(value) for key, value in (roles or {}).items()}
        targets = list(tracked)
        self._update_trails(targets)
        self._draw_trails(frame, targets, normalized_roles)

        source_ids = set(normalized_roles.values())
        counts = {"source": 0, "mirror": 0, "unmatched": 0}
        for target in targets:
            tid = int(target.track_id)
            is_mirror = tid in normalized_roles
            if is_mirror:
                counts["mirror"] += 1
            elif tid in source_ids:
                counts["source"] += 1
            else:
                counts["unmatched"] += 1
            if draw_tracks:
                self._draw_target(frame, target, normalized_roles,
                                  draw_box=self.config.show_boxes, draw_label=True)
            elif is_mirror:
                self._draw_target(frame, target, normalized_roles,
                                  draw_box=self.config.show_boxes, draw_label=True)

        if draw_info and frame_idx is not None:
            if info_text is None:
                elapsed = int(t_s or 0.0)
                minutes, seconds = divmod(elapsed, 60)
                info_text = f"{minutes:02d}:{seconds:02d}  f{frame_idx}  tracks {len(targets)}"
            (text_width, text_height), baseline = cv2.getTextSize(
                info_text, FONT, self.config.info_scale, 1)
            ix, iy = 8, frame.shape[0] - 10
            cv2.rectangle(frame, (ix - 2, iy - text_height - baseline - 4),
                          (ix + text_width + 4, iy + baseline + 2), (0, 0, 0), -1)
            cv2.putText(frame, info_text, (ix, iy), FONT, self.config.info_scale,
                        (255, 255, 255), 1, cv2.LINE_AA)
        return frame, counts

    def overlay(self, frame: np.ndarray, tracked: Sequence,
                roles: Optional[Mapping[int, int]] = None,
                frame_idx: Optional[int] = None, t_s: Optional[float] = None,
                *, draw_tracks: bool = False, draw_info: bool = False) -> np.ndarray:
        """将倒影专属叠加合入已有主线画面。"""
        self.render(frame, tracked, roles, frame_idx, t_s,
                    draw_tracks=draw_tracks, draw_info=draw_info)
        return frame


class CleanRenderer(MotionMirrorVisualizer):
    """效果视频使用的完整轨迹渲染器。"""

    def __init__(self, trail_len: int = TRAIL_LEN):
        super().__init__(MotionMirrorVisualizationConfig(trail_len=trail_len))

    def draw(self, frame: np.ndarray, tracked: Sequence, frame_abs: int,
             t_s: float, roles: Optional[Mapping[int, int]] = None) -> np.ndarray:
        self.render(frame, tracked, roles, frame_abs, t_s,
                    draw_tracks=True, draw_info=True)
        return frame


__all__ = [
    "CleanRenderer",
    "FONT",
    "HUE_STEP",
    "INFO_SCALE",
    "LABEL_SCALE",
    "MotionMirrorVisualizationConfig",
    "MotionMirrorVisualizer",
    "TRAIL_GAP_PX",
    "TRAIL_LEN",
    "TRAIL_PRUNE_FRAMES",
    "center",
    "id_color",
]
