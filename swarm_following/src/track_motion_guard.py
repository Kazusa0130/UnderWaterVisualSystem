# -*- coding: utf-8 -*-
"""纯运动状态的原像/倒影配对。

模块使用 tracker 的中心点、框宽和可选卡尔曼速度，不读取镜像轴、检测区域或目标外观。
对图像坐标 ``(x, y)``，倒影运动的约束是 ``vx_a ~= vx_b``、
``vy_a ~= -vy_b``。这使得镜像轴的位置完全不参与判断。

待匹配池按分数选取达到总分阈值的组合。匹配时中心较低的轨迹标为原像，
中心较高的标为倒影。两条轨迹均保留在 tracker 输出里。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from itertools import combinations
from typing import Iterable, Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class MotionMirrorConfig:
    fps: float = 30.0
    window_s: float = 1.0
    history_s: float = 4.0
    lag_s: float = 0.20
    noise_floor_px: float = 2.0
    pair_score_min: float = 0.68
    position_weight: float = 0.30
    velocity_weight: float = 0.20
    release_score_min: float = 0.55
    release_hold_s: float = 0.30
    mean_normalize: bool = False


def _motion_agreement(a: np.ndarray, b: np.ndarray, noise: float) -> tuple[float, float]:
    """按轴比较同步样本的残差能量，减小少数异常中心点的影响。"""
    # 使用饱和权重，确保同一对样本的残差和能量按同样的权重统计。
    energy = a * a + b * b
    cap = np.quantile(energy, 0.8, axis=0) + noise**2
    weights = cap / np.maximum(energy, cap)
    residual = np.mean(weights * (a - b)**2, axis=0)
    scale = 2.0 * np.mean(weights * energy, axis=0) + noise**2
    scores = 1.0 - np.sqrt(np.clip(residual / scale, 0.0, 1.0))
    return float(scores[0]), float(scores[1])


class TrackMotionMirrorGuard:
    """在 tracker 输出之后，用横向同步和纵向反向运动识别配对。

    ``suppress`` 参数也保留兼容性，纯运动模式始终保留所有轨迹。
    """

    def __init__(self, config: Optional[MotionMirrorConfig] = None,
                 enabled: bool = True) -> None:
        self.cfg = config or MotionMirrorConfig()
        self.enabled = bool(enabled)
        self._history: dict[int, deque[tuple[float, float, float, float, float, float]]] = {}
        self._pending_ids: set[int] = set()
        self._matched_pairs: dict[tuple[int, int], dict] = {}
        self._weak_since: dict[tuple[int, int], float] = {}
        self._frame = -1

    def reset(self) -> None:
        self._history.clear()
        self._pending_ids.clear()
        self._matched_pairs.clear()
        self._weak_since.clear()
        self._frame = -1

    def _append(self, tracked: Iterable, now: float) -> set[int]:
        current: set[int] = set()
        for target in tracked:
            if not getattr(target, "is_matched", True):
                continue
            tid = int(target.track_id)
            cx = (float(target.x1) + float(target.x2)) * 0.5
            cy = (float(target.y1) + float(target.y2)) * 0.5
            width = max(float(target.x2) - float(target.x1), 1.0)
            velocity = getattr(target, "velocity_xy", None)
            vx, vy = velocity if velocity is not None else (np.nan, np.nan)
            self._history.setdefault(tid, deque()).append((now, cx, cy, width, vx, vy))
            current.add(tid)
        cutoff = now - self.cfg.history_s
        for tid, hist in list(self._history.items()):
            while hist and hist[0][0] < cutoff:
                hist.popleft()
            if not hist:
                del self._history[tid]
        return current

    def _features(self, a_id: int, b_id: int, now: float) -> Optional[dict]:
        cfg = self.cfg
        cutoff = now - cfg.window_s
        a = np.asarray([p for p in self._history[a_id] if p[0] >= cutoff])
        b = np.asarray([p for p in self._history[b_id] if p[0] >= cutoff])
        if min(len(a), len(b)) < 3:
            return None
        times, a_indices, b_indices = np.intersect1d(a[:, 0], b[:, 0], return_indices=True)
        if len(times) < 3:
            return None
        span = float(times[-1] - times[0])

        a_shared, b_shared = a[a_indices], b[b_indices]
        pa = a_shared[:, 1:3]
        pb = b_shared[:, 1:3] * (1.0, -1.0)
        # 多帧位移降低逐帧求导对水纹和检测框抖动的放大。
        lag = max(cfg.lag_s, 1.0 / cfg.fps)
        starts = np.searchsorted(times, times - lag + 1e-9, side="right") - 1
        ends = np.flatnonzero(starts >= 0)
        duration = times[ends] - times[starts[ends]]
        ends = ends[duration <= lag + 1.0 / cfg.fps + 1e-9]
        if len(ends) < 3:
            # 短轨迹或断档时用相邻真实观测，按实际时差换算，不生成中间观测。
            ends = np.arange(1, len(times))
            starts = ends - 1
        else:
            starts = starts[ends]
        factor = (lag / (times[ends] - times[starts]))[:, None]
        da = (pa[ends] - pa[starts]) * factor
        db = (pb[ends] - pb[starts]) * factor
        vertical_speed = float(min(np.median(np.abs(da[:, 1])),
                                   np.median(np.abs(db[:, 1]))) / lag)

        step_x, step_y = _motion_agreement(da, db, cfg.noise_floor_px)
        # 中心化去掉任意横纵坐标偏移。残差能量同时取决于双方方差和交叉协方差。
        shape_x, shape_y = _motion_agreement(pa - np.median(pa, axis=0),
                                             pb - np.median(pb, axis=0), cfg.noise_floor_px)
        x_score = (step_x + shape_x) / 2.0
        y_score = (step_y + shape_y) / 2.0
        sample_support = min(1.0, (len(times) - 1) / (cfg.fps * lag))
        vertical_support = min(1.0, vertical_speed / 3.0)
        trajectory_score = sample_support * (0.4 * x_score + 0.6 * y_score * vertical_support)

        # 用局部目标尺度度量横向对齐，不估计水面位置。
        width_scale = (a_shared[:, 3] + b_shared[:, 3]) * 0.5 + cfg.noise_floor_px
        x_offset = float(np.median(np.abs(pa[:, 0] - pb[:, 0]) / width_scale))
        position_score = float(np.exp(-0.5 * (x_offset / 0.70)**2))

        va, vb = a_shared[:, 4:6], b_shared[:, 4:6]
        valid_velocity = np.isfinite(va).all(axis=1) & np.isfinite(vb).all(axis=1)
        velocity_score = None
        if np.count_nonzero(valid_velocity) >= max(3, len(times) / 2):
            # 卡尔曼速度是 px/frame，转成 lag 秒内的位移，与观测分值使用相同噪声量纲。
            interval_frames = cfg.fps * lag
            vx_score, vy_score = _motion_agreement(va[valid_velocity] * interval_frames,
                                                   vb[valid_velocity] * (1.0, -1.0) * interval_frames,
                                                   cfg.noise_floor_px)
            velocity_score = sample_support * (0.4 * vx_score + 0.6 * vy_score * vertical_support)
        score = self._weighted_score(trajectory_score, position_score, velocity_score)
        return {
            "a": a_id, "b": b_id,
            "x_step_score": step_x, "y_step_score": step_y,
            "x_shape_score": shape_x, "y_shape_score": shape_y,
            "min_vertical_speed": vertical_speed, "span_s": span,
            "shared_observations": len(times),
            "trajectory_score": trajectory_score, "position_score": position_score,
            "velocity_score": velocity_score, "normalized_x_offset": x_offset,
            "score": score,
        }

    def _weighted_score(self, trajectory: float, position: float, velocity: float | None) -> float:
        position_weight = self.cfg.position_weight
        velocity_weight = self.cfg.velocity_weight if velocity is not None else 0.0
        return ((1.0 - position_weight - velocity_weight) * trajectory
                + position_weight * position + velocity_weight * (velocity or 0.0))

    def _normalize_candidate_scores(self, candidates: list[dict]) -> None:
        """Divide each measured component by its mean among this frame's candidates."""
        means = {}
        for name in ("trajectory_score", "position_score", "velocity_score"):
            values = [pair[name] for pair in candidates if pair[name] is not None]
            means[name] = sum(values) / len(values) if values else None
        for pair in candidates:
            normalized = {}
            for name, mean in means.items():
                value = pair[name]
                if value is not None:
                    normalized[name] = value / mean if mean is not None and mean > 1e-9 else value
            pair["normalization_means"] = means
            pair["normalized_scores"] = normalized
            pair["ranking_score"] = self._weighted_score(
                normalized["trajectory_score"], normalized["position_score"],
                normalized.get("velocity_score"),
            )

    def _release_pair(self, key: tuple[int, int]) -> None:
        del self._matched_pairs[key]
        self._weak_since.pop(key, None)
        self._pending_ids.update(key)

    def update(self, tracked: Sequence, frame_idx: Optional[int] = None,
               t: Optional[float] = None, suppress: bool = True) -> tuple[list, dict]:
        if frame_idx is None:
            frame_idx = self._frame + 1
        frame_idx = int(frame_idx)
        if t is None:
            t = frame_idx / max(self.cfg.fps, 1e-6)
        now = float(t)
        self._frame = frame_idx
        targets = list(tracked)
        if not self.enabled:
            return targets, {"enabled": False, "suppressed_ids": [], "n_suppressed": 0,
                             "confirmed_pairs": [], "recognized_pairs": [], "released_pairs": [],
                             "pending_ids": []}
        # 在追加本帧观测前检查断档，避免回归的 ID 把旧配对直接带回来。
        pair_cutoff = now - min(self.cfg.window_s, self.cfg.history_s)
        for key in list(self._matched_pairs):
            if any(self._history[tid][-1][0] < pair_cutoff for tid in key):
                self._release_pair(key)
        current_ids = self._append(targets, now)
        released_pairs = []
        for key, pair in list(self._matched_pairs.items()):
            features = self._features(*key, now) if current_ids.issuperset(key) else None
            if features is None or features["score"] >= self.cfg.release_score_min:
                self._weak_since.pop(key, None)
                continue
            weak_since = self._weak_since.setdefault(key, now)
            if now - weak_since + 1e-9 >= self.cfg.release_hold_s:
                released_pairs.append({"reflection_id": pair["reflection_id"],
                                       "source_id": pair["source_id"], "score": features["score"]})
                self._release_pair(key)
        matched_ids = {tid for key in self._matched_pairs for tid in key}
        self._pending_ids.intersection_update(self._history)
        self._pending_ids.update(current_ids - matched_ids)

        scored = []
        for a_id, b_id in combinations(sorted(self._pending_ids & current_ids), 2):
            a_y = self._history[a_id][-1][2]
            b_y = self._history[b_id][-1][2]
            if a_y == b_y:
                continue
            features = self._features(a_id, b_id, now)
            if features is not None and features["score"] >= self.cfg.pair_score_min:
                reflection_id, source_id = (a_id, b_id) if a_y < b_y else (b_id, a_id)
                scored.append({**features, "reflection_id": reflection_id, "source_id": source_id})

        for pair in scored:
            pair["ranking_score"] = pair["score"]
        if self.cfg.mean_normalize:
            self._normalize_candidate_scores(scored)
        ranked = sorted(scored, key=lambda pair: (-pair["ranking_score"], pair["a"], pair["b"]))
        by_id: dict[int, list[dict]] = {}
        for record in ranked:
            for tid in (record["a"], record["b"]):
                by_id.setdefault(tid, []).append(record)
        newly_confirmed = []
        for record in ranked:
            key = (record["a"], record["b"])
            if not self._pending_ids.issuperset(key):
                continue
            # 归一化只影响当帧候选竞争。确认门槛和持续复评沿用原分。
            runner_up = max((other["ranking_score"] for tid in key for other in by_id[tid]
                             if other is not record), default=None)
            margin = record["ranking_score"] - runner_up if runner_up is not None else None
            self._pending_ids.difference_update(key)
            record["runner_up_score"] = runner_up
            record["score_margin"] = margin
            self._matched_pairs[key] = record
            newly_confirmed.append(record.copy())

        visible_ids = {int(target.track_id) for target in targets}
        recognized = [record.copy() for key, record in self._matched_pairs.items()
                      if not visible_ids.isdisjoint(key)]
        return targets, {
            "enabled": True, "suppressed_ids": [], "n_suppressed": 0,
            "confirmed_pairs": newly_confirmed, "recognized_pairs": recognized,
            "released_pairs": released_pairs,
            "pending_ids": sorted(self._pending_ids), "axis_used": False,
        }


def reflection_roles(info: dict,
                     visible_ids: Optional[set[int]] = None) -> dict[int, int]:
    """把单帧配对结果压成 {倒影轨迹 id: 原像轨迹 id} 映射。

    主算法（src/pipeline.py）、效果视频与演示脚本统一从这里取角色，避免各处重复
    实现 recognized_pairs 的映射规则。visible_ids 给定时只保留本帧仍可见的倒影
    轨迹：配对关系仍有效但倒影已消失时，不返回该 id（否则会去标注/门控一个本帧
    不存在的轨迹）。
    """
    roles: dict[int, int] = {}
    for record in info.get("recognized_pairs", ()) or ():
        try:
            reflection_id = int(record["reflection_id"])
            source_id = int(record["source_id"])
        except (KeyError, TypeError, ValueError):
            continue
        if visible_ids is not None and reflection_id not in visible_ids:
            continue
        roles.setdefault(reflection_id, source_id)
    return roles
