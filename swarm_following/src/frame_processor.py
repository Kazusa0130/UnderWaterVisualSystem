"""Shared per-frame perception. Each processor owns one stream's tracking state."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import time
from typing import TYPE_CHECKING

import numpy as np

from depth_module import attach_depth, attach_target_depth
from detector import DetectResult
from motion_mirror_recognizer import MotionMirrorRecognizer, reflection_roles
from rescue_gate import RescueGate
from track import BaseTracker, TrackedTarget

if TYPE_CHECKING:
    from depth_module import DepthFrame


@dataclass(frozen=True)
class FramePacket:
    # Index and timestamp are relative to the start of the processing session.
    index: int
    timestamp_s: float
    left: np.ndarray
    right: np.ndarray | None = None


@dataclass(frozen=True)
class FrameResult:
    detection: DetectResult
    tracked: list[TrackedTarget]
    roles: dict[int, int] = field(default_factory=dict)
    motion_info: dict = field(default_factory=dict)
    diagnostic_frame: np.ndarray | None = None
    depth_frame: DepthFrame | None = None
    track_ms: float = 0.0
    total_ms: float = 0.0


def apply_motion_roles(tracked, motion_info: dict, suppress: bool = False,
                       ) -> tuple[list[TrackedTarget], dict[int, int]]:
    targets = list(tracked)
    roles = reflection_roles(motion_info, {int(t.track_id) for t in targets})
    return (without_reflections(targets, roles) if suppress else targets), roles


def without_reflections(tracked: list[TrackedTarget], roles: dict[int, int],
                        ) -> list[TrackedTarget]:
    return [target for target in tracked if int(target.track_id) not in roles]


def submit_depth(packet: FramePacket, runner):
    if runner is not None and packet.right is not None:
        return runner.submit(packet.left, packet.right)
    return None


def finish_depth(job, runner, detections) -> DepthFrame | None:
    """兼容旧路径：等待深度结果并附着到 Detection 列表。"""
    if job is None:
        return None
    try:
        depth_frame = job.result()
        attach_depth(detections, depth_frame, runner.module)
        return depth_frame
    except Exception as exc:
        print(f"[pipeline] 深度模块异常，本帧跳过: {exc}")
        return None


def finish_target_depth(job, runner, tracked: list[TrackedTarget]) -> DepthFrame | None:
    """追踪完成后汇合深度结果，并估计每个最终追踪目标的深度 Z 与三维距离 D。"""
    if job is None:
        return None
    try:
        depth_frame = job.result()
        if tracked:
            attach_target_depth(tracked, depth_frame, runner.module)
        return depth_frame
    except Exception as exc:
        print(f"[pipeline] 深度模块异常，本帧跳过: {exc}")
        return None


class FrameProcessor:
    """Run stereo depth in parallel with detection + filtering + tracking, then estimate target depth & distance."""

    def __init__(self, detect: Callable[[FramePacket], DetectResult],
                 tracker: BaseTracker, recognizer: MotionMirrorRecognizer, *,
                 rescue_gate: RescueGate | None = None, depth_runner=None,
                 suppress: bool = False):
        self.detect = detect
        self.tracker = tracker
        self.recognizer = recognizer
        self.rescue_gate = rescue_gate
        self.depth_runner = depth_runner
        self.suppress = suppress

    def process(self, packet: FramePacket) -> FrameResult:
        t0 = time.perf_counter()
        # 与检测+追踪整条分支同帧并行启动双目深度估计
        depth_job = submit_depth(packet, self.depth_runner)

        t_track0 = time.perf_counter()
        detection = self.detect(packet)
        detections = detection.detections

        if self.rescue_gate is not None:
            detections, _ = self.rescue_gate.filter(detections)

        tracked = self.tracker.update(detections, packet.left)
        motion = self.recognizer.recognize(tracked, frame_idx=packet.index, t=packet.timestamp_s)
        tracked = without_reflections(motion.tracked, motion.roles) if self.suppress else motion.tracked
        if self.rescue_gate is not None:
            self.rescue_gate.update(tracked)
        track_ms = (time.perf_counter() - t_track0) * 1000.0

        # 追踪完成后与深度分支汇合，按最终追踪框估计每个目标的深度与三维距离
        depth_frame = finish_target_depth(depth_job, self.depth_runner, tracked)
        total_ms = (time.perf_counter() - t0) * 1000.0
        return FrameResult(
            detection, tracked, roles=motion.roles,
            motion_info=motion.info,
            depth_frame=depth_frame, track_ms=track_ms, total_ms=total_ms,
        )
