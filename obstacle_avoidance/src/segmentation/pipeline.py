"""Same-frame parallel depth and semantic inference with explicit CUDA stream ownership."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Lock
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np

from algorithms.avoidance import ColumnAvoidancePlanner
from algorithms.waypoint_planner import RGBDWaypointPlanner
from depth import StereoDepth, StereoDepthEstimator
from segmentation.fusion import FusionResult, fuse_semantic_depth

if TYPE_CHECKING:
    from visualization.recorder import PipelineVideoRecorder


@dataclass(frozen=True, eq=False)
class PerceptionResult:
    frame_id: int
    depth: StereoDepth
    fusion: FusionResult
    depth_ms: float
    segmentation_ms: float
    total_ms: float


class SemanticDepthPipeline:
    """One frame in flight; two branch workers; fusion occurs only after both complete."""

    def __init__(
        self, estimator: StereoDepthEstimator, segmenter, planner: ColumnAvoidancePlanner,
        *, confidence_threshold: float = 0.30,
        min_component_pixels: int = 32, cuda_device: str | None = None,
        obstacle_class_ids: frozenset[int] | None = None,
        glass_class_ids: frozenset[int] | None = None,
        waypoint_planner: RGBDWaypointPlanner | None = None,
        recorder: PipelineVideoRecorder | None = None,
    ) -> None:
        self.estimator = estimator
        self.segmenter = segmenter
        self.planner = planner
        self.confidence_threshold = confidence_threshold
        self.min_component_pixels = min_component_pixels
        self.obstacle_class_ids = obstacle_class_ids
        self.glass_class_ids = glass_class_ids
        self.waypoint_planner = waypoint_planner or RGBDWaypointPlanner()
        self.recorder = recorder
        self._prev_heading_rad: float | None = None
        self._lock = Lock()
        self._torch = None
        self._streams = (None, None)
        if cuda_device is not None:
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("Parallel CUDA inference requires an available CUDA GPU")
            self._torch = torch
            self._streams = tuple(torch.cuda.Stream(device=cuda_device) for _ in range(2))
            for stream in self._streams:
                stream.wait_stream(torch.cuda.current_stream(cuda_device))
        self._workers = ThreadPoolExecutor(max_workers=2, thread_name_prefix="perception")

    def _run_branch(self, branch_id, callback, *args):
        started = perf_counter()
        if self._torch is None:
            result = callback(*args)
        else:
            stream = self._streams[branch_id]
            with self._torch.cuda.stream(stream):
                result = callback(*args)
            stream.synchronize()
        return result, (perf_counter() - started) * 1000

    def _segment(self, left):
        return self.segmenter(left)

    def reset_temporal_state(self) -> None:
        with self._lock:
            self._prev_heading_rad = None

    def process(
        self,
        frame_id: int,
        left: np.ndarray,
        right: np.ndarray,
        *,
        record: bool = True,
    ) -> PerceptionResult:
        with self._lock:
            started = perf_counter()
            rectified_left, rectified_right = self.estimator.rectify_pair(left, right)
            depth_future = self._workers.submit(
                self._run_branch, 0, self.estimator.estimate_rectified,
                rectified_left, rectified_right,
            )
            semantic_future = self._workers.submit(
                self._run_branch, 1, self._segment, rectified_left.copy(),
            )
            try:
                depth, depth_ms = depth_future.result()
                semantics, semantic_ms = semantic_future.result()
            finally:
                for future in (depth_future, semantic_future):
                    try:
                        future.result()
                    except Exception:
                        pass
            fusion = fuse_semantic_depth(
                depth, semantics, self.planner,
                fx=self.estimator.geometry.fx, cx=self.estimator.geometry.cx,
                fy=self.estimator.geometry.fy, cy=self.estimator.geometry.cy,
                confidence_threshold=self.confidence_threshold,
                min_component_pixels=self.min_component_pixels,
                obstacle_class_ids=self.obstacle_class_ids,
                glass_class_ids=self.glass_class_ids,
                waypoint_planner=self.waypoint_planner,
                prev_heading_rad=self._prev_heading_rad,
                left_rgb=depth.left,
            )
            if fusion.waypoint_plan is not None and fusion.waypoint_plan.heading_rad is not None:
                self._prev_heading_rad = fusion.waypoint_plan.heading_rad
            result = PerceptionResult(
                frame_id, depth, fusion, depth_ms, semantic_ms,
                (perf_counter() - started) * 1000,
            )
            if self.recorder is not None and record:
                self.recorder.record(left, right, result, geometry=self.estimator.geometry)
            return result

    def close(self) -> None:
        try:
            if self.recorder is not None:
                self.recorder.close()
        finally:
            self._workers.shutdown(wait=True, cancel_futures=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
