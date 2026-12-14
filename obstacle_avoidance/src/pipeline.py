"""Shared stereo video pipeline coordinating primary LiteAnyStereo V2-M and comparison benchmarks."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
from dataclasses import dataclass
import gc
import json
from math import degrees, isfinite
import os
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
import yaml

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import config as cfg
from algorithms.avoidance import (
    AvoidanceConfig,
    AvoidanceResult,
    ColumnAvoidancePlanner,
)
from config import PROJECT_ROOT, REPLAY_CONFIG_PATH, VIDEO_PATH, resolve_project_path
from depth import (
    FOUNDATION_STEREO_MATCHER_TYPE,
    PRIMARY_MATCHER_TYPE,
    DisparityMatcher,
    StereoDepth,
    StereoDepthEstimator,
    StereoGeometry,
    build_matcher,
    build_stereo_geometry,
    resolve_matcher_settings,
    split_stereo_frame,
)

@dataclass(frozen=True)
class DepthMethodSpec:
    key: str
    label: str
    role: str
    profile: str | None
    is_gpu: bool = True


DEPTH_METHODS: tuple[DepthMethodSpec, ...] = (
    DepthMethodSpec(
        key=PRIMARY_MATCHER_TYPE,
        label="LITEANYSTEREO V2-M [PRIMARY]",
        role="primary",
        profile=None,
        is_gpu=True,
    ),
    DepthMethodSpec(
        key=FOUNDATION_STEREO_MATCHER_TYPE,
        label="FOUNDATIONSTEREO [COMPARE]",
        role="comparison",
        profile=FOUNDATION_STEREO_MATCHER_TYPE,
        is_gpu=True,
    ),
)

DEFAULT_COMPARE_KEYS: tuple[str, ...] = (
    PRIMARY_MATCHER_TYPE,
    FOUNDATION_STEREO_MATCHER_TYPE,
)
DEPTH_METHOD_MAP: dict[str, DepthMethodSpec] = {spec.key: spec for spec in DEPTH_METHODS}


@dataclass
class MethodFrameOutput:
    spec: DepthMethodSpec
    depth: StereoDepth
    active_depth_m: np.ndarray
    active_valid: np.ndarray
    plan: AvoidanceResult
    latency_ms: float

    @property
    def valid_ratio(self) -> float:
        return float(self.active_valid.mean())

    @property
    def median_depth_m(self) -> float | None:
        if not self.active_valid.any():
            return None
        return float(np.median(self.active_depth_m[self.active_valid]))


def compute_depth_agreement(
    primary: MethodFrameOutput, reference: MethodFrameOutput
) -> dict[str, float | bool | None]:
    """Compute depth agreement metrics between primary LiteAnyStereo V2-M and reference FoundationStereo."""
    overlap = primary.active_valid & reference.active_valid
    overlap_ratio = float(overlap.mean())
    if overlap.any():
        abs_diff = np.abs(primary.active_depth_m[overlap] - reference.active_depth_m[overlap])
        mae_m: float | None = float(np.mean(abs_diff))
        median_abs_diff_m: float | None = float(np.median(abs_diff))
    else:
        mae_m = None
        median_abs_diff_m = None

    both_have_heading = (
        primary.plan.heading_rad is not None and reference.plan.heading_rad is not None
    )
    both_stop = primary.plan.heading_rad is None and reference.plan.heading_rad is None
    return {
        "overlap_ratio": overlap_ratio,
        "mean_abs_diff_m": mae_m,
        "median_abs_diff_m": median_abs_diff_m,
        "nav_state_match": bool(both_have_heading or both_stop),
    }


class StereoVideoPipeline:
    """Manage stereo video IO, geometry, primary depth estimation, and comparison reconstruction."""

    def __init__(
        self,
        config_path: Path = REPLAY_CONFIG_PATH,
        video_path: Path | None = None,
        *,
        matcher_factory: Callable[[Mapping], DisparityMatcher] | None = None,
    ) -> None:
        self.config_path = resolve_project_path(config_path).resolve()
        self.config = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        if video_path is not None:
            self.video_path = resolve_project_path(video_path).resolve()
        elif self.config.get("video"):
            self.video_path = resolve_project_path(self.config["video"]).resolve()
        else:
            self.video_path = resolve_project_path(VIDEO_PATH).resolve()
        self._matcher_factory = matcher_factory or build_matcher
        self.capture = cv2.VideoCapture(str(self.video_path))
        if not self.capture.isOpened():
            raise OSError(f"cannot open source video: {self.video_path}")
        self.fps = float(self.capture.get(cv2.CAP_PROP_FPS))
        if not isfinite(self.fps) or self.fps <= 0:
            self.fps = 5.0
        self.total_frames = max(1, int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        ok, first_frame = self.capture.read()
        if not ok or first_frame is None:
            raise OSError(f"cannot read initial frame from: {self.video_path}")
        first_left, _ = split_stereo_frame(first_frame)
        self.image_size = (first_left.shape[1], first_left.shape[0])
        self.geometry: StereoGeometry = build_stereo_geometry(
            self.config["geometry"], self.image_size, base_dir=self.config_path.parent
        )
        self.planner = ColumnAvoidancePlanner(AvoidanceConfig(**self.config["avoidance"]))
        self._estimators: dict[str, StereoDepthEstimator] = {}
        self._frame_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._frame_cache[0] = split_stereo_frame(first_frame)

    def close(self) -> None:
        if self.capture.isOpened():
            self.capture.release()
        self.release_estimators()

    def release_estimators(self) -> None:
        self._estimators.clear()
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def read_stereo(self, frame_id: int) -> tuple[np.ndarray, np.ndarray]:
        frame_id = max(0, min(frame_id, self.total_frames - 1))
        if frame_id in self._frame_cache:
            return self._frame_cache[frame_id]
        if not self.capture.set(cv2.CAP_PROP_POS_FRAMES, frame_id):
            raise OSError(f"cannot seek to frame {frame_id}")
        ok, frame = self.capture.read()
        if not ok or frame is None:
            raise OSError(f"cannot read frame {frame_id}")
        pair = split_stereo_frame(frame)
        if len(self._frame_cache) > 16:
            self._frame_cache.clear()
        self._frame_cache[frame_id] = pair
        return pair

    def get_estimator(self, method_key: str) -> StereoDepthEstimator:
        if method_key in self._estimators:
            return self._estimators[method_key]
        if method_key not in DEPTH_METHOD_MAP:
            allowed = ", ".join(DEPTH_METHOD_MAP)
            raise ValueError(f"Unknown depth method {method_key!r}; expected one of: {allowed}")
        spec = DEPTH_METHOD_MAP[method_key]
        matcher_settings, _ = resolve_matcher_settings(self.config, spec.profile)
        matcher = self._matcher_factory(matcher_settings)
        estimator = StereoDepthEstimator(self.geometry, matcher)
        self._estimators[method_key] = estimator
        return estimator

    def run_method(self, frame_id: int, method_key: str) -> MethodFrameOutput:
        left, right = self.read_stereo(frame_id)
        estimator = self.get_estimator(method_key)
        t0 = perf_counter()
        depth = estimator.estimate(left, right)
        latency_ms = (perf_counter() - t0) * 1000.0
        active_depth = depth.depth_m
        active_valid = depth.valid_mask
        plan = self.planner.plan(active_depth, fx=self.geometry.fx, cx=self.geometry.cx)
        return MethodFrameOutput(
            spec=DEPTH_METHOD_MAP[method_key],
            depth=depth,
            active_depth_m=active_depth,
            active_valid=active_valid,
            plan=plan,
            latency_ms=latency_ms,
        )


def _resolve_cli_or_project_path(path_value: Path | str) -> Path:
    """Resolve an existing CWD-relative path first; otherwise anchor relative to PROJECT_ROOT."""
    candidate = Path(path_value)
    if candidate.is_absolute() or candidate.exists():
        return candidate.resolve()
    return resolve_project_path(candidate).resolve()


def run_obstacle_avoidance_pipeline(
    *,
    config_path: Path | str = cfg.SEMANTIC_CONFIG_PATH,
    video_path: Path | str = cfg.VIDEO_PATH,
    model_path: Path | str = cfg.SEMANTIC_MODEL_PATH,
    output_dir: Path | str = cfg.OUTPUT_DIR,
    start_frame: int = cfg.START_FRAME,
    max_frames: int = cfg.MAX_FRAMES,
    stride: int = cfg.FRAME_STRIDE,
    warmup: int = cfg.WARMUP_FRAMES,
    record: bool = cfg.RECORDING_ENABLED,
    show_preview: bool = cfg.SHOW_PREVIEW,
) -> dict:
    """Run the full parallel stereo depth + semantic segmentation + 3D waypoint avoidance pipeline."""
    from algorithms.waypoint_planner import RGBDWaypointPlanner, WaypointPlannerConfig
    from segmentation.architectures import load_segmenter
    from segmentation.base import (
        CLASS_NAMES,
        resolve_class_ids,
        resolve_default_detection_ids,
        resolve_glass_class_ids,
    )
    from segmentation.pipeline import SemanticDepthPipeline
    from visualization.recorder import build_pipeline_recorder

    if cfg.HF_ENDPOINT:
        os.environ.setdefault("HF_ENDPOINT", cfg.HF_ENDPOINT)

    resolved_cfg_path = _resolve_cli_or_project_path(config_path)
    resolved_video_path = _resolve_cli_or_project_path(video_path)
    resolved_model_path = _resolve_cli_or_project_path(model_path)
    resolved_output_root = resolve_project_path(output_dir)

    raw_cfg = yaml.safe_load(resolved_cfg_path.read_text(encoding="utf-8"))
    seg_cfg = dict(raw_cfg.get("segmentation") or {})
    device = str(seg_cfg.get("device", cfg.DEVICE))
    use_half = bool(seg_cfg.get("half", cfg.USE_HALF))
    conf_thresh = float(seg_cfg.get("confidence_threshold", cfg.CONFIDENCE_THRESHOLD))
    min_comp_px = int(seg_cfg.get("min_component_pixels", cfg.MIN_COMPONENT_PIXELS))
    detection_classes = seg_cfg.get("detection_classes", list(cfg.DETECTION_CLASSES))
    glass_classes = seg_cfg.get("glass_classes", list(cfg.GLASS_CLASSES))

    base_cfg_path = resolved_cfg_path.parent / raw_cfg["base_config"]
    source = StereoVideoPipeline(base_cfg_path, resolved_video_path)
    wp_cfg = WaypointPlannerConfig(**(raw_cfg.get("waypoint_planner") or {}))
    waypoint_planner = RGBDWaypointPlanner(wp_cfg)

    end_frame = (
        source.total_frames
        if max_frames <= 0
        else min(source.total_frames, start_frame + max_frames * stride)
    )
    frame_ids = list(range(start_frame, end_frame, stride))
    if not frame_ids:
        source.close()
        raise ValueError(
            f"No source frames selected (start={start_frame}, max={max_frames}, "
            f"stride={stride}, total={source.total_frames})"
        )

    recorder = build_pipeline_recorder(
        raw_cfg,
        fps=max(1.0, source.fps / float(stride)),
        enabled_override=bool(record),
        output_root_override=resolved_output_root,
        project_root=PROJECT_ROOT,
    )

    durations_ms: list[float] = []
    depth_ms_list: list[float] = []
    seg_ms_list: list[float] = []
    heading_frames = 0
    processed_frames = 0
    interrupted = False
    peak_allocated_mb = 0.0

    try:
        estimator = source.get_estimator(PRIMARY_MATCHER_TYPE)
        segmenter = load_segmenter(resolved_model_path, device, use_half)
        seg_class_names = tuple(getattr(segmenter, "class_names", CLASS_NAMES))
        if detection_classes and all(name in seg_class_names for name in detection_classes):
            obstacle_class_ids = resolve_class_ids(seg_class_names, detection_classes)
        else:
            obstacle_class_ids = resolve_default_detection_ids(seg_class_names)
        if glass_classes and all(name in seg_class_names for name in glass_classes):
            glass_class_ids = resolve_class_ids(seg_class_names, glass_classes)
        else:
            glass_class_ids = resolve_glass_class_ids(seg_class_names)

        import torch

        cuda_dev = device if (device.startswith("cuda") and torch.cuda.is_available()) else None
        with SemanticDepthPipeline(
            estimator,
            segmenter,
            source.planner,
            confidence_threshold=conf_thresh,
            min_component_pixels=min_comp_px,
            cuda_device=cuda_dev,
            obstacle_class_ids=obstacle_class_ids,
            glass_class_ids=glass_class_ids,
            waypoint_planner=waypoint_planner,
            recorder=recorder,
        ) as perception:
            first_pair = source.read_stereo(frame_ids[0])
            for _ in range(max(0, warmup)):
                perception.process(frame_ids[0], *first_pair, record=False)
            perception.reset_temporal_state()
            if cuda_dev is not None:
                torch.cuda.reset_peak_memory_stats(cuda_dev)

            try:
                for step_idx, frame_id in enumerate(frame_ids, start=1):
                    left_raw, right_raw = source.read_stereo(frame_id)
                    result = perception.process(frame_id, left_raw, right_raw)
                    processed_frames += 1
                    durations_ms.append(result.total_ms)
                    depth_ms_list.append(result.depth_ms)
                    seg_ms_list.append(result.segmentation_ms)

                    wp = result.fusion.waypoint_plan
                    heading_rad = wp.heading_rad if wp is not None else result.fusion.plan.heading_rad
                    if heading_rad is not None:
                        heading_frames += 1
                    heading_str = f"{degrees(heading_rad):+5.1f}deg" if heading_rad is not None else "  N/A "
                    mode_str = wp.mode if wp is not None else "column_only"

                    if step_idx == 1 or step_idx % 20 == 0 or step_idx == len(frame_ids):
                        print(
                            f"[{step_idx:4d}/{len(frame_ids)}] frame={frame_id:04d} | "
                            f"depth={result.depth_ms:5.1f}ms seg={result.segmentation_ms:5.1f}ms "
                            f"total={result.total_ms:5.1f}ms | heading={heading_str} | mode={mode_str}",
                            flush=True,
                        )

                    if show_preview:
                        if recorder is not None and recorder.last_rgb_panel is not None:
                            preview_frame = recorder.last_rgb_panel
                        else:
                            from visualization.semantic import render_rgb_waypoint_debug

                            preview_frame = render_rgb_waypoint_debug(result)
                        cv2.imshow(cfg.WINDOW_NAME, preview_frame)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
            except KeyboardInterrupt:
                interrupted = True
                print("\n[中断] 收到退出信号，正在安全封装已录制的视频文件...", flush=True)

            if cuda_dev is not None:
                peak_allocated_mb = float(torch.cuda.max_memory_allocated(cuda_dev) / (1024 ** 2))
    finally:
        if show_preview:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
        source.close()

    mean_total = float(np.mean(durations_ms)) if durations_ms else 0.0
    summary = {
        "project_root": str(PROJECT_ROOT),
        "video": str(resolved_video_path),
        "semantic_model": str(resolved_model_path),
        "config": str(resolved_cfg_path),
        "frames_processed": processed_frames,
        "candidate_heading_frames": heading_frames,
        "interrupted": interrupted,
        "mean_depth_ms": round(float(np.mean(depth_ms_list)), 2) if depth_ms_list else 0.0,
        "mean_segmentation_ms": round(float(np.mean(seg_ms_list)), 2) if seg_ms_list else 0.0,
        "mean_total_ms": round(mean_total, 2),
        "perception_fps": round(1000.0 / mean_total, 2) if mean_total > 0 else 0.0,
        "peak_allocated_mb": round(peak_allocated_mb, 2),
        "pipeline_recording": recorder.summary() if recorder is not None else {"enabled": False},
    }
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the complete underwater stereo obstacle avoidance pipeline (depth + semantics + 3D waypoints + auto video recording)."
    )
    parser.add_argument("--config", type=Path, default=resolve_project_path(cfg.SEMANTIC_CONFIG_PATH))
    parser.add_argument("--video", type=Path, default=resolve_project_path(cfg.VIDEO_PATH))
    parser.add_argument("--model", type=Path, default=resolve_project_path(cfg.SEMANTIC_MODEL_PATH))
    parser.add_argument("--output-dir", type=Path, default=resolve_project_path(cfg.OUTPUT_DIR))
    parser.add_argument("--start-frame", type=int, default=cfg.START_FRAME)
    parser.add_argument("--max-frames", type=int, default=cfg.MAX_FRAMES, help="0 表示处理至视频末尾全部帧")
    parser.add_argument("--stride", type=int, default=cfg.FRAME_STRIDE)
    parser.add_argument("--warmup", type=int, default=cfg.WARMUP_FRAMES)
    parser.add_argument(
        "--no-record",
        action="store_true",
        help="本次运行禁用原始双目、RGB 和 3D 点云自动录像",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        default=cfg.SHOW_PREVIEW,
        help="启用实时 OpenCV RGB 预览窗口（按 q 退出）",
    )
    parser.add_argument("--no-show", dest="show", action="store_false")
    args = parser.parse_args(argv)
    if args.start_frame < 0 or args.max_frames < 0 or args.stride < 1 or args.warmup < 0:
        parser.error("start-frame/max-frames/warmup must be nonnegative and stride must be >= 1")

    summary = run_obstacle_avoidance_pipeline(
        config_path=args.config,
        video_path=args.video,
        model_path=args.model,
        output_dir=args.output_dir,
        start_frame=args.start_frame,
        max_frames=args.max_frames,
        stride=args.stride,
        warmup=args.warmup,
        record=False if args.no_record else cfg.RECORDING_ENABLED,
        show_preview=bool(args.show),
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
