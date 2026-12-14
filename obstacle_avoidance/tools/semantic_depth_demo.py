"""Replay parallel dense semantics and LiteAnyStereo depth; export aligned masks and headings."""

import argparse
from dataclasses import asdict
import json
from math import degrees
from pathlib import Path
import sys

import cv2
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import (
    DEV_DIR,
    OUTPUT_DIR,
    SEMANTIC_CONFIG_PATH,
    SEMANTIC_MODEL_PATH,
    VIDEO_PATH,
    resolve_project_path,
)
from pipeline import StereoVideoPipeline
from algorithms.waypoint_planner import (
    RGBDWaypointPlanner,
    WaypointPlannerConfig,
)
from segmentation.base import (
    CLASS_NAMES,
    resolve_class_ids,
    resolve_default_detection_ids,
    resolve_glass_class_ids,
)
from segmentation.pipeline import SemanticDepthPipeline
from segmentation.architectures import load_segmenter
from visualization.recorder import build_pipeline_recorder
from visualization.semantic import (
    render_rgb_waypoint_debug,
    render_semantic_depth,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=resolve_project_path(SEMANTIC_CONFIG_PATH))
    parser.add_argument("--output-dir", type=Path, default=resolve_project_path(DEV_DIR) / "semantic_depth_demo")
    parser.add_argument("--model", type=Path, default=resolve_project_path(SEMANTIC_MODEL_PATH),
                        help="覆盖配置中的语义检查点（默认读取 src/config.py 的 SEMANTIC_MODEL_PATH）")
    parser.add_argument("--video", type=Path, default=resolve_project_path(VIDEO_PATH))
    parser.add_argument("--stereo-image", type=Path, help="Packed rectified/raw stereo image using configured geometry")
    parser.add_argument("--start-frame", type=int, default=1780)
    parser.add_argument("--max-frames", type=int, default=20)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--rgb-only", action="store_true",
                        help="仅导出左目 RGB 单屏调试视频（不生成双屏对比视频）")
    parser.add_argument("--no-record", action="store_true",
                        help="禁用主流程的原始双目、RGB 和 3D 点云自动录像")
    args = parser.parse_args()
    if args.max_frames < 1 or args.stride < 1 or args.start_frame < 0 or args.warmup < 0:
        parser.error("Frame count/stride must be positive and start frame nonnegative")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    settings = config["segmentation"]
    source = StereoVideoPipeline(args.config.resolve().parent / config["base_config"], args.video)
    waypoint_cfg_raw = config.get("waypoint_planner") or {}
    waypoint_planner = RGBDWaypointPlanner(WaypointPlannerConfig(**waypoint_cfg_raw))
    writer = None
    rgb_writer = None
    try:
        estimator = source.get_estimator("liteanystereo")
        model_path = args.model or Path(settings["model"])
        if not model_path.is_absolute():
            model_path = PROJECT_ROOT / model_path
        segmenter = load_segmenter(model_path,
                                    settings["device"], settings["half"])
        seg_class_names = tuple(getattr(segmenter, "class_names", CLASS_NAMES))
        detection_classes = settings.get("detection_classes")
        glass_classes = settings.get("glass_classes")
        try:
            if detection_classes and all(name in seg_class_names for name in detection_classes):
                obstacle_class_ids = resolve_class_ids(seg_class_names, detection_classes)
            else:
                obstacle_class_ids = resolve_default_detection_ids(seg_class_names)
            if glass_classes and all(name in seg_class_names for name in glass_classes):
                glass_class_ids = resolve_class_ids(seg_class_names, glass_classes)
            else:
                glass_class_ids = resolve_glass_class_ids(seg_class_names)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("semantic_avoidance.yaml contains an unknown semantic role") from error
        if not str(estimator.matcher.device).startswith("cuda"):
            raise RuntimeError("This configuration requires LiteAnyStereo CUDA inference")
        frame_ids = list(range(args.start_frame, min(source.total_frames,
                         args.start_frame + args.max_frames * args.stride), args.stride))
        image_pair = None
        if args.stereo_image:
            from depth import split_stereo_frame

            packed = cv2.imread(str(args.stereo_image))
            if packed is None:
                raise OSError(f"Cannot read stereo image: {args.stereo_image}")
            image_pair = split_stereo_frame(packed)
            frame_ids = [0]
        if not frame_ids:
            raise ValueError("No source frames selected")
        recorder = build_pipeline_recorder(
            config,
            fps=max(1.0, source.fps / args.stride),
            enabled_override=False if args.no_record else None,
            output_root_override=OUTPUT_DIR,
            project_root=PROJECT_ROOT,
        )
        with SemanticDepthPipeline(
            estimator, segmenter, source.planner,
            confidence_threshold=settings["confidence_threshold"],
            min_component_pixels=settings["min_component_pixels"],
            cuda_device=settings["device"],
            obstacle_class_ids=obstacle_class_ids,
            glass_class_ids=glass_class_ids,
            waypoint_planner=waypoint_planner,
            recorder=recorder,
        ) as pipeline:
            first_pair = image_pair if image_pair is not None else source.read_stereo(frame_ids[0])
            for _ in range(args.warmup):
                pipeline.process(frame_ids[0], *first_pair, record=False)
            pipeline.reset_temporal_state()
            import torch

            torch.cuda.reset_peak_memory_stats(settings["device"])
            args.output_dir.mkdir(parents=True, exist_ok=True)
            records = []
            keyframes = {frame_ids[0], frame_ids[len(frame_ids) // 2], frame_ids[-1]}
            with (args.output_dir / "commands.jsonl").open("w", encoding="utf-8") as stream:
                for frame_id in frame_ids:
                    pair = image_pair if image_pair is not None else source.read_stereo(frame_id)
                    result = pipeline.process(frame_id, *pair)
                    plan = result.fusion.plan
                    waypoint_plan = result.fusion.waypoint_plan
                    planned_heading = (
                        waypoint_plan.heading_rad
                        if waypoint_plan is not None
                        else plan.heading_rad
                    )
                    record = {
                        "frame_id": frame_id,
                        "heading_rad": planned_heading,
                        "heading_deg": degrees(planned_heading) if planned_heading is not None else None,
                        "planning_mode": waypoint_plan.mode if waypoint_plan is not None else None,
                        "free_reach_m": waypoint_plan.free_reach_m if waypoint_plan is not None else None,
                        "min_clearance_m": waypoint_plan.min_clearance_m if waypoint_plan is not None else None,
                        "waypoints_3d": (
                            [asdict(wp) for wp in waypoint_plan.waypoints]
                            if waypoint_plan is not None
                            else []
                        ),
                        "column_heading_rad": plan.heading_rad,
                        "stop_reason": plan.stop_reason,
                        "control_ready": bool(settings["domain_validated"] and source.geometry.verified),
                        "depth_ms": result.depth_ms, "segmentation_ms": result.segmentation_ms,
                        "total_ms": result.total_ms,
                        "known_semantic_ratio": float((result.fusion.semantics.labels != 0).mean()),
                        "traversable_ratio": float(result.fusion.traversable_mask.mean()),
                        "objects": [asdict(obj) for obj in result.fusion.objects],
                    }
                    records.append(record)
                    stream.write(json.dumps(record, allow_nan=False) + "\n")
                    rgb_debug = render_rgb_waypoint_debug(result)
                    if rgb_writer is None:
                        rgb_writer = cv2.VideoWriter(
                            str(args.output_dir / "rgb_waypoint_debug.mp4"),
                            cv2.VideoWriter_fourcc(*"mp4v"),
                            source.fps / args.stride,
                            (rgb_debug.shape[1], rgb_debug.shape[0]),
                        )
                        if not rgb_writer.isOpened():
                            raise OSError("Cannot create RGB debug video")
                    rgb_writer.write(rgb_debug)
                    canvas = None
                    if not args.rgb_only:
                        canvas = render_semantic_depth(
                            result,
                            domain_validated=settings["domain_validated"],
                            geometry_verified=source.geometry.verified,
                        )
                        if writer is None:
                            writer = cv2.VideoWriter(
                                str(args.output_dir / "semantic_depth.mp4"),
                                cv2.VideoWriter_fourcc(*"mp4v"),
                                source.fps / args.stride,
                                (canvas.shape[1], canvas.shape[0]),
                            )
                            if not writer.isOpened():
                                raise OSError("Cannot create preview video")
                        writer.write(canvas)
                    if frame_id in keyframes:
                        cv2.imwrite(str(args.output_dir / f"rgb_keyframe_{frame_id:04d}.png"), rgb_debug)
                        if canvas is not None:
                            cv2.imwrite(str(args.output_dir / f"keyframe_{frame_id:04d}.png"), canvas)
                        waypoints_array = (
                            np.array([[wp.x_m, wp.y_m, wp.z_m] for wp in waypoint_plan.waypoints], dtype=np.float32)
                            if waypoint_plan is not None and waypoint_plan.waypoints
                            else np.empty((0, 3), dtype=np.float32)
                        )
                        np.savez_compressed(
                            args.output_dir / f"aligned_{frame_id:04d}.npz",
                            labels=result.fusion.semantics.labels,
                            confidence=result.fusion.semantics.confidence,
                            class_names=np.array(result.fusion.semantics.class_names),
                            depth_m=result.depth.depth_m,
                            effective_depth_m=(
                                result.fusion.effective_depth_m
                                if result.fusion.effective_depth_m is not None
                                else result.depth.depth_m
                            ),
                            traversable=result.fusion.traversable_mask,
                            semantic_obstacle=result.fusion.semantic_obstacle_mask,
                            obstacle_only=result.fusion.obstacle_only_mask,
                            glass_mask=result.fusion.glass_mask,
                            semantic_unknown=result.fusion.semantic_unknown_mask,
                            waypoints_3d=waypoints_array,
                        )
            durations = [record["total_ms"] for record in records]
            summary = {
                "config": config, "semantic_model": str(model_path),
                "geometry": source.config["geometry"],
                "source": str(args.stereo_image or source.video_path), "frame_ids": frame_ids,
                "warmup_frames": args.warmup,
                "geometry_verified": source.geometry.verified,
                "mean_total_ms": float(np.mean(durations)), "p95_total_ms": float(np.percentile(durations, 95)),
                "p50_total_ms": float(np.median(durations)),
                "perception_fps": 1000.0 / float(np.mean(durations)),
                "mean_depth_ms": float(np.mean([record["depth_ms"] for record in records])),
                "mean_segmentation_ms": float(np.mean([record["segmentation_ms"] for record in records])),
                "peak_allocated_mb": torch.cuda.max_memory_allocated(settings["device"]) / 1024 ** 2,
                "gpu": torch.cuda.get_device_name(settings["device"]),
                "candidate_heading_frames": sum(record["heading_rad"] is not None for record in records),
                "pipeline_recording": (
                    recorder.summary() if recorder is not None else {"enabled": False}
                ),
                "note": "Sparse scene-adapted preview; assistant polygon labels are not reviewed ground truth; navigation accuracy unvalidated",
            }
            (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(json.dumps(summary))
    finally:
        if writer is not None:
            writer.release()
        if rgb_writer is not None:
            rgb_writer.release()
        source.close()
    videos_to_check = [args.output_dir / "rgb_waypoint_debug.mp4"]
    if not args.rgb_only:
        videos_to_check.append(args.output_dir / "semantic_depth.mp4")
    if recorder is not None and recorder.frames_recorded > 0:
        if recorder.raw_video_path is not None:
            videos_to_check.append(recorder.raw_video_path)
        if recorder.output_video_path is not None:
            videos_to_check.append(recorder.output_video_path)
        if recorder.reproject_video_path is not None:
            videos_to_check.append(recorder.reproject_video_path)
    for video_path in videos_to_check:
        check = cv2.VideoCapture(str(video_path))
        try:
            if not check.read()[0]:
                raise OSError(f"Exported video cannot be decoded: {video_path}")
        finally:
            check.release()


if __name__ == "__main__":
    main()
