"""Replay a side-by-side stereo video and record offline avoidance decisions."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict
from itertools import chain
import json
from math import isfinite
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from algorithms.avoidance import AvoidanceConfig, ColumnAvoidancePlanner
from config import DEV_DIR, REPLAY_CONFIG_PATH, VIDEO_PATH, resolve_project_path
from depth import (
    StereoDepthEstimator,
    build_matcher,
    build_stereo_geometry,
    resolve_matcher_settings,
    split_stereo_frame,
)
from visualization import render_preview


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _frames(
    capture: cv2.VideoCapture, start: int, stride: int, limit: int | None
) -> Iterator[tuple[int, np.ndarray]]:
    count = 0
    frame_id = start
    while limit is None or count < limit:
        success, frame = capture.read()
        if not success:
            return
        yield frame_id, frame
        count += 1
        if count == limit:
            return
        for _ in range(stride - 1):
            if not capture.grab():
                return
        frame_id += stride


def _open_writer(path: Path, fps: float, frame: np.ndarray) -> cv2.VideoWriter:
    height, width = frame.shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        writer.release()
        raise OSError(f"cannot create replay preview: {path}")
    return writer


def _verify_video(path: Path) -> None:
    capture = cv2.VideoCapture(str(path))
    try:
        success, frame = capture.read()
        if not success or frame is None:
            raise OSError(f"cannot read the rendered preview: {path}")
    finally:
        capture.release()


def replay(args: argparse.Namespace) -> dict:
    config_path = args.config.resolve()
    with config_path.open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    if not isinstance(config, dict):
        raise ValueError("replay config must contain a YAML mapping")
    for section in ("geometry", "avoidance"):
        if not isinstance(config.get(section), dict):
            raise ValueError(f"replay config section {section!r} must contain a mapping")
    if not isinstance(config.get("depth"), dict) and not isinstance(config.get("matcher"), dict):
        raise ValueError("replay config must contain a 'depth' or 'matcher' mapping")

    if args.video is not None:
        video_path = args.video.resolve()
    else:
        if not isinstance(config.get("video"), str) or not config["video"]:
            raise ValueError("set video in the replay config or supply --video")
        video_path = (PROJECT_ROOT / config["video"]).resolve()
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"choose a new output directory: {output_dir}")

    planner = ColumnAvoidancePlanner(AvoidanceConfig(**config["avoidance"]))
    selected_profile = args.comparison or args.matcher_profile
    matcher_settings, depth_role = resolve_matcher_settings(config, selected_profile)
    matcher = build_matcher(matcher_settings, override=args.matcher)
    if args.matcher or matcher_settings.get("entry_point"):
        depth_role = "custom"
    started = perf_counter()
    capture = cv2.VideoCapture(str(video_path))
    writer = None
    preview_path = output_dir / "preview.mp4"
    stop_reasons: Counter[str] = Counter()
    processed = 0
    depth_valid_sum = 0.0
    depth_elapsed = 0.0
    occupied_sum = 0.0
    unknown_sum = 0.0
    try:
        if not capture.isOpened():
            raise OSError(f"cannot open source video: {video_path}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not isfinite(fps) or fps <= 0:
            raise ValueError(f"source video FPS must be positive, got {fps}")
        if args.start_frame and not capture.set(cv2.CAP_PROP_POS_FRAMES, args.start_frame):
            raise OSError(f"cannot seek to source frame {args.start_frame}")

        frames = _frames(capture, args.start_frame, args.stride, args.max_frames)
        first = next(frames, None)
        if first is None:
            raise OSError(f"cannot read source frame {args.start_frame}")
        first_left, _ = split_stereo_frame(first[1])
        height, width = first_left.shape[:2]
        geometry = build_stereo_geometry(
            config["geometry"], (width, height), base_dir=config_path.parent
        )
        estimator = StereoDepthEstimator(geometry, matcher)

        output_dir.mkdir(parents=True, exist_ok=False)
        with (output_dir / "commands.jsonl").open("x", encoding="utf-8") as commands:
            for frame_id, frame in chain((first,), frames):
                depth_started = perf_counter()
                depth = estimator.estimate(*split_stereo_frame(frame))
                depth_elapsed += perf_counter() - depth_started
                planning_depth = depth.depth_m
                result = planner.plan(planning_depth, fx=geometry.fx, cx=geometry.cx)
                selected = None
                if result.selected is not None:
                    selected = asdict(result.selected)
                    selected["width_columns"] = result.selected.width_columns
                if result.stop_reason is not None:
                    stop_reasons[result.stop_reason] += 1
                depth_valid_ratio = float(depth.valid_mask.mean())
                occupied_ratio = float(result.occupied_columns.mean())
                unknown_ratio = float(result.unknown_columns.mean())
                depth_valid_sum += depth_valid_ratio
                occupied_sum += occupied_ratio
                unknown_sum += unknown_ratio
                command = {
                    "frame_id": frame_id,
                    "timestamp_s": frame_id / fps,
                    "action": "heading" if result.heading_rad is not None else "stop",
                    "heading_rad": result.heading_rad,
                    "stop_reason": result.stop_reason,
                    "selected_corridor": selected,
                    "occupied_column_ratio": occupied_ratio,
                    "unknown_column_ratio": unknown_ratio,
                    "depth_valid_ratio": depth_valid_ratio,
                    "geometry_verified": geometry.verified,
                }
                commands.write(json.dumps(command, allow_nan=False) + "\n")
                if not args.no_preview:
                    preview = render_preview(
                        depth.left, planning_depth, result,
                        lookahead_m=planner.config.lookahead_m, frame_id=frame_id,
                        geometry_verified=geometry.verified,
                    )
                    if writer is None:
                        writer = _open_writer(preview_path, fps / args.stride, preview)
                    writer.write(preview)
                processed += 1
    finally:
        if writer is not None:
            writer.release()
        capture.release()

    if writer is not None:
        _verify_video(preview_path)
    elapsed = perf_counter() - started
    stopped = sum(stop_reasons.values())
    summary = {
        "mode": "offline_replay",
        "video": str(video_path),
        "output_dir": str(output_dir),
        "config": str(config_path),
        "geometry": geometry.description,
        "geometry_verified": geometry.verified,
        "geometry_parameters": config["geometry"],
        "depth_role": depth_role,
        "matcher": matcher_settings if args.matcher is None else {"override": args.matcher},
        "matcher_profile": selected_profile,
        "avoidance": asdict(planner.config),
        "frames": processed,
        "heading_frames": processed - stopped,
        "stop_frames": stopped,
        "stop_reasons": dict(stop_reasons),
        "start_frame": args.start_frame,
        "last_frame": frame_id,
        "stride": args.stride,
        "source_fps": fps,
        "source_duration_s": (frame_id - args.start_frame + 1) / fps,
        "preview_fps": None if args.no_preview else fps / args.stride,
        "elapsed_s": elapsed,
        "processing_fps": processed / elapsed,
        "mean_depth_estimation_ms": 1000 * depth_elapsed / processed,
        "mean_depth_valid_ratio": depth_valid_sum / processed,
        "mean_occupied_column_ratio": occupied_sum / processed,
        "mean_unknown_column_ratio": unknown_sum / processed,
    }
    with (output_dir / "summary.json").open("x", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, indent=2, ensure_ascii=False, allow_nan=False)
        summary_file.write("\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=resolve_project_path(REPLAY_CONFIG_PATH))
    parser.add_argument("--video", type=Path, default=resolve_project_path(VIDEO_PATH), help="override the side-by-side stereo video")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--max-frames", type=_positive_int, help="maximum number of processed frames")
    parser.add_argument("--start-frame", type=int, default=0, help="zero-based source frame")
    parser.add_argument("--stride", type=_positive_int, default=1, help="step between source frames")
    parser.add_argument("--no-preview", action="store_true", help="write JSON diagnostics only")
    matcher = parser.add_mutually_exclusive_group()
    matcher.add_argument("--matcher", help="override the matcher with a Python module:function")
    matcher.add_argument(
        "--comparison",
        help="run the reference comparison depth reconstruction module (foundation_stereo) instead of primary LiteAnyStereo V2-M",
    )
    matcher.add_argument(
        "--matcher-profile",
        help="alias for --comparison to select a depth profile from the replay config",
    )
    args = parser.parse_args(argv)
    if args.start_frame < 0:
        parser.error("--start-frame must be non-negative")
    if args.output_dir is None:
        args.output_dir = resolve_project_path(DEV_DIR) / "replay_uv"
    try:
        summary = replay(args)
    except (
        OSError, ValueError, TypeError, KeyError, ImportError, AttributeError,
        RuntimeError, cv2.error, yaml.YAMLError,
    ) as exc:
        print(f"Replay failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
