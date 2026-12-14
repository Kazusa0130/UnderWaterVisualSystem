"""全视频运行深度估计+语义分割+3D Waypoint 规划，并基于相机内参反投影深度点云做可视化导出。"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from math import degrees
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import cv2
import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from algorithms.waypoint_planner import (
    RGBDWaypointPlanner,
    WaypointPlannerConfig,
)
from config import (
    OUTPUT_DIR,
    SEMANTIC_CONFIG_PATH,
    SEMANTIC_MODEL_PATH,
    VIDEO_PATH,
    resolve_project_path,
)
from pipeline import StereoVideoPipeline
from segmentation.base import (
    CLASS_NAMES,
    resolve_class_ids,
    resolve_default_detection_ids,
    resolve_glass_class_ids,
)
from segmentation.pipeline import SemanticDepthPipeline
from segmentation.architectures import load_segmenter
from visualization.pointcloud import (
    PointCloudViewConfig,
    PointCloudVisualizer,
    backproject_depth_to_pointcloud,
    render_rgb_and_pointcloud,
    save_pointcloud_ply,
)
from visualization.recorder import build_pipeline_recorder
from visualization.semantic import render_rgb_waypoint_debug


class _H264VideoWriter:
    """Direct H.264 (yuv420p) writer via ffmpeg pipe with OpenCV fallback."""

    def __init__(self, path: Path, width: int, height: int, fps: float) -> None:
        self.path = path
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self._proc: subprocess.Popen | None = None
        self._cv_writer: cv2.VideoWriter | None = None

        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is not None:
            cmd = [
                ffmpeg_bin,
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{self.width}x{self.height}",
                "-r",
                f"{self.fps:.6f}",
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "20",
                "-preset",
                "fast",
                "-movflags",
                "+faststart",
                str(self.path),
            ]
            self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        else:
            self._cv_writer = cv2.VideoWriter(
                str(self.path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                self.fps,
                (self.width, self.height),
            )
            if not self._cv_writer.isOpened():
                raise OSError(f"Cannot create video writer: {self.path}")

    def write(self, frame_bgr: np.ndarray) -> None:
        if self._proc is not None and self._proc.stdin is not None:
            self._proc.stdin.write(np.ascontiguousarray(frame_bgr, dtype=np.uint8).tobytes())
        elif self._cv_writer is not None:
            self._cv_writer.write(frame_bgr)

    def close(self) -> None:
        if self._proc is not None:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
            ret = self._proc.wait()
            if ret != 0:
                raise RuntimeError(f"ffmpeg failed with exit code {ret} for {self.path}")
            self._proc = None
        if self._cv_writer is not None:
            self._cv_writer.release()
            self._cv_writer = None


def _parse_pc_config(raw: dict) -> PointCloudViewConfig:
    cfg = dict(raw)
    if "camera_pos_m" in cfg:
        cfg["camera_pos_m"] = tuple(float(v) for v in cfg["camera_pos_m"])
    if "look_at_m" in cfg:
        cfg["look_at_m"] = tuple(float(v) for v in cfg["look_at_m"])
    if "obstacle_color_bgr" in cfg:
        cfg["obstacle_color_bgr"] = tuple(int(v) for v in cfg["obstacle_color_bgr"])
    if "glass_color_bgr" in cfg:
        cfg["glass_color_bgr"] = tuple(int(v) for v in cfg["glass_color_bgr"])
    return PointCloudViewConfig(**cfg)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=resolve_project_path(SEMANTIC_CONFIG_PATH))
    parser.add_argument("--output-dir", type=Path, default=resolve_project_path(OUTPUT_DIR))
    parser.add_argument("--model", type=Path, default=resolve_project_path(SEMANTIC_MODEL_PATH), help="语义分割模型权重路径")
    parser.add_argument("--video", type=Path, default=resolve_project_path(VIDEO_PATH))
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=0, help="0 表示处理至视频末尾全部帧")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--color-mode", choices=("depth", "depth_shaded", "rgb"), default=None)
    parser.add_argument("--export-ply", action="store_true", default=True, help="为关键帧导出标准 .ply 3D 点云文件")
    parser.add_argument("--no-export-ply", dest="export_ply", action="store_false")
    parser.add_argument(
        "--keyframes",
        type=str,
        default="180,620,1150,1826,1880,2450,3100,3420",
        help="需要保存高清关键帧配对图与 PLY 点云的帧号（逗号分隔）",
    )
    parser.add_argument(
        "--only-keyframes",
        action="store_true",
        help="仅处理 --keyframes 指定的帧并保存静态图与 PLY（用于快速视觉调优）",
    )
    parser.add_argument(
        "--no-record",
        action="store_true",
        help="禁用主流程的原始双目、RGB 和 3D 点云自动录像",
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seg_cfg = cfg["segmentation"]
    wp_cfg = WaypointPlannerConfig(**(cfg.get("waypoint_planner") or {}))
    pc_raw = dict(cfg.get("pointcloud_visualization") or {})
    if args.color_mode is not None:
        pc_raw["color_mode"] = args.color_mode
    pc_config = _parse_pc_config(pc_raw)

    source = StereoVideoPipeline(args.config.resolve().parent / cfg["base_config"], args.video)
    estimator = source.get_estimator("liteanystereo")
    model_path = args.model or Path(seg_cfg["model"])
    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path
    segmenter = load_segmenter(model_path, seg_cfg["device"], bool(seg_cfg.get("half", True)))
    seg_class_names = tuple(getattr(segmenter, "class_names", CLASS_NAMES))
    detection_classes = seg_cfg.get("detection_classes")
    glass_classes = seg_cfg.get("glass_classes")
    if detection_classes and all(name in seg_class_names for name in detection_classes):
        obstacle_class_ids = resolve_class_ids(seg_class_names, detection_classes)
    else:
        obstacle_class_ids = resolve_default_detection_ids(seg_class_names)
    if glass_classes and all(name in seg_class_names for name in glass_classes):
        glass_class_ids = resolve_class_ids(seg_class_names, glass_classes)
    else:
        glass_class_ids = resolve_glass_class_ids(seg_class_names)

    keyframe_list = sorted(
        {int(tok.strip()) for tok in args.keyframes.split(",") if tok.strip().isdigit()}
    )
    if args.only_keyframes:
        frame_ids = [fid for fid in keyframe_list if 0 <= fid < source.total_frames]
    else:
        end_frame = (
            source.total_frames
            if args.max_frames <= 0
            else min(source.total_frames, args.start_frame + args.max_frames * args.stride)
        )
        frame_ids = list(range(args.start_frame, end_frame, args.stride))
    if not frame_ids:
        raise ValueError("未选中任何有效视频帧")

    keyframe_set = set(keyframe_list)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    keyframes_dir = args.output_dir / "keyframes"
    keyframes_dir.mkdir(parents=True, exist_ok=True)

    waypoint_planner = RGBDWaypointPlanner(wp_cfg)
    visualizer = PointCloudVisualizer(pc_config)
    geom = source.geometry
    fx, fy, cx, cy = float(geom.fx), float(geom.fy), float(geom.cx), float(geom.cy)
    out_fps = float(source.fps) / float(args.stride)
    recorder = build_pipeline_recorder(
        cfg,
        fps=max(1.0, out_fps),
        enabled_override=False if args.no_record else None,
        output_root_override=OUTPUT_DIR,
        visualizer=visualizer,
        project_root=PROJECT_ROOT,
    )

    rgb_writer: _H264VideoWriter | None = None
    pc_writer: _H264VideoWriter | None = None
    pair_writer: _H264VideoWriter | None = None

    records: list[dict] = []
    run_start = perf_counter()
    try:
        with SemanticDepthPipeline(
            estimator,
            segmenter,
            source.planner,
            confidence_threshold=float(seg_cfg["confidence_threshold"]),
            min_component_pixels=int(seg_cfg["min_component_pixels"]),
            cuda_device=seg_cfg["device"],
            obstacle_class_ids=obstacle_class_ids,
            glass_class_ids=glass_class_ids,
            waypoint_planner=waypoint_planner,
            recorder=recorder,
        ) as perception:
            warm_fid = frame_ids[min(10, len(frame_ids) - 1)]
            warm_pair = source.read_stereo(warm_fid)
            for _ in range(args.warmup):
                w_res = perception.process(warm_fid, *warm_pair, record=False)
                w_obs_mask = (
                    w_res.fusion.obstacle_only_mask
                    if w_res.fusion.obstacle_only_mask is not None
                    else w_res.fusion.semantic_obstacle_mask
                )
                w_glass_mask = w_res.fusion.glass_mask
                w_depth = (
                    w_res.fusion.effective_depth_m
                    if w_res.fusion.effective_depth_m is not None
                    else w_res.depth.depth_m
                )
                w_valid = (
                    w_res.fusion.effective_valid_mask
                    if w_res.fusion.effective_valid_mask is not None
                    else w_res.depth.valid_mask
                )
                visualizer.render(
                    w_depth,
                    w_valid,
                    fx=fx,
                    fy=fy,
                    cx=cx,
                    cy=cy,
                    left_bgr=w_res.depth.left,
                    obstacle_mask=w_obs_mask,
                    glass_mask=w_glass_mask,
                    waypoint_plan=w_res.fusion.waypoint_plan,
                    frame_id=warm_fid,
                )
            perception.reset_temporal_state()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(pc_config.device)

            metrics_path = args.output_dir / "pointcloud_metrics.jsonl"
            with metrics_path.open("w", encoding="utf-8") as stream:
                for step_idx, frame_id in enumerate(frame_ids):
                    pair = source.read_stereo(frame_id)
                    perc = perception.process(frame_id, *pair)
                    wp_plan = perc.fusion.waypoint_plan
                    sem_obs_mask = (
                        perc.fusion.obstacle_only_mask
                        if perc.fusion.obstacle_only_mask is not None
                        else perc.fusion.semantic_obstacle_mask
                    )
                    sem_glass_mask = perc.fusion.glass_mask
                    eff_depth = (
                        perc.fusion.effective_depth_m
                        if perc.fusion.effective_depth_m is not None
                        else perc.depth.depth_m
                    )
                    eff_valid = (
                        perc.fusion.effective_valid_mask
                        if perc.fusion.effective_valid_mask is not None
                        else perc.depth.valid_mask
                    )

                    if (
                        recorder is not None
                        and recorder.last_rgb_panel is not None
                        and recorder.last_pointcloud_panel is not None
                        and recorder.last_pair_panel is not None
                        and recorder.last_pointcloud_stats is not None
                    ):
                        rgb_dbg = recorder.last_rgb_panel
                        pc_panel = recorder.last_pointcloud_panel
                        pair_panel = recorder.last_pair_panel
                        pc_stats = recorder.last_pointcloud_stats
                    else:
                        rgb_dbg = render_rgb_waypoint_debug(perc)
                        pc_panel, pc_stats = visualizer.render(
                            eff_depth,
                            eff_valid,
                            fx=fx,
                            fy=fy,
                            cx=cx,
                            cy=cy,
                            left_bgr=perc.depth.left,
                            obstacle_mask=sem_obs_mask,
                            glass_mask=sem_glass_mask,
                            waypoint_plan=wp_plan,
                            frame_id=frame_id,
                        )
                        pair_panel = render_rgb_and_pointcloud(rgb_dbg, pc_panel)

                    if not args.only_keyframes:
                        if rgb_writer is None:
                            rgb_writer = _H264VideoWriter(
                                args.output_dir / "rgb_waypoint_debug.mp4",
                                rgb_dbg.shape[1],
                                rgb_dbg.shape[0],
                                out_fps,
                            )
                            pc_writer = _H264VideoWriter(
                                args.output_dir / "pointcloud_depth.mp4",
                                pc_panel.shape[1],
                                pc_panel.shape[0],
                                out_fps,
                            )
                            pair_writer = _H264VideoWriter(
                                args.output_dir / "rgb_and_pointcloud.mp4",
                                pair_panel.shape[1],
                                pair_panel.shape[0],
                                out_fps,
                            )
                        rgb_writer.write(rgb_dbg)
                        pc_writer.write(pc_panel)
                        pair_writer.write(pair_panel)

                    if frame_id in keyframe_set:
                        cv2.imwrite(str(keyframes_dir / f"frame_{frame_id:04d}_rgb.png"), rgb_dbg)
                        cv2.imwrite(str(keyframes_dir / f"frame_{frame_id:04d}_cloud.png"), pc_panel)
                        cv2.imwrite(str(keyframes_dir / f"frame_{frame_id:04d}_pair.png"), pair_panel)
                        if args.export_ply:
                            cloud_data = backproject_depth_to_pointcloud(
                                eff_depth,
                                eff_valid,
                                fx=fx,
                                fy=fy,
                                cx=cx,
                                cy=cy,
                                left_bgr=perc.depth.left,
                                min_depth_m=pc_config.min_depth_m,
                                max_depth_m=pc_config.max_depth_m,
                                stride=pc_config.stride,
                                color_mode=pc_config.color_mode,
                                obstacle_mask=sem_obs_mask,
                                glass_mask=sem_glass_mask,
                                only_semantic_targets=pc_config.only_semantic_targets,
                                highlight_obstacles=pc_config.highlight_obstacles,
                                highlight_glass=pc_config.highlight_glass,
                                obstacle_color_bgr=pc_config.obstacle_color_bgr,
                                glass_color_bgr=pc_config.glass_color_bgr,
                                obstacle_blend_alpha=pc_config.obstacle_blend_alpha,
                                glass_blend_alpha=pc_config.glass_blend_alpha,
                            )
                            save_pointcloud_ply(keyframes_dir / f"frame_{frame_id:04d}_cloud.ply", cloud_data)

                    heading_deg = (
                        round(float(degrees(wp_plan.heading_rad)), 3)
                        if wp_plan is not None and wp_plan.heading_rad is not None
                        else None
                    )
                    wp0_clear = (
                        round(float(wp_plan.waypoints[0].clearance_m), 4)
                        if wp_plan is not None and wp_plan.waypoints
                        else None
                    )
                    rec = {
                        "frame_id": frame_id,
                        "depth_ms": round(float(perc.depth_ms), 3),
                        "segmentation_ms": round(float(perc.segmentation_ms), 3),
                        "perception_ms": round(float(perc.total_ms), 3),
                        "pointcloud_render_ms": round(float(pc_stats.render_ms), 3),
                        "point_count": int(pc_stats.point_count),
                        "obstacle_point_count": int(pc_stats.obstacle_point_count),
                        "glass_point_count": int(pc_stats.glass_point_count),
                        "valid_ratio": round(float(pc_stats.valid_ratio), 4),
                        "min_z_m": round(float(pc_stats.min_z_m), 3) if pc_stats.min_z_m is not None else None,
                        "median_z_m": round(float(pc_stats.median_z_m), 3) if pc_stats.median_z_m is not None else None,
                        "max_z_m": round(float(pc_stats.max_z_m), 3) if pc_stats.max_z_m is not None else None,
                        "heading_deg": heading_deg,
                        "free_reach_m": round(float(wp_plan.free_reach_m), 3) if wp_plan is not None else 0.0,
                        "min_clearance_m": round(float(wp_plan.min_clearance_m), 4) if wp_plan is not None else 0.0,
                        "wp0_clearance_m": wp0_clear,
                        "waypoint_count": len(wp_plan.waypoints) if wp_plan is not None else 0,
                        "mode": wp_plan.mode if wp_plan is not None else "no_valid_input",
                    }
                    records.append(rec)
                    stream.write(json.dumps(rec, ensure_ascii=False) + "\n")

                    if (step_idx + 1) % 300 == 0 or (step_idx + 1) == len(frame_ids):
                        elapsed = perf_counter() - run_start
                        fps_now = (step_idx + 1) / max(elapsed, 1e-6)
                        print(
                            f"[{step_idx + 1:4d}/{len(frame_ids)}] frame={frame_id:04d} | "
                            f"perc={rec['perception_ms']:.1f}ms pc_render={rec['pointcloud_render_ms']:.2f}ms | "
                            f"pts={rec['point_count']:,} obs={rec['obstacle_point_count']:,} glass={rec['glass_point_count']:,} heading={rec['heading_deg']} mode={rec['mode']} | "
                            f"avg={fps_now:.1f} FPS",
                            flush=True,
                        )
    finally:
        for writer in (rgb_writer, pc_writer, pair_writer):
            if writer is not None:
                writer.close()
        source.close()

    valid_recs = [r for r in records if r["mode"] != "no_valid_input"]
    perc_ms = np.array([r["perception_ms"] for r in valid_recs], dtype=np.float64) if valid_recs else np.zeros(1)
    render_ms = np.array([r["pointcloud_render_ms"] for r in valid_recs], dtype=np.float64) if valid_recs else np.zeros(1)
    pts_arr = np.array([r["point_count"] for r in valid_recs], dtype=np.float64) if valid_recs else np.zeros(1)
    obs_pts_arr = (
        np.array([r["obstacle_point_count"] for r in valid_recs], dtype=np.float64)
        if valid_recs
        else np.zeros(1)
    )
    yaws = np.array([r["heading_deg"] for r in valid_recs if r["heading_deg"] is not None], dtype=np.float64)
    wp0_clear_arr = np.array([r["wp0_clearance_m"] for r in valid_recs if r["wp0_clearance_m"] is not None], dtype=np.float64)
    mode_counts: dict[str, int] = {}
    for r in records:
        mode_counts[r["mode"]] = mode_counts.get(r["mode"], 0) + 1

    summary = {
        "video": str(args.video or source.video_path),
        "frames_processed": len(records),
        "valid_frames": len(valid_recs),
        "blank_or_invalid_frames": len(records) - len(valid_recs),
        "fps": out_fps,
        "gpu": torch.cuda.get_device_name(pc_config.device) if torch.cuda.is_available() else "CPU",
        "torch_version": torch.__version__,
        "domain_validated": bool(seg_cfg.get("domain_validated", False)),
        "geometry_verified": bool(geom.verified),
        "camera_intrinsics": {
            "image_size": list(geom.image_size),
            "fx": fx,
            "fy": fy,
            "cx": cx,
            "cy": cy,
            "tx_m": float(geom.tx_m),
            "description": geom.description,
        },
        "waypoint_planner_config": asdict(wp_cfg),
        "pointcloud_config": asdict(pc_config),
        "mode_counts": mode_counts,
        "performance": {
            "mean_perception_ms": round(float(np.mean(perc_ms)), 3),
            "mean_depth_ms": round(float(np.mean([r["depth_ms"] for r in valid_recs])) if valid_recs else 0.0, 3),
            "mean_segmentation_ms": round(float(np.mean([r["segmentation_ms"] for r in valid_recs])) if valid_recs else 0.0, 3),
            "mean_pointcloud_render_ms": round(float(np.mean(render_ms)), 3),
            "p50_pointcloud_render_ms": round(float(np.median(render_ms)), 3),
            "p95_pointcloud_render_ms": round(float(np.percentile(render_ms, 95)), 3),
            "pointcloud_module_fps": round(1000.0 / max(float(np.mean(render_ms)), 1e-6), 1),
            "end_to_end_pipeline_ms": round(float(np.mean(perc_ms + render_ms)), 3),
            "end_to_end_pipeline_fps": round(1000.0 / max(float(np.mean(perc_ms + render_ms)), 1e-6), 1),
            "peak_allocated_mb": round(
                float(torch.cuda.max_memory_allocated(pc_config.device) / (1024 ** 2))
                if torch.cuda.is_available()
                else 0.0,
                2,
            ),
            "wall_clock_seconds": round(perf_counter() - run_start, 2),
        },
        "pointcloud_stats": {
            "mean_point_count": round(float(np.mean(pts_arr)), 1),
            "mean_obstacle_point_count": round(float(np.mean(obs_pts_arr)), 1),
            "frames_with_obstacle_points": int(sum(1 for r in valid_recs if r["obstacle_point_count"] > 0)),
            "mean_valid_ratio_pct": round(
                float(np.mean([r["valid_ratio"] for r in valid_recs]) * 100.0) if valid_recs else 0.0,
                2,
            ),
            "mean_median_z_m": round(
                float(np.mean([r["median_z_m"] for r in valid_recs if r["median_z_m"] is not None])) if valid_recs else 0.0,
                3,
            ),
        },
        "waypoint_quality": {
            "mean_free_reach_m": round(float(np.mean([r["free_reach_m"] for r in valid_recs])) if valid_recs else 0.0, 3),
            "mean_min_clearance_m": round(float(np.mean([r["min_clearance_m"] for r in valid_recs])) if valid_recs else 0.0, 3),
            "mean_wp0_clearance_m": round(float(np.mean(wp0_clear_arr)) if wp0_clear_arr.size else 0.0, 3),
            "wp0_safe_ratio_pct": round(float((wp0_clear_arr >= 0.0).mean() * 100.0) if wp0_clear_arr.size else 0.0, 2),
            "heading_deg_mean": round(float(np.mean(yaws)) if yaws.size else 0.0, 3),
            "heading_deg_std": round(float(np.std(yaws)) if yaws.size else 0.0, 3),
            "heading_deg_min": round(float(np.min(yaws)) if yaws.size else 0.0, 3),
            "heading_deg_max": round(float(np.max(yaws)) if yaws.size else 0.0, 3),
            "heading_jitter_rms_deg": round(float(np.sqrt(np.mean(np.diff(yaws) ** 2))) if yaws.size >= 2 else 0.0, 3),
        },
        "outputs": {
            "rgb_waypoint_debug_mp4": str(args.output_dir / "rgb_waypoint_debug.mp4") if not args.only_keyframes else None,
            "pointcloud_depth_mp4": str(args.output_dir / "pointcloud_depth.mp4") if not args.only_keyframes else None,
            "rgb_and_pointcloud_mp4": str(args.output_dir / "rgb_and_pointcloud.mp4") if not args.only_keyframes else None,
            "metrics_jsonl": str(args.output_dir / "pointcloud_metrics.jsonl"),
            "keyframes_dir": str(keyframes_dir),
            "pipeline_recording": (
                recorder.summary() if recorder is not None else {"enabled": False}
            ),
        },
    }
    summary_path = args.output_dir / "pointcloud_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n[完成] 3D 点云反投影 + Waypoint 汇总统计：")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
