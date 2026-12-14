# -*- coding: utf-8 -*-
"""效果视频 runner（并行深度 || detect→rescue→hybridsort→运动倒影识别 → 可视化）。

与主程序复用 FrameProcessor 的并行深度估计、检测、过滤、跟踪和运动配对。
标注层按 --style 二选一，并默认开启与追踪并行的 LiteAnyStereo V2-M 深度估计与可视化
（左屏：追踪框 + 轨迹尾迹 + 目标深度 Z & 三维欧氏距离 D 标签；右屏：稠密深度伪彩图 + 目标投影）：

  clean（默认）：聚焦追踪目标本身的呈现；
  debug：叠加检测置信度、运动配对数和帧耗时，供调试使用。

运行（须用 mot venv 解释器，boxmot 25.0.0 只装在那里）：
    track/envs/mot/Scripts/python.exe src/run_effect_video.py --max-frames 120 --style clean

契约：成功时 stdout 末行为单行 JSON
    {"n_frames":…, "backend":…, "unique_ids":…, "ms_per_frame":…, "depth_ok_ratio":…,
     "out":…, "style":…}
"""

import argparse
import json
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import cv2

import config as cfg
from depth_module import BACKENDS as DEPTH_BACKENDS, PROFILES as DEPTH_PROFILES, build_depth_runner
from depth_visualizer import compose_tracking_and_depth
from detector import create_detector
from frame_processor import FramePacket
from motion_mirror_visualizer import CleanRenderer, FONT, id_color
from perception_factory import build_frame_processor, build_motion_visualizer

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

DEFAULT_START, DEFAULT_END = 3179, 6755   # 最忙 2 分钟窗（左目源帧号，左闭右开）
DEFAULT_OUT = _PROJECT_ROOT + "/outputs/effect_video/hybridsort_demo.mp4"


def fail(msg: str, code: int = 1) -> int:
    print(f"[run_effect_video] 失败: {msg}", file=sys.stderr)
    return code


def main() -> int:
    ap = argparse.ArgumentParser(description="生产链效果视频（并行深度 || detect→rescue→tracker→运动配对）")
    ap.add_argument("--start", type=int, default=DEFAULT_START, help="源左目起始帧号（含）")
    ap.add_argument("--end", type=int, default=DEFAULT_END, help="源左目结束帧号（不含）")
    ap.add_argument("--out", type=str, default=DEFAULT_OUT, help="输出 mp4 路径")
    ap.add_argument("--style", type=str, choices=["clean", "debug"], default="clean",
                    help="clean=聚焦目标（默认）；debug=叠加运动配对调试信息")
    ap.add_argument("--max-frames", type=int, default=0, help=">0 时限制写入帧数（调试用）")
    ap.add_argument("--backend", default=None, choices=sorted(cfg.BACKEND_WEIGHTS),
                    help="检测后端（默认 cfg.DETECTOR_BACKEND）")
    ap.add_argument("--depth", dest="enable_depth", action="store_true", default=bool(cfg.DEPTH_ENABLED),
                    help="开启并行深度估计与目标深度/距离可视化（默认按 config.DEPTH_ENABLED）")
    ap.add_argument("--no-depth", dest="enable_depth", action="store_false",
                    help="关闭深度估计（仅输出单屏追踪视频）")
    ap.add_argument("--depth-backend", type=str, default=cfg.DEPTH_BACKEND, choices=list(DEPTH_BACKENDS),
                    help="深度后端：主线 LiteAnyStereo")
    ap.add_argument("--depth-profile", type=str, default=cfg.DEPTH_PROFILE, choices=sorted(DEPTH_PROFILES),
                    help="立体标定/对齐剖面（默认 cfg.DEPTH_PROFILE）")
    ap.add_argument("--side-by-side", dest="side_by_side", action="store_true",
                    default=bool(getattr(cfg, "DEPTH_VIS_SIDE_BY_SIDE", True)),
                    help="开启左追踪+右深度图并排输出（默认开启）")
    ap.add_argument("--no-side-by-side", dest="side_by_side", action="store_false",
                    help="仅在单屏追踪画面上叠加目标深度/距离标签")
    args = ap.parse_args()
    if args.start < 0 or args.end <= args.start:
        return fail(f"非法帧区间 [{args.start}, {args.end})")
    if getattr(cfg, "INPUT_MODE", "following_data1") != "stereo_new":
        return fail(f"效果视频仅支持 INPUT_MODE=stereo_new（当前 {cfg.INPUT_MODE!r}）")

    backend = args.backend or cfg.DETECTOR_BACKEND
    out_path = Path(args.out) if args.out else (
        Path(DEFAULT_OUT) if backend == cfg.DETECTOR_BACKEND
        else Path(DEFAULT_OUT).with_name(f"{backend}_demo.mp4"))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with ExitStack() as resources:
        detector = create_detector(backend=backend)
        depth_runner = None
        if args.enable_depth:
            depth_runner = build_depth_runner(
                backend=args.depth_backend,
                profile=args.depth_profile,
                size=(cfg.WIDTH, cfg.HEIGHT),
                input_mode=cfg.INPUT_MODE,
            )
            if depth_runner is not None:
                resources.callback(depth_runner.close)

        cap_l = cv2.VideoCapture(cfg.CAMERA_INDEX_LEFT)
        resources.callback(cap_l.release)
        cap_r = cv2.VideoCapture(cfg.CAMERA_INDEX_RIGHT)
        resources.callback(cap_r.release)
        if not (cap_l.isOpened() and cap_r.isOpened()):
            return fail(f"无法打开输入: left={cfg.CAMERA_INDEX_LEFT} right={cfg.CAMERA_INDEX_RIGHT}")
        fps_src = cap_l.get(cv2.CAP_PROP_FPS) or 30.0
        n_src = int(cap_l.get(cv2.CAP_PROP_FRAME_COUNT))
        if args.end > n_src:
            print(f"[run_effect_video] end {args.end} 超出源帧数 {n_src}，截断", file=sys.stderr)
            args.end = n_src
        cap_l.set(cv2.CAP_PROP_POS_FRAMES, args.start)
        cap_r.set(cv2.CAP_PROP_POS_FRAMES, args.start)

        processor = build_frame_processor(
            lambda packet: detector.predict(packet.left), fps_src, depth_runner=depth_runner
        )
        motion_guard = processor.recognizer
        motion_suppress = processor.suppress

        use_side_by_side = depth_runner is not None and bool(args.side_by_side)
        out_size = (cfg.WIDTH * 2, cfg.HEIGHT) if use_side_by_side else (cfg.WIDTH, cfg.HEIGHT)
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_src, out_size)
        resources.callback(writer.release)
        if not writer.isOpened():
            return fail(f"VideoWriter 打开失败: {out_path}（本机 OpenCV 需 mp4v fourcc）")

        clean = CleanRenderer() if args.style == "clean" else None
        motion_visualizer = build_motion_visualizer(fps_src) if args.style == "debug" else None
        n_frames = 0
        ms_sum = 0.0
        depth_ms_sum = 0.0
        track_ms_sum = 0.0
        targets_total = 0
        targets_depth_ok = 0
        ids_seen = set()
        motion_suppressed_frames = 0
        motion_suppressed_ids = set()
        motion_pair_frames = 0
        motion_pairs: dict[int, int] = {}
        limit = args.max_frames if args.max_frames and args.max_frames > 0 else args.end - args.start
        depth_unverified = not bool(getattr(cfg, "DEPTH_SCALE_VERIFIED", False))

        try:
            fi = args.start
            while fi < args.end and n_frames < limit:
                t0 = time.perf_counter()
                ret_l, left = cap_l.read()
                ret_r, right = cap_r.read()
                if not (ret_l and ret_r):
                    print(f"[run_effect_video] 帧读取提前结束 @ {fi}", file=sys.stderr)
                    break

                index = fi - args.start
                result = processor.process(FramePacket(index, index / max(fps_src, 1e-6), left, right))
                tracked, motion_roles = result.tracked, result.roles
                if motion_roles:
                    motion_pair_frames += 1
                    motion_pairs.update(motion_roles)
                    if motion_suppress:
                        motion_suppressed_frames += 1
                        motion_suppressed_ids.update(motion_roles)

                annotated = left.copy()
                for tgt in tracked:
                    ids_seen.add(int(tgt.track_id))
                    targets_total += 1
                    if getattr(tgt, "depth_valid", False):
                        targets_depth_ok += 1

                if args.style == "clean":
                    clean.draw(annotated, tracked, fi, fi / fps_src, roles=motion_roles)
                else:
                    for tgt in tracked:
                        x1, y1 = max(0, int(tgt.x1)), max(0, int(tgt.y1))
                        x2, y2 = min(cfg.WIDTH - 1, int(tgt.x2)), min(cfg.HEIGHT - 1, int(tgt.y2))
                        tid = int(tgt.track_id)
                        display_id = int(motion_roles.get(tid, tid))
                        display_color = id_color(display_id)
                        display_text = (f"Mirror: id {display_id}" if tid in motion_roles
                                        else f"Track: id {display_id}")
                        cv2.rectangle(annotated, (x1, y1), (x2, y2), display_color, 2)
                        cv2.putText(annotated, f"{display_text} {tgt.score:.2f}",
                                    (x1, max(12, y1 - 6)), FONT, 0.5, display_color, 1, cv2.LINE_AA)
                    cv2.putText(annotated, f"Motion pairs: {len(motion_roles)}",
                                (8, 22), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                    ms_now_tmp = (time.perf_counter() - t0) * 1000.0
                    fps_now = 1000.0 / ms_now_tmp if ms_now_tmp > 0 else 0.0
                    cv2.putText(annotated, f"frame:{fi} {fps_now:4.1f}fps {ms_now_tmp:5.1f}ms",
                                (8, 44), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                    if motion_visualizer is not None:
                        motion_visualizer.overlay(
                            annotated, tracked, motion_roles,
                            frame_idx=fi, t_s=fi / max(fps_src, 1e-6),
                        )

                if result.depth_frame is not None:
                    depth_ms_sum += result.depth_frame.total_ms
                    track_ms_sum += result.track_ms
                    annotated = compose_tracking_and_depth(
                        annotated,
                        result.depth_frame,
                        tracked,
                        motion_roles,
                        side_by_side=use_side_by_side,
                        max_depth_m=float(getattr(cfg, "DEPTH_VIS_MAX_M", 4.0)),
                        track_ms=result.track_ms,
                        total_ms=result.total_ms,
                        depth_unverified=depth_unverified,
                        show_colorbar=bool(getattr(cfg, "DEPTH_VIS_SHOW_COLORBAR", True)),
                        draw_badges_on_left=True,
                    )

                ms_now = (time.perf_counter() - t0) * 1000.0
                ms_sum += ms_now
                n_frames += 1

                writer.write(annotated)
                fi += 1
        except Exception:
            import traceback
            traceback.print_exc()
            return fail("处理循环异常（见上方 traceback）")

    if n_frames == 0:
        return fail("未写出任何帧")

    depth_ok_ratio = round(targets_depth_ok / targets_total, 4) if targets_total > 0 else 0.0
    meta = {
        "style": args.style,
        "detector": {"backend": backend, "weights": Path(cfg.BACKEND_WEIGHTS[backend]).name,
                     "imgsz": int(getattr(cfg, "BACKEND_IMGSZ", {}).get(backend, cfg.DETECT_IMGSZ))},
        "motion_guard": {
            "enabled": motion_guard.enabled,
            "pair_frames": motion_pair_frames,
            "pairs": {str(k): v for k, v in sorted(motion_pairs.items())},
            "suppress": motion_suppress,
            "n_suppressed_frames": motion_suppressed_frames,
            "suppressed_ids": sorted(motion_suppressed_ids),
        },
        "segment": [args.start, args.end],
        "depth": {
            "enabled": depth_runner is not None,
            "backend": args.depth_backend if depth_runner is not None else None,
            "profile": depth_runner.module.profile if depth_runner is not None else None,
            "parallel": bool(getattr(cfg, "DEPTH_PARALLEL", True)) if depth_runner is not None else False,
            "side_by_side": use_side_by_side,
            "depth_ms_mean": round(depth_ms_sum / n_frames, 2) if depth_runner is not None else 0.0,
            "track_ms_mean": round(track_ms_sum / n_frames, 2) if depth_runner is not None else 0.0,
            "targets_total": targets_total,
            "targets_depth_ok": targets_depth_ok,
        },
    }
    print(json.dumps({"meta": meta}, ensure_ascii=False))

    ms_per_frame = ms_sum / n_frames
    result = {
        "n_frames": n_frames,
        "backend": backend,
        "unique_ids": len(ids_seen),
        "ms_per_frame": round(ms_per_frame, 2),
        "depth_ok_ratio": depth_ok_ratio,
        "out": str(out_path),
        "style": args.style,
    }
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
