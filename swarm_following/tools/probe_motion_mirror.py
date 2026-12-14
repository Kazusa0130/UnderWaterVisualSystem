# -*- coding: utf-8 -*-
"""轨迹级倒影运动学实验。

实验不修改检测或跟踪结果，只把 tracker 的输出送入
``TrackMotionMirrorGuard``，统计“横向同步 + 纵向反向”的对称运动配对。模块不读取镜像轴；
与主线一致，倒影身份只在跟踪完成后由运动状态确定，不在检测阶段过滤倒影。

示例（mot venv）：
    track/envs/mot/Scripts/python.exe src/probe_motion_mirror.py \
      --det-cache outputs/track_bench_lr/det_cache/part04.json \
      --clip videos/split_lr/left/part04.mp4
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
for path in (str(SRC_DIR), str(PROJECT_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

import config as cfg  # noqa: E402
from detector import create_detector  # noqa: E402
from track import Detection, create_tracker  # noqa: E402
from track_motion_guard import MotionMirrorConfig, TrackMotionMirrorGuard  # noqa: E402


DEFAULT_CLIP = PROJECT_ROOT / "videos/split_lr/left/part04.mp4"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="轨迹级倒影运动学探针（只观测不抑制生产链）")
    ap.add_argument("--clip", type=Path, default=DEFAULT_CLIP)
    ap.add_argument("--det-cache", type=Path, default=None,
                    help="可选检测缓存 JSON；提供后跳过 YOLO 推理")
    ap.add_argument("--frames", type=int, default=0, help="0=全长")
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "outputs/motion_mirror_probe")
    ap.add_argument("--verify", action="store_true")
    return ap.parse_args()


def _blank_frame() -> np.ndarray:
    return np.zeros((int(cfg.HEIGHT), int(cfg.WIDTH), 3), dtype=np.uint8)


def _det_rows(rows) -> list[Detection]:
    return [Detection(float(r[0]), float(r[1]), float(r[2]), float(r[3]),
                      float(r[4]), int(r[5])) for r in rows]


def harvest(clip: Path, det_cache: Path | None, limit: int) -> tuple[dict, list, dict]:
    """收集 tracker 轨迹和逐帧目标。

    缓存模式仍读取视频帧给需要 frame 的 boxmot tracker；若视频不可用则退回黑帧，
    运动学本身不依赖图像。
    """
    cache = None
    if det_cache is not None:
        cache = json.loads(det_cache.read_text(encoding="utf-8"))
        fps = float(cache.get("fps", 30.0) or 30.0)
        frame_rows = cache["frames"]
        total = len(frame_rows)
    else:
        fps = 30.0
        frame_rows = None
        total = 0

    detector = None if cache is not None else create_detector()
    tracker = create_tracker(
        cfg.TRACKER_NAME,
        high_thresh=cfg.CONF,
        low_thresh=cfg.CONF_DET,
        max_age=cfg.TRACK_MAX_AGE,
        min_hits=cfg.TRACK_MIN_HITS,
        iou_thresh=cfg.TRACK_IOU_THRESH,
    )
    cap = cv2.VideoCapture(str(clip))
    if cap.isOpened():
        fps = float(cap.get(cv2.CAP_PROP_FPS) or fps)
        if not total:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    elif frame_rows is None:
        raise RuntimeError(f"无法打开素材: {clip}")
    n = min(limit, total) if limit else total
    trajectories: dict[int, list[tuple[float, float, float]]] = {}
    observations: list[list] = []
    blank = _blank_frame()
    for fi in range(n):
        frame = None
        if cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
        if frame_rows is not None:
            detections = _det_rows(frame_rows[fi])
        else:
            detections = detector.predict(frame).detections
        tracked = tracker.update(detections, frame if frame is not None else blank)
        observations.append(tracked)
        t = fi / max(fps, 1e-6)
        for item in tracked:
            if not getattr(item, "is_matched", True):
                continue
            cx = (float(item.x1) + float(item.x2)) * 0.5
            cy = (float(item.y1) + float(item.y2)) * 0.5
            trajectories.setdefault(int(item.track_id), []).append((t, cx, cy))
        if (fi + 1) % 300 == 0:
            print(f"[harvest] {fi + 1}/{n} tracks={len(trajectories)}", flush=True)
    cap.release()
    return trajectories, observations, {"fps": fps, "frames": len(observations),
                                       "width": int(cfg.WIDTH), "height": int(cfg.HEIGHT)}


def run_guard(observations: list, fps: float) -> list[dict]:
    guard = TrackMotionMirrorGuard(
        None,
        MotionMirrorConfig(
            fps=fps,
            window_s=float(getattr(cfg, "TRACK_MOTION_GUARD_WINDOW_S", 1.0)),
            pair_score_min=float(getattr(cfg, "TRACK_MOTION_GUARD_PAIR_SCORE_MIN", 0.68)),
        ),
    )
    matches = []
    for fi, tracked in enumerate(observations):
        _, info = guard.update(tracked, frame_idx=fi)
        matches.extend({"frame": fi, **pair} for pair in info["confirmed_pairs"])
    return matches


def main() -> int:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.verify:
        required = [args.out / "report.json", args.out / "trajectories.json"]
        ok = all(path.exists() for path in required)
        print(json.dumps({"ok": ok, "out": str(args.out)}, ensure_ascii=False))
        return 0 if ok else 1

    trajectories, observations, meta = harvest(args.clip, args.det_cache, args.frames)
    confirmed = run_guard(observations, meta["fps"])
    report = {
        "meta": {
            **meta,
            "clip": str(args.clip),
            "det_cache": str(args.det_cache) if args.det_cache else None,
            "tracker": cfg.TRACKER_NAME,
            "assembly": "tracker output -> TrackMotionMirrorGuard (no production suppression)",
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "labels": "匹配时中心在上方为倒影，在下方为原像",
        },
        "n_tracks": len(trajectories),
        "track_seconds": {str(tid): round(points[-1][0] - points[0][0], 2)
                          for tid, points in trajectories.items() if len(points) >= 2},
        "confirmed_pairs": confirmed,
    }
    (args.out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    compact = {str(tid): [[round(t, 4), round(x, 3), round(y, 3)] for t, x, y in points]
               for tid, points in trajectories.items()}
    (args.out / "trajectories.json").write_text(json.dumps(compact, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"ok": True, "n_tracks": len(trajectories),
                      "confirmed_pairs": len(confirmed),
                      "out": str(args.out)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
