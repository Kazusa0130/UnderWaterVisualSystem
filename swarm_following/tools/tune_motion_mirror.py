# -*- coding: utf-8 -*-
"""离线扫参轨迹运动倒影识别器。

该脚本回放 tracker 已保存的中心轨迹，通过匹配次数、轨迹 ID 与首次匹配帧
比较参数的敏感度。准确率和召回率需要人工真值。

示例（仓库根目录）：
    python src/tune_motion_mirror.py
    python src/tune_motion_mirror.py --out outputs/motion_mirror_tuning/report.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path
from types import SimpleNamespace

SRC_DIR = Path(__file__).resolve().parent
ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from track_motion_guard import MotionMirrorConfig, TrackMotionMirrorGuard  # noqa: E402


DEFAULT_TRAJECTORIES = [
    ROOT / "outputs/motion_mirror_probe/part01_prod_full_v2/trajectories.json",
    ROOT / "outputs/motion_mirror_probe/part04_prod_full_v2/trajectories.json",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="轨迹运动倒影识别离线扫参")
    parser.add_argument("--trajectories", nargs="+", type=Path,
                        default=DEFAULT_TRAJECTORIES)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--out", type=Path,
                        default=ROOT / "outputs/motion_mirror_tuning/report.json")
    return parser.parse_args()


def _replay_rows(path: Path, fps: float) -> tuple[list[list], dict[int, str], int]:
    """把 ``trajectories.json`` 重建为逐帧的轻量 TrackedTarget 列表。"""
    raw = json.loads(path.read_text(encoding="utf-8"))
    by_frame: dict[int, dict[int, object]] = {}
    labels: dict[int, str] = {}
    max_frame = 0
    for raw_id, points in raw.items():
        tid = int(raw_id)
        for t, x, y in points:
            frame = int(round(float(t) * fps))
            max_frame = max(max_frame, frame)
            target = SimpleNamespace(
                track_id=tid,
                x1=float(x) - 1.0,
                x2=float(x) + 1.0,
                y1=float(y) - 1.0,
                y2=float(y) + 1.0,
                is_matched=True,
            )
            by_frame.setdefault(frame, {})[tid] = target
        labels[tid] = "track"
    rows = [[by_frame.get(frame, {}).get(tid) for tid in sorted(by_frame.get(frame, {}))]
            for frame in range(max_frame + 1)]
    return rows, labels, max_frame + 1


def evaluate(path: Path, config_values: dict, fps: float) -> dict:
    rows, labels, frame_count = _replay_rows(path, fps)
    guard = TrackMotionMirrorGuard(
        None,
        MotionMirrorConfig(fps=fps, **config_values),
    )
    pair_keys: set[tuple[int, int]] = set()
    matched_track_ids: set[int] = set()
    matches = []
    for frame_idx, tracked in enumerate(rows):
        _, info = guard.update(tracked, frame_idx=frame_idx)
        for pair in info["confirmed_pairs"]:
            key = (pair["a"], pair["b"])
            pair_keys.add(key)
            matched_track_ids.update(key)
            matches.append({"frame": frame_idx, "source_id": pair["source_id"],
                            "reflection_id": pair["reflection_id"], "score": pair["score"],
                            "score_margin": pair["score_margin"]})
    return {
        "clip": path.parent.name,
        "frames": frame_count,
        "tracks": len(labels),
        "confirmed_pair_count": len(pair_keys),
        "matched_track_count": len(matched_track_ids),
        "matches": matches,
    }


def main() -> int:
    args = parse_args()
    # 用覆盖率和匹配事件观察参数敏感度。
    grid = {
        "window_s": (0.75, 1.0),
        "pair_score_min": (0.64, 0.68, 0.72),
    }
    names = tuple(grid)
    configs = [dict(zip(names, values)) for values in itertools.product(*(grid[n] for n in names))]
    all_results: list[dict] = []
    for index, values in enumerate(configs, 1):
        per_clip = [evaluate(path, values, args.fps) for path in args.trajectories]
        total_pairs = sum(row["confirmed_pair_count"] for row in per_clip)
        total_tracks = sum(row["matched_track_count"] for row in per_clip)
        all_results.append({"parameters": values, "confirmed_pair_count": total_pairs,
                            "matched_track_count": total_tracks, "per_clip": per_clip})
        print(f"[tune] {index}/{len(configs)} pairs={total_pairs} tracks={total_tracks} params={values}", flush=True)

    report = {
        "objective": "measure pair and track coverage sensitivity",
        "inputs": [str(path) for path in args.trajectories],
        "fps": args.fps,
        "grid": {name: list(values) for name, values in grid.items()},
        "all_results": all_results,
        "label_note": "覆盖数未使用人工真值。匹配时中心在上方为倒影，在下方为原像。",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"ok": True, "configs": len(configs),
                      "out": str(args.out)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
