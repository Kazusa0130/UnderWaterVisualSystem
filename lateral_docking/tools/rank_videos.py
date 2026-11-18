"""Rank videos in a folder by full-pipeline pose quality.

Standalone helper: it does not modify any production code.  It runs the
``pipeline_grid_demo.CellPipeline`` replica (spot detect + mirror removal +
PnP) on a probe window of every unique video in a folder and prints a ranked
table, so the best clips can be picked for a demo grid.

Usage (from the repository root)::

    python lateral_docking/tools/rank_videos.py --data-dir lateral_docking/videos/2026_0812 --half left --flip both
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from contextlib import redirect_stdout

import cv2
import numpy as np

_TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _TOOLS_DIR)

from pipeline_grid_demo import CellPipeline, dedupe, list_raw_videos  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Rank videos by pipeline pose quality.")
    parser.add_argument("--data-dir", default="./lateral_docking/videos/2026_0812")
    parser.add_argument("--half", choices=["left", "right", "none"], default="left")
    parser.add_argument("--flip", choices=["both", "none", "v", "h"], default="both")
    parser.add_argument("--max-frames", type=int, default=600,
                        help="probe window per video, 0 = full length")
    parser.add_argument("--top", type=int, default=6, help="head of the ranking to echo")
    args = parser.parse_args()

    flip_code = {"both": -1, "v": 0, "h": 1, "none": None}[args.flip]

    def preprocess(frame: np.ndarray) -> np.ndarray:
        if args.half == "left":
            return frame[:, 0:frame.shape[1] // 2]
        if args.half == "right":
            return frame[:, frame.shape[1] // 2:]
        return frame

    paths = dedupe(list_raw_videos(args.data_dir))
    print(f"{len(paths)} unique videos in {args.data_dir}, "
          f"probe window {args.max_frames or 'full'} frames, half={args.half}, flip={args.flip}")
    rows = []
    for p in paths:
        cell = CellPipeline(p, flip_code=flip_code, preprocess=preprocess)
        t0 = time.perf_counter()
        while not args.max_frames or cell.read < args.max_frames:
            if not cell.step():
                break
        wall = time.perf_counter() - t0
        cell.cap.release()
        rate = 100.0 * cell.n_valid / cell.read if cell.read else 0.0
        m5 = 100.0 * cell.n_mode5 / cell.read if cell.read else 0.0
        rows.append((rate, m5, os.path.basename(p), cell.read, cell.n_mode4, cell.n_mode5, wall))
        print(f"  {os.path.basename(p):>16}: valid {rate:5.1f}%  5pt {m5:5.1f}%  "
              f"({cell.read} frames, {wall:.0f}s)")

    rows.sort(key=lambda r: (-r[0], -r[1]))
    print("-" * 72)
    print(f"{'rank':>4}  {'video':>16}  {'valid%':>7}  {'5pt%':>6}  frames")
    for i, (rate, m5, name, read, _m4, _m5, _w) in enumerate(rows, 1):
        marker = "  <-- top" if i <= args.top else ""
        print(f"{i:>4}  {name:>16}  {rate:>7.1f}  {m5:>6.1f}  {read}{marker}")

    top = [r[2] for r in rows[:args.top]]
    print(f"\n--include {','.join(top)}")


if __name__ == "__main__":
    main()
