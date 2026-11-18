"""Single-video demo of the full lateral_docking pipeline.

Standalone helper: it does not modify any production code.  It reuses the
per-frame logic of ``pipeline_grid_demo.CellPipeline`` (an exact replica of
``src/main.py``'s loop: one ``SpotDetector`` pass per frame feeding the
five-point ``Solver`` PnP and the near layer) on one input video and writes
the annotated demo video to ``lateral_docking/report/``.

For side-by-side stereo inputs (1280 wide) pass ``--half left|right`` to keep
only one camera view, exactly like ``src/main.py``'s frame splitting.

Usage (from the repository root)::

    python lateral_docking/tools/pipeline_demo.py --video lateral_docking/videos/2026_1019/data0.avi --half left --flip none
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import cv2
import numpy as np

_TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _TOOLS_DIR)  # reuse the grid demo's pipeline replica

from pipeline_grid_demo import _BAR_H, _CELL_W, CellPipeline, draw_cell  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Full-pipeline demo on one video.")
    parser.add_argument("--video", default="./lateral_docking/videos/2026_1019/data0.avi")
    parser.add_argument("--out-dir", default="./lateral_docking/report")
    parser.add_argument("--fps", type=float, default=20.0)
    parser.add_argument("--half", choices=["left", "right", "none"], default="none",
                        help="keep one half of a side-by-side stereo input")
    parser.add_argument("--flip", choices=["both", "none", "v", "h"], default="none",
                        help="pre-processing flip; 'both' = 180 deg")
    parser.add_argument("--max-frames", type=int, default=0, help="0 = all frames")
    parser.add_argument("--show", action="store_true", help="open a preview window")
    args = parser.parse_args()

    if not os.path.isfile(args.video):
        raise SystemExit(f"video not found: {args.video}")

    def preprocess(frame: np.ndarray) -> np.ndarray:
        if args.half == "left":
            return frame[:, 0:frame.shape[1] // 2]
        if args.half == "right":
            return frame[:, frame.shape[1] // 2:]
        return frame

    flip_code = {"both": -1, "v": 0, "h": 1, "none": None}[args.flip]
    cell = CellPipeline(args.video, flip_code=flip_code, preprocess=preprocess)
    print(f"video: {args.video} ({cell.n_frames} frames), "
          f"half={args.half}, flip={args.flip}")

    os.makedirs(args.out_dir, exist_ok=True)
    name = os.path.splitext(os.path.basename(args.video))[0]
    out_path = os.path.join(args.out_dir, f"pipeline_demo_{name}.mp4")
    size = (_CELL_W, 480 + _BAR_H)
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"),
                             args.fps, size)
    if not writer.isOpened():
        writer.release()
        out_path = os.path.splitext(out_path)[0] + ".avi"
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"DIVX"),
                                 args.fps, size)
        if not writer.isOpened():
            raise RuntimeError(f"cannot open a video writer for {out_path}")

    frame_i = 0
    t_start = time.perf_counter()
    try:
        while True:
            if args.max_frames and frame_i >= args.max_frames:
                break
            if not cell.step():
                break
            is_ok = cell.status.endswith("OK")
            writer.write(draw_cell(cell.last_frame, cell.status, is_ok))
            if args.show:
                cv2.imshow("pipeline demo", draw_cell(cell.last_frame, cell.status, is_ok))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            frame_i += 1
    finally:
        writer.release()
        cell.cap.release()
        if args.show:
            cv2.destroyAllWindows()

    wall = time.perf_counter() - t_start
    pct = 100.0 * cell.n_valid / cell.read if cell.read else 0.0
    print("-" * 60)
    print(f"processed      : {frame_i} frames @ {args.fps:.0f} fps "
          f"({frame_i / args.fps:.1f} s), wall {wall:.0f} s")
    print(f"pose valid     : {cell.n_valid} ({pct:.1f}%), "
          f"4pt {cell.n_mode4}, 5pt {cell.n_mode5}, near {cell.n_near}")
    print(f"demo video     : {out_path}")


if __name__ == "__main__":
    main()
