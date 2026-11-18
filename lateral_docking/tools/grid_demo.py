"""Grid demo of the light-spot detector (``src/detect.py``) over ``outputs/raw_data``.

Standalone helper: it does not modify any production code.  It picks
``total_count % 6`` videos evenly spaced across the whole ``raw_data``
collection, runs ``detect()`` on every frame of each one and composites the
annotated streams into a single 2x3 grid video written to
``lateral_docking/report/``.  The remaining cell holds an info panel.

Usage (from the repository root)::

    python lateral_docking/tools/grid_demo.py
    python lateral_docking/tools/grid_demo.py --max-frames 300   # quick probe
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time

import cv2
import numpy as np

# Make the production module importable without touching it.
_SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, _SRC_DIR)

from detect import detect, draw_spots  # noqa: E402

_ROWS, _COLS = 2, 3
_CELL_W, _CELL_H = 640, 480
_BAR_H = 30  # per-cell caption bar height


def list_raw_videos(data_dir: str) -> list[str]:
    """All raw_data videos sorted by their numeric index."""
    files = [f for f in os.listdir(data_dir) if f.lower().endswith(".avi")]
    files.sort(key=lambda f: int(re.search(r"(\d+)", f).group(1)))
    return [os.path.join(data_dir, f) for f in files]


def open_video(path: str) -> cv2.VideoCapture | None:
    """Opens a capture, rejecting empty/corrupted files."""
    cap = cv2.VideoCapture(path)
    if cap.isOpened() and cap.get(cv2.CAP_PROP_FRAME_COUNT) > 0:
        return cap
    cap.release()
    return None


def pick_evenly(paths: list[str], count: int) -> list[str]:
    """``count`` paths evenly spaced over the sorted list, corrupted files
    replaced by their nearest valid neighbour."""
    picked: list[str] = []
    for k in np.linspace(0, len(paths) - 1, count):
        idx = int(round(k))
        for cand in paths[idx:] + paths[idx - 1::-1]:  # walk outwards from idx
            if cand not in picked and open_video(cand) is not None:
                picked.append(cand)
                break
    return picked


def draw_cell(frame: np.ndarray, label: str) -> np.ndarray:
    """Caption bar on top of an annotated cell frame."""
    cell = np.zeros((_CELL_H + _BAR_H, _CELL_W, 3), np.uint8)
    cell[_BAR_H:, :] = frame
    cv2.rectangle(cell, (0, 0), (_CELL_W, _BAR_H), (0, 0, 0), -1)
    cv2.putText(cell, label, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 255, 255), 1, cv2.LINE_AA)
    return cell


def draw_info_cell(paths: list[str], total: int, counts: list[int]) -> np.ndarray:
    """Info panel shown in the unused grid cell."""
    cell = np.zeros((_CELL_H + _BAR_H, _CELL_W, 3), np.uint8)
    lines = [
        "raw_data light-spot detect() demo",
        f"total videos: {total}   total % 6 = {len(paths)}",
        f"grid: {_ROWS} rows x {_COLS} cols",
        "",
        "selected (evenly spaced):",
    ]
    lines += [f"  {os.path.basename(p)}  ({counts[i]} frames)"
              for i, p in enumerate(paths)]
    y = 40
    for line in lines:
        cv2.putText(cell, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 1, cv2.LINE_AA)
        y += 34
    return cell


def main() -> None:
    parser = argparse.ArgumentParser(description="2x3 grid detect() demo over raw_data.")
    parser.add_argument("--data-dir", default="./lateral_docking/outputs/raw_data")
    parser.add_argument("--out-dir", default="./lateral_docking/report")
    parser.add_argument("--fps", type=float, default=20.0)
    parser.add_argument("--max-frames", type=int, default=700,
                        help="composite length limit, 0 = longest selected video")
    parser.add_argument("--show", action="store_true", help="open a preview window")
    args = parser.parse_args()

    if not os.path.isdir(args.data_dir):
        raise SystemExit(f"data dir not found: {args.data_dir}")

    all_paths = list_raw_videos(args.data_dir)
    count = len(all_paths) % 6
    if count == 0:
        raise SystemExit("total % 6 == 0: nothing to demo")
    picked = pick_evenly(all_paths, count)
    print(f"total videos: {len(all_paths)}, total % 6 = {count}")
    for p in picked:
        print(f"  selected: {os.path.basename(p)}")

    caps = [open_video(p) for p in picked]
    counts = [int(c.get(cv2.CAP_PROP_FRAME_COUNT)) for c in caps]
    n_cells = _ROWS * _COLS

    grid_w, grid_h = _COLS * _CELL_W, _ROWS * (_CELL_H + _BAR_H)
    out_path = os.path.join(args.out_dir, "detect_grid_demo_raw_data.mp4")
    os.makedirs(args.out_dir, exist_ok=True)
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"),
                             args.fps, (grid_w, grid_h))
    if not writer.isOpened():
        writer.release()
        out_path = os.path.splitext(out_path)[0] + ".avi"
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"DIVX"),
                                 args.fps, (grid_w, grid_h))
        if not writer.isOpened():
            raise RuntimeError(f"cannot open a video writer for {out_path}")

    info_cell = draw_info_cell(picked, len(all_paths), counts)
    info_slot = n_cells - 1  # last cell of the grid
    infer_ms: list[float] = []
    frame_i = 0
    t_start = time.perf_counter()
    try:
        while True:
            if args.max_frames and frame_i >= args.max_frames:
                break
            grid = np.zeros((grid_h, grid_w, 3), np.uint8)
            active = 0
            for slot, cap in enumerate(caps):
                row, col = divmod(slot, _COLS)
                y0, x0 = row * (_CELL_H + _BAR_H), col * _CELL_W
                if cap is None:
                    continue
                ok, frame = cap.read()
                if ok:
                    active += 1
                    t0 = time.perf_counter()
                    centers = detect(frame)
                    infer_ms.append((time.perf_counter() - t0) * 1000.0)
                    vis = draw_spots(frame, centers)
                    label = f"{os.path.basename(picked[slot])} | spots: {len(centers)}"
                    grid[y0:y0 + _CELL_H + _BAR_H, x0:x0 + _CELL_W] = draw_cell(vis, label)
                # else: keep the last written pixels (freeze frame effect).
            row, col = divmod(info_slot, _COLS)
            y0, x0 = row * (_CELL_H + _BAR_H), col * _CELL_W
            grid[y0:y0 + _CELL_H + _BAR_H, x0:x0 + _CELL_W] = info_cell
            writer.write(grid)
            if args.show:
                cv2.imshow("grid demo", grid)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            frame_i += 1
            if not active:
                break
    finally:
        for cap in caps:
            if cap is not None:
                cap.release()
        writer.release()
        if args.show:
            cv2.destroyAllWindows()

    print("-" * 60)
    print(f"composite      : {frame_i} frames @ {args.fps:.0f} fps "
          f"({frame_i / args.fps:.1f} s), {grid_w}x{grid_h}")
    if infer_ms:
        print(f"detect()       : median {np.median(infer_ms):.1f} ms, "
              f"p95 {np.percentile(infer_ms, 95):.1f} ms, "
              f"{len(infer_ms)} frame inferences total")
    print(f"demo video     : {out_path}")


if __name__ == "__main__":
    main()
