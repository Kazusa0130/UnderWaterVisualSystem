"""Grid demo of the full lateral_docking pipeline over ``outputs/raw_data``.

Standalone helper: it does not modify any production code.  Each grid cell
runs an independent replica of ``src/main.py``'s per-frame logic (one
``SpotDetector`` / ``detect.py`` pass per frame feeding the far layer, the
five-point ``Solver`` PnP, and the near layer, ``near_range.NearRangeTracker``
built by ``main.build_near_tracker``) on one raw_data video, and the
annotated streams are composited into a 2x3 grid video written to
``lateral_docking/report/``.

Usage (from the repository root)::

    python lateral_docking/tools/pipeline_grid_demo.py
    python lateral_docking/tools/pipeline_grid_demo.py --max-frames 40   # probe
"""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import re
import sys
import time
from contextlib import redirect_stdout

import cv2
import numpy as np

# Make the production modules importable without touching them.
_SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, _SRC_DIR)

from config import CONFIG_PATH, OBJ_LENGTH, OBJ_WIDTH  # noqa: E402
# The exact near-layer setup and overlay main.py uses.
from main import MODE_FAR, MODE_NEAR, build_near_tracker, visualize_frame  # noqa: E402
from solver import Solver  # noqa: E402
from spot_detector import SpotDetector  # noqa: E402

_ROWS, _COLS = 2, 3
_CELL_W, _CELL_H, _BAR_H = 640, 480, 30
_GREEN, _RED, _YELLOW = (0, 255, 0), (0, 0, 255), (0, 255, 255)


class CellPipeline:
    """Replica of ``main()``'s per-frame logic for one video."""

    def __init__(self, path: str, flip_code: int | None = None,
                 preprocess: "callable | None" = None) -> None:
        self.path = path
        self.name = os.path.basename(path)
        self.flip_code = flip_code  # cv2.flip code; None = no flip
        self.preprocess = preprocess  # optional callable frame -> mono view
        self.cap = cv2.VideoCapture(path)
        self.n_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.spot = SpotDetector(debug=False)
        self.near = build_near_tracker()  # per-video gate state, as in main()
        self.solver = Solver(
            config_path=CONFIG_PATH, obj_width=OBJ_WIDTH, obj_length=OBJ_LENGTH
        )
        self.status = ""
        # Last frame's serial/CSV values: mode and (x, y, z, roll, pitch, yaw),
        # or None when the frame had no output.
        self.mode = MODE_FAR
        self.output: tuple | None = None
        # Counters for the final summary.
        self.read = 0
        self.n_mode4 = 0  # frames with exactly four candidate spots (no pose solved)
        self.n_mode5 = 0  # frames with five or more candidate spots
        self.n_valid = 0
        self.n_near = 0   # near-layer frames with an estimate

    def step(self) -> bool:
        """Process one frame; returns False when the video has ended."""
        ok, frame = self.cap.read()
        if not ok:
            return False
        mono = cv2.flip(frame, self.flip_code) if self.flip_code is not None else frame
        if self.preprocess is not None:
            mono = self.preprocess(mono)
        out_frame = mono.copy()

        rvec = tvec = tvec_cam = None
        output = None
        self.spot.detect(mono)  # the frame's only detect.py pass
        size = (mono.shape[1], mono.shape[0])

        # Far layer: five-point PnP search on every frame (no pose from four spots).
        points, pnp_point_mode, out_frame = self.spot.get_points(mono, out_frame)
        if pnp_point_mode == 1:
            # Solver failure prints are silenced to keep the console readable.
            with redirect_stdout(io.StringIO()):
                success, rvec_raw, tvec_raw = self.solver.solver(points)
            if success and rvec_raw is not None and tvec_raw is not None:
                # Number the five points the search settled on (as main.py does).
                out_frame = SpotDetector.draw_final_points(
                    out_frame, self.solver.last_points
                )
                rvec = rvec_raw.flatten()
                tvec = tvec_raw.flatten()
                _, tvec_cam, roll, pitch, yaw = (
                    self.solver.get_camera_pose_euler_in_target_frame(rvec, tvec)
                )
                output = (
                    tvec_cam[0], tvec_cam[1], tvec_cam[2],
                    np.degrees(roll), np.degrees(pitch), np.degrees(yaw),
                )
        # SpotDetector.get_points() mode: 1 = five or more, 0 = four spots.
        if pnp_point_mode == 1:
            self.n_mode5 += 1
        elif pnp_point_mode == 0:
            self.n_mode4 += 1

        # Near layer, gated per frame as in main.py.
        est = self.near.step(
            self.spot.spots,
            self.spot.areas,
            size,
            pose_z=None if output is None else float(tvec_cam[2]),
            reproj_px=None if output is None else self.solver._last_reproj_error,
            five_points=None if output is None else self.solver.last_points,
        )
        mode = MODE_NEAR if self.near.active else MODE_FAR
        if mode == MODE_NEAR:
            out_frame = self.near.draw(out_frame, self.spot.spots, est)
            if est is not None:
                output = (est.dx_px, est.dy_px, est.z_m, 0.0, 0.0, 0.0)
                self.n_near += 1

        self.mode, self.output = mode, output
        if output is not None:
            self.n_valid += 1

        # Solver failure prints are silenced to keep the console readable.
        with redirect_stdout(io.StringIO()):
            out_frame = visualize_frame(
                frame=out_frame,
                rvec=rvec,
                tvec=tvec,
                solver=self.solver,
                is_valid=output is not None,
                show_rotation=True,
                pose_text=output if mode == MODE_FAR else None,
                mode=pnp_point_mode,
            )

        state = "OK" if output is not None else "LOST"
        if mode == MODE_NEAR:
            self.status = f"{self.name} | NEAR {state}"
        else:
            label = "5pt" if pnp_point_mode == 1 else ("4pt" if pnp_point_mode == 0 else "--")
            self.status = f"{self.name} | {label} {state}"
        self.read += 1
        self._last = out_frame
        return True

    @property
    def last_frame(self) -> np.ndarray:
        return getattr(self, "_last", np.zeros((_CELL_H, _CELL_W, 3), np.uint8))


def list_raw_videos(data_dir: str) -> list[str]:
    exts = {".avi", ".mp4", ".mov", ".mkv"}
    files = [f for f in os.listdir(data_dir) if os.path.splitext(f)[1].lower() in exts]
    files.sort(key=lambda f: int(re.search(r"(\d+)", f).group(1)))
    return [os.path.join(data_dir, f) for f in files]


def md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dedupe(paths: list[str], min_frames: int = 10) -> list[str]:
    """Content-unique, playable videos, in original order.

    Duplicate copies (identical md5) and clips shorter than ``min_frames``
    are dropped, so the grid cannot fill up with copies of one recording.
    """
    seen: set[str] = set()
    unique: list[str] = []
    for p in paths:
        if md5(p) in seen:
            continue
        cap = cv2.VideoCapture(p)
        good = cap.isOpened() and cap.get(cv2.CAP_PROP_FRAME_COUNT) >= min_frames
        cap.release()
        if not good:
            continue
        seen.add(md5(p))
        unique.append(p)
    return unique


def pick_evenly(paths: list[str], count: int) -> list[str]:
    """``count`` paths evenly spaced over the (already deduplicated) list."""
    idxs = np.unique(np.round(np.linspace(0, len(paths) - 1, count)).astype(int))
    while len(idxs) < count and len(paths) > len(idxs):  # rounding collisions
        missing = set(range(len(paths))) - set(idxs)
        idxs = np.unique(np.append(idxs, min(missing, key=lambda i: abs(i - len(paths) // 2))))
    return [paths[i] for i in sorted(idxs)[:count]]


def draw_cell(frame: np.ndarray, status: str, is_ok: bool) -> np.ndarray:
    cell = np.zeros((_CELL_H + _BAR_H, _CELL_W, 3), np.uint8)
    cell[_BAR_H:, :] = frame
    cv2.rectangle(cell, (0, 0), (_CELL_W, _BAR_H), (0, 0, 0), -1)
    cv2.putText(cell, status, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                _GREEN if is_ok else _RED, 1, cv2.LINE_AA)
    return cell


def main() -> None:
    parser = argparse.ArgumentParser(description="2x3 grid demo of the full pipeline.")
    parser.add_argument("--data-dir", default="./lateral_docking/outputs/raw_data")
    parser.add_argument("--out-dir", default="./lateral_docking/report")
    parser.add_argument("--fps", type=float, default=20.0)
    parser.add_argument("--flip", choices=["both", "none", "v", "h"], default="both",
                        help="pre-processing flip; 'both' = 180 deg, undoing the "
                             "upside-down storage of FLIP=1 archive clips")
    parser.add_argument("--max-frames", type=int, default=700,
                        help="composite length limit, 0 = longest selected video")
    parser.add_argument("--exclude", default="",
                        help="comma-separated video names/numbers to skip, "
                             "e.g. 'raw_data_78.avi' or '78'")
    parser.add_argument("--include", default="",
                        help="comma-separated video names to use, overriding "
                             "even sampling, e.g. 'data3.mp4,data7.mp4'")
    parser.add_argument("--half", choices=["left", "right", "none"], default="none",
                        help="keep one half of a side-by-side stereo input")
    parser.add_argument("--show", action="store_true", help="open a preview window")
    args = parser.parse_args()

    all_paths = list_raw_videos(args.data_dir)
    pool = dedupe(all_paths)
    excl = set()
    for token in filter(None, (t.strip() for t in args.exclude.split(","))):
        excl.add(token.lower())
        excl.add(os.path.splitext(token.lower())[0])
    pool = [p for p in pool
            if os.path.basename(p).lower() not in excl
            and os.path.splitext(os.path.basename(p))[0].lower() not in excl]
    if args.include:
        wanted = {t.strip().lower() for t in args.include.split(",") if t.strip()}
        pool = [p for p in pool
                if os.path.basename(p).lower() in wanted
                or os.path.splitext(os.path.basename(p))[0].lower() in wanted]
    print(f"total videos: {len(all_paths)}, unique content: {len(pool)} "
          f"(excluded: {args.exclude or '-'}, included: {args.include or 'auto'})")
    n_cells = _ROWS * _COLS
    picked = pick_evenly(pool, n_cells)
    print(f"grid {_ROWS}x{_COLS} -> {n_cells} selected (evenly spaced):")
    for p in picked:
        print(f"  selected: {os.path.basename(p)}")

    flip_code = {"both": -1, "v": 0, "h": 1, "none": None}[args.flip]

    def preprocess(frame: np.ndarray) -> np.ndarray:
        if args.half == "left":
            return frame[:, 0:frame.shape[1] // 2]
        if args.half == "right":
            return frame[:, frame.shape[1] // 2:]
        return frame

    cells = [CellPipeline(p, flip_code=flip_code, preprocess=preprocess) for p in picked]
    grid_w, grid_h = _COLS * _CELL_W, _ROWS * (_CELL_H + _BAR_H)
    os.makedirs(args.out_dir, exist_ok=True)
    data_name = os.path.basename(os.path.normpath(args.data_dir))
    out_path = os.path.join(args.out_dir, f"pipeline_grid_demo_{data_name}.mp4")
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"),
                             args.fps, (grid_w, grid_h))
    if not writer.isOpened():
        writer.release()
        out_path = os.path.splitext(out_path)[0] + ".avi"
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"DIVX"),
                                 args.fps, (grid_w, grid_h))
        if not writer.isOpened():
            raise RuntimeError(f"cannot open a video writer for {out_path}")

    frame_i = 0
    t_start = time.perf_counter()
    try:
        while True:
            if args.max_frames and frame_i >= args.max_frames:
                break
            grid = np.zeros((grid_h, grid_w, 3), np.uint8)
            active = 0
            for slot, cell in enumerate(cells):
                row, col = divmod(slot, _COLS)
                y0, x0 = row * (_CELL_H + _BAR_H), col * _CELL_W
                if cell is None:
                    continue
                alive = cell.step()
                if alive:
                    active += 1
                # Ended videos keep their last annotated frame (freeze effect).
                is_ok = cell.status.endswith("OK")
                grid[y0:y0 + _CELL_H + _BAR_H, x0:x0 + _CELL_W] = draw_cell(
                    cell.last_frame, cell.status, is_ok
                )
            writer.write(grid)
            if args.show:
                cv2.imshow("pipeline grid demo", grid)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            frame_i += 1
            if not active:
                break
    finally:
        writer.release()
        for cell in cells:
            cell.cap.release()
        if args.show:
            cv2.destroyAllWindows()

    wall = time.perf_counter() - t_start
    print("-" * 64)
    print(f"composite      : {frame_i} frames @ {args.fps:.0f} fps "
          f"({frame_i / args.fps:.1f} s), {grid_w}x{grid_h}, wall {wall:.0f} s")
    for cell in cells:
        pct = 100.0 * cell.n_valid / cell.read if cell.read else 0.0
        print(f"{cell.name:>18}: frames {cell.read:>4}, pose valid {cell.n_valid:>4} "
              f"({pct:4.1f}%), 4pt {cell.n_mode4}, 5pt {cell.n_mode5}, near {cell.n_near}")
    print(f"demo video     : {out_path}")


if __name__ == "__main__":
    main()
