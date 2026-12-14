# -*- coding: utf-8 -*-
"""Collect and build a combined Simulator + Real Underwater YOLO ROI dataset.

Combines four complementary sources into a single 1-class (``light_group``)
YOLO detection dataset tailored for GPU ROI localization on Jetson Orin NX:

1. **Real underwater positive frames** (``videos/real/data_01..03.mp4``):
   Auto-labeled with ``detect.py`` + ``GroupDetector`` and strictly verified by
   3-point P3P geometric consistency (``GroupSolver.solve_group``), ensuring
   zero false-positive boxes on pool windows, ceiling lights, or water-surface
   reflections. Split by contiguous temporal blocks to avoid train/val leakage.
2. **Real hard-negative frames** (empty underwater frames from ``data_01..03``
   and dark/lab frames from ``data_04..08``):
   Empty label files teaching YOLO to suppress bright cyan pool windows, blue
   ceiling lights, and indoor clutter.
3. **Real-background multi-cluster composites**:
   Physically additive/screen light compositing of dark-background Blender
   multi-cluster LED frames onto real empty pool frames (640x480), teaching
   multi-cluster (2-4 groups) localization directly on real underwater scenes.
4. **Pure Blender simulator multi-cluster datasets**:
   Includes freshly rendered close-range frames (``dataset_sim_close_multi``,
   0.9-2.6 m, 1-4 groups) and mid/far oblique frames
   (``dataset_groups_scalene_combined_45130_v2``, 2.0-5.0 m, 0-130 deg).

Usage:
  python tools/collect_roi_dataset.py --out datasets/dataset_roi_combined
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import os
from pathlib import Path
import random
import shutil
import sys
from typing import List, Sequence, Tuple

import cv2
import numpy as np

_PKG_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PKG_ROOT / "src"))

from detector import GroupDetector, build_default_spot_params  # noqa: E402
from solver import GroupSolver, OBJECT_POINTS  # noqa: E402


def _write_yolo_sample(
    out_dir: Path,
    split: str,
    stem: str,
    image: np.ndarray,
    boxes_xyxy: List[Tuple[float, float, float, float]],
) -> None:
    h, w = image.shape[:2]
    img_path = out_dir / "images" / split / f"{stem}.jpg"
    lbl_path = out_dir / "labels" / split / f"{stem}.txt"
    cv2.imwrite(str(img_path), image, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    lines = []
    for x1, y1, x2, y2 in boxes_xyxy:
        x1 = max(0.0, min(float(x1), float(w)))
        y1 = max(0.0, min(float(y1), float(h)))
        x2 = max(0.0, min(float(x2), float(w)))
        y2 = max(0.0, min(float(y2), float(h)))
        bw, bh = x2 - x1, y2 - y1
        if bw < 6.0 or bh < 6.0:
            continue
        cx = (x1 + x2) * 0.5 / w
        cy = (y1 + y2) * 0.5 / h
        lines.append(f"0 {cx:.6f} {cy:.6f} {bw / w:.6f} {bh / h:.6f}\n")
    lbl_path.write_text("".join(lines), encoding="utf-8")


def _load_yolo_boxes(lbl_path: Path, width: int, height: int) -> List[Tuple[float, float, float, float]]:
    boxes = []
    if not lbl_path.exists():
        return boxes
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cx, cy, bw, bh = map(float, parts[1:5])
        x1 = (cx - bw * 0.5) * width
        y1 = (cy - bh * 0.5) * height
        x2 = (cx + bw * 0.5) * width
        y2 = (cy + bh * 0.5) * height
        boxes.append((x1, y1, x2, y2))
    return boxes


def _apply_camera_sensor_dr(
    image: np.ndarray,
    rng: random.Random,
    np_rng: np.random.Generator,
) -> np.ndarray:
    """Apply lightweight underwater camera sensor domain randomization.

    Simulates real low-cost underwater camera artifacts (radial lens vignetting,
    mild defocus/motion blur, exposure & white-balance drift, sensor ISO noise,
    and H.264/JPEG compression) to narrow the Sim2Real gap without using any
    real video frames.
    """
    img = image.astype(np.float32)
    h, w = img.shape[:2]

    # 1. Mild white-balance / exposure / gamma jitter
    gain_b = rng.uniform(0.86, 1.16)
    gain_g = rng.uniform(0.90, 1.14)
    gain_r = rng.uniform(0.82, 1.16)
    img[:, :, 0] *= gain_b
    img[:, :, 1] *= gain_g
    img[:, :, 2] *= gain_r
    if rng.random() < 0.65:
        gamma = rng.uniform(0.82, 1.22)
        img = np.power(np.clip(img / 255.0, 0.0, 1.0), gamma) * 255.0

    # 2. Mild underwater radial vignetting
    if rng.random() < 0.70:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        nx = (xx - w * 0.5) / max(w * 0.5, 1.0)
        ny = (yy - h * 0.5) / max(h * 0.5, 1.0)
        r2 = nx * nx + ny * ny
        vig = np.clip(1.0 - rng.uniform(0.10, 0.34) * r2, 0.45, 1.0)[..., None]
        img *= vig

    # 3. Mild lens defocus or directional swimming motion blur
    blur_roll = rng.random()
    if blur_roll < 0.35:
        k = rng.choice((3, 5))
        img = cv2.GaussianBlur(img, (k, k), rng.uniform(0.4, 1.1))
    elif blur_roll < 0.55:
        k = rng.choice((3, 5, 7))
        kernel = np.zeros((k, k), dtype=np.float32)
        if rng.random() < 0.5:
            kernel[k // 2, :] = 1.0 / k
        else:
            kernel[:, k // 2] = 1.0 / k
        img = cv2.filter2D(img, -1, kernel)

    # 4. Sensor ISO noise
    if rng.random() < 0.75:
        sigma = rng.uniform(1.5, 5.5)
        img += np_rng.normal(0.0, sigma, size=img.shape).astype(np.float32)

    out = np.clip(img, 0.0, 255.0).astype(np.uint8)

    # 5. Mild JPEG / video codec compression artifacts
    if rng.random() < 0.65:
        q = rng.randint(58, 88)
        ok, buf = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if dec is not None:
                out = dec
    return out


def _erase_leds_smooth(
    frame: np.ndarray,
    pts_to_erase: Sequence[Tuple[float, float]],
    radius_px: float,
) -> np.ndarray:
    """Smoothly replace selected LED(s) with local dark-water surround while
    leaving remaining LEDs and all real floor/dome reflections untouched."""
    out = frame.astype(np.float32)
    h, w = out.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r_inner = max(14.0, float(radius_px))
    r_outer = r_inner * 1.65
    for px, py in pts_to_erase:
        dist = np.hypot(xx - float(px), yy - float(py))
        ring = (dist >= r_outer) & (dist <= r_outer + 18.0)
        if np.any(ring):
            fill_bgr = np.percentile(out[ring], 30, axis=0)
        else:
            fill_bgr = np.array([8.0, 12.0, 4.0], dtype=np.float32)
        # Smooth alpha feather: 1 inside r_inner, smoothly 0 at r_outer
        alpha = np.clip((r_outer - dist) / max(r_outer - r_inner, 1.0), 0.0, 1.0)[..., None]
        out = out * (1.0 - alpha) + fill_bgr[None, None, :] * alpha
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _synthesize_real_reflection_negatives(
    out_dir: Path,
    empty_pool_bgs: List[np.ndarray],
    n_train: int,
    n_val: int,
    rng: random.Random,
    preview_dir: Path | None = None,
) -> dict:
    """Synthesize reflection-rich & partial 1-2 LED hard negatives on real pool frames."""
    stats = {"refl_neg_train": 0, "refl_neg_val": 0}
    if not empty_pool_bgs or (n_train <= 0 and n_val <= 0):
        return stats
    np_rng = np.random.default_rng(rng.randint(0, 10**6))
    bg_cut = max(1, int(round(len(empty_pool_bgs) * 0.85)))
    train_bgs = empty_pool_bgs[:bg_cut]
    val_bgs = empty_pool_bgs[bg_cut:] or empty_pool_bgs[-5:]

    preview_tiles: List[np.ndarray] = []
    for split, count, bgs in (("train", n_train, train_bgs), ("val", n_val, val_bgs)):
        for k in range(count):
            bg = rng.choice(bgs).astype(np.float32)
            h, w = bg.shape[:2]
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            roll = rng.random()

            if roll < 0.48:
                # Pattern 1: 1 or 2 bright close-range LEDs + strong green dome/floor glare
                kind = "1-2LED+glare"
                n_leds = rng.choice((1, 2))
                for _ in range(n_leds):
                    # Bias toward lower half & side borders like real docking exit frames
                    if rng.random() < 0.65:
                        lx = rng.uniform(0.05 * w, 0.95 * w)
                        ly = rng.uniform(0.45 * h, 0.96 * h)
                    else:
                        lx = rng.uniform(0.05 * w, 0.95 * w)
                        ly = rng.uniform(0.15 * h, 0.85 * h)
                    sigma = rng.uniform(5.0, 13.0)
                    halo_s = sigma * rng.uniform(2.8, 5.2)
                    peak = rng.uniform(340.0, 620.0)
                    r2 = (xx - lx) ** 2 + (yy - ly) ** 2
                    core = peak * np.exp(-0.5 * r2 / (sigma * sigma))
                    halo = (peak * rng.uniform(0.18, 0.42)) * np.exp(-0.5 * r2 / (halo_s * halo_s))
                    bg[:, :, 1] += core * 1.15 + halo
                    bg[:, :, 0] += core * rng.uniform(0.55, 0.85) + halo * 0.25
                    bg[:, :, 2] += core * rng.uniform(0.50, 0.80) + halo * 0.08

                # Add wide green dome / edge lens glare (like bottom/right corners of real camera)
                n_glare = rng.randint(1, 3)
                for _ in range(n_glare):
                    gx = rng.choice((rng.uniform(0.0, 0.25 * w), rng.uniform(0.75 * w, float(w)), rng.uniform(0.2 * w, 0.8 * w)))
                    gy = rng.uniform(0.60 * h, 1.05 * h)
                    sx = rng.uniform(45.0, 140.0)
                    sy = rng.uniform(45.0, 130.0)
                    amp = rng.uniform(35.0, 115.0)
                    glow = amp * np.exp(-0.5 * (((xx - gx) / sx) ** 2 + ((yy - gy) / sy) ** 2))
                    bg[:, :, 1] += glow
                    bg[:, :, 0] += glow * rng.uniform(0.15, 0.35)
                    bg[:, :, 2] += glow * rng.uniform(0.03, 0.12)
            elif roll < 0.80:
                # Pattern 2: Diffuse green pool-floor / wall reflections & blurry bokeh
                kind = "floor_glare"
                n_blobs = rng.randint(2, 5)
                for _ in range(n_blobs):
                    gx = rng.uniform(0.05 * w, 0.95 * w)
                    gy = rng.uniform(0.45 * h, 0.98 * h)
                    sx = rng.uniform(18.0, 95.0)
                    sy = rng.uniform(22.0, 110.0)
                    amp = rng.uniform(30.0, 135.0)
                    glow = amp * np.exp(-0.5 * (((xx - gx) / sx) ** 2 + ((yy - gy) / sy) ** 2))
                    bg[:, :, 1] += glow
                    bg[:, :, 0] += glow * rng.uniform(0.18, 0.42)
                    bg[:, :, 2] += glow * rng.uniform(0.04, 0.15)
            else:
                # Pattern 3: Faint stray wall/window green-cyan reflection specks
                kind = "wall_specks"
                n_sp = rng.randint(1, 3)
                for _ in range(n_sp):
                    sx_p = rng.uniform(0.03 * w, 0.97 * w)
                    sy_p = rng.uniform(0.10 * h, 0.92 * h)
                    sig = rng.uniform(1.6, 4.5)
                    amp = rng.uniform(55.0, 165.0)
                    r2 = (xx - sx_p) ** 2 + (yy - sy_p) ** 2
                    sp = amp * np.exp(-0.5 * r2 / (sig * sig))
                    bg[:, :, 1] += sp
                    bg[:, :, 0] += sp * rng.uniform(0.35, 0.85)
                    bg[:, :, 2] += sp * rng.uniform(0.10, 0.35)

            bg += np_rng.normal(0.0, rng.uniform(0.5, 2.0), size=bg.shape).astype(np.float32)
            out_img = np.clip(bg, 0.0, 255.0).astype(np.uint8)
            _write_yolo_sample(out_dir, split, f"refl_neg_{k:04d}", out_img, [])
            stats[f"refl_neg_{split}"] += 1
            if preview_dir is not None and split == "train" and len(preview_tiles) < 8:
                vis = out_img.copy()
                cv2.putText(vis, f"NEG:{kind}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 140, 255), 2)
                preview_tiles.append(cv2.resize(vis, (320, 240)))

    if preview_dir is not None and len(preview_tiles) >= 4:
        n_rows = len(preview_tiles) // 4
        grid = np.vstack([np.hstack(preview_tiles[r * 4:(r + 1) * 4]) for r in range(n_rows)])
        cv2.imwrite(str(preview_dir / "dataset_reflection_neg_preview.png"), grid)
    return stats


def _collect_real_videos(
    out_dir: Path,
    real_dir: Path,
    config_yaml: Path,
    pad_min: float,
    pad_max: float,
    val_ratio: float,
    rng: random.Random,
    preview_dir: Path | None = None,
) -> Tuple[List[np.ndarray], dict]:
    """Extract P3P-verified real positive frames + rich reflection hard-negative frames."""
    det_std = GroupDetector(roi_enabled=False, remove_mirror=True)
    det_loose = GroupDetector(
        roi_enabled=False,
        remove_mirror=True,
        spot_params=replace(build_default_spot_params(), min_green_share=0.55),
    )
    solver = GroupSolver(
        config_path=str(config_yaml),
        dist_range=(0.25, 8.0),
        jump_guard_m=8.0,
        rotation_jump_guard_deg=180.0,
    )

    stats = {
        "real_pos_train": 0, "real_pos_val": 0,
        "real_closeaug_train": 0,
        "real_neg_train": 0, "real_neg_val": 0,
        "real_exitneg_train": 0, "real_exitneg_val": 0,
        "real_maskneg_train": 0,
    }
    np_rng = np.random.default_rng(rng.randint(0, 10**6))
    empty_pool_bgs: List[np.ndarray] = []
    preview_tiles: List[np.ndarray] = []
    hardneg_preview_tiles: List[np.ndarray] = []

    # 1. Underwater recordings (data_01..data_03): positives + exit-glare/masked/empty hard negatives
    for vid_name in ("data_01.mp4", "data_02.mp4", "data_03.mp4"):
        vpath = real_dir / vid_name
        if not vpath.exists():
            continue
        cap = cv2.VideoCapture(str(vpath))
        positives = []       # (frame_idx, frame, boxes, pts_list)
        empties = []         # (frame_idx, frame)
        nonpos_spotted = []  # (frame_idx, frame, n_spots)
        last_pos_fi = -999
        last_pos_dist = None
        fi = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            det_std.detect(frame)
            n_std_spots = len(det_std.spots)
            groups = det_std.get_detections()
            used_loose = False
            if not groups:
                det_loose.detect(frame)
                groups = det_loose.get_detections()
                used_loose = bool(groups)

            valid_boxes = []
            valid_dists = []
            valid_pts = []
            for g in groups:
                solver.reset()
                res = solver.solve_group(0, frame, g["bbox"], cents=g["cents"])
                if not res["valid"]:
                    continue
                pts = np.asarray(g["cents"], dtype=np.float64)
                # Guard 0: keep ultra-close std markers near edges (>= 2 px), require
                # stricter >= 10 px margin for loose fallback (blocks right-edge dome glare),
                # and reject degenerate top-window wedges with 2 points along y < 18 px.
                edge_margin = 10.0 if used_loose else 2.0
                if (
                    pts[:, 0].min() < edge_margin or pts[:, 0].max() > (w - edge_margin)
                    or pts[:, 1].min() < edge_margin or pts[:, 1].max() > (h - edge_margin)
                ):
                    continue
                if used_loose and last_pos_dist is not None and last_pos_dist < 1.5 and (fi - last_pos_fi) > 12:
                    continue
                ys_sorted = np.sort(pts[:, 1])
                if ys_sorted[1] < 18.0 and (ys_sorted[2] - ys_sorted[1]) > 140.0:
                    continue
                box_pad = rng.uniform(min(pad_min, pad_max), max(pad_min, pad_max))
                x1 = max(0.0, float(pts[:, 0].min()) - box_pad)
                y1 = max(0.0, float(pts[:, 1].min()) - box_pad)
                x2 = min(float(w), float(pts[:, 0].max()) + box_pad)
                y2 = min(float(h), float(pts[:, 1].max()) + box_pad)
                bw, bh = x2 - x1, y2 - y1
                cy = 0.5 * (y1 + y2)
                # Guard 1: reject tall/thin cross-waterline mirror+real mixes
                if bw <= 0 or bh <= 0 or max(bw / bh, bh / bw) > 2.1:
                    continue
                # Guard 2: reject standalone top water-surface reflections
                # (in data_01..03, mirror reflections sit at cy < 105 with small height)
                if cy < 105.0 and bh < 140.0:
                    continue
                # Guard 3: reject spurious far ghost triangles in real 0.5-5.6m pool footage
                dist_m = float(res["dist_m"]) if res["dist_m"] is not None else None
                if dist_m is not None and dist_m > 6.2:
                    continue
                # Guard 4: temporal distance continuity against recent accepted frame
                if (
                    dist_m is not None
                    and last_pos_dist is not None
                    and (fi - last_pos_fi) <= 15
                    and abs(dist_m - last_pos_dist) > 0.85
                ):
                    continue
                valid_boxes.append((x1, y1, x2, y2))
                valid_pts.append(pts.copy())
                if dist_m is not None:
                    valid_dists.append(dist_m)

            if valid_boxes:
                positives.append((fi, frame.copy(), valid_boxes, valid_pts))
                if valid_dists:
                    last_pos_fi = fi
                    last_pos_dist = valid_dists[0]
            elif n_std_spots == 0:
                if fi % 2 == 0:
                    empties.append((fi, frame.copy()))
            else:
                nonpos_spotted.append((fi, frame.copy(), n_std_spots))
            fi += 1
        cap.release()

        # Stratified contiguous mini-block split (8-frame blocks across ALL distances)
        # so train covers far, mid, AND ultra-close (0.37-0.85m) docking frames!
        block_size = 8
        n_blocks = max(1, (len(positives) + block_size - 1) // block_size)
        train_pos_for_mask = []
        close_train_samples = []
        for idx, (fidx, frame, boxes, pts_list) in enumerate(positives):
            block_id = idx // block_size
            # Put ~1/7 contiguous blocks into val across the whole trajectory,
            # always keeping the final ultra-close docking block in train.
            is_val = (block_id % 7 == 5) and (block_id < n_blocks - 1)
            split = "val" if is_val else "train"
            stem = f"real_{vpath.stem}_f{fidx:04d}"
            _write_yolo_sample(out_dir, split, stem, frame, boxes)
            stats[f"real_pos_{split}"] += 1
            if split == "train" and pts_list:
                x1, y1, x2, y2 = boxes[0]
                bh = y2 - y1
                train_pos_for_mask.append((fidx, frame, pts_list[0], bh))
                if bh >= 165.0:
                    close_train_samples.append((fidx, frame, boxes))
            if preview_dir is not None and len(preview_tiles) < 12 and idx % max(1, len(positives) // 4) == 0:
                vis = frame.copy()
                for x1, y1, x2, y2 in boxes:
                    cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                cv2.putText(vis, f"{vpath.stem} f={fidx} ({split})", (6, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                preview_tiles.append(cv2.resize(vis, (320, 240)))

        # Upsample ultra-close real docking frames (bh >= 165px) with mild sensor jitter
        # so full-frame close docking targets have strong representation in train
        for fidx, frame, boxes in close_train_samples:
            for rep in range(2):
                aug = _apply_camera_sensor_dr(frame, rng, np_rng)
                stem = f"real_closeaug_{vpath.stem}_f{fidx:04d}_r{rep}"
                _write_yolo_sample(out_dir, "train", stem, aug, boxes)
                stats["real_closeaug_train"] += 1

        # A. Verified post-exit partial-LED (1-2 spots) + intense green glare hard negatives
        # Now that last_pos_fi reaches the true last 3-LED frame (0.37-0.55m),
        # +6 frames cleanly isolates exiting 1-2 LED + dome glare frames.
        exit_cut_fi = last_pos_fi + 6
        exit_glare = [(fidx, frm) for (fidx, frm, _ns) in nonpos_spotted if fidx >= exit_cut_fi]
        if exit_glare:
            eg_cut = max(1, int(round(len(exit_glare) * (1.0 - val_ratio))))
            for idx, (fidx, frame) in enumerate(exit_glare):
                split = "train" if idx < eg_cut else "val"
                stem = f"real_exitneg_{vpath.stem}_f{fidx:04d}"
                _write_yolo_sample(out_dir, split, stem, frame, [])
                stats[f"real_exitneg_{split}"] += 1
                if preview_dir is not None and len(hardneg_preview_tiles) < 8 and idx % max(1, len(exit_glare) // 2) == 0:
                    vis = frame.copy()
                    cv2.putText(vis, f"EXITNEG {vpath.stem} f={fidx}", (6, 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 80, 255), 2)
                    hardneg_preview_tiles.append(cv2.resize(vis, (320, 240)))

        # B. Real masked-LED reflection hard negatives (train-only: erase 1 or 2 LEDs,
        # preserving real green floor reflections, dome glare, and remaining 1-2 LEDs!)
        close_candidates = [item for item in train_pos_for_mask if item[3] >= 75.0]
        other_candidates = [item for item in train_pos_for_mask if item[3] < 75.0]
        rng.shuffle(close_candidates)
        rng.shuffle(other_candidates)
        chosen_mask = close_candidates[:28] + other_candidates[:12]
        for fidx, frame, pts3, bh in chosen_mask:
            # Sort by y so index 0 is top LED (most often leaves frame first in real docking)
            order = np.argsort(pts3[:, 1])
            pts_sorted = [tuple(pts3[i]) for i in order]
            if rng.random() < 0.55:
                # Erase top LED -> leaves 2 bottom LEDs + real green pool-floor reflection below
                to_erase = [pts_sorted[0]]
                tag = "mask1(top)"
            else:
                # Erase top + 1 bottom LED -> leaves 1 single bright LED + real green dome/floor glare
                to_erase = [pts_sorted[0], pts_sorted[rng.choice((1, 2))]]
                tag = "mask2(1left)"
            rad = max(16.0, min(42.0, 0.22 * bh))
            masked_img = _erase_leds_smooth(frame, to_erase, radius_px=rad)
            stem = f"real_maskneg_{vpath.stem}_f{fidx:04d}"
            _write_yolo_sample(out_dir, "train", stem, masked_img, [])
            stats["real_maskneg_train"] += 1
            if preview_dir is not None and len(hardneg_preview_tiles) < 8:
                vis = masked_img.copy()
                cv2.putText(vis, f"MASKNEG {vpath.stem} f={fidx} {tag}", (6, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 180, 255), 2)
                hardneg_preview_tiles.append(cv2.resize(vis, (320, 240)))

        # C. Keep empty pool frames as hard negatives and as composite backgrounds
        rng.shuffle(empties)
        chosen_empties = empties[:130]
        e_cut = max(1, int(round(len(chosen_empties) * (1.0 - val_ratio))))
        for idx, (fidx, frame) in enumerate(chosen_empties):
            split = "train" if idx < e_cut else "val"
            stem = f"real_neg_{vpath.stem}_f{fidx:04d}"
            _write_yolo_sample(out_dir, split, stem, frame, [])
            stats[f"real_neg_{split}"] += 1
            empty_pool_bgs.append(frame)

    # 2. Out-of-water / dark / lab recordings (data_04..data_08): hard negatives
    for vid_name in ("data_04.mp4", "data_05.mp4", "data_06.mp4", "data_07.mp4", "data_08.mp4"):
        vpath = real_dir / vid_name
        if not vpath.exists():
            continue
        cap = cv2.VideoCapture(str(vpath))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        sample_indices = np.linspace(10, max(10, total - 10), num=16, dtype=int).tolist()
        for idx, fidx in enumerate(sample_indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fidx))
            ok, frame = cap.read()
            if not ok:
                continue
            split = "val" if idx >= 14 else "train"
            stem = f"real_labneg_{vpath.stem}_f{fidx:04d}"
            _write_yolo_sample(out_dir, split, stem, frame, [])
            stats[f"real_neg_{split}"] += 1
        cap.release()

    if preview_dir is not None and len(preview_tiles) >= 4:
        n_rows = len(preview_tiles) // 4
        grid = np.vstack([np.hstack(preview_tiles[r * 4:(r + 1) * 4]) for r in range(n_rows)])
        cv2.imwrite(str(preview_dir / "dataset_real_labels_preview.png"), grid)
    if preview_dir is not None and len(hardneg_preview_tiles) >= 4:
        n_rows = len(hardneg_preview_tiles) // 4
        grid = np.vstack([np.hstack(hardneg_preview_tiles[r * 4:(r + 1) * 4]) for r in range(n_rows)])
        cv2.imwrite(str(preview_dir / "dataset_real_hardneg_preview.png"), grid)

    return empty_pool_bgs, stats


def _copy_sim_dataset(
    src_dir: Path,
    out_dir: Path,
    prefix: str,
    max_train: int,
    max_val: int,
    rng: random.Random,
) -> Tuple[List[Tuple[Path, Path]], dict]:
    """Copy a simulator YOLO dataset into the combined directory."""
    stats = {"train": 0, "val": 0}
    sim_pairs: List[Tuple[Path, Path]] = []
    if not src_dir.exists():
        return sim_pairs, stats

    for split, cap_n in (("train", max_train), ("val", max_val)):
        img_dir = src_dir / "images" / split
        lbl_dir = src_dir / "labels" / split
        if not img_dir.exists():
            continue
        imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
        if cap_n > 0 and len(imgs) > cap_n:
            imgs = rng.sample(imgs, cap_n)
        for img_p in imgs:
            lbl_p = lbl_dir / f"{img_p.stem}.txt"
            if not lbl_p.exists():
                continue
            dst_img = out_dir / "images" / split / f"{prefix}_{img_p.name}"
            dst_lbl = out_dir / "labels" / split / f"{prefix}_{img_p.stem}.txt"
            shutil.copy2(img_p, dst_img)
            shutil.copy2(lbl_p, dst_lbl)
            stats[split] += 1
            sim_pairs.append((img_p, lbl_p))
    return sim_pairs, stats


def _synthesize_real_bg_composites(
    out_dir: Path,
    empty_pool_bgs: List[np.ndarray],
    sim_pairs: List[Tuple[Path, Path]],
    n_train: int,
    n_val: int,
    rng: random.Random,
    preview_dir: Path | None = None,
) -> dict:
    """Physically additive light compositing of multi-cluster sim frames onto real pool frames."""
    stats = {"comp_train": 0, "comp_val": 0}
    if not empty_pool_bgs or not sim_pairs:
        return stats

    bg_split_idx = max(1, int(round(len(empty_pool_bgs) * 0.85)))
    train_bgs = empty_pool_bgs[:bg_split_idx]
    val_bgs = empty_pool_bgs[bg_split_idx:] or empty_pool_bgs[-5:]

    preview_tiles: List[np.ndarray] = []
    for split, count, bgs in (("train", n_train, train_bgs), ("val", n_val, val_bgs)):
        for k in range(count):
            bg = rng.choice(bgs).copy()
            sim_img_p, sim_lbl_p = rng.choice(sim_pairs)
            sim_img = cv2.imread(str(sim_img_p))
            if sim_img is None:
                continue
            sh, sw = sim_img.shape[:2]
            sim_boxes = _load_yolo_boxes(sim_lbl_p, sw, sh)
            if not sim_boxes:
                continue

            bh, bw = bg.shape[:2]
            # Extract ONLY the green LED emitters + soft halos (eliminate
            # Blender's faint upper water-volume rectangle completely!)
            sim_f = sim_img.astype(np.float32)
            bg_est = np.percentile(sim_f, 90, axis=(0, 1), keepdims=True)
            fg = np.clip(sim_f - bg_est, 0.0, 255.0)
            # Soft feather mask focused on LED halos so edges fade cleanly to 0
            led_mask = ((fg[:, :, 1] > 10.0) | (fg.max(axis=2) > 25.0)).astype(np.float32)
            led_mask = cv2.GaussianBlur(led_mask, (15, 15), 0.0)[..., None]
            fg = fg * np.clip(led_mask * 2.0, 0.0, 1.0)

            # Resize simulator overlay to match real 640x480 width/height cleanly
            scale = rng.uniform(0.65, 1.05)
            new_w = max(64, int(round(bw * scale)))
            new_h = max(64, int(round(bh * scale)))
            fg_res = cv2.resize(fg, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            sx_r = new_w / float(sw)
            sy_r = new_h / float(sh)

            # Random offset keeping ALL composited boxes cleanly inside frame
            # (prevents unlabelled clipped LED remnants on the real background)
            chosen_offset = None
            out_boxes = []
            for _ in range(8):
                cand_ox = rng.randint(0, max(0, bw - new_w)) if new_w <= bw else -rng.randint(0, new_w - bw)
                cand_oy = rng.randint(0, max(0, bh - new_h)) if new_h <= bh else -rng.randint(0, new_h - bh)
                cand_boxes = []
                all_clean = True
                for x1, y1, x2, y2 in sim_boxes:
                    nx1 = x1 * sx_r + cand_ox
                    ny1 = y1 * sy_r + cand_oy
                    nx2 = x2 * sx_r + cand_ox
                    ny2 = y2 * sy_r + cand_oy
                    ix1, iy1 = max(0.0, nx1), max(0.0, ny1)
                    ix2, iy2 = min(float(bw), nx2), min(float(bh), ny2)
                    orig_a = max(1.0, (nx2 - nx1) * (ny2 - ny1))
                    kept_a = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                    if kept_a / orig_a < 0.92:
                        all_clean = False
                        break
                    cand_boxes.append((ix1, iy1, ix2, iy2))
                if all_clean and cand_boxes:
                    chosen_offset = (cand_ox, cand_oy)
                    out_boxes = cand_boxes
                    break

            if chosen_offset is None or not out_boxes:
                continue
            ox, oy = chosen_offset

            # Compute overlapping slice between fg_res and bg
            dst_x1 = max(0, ox)
            dst_y1 = max(0, oy)
            dst_x2 = min(bw, ox + new_w)
            dst_y2 = min(bh, oy + new_h)
            src_x1 = dst_x1 - ox
            src_y1 = dst_y1 - oy
            src_x2 = src_x1 + (dst_x2 - dst_x1)
            src_y2 = src_y1 + (dst_y2 - dst_y1)

            gain = rng.uniform(0.85, 1.35)
            bg_f = bg.astype(np.float32)
            # Screen/additive hybrid preserves bright white LED cores without clipping pool bg harshly
            add_patch = fg_res[src_y1:src_y2, src_x1:src_x2] * gain
            roi_bg = bg_f[dst_y1:dst_y2, dst_x1:dst_x2]
            bg_f[dst_y1:dst_y2, dst_x1:dst_x2] = np.clip(roi_bg + add_patch, 0.0, 255.0)
            comp = bg_f.astype(np.uint8)
            stem = f"comp_realbg_{k:04d}"
            _write_yolo_sample(out_dir, split, stem, comp, out_boxes)
            stats[f"comp_{split}"] += 1
            if preview_dir is not None and len(preview_tiles) < 8 and split == "train":
                vis = comp.copy()
                for x1, y1, x2, y2 in out_boxes:
                    cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                cv2.putText(vis, f"comp #{k} g={len(out_boxes)}", (6, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                preview_tiles.append(cv2.resize(vis, (320, 240)))

    if preview_dir is not None and len(preview_tiles) >= 4:
        n_rows = len(preview_tiles) // 4
        grid = np.vstack([np.hstack(preview_tiles[r * 4:(r + 1) * 4]) for r in range(n_rows)])
        cv2.imwrite(str(preview_dir / "dataset_composite_preview.png"), grid)
    return stats


def _synthesize_crisp_led_clusters(
    out_dir: Path,
    n_train: int,
    n_val: int,
    rng: random.Random,
    pad_min: float = 5.0,
    pad_max: float = 10.0,
) -> dict:
    """Synthesize low-bloom / crisp 3-LED multi-cluster frames across 1.0-5.5 m.

    Bridges low-exposure real cameras, distant 3-5 m views, and crisp synthetic
    LED frames without wide bloom halos.
    """
    stats = {"crisp_train": 0, "crisp_val": 0}
    np_rng = np.random.default_rng(rng.randint(0, 10**6))
    for split, count in (("train", n_train), ("val", n_val)):
        for k in range(count):
            w, h = (640, 480) if (k % 2 == 0) else (640, 640)
            fx = fy = rng.uniform(430.0, 520.0)
            K = np.array([[fx, 0.0, w * 0.5], [0.0, fy, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
            # Mix pure-dark low-exposure backgrounds (35%) and underwater teal-black gradients
            if rng.random() < 0.35:
                img = np.zeros((h, w, 3), dtype=np.float32)
                if rng.random() < 0.5:
                    img += np_rng.uniform(0.0, 4.0, size=(h, w, 3)).astype(np.float32)
            else:
                bg_b = rng.uniform(4.0, 26.0)
                bg_g = rng.uniform(8.0, 34.0)
                bg_r = rng.uniform(2.0, 14.0)
                grad = np.linspace(1.15, 0.45, h, dtype=np.float32)[:, None, None]
                img = np.empty((h, w, 3), dtype=np.float32)
                img[:, :, 0] = bg_b * grad[:, :, 0]
                img[:, :, 1] = bg_g * grad[:, :, 0]
                img[:, :, 2] = bg_r * grad[:, :, 0]
                img += np_rng.normal(0.0, rng.uniform(0.5, 2.2), size=(h, w, 3)).astype(np.float32)

            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            n_groups = rng.randint(1, 4)
            boxes: List[Tuple[float, float, float, float]] = []
            placed_centers: List[Tuple[float, float]] = []

            for _ in range(n_groups * 4):
                if len(boxes) >= n_groups:
                    break
                z = rng.uniform(0.95, 5.4)
                x_lim = min(1.8, 0.50 * z)
                y_lim = min(1.1, 0.36 * z)
                tx = rng.uniform(-x_lim, x_lim)
                ty = rng.uniform(-y_lim, y_lim)
                # Mix upright (rx~pi, real/sim frontal) and arbitrary 3D orientations
                if rng.random() < 0.55:
                    rx = np.pi + np.deg2rad(rng.uniform(-25.0, 25.0))
                    ry = np.deg2rad(rng.uniform(-35.0, 35.0))
                    rz = np.deg2rad(rng.uniform(-25.0, 25.0))
                else:
                    rx = np.pi + np.deg2rad(rng.uniform(-45.0, 45.0))
                    ry = np.deg2rad(rng.uniform(-45.0, 45.0))
                    rz = np.deg2rad(rng.uniform(-180.0, 180.0))
                pts, _ = cv2.projectPoints(
                    OBJECT_POINTS,
                    np.array([[rx], [ry], [rz]], dtype=np.float64),
                    np.array([[tx], [ty], [z]], dtype=np.float64),
                    K,
                    np.zeros((5, 1), dtype=np.float64),
                )
                pts = pts.reshape(3, 2)
                margin = 14.0
                if (
                    pts[:, 0].min() < margin or pts[:, 0].max() > w - margin
                    or pts[:, 1].min() < margin or pts[:, 1].max() > h - margin
                ):
                    continue
                box_pad = rng.uniform(min(pad_min, pad_max), max(pad_min, pad_max))
                x1 = max(0.0, float(pts[:, 0].min()) - box_pad)
                y1 = max(0.0, float(pts[:, 1].min()) - box_pad)
                x2 = min(float(w), float(pts[:, 0].max()) + box_pad)
                y2 = min(float(h), float(pts[:, 1].max()) + box_pad)
                cx_g, cy_g = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                min_sep = max(55.0, 0.85 * max(x2 - x1, y2 - y1))
                if any(np.hypot(cx_g - px, cy_g - py) < min_sep for px, py in placed_centers):
                    continue

                sigma = rng.uniform(1.8, 3.8) * max(0.65, min(1.5, 3.0 / z))
                # Mix bright white-core LEDs (~55%) and dim unsaturated off-axis
                # pure-green flashlight LEDs (~45%, similar to oblique/distant markers)
                dim_off_axis = rng.random() < 0.45
                if dim_off_axis:
                    peak = rng.uniform(175.0, 255.0)
                    b_ratio = rng.uniform(0.32, 0.62)
                    r_ratio = rng.uniform(0.18, 0.40)
                    halo_gain = rng.uniform(0.0, 0.16)
                    core_g_gain = 1.0
                else:
                    peak = rng.uniform(260.0, 520.0)
                    b_ratio = rng.uniform(0.35, 0.68)
                    r_ratio = rng.uniform(0.28, 0.58)
                    halo_gain = 0.0 if rng.random() < 0.35 else rng.uniform(0.05, 0.30)
                    core_g_gain = 1.15
                halo_sigma = sigma * rng.uniform(2.5, 4.5)
                for px, py in pts:
                    r2 = (xx - float(px)) ** 2 + (yy - float(py)) ** 2
                    core = peak * np.exp(-0.5 * r2 / (sigma * sigma))
                    img[:, :, 1] += core * core_g_gain
                    img[:, :, 0] += core * b_ratio
                    img[:, :, 2] += core * r_ratio
                    if halo_gain > 0.02:
                        halo = (peak * halo_gain) * np.exp(-0.5 * r2 / (halo_sigma * halo_sigma))
                        img[:, :, 1] += halo
                        img[:, :, 0] += halo * 0.35

                placed_centers.append((cx_g, cy_g))
                boxes.append((x1, y1, x2, y2))

            if not boxes:
                continue
            out_img = np.clip(img, 0.0, 255.0).astype(np.uint8)
            _write_yolo_sample(out_dir, split, f"syn_crisp_{k:04d}", out_img, boxes)
            stats[f"crisp_{split}"] += 1
    return stats


def _augment_sim_sensor_dr(
    out_dir: Path,
    train_pairs: List[Tuple[Path, Path]],
    n_copies: int,
    rng: random.Random,
    preview_dir: Path | None = None,
) -> int:
    """Create sensor-randomized copies of pure-simulator training samples."""
    if not train_pairs or n_copies <= 0:
        return 0
    np_rng = np.random.default_rng(rng.randint(0, 10**6))
    written = 0
    preview_tiles: List[np.ndarray] = []
    for k in range(n_copies):
        img_p, lbl_p = rng.choice(train_pairs)
        img = cv2.imread(str(img_p))
        if img is None or not lbl_p.exists():
            continue
        aug = _apply_camera_sensor_dr(img, rng, np_rng)
        stem = f"simdr_aug_{k:04d}"
        cv2.imwrite(str(out_dir / "images" / "train" / f"{stem}.jpg"), aug, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        shutil.copy2(lbl_p, out_dir / "labels" / "train" / f"{stem}.txt")
        written += 1
        if preview_dir is not None and len(preview_tiles) < 8:
            h, w = aug.shape[:2]
            vis = aug.copy()
            for x1, y1, x2, y2 in _load_yolo_boxes(lbl_p, w, h):
                cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.putText(vis, f"simDR #{k}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            preview_tiles.append(cv2.resize(vis, (320, 240)))
    if preview_dir is not None and len(preview_tiles) >= 4:
        n_rows = len(preview_tiles) // 4
        grid = np.vstack([np.hstack(preview_tiles[r * 4:(r + 1) * 4]) for r in range(n_rows)])
        cv2.imwrite(str(preview_dir / "dataset_sim_tight_preview.png"), grid)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Build tight-box (5-10px) simulator / Sim2Real YOLO ROI dataset.")
    parser.add_argument("--mode", choices=["sim_only", "sim2real"], default="sim2real",
                        help="sim_only=纯仿真域随机化训练集; sim2real=仿真+真机自适应联合训练集")
    parser.add_argument("--out", type=str, default=str(_PKG_ROOT / "datasets" / "dataset_roi_combined"))
    parser.add_argument("--sim-tight-root", type=str, default=str(_PKG_ROOT / "datasets" / "dataset_sim_tight_dr_raw"),
                        help="新版 5-10px 紧致框域随机化仿真数据根目录 (含 close/far/oblique 子目录)")
    parser.add_argument("--sim-main", type=str, default=str(_PKG_ROOT / "datasets" / "dataset_groups_scalene_combined_45130_v2"))
    parser.add_argument("--sim-close", type=str, default=str(_PKG_ROOT / "datasets" / "dataset_sim_close_multi"))
    parser.add_argument("--sim-flashlight", type=str, default=str(_PKG_ROOT / "datasets" / "dataset_sim_flashlight_multi"))
    parser.add_argument("--real-dir", type=str, default=str(_PKG_ROOT / "videos" / "real"))
    parser.add_argument("--config-yaml", type=str, default=str(_PKG_ROOT / "config" / "camera_parameters.yaml"))
    parser.add_argument("--pad-min", type=float, default=5.0, help="三点外接框外扩像素下限 (默认 5 px)")
    parser.add_argument("--pad-max", type=float, default=10.0, help="三点外接框外扩像素上限 (默认 10 px)")
    parser.add_argument("--max-sim-main", type=int, default=450)
    parser.add_argument("--sim-dr-copies", type=int, default=420,
                        help="对紧致仿真训练集施加相机传感器域随机化的额外副本数")
    parser.add_argument("--comp-train", type=int, default=360)
    parser.add_argument("--comp-val", type=int, default=50)
    parser.add_argument("--crisp-train", type=int, default=180)
    parser.add_argument("--crisp-val", type=int, default=24)
    parser.add_argument("--refl-neg-train", type=int, default=240,
                        help="基于真实空水池背景合成的强反光/残灯负样本训练集数量")
    parser.add_argument("--refl-neg-val", type=int, default=36,
                        help="基于真实空水池背景合成的强反光/残灯负样本验证集数量")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preview-dir", type=str, default="")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.out)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for split in ("train", "val"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    preview_dir = Path(args.preview_dir) if args.preview_dir else None
    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copy tight-box (5-10px) domain-randomized simulator subsets
    print(f"[1/4] Copying tight-box (5-10px) domain-randomized simulator sets (mode={args.mode})...", flush=True)
    tight_root = Path(args.sim_tight_root)
    tight_train_pairs: List[Tuple[Path, Path]] = []
    if tight_root.exists():
        subdirs = [d for d in sorted(tight_root.iterdir()) if d.is_dir() and (d / "images").exists()]
        if not subdirs and (tight_root / "images").exists():
            subdirs = [tight_root]
        for sd in subdirs:
            pairs, st = _copy_sim_dataset(sd, out_dir, f"simdr_{sd.name}", max_train=0, max_val=0, rng=rng)
            print(f"  simdr_{sd.name}: {st}", flush=True)
            for ip, lp in pairs:
                if ip.parent.name == "train":
                    tight_train_pairs.append((ip, lp))

    # Clean dark-background tight-box simulator sets (pad=8px in blender_dataset_gen)
    sim_pairs_main, s_main = _copy_sim_dataset(
        Path(args.sim_main), out_dir, "sim45130",
        max_train=args.max_sim_main, max_val=90, rng=rng,
    )
    sim_pairs_close, s_close = _copy_sim_dataset(
        Path(args.sim_close), out_dir, "simclose",
        max_train=0, max_val=0, rng=rng,
    )
    sim_pairs_flash, s_flash = _copy_sim_dataset(
        Path(args.sim_flashlight), out_dir, "simflash",
        max_train=0, max_val=0, rng=rng,
    )
    print(f"  clean sim -> sim45130={s_main} simclose={s_close} simflash={s_flash}", flush=True)

    # 2. Pure-simulator camera sensor domain randomization + crisp multi-cluster
    print("[2/4] Generating camera-sensor DR copies & tight-box crisp multi-cluster frames...", flush=True)
    n_dr = _augment_sim_sensor_dr(
        out_dir, tight_train_pairs, n_copies=args.sim_dr_copies, rng=rng, preview_dir=preview_dir,
    )
    crisp_stats = _synthesize_crisp_led_clusters(
        out_dir, n_train=args.crisp_train, n_val=args.crisp_val, rng=rng,
        pad_min=args.pad_min, pad_max=args.pad_max,
    )
    print(f"  sensor_dr_train={n_dr} crisp={crisp_stats}", flush=True)

    # 3. Real-world Sim2Real data (skipped in sim_only mode!)
    if args.mode == "sim2real":
        print("[3/4] Collecting tight-box (5-10px) real underwater positives, negatives & composites...", flush=True)
        empty_bgs, real_stats = _collect_real_videos(
            out_dir, Path(args.real_dir), Path(args.config_yaml),
            pad_min=args.pad_min, pad_max=args.pad_max, val_ratio=0.15, rng=rng, preview_dir=preview_dir,
        )
        print("  real stats:", real_stats, f"empty_pool_bgs={len(empty_bgs)}", flush=True)
        all_clean_sim = sim_pairs_main + sim_pairs_close * 3 + sim_pairs_flash * 3
        comp_stats = _synthesize_real_bg_composites(
            out_dir, empty_bgs, all_clean_sim,
            n_train=args.comp_train, n_val=args.comp_val, rng=rng, preview_dir=preview_dir,
        )
        print("  composite stats:", comp_stats, flush=True)
        refl_stats = _synthesize_real_reflection_negatives(
            out_dir, empty_bgs,
            n_train=args.refl_neg_train, n_val=args.refl_neg_val, rng=rng, preview_dir=preview_dir,
        )
        print("  reflection hard-neg stats:", refl_stats, flush=True)
    else:
        print("[3/4] sim_only mode: skipping all real video frames.", flush=True)

    print("[4/4] Writing data.yaml...", flush=True)
    yaml_path = out_dir / "data.yaml"
    yaml_path.write_text(
        f"path: {out_dir.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "nc: 1\n"
        "names: ['light_group']\n",
        encoding="utf-8",
    )
    n_tr = len(list((out_dir / "images" / "train").iterdir()))
    n_va = len(list((out_dir / "images" / "val").iterdir()))
    print(f"[done] dataset ready -> {yaml_path} (train={n_tr}, val={n_va})", flush=True)


if __name__ == "__main__":
    main()
