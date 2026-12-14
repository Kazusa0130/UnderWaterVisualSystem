"""基于新训练的语义分割模型，从 videos/merged_raw.avi 每 5 秒采一帧完成语义分割并导出后续训练用标注数据集。"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import DEVICE, REPLAY_CONFIG_PATH, SEMANTIC_MODEL_PATH, VIDEO_PATH, resolve_project_path
from pipeline import StereoVideoPipeline
from segmentation.architectures import UnifiedSegmenter
from segmentation.floordata import (
    FLOORDATA_CLASSES,
    FLOORDATA_DISPLAY_NAMES,
    map_floordata_mask_to_runtime3,
    mask_to_labelme_json,
    render_floordata_overlay,
)


def _build_contact_sheets(
    vis_paths: list[Path],
    out_dir: Path,
    *,
    cols: int = 4,
    rows: int = 4,
    tile_w: int = 320,
    tile_h: int = 240,
) -> list[str]:
    """Build 4x4 grid contact sheets from overlay frames for fast visual QA."""
    out_dir.mkdir(parents=True, exist_ok=True)
    per_sheet = cols * rows
    saved: list[str] = []
    for sheet_idx in range(0, len(vis_paths), per_sheet):
        chunk = vis_paths[sheet_idx : sheet_idx + per_sheet]
        grid = np.full((rows * tile_h, cols * tile_w, 3), (18, 22, 28), dtype=np.uint8)
        for local_i, vp in enumerate(chunk):
            r = local_i // cols
            c = local_i % cols
            im = cv2.imread(str(vp), cv2.IMREAD_COLOR)
            if im is None:
                continue
            # Right half of side-by-side overlay is the annotated semantic panel.
            panel = im[:, im.shape[1] // 2 :] if im.shape[1] >= 1000 else im
            resized = cv2.resize(panel, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
            grid[r * tile_h : (r + 1) * tile_h, c * tile_w : (c + 1) * tile_w] = resized
        sheet_path = out_dir / f"sheet_{sheet_idx // per_sheet + 1:02d}.png"
        cv2.imwrite(str(sheet_path), grid)
        saved.append(str(sheet_path))
    return saved


def compute_sampling_frame_ids(
    total_frames: int,
    fps: float,
    *,
    interval_sec: float = 5.0,
    frame_step: int | None = None,
    trim_start_sec: float = 0.0,
    trim_end_sec: float = 0.0,
) -> tuple[list[int], int, int, int]:
    """Compute candidate frame indices after trimming head/tail seconds and applying stride."""
    if total_frames <= 0:
        raise ValueError("total_frames 必须大于 0")
    if fps <= 0:
        raise ValueError("fps 必须大于 0")
    if trim_start_sec < 0 or trim_end_sec < 0:
        raise ValueError("trim_start_sec 与 trim_end_sec 不能小于 0")
    if frame_step is not None:
        if frame_step <= 0:
            raise ValueError("--frame-step 必须大于 0")
        resolved_step = int(frame_step)
    else:
        if interval_sec <= 0:
            raise ValueError("--interval-sec 必须大于 0")
        resolved_step = max(1, int(round(fps * interval_sec)))

    start_frame = int(math.ceil(trim_start_sec * fps - 1e-9)) if trim_start_sec > 0 else 0
    trim_end_frames = int(math.ceil(trim_end_sec * fps - 1e-9)) if trim_end_sec > 0 else 0
    end_frame_exclusive = total_frames - trim_end_frames
    if end_frame_exclusive <= start_frame:
        raise ValueError(
            f"裁剪首尾后无有效帧范围: start_frame={start_frame}, "
            f"end_frame_exclusive={end_frame_exclusive}, total_frames={total_frames}"
        )

    frame_ids = list(range(start_frame, end_frame_exclusive, resolved_step))
    assert frame_ids, "采样帧列表为空"
    assert frame_ids[0] >= start_frame and frame_ids[-1] < end_frame_exclusive
    if trim_start_sec > 0:
        assert frame_ids[0] / fps >= trim_start_sec - 1e-6
    if trim_end_sec > 0:
        assert (total_frames - frame_ids[-1]) / fps >= trim_end_sec - 1e-6
    return frame_ids, start_frame, end_frame_exclusive, resolved_step


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=resolve_project_path(SEMANTIC_MODEL_PATH),
        help="语义分割模型权重路径 (默认读取 src/config.py 的 SEMANTIC_MODEL_PATH)",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=resolve_project_path(VIDEO_PATH),
        help="源视频路径（只读，不修改原文件）",
    )
    parser.add_argument(
        "--base-config",
        type=Path,
        default=resolve_project_path(REPLAY_CONFIG_PATH),
        help="双目视频矫正与切分配置",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "datasets/merged_raw_5s_autolabel",
        help="自动标注数据采集输出目录",
    )
    parser.add_argument("--interval-sec", type=float, default=5.0, help="抽帧时间间隔（秒），默认每 5 秒一帧")
    parser.add_argument(
        "--frame-step",
        type=int,
        default=None,
        help="显式指定抽帧步长（帧数，例如 4 表示每 4 帧采 1 帧）；设置后优先于 --interval-sec",
    )
    parser.add_argument("--trim-start-sec", type=float, default=0.0, help="跳过视频开头秒数（不参与采集）")
    parser.add_argument("--trim-end-sec", type=float, default=0.0, help="跳过视频结尾秒数（不参与采集）")
    parser.add_argument("--device", type=str, default=DEVICE)
    parser.add_argument("--half", action="store_true", default=True)
    parser.add_argument("--tta-flip", action="store_true", default=True, help="离线标注启用水平翻转 TTA 提升边界精度")
    parser.add_argument("--no-tta-flip", dest="tta_flip", action="store_false")
    parser.add_argument("--min-polygon-conf", type=float, default=0.45, help="导出多边形的最低平均置信度")
    parser.add_argument("--skip-blank", action="store_true", default=True, help="跳过全黑无效帧")
    args = parser.parse_args()

    if args.frame_step is None and args.interval_sec <= 0:
        raise ValueError("--interval-sec 必须大于 0")
    if args.frame_step is not None and args.frame_step <= 0:
        raise ValueError("--frame-step 必须大于 0")
    if args.trim_start_sec < 0 or args.trim_end_sec < 0:
        raise ValueError("--trim-start-sec 与 --trim-end-sec 不能小于 0")
    if not args.video.is_file():
        raise FileNotFoundError(f"视频文件不存在: {args.video}")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"模型权重不存在: {args.checkpoint}")

    segmenter = UnifiedSegmenter(args.checkpoint, device=args.device, half=args.half)
    source = StereoVideoPipeline(args.base_config, args.video)
    estimator = source.get_estimator("liteanystereo")

    fps = float(source.fps)
    total_frames = int(source.total_frames)
    candidate_frame_ids, start_frame, end_frame_exclusive, frame_step = compute_sampling_frame_ids(
        total_frames,
        fps,
        interval_sec=args.interval_sec,
        frame_step=args.frame_step,
        trim_start_sec=args.trim_start_sec,
        trim_end_sec=args.trim_end_sec,
    )
    effective_interval_sec = round(frame_step / max(fps, 1e-6), 4)
    valid_end_frame = end_frame_exclusive - 1

    labelme_dir = args.output_dir / "labelme"
    masks_dir = args.output_dir / "masks"
    masks3_dir = args.output_dir / "masks_runtime3"
    vis_dir = args.output_dir / "visualizations"
    sheets_dir = args.output_dir / "contact_sheets"
    for folder in (labelme_dir, masks_dir, masks3_dir, vis_dir, sheets_dir):
        folder.mkdir(parents=True, exist_ok=True)

    (args.output_dir / "classes.txt").write_text("\n".join(FLOORDATA_CLASSES) + "\n", encoding="utf-8")

    print(
        f"[开始采集] 视频={args.video} | fps={fps:.2f} total={total_frames} "
        f"({total_frames / max(fps, 1e-6):.1f}s) | 跳过首尾=前{args.trim_start_sec:.1f}s/后{args.trim_end_sec:.1f}s "
        f"(有效帧 [{start_frame}, {valid_end_frame}], t=[{start_frame / fps:.1f}s, {valid_end_frame / fps:.1f}s]) | "
        f"步长=每 {frame_step} 帧 ({effective_interval_sec:.2f}s) | "
        f"候选采样点={len(candidate_frame_ids)} | 模型={segmenter.architecture} (TTA={args.tta_flip})",
        flush=True,
    )

    t_start = perf_counter()
    exported_records: list[dict] = []
    skipped_blank_frames: list[dict] = []
    class_frame_counts: Counter[str] = Counter()
    class_polygon_counts: Counter[str] = Counter()
    class_pixel_counts: Counter[str] = Counter()
    vis_paths: list[Path] = []
    total_infer_ms = 0.0

    try:
        for sample_idx, frame_id in enumerate(candidate_frame_ids):
            timestamp_sec = round(frame_id / max(fps, 1e-6), 3)
            left_raw, right_raw = source.read_stereo(frame_id)
            rect_left, _ = estimator.rectify_pair(left_raw, right_raw)
            if args.skip_blank and int(rect_left.max()) == 0:
                skipped_blank_frames.append(
                    {"frame_id": frame_id, "timestamp_sec": timestamp_sec, "reason": "all_black_blank_frame"}
                )
                continue

            t0 = perf_counter()
            pred_mask, pred_conf, _ = segmenter.predict_full(rect_left, tta_flip=args.tta_flip)
            infer_ms = (perf_counter() - t0) * 1000.0
            total_infer_ms += infer_ms

            stem = f"merged_raw_f{frame_id:05d}_t{int(round(timestamp_sec)):04d}s"
            img_name = f"{stem}.png"
            json_name = f"{stem}.json"

            cv2.imwrite(str(labelme_dir / img_name), rect_left)
            cv2.imwrite(str(masks_dir / img_name), pred_mask)
            runtime3_mask = map_floordata_mask_to_runtime3(pred_mask)
            cv2.imwrite(str(masks3_dir / img_name), runtime3_mask)

            labelme_doc = mask_to_labelme_json(
                pred_mask,
                image_path=img_name,
                confidence=pred_conf,
                class_names=FLOORDATA_CLASSES,
                min_polygon_conf=args.min_polygon_conf,
                source_metadata={
                    "source_video": str(args.video),
                    "source_frame_id": int(frame_id),
                    "timestamp_sec": timestamp_sec,
                    "sampling_interval_sec": effective_interval_sec,
                    "sampling_frame_step": frame_step,
                    "trim_start_sec": float(args.trim_start_sec),
                    "trim_end_sec": float(args.trim_end_sec),
                    "valid_frame_range": [start_frame, valid_end_frame],
                    "model_architecture": segmenter.architecture,
                    "model_checkpoint": str(args.checkpoint),
                    "tta_flip": bool(args.tta_flip),
                },
            )
            (labelme_dir / json_name).write_text(
                json.dumps(labelme_doc, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

            overlay = render_floordata_overlay(
                rect_left,
                pred_mask,
                title=f"F{frame_id:04d} | t={timestamp_sec:5.1f}s | {segmenter.architecture} | conf={float(pred_conf.mean()):.2f}",
            )
            side_by_side = np.hstack((rect_left, overlay))
            vis_path = vis_dir / f"{stem}_overlay.png"
            cv2.imwrite(str(vis_path), side_by_side)
            vis_paths.append(vis_path)

            frame_classes: dict[str, int] = {}
            for cid, cname in enumerate(FLOORDATA_CLASSES):
                px = int(np.count_nonzero(pred_mask == cid))
                if px > 0:
                    class_pixel_counts[cname] += px
                    if cid > 0:
                        frame_classes[cname] = px
                        class_frame_counts[cname] += 1
            for shape in labelme_doc["shapes"]:
                class_polygon_counts[shape["label"]] += 1

            fg_mask = pred_mask > 0
            fg_conf = float(pred_conf[fg_mask].mean()) if np.any(fg_mask) else float(pred_conf.mean())
            low_conf_ratio = float((pred_conf < 0.70).mean())
            exported_records.append(
                {
                    "stem": stem,
                    "frame_id": int(frame_id),
                    "timestamp_sec": timestamp_sec,
                    "image_path": f"labelme/{img_name}",
                    "labelme_json_path": f"labelme/{json_name}",
                    "mask_12_path": f"masks/{img_name}",
                    "mask_runtime3_path": f"masks_runtime3/{img_name}",
                    "overlay_path": f"visualizations/{stem}_overlay.png",
                    "polygon_count": len(labelme_doc["shapes"]),
                    "mean_confidence": round(float(pred_conf.mean()), 4),
                    "foreground_mean_confidence": round(fg_conf, 4),
                    "low_conf_pixel_ratio": round(low_conf_ratio, 4),
                    "obstacle_pixels": int(np.count_nonzero(runtime3_mask == 2)),
                    "glass_pixels": int(np.count_nonzero(runtime3_mask == 1)),
                    "classes_present": sorted(frame_classes.keys()),
                    "infer_ms": round(infer_ms, 2),
                }
            )

            if (sample_idx + 1) % 50 == 0 or (sample_idx + 1) == len(candidate_frame_ids):
                print(
                    f"  [{sample_idx + 1:4d}/{len(candidate_frame_ids)}] frame={frame_id:04d} (t={timestamp_sec:5.1f}s) | "
                    f"polygons={len(labelme_doc['shapes']):2d} | mean_conf={float(pred_conf.mean()):.3f} | "
                    f"infer={infer_ms:.1f}ms",
                    flush=True,
                )
    finally:
        source.close()

    contact_sheets = _build_contact_sheets(vis_paths, sheets_dir)
    review_priority = sorted(
        exported_records,
        key=lambda r: (r["foreground_mean_confidence"], -r["low_conf_pixel_ratio"]),
    )[:20]

    total_pixels = max(len(exported_records) * 640 * 480, 1)
    manifest = {
        "source_video": str(args.video),
        "video_fps": fps,
        "video_total_frames": total_frames,
        "video_duration_sec": round(total_frames / max(fps, 1e-6), 2),
        "trim_start_sec": float(args.trim_start_sec),
        "trim_end_sec": float(args.trim_end_sec),
        "trimmed_start_frames": int(start_frame),
        "trimmed_end_frames": int(total_frames - end_frame_exclusive),
        "valid_frame_range": [int(start_frame), int(valid_end_frame)],
        "valid_time_range_sec": [
            round(start_frame / max(fps, 1e-6), 3),
            round(valid_end_frame / max(fps, 1e-6), 3),
        ],
        "sampling_interval_sec": effective_interval_sec,
        "sampling_frame_step": frame_step,
        "candidate_timestamps": len(candidate_frame_ids),
        "exported_frames": len(exported_records),
        "skipped_blank_frames": skipped_blank_frames,
        "auto_labeled": True,
        "human_reviewed": False,
        "annotation_format": "LabelMe / X-AnyLabeling 4.0.0-beta.2 (compatible with datasets/floordata) + uint8 PNG masks",
        "model": {
            "architecture": segmenter.architecture,
            "checkpoint": str(args.checkpoint),
            "tta_flip": bool(args.tta_flip),
            "min_polygon_conf": float(args.min_polygon_conf),
            "mean_infer_ms": round(total_infer_ms / max(len(exported_records), 1), 2),
        },
        "classes": list(FLOORDATA_CLASSES),
        "class_summary": {
            cname: {
                "display_name": FLOORDATA_DISPLAY_NAMES[cid],
                "frames_present": int(class_frame_counts[cname]),
                "exported_polygons": int(class_polygon_counts[cname]),
                "pixel_ratio_pct": round(100.0 * class_pixel_counts[cname] / total_pixels, 3),
            }
            for cid, cname in enumerate(FLOORDATA_CLASSES)
            if cid > 0
        },
        "confidence_stats": {
            "mean_frame_confidence": round(
                float(np.mean([r["mean_confidence"] for r in exported_records])) if exported_records else 0.0,
                4,
            ),
            "min_frame_confidence": round(
                float(np.min([r["mean_confidence"] for r in exported_records])) if exported_records else 0.0,
                4,
            ),
            "mean_polygons_per_frame": round(
                float(np.mean([r["polygon_count"] for r in exported_records])) if exported_records else 0.0,
                2,
            ),
            "total_exported_polygons": int(sum(r["polygon_count"] for r in exported_records)),
        },
        "review_priority_top20": [
            {
                "stem": r["stem"],
                "frame_id": r["frame_id"],
                "timestamp_sec": r["timestamp_sec"],
                "foreground_mean_confidence": r["foreground_mean_confidence"],
                "low_conf_pixel_ratio": r["low_conf_pixel_ratio"],
                "classes_present": r["classes_present"],
            }
            for r in review_priority
        ],
        "contact_sheets": contact_sheets,
        "wall_clock_sec": round(perf_counter() - t_start, 2),
        "frames": exported_records,
    }
    manifest_path = args.output_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\n[采集完成] 输出目录: {args.output_dir}\n"
        f"  有效导出帧数: {len(exported_records)} / {len(candidate_frame_ids)} (跳过全黑帧: {len(skipped_blank_frames)})\n"
        f"  导出多边形总数: {manifest['confidence_stats']['total_exported_polygons']} "
        f"(均值 {manifest['confidence_stats']['mean_polygons_per_frame']:.1f}/帧)\n"
        f"  全帧平均置信度: {manifest['confidence_stats']['mean_frame_confidence']:.4f}\n"
        f"  总耗时: {manifest['wall_clock_sec']:.1f}s | 清单: {manifest_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
