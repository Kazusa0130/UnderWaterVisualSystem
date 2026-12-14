"""Floordata 12-class underwater semantic segmentation dataset, temporal split, and LabelMe export."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import random
import shutil
from typing import Sequence

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from segmentation.base import (
    CLASS_DISPLAY_NAMES as FLOORDATA_DISPLAY_NAMES,
    CLASS_NAMES as FLOORDATA_CLASSES,
    CLASS_PALETTE_BGR as FLOORDATA_PALETTE_BGR,
    LEGACY_3CLASS_NAMES as RUNTIME_CLASS_NAMES,
)


FLOORDATA_CLASS_TO_ID: dict[str, int] = {
    name: idx for idx, name in enumerate(FLOORDATA_CLASSES)
}

# Background/surface regions first, foreground obstacles and small markers last
# so occluding obstacles overwrite pool floor, water reflection, or glass windows.
RASTERIZE_ORDER: tuple[str, ...] = (
    "reflection",
    "floor",
    "mirror",
    "door",
    "circle",
    "mountain",
    "coral",
    "aruco",
    "camera",
    "硅胶样机",
    "产品样机",
)

# Map 12 fine-grained floordata classes into runtime 3-class obstacle avoidance schema:
# 0 = background, 1 = glass (mirror observation window), 2 = obstacle.
FLOORDATA_TO_RUNTIME_IDS: tuple[int, ...] = (
    0,  # background -> background
    0,  # floor -> background (traversable pool bottom)
    0,  # reflection -> background (water surface reflection)
    1,  # mirror -> glass
    2,  # door -> obstacle
    2,  # coral -> obstacle
    2,  # mountain -> obstacle
    2,  # circle -> obstacle
    0,  # aruco -> background
    0,  # camera -> background
    2,  # 硅胶样机 -> obstacle
    2,  # 产品样机 -> obstacle
)

KEY_AVOIDANCE_CLASS_IDS: tuple[int, ...] = (
    FLOORDATA_CLASS_TO_ID["floor"],
    FLOORDATA_CLASS_TO_ID["mirror"],
    FLOORDATA_CLASS_TO_ID["door"],
    FLOORDATA_CLASS_TO_ID["coral"],
    FLOORDATA_CLASS_TO_ID["mountain"],
    FLOORDATA_CLASS_TO_ID["circle"],
)

MIN_EXPORT_AREA_PX: dict[str, int] = {
    "floor": 400,
    "reflection": 400,
    "mirror": 180,
    "door": 180,
    "coral": 90,
    "mountain": 90,
    "circle": 70,
    "aruco": 45,
    "camera": 35,
    "硅胶样机": 60,
    "产品样机": 45,
}

IMAGENET_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
IMAGENET_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)

LABEL_NORMALIZATION_MAP: dict[str, str] = {
    "mirror]": "mirror",
}


def normalize_labelme_label(label: str) -> str:
    """Normalize whitespace and known human-annotation typos to canonical 12-class labels."""
    cleaned = str(label).strip()
    return LABEL_NORMALIZATION_MAP.get(cleaned, cleaned)


@dataclass(frozen=True)
class FloordataSample:
    stem: str
    image_path: Path
    json_path: Path
    frame_index: int
    labels_present: frozenset[str]


def discover_floordata_samples(dataset_dir: Path) -> list[FloordataSample]:
    """Discover all paired PNG + LabelMe JSON samples in sorted frame order."""
    root = Path(dataset_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Floordata directory not found: {root}")
    samples: list[FloordataSample] = []
    for json_path in sorted(root.glob("*.json")):
        image_path = json_path.with_suffix(".png")
        if not image_path.is_file():
            continue
        raw = json.loads(json_path.read_text(encoding="utf-8"))
        labels_present = frozenset(
            normalize_labelme_label(shape.get("label", ""))
            for shape in raw.get("shapes", ())
            if normalize_labelme_label(shape.get("label", "")) in FLOORDATA_CLASS_TO_ID
        )
        digits = "".join(ch for ch in json_path.stem if ch.isdigit())
        frame_index = int(digits) if digits else len(samples)
        samples.append(
            FloordataSample(
                stem=json_path.stem,
                image_path=image_path,
                json_path=json_path,
                frame_index=frame_index,
                labels_present=labels_present,
            )
        )
    if not samples:
        raise ValueError(f"No paired PNG/JSON samples found in {root}")
    samples.sort(key=lambda item: (item.frame_index, item.stem))
    return samples


def rasterize_labelme_dict(
    annotation: dict,
    *,
    height: int | None = None,
    width: int | None = None,
) -> np.ndarray:
    """Rasterize LabelMe/X-AnyLabeling polygon/circle/rectangle shapes into a uint8 class mask."""
    img_h = int(height if height is not None else annotation["imageHeight"])
    img_w = int(width if width is not None else annotation["imageWidth"])
    mask = np.zeros((img_h, img_w), dtype=np.uint8)

    grouped: dict[str, list[dict]] = {}
    for shape in annotation.get("shapes", ()):
        label = normalize_labelme_label(shape.get("label", ""))
        if label in FLOORDATA_CLASS_TO_ID:
            grouped.setdefault(label, []).append(shape)

    for label in RASTERIZE_ORDER:
        shapes = grouped.get(label)
        if not shapes:
            continue
        class_id = FLOORDATA_CLASS_TO_ID[label]
        for shape in shapes:
            shape_type = str(shape.get("shape_type", "polygon"))
            pts = np.asarray(shape.get("points", ()), dtype=np.float32)
            if shape_type == "polygon" and pts.ndim == 2 and pts.shape[0] >= 3:
                poly = np.rint(pts).astype(np.int32)
                cv2.fillPoly(mask, [poly], class_id)
            elif shape_type == "circle" and pts.ndim == 2 and pts.shape[0] >= 2:
                center = (int(round(float(pts[0, 0]))), int(round(float(pts[0, 1]))))
                radius = max(1, int(round(float(np.linalg.norm(pts[1] - pts[0])))))
                cv2.circle(mask, center, radius, class_id, -1)
            elif shape_type == "rectangle" and pts.ndim == 2 and pts.shape[0] >= 2:
                p0 = (int(round(float(pts[0, 0]))), int(round(float(pts[0, 1]))))
                p1 = (int(round(float(pts[1, 0]))), int(round(float(pts[1, 1]))))
                cv2.rectangle(mask, p0, p1, class_id, -1)
    return mask


def rasterize_labelme_json(json_path: Path) -> np.ndarray:
    """Load a LabelMe JSON file and rasterize it into a 12-class uint8 semantic mask."""
    annotation = json.loads(Path(json_path).read_text(encoding="utf-8"))
    return rasterize_labelme_dict(annotation)


def map_floordata_mask_to_runtime3(mask_12: np.ndarray) -> np.ndarray:
    """Map 12-class floordata IDs into runtime 3-class (background, glass, obstacle) IDs."""
    lut = np.asarray(FLOORDATA_TO_RUNTIME_IDS, dtype=np.uint8)
    return lut[np.clip(mask_12, 0, len(lut) - 1)]


def build_temporal_block_split(
    samples: Sequence[FloordataSample],
    *,
    val_ratio: float = 0.20,
    target_blocks: int = 24,
) -> dict:
    """Partition sequential video frames into contiguous temporal blocks for leakage-resistant split.

    Selects whole contiguous blocks for validation so every semantic class (including rare
    prototype classes) has balanced train/val coverage without random frame-level leakage.
    """
    n_total = len(samples)
    if n_total < 4:
        raise ValueError("Need at least 4 samples to build a temporal block split")
    num_blocks = max(4, min(target_blocks, n_total // 2))
    edges = np.linspace(0, n_total, num_blocks + 1, dtype=int)
    blocks: list[list[int]] = [list(range(int(edges[i]), int(edges[i + 1]))) for i in range(num_blocks)]
    blocks = [b for b in blocks if b]

    annotated_classes = FLOORDATA_CLASSES[1:]
    total_class_frames = Counter()
    block_class_counts: list[Counter] = []
    for blk in blocks:
        cnt = Counter()
        for idx in blk:
            for lbl in samples[idx].labels_present:
                cnt[lbl] += 1
                total_class_frames[lbl] += 1
        block_class_counts.append(cnt)

    target_val_frames = max(1, int(round(n_total * val_ratio)))
    val_blocks: set[int] = set()
    val_class_frames = Counter()
    val_frame_total = 0

    # Phase 1: ensure every annotated class appearing in >= 2 blocks is represented in val
    # while keeping >= 50% of its frames in train.
    rare_classes = sorted(
        [c for c in annotated_classes if total_class_frames[c] > 0],
        key=lambda c: total_class_frames[c],
    )
    for cls_name in rare_classes:
        if val_class_frames[cls_name] > 0:
            continue
        candidate_blocks = [
            b_idx
            for b_idx, cnt in enumerate(block_class_counts)
            if b_idx not in val_blocks
            and cnt[cls_name] > 0
            and (val_class_frames[cls_name] + cnt[cls_name]) <= max(1, int(total_class_frames[cls_name] * 0.45))
        ]
        if not candidate_blocks:
            continue
        # Prefer blocks closest to the target per-class val ratio and non-adjacent to already picked val blocks.
        target_c = total_class_frames[cls_name] * val_ratio
        best_b = min(
            candidate_blocks,
            key=lambda b_idx: (
                1 if ((b_idx - 1) in val_blocks or (b_idx + 1) in val_blocks) else 0,
                abs((val_class_frames[cls_name] + block_class_counts[b_idx][cls_name]) - target_c),
                b_idx,
            ),
        )
        val_blocks.add(best_b)
        val_frame_total += len(blocks[best_b])
        val_class_frames.update(block_class_counts[best_b])

    # Phase 2: greedily add whole blocks until reaching target_val_frames while keeping per-class balance.
    while val_frame_total < target_val_frames:
        remaining = [b_idx for b_idx in range(len(blocks)) if b_idx not in val_blocks]
        if not remaining:
            break
        best_b = None
        best_score = float("inf")
        for b_idx in remaining:
            # Never move > 50% of any class into val.
            violates = any(
                total_class_frames[c] >= 2
                and (val_class_frames[c] + block_class_counts[b_idx][c]) > int(total_class_frames[c] * 0.50)
                for c in annotated_classes
            )
            if violates:
                continue
            adj_penalty = 0.25 if ((b_idx - 1) in val_blocks or (b_idx + 1) in val_blocks) else 0.0
            err = 0.0
            for c in annotated_classes:
                tot_c = total_class_frames[c]
                if tot_c == 0:
                    continue
                frac_after = (val_class_frames[c] + block_class_counts[b_idx][c]) / tot_c
                err += (frac_after - val_ratio) ** 2
            size_over = max(0, (val_frame_total + len(blocks[b_idx])) - int(target_val_frames * 1.15))
            score = err + adj_penalty + 0.01 * size_over
            if score < best_score:
                best_score = score
                best_b = b_idx
        if best_b is None:
            break
        if abs((val_frame_total + len(blocks[best_b])) - target_val_frames) > abs(val_frame_total - target_val_frames) and val_frame_total >= int(target_val_frames * 0.85):
            break
        val_blocks.add(best_b)
        val_frame_total += len(blocks[best_b])
        val_class_frames.update(block_class_counts[best_b])

    train_indices = sorted(idx for b_idx, blk in enumerate(blocks) if b_idx not in val_blocks for idx in blk)
    val_indices = sorted(idx for b_idx, blk in enumerate(blocks) if b_idx in val_blocks for idx in blk)

    train_class_counts = Counter()
    for idx in train_indices:
        for lbl in samples[idx].labels_present:
            train_class_counts[lbl] += 1
    val_class_counts = Counter()
    for idx in val_indices:
        for lbl in samples[idx].labels_present:
            val_class_counts[lbl] += 1

    return {
        "strategy": "contiguous_temporal_blocks",
        "num_blocks": len(blocks),
        "val_block_ids": sorted(val_blocks),
        "train_count": len(train_indices),
        "val_count": len(val_indices),
        "val_ratio_actual": round(len(val_indices) / max(n_total, 1), 4),
        "train_stems": [samples[i].stem for i in train_indices],
        "val_stems": [samples[i].stem for i in val_indices],
        "blocks": [
            {
                "block_id": b_idx,
                "split": "val" if b_idx in val_blocks else "train",
                "count": len(blk),
                "first_stem": samples[blk[0]].stem,
                "last_stem": samples[blk[-1]].stem,
            }
            for b_idx, blk in enumerate(blocks)
        ],
        "class_frame_counts": {
            cls_name: {
                "train": int(train_class_counts[cls_name]),
                "val": int(val_class_counts[cls_name]),
                "total": int(total_class_frames[cls_name]),
            }
            for cls_name in annotated_classes
        },
    }


def load_dataset_source_map(dataset_dir: Path) -> dict[str, str] | None:
    """Load stem -> source_dataset mapping from merge_manifest.json when present."""
    manifest_path = Path(dataset_dir) / "merge_manifest.json"
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    mapping = manifest.get("stem_to_source")
    if isinstance(mapping, dict) and mapping:
        return {str(k): str(v) for k, v in mapping.items()}
    return None


def build_multi_source_temporal_split(
    samples: Sequence[FloordataSample],
    stem_to_source: dict[str, str] | None,
    *,
    val_ratio: float = 0.20,
    target_blocks: int = 24,
) -> dict:
    """Build leakage-resistant contiguous temporal block splits independently per recording source.

    Falls back cleanly to single-source ``build_temporal_block_split`` when ``stem_to_source``
    is None or has only one source.
    """
    if not stem_to_source:
        return build_temporal_block_split(samples, val_ratio=val_ratio, target_blocks=target_blocks)

    grouped: dict[str, list[FloordataSample]] = {}
    for sample in samples:
        src = stem_to_source.get(sample.stem, "unknown")
        grouped.setdefault(src, []).append(sample)

    if len(grouped) <= 1:
        return build_temporal_block_split(samples, val_ratio=val_ratio, target_blocks=target_blocks)

    train_stems: list[str] = []
    val_stems: list[str] = []
    all_blocks: list[dict] = []
    val_block_ids: list[int] = []
    by_source: dict[str, dict] = {}
    total_train_cls = Counter()
    total_val_cls = Counter()
    total_all_cls = Counter()
    block_offset = 0

    for source_name, src_samples in grouped.items():
        src_samples_sorted = sorted(src_samples, key=lambda item: (item.frame_index, item.stem))
        src_blocks = max(4, min(target_blocks, int(round(len(src_samples_sorted) / 50.0))))
        sub_split = build_temporal_block_split(
            src_samples_sorted,
            val_ratio=val_ratio,
            target_blocks=src_blocks,
        )
        train_stems.extend(sub_split["train_stems"])
        val_stems.extend(sub_split["val_stems"])
        for blk in sub_split["blocks"]:
            gid = block_offset + int(blk["block_id"])
            if blk["split"] == "val":
                val_block_ids.append(gid)
            all_blocks.append(
                {
                    "block_id": gid,
                    "source_dataset": source_name,
                    "source_block_id": int(blk["block_id"]),
                    "split": blk["split"],
                    "count": int(blk["count"]),
                    "first_stem": blk["first_stem"],
                    "last_stem": blk["last_stem"],
                }
            )
        block_offset += int(sub_split["num_blocks"])
        for cls_name, counts in sub_split["class_frame_counts"].items():
            total_train_cls[cls_name] += int(counts["train"])
            total_val_cls[cls_name] += int(counts["val"])
            total_all_cls[cls_name] += int(counts["total"])
        by_source[source_name] = {
            "train_count": int(sub_split["train_count"]),
            "val_count": int(sub_split["val_count"]),
            "val_ratio_actual": float(sub_split["val_ratio_actual"]),
            "num_blocks": int(sub_split["num_blocks"]),
            "val_block_ids": list(sub_split["val_block_ids"]),
            "train_stems": list(sub_split["train_stems"]),
            "val_stems": list(sub_split["val_stems"]),
            "class_frame_counts": sub_split["class_frame_counts"],
        }

    n_total = len(train_stems) + len(val_stems)
    annotated_classes = FLOORDATA_CLASSES[1:]
    return {
        "strategy": "per_source_contiguous_temporal_blocks",
        "num_blocks": len(all_blocks),
        "val_block_ids": sorted(val_block_ids),
        "train_count": len(train_stems),
        "val_count": len(val_stems),
        "val_ratio_actual": round(len(val_stems) / max(n_total, 1), 4),
        "train_stems": train_stems,
        "val_stems": val_stems,
        "blocks": all_blocks,
        "by_source": by_source,
        "class_frame_counts": {
            cls_name: {
                "train": int(total_train_cls[cls_name]),
                "val": int(total_val_cls[cls_name]),
                "total": int(total_all_cls[cls_name]),
            }
            for cls_name in annotated_classes
        },
    }


def merge_labelme_datasets(
    sources: Sequence[tuple[str, Path, bool]],
    output_dir: Path,
    *,
    stem_prefix: str = "frame_",
    start_index: int | None = None,
    overwrite: bool = False,
) -> dict:
    """Merge multiple LabelMe PNG+JSON directories into one unified sequentially-named dataset.

    Each entry in ``sources`` is ``(source_name, labelme_dir, keep_original_stem)``.
    Sources with ``keep_original_stem=True`` preserve their existing ``frame_XXXXX`` stems;
    sources with ``keep_original_stem=False`` are sequentially renamed as
    ``{stem_prefix}{index:05d}`` starting after the highest existing numeric index (or
    ``start_index``), updating ``imagePath`` inside every JSON and fixing known label typos.
    Unpaired PNGs (without matching JSON) are excluded and recorded in ``merge_manifest.json``.
    """
    out_root = Path(output_dir)
    if out_root.exists():
        if not overwrite:
            raise FileExistsError(f"Output directory already exists: {out_root}")
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    used_stems: set[str] = set()
    max_existing_index = 0
    source_summaries: list[dict] = []
    label_fixes: list[dict] = []
    unknown_labels: Counter[str] = Counter()
    stem_to_source: dict[str, str] = {}
    records: list[dict] = []
    class_frame_counts: Counter[str] = Counter()
    class_polygon_counts: Counter[str] = Counter()

    # Pre-scan max frame index across sources that keep their original stems.
    for source_name, src_dir, keep_stem in sources:
        src_path = Path(src_dir)
        if not src_path.is_dir():
            raise FileNotFoundError(f"Source dataset directory not found: {src_path}")
        if keep_stem:
            for jp in src_path.glob("*.json"):
                if not jp.with_suffix(".png").is_file():
                    continue
                digits = "".join(ch for ch in jp.stem if ch.isdigit())
                if digits:
                    max_existing_index = max(max_existing_index, int(digits))

    next_index = int(start_index) if start_index is not None else (max_existing_index + 1)

    for source_name, src_dir, keep_stem in sources:
        src_path = Path(src_dir)
        png_stems = {p.stem for p in src_path.glob("*.png")}
        json_stems = {p.stem for p in src_path.glob("*.json")}
        paired_stems = sorted(png_stems & json_stems)
        unpaired_pngs = sorted(png_stems - json_stems)
        unpaired_jsons = sorted(json_stems - png_stems)

        # Sort paired stems numerically by first digit sequence (preserves video temporal order).
        def _sort_key(stem: str) -> tuple[int, str]:
            digits = "".join(ch for ch in stem if ch.isdigit())
            return (int(digits) if digits else 0, stem)

        paired_stems.sort(key=_sort_key)
        src_first_new: str | None = None
        src_last_new: str | None = None
        src_empty_shapes = 0

        for orig_stem in paired_stems:
            orig_png = src_path / f"{orig_stem}.png"
            orig_json = src_path / f"{orig_stem}.json"
            doc = json.loads(orig_json.read_text(encoding="utf-8"))

            if keep_stem:
                new_stem = orig_stem
                digits = "".join(ch for ch in new_stem if ch.isdigit())
                new_frame_idx = int(digits) if digits else next_index
            else:
                new_frame_idx = next_index
                new_stem = f"{stem_prefix}{new_frame_idx:05d}"
                next_index += 1

            if new_stem in used_stems:
                raise ValueError(f"Stem collision detected during merge: {new_stem}")
            used_stems.add(new_stem)

            if src_first_new is None:
                src_first_new = new_stem
            src_last_new = new_stem

            new_png_name = f"{new_stem}.png"
            new_json_name = f"{new_stem}.json"
            shutil.copy2(orig_png, out_root / new_png_name)

            shapes = doc.get("shapes", [])
            if not shapes:
                src_empty_shapes += 1
            frame_labels: set[str] = set()
            for shape in shapes:
                raw_lbl = str(shape.get("label", ""))
                norm_lbl = normalize_labelme_label(raw_lbl)
                if norm_lbl != raw_lbl:
                    shape["label"] = norm_lbl
                    label_fixes.append(
                        {
                            "source_dataset": source_name,
                            "original_stem": orig_stem,
                            "new_stem": new_stem,
                            "from_label": raw_lbl,
                            "to_label": norm_lbl,
                        }
                    )
                if norm_lbl in FLOORDATA_CLASS_TO_ID:
                    frame_labels.add(norm_lbl)
                    class_polygon_counts[norm_lbl] += 1
                else:
                    unknown_labels[norm_lbl] += 1

            for lbl in frame_labels:
                class_frame_counts[lbl] += 1

            doc["imagePath"] = new_png_name
            doc["imageData"] = None
            flags = dict(doc.get("flags") or {})
            flags["source_dataset"] = source_name
            flags["original_stem"] = orig_stem
            doc["flags"] = flags

            (out_root / new_json_name).write_text(
                json.dumps(doc, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

            stem_to_source[new_stem] = source_name
            records.append(
                {
                    "stem": new_stem,
                    "frame_index": new_frame_idx,
                    "source_dataset": source_name,
                    "original_stem": orig_stem,
                    "polygon_count": len(shapes),
                    "labels_present": sorted(frame_labels),
                }
            )

        source_summaries.append(
            {
                "source_dataset": source_name,
                "source_dir": str(src_path),
                "keep_original_stem": bool(keep_stem),
                "paired_count": len(paired_stems),
                "empty_shapes_count": src_empty_shapes,
                "excluded_unpaired_png_count": len(unpaired_pngs),
                "excluded_unpaired_pngs": unpaired_pngs,
                "excluded_unpaired_json_count": len(unpaired_jsons),
                "new_stem_range": [src_first_new, src_last_new],
            }
        )

    (out_root / "classes.txt").write_text("\n".join(FLOORDATA_CLASSES) + "\n", encoding="utf-8")
    manifest = {
        "output_dir": str(out_root),
        "total_samples": len(records),
        "classes": list(FLOORDATA_CLASSES),
        "sources": source_summaries,
        "label_fixes_count": len(label_fixes),
        "label_fixes": label_fixes,
        "unknown_labels": dict(unknown_labels),
        "class_frame_counts": {
            cname: int(class_frame_counts[cname]) for cname in FLOORDATA_CLASSES[1:]
        },
        "class_polygon_counts": {
            cname: int(class_polygon_counts[cname]) for cname in FLOORDATA_CLASSES[1:]
        },
        "stem_to_source": stem_to_source,
        "records": records,
    }
    (out_root / "merge_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return manifest


def compute_log_class_weights(
    pixel_histogram: np.ndarray,
    *,
    min_weight: float = 0.5,
    max_weight: float = 4.0,
) -> np.ndarray:
    """Compute log-dampened inverse-frequency class weights for imbalanced segmentation."""
    counts = np.asarray(pixel_histogram, dtype=np.float64)
    total = float(counts.sum())
    if total <= 0:
        return np.ones(len(counts), dtype=np.float32)
    freqs = counts / total
    raw = np.where(counts > 0, 1.0 / np.log(1.04 + freqs), 1.0)
    raw = raw / max(float(np.mean(raw)), 1e-6)
    return np.clip(raw, min_weight, max_weight).astype(np.float32)


def preprocess_bgr_to_tensor(image_bgr: np.ndarray) -> torch.Tensor:
    """Convert H x W x 3 uint8 BGR image to normalized float32 tensor (3, H, W)."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))


def _augment_underwater_pair(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    rng: random.Random,
    *,
    max_rotation_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Underwater-domain geometric and photometric augmentation for robust video generalization."""
    img = image_bgr
    lbl = mask
    h, w = img.shape[:2]

    if rng.random() < 0.5:
        img = np.ascontiguousarray(img[:, ::-1])
        lbl = np.ascontiguousarray(lbl[:, ::-1])

    # Mild roll rotation to match banked underwater robot views (e.g. merged_raw.avi).
    if max_rotation_deg > 0.0 and rng.random() < 0.65:
        angle = rng.uniform(-max_rotation_deg, max_rotation_deg)
        mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, 1.0)
        img = cv2.warpAffine(img, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        lbl = cv2.warpAffine(lbl, mat, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101)

    # Random scale + crop preserving 480x640 aspect ratio.
    if rng.random() < 0.85:
        scale = rng.uniform(0.80, 1.25)
        nh = max(32, int(round(h * scale)))
        nw = max(32, int(round(w * scale)))
        img_s = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        lbl_s = cv2.resize(lbl, (nw, nh), interpolation=cv2.INTER_NEAREST)
        if nh >= h and nw >= w:
            y0 = rng.randint(0, nh - h)
            x0 = rng.randint(0, nw - w)
            img = img_s[y0 : y0 + h, x0 : x0 + w]
            lbl = lbl_s[y0 : y0 + h, x0 : x0 + w]
        else:
            pad_img = np.zeros((h, w, 3), dtype=np.uint8)
            pad_lbl = np.zeros((h, w), dtype=np.uint8)
            y0 = rng.randint(0, h - nh)
            x0 = rng.randint(0, w - nw)
            pad_img[y0 : y0 + nh, x0 : x0 + nw] = img_s
            pad_lbl[y0 : y0 + nh, x0 : x0 + nw] = lbl_s
            img = pad_img
            lbl = pad_lbl

    # Underwater channel-gain & illumination shift (bridges floordata -> merged_raw blue shift).
    img_f = img.astype(np.float32)
    if rng.random() < 0.85:
        b_gain = rng.uniform(0.84, 1.22)
        g_gain = rng.uniform(0.86, 1.18)
        r_gain = rng.uniform(0.80, 1.25)
        img_f[..., 0] *= b_gain
        img_f[..., 1] *= g_gain
        img_f[..., 2] *= r_gain
    if rng.random() < 0.70:
        contrast = rng.uniform(0.85, 1.18)
        brightness = rng.uniform(-16.0, 18.0)
        mean_val = img_f.mean(axis=(0, 1), keepdims=True)
        img_f = (img_f - mean_val) * contrast + mean_val + brightness
    img = np.clip(img_f, 0.0, 255.0).astype(np.uint8)

    if rng.random() < 0.25:
        ksize = rng.choice((3, 5))
        img = cv2.GaussianBlur(img, (ksize, ksize), 0)

    return img, lbl


class FloordataDataset(Dataset):
    """In-memory-cached mask + fast image loader for datasets/floordata."""

    def __init__(
        self,
        samples: Sequence[FloordataSample],
        *,
        augment: bool = False,
        seed: int = 42,
        cache_masks: bool = True,
    ) -> None:
        self.samples = list(samples)
        self.augment = bool(augment)
        self._seed = int(seed)
        self._masks: list[np.ndarray] | None = None
        self.pixel_histogram = np.zeros(len(FLOORDATA_CLASSES), dtype=np.int64)
        if cache_masks:
            cached: list[np.ndarray] = []
            for item in self.samples:
                mask = rasterize_labelme_json(item.json_path)
                self.pixel_histogram += np.bincount(
                    mask.reshape(-1), minlength=len(FLOORDATA_CLASSES)
                )
                cached.append(mask)
            self._masks = cached

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        sample = self.samples[index]
        image_bgr = cv2.imread(str(sample.image_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise OSError(f"Failed to read image: {sample.image_path}")
        if self._masks is not None:
            mask = self._masks[index]
        else:
            mask = rasterize_labelme_json(sample.json_path)
        if self.augment:
            rng = random.Random(torch.randint(0, 2**31 - 1, (1,)).item() ^ (self._seed + index))
            image_bgr, mask = _augment_underwater_pair(image_bgr, mask, rng)
        img_t = preprocess_bgr_to_tensor(image_bgr)
        mask_t = torch.from_numpy(np.ascontiguousarray(mask, dtype=np.int64))
        return img_t, mask_t, sample.stem


def mask_to_labelme_json(
    mask: np.ndarray,
    *,
    image_path: str,
    confidence: np.ndarray | None = None,
    class_names: Sequence[str] = FLOORDATA_CLASSES,
    min_area_by_class: dict[str, int] | None = None,
    min_polygon_conf: float = 0.45,
    epsilon_ratio: float = 0.0025,
    source_metadata: dict | None = None,
) -> dict:
    """Convert a predicted multi-class semantic mask into X-AnyLabeling/LabelMe polygon JSON."""
    if mask.ndim != 2:
        raise ValueError("mask must be a 2D class-ID array")
    height, width = int(mask.shape[0]), int(mask.shape[1])
    area_map = min_area_by_class if min_area_by_class is not None else MIN_EXPORT_AREA_PX
    shapes: list[dict] = []
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    for class_id in range(1, len(class_names)):
        label = str(class_names[class_id])
        binary = (mask == class_id).astype(np.uint8)
        if int(binary.sum()) == 0:
            continue
        min_area = int(area_map.get(label, 64))
        if min_area >= 90:
            cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
            cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
        else:
            cleaned = binary
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < min_area:
                continue
            peri = float(cv2.arcLength(contour, True))
            eps = max(1.0, epsilon_ratio * peri)
            approx = cv2.approxPolyDP(contour, eps, True)
            if approx.shape[0] < 3:
                continue
            poly_conf = None
            if confidence is not None:
                comp_mask = np.zeros((height, width), dtype=np.uint8)
                cv2.fillPoly(comp_mask, [contour], 1)
                vals = confidence[comp_mask > 0]
                if vals.size > 0:
                    poly_conf = float(vals.mean())
                    if poly_conf < min_polygon_conf:
                        continue
            pts = [[round(float(pt[0, 0]), 2), round(float(pt[0, 1]), 2)] for pt in approx]
            shapes.append(
                {
                    "label": label,
                    "points": pts,
                    "group_id": None,
                    "description": "",
                    "shape_type": "polygon",
                    "flags": {},
                    "mask": None,
                }
            )

    flags = {
        "auto_labeled": True,
        "human_reviewed": False,
    }
    if source_metadata:
        flags.update(source_metadata)

    return {
        "version": "4.0.0-beta.2",
        "flags": flags,
        "shapes": shapes,
        "imagePath": image_path,
        "imageData": None,
        "imageHeight": height,
        "imageWidth": width,
        "description": "",
    }


def render_floordata_overlay(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    *,
    alpha: float = 0.45,
    title: str | None = None,
    show_legend: bool = True,
) -> np.ndarray:
    """Render a side-by-side or single-panel colored 12-class semantic overlay with clean ASCII legend."""
    vis = image_bgr.copy()
    palette = np.asarray(FLOORDATA_PALETTE_BGR, dtype=np.float32)
    fg = (mask > 0) & (mask < len(FLOORDATA_CLASSES))
    if np.any(fg):
        vis[fg] = np.clip(
            vis[fg].astype(np.float32) * (1.0 - alpha) + palette[mask[fg]] * alpha,
            0.0,
            255.0,
        ).astype(np.uint8)

    present_ids: list[int] = []
    for cid in range(1, len(FLOORDATA_CLASSES)):
        bin_m = (mask == cid).astype(np.uint8)
        if int(bin_m.sum()) < 25:
            continue
        present_ids.append(cid)
        contours, _ = cv2.findContours(bin_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, FLOORDATA_PALETTE_BGR[cid], 1, cv2.LINE_AA)

    if title:
        cv2.rectangle(vis, (0, 0), (vis.shape[1], 24), (18, 22, 28), -1)
        cv2.putText(
            vis,
            title,
            (8, 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (235, 240, 246),
            1,
            cv2.LINE_AA,
        )

    if show_legend and present_ids:
        h, w = vis.shape[:2]
        bar_h = 26
        cv2.rectangle(vis, (0, h - bar_h), (w, h), (18, 22, 28), -1)
        lx = 8
        ly = h - 8
        for cid in present_ids:
            lbl = FLOORDATA_DISPLAY_NAMES[cid]
            (tw, _), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)
            if lx + tw + 22 > w - 4:
                break
            col = FLOORDATA_PALETTE_BGR[cid]
            cv2.rectangle(vis, (lx, ly - 9), (lx + 9, ly), col, -1)
            cv2.rectangle(vis, (lx, ly - 9), (lx + 9, ly), (220, 225, 232), 1)
            cv2.putText(
                vis,
                lbl,
                (lx + 13, ly),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                (225, 230, 236),
                1,
                cv2.LINE_AA,
            )
            lx += tw + 22
    return vis


def runtime_class_names() -> tuple[str, ...]:
    return RUNTIME_CLASS_NAMES
