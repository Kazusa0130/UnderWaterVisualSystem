"""在相同稀疏留出帧上比较 SCTNet 场景检查点并导出可视化。"""

import argparse
import json
from pathlib import Path
import re
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(ROOT / "tools"))
from segmentation.sctnet import (
    RUNTIME_IDS,
    TRAIN_NAMES,
    SctnetSegmenter,
)
from train_pool_sctnet import build_sparse_target_mask, render_prediction_overlay


def load_sparse_mask(annotation, glass_annotation, frame_id, shape):
    legacy_record = next((record for record in annotation["frames"] if record["frame"] == frame_id), None)
    glass_record = next((record for record in glass_annotation["frames"] if record["frame"] == frame_id), None)
    if legacy_record is None and glass_record is None:
        raise ValueError(f"Frame {frame_id} is not present in annotation files")
    return build_sparse_target_mask(
        shape,
        annotation["classes"],
        legacy_record["polygons"] if legacy_record else [],
        glass_record=glass_record,
        ignore_index=annotation["ignore_index"],
    )


def score(prediction, target):
    valid = target != 255
    class_count = len(TRAIN_NAMES)
    confusion = np.bincount(
        class_count * target[valid].astype(int) + prediction[valid],
        minlength=class_count ** 2,
    ).reshape(class_count, class_count)
    union = confusion.sum(0) + confusion.sum(1) - confusion.diagonal()
    iou = np.divide(confusion.diagonal(), union,
                    out=np.full(class_count, np.nan), where=union > 0)
    recall = np.divide(confusion.diagonal(), confusion.sum(1),
                       out=np.full(class_count, np.nan), where=confusion.sum(1) > 0)
    target_mask = target != 0
    prediction_mask = prediction != 0
    target_recall = float((prediction_mask[valid & target_mask]).mean()) if np.any(valid & target_mask) else float("nan")
    target_missed = float((prediction[valid & target_mask] == 0).mean()) if np.any(valid & target_mask) else float("nan")
    background_fp = float((prediction[valid & ~target_mask] != 0).mean()) if np.any(valid & ~target_mask) else float("nan")
    return {
        "iou": {name: float(value) if np.isfinite(value) else None
                for name, value in zip(TRAIN_NAMES, iou)},
        "recall": {name: float(value) if np.isfinite(value) else None
                   for name, value in zip(TRAIN_NAMES, recall)},
        "mean_iou": float(np.nanmean(iou)),
        "weakest_iou": float(np.nanmin(iou)),
        "target_recall": target_recall,
        "target_missed_rate": target_missed,
        "background_false_positive_rate": background_fp,
        "confusion": confusion.tolist(),
    }


def render(image, prediction, name, metrics):
    display = render_prediction_overlay(image, prediction)
    cv2.putText(display, name, (8, 24), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(display, f"mIoU={metrics['mean_iou']:.3f} target_recall="
                f"{metrics['target_recall']:.3f}", (8, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    return display


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", action="append", required=True,
                        help="重复传入 name=path，例如 v10=dev/.../best.pt")
    parser.add_argument("--annotations", type=Path,
                        default=ROOT / "config/pool_sparse_annotations.json")
    parser.add_argument("--glass-annotations", type=Path,
                        default=ROOT / "config/obstacle_glass_annotations.json")
    parser.add_argument("--frames", default="2700,3100,3300")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError("Choose a new comparison output folder")
    annotation = json.loads(args.annotations.read_text(encoding="utf-8"))
    glass_annotation = json.loads(args.glass_annotations.read_text(encoding="utf-8"))
    frame_ids = tuple(int(item) for item in args.frames.split(",") if item.strip())
    if not frame_ids:
        raise ValueError("At least one frame is required")
    specs = []
    for item in args.checkpoint:
        if "=" not in item:
            raise ValueError("--checkpoint must use name=path")
        name, path = item.split("=", 1)
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
            raise ValueError(f"Unsafe checkpoint name: {name}")
        specs.append((name, Path(path)))
    args.output_dir.mkdir(parents=True)
    results = {}
    for name, checkpoint in specs:
        checkpoint = checkpoint if checkpoint.is_absolute() else ROOT / checkpoint
        segmenter = SctnetSegmenter(checkpoint, "cuda:0", True)
        model_scores = []
        for frame_id in frame_ids:
            image_path = ROOT / "datasets/pool_sparse" / f"frame_{frame_id:04d}.png"
            image = cv2.imread(str(image_path))
            if image is None:
                raise FileNotFoundError(image_path)
            target = load_sparse_mask(annotation, glass_annotation, frame_id, image.shape[:2])
            runtime_prediction = np.asarray(segmenter(image).labels, dtype=np.uint8)
            prediction = np.full(runtime_prediction.shape, -1, np.int16)
            for train_id, runtime_id in enumerate(RUNTIME_IDS.tolist()):
                prediction[runtime_prediction == runtime_id] = train_id
            if np.any(prediction < 0):
                raise ValueError("Segmenter returned an unknown runtime class ID")
            metrics = score(prediction, target)
            model_scores.append({"frame": frame_id, **metrics})
            rendered = render(image, prediction, name, metrics)
            cv2.imwrite(str(args.output_dir / f"{frame_id:04d}_{name}.png"), rendered)
        results[name] = {
            "checkpoint": str(checkpoint),
            "frames": model_scores,
            "mean_iou": float(np.mean([item["mean_iou"] for item in model_scores])),
            "weakest_iou": float(np.min([item["weakest_iou"] for item in model_scores])),
            "target_recall": float(np.nanmean([item["target_recall"] for item in model_scores])),
            "target_missed_rate": float(np.nanmean(
                [item["target_missed_rate"] for item in model_scores]
            )),
            "background_false_positive_rate": float(np.nanmean(
                [item["background_false_positive_rate"] for item in model_scores]
            )),
        }
    (args.output_dir / "comparison.json").write_text(
        json.dumps({
            "annotation": str(args.annotations),
            "glass_annotation": str(args.glass_annotations),
            "results": results,
        }, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
