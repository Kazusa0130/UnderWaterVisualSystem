"""使用辅助稀疏多边形适配水池场景，忽略未标注区域。"""

import argparse
import json
from pathlib import Path
import random
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as functional

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
from segmentation.sctnet import (
    OBSTACLE_SOURCE_NAMES, TRAIN_NAMES, build_sctnet, image_tensor,
)

BACKGROUND_SOURCE_NAMES = frozenset({"wall", "floor_or_seabed", "water_background"})


def build_sparse_target_mask(shape, legacy_classes, legacy_polygons, glass_record=None, ignore_index=255):
    mask = np.full(shape, ignore_index, np.uint8)
    background_id = TRAIN_NAMES.index("background")
    glass_id = TRAIN_NAMES.index("glass")
    obstacle_id = TRAIN_NAMES.index("obstacle")
    for class_id, points in legacy_polygons:
        name = legacy_classes[class_id] if class_id < len(legacy_classes) else None
        if name in BACKGROUND_SOURCE_NAMES:
            cv2.fillPoly(mask, [np.asarray(points, np.int32)], background_id)
        elif class_id == ignore_index:
            cv2.fillPoly(mask, [np.asarray(points, np.int32)], ignore_index)
    if glass_record:
        for points in glass_record.get("background_polygons", ()):
            cv2.fillPoly(mask, [np.asarray(points, np.int32)], background_id)
        for points in glass_record.get("polygons", ()):
            cv2.fillPoly(mask, [np.asarray(points, np.int32)], glass_id)
        for points in glass_record.get("ignore_polygons", ()):
            cv2.fillPoly(mask, [np.asarray(points, np.int32)], ignore_index)
    for class_id, points in legacy_polygons:
        name = legacy_classes[class_id] if class_id < len(legacy_classes) else None
        if name in OBSTACLE_SOURCE_NAMES:
            cv2.fillPoly(mask, [np.asarray(points, np.int32)], obstacle_id)
    if glass_record:
        for points in glass_record.get("obstacle_polygons", ()):
            cv2.fillPoly(mask, [np.asarray(points, np.int32)], obstacle_id)
    return mask


def render_prediction_overlay(image, prediction):
    display = image.copy()
    palette = np.array([[0, 0, 0], [220, 70, 220], [40, 130, 255]], np.uint8)
    foreground = (prediction > 0) & (prediction < len(palette))
    display[foreground] = (
        image[foreground].astype(np.float32) * 0.55
        + palette[prediction[foreground]].astype(np.float32) * 0.45
    ).astype(np.uint8)
    return display


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--annotations", type=Path, default=ROOT / "config/pool_sparse_annotations.json",
                        help="legacy sparse polygons; only coral/rock/other_obstacle are used")
    parser.add_argument("--glass-annotations", type=Path,
                        default=ROOT / "config/obstacle_glass_annotations.json")
    parser.add_argument("--output", type=Path, default=ROOT / "dev/sctnet_obstacle_glass")
    parser.add_argument("--init-checkpoint", type=Path,
                        default=ROOT / "dev/sctnet_pool_training_v16/best.pt",
                        help="从已有 SCTNet 检查点迁移兼容层权重")
    parser.add_argument("--class-weights", default="1,5,5",
                        help="background,glass,obstacle 的损失权重")
    parser.add_argument("--crop-weights", default="0.25,0.40,0.35",
                        help="类别感知裁剪采样权重，顺序同 --class-weights")
    parser.add_argument("--selection", choices=("miou", "balanced"), default="balanced",
                        help="检查点选择方式")
    parser.add_argument("--validation-frames", default="",
                        help="把指定帧强制移入验证集，例如 2500；逗号分隔")
    parser.add_argument("--learning-rate", type=float, default=0.0002,
                        help="decoder 学习率")
    parser.add_argument("--backbone-lr-scale", type=float, default=1.0,
                        help="backbone 学习率相对 decoder 的比例；0 表示冻结 backbone")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("训练步数必须大于零")
    if args.output.exists():
        raise FileExistsError("Choose a new training output folder")

    def parse_weights(value, argument_name):
        try:
            weights = tuple(float(item) for item in value.split(","))
        except ValueError as error:
            raise ValueError(f"{argument_name} must be comma-separated positive numbers") from error
        if len(weights) != len(TRAIN_NAMES) or any(weight <= 0 for weight in weights):
            raise ValueError(f"{argument_name} must contain {len(TRAIN_NAMES)} positive numbers")
        return weights

    class_weights = parse_weights(args.class_weights, "--class-weights")
    crop_weights = parse_weights(args.crop_weights, "--crop-weights")
    if args.learning_rate <= 0 or args.backbone_lr_scale < 0:
        raise ValueError("Learning rate must be positive and backbone scale nonnegative")
    try:
        validation_frame_override = {
            int(item.strip()) for item in args.validation_frames.split(",") if item.strip()
        }
    except ValueError as error:
        raise ValueError("--validation-frames must contain comma-separated frame IDs") from error
    if any(frame_id < 0 for frame_id in validation_frame_override):
        raise ValueError("--validation-frames cannot contain negative frame IDs")
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    annotations = json.loads(args.annotations.read_text(encoding="utf-8"))
    glass_annotations = json.loads(args.glass_annotations.read_text(encoding="utf-8"))
    if not OBSTACLE_SOURCE_NAMES.issubset(annotations["classes"]) or annotations["ignore_index"] != 255:
        raise ValueError("Legacy annotations must contain foreground obstacle labels and ignore index 255")
    glass_frames = {record["frame"]: record for record in glass_annotations["frames"]}
    records = {record["frame"]: record for record in annotations["frames"] if record["polygons"]}
    for frame_id, record in glass_frames.items():
        records.setdefault(frame_id, {"frame": frame_id, "split": record["split"], "polygons": []})
    frame_ids = list(records)
    if len(frame_ids) != len(set(frame_ids)):
        raise ValueError("Each training frame must be unique")
    data = {"train": [], "val": [], "test": []}
    args.output.mkdir(parents=True)
    for frame_id, record in records.items():
        image = cv2.imread(str(ROOT / f"datasets/pool_sparse/frame_{frame_id:04d}.png"))
        if image is None:
            raise FileNotFoundError(f"Missing sampled frame {frame_id}")
        glass_record = glass_frames.get(frame_id)
        mask = build_sparse_target_mask(
            image.shape[:2],
            annotations["classes"],
            record["polygons"],
            glass_record=glass_record,
            ignore_index=annotations["ignore_index"],
        )
        cv2.imwrite(str(args.output / f"mask_{frame_id}.png"), mask)
        overlay = image.copy()
        palette = np.array([[180, 120, 40], [220, 70, 220], [40, 130, 255]], np.uint8)
        bg_mask = mask == 0
        overlay[bg_mask] = (image[bg_mask].astype(float) * 0.78 + palette[0] * 0.22).astype(np.uint8)
        foreground = (mask != 255) & (mask != 0)
        overlay[foreground] = (image[foreground].astype(float) * 0.45 + palette[mask[foreground]] * 0.55).astype(np.uint8)
        cv2.imwrite(str(args.output / f"labels_{frame_id}.png"), overlay)
        split = glass_frames.get(frame_id, {}).get("split", record["split"])
        split = "val" if frame_id in validation_frame_override else split
        if np.any(mask != 255):
            data[split].append((frame_id, image, mask))
    if any(not data[split] for split in ("train", "val", "test")):
        raise ValueError("Training, validation, and labeled test splits must all contain samples")
    for split, samples in data.items():
        classes = sorted({int(label) for _, _, mask in samples for label in np.unique(mask) if label != 255})
        print(f"{split}: {len(samples)} frames, labeled class ids={classes}", flush=True)
    class_count = len(TRAIN_NAMES)
    model = build_sctnet(class_count).cuda()
    if args.init_checkpoint is not None:
        init_payload = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
        source_state = init_payload["model"]
        compatible = {key: value for key, value in source_state.items()
                      if key in model.state_dict() and value.shape == model.state_dict()[key].shape}
        incompatible = model.load_state_dict(compatible, strict=False)
        allowed_missing = {"decoder.conv_seg.weight", "decoder.conv_seg.bias"}
        if set(incompatible.missing_keys) - allowed_missing:
            raise ValueError(f"Incomplete SCTNet initialization: {incompatible.missing_keys}")
        matched_keys = len(compatible)
        missing_keys = incompatible.missing_keys
        initialization = "compatible_sctnet_transfer_new_three_class_head"
    else:
        payload = torch.load(ROOT / "models/sctnet_s_ade.pth", map_location="cpu", weights_only=False)
        state = payload.get("state_dict", payload)
        state = {key.removeprefix("module.").replace("decode_head.", "decoder.")
                 : value for key, value in state.items()}
        matched = {key: value for key, value in state.items() if key in model.state_dict()
                   and value.shape == model.state_dict()[key].shape}
        incompatible = model.load_state_dict(matched, strict=False)
        allowed_missing = {"decoder.conv_seg.weight", "decoder.conv_seg.bias"}
        if set(incompatible.missing_keys) - allowed_missing:
            raise ValueError(f"Incomplete pretrained initialization: {incompatible.missing_keys}")
        matched_keys = len(matched)
        missing_keys = incompatible.missing_keys
        initialization = "ade20k_pretrained_scene_adaptation"
    if args.backbone_lr_scale == 0:
        for parameter in model.backbone.parameters():
            parameter.requires_grad_(False)
        parameter_groups = [{"params": model.decoder.parameters(), "lr": args.learning_rate}]
    else:
        parameter_groups = [
            {"params": model.backbone.parameters(),
             "lr": args.learning_rate * args.backbone_lr_scale},
            {"params": model.decoder.parameters(), "lr": args.learning_rate},
        ]
    optimizer = torch.optim.AdamW(parameter_groups, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda")
    weights = torch.tensor(class_weights, device="cuda")
    history = []
    best = -float("inf")
    best_val_loss = float("inf")
    for step in range(args.steps):
        model.train()
        for module in model.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                module.eval()
        _, image, mask = data["train"][step % len(data["train"])]
        if random.random() < 0.75:
            target_class = random.choices(range(class_count), weights=crop_weights, k=1)[0]
            class_mask = mask == target_class
            other_classes = (mask != 255) & ~class_mask
            near_other_classes = cv2.dilate(
                other_classes.astype(np.uint8), np.ones((21, 21), np.uint8), iterations=1,
            ).astype(bool)
            boundary_locations = np.argwhere(class_mask & near_other_classes)
            class_locations = np.argwhere(class_mask)
            locations = boundary_locations if boundary_locations.size and random.random() < 0.7 else class_locations
            if locations.size:
                center_y, center_x = locations[random.randrange(len(locations))]
                start_y = max(0, min(int(center_y) - 128, image.shape[0] - 256))
                start_x = max(0, min(int(center_x) - 160, image.shape[1] - 320))
                image = cv2.resize(image[start_y:start_y + 256, start_x:start_x + 320], (640, 480))
                mask = cv2.resize(mask[start_y:start_y + 256, start_x:start_x + 320], (640, 480), interpolation=cv2.INTER_NEAREST)
        if random.random() < 0.5:
            image, mask = np.fliplr(image).copy(), np.fliplr(mask).copy()
        if random.random() < 0.5:
            height, width = image.shape[:2]
            transform = cv2.getRotationMatrix2D((width / 2, height / 2), random.uniform(-20, 20), 1.0)
            image = cv2.warpAffine(image, transform, (width, height), borderMode=cv2.BORDER_REFLECT_101)
            mask = cv2.warpAffine(mask, transform, (width, height), flags=cv2.INTER_NEAREST,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=255)
        gain = random.uniform(0.8, 1.2)
        image = np.clip(image.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        tensor = image_tensor(image, "cuda")
        target = torch.from_numpy(mask.astype(np.int64)).unsqueeze(0).cuda()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(tensor)
            loss = functional.cross_entropy(logits.float(), target, weight=weights, ignore_index=255)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(optimizer)
        scaler.update()
        if step % 25 == 0 or step == args.steps - 1:
            model.eval()
            confusion = np.zeros((class_count, class_count), dtype=np.int64)
            validation_loss = 0.0
            validation_pixels = 0
            with torch.inference_mode():
                for _, val_image, val_mask in data["val"]:
                    val_logits = model(image_tensor(val_image, "cuda"))
                    prediction = val_logits.argmax(1)[0].cpu().numpy()
                    valid = val_mask != 255
                    val_target = torch.from_numpy(val_mask.astype(np.int64)).unsqueeze(0).cuda()
                    validation_loss += functional.cross_entropy(
                        val_logits.float(), val_target, ignore_index=255, reduction="sum").item()
                    validation_pixels += int(valid.sum())
                    confusion += np.bincount(
                        class_count * val_mask[valid].astype(int) + prediction[valid],
                        minlength=class_count ** 2,
                    ).reshape(class_count, class_count)
            validation_loss /= validation_pixels
            union = confusion.sum(0) + confusion.sum(1) - confusion.diagonal()
            iou = np.divide(confusion.diagonal(), union,
                            out=np.full(class_count, np.nan), where=union > 0)
            mean_iou = float(np.nanmean(iou))
            weakest_iou = float(np.nanmin(iou))
            selection_score = mean_iou if args.selection == "miou" else (
                0.5 * mean_iou + 0.5 * weakest_iou
            )
            record = {"step": step + 1, "loss": loss.item(), "sparse_val_miou": mean_iou,
                      "sparse_val_weakest_iou": weakest_iou,
                      "selection": args.selection, "selection_score": selection_score,
                      "sparse_val_loss": validation_loss,
                      "iou": {name: float(value) if np.isfinite(value) else None for name, value in zip(TRAIN_NAMES, iou)}}
            history.append(record)
            print(json.dumps(record), flush=True)
            if selection_score > best or (selection_score == best and validation_loss < best_val_loss):
                best = selection_score
                best_val_loss = validation_loss
                torch.save({"model": model.state_dict(), "class_names": list(TRAIN_NAMES),
                            "annotation_type": annotations["annotation_type"], "step": step + 1,
                            "selection": args.selection, "selection_score": selection_score},
                           args.output / "best.pt")
            (args.output / "history.json").write_text(json.dumps(history, indent=2))
    (args.output / "provenance.json").write_text(json.dumps({"annotations": annotations,
         "python": sys.executable, "torch_version": str(torch.__version__),
         "gpu": torch.cuda.get_device_name(0), "seed": 42, "steps": args.steps,
         "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
         "source_class_names": annotations["classes"],
         "trained_class_names": list(TRAIN_NAMES),
         "untrained_source_classes_mapped_to_ignore": [name for name in annotations["classes"]
                                                         if name not in TRAIN_NAMES],
         "pretrained_keys": matched_keys, "missing_keys": missing_keys,
         "training": "supervised sparse scene adaptation; not original teacher-distillation training",
         "initialization": initialization,
         "initial_checkpoint": str(args.init_checkpoint) if args.init_checkpoint else None,
         "validation_frame_override": sorted(validation_frame_override),
         "decoder_learning_rate": args.learning_rate,
         "backbone_learning_rate_scale": args.backbone_lr_scale,
         "validation": "sparse polygon-only scores; no independent domain accuracy claim",
         "best_checkpoint_selection": args.selection,
         "split_pixels": {split: {name: sum(int((mask == index).sum()) for _, _, mask in samples)
                                   for index, name in enumerate(TRAIN_NAMES)}
                          for split, samples in data.items()},
         "glass_annotations": glass_annotations,
         "semantic_targets": list(TRAIN_NAMES),
         "wall_and_pool_floor_semantics": "not trained or evaluated; generic background only",
         "augmentation": f"class-aware crops (background/glass/obstacle weights {','.join(map(str, crop_weights))}), boundary-biased sampling, horizontal flip, gain 0.8-1.2, rotation -20 to 20 degrees with ignored borders",
         "loss_class_weights": dict(zip(TRAIN_NAMES, class_weights)),
         "test_checkpoint": "best.pt loaded after training"}, indent=2))
    checkpoint = torch.load(args.output / "best.pt", map_location="cuda", weights_only=True)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    test_confusion = np.zeros((class_count, class_count), dtype=np.int64)
    per_frame = []
    with torch.inference_mode():
        for frame_id, val_image, _ in data["val"]:
            prediction = model(image_tensor(val_image, "cuda")).argmax(1)[0].cpu().numpy()
            cv2.imwrite(
                str(args.output / f"prediction_val_{frame_id:04d}.png"),
                render_prediction_overlay(val_image, prediction),
            )
        for frame_id, test_image, test_mask in data["test"]:
            prediction = model(image_tensor(test_image, "cuda")).argmax(1)[0].cpu().numpy()
            valid = test_mask != 255
            frame_confusion = np.bincount(
                class_count * test_mask[valid].astype(int) + prediction[valid],
                minlength=class_count ** 2,
            ).reshape(class_count, class_count)
            test_confusion += frame_confusion
            frame_union = frame_confusion.sum(0) + frame_confusion.sum(1) - frame_confusion.diagonal()
            frame_iou = np.divide(frame_confusion.diagonal(), frame_union,
                                  out=np.full(class_count, np.nan), where=frame_union > 0)
            per_frame.append({"frame": frame_id, "confusion": frame_confusion.tolist(),
                              "iou": {name: float(value) if np.isfinite(value) else None
                                      for name, value in zip(TRAIN_NAMES, frame_iou)}})
            cv2.imwrite(
                str(args.output / f"prediction_test_{frame_id:04d}.png"),
                render_prediction_overlay(test_image, prediction),
            )
    union = test_confusion.sum(0) + test_confusion.sum(1) - test_confusion.diagonal()
    test_iou = np.divide(test_confusion.diagonal(), union,
                         out=np.full(class_count, np.nan), where=union > 0)
    (args.output / "sparse_test_metrics.json").write_text(json.dumps({
        "metric_scope": "only manually selected sparse polygon pixels in held-out video segment; not whole-image or cross-session generalization",
        "checkpoint_step": checkpoint["step"],
        "evaluated_frames": [frame_id for frame_id, _, _ in data["test"]],
        "evaluation_note": annotations.get("evaluation_note", "Sparse assistant labels, not human ground truth"),
        "per_frame": per_frame,
        "test_class_pixels": {name: int(test_confusion[index].sum())
                              for index, name in enumerate(TRAIN_NAMES)},
        "iou": {name: float(value) if np.isfinite(value) else None for name, value in zip(TRAIN_NAMES, test_iou)},
        "confusion": test_confusion.tolist(),
    }, indent=2))


if __name__ == "__main__":
    main()
