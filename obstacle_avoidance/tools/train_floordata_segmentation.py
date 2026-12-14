"""基于 datasets/floordata 完成语义分割算法对比选型与最优模型完整训练。"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
from pathlib import Path
import random
import sys
from time import perf_counter

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import COMBINED_DATASET_DIR, DEV_DIR, DEVICE, SEMANTIC_ARCHITECTURE, resolve_project_path
from segmentation.architectures import (
    ARCHITECTURE_DESCRIPTIONS,
    SUPPORTED_ARCHITECTURES,
    build_segmentation_model,
)
from segmentation.floordata import (
    FLOORDATA_CLASSES,
    FLOORDATA_DISPLAY_NAMES,
    FLOORDATA_TO_RUNTIME_IDS,
    KEY_AVOIDANCE_CLASS_IDS,
    FloordataSample,
    _augment_underwater_pair,
    build_multi_source_temporal_split,
    compute_log_class_weights,
    discover_floordata_samples,
    load_dataset_source_map,
    preprocess_bgr_to_tensor,
    rasterize_labelme_json,
    render_floordata_overlay,
)


class _CachedFloordataDataset(Dataset):
    """Low-RAM dataset: compressed PNG mask bytes in RAM (~10 MB) + fast on-demand SSD image reads."""

    def __init__(
        self,
        samples: list[FloordataSample],
        mask_png_cache: dict[str, np.ndarray],
        *,
        augment: bool = False,
        max_rotation_deg: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.samples = samples
        self.mask_png_cache = mask_png_cache
        self.augment = augment
        self.max_rotation_deg = float(max_rotation_deg)
        self.seed = seed
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        sample = self.samples[idx]
        img = cv2.imread(str(sample.image_path), cv2.IMREAD_COLOR)
        if img is None:
            raise OSError(f"Cannot read {sample.image_path}")
        mask = cv2.imdecode(self.mask_png_cache[sample.stem], cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise RuntimeError(f"Failed to decode cached mask for {sample.stem}")
        if self.augment:
            rng = random.Random((self.seed + 1) * 100003 + self._epoch * 4099 + idx * 131)
            img, mask = _augment_underwater_pair(
                img, mask, rng, max_rotation_deg=self.max_rotation_deg
            )
        return (
            preprocess_bgr_to_tensor(img),
            torch.from_numpy(np.ascontiguousarray(mask, dtype=np.int64)),
            sample.stem,
        )


class _CompositeSegLoss(nn.Module):
    """Class-balanced Cross-Entropy + Multi-Class Soft Dice Loss for imbalanced underwater scenes."""

    def __init__(
        self,
        class_weights: torch.Tensor,
        *,
        ce_weight: float = 0.65,
        dice_weight: float = 0.35,
        aux_weight: float = 0.20,
        label_smoothing: float = 0.02,
    ) -> None:
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
        self.ce_weight = float(ce_weight)
        self.dice_weight = float(dice_weight)
        self.aux_weight = float(aux_weight)

    def _soft_dice_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        num_classes = logits.shape[1]
        probs = logits.float().softmax(dim=1)
        one_hot = F.one_hot(targets.clamp(0, num_classes - 1), num_classes=num_classes)
        one_hot = one_hot.permute(0, 3, 1, 2).float()
        dims = (0, 2, 3)
        inter = (probs * one_hot).sum(dim=dims)
        denom = probs.sum(dim=dims) + one_hot.sum(dim=dims)
        present = one_hot.sum(dim=dims) > 0
        dice = (2.0 * inter + 1.0) / (denom + 1.0)
        if present.any():
            return 1.0 - dice[present].mean()
        return 1.0 - dice.mean()

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        aux_logits: torch.Tensor | None = None,
    ) -> torch.Tensor:
        loss = self.ce_weight * self.ce(logits.float(), targets) + self.dice_weight * self._soft_dice_loss(
            logits, targets
        )
        if aux_logits is not None and self.aux_weight > 0.0:
            loss = loss + self.aux_weight * self.ce(aux_logits.float(), targets)
        return loss


class _ModelEMA:
    """Exponential Moving Average of model weights for smoother generalization."""

    def __init__(self, model: nn.Module, decay: float = 0.992) -> None:
        self.ema = copy.deepcopy(model).eval()
        self.decay = float(decay)
        for param in self.ema.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module, step: int) -> None:
        d = min(self.decay, (1.0 + step) / (10.0 + step))
        ema_sd = self.ema.state_dict()
        src_sd = model.state_dict()
        for key, ema_val in ema_sd.items():
            src_val = src_sd[key].detach()
            if ema_val.dtype.is_floating_point:
                ema_val.mul_(d).add_(src_val, alpha=1.0 - d)
            else:
                ema_val.copy_(src_val)


def _init_swanlab_optional(project: str, run_name: str, config: dict):
    """Optional SwanLab monitoring with local -> offline -> disabled graceful fallback."""
    try:
        import swanlab
    except Exception:
        return None
    for mode in ("local", "offline"):
        try:
            return swanlab.init(project=project, experiment_name=run_name, config=config, mode=mode)
        except Exception:
            continue
    return None


def _compute_metrics_from_confmat(conf_12: np.ndarray) -> dict:
    """Compute 12-class macro mIoU, key-class mIoU, mapped 3-class mIoU, and obstacle F1."""
    num_c = conf_12.shape[0]
    tp = np.diag(conf_12).astype(np.float64)
    fp = conf_12.sum(axis=0).astype(np.float64) - tp
    fn = conf_12.sum(axis=1).astype(np.float64) - tp
    union = tp + fp + fn
    iou = np.where(union > 0, tp / np.maximum(union, 1.0), np.nan)
    precision = np.where((tp + fp) > 0, tp / np.maximum(tp + fp, 1.0), np.nan)
    recall = np.where((tp + fn) > 0, tp / np.maximum(tp + fn, 1.0), np.nan)
    f1 = np.where((2 * tp + fp + fn) > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1.0), np.nan)

    valid_12 = ~np.isnan(iou)
    miou_12 = float(np.nanmean(iou)) if valid_12.any() else 0.0
    gt_present = conf_12.sum(axis=1) > 0
    miou_gt_present = float(np.nanmean(iou[gt_present])) if gt_present.any() else 0.0
    key_ious = [float(iou[i]) for i in KEY_AVOIDANCE_CLASS_IDS if not np.isnan(iou[i])]
    miou_key = float(np.mean(key_ious)) if key_ious else 0.0
    pixel_acc = float(tp.sum() / max(float(conf_12.sum()), 1.0))

    # Collapse 12x12 confusion matrix into runtime 3x3 (background, glass, obstacle).
    rt_map = np.asarray(FLOORDATA_TO_RUNTIME_IDS, dtype=np.int64)
    conf_3 = np.zeros((3, 3), dtype=np.int64)
    for r in range(num_c):
        for c in range(num_c):
            conf_3[rt_map[r], rt_map[c]] += int(conf_12[r, c])
    tp3 = np.diag(conf_3).astype(np.float64)
    fp3 = conf_3.sum(axis=0).astype(np.float64) - tp3
    fn3 = conf_3.sum(axis=1).astype(np.float64) - tp3
    union3 = tp3 + fp3 + fn3
    iou3 = np.where(union3 > 0, tp3 / np.maximum(union3, 1.0), np.nan)
    miou_3 = float(np.nanmean(iou3))
    glass_p = float(tp3[1] / max(tp3[1] + fp3[1], 1.0))
    glass_r = float(tp3[1] / max(tp3[1] + fn3[1], 1.0))
    glass_f1 = float(2.0 * tp3[1] / max(2.0 * tp3[1] + fp3[1] + fn3[1], 1.0))
    obs_p = float(tp3[2] / max(tp3[2] + fp3[2], 1.0))
    obs_r = float(tp3[2] / max(tp3[2] + fn3[2], 1.0))
    obs_f1 = float(2.0 * tp3[2] / max(2.0 * tp3[2] + fp3[2] + fn3[2], 1.0))

    per_class = {}
    for idx, name in enumerate(FLOORDATA_CLASSES):
        per_class[name] = {
            "iou": None if np.isnan(iou[idx]) else round(float(iou[idx]), 4),
            "precision": None if np.isnan(precision[idx]) else round(float(precision[idx]), 4),
            "recall": None if np.isnan(recall[idx]) else round(float(recall[idx]), 4),
            "f1": None if np.isnan(f1[idx]) else round(float(f1[idx]), 4),
            "gt_pixels": int(conf_12[idx].sum()),
        }

    selection_score = 0.45 * miou_12 + 0.35 * miou_key + 0.20 * miou_3
    return {
        "selection_score": round(selection_score, 4),
        "miou_12": round(miou_12, 4),
        "miou_gt_present": round(miou_gt_present, 4),
        "miou_key": round(miou_key, 4),
        "miou_3": round(miou_3, 4),
        "pixel_acc": round(pixel_acc, 4),
        "runtime3_iou": {
            "background": round(float(iou3[0]), 4),
            "glass": round(float(iou3[1]), 4),
            "obstacle": round(float(iou3[2]), 4),
        },
        "glass_precision": round(glass_p, 4),
        "glass_recall": round(glass_r, 4),
        "glass_f1": round(glass_f1, 4),
        "obstacle_precision": round(obs_p, 4),
        "obstacle_recall": round(obs_r, 4),
        "obstacle_f1": round(obs_f1, 4),
        "per_class": per_class,
    }


@torch.inference_mode()
def evaluate_model(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    *,
    num_classes: int = len(FLOORDATA_CLASSES),
    use_amp: bool = True,
    tta_flip: bool = False,
) -> dict:
    """Evaluate segmentation model on validation loader using exact GPU confusion matrix."""
    model.eval()
    conf = torch.zeros(num_classes * num_classes, dtype=torch.int64, device=device)
    for imgs, masks, _ in val_loader:
        imgs = imgs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        with torch.autocast("cuda", enabled=use_amp and device.type == "cuda"):
            logits = model(imgs)
            if tta_flip:
                probs = logits.float().softmax(dim=1)
                logits_f = model(torch.flip(imgs, dims=[3]))
                probs_f = torch.flip(logits_f.float().softmax(dim=1), dims=[3])
                preds = (0.5 * (probs + probs_f)).argmax(dim=1)
            else:
                preds = logits.argmax(dim=1)
        flat = masks.reshape(-1) * num_classes + preds.reshape(-1)
        conf += torch.bincount(flat, minlength=num_classes * num_classes)
    return _compute_metrics_from_confmat(conf.cpu().numpy().reshape(num_classes, num_classes))


@torch.inference_mode()
def benchmark_inference(
    model: nn.Module,
    device: torch.device,
    *,
    height: int = 480,
    width: int = 640,
    warmup: int = 20,
    iters: int = 80,
) -> dict:
    """Measure single-frame 640x480 FP16 & FP32 latency, FPS, params, and peak VRAM."""
    model.eval()
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    x = torch.randn(1, 3, height, width, device=device)

    def _measure(amp_enabled: bool) -> tuple[float, float]:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            for _ in range(warmup):
                with torch.autocast("cuda", enabled=amp_enabled):
                    _ = model(x)
            torch.cuda.synchronize(device)
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            start_ev.record()
            for _ in range(iters):
                with torch.autocast("cuda", enabled=amp_enabled):
                    _ = model(x)
            end_ev.record()
            torch.cuda.synchronize(device)
            ms = float(start_ev.elapsed_time(end_ev)) / iters
            vram = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2)
            return ms, vram
        for _ in range(5):
            _ = model(x)
        t0 = perf_counter()
        for _ in range(15):
            _ = model(x)
        return (perf_counter() - t0) * 1000.0 / 15.0, 0.0

    fp16_ms, fp16_vram = _measure(amp_enabled=device.type == "cuda")
    fp32_ms, _ = _measure(amp_enabled=False)
    return {
        "params_m": round(params_m, 2),
        "fp16_ms": round(fp16_ms, 2),
        "fp16_fps": round(1000.0 / max(fp16_ms, 1e-6), 1),
        "fp32_ms": round(fp32_ms, 2),
        "fp32_fps": round(1000.0 / max(fp32_ms, 1e-6), 1),
        "peak_infer_vram_mb": round(fp16_vram, 1),
    }


def _plot_training_curves(history: list[dict], out_path: Path, title: str) -> None:
    """Render a clean training curve dashboard PNG using OpenCV (zero matplotlib dependency)."""
    if not history:
        return
    w, h = 960, 420
    canvas = np.full((h, w, 3), (20, 24, 30), dtype=np.uint8)
    cv2.putText(canvas, title, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 242, 248), 1, cv2.LINE_AA)

    def _draw_panel(x0: int, y0: int, pw: int, ph: int, panel_title: str, series: list[tuple[str, list[float], tuple[int, int, int]]], ymin: float, ymax: float):
        cv2.rectangle(canvas, (x0, y0), (x0 + pw, y0 + ph), (32, 38, 46), -1)
        cv2.rectangle(canvas, (x0, y0), (x0 + pw, y0 + ph), (70, 80, 95), 1)
        cv2.putText(canvas, panel_title, (x0 + 8, y0 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (215, 224, 234), 1, cv2.LINE_AA)
        for g in range(5):
            frac = g / 4.0
            gy = int(round(y0 + ph - frac * ph))
            cv2.line(canvas, (x0, gy), (x0 + pw, gy), (48, 55, 66), 1)
            val = ymin + frac * (ymax - ymin)
            cv2.putText(canvas, f"{val:.2f}", (x0 - 42, gy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (165, 175, 190), 1, cv2.LINE_AA)
        n_pts = max(len(s[1]) for s in series)
        lx = x0 + 8
        for name, vals, color in series:
            if len(vals) >= 2:
                pts = []
                for idx, v in enumerate(vals):
                    px = int(round(x0 + (idx / max(n_pts - 1, 1)) * (pw - 1)))
                    norm_y = (v - ymin) / max(ymax - ymin, 1e-6)
                    py = int(round(y0 + ph - np.clip(norm_y, 0.0, 1.0) * (ph - 1)))
                    pts.append([px, py])
                cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, color, 2, cv2.LINE_AA)
            cv2.rectangle(canvas, (lx, y0 + ph + 10), (lx + 10, y0 + ph + 20), color, -1)
            cv2.putText(canvas, name, (lx + 14, y0 + ph + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (215, 222, 230), 1, cv2.LINE_AA)
            (tw, _), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)
            lx += tw + 26

    losses = [row["train_loss"] for row in history]
    max_loss = max(losses) * 1.1 if losses else 2.0
    _draw_panel(
        56, 62, 400, 310,
        "Train Loss",
        [("train_loss", losses, (95, 195, 255))],
        0.0, max(0.5, max_loss),
    )
    _draw_panel(
        526, 62, 410, 310,
        "Validation mIoU",
        [
            ("mIoU_12", [row["miou_12"] for row in history], (95, 255, 160)),
            ("mIoU_key", [row["miou_key"] for row in history], (90, 225, 255)),
            ("mIoU_3", [row["miou_3"] for row in history], (235, 130, 255)),
            ("obs_IoU", [row["obstacle_iou"] for row in history], (45, 120, 255)),
        ],
        0.0, 1.0,
    )
    cv2.imwrite(str(out_path), canvas)


def _plot_benchmark_chart(results: list[dict], out_path: Path, dataset_label: str = "Combined Underwater") -> None:
    """Render a side-by-side comparison bar chart for the candidate architectures."""
    if not results:
        return
    w, h = 980, 420
    canvas = np.full((h, w, 3), (20, 24, 30), dtype=np.uint8)
    cv2.putText(
        canvas,
        f"{dataset_label} 12-Class Semantic Segmentation Benchmark (RTX 5060)",
        (16, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (235, 242, 248),
        1,
        cv2.LINE_AA,
    )
    # Left: accuracy bars; Right: FP16 FPS bars.
    n = len(results)
    row_h = 72
    y_start = 66
    metrics_spec = [
        ("miou_12", "mIoU-12", (95, 255, 160)),
        ("miou_key", "mIoU-Key", (90, 225, 255)),
        ("obstacle_iou", "Obs-IoU", (45, 120, 255)),
    ]
    for idx, res in enumerate(results):
        yb = y_start + idx * row_h
        arch = res["architecture"]
        cv2.putText(canvas, arch, (14, yb + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (235, 240, 246), 1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            f"{res['inference']['params_m']:.1f}M | {res['inference']['fp16_ms']:.1f}ms ({res['inference']['fp16_fps']:.0f} FPS)",
            (14, yb + 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (175, 188, 204),
            1,
            cv2.LINE_AA,
        )
        bx0 = 230
        bar_max_w = 340
        for m_idx, (m_key, m_lbl, col) in enumerate(metrics_spec):
            val = res["best_val"]["runtime3_iou"]["obstacle"] if m_key == "obstacle_iou" else res["best_val"][m_key]
            by = yb + m_idx * 17
            cv2.rectangle(canvas, (bx0, by), (bx0 + bar_max_w, by + 12), (40, 46, 56), -1)
            bw = int(round(bar_max_w * np.clip(val, 0.0, 1.0)))
            cv2.rectangle(canvas, (bx0, by), (bx0 + bw, by + 12), col, -1)
            cv2.putText(
                canvas,
                f"{m_lbl}: {val * 100:.1f}%",
                (bx0 + bar_max_w + 8, by + 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                col,
                1,
                cv2.LINE_AA,
            )
        # Speed bar on right
        sx0 = 700
        smax = 240
        fps = res["inference"]["fp16_fps"]
        max_fps = max(r["inference"]["fp16_fps"] for r in results) * 1.15
        cv2.rectangle(canvas, (sx0, yb + 12), (sx0 + smax, yb + 34), (40, 46, 56), -1)
        sw = int(round(smax * min(fps / max(max_fps, 1.0), 1.0)))
        cv2.rectangle(canvas, (sx0, yb + 12), (sx0 + sw, yb + 34), (220, 150, 255), -1)
        cv2.putText(
            canvas,
            f"{fps:.0f} FPS ({res['inference']['fp16_ms']:.1f}ms)",
            (sx0 + 6, yb + 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (20, 24, 30) if sw > 120 else (235, 240, 248),
            1,
            cv2.LINE_AA,
        )
    cv2.imwrite(str(out_path), canvas)


@torch.inference_mode()
def _save_validation_overlays(
    model: nn.Module,
    val_samples: list[FloordataSample],
    mask_png_cache: dict[str, np.ndarray],
    device: torch.device,
    out_dir: Path,
    max_samples: int = 10,
    val_samples_by_source: dict[str, list[FloordataSample]] | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    if not val_samples:
        return
    selected: list[tuple[FloordataSample, str]] = []
    if val_samples_by_source and len(val_samples_by_source) > 1:
        per_src = max(2, max_samples // len(val_samples_by_source))
        for src_name, src_list in val_samples_by_source.items():
            if not src_list:
                continue
            idxs = np.linspace(0, len(src_list) - 1, min(per_src, len(src_list)), dtype=int)
            for idx in idxs:
                selected.append((src_list[int(idx)], src_name))
    else:
        idxs = np.linspace(0, len(val_samples) - 1, min(max_samples, len(val_samples)), dtype=int)
        selected = [(val_samples[int(idx)], "") for idx in idxs]

    for sample, src_name in selected:
        img = cv2.imread(str(sample.image_path), cv2.IMREAD_COLOR)
        gt = cv2.imdecode(mask_png_cache[sample.stem], cv2.IMREAD_GRAYSCALE)
        if img is None or gt is None:
            continue
        tensor = preprocess_bgr_to_tensor(img).unsqueeze(0).to(device)
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            pred = model(tensor).argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
        tag = f" ({src_name[:10]})" if src_name else ""
        gt_vis = render_floordata_overlay(img, gt, title=f"GT | {sample.stem}{tag}")
        pred_vis = render_floordata_overlay(img, pred, title=f"PRED | {sample.stem}{tag}")
        triptych = np.hstack((img, gt_vis, pred_vis))
        cv2.imwrite(str(out_dir / f"{sample.stem}_val.png"), triptych)


def train_single_architecture(
    architecture: str,
    *,
    train_samples: list[FloordataSample],
    val_samples: list[FloordataSample],
    mask_png_cache: dict[str, np.ndarray],
    class_weights: np.ndarray,
    output_dir: Path,
    epochs: int,
    batch_size: int,
    grad_accum_steps: int = 1,
    lr: float,
    backbone_lr_scale: float,
    weight_decay: float,
    use_ema: bool,
    seed: int,
    device: torch.device,
    run_tag: str,
    dataset_label: str = "datasets/floordata",
    val_samples_by_source: dict[str, list[FloordataSample]] | None = None,
    init_checkpoint: Path | None = None,
    max_rotation_deg: float = 0.0,
) -> dict:
    """Train one candidate architecture end-to-end and return best validation + speed summary."""
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    train_ds = _CachedFloordataDataset(
        train_samples,
        mask_png_cache,
        augment=True,
        max_rotation_deg=max_rotation_deg,
        seed=seed,
    )
    val_ds = _CachedFloordataDataset(val_samples, mask_png_cache, augment=False, seed=seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=0, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=0, pin_memory=False)

    model = build_segmentation_model(
        architecture,
        num_classes=len(FLOORDATA_CLASSES),
        pretrained=(init_checkpoint is None),
    ).to(device)
    if init_checkpoint is not None:
        init_payload = torch.load(init_checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(init_payload["model"], strict=True)
        print(f"  [热启动] 已加载阶段一权重: {init_checkpoint}", flush=True)
    # Default differential LR: pretrained backbone slower, new decoder faster.
    enc_params = list(model.encoder_parameters())
    dec_params = list(model.decoder_parameters())
    eff_backbone_scale = 0.5 if architecture == "sctnet_s" else backbone_lr_scale
    param_groups = [
        {"params": enc_params, "lr": lr * eff_backbone_scale},
        {"params": dec_params, "lr": lr},
    ]
    optimizer = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
    grad_accum_steps = max(1, int(grad_accum_steps))
    steps_per_epoch = max(1, len(train_loader) // grad_accum_steps)
    usable_micro_batches = steps_per_epoch * grad_accum_steps
    total_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = max(1, min(steps_per_epoch * 2, total_steps // 10))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    cw_tensor = torch.as_tensor(class_weights, dtype=torch.float32, device=device)
    criterion = _CompositeSegLoss(cw_tensor)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    ema = _ModelEMA(model, decay=0.992) if use_ema else None

    swan_run = _init_swanlab_optional(
        "obstacle_avoidance_floordata_seg",
        f"{run_tag}_{architecture}",
        {
            "architecture": architecture,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "backbone_lr_scale": eff_backbone_scale,
            "use_ema": use_ema,
            "train_count": len(train_samples),
            "val_count": len(val_samples),
        },
    )

    history: list[dict] = []
    best_score = -1.0
    best_metrics: dict = {}
    best_epoch = 0
    best_ckpt_path = output_dir / "best.pt"
    global_step = 0
    t_start = perf_counter()

    print(
        f"\n[训练启动] 架构={architecture} ({ARCHITECTURE_DESCRIPTIONS[architecture]}) | "
        f"epochs={epochs}, bs={batch_size}x{grad_accum_steps} (eff={batch_size * grad_accum_steps}), "
        f"lr={lr}, ema={use_ema}, rot={max_rotation_deg:.1f}deg",
        flush=True,
    )
    if init_checkpoint is not None:
        init_metrics = evaluate_model(model, val_loader, device, use_amp=True, tta_flip=False)
        best_score = init_metrics["selection_score"]
        best_metrics = init_metrics
        best_epoch = 0
        torch.save(
            {
                "architecture": architecture,
                "class_names": list(FLOORDATA_CLASSES),
                "runtime_class_map": list(FLOORDATA_TO_RUNTIME_IDS),
                "dataset": dataset_label,
                "epoch": 0,
                "selection_score": best_score,
                "val_metrics": init_metrics,
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            },
            best_ckpt_path,
        )
        print(
            f"  [{architecture}] ep 00 (init) | mIoU12={init_metrics['miou_12']:.4f} "
            f"mIoUKey={init_metrics['miou_key']:.4f} mIoU3={init_metrics['miou_3']:.4f} "
            f"ObsIoU={init_metrics['runtime3_iou']['obstacle']:.4f}",
            flush=True,
        )
    for epoch in range(1, epochs + 1):
        train_ds.set_epoch(epoch)
        model.train()
        loss_sum = 0.0
        n_batches = 0
        ep_t0 = perf_counter()
        optimizer.zero_grad(set_to_none=True)
        for micro_idx, (imgs, masks, _) in enumerate(train_loader, start=1):
            if micro_idx > usable_micro_batches:
                break
            imgs = imgs.to(device, non_blocking=False)
            masks = masks.to(device, non_blocking=False)
            with torch.autocast("cuda", enabled=device.type == "cuda"):
                logits, aux = model(imgs, return_aux=True)
                raw_loss = criterion(logits, masks, aux)
                loss = raw_loss / float(grad_accum_steps)
            scaler.scale(loss).backward()
            loss_sum += float(raw_loss.item())
            n_batches += 1
            if micro_idx % grad_accum_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= old_scale:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if ema is not None:
                    ema.update(model, global_step)

        train_loss = loss_sum / max(n_batches, 1)
        eval_net = ema.ema if (ema is not None and (epoch >= 4 or init_checkpoint is not None)) else model
        val_metrics = evaluate_model(eval_net, val_loader, device, use_amp=True, tta_flip=False)
        ep_sec = perf_counter() - ep_t0

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "lr_head": round(float(optimizer.param_groups[1]["lr"]), 6),
            "selection_score": val_metrics["selection_score"],
            "miou_12": val_metrics["miou_12"],
            "miou_key": val_metrics["miou_key"],
            "miou_3": val_metrics["miou_3"],
            "obstacle_iou": val_metrics["runtime3_iou"]["obstacle"],
            "glass_iou": val_metrics["runtime3_iou"]["glass"],
            "pixel_acc": val_metrics["pixel_acc"],
            "epoch_sec": round(ep_sec, 2),
        }
        history.append(row)
        if swan_run is not None:
            try:
                import swanlab
                swanlab.log(row, step=epoch)
            except Exception:
                pass

        improved = val_metrics["selection_score"] > best_score
        if improved:
            best_score = val_metrics["selection_score"]
            best_metrics = val_metrics
            best_epoch = epoch
            torch.save(
                {
                    "architecture": architecture,
                    "class_names": list(FLOORDATA_CLASSES),
                    "runtime_class_map": list(FLOORDATA_TO_RUNTIME_IDS),
                    "dataset": dataset_label,
                    "epoch": epoch,
                    "selection_score": best_score,
                    "val_metrics": val_metrics,
                    "model": {k: v.detach().cpu() for k, v in eval_net.state_dict().items()},
                },
                best_ckpt_path,
            )

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs or improved:
            mark = " *BEST*" if improved else ""
            print(
                f"  [{architecture}] ep {epoch:02d}/{epochs:02d} ({ep_sec:4.1f}s) | "
                f"loss={train_loss:.4f} | mIoU12={val_metrics['miou_12']:.4f} "
                f"mIoUKey={val_metrics['miou_key']:.4f} mIoU3={val_metrics['miou_3']:.4f} "
                f"ObsIoU={val_metrics['runtime3_iou']['obstacle']:.4f}{mark}",
                flush=True,
            )

    train_wall_sec = perf_counter() - t_start
    # Reload best weights for final TTA evaluation, speed benchmark, and qualitative validation overlays.
    best_payload = torch.load(best_ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(best_payload["model"], strict=True)
    model.to(device).eval()
    best_val_tta = evaluate_model(model, val_loader, device, use_amp=True, tta_flip=True)
    best_val_by_source: dict[str, dict] = {}
    best_val_tta_by_source: dict[str, dict] = {}
    if val_samples_by_source:
        for src_name, src_samples in val_samples_by_source.items():
            if not src_samples:
                continue
            src_ds = _CachedFloordataDataset(src_samples, mask_png_cache, augment=False, seed=seed)
            src_loader = DataLoader(src_ds, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=0, pin_memory=False)
            best_val_by_source[src_name] = evaluate_model(model, src_loader, device, use_amp=True, tta_flip=False)
            best_val_tta_by_source[src_name] = evaluate_model(model, src_loader, device, use_amp=True, tta_flip=True)
    infer_stats = benchmark_inference(model, device)

    (output_dir / "history.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in history) + "\n",
        encoding="utf-8",
    )
    _plot_training_curves(history, output_dir / "training_curves.png", f"{architecture} | 12-Class Training")
    _save_validation_overlays(
        model,
        val_samples,
        mask_png_cache,
        device,
        output_dir / "val_samples",
        max_samples=10,
        val_samples_by_source=val_samples_by_source,
    )

    summary = {
        "architecture": architecture,
        "description": ARCHITECTURE_DESCRIPTIONS[architecture],
        "dataset": dataset_label,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "train_wall_sec": round(train_wall_sec, 1),
        "checkpoint": str(best_ckpt_path),
        "best_val": best_metrics,
        "best_val_tta_flip": best_val_tta,
        "best_val_by_source": best_val_by_source,
        "best_val_tta_by_source": best_val_tta_by_source,
        "inference": infer_stats,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if swan_run is not None:
        try:
            swan_run.finish()
        except Exception:
            pass
    del model, optimizer, ema, best_payload
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


def _write_benchmark_markdown(
    results: list[dict],
    split_info: dict,
    winner: dict,
    out_path: Path,
    dataset_label: str = "datasets/floordata",
) -> None:
    lines = [
        "# 水下多源语义分割算法对比选型报告",
        "",
        f"- 数据集：`{dataset_label}`（共 `{split_info['train_count'] + split_info['val_count']}` 帧，12 类语义分割）",
        f"- 划分方式：`{split_info['strategy']}`（防时序泄漏），训练集 `{split_info['train_count']}` 帧 / 验证集 `{split_info['val_count']}` 帧（`{split_info['val_ratio_actual'] * 100:.1f}%`，验证块 `{split_info['val_block_ids']}`）",
    ]
    if split_info.get("by_source"):
        for src_name, src_info in split_info["by_source"].items():
            lines.append(
                f"  - 来源 `{src_name}`：训练 `{src_info['train_count']}` 帧 / 验证 `{src_info['val_count']}` 帧"
                f"（`{src_info['val_ratio_actual'] * 100:.1f}%`，验证块 `{src_info['val_block_ids']}`）"
            )
    lines.extend(
        [
            "- 并行实时预算：与 LiteAnyStereo V2-M 深度分支并行（~40 ms），要求分割分支 FP16 延迟显著低于 25 ms（> 40 FPS）",
            "",
            "## 候选算法总体对比表",
            "",
            "| 排名 | 算法架构 | 参数量 | FP16 延迟 (FPS) | 12类 mIoU | 关键6类 mIoU | 3类避障 mIoU | 玻璃 IoU | 障碍物 IoU / F1 | TTA mIoU-12 | 综合得分 |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for rank, res in enumerate(results, start=1):
        bv = res["best_val"]
        inf = res["inference"]
        tta12 = res["best_val_tta_flip"]["miou_12"]
        lines.append(
            f"| {rank} | `{res['architecture']}` | {inf['params_m']:.2f}M | "
            f"{inf['fp16_ms']:.2f} ms ({inf['fp16_fps']:.0f}) | "
            f"{bv['miou_12'] * 100:.2f}% | {bv['miou_key'] * 100:.2f}% | {bv['miou_3'] * 100:.2f}% | "
            f"{bv['runtime3_iou']['glass'] * 100:.2f}% | "
            f"{bv['runtime3_iou']['obstacle'] * 100:.2f}% / {bv['obstacle_f1'] * 100:.2f}% | "
            f"{tta12 * 100:.2f}% | **{res['rank_score']:.4f}** |"
        )

    source_names = list((split_info.get("by_source") or {}).keys())
    if source_names:
        lines.extend(["", "## 分数据来源验证指标对比", ""])
        for src_name in source_names:
            lines.extend(
                [
                    f"### 来源：`{src_name}`",
                    "",
                    "| 算法架构 | 出现类 mIoU | 3类避障 mIoU | 玻璃 IoU / F1 | 障碍物 IoU / F1 | 像素准确率 |",
                    "| --- | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for res in results:
                sm = (res.get("best_val_by_source") or {}).get(src_name)
                if not sm:
                    continue
                lines.append(
                    f"| `{res['architecture']}` | {sm['miou_gt_present'] * 100:.2f}% | "
                    f"{sm['miou_3'] * 100:.2f}% | "
                    f"{sm['runtime3_iou']['glass'] * 100:.2f}% / {sm['glass_f1'] * 100:.2f}% | "
                    f"{sm['runtime3_iou']['obstacle'] * 100:.2f}% / {sm['obstacle_f1'] * 100:.2f}% | "
                    f"{sm['pixel_acc'] * 100:.2f}% |"
                )
            lines.append("")

    lines.extend(
        [
            "## 选型结论",
            "",
            f"- **推荐并选中架构**：`{winner['architecture']}`（{winner['description']}）",
            f"- **核心依据**：在防时序泄漏的连续块验证集上取得最高综合精度（12类 mIoU `{winner['best_val']['miou_12'] * 100:.2f}%`、关键6类 mIoU `{winner['best_val']['miou_key'] * 100:.2f}%`、3类避障 mIoU `{winner['best_val']['miou_3'] * 100:.2f}%`、障碍物 F1 `{winner['best_val']['obstacle_f1'] * 100:.2f}%`），同时在 RTX 5060 上 `640×480` FP16 推理仅 `{winner['inference']['fp16_ms']:.2f} ms`（`{winner['inference']['fp16_fps']:.0f} FPS`），完全隐藏在 LiteAnyStereo V2-M（~40 ms）的并行计算窗口内。",
        ]
    )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("benchmark", "train", "aggregate"), default="benchmark")
    parser.add_argument("--dataset-dir", type=Path, default=resolve_project_path(COMBINED_DATASET_DIR))
    parser.add_argument("--output-dir", type=Path, default=resolve_project_path(DEV_DIR) / "combined_seg_benchmark")
    parser.add_argument("--architectures", type=str, default=",".join(SUPPORTED_ARCHITECTURES))
    parser.add_argument("--architecture", type=str, default=SEMANTIC_ARCHITECTURE)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--no-cudnn-benchmark", action="store_true", default=False)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--backbone-lr-scale", type=float, default=0.25)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--use-ema", action="store_true", default=False)
    parser.add_argument("--init-checkpoint", type=Path, default=None)
    parser.add_argument("--aug-rotation-deg", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=DEVICE)
    args = parser.parse_args()

    device = torch.device(args.device if (args.device.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = not args.no_cudnn_benchmark
    args.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        dataset_label = str(args.dataset_dir.resolve().relative_to(PROJECT_ROOT.resolve())).replace("\\", "/")
    except ValueError:
        dataset_label = str(args.dataset_dir)

    if args.mode == "aggregate":
        arch_list = [tok.strip() for tok in args.architectures.split(",") if tok.strip()]
        split_path = args.output_dir / "split.json"
        if split_path.is_file():
            split_info = json.loads(split_path.read_text(encoding="utf-8"))
        else:
            samples = discover_floordata_samples(args.dataset_dir)
            source_map = load_dataset_source_map(args.dataset_dir)
            split_info = build_multi_source_temporal_split(samples, source_map, val_ratio=0.20, target_blocks=24)
            split_path.write_text(json.dumps(split_info, indent=2, ensure_ascii=False), encoding="utf-8")
        results = []
        for arch in arch_list:
            s_path = args.output_dir / arch / "summary.json"
            if not s_path.is_file():
                raise FileNotFoundError(f"Missing summary for {arch}: {s_path}")
            res = json.loads(s_path.read_text(encoding="utf-8"))
            lat_ms = res["inference"]["fp16_ms"]
            speed_penalty = max(0.0, (lat_ms - 25.0) / 100.0)
            res["rank_score"] = round(float(res["best_val"]["selection_score"] - speed_penalty), 4)
            results.append(res)
        results.sort(key=lambda r: r["rank_score"], reverse=True)
        winner = results[0]
        bench_payload = {
            "dataset": dataset_label,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
            "epochs_per_model": int(results[0].get("epochs", args.epochs)),
            "use_ema": bool(args.use_ema),
            "aug_rotation_deg": float(args.aug_rotation_deg),
            "split": {
                "strategy": split_info["strategy"],
                "train_count": split_info["train_count"],
                "val_count": split_info["val_count"],
                "val_block_ids": split_info["val_block_ids"],
                "by_source": {
                    k: {
                        "train_count": v["train_count"],
                        "val_count": v["val_count"],
                        "val_block_ids": v["val_block_ids"],
                    }
                    for k, v in (split_info.get("by_source") or {}).items()
                },
            },
            "winner_architecture": winner["architecture"],
            "results": results,
        }
        (args.output_dir / "benchmark_summary.json").write_text(
            json.dumps(bench_payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        _write_benchmark_markdown(
            results,
            split_info,
            winner,
            args.output_dir / "benchmark_report.md",
            dataset_label=dataset_label,
        )
        _plot_benchmark_chart(results, args.output_dir / "benchmark_chart.png", dataset_label=Path(dataset_label).name)
        print("\n[算法对比汇总完成] 排名：", flush=True)
        for rank, r in enumerate(results, start=1):
            print(
                f"  #{rank} {r['architecture']:20s} | mIoU12={r['best_val']['miou_12']*100:5.2f}% | "
                f"mIoUKey={r['best_val']['miou_key']*100:5.2f}% | mIoU3={r['best_val']['miou_3']*100:5.2f}% | "
                f"ObsIoU={r['best_val']['runtime3_iou']['obstacle']*100:5.2f}% | "
                f"FP16={r['inference']['fp16_ms']:5.2f}ms ({r['inference']['fp16_fps']:5.1f} FPS) | "
                f"rank={r['rank_score']:.4f}",
                flush=True,
            )
        return

    print(f"[加载数据] 扫描 {args.dataset_dir} ...", flush=True)
    samples = discover_floordata_samples(args.dataset_dir)
    source_map = load_dataset_source_map(args.dataset_dir)
    split_info = build_multi_source_temporal_split(samples, source_map, val_ratio=0.20, target_blocks=24)
    (args.output_dir / "split.json").write_text(
        json.dumps(split_info, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    sample_map = {s.stem: s for s in samples}
    train_samples = [sample_map[stem] for stem in split_info["train_stems"]]
    val_samples = [sample_map[stem] for stem in split_info["val_stems"]]
    val_samples_by_source: dict[str, list[FloordataSample]] = {}
    if split_info.get("by_source"):
        for src_name, src_info in split_info["by_source"].items():
            val_samples_by_source[src_name] = [sample_map[stem] for stem in src_info["val_stems"]]

    print(f"[预热缓存] 光栅化 {len(samples)} 帧多边形掩膜到紧凑 PNG 字节缓存 ...", flush=True)
    t_cache = perf_counter()
    mask_png_cache: dict[str, np.ndarray] = {}
    cache_bytes = 0
    train_hist = np.zeros(len(FLOORDATA_CLASSES), dtype=np.int64)
    train_stem_set = set(split_info["train_stems"])
    for sample in samples:
        if not sample.image_path.is_file():
            raise OSError(f"Missing image: {sample.image_path}")
        mask = rasterize_labelme_json(sample.json_path)
        ok, buf = cv2.imencode(".png", mask)
        if not ok:
            raise RuntimeError(f"Failed to encode mask for {sample.stem}")
        mask_png_cache[sample.stem] = buf
        cache_bytes += int(buf.nbytes)
        if sample.stem in train_stem_set:
            train_hist += np.bincount(mask.reshape(-1), minlength=len(FLOORDATA_CLASSES))
    class_weights = compute_log_class_weights(train_hist, min_weight=0.5, max_weight=4.0)
    print(
        f"[缓存完成] 耗时 {perf_counter() - t_cache:.1f}s | 掩膜缓存={cache_bytes / (1024**2):.1f} MB | "
        f"strategy={split_info['strategy']} | train={len(train_samples)} val={len(val_samples)} | "
        f"类别权重={dict(zip(FLOORDATA_DISPLAY_NAMES, [round(float(w), 2) for w in class_weights]))}",
        flush=True,
    )

    if args.mode == "benchmark":
        arch_list = [tok.strip() for tok in args.architectures.split(",") if tok.strip()]
        results: list[dict] = []
        for arch in arch_list:
            res = train_single_architecture(
                arch,
                train_samples=train_samples,
                val_samples=val_samples,
                mask_png_cache=mask_png_cache,
                class_weights=class_weights,
                output_dir=args.output_dir / arch,
                epochs=args.epochs,
                batch_size=args.batch_size,
                grad_accum_steps=args.grad_accum_steps,
                lr=args.lr,
                backbone_lr_scale=args.backbone_lr_scale,
                weight_decay=args.weight_decay,
                use_ema=args.use_ema,
                seed=args.seed,
                device=device,
                run_tag="bench",
                dataset_label=dataset_label,
                val_samples_by_source=val_samples_by_source or None,
                max_rotation_deg=args.aug_rotation_deg,
            )
            # Real-time feasibility penalty only if FP16 latency exceeds 25ms parallel budget.
            lat_ms = res["inference"]["fp16_ms"]
            speed_penalty = max(0.0, (lat_ms - 25.0) / 100.0)
            res["rank_score"] = round(float(res["best_val"]["selection_score"] - speed_penalty), 4)
            results.append(res)

        results.sort(key=lambda r: r["rank_score"], reverse=True)
        winner = results[0]
        bench_payload = {
            "dataset": dataset_label,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
            "epochs_per_model": args.epochs,
            "use_ema": bool(args.use_ema),
            "aug_rotation_deg": float(args.aug_rotation_deg),
            "split": {
                "strategy": split_info["strategy"],
                "train_count": split_info["train_count"],
                "val_count": split_info["val_count"],
                "val_block_ids": split_info["val_block_ids"],
                "by_source": {
                    k: {
                        "train_count": v["train_count"],
                        "val_count": v["val_count"],
                        "val_block_ids": v["val_block_ids"],
                    }
                    for k, v in (split_info.get("by_source") or {}).items()
                },
            },
            "winner_architecture": winner["architecture"],
            "results": results,
        }
        (args.output_dir / "benchmark_summary.json").write_text(
            json.dumps(bench_payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        _write_benchmark_markdown(
            results,
            split_info,
            winner,
            args.output_dir / "benchmark_report.md",
            dataset_label=dataset_label,
        )
        _plot_benchmark_chart(results, args.output_dir / "benchmark_chart.png", dataset_label=Path(dataset_label).name)
        print("\n[算法对比完成] 排名汇总：", flush=True)
        for rank, r in enumerate(results, start=1):
            print(
                f"  #{rank} {r['architecture']:20s} | mIoU12={r['best_val']['miou_12']*100:5.2f}% | "
                f"mIoUKey={r['best_val']['miou_key']*100:5.2f}% | mIoU3={r['best_val']['miou_3']*100:5.2f}% | "
                f"ObsIoU={r['best_val']['runtime3_iou']['obstacle']*100:5.2f}% | "
                f"FP16={r['inference']['fp16_ms']:5.2f}ms ({r['inference']['fp16_fps']:5.1f} FPS) | "
                f"rank={r['rank_score']:.4f}",
                flush=True,
            )
    else:
        summary = train_single_architecture(
            args.architecture,
            train_samples=train_samples,
            val_samples=val_samples,
            mask_png_cache=mask_png_cache,
            class_weights=class_weights,
            output_dir=args.output_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum_steps=args.grad_accum_steps,
            lr=args.lr,
            backbone_lr_scale=args.backbone_lr_scale,
            weight_decay=args.weight_decay,
            use_ema=args.use_ema,
            seed=args.seed,
            device=device,
            run_tag="final",
            dataset_label=dataset_label,
            val_samples_by_source=val_samples_by_source or None,
            init_checkpoint=args.init_checkpoint,
            max_rotation_deg=args.aug_rotation_deg,
        )
        print("\n[完整训练完成] 最优模型评估摘要：", flush=True)
        print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
