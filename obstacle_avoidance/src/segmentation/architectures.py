"""Multi-architecture real-time semantic segmentation model zoo and unified runtime segmenter."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from segmentation.base import LEGACY_3CLASS_NAMES, SemanticResult
from segmentation.floordata import (
    FLOORDATA_CLASSES,
    FLOORDATA_TO_RUNTIME_IDS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    preprocess_bgr_to_tensor,
)
from segmentation.sctnet import SctnetSegmenter, build_sctnet


from config import (
    PROJECT_ROOT as ROOT,
    SCTNET_ADE_WEIGHTS_PATH,
    SEMANTIC_MODEL_PATH,
    resolve_project_path,
)

DEFAULT_SCTNET_ADE_WEIGHTS = resolve_project_path(SCTNET_ADE_WEIGHTS_PATH)
DEFAULT_SEGMENTATION_CHECKPOINT = resolve_project_path(SEMANTIC_MODEL_PATH)

SUPPORTED_ARCHITECTURES: tuple[str, ...] = (
    "sctnet_s",
    "mobilenetv4_fpn",
    "pvt_v2_b2_segformer",
    "convnext_tiny_fpn",
)

ARCHITECTURE_DESCRIPTIONS: dict[str, str] = {
    "sctnet_s": "SCTNet-S (AAAI 2024 单分支实时 CNN + DAPPM, ADE20K 预训练)",
    "mobilenetv4_fpn": "MobileNetV4-Conv-Medium (ECCV 2024) + PPM-FPN 轻量多尺度解码器",
    "pvt_v2_b2_segformer": "PVT-v2-B2 (层次化视觉 Transformer) + SegFormer All-MLP 解码器",
    "convnext_tiny_fpn": "ConvNeXt-Tiny (ImageNet-22k->1k 纯卷积骨干) + PPM-FPN 多尺度解码器",
}


class _ConvBNAct(nn.Sequential):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        padding: int = 1,
        groups: int = 1,
    ) -> None:
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel_size, padding=padding, groups=groups, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )


class _PyramidPoolingModule(nn.Module):
    """Lightweight Pyramid Pooling Module for underwater global scene context."""

    def __init__(self, in_ch: int, out_ch: int, bins: tuple[int, ...] = (1, 2, 3, 6)) -> None:
        super().__init__()
        mid_ch = max(32, out_ch // len(bins))
        self.stages = nn.ModuleList(
            [
                nn.Sequential(
                    nn.AdaptiveAvgPool2d(bin_size),
                    nn.Conv2d(in_ch, mid_ch, 1, bias=False),
                    nn.BatchNorm2d(mid_ch),
                    nn.SiLU(inplace=True),
                )
                for bin_size in bins
            ]
        )
        self.bottleneck = _ConvBNAct(in_ch + mid_ch * len(bins), out_ch, kernel_size=3, padding=1)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        h, w = feat.shape[-2:]
        pyramids = [feat]
        for stage in self.stages:
            pooled = stage(feat)
            pyramids.append(F.interpolate(pooled, size=(h, w), mode="bilinear", align_corners=False))
        return self.bottleneck(torch.cat(pyramids, dim=1))


class TimmPpmFpnSegmenter(nn.Module):
    """Timm multi-scale encoder + PPM + FPN decoder with auxiliary 1/16 deep supervision."""

    def __init__(
        self,
        backbone_name: str,
        num_classes: int,
        *,
        pretrained: bool = True,
        out_indices: tuple[int, ...] | None = None,
        fpn_dim: int = 160,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        kwargs = {"pretrained": pretrained, "features_only": True}
        if out_indices is not None:
            kwargs["out_indices"] = out_indices
        self.encoder = timm.create_model(backbone_name, **kwargs)
        channels = list(self.encoder.feature_info.channels())
        if len(channels) != 4:
            raise ValueError(f"Expected 4 encoder stages, got {channels}")

        self.ppm = _PyramidPoolingModule(channels[3], fpn_dim)
        self.laterals = nn.ModuleList(
            [_ConvBNAct(ch, fpn_dim, kernel_size=1, padding=0) for ch in channels[:3]]
        )
        self.fpn_convs = nn.ModuleList(
            [_ConvBNAct(fpn_dim, fpn_dim, kernel_size=3, padding=1) for _ in range(3)]
        )
        self.fuse = nn.Sequential(
            _ConvBNAct(fpn_dim * 4, fpn_dim, kernel_size=3, padding=1),
            nn.Dropout2d(dropout),
            _ConvBNAct(fpn_dim, fpn_dim, kernel_size=3, padding=1),
        )
        self.classifier = nn.Conv2d(fpn_dim, num_classes, kernel_size=1)
        self.aux_head = nn.Sequential(
            _ConvBNAct(channels[2], fpn_dim // 2, kernel_size=3, padding=1),
            nn.Dropout2d(dropout),
            nn.Conv2d(fpn_dim // 2, num_classes, kernel_size=1),
        )

    def encoder_parameters(self):
        return self.encoder.parameters()

    def decoder_parameters(self):
        for name, param in self.named_parameters():
            if not name.startswith("encoder."):
                yield param

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        input_hw = x.shape[-2:]
        c2, c3, c4, c5 = self.encoder(x)
        p5 = self.ppm(c5)
        p4 = self.fpn_convs[2](
            self.laterals[2](c4) + F.interpolate(p5, size=c4.shape[-2:], mode="bilinear", align_corners=False)
        )
        p3 = self.fpn_convs[1](
            self.laterals[1](c3) + F.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False)
        )
        p2 = self.fpn_convs[0](
            self.laterals[0](c2) + F.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False)
        )
        target_hw = p2.shape[-2:]
        merged = torch.cat(
            (
                p2,
                F.interpolate(p3, size=target_hw, mode="bilinear", align_corners=False),
                F.interpolate(p4, size=target_hw, mode="bilinear", align_corners=False),
                F.interpolate(p5, size=target_hw, mode="bilinear", align_corners=False),
            ),
            dim=1,
        )
        logits = self.classifier(self.fuse(merged))
        logits = F.interpolate(logits, size=input_hw, mode="bilinear", align_corners=False)
        if return_aux:
            aux = F.interpolate(self.aux_head(c4), size=input_hw, mode="bilinear", align_corners=False)
            return logits, aux
        return logits


class PvtSegFormerSegmenter(nn.Module):
    """PVT-v2-B2 hierarchical Vision Transformer encoder + SegFormer All-MLP multi-scale decoder."""

    def __init__(
        self,
        backbone_name: str = "pvt_v2_b2.in1k",
        num_classes: int = 12,
        *,
        pretrained: bool = True,
        embed_dim: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.encoder = timm.create_model(backbone_name, pretrained=pretrained, features_only=True)
        channels = list(self.encoder.feature_info.channels())
        if len(channels) != 4:
            raise ValueError(f"Expected 4 PVT-v2 stages, got {channels}")
        self.proj_layers = nn.ModuleList(
            [nn.Conv2d(ch, embed_dim, kernel_size=1, bias=False) for ch in channels]
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(embed_dim * 4, embed_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.GELU(),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.GELU(),
            nn.Dropout2d(dropout),
        )
        self.classifier = nn.Conv2d(embed_dim, num_classes, kernel_size=1)
        self.aux_head = nn.Sequential(
            _ConvBNAct(channels[2], embed_dim // 2, kernel_size=3, padding=1),
            nn.Dropout2d(dropout),
            nn.Conv2d(embed_dim // 2, num_classes, kernel_size=1),
        )

    def encoder_parameters(self):
        return self.encoder.parameters()

    def decoder_parameters(self):
        for name, param in self.named_parameters():
            if not name.startswith("encoder."):
                yield param

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        input_hw = x.shape[-2:]
        feats = self.encoder(x)
        target_hw = feats[0].shape[-2:]
        projected = [
            F.interpolate(proj(feat), size=target_hw, mode="bilinear", align_corners=False)
            for proj, feat in zip(self.proj_layers, feats)
        ]
        fused = self.fuse(torch.cat(projected, dim=1))
        logits = F.interpolate(self.classifier(fused), size=input_hw, mode="bilinear", align_corners=False)
        if return_aux:
            aux = F.interpolate(self.aux_head(feats[2]), size=input_hw, mode="bilinear", align_corners=False)
            return logits, aux
        return logits


class SctnetWrapper(nn.Module):
    """Official SCTNet-S wrapper with matching ADE20K pretrained initialization and uniform API."""

    def __init__(
        self,
        num_classes: int = 12,
        *,
        pretrained: bool = True,
        ade_weights_path: Path | None = DEFAULT_SCTNET_ADE_WEIGHTS,
    ) -> None:
        super().__init__()
        self.net = build_sctnet(num_classes)
        if pretrained and ade_weights_path is not None and Path(ade_weights_path).is_file():
            payload = torch.load(ade_weights_path, map_location="cpu", weights_only=False)
            sd = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
            target = self.net.state_dict()
            matched = {
                k: v for k, v in sd.items() if k in target and target[k].shape == v.shape
            }
            self.net.load_state_dict(matched, strict=False)

    def encoder_parameters(self):
        for name, param in self.net.named_parameters():
            if name.startswith("backbone."):
                yield param

    def decoder_parameters(self):
        for name, param in self.net.named_parameters():
            if not name.startswith("backbone."):
                yield param

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        logits = self.net(x)
        if logits.shape[-2:] != x.shape[-2:]:
            logits = F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
        if return_aux:
            return logits, None
        return logits


def build_segmentation_model(
    architecture: str,
    num_classes: int = len(FLOORDATA_CLASSES),
    *,
    pretrained: bool = True,
) -> nn.Module:
    """Factory constructing one of the supported real-time segmentation architectures."""
    arch = str(architecture).strip().lower()
    if arch == "sctnet_s":
        return SctnetWrapper(num_classes=num_classes, pretrained=pretrained)
    if arch == "mobilenetv4_fpn":
        return TimmPpmFpnSegmenter(
            "mobilenetv4_conv_medium.e500_r256_in1k",
            num_classes=num_classes,
            pretrained=pretrained,
            out_indices=(1, 2, 3, 4),
            fpn_dim=128,
        )
    if arch == "pvt_v2_b2_segformer":
        return PvtSegFormerSegmenter(
            "pvt_v2_b2.in1k",
            num_classes=num_classes,
            pretrained=pretrained,
            embed_dim=256,
        )
    if arch == "convnext_tiny_fpn":
        return TimmPpmFpnSegmenter(
            "convnext_tiny.fb_in22k_ft_in1k",
            num_classes=num_classes,
            pretrained=pretrained,
            out_indices=(0, 1, 2, 3),
            fpn_dim=192,
        )
    raise ValueError(
        f"Unsupported architecture {architecture!r}; expected one of {SUPPORTED_ARCHITECTURES}"
    )


def _build_bgr_norm_conv_params() -> tuple[torch.Tensor, torch.Tensor]:
    """Build 1x1 Conv2d (3->3) weights/bias that convert BGR [0..255] to ImageNet-normalized RGB."""
    inv_std = 1.0 / np.asarray(IMAGENET_STD, dtype=np.float32)
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)
    weight = np.zeros((3, 3, 1, 1), dtype=np.float32)
    # RGB channel 0 <- BGR channel 2; RGB 1 <- BGR 1; RGB 2 <- BGR 0
    weight[0, 2, 0, 0] = inv_std[0]
    weight[1, 1, 0, 0] = inv_std[1]
    weight[2, 0, 0, 0] = inv_std[2]
    bias = (-mean * inv_std).astype(np.float32)
    return torch.from_numpy(weight), torch.from_numpy(bias)


def _build_runtime_map_conv_weight(
    runtime_class_map: np.ndarray | Sequence[int],
    num_runtime_classes: int = len(LEGACY_3CLASS_NAMES),
) -> torch.Tensor:
    """Build 1x1 Conv2d weight (num_runtime, num_full, 1, 1) summing fine-class probs into 3 runtime roles."""
    mapping = np.asarray(runtime_class_map, dtype=np.int64).reshape(-1)
    num_full = int(mapping.size)
    weight = np.zeros((num_runtime_classes, num_full, 1, 1), dtype=np.float32)
    for src_id, dst_id in enumerate(mapping):
        if 0 <= int(dst_id) < num_runtime_classes:
            weight[int(dst_id), src_id, 0, 0] = 1.0
    return torch.from_numpy(weight)


class _OnnxSafeAdaptiveAvgPool2d(nn.Module):
    """Exact ONNX/TensorRT-native drop-in for nn.AdaptiveAvgPool2d when H_in/W_in is not divisible."""

    def __init__(self, output_size: int | tuple[int | None, int | None]) -> None:
        super().__init__()
        if isinstance(output_size, int):
            self.output_size: tuple[int | None, int | None] = (output_size, output_size)
        else:
            self.output_size = (output_size[0], output_size[1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h_in = int(x.shape[2])
        w_in = int(x.shape[3])
        oh = h_in if self.output_size[0] is None else int(self.output_size[0])
        ow = w_in if self.output_size[1] is None else int(self.output_size[1])
        if oh == 1 and ow == 1:
            return x.mean(dim=(2, 3), keepdim=True)
        if h_in % oh == 0 and w_in % ow == 0:
            return F.avg_pool2d(x, kernel_size=(h_in // oh, w_in // ow), stride=(h_in // oh, w_in // ow))
        # Exact PyTorch AdaptiveAveragePooling start_index / end_index slicing -> Slice + ReduceMean + Concat
        row_pooled = []
        for i in range(oh):
            h0 = (i * h_in) // oh
            h1 = ((i + 1) * h_in + oh - 1) // oh
            row_pooled.append(x[:, :, h0:h1, :].mean(dim=2, keepdim=True))
        y = torch.cat(row_pooled, dim=2)
        if w_in % ow == 0:
            return F.avg_pool2d(y, kernel_size=(1, w_in // ow), stride=(1, w_in // ow))
        col_pooled = []
        for j in range(ow):
            w0 = (j * w_in) // ow
            w1 = ((j + 1) * w_in + ow - 1) // ow
            col_pooled.append(y[:, :, :, w0:w1].mean(dim=3, keepdim=True))
        return torch.cat(col_pooled, dim=3)


def _replace_adaptive_avg_pool2d_for_onnx(module: nn.Module) -> nn.Module:
    """Recursively replace nn.AdaptiveAvgPool2d with _OnnxSafeAdaptiveAvgPool2d on an export copy."""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.AdaptiveAvgPool2d):
            setattr(module, name, _OnnxSafeAdaptiveAvgPool2d(child.output_size))
        else:
            _replace_adaptive_avg_pool2d_for_onnx(child)
    return module


class ExportableSemanticModule(nn.Module):
    """ONNX / TensorRT-friendly semantic wrapper fusing BGR->RGB norm, 12->3 mapping, and argmax.

    Input:
      image_bgr: float32 NCHW tensor (1, 3, H, W) in BGR channel order, range [0, 255].
    Outputs (controlled by ``output_mode``):
      - ``"runtime3"``: ``(runtime_labels_u8, runtime_conf_f32)`` after fused 12->3 probability aggregation.
      - ``"raw"``: ``(raw_labels_u8, raw_conf_f32)`` over all checkpoint classes (e.g. 12 classes).
      - ``"both"``: ``(raw_labels_u8, raw_conf_f32, runtime_labels_u8, runtime_conf_f32)``.
    """

    def __init__(
        self,
        model: nn.Module,
        runtime_class_map: Sequence[int] | np.ndarray = FLOORDATA_TO_RUNTIME_IDS,
        *,
        output_mode: str = "runtime3",
        num_runtime_classes: int = len(LEGACY_3CLASS_NAMES),
    ) -> None:
        super().__init__()
        if output_mode not in {"runtime3", "raw", "both"}:
            raise ValueError(f"Unsupported output_mode {output_mode!r}; expected 'runtime3', 'raw', or 'both'")
        self.model = model
        self.output_mode = output_mode
        norm_w, norm_b = _build_bgr_norm_conv_params()
        self.register_buffer("bgr_norm_weight", norm_w)
        self.register_buffer("bgr_norm_bias", norm_b)
        map_w = _build_runtime_map_conv_weight(runtime_class_map, num_runtime_classes=num_runtime_classes)
        self.register_buffer("runtime_map_weight", map_w)

    def forward(self, image_bgr: torch.Tensor):
        rgb_norm = F.conv2d(image_bgr, self.bgr_norm_weight, self.bgr_norm_bias)
        logits = self.model(rgb_norm)
        if isinstance(logits, tuple):
            logits = logits[0]
        probs = F.softmax(logits.float(), dim=1)
        if self.output_mode == "raw":
            raw_conf = torch.clamp(torch.amax(probs, dim=1), 0.0, 1.0)
            raw_labels = torch.argmax(probs, dim=1).to(torch.uint8)
            return raw_labels, raw_conf
        grouped = F.conv2d(probs, self.runtime_map_weight)
        runtime_conf = torch.clamp(torch.amax(grouped, dim=1), 0.0, 1.0)
        runtime_labels = torch.argmax(grouped, dim=1).to(torch.uint8)
        if self.output_mode == "runtime3":
            return runtime_labels, runtime_conf
        raw_conf = torch.clamp(torch.amax(probs, dim=1), 0.0, 1.0)
        raw_labels = torch.argmax(probs, dim=1).to(torch.uint8)
        return raw_labels, raw_conf, runtime_labels, runtime_conf


class UnifiedSegmenter:
    """Inference adapter supporting all underwater architectures with GPU-fused pre/post-processing."""

    def __init__(
        self,
        checkpoint: Path | str,
        device: str = "cuda:0",
        half: bool = True,
        *,
        output_mode: str = "raw",
    ) -> None:
        if output_mode not in {"raw", "runtime3"}:
            raise ValueError(f"Unsupported output_mode {output_mode!r}; expected 'raw' or 'runtime3'")
        self.checkpoint_path = Path(checkpoint)
        self.device = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
        self.half = bool(half and self.device.startswith("cuda"))
        self.output_mode = output_mode
        payload = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)

        self.architecture = str(payload.get("architecture", "sctnet_s"))
        self.source_dataset: str | None = (
            str(payload["dataset"]) if payload.get("dataset") is not None else None
        )
        self.class_names: tuple[str, ...] = tuple(payload["class_names"])
        raw_map = payload.get("runtime_class_map")
        if raw_map is not None:
            self.runtime_class_map = np.asarray(raw_map, dtype=np.uint8)
        elif self.class_names == FLOORDATA_CLASSES:
            self.runtime_class_map = np.asarray(FLOORDATA_TO_RUNTIME_IDS, dtype=np.uint8)
        elif self.class_names == LEGACY_3CLASS_NAMES:
            self.runtime_class_map = np.arange(len(LEGACY_3CLASS_NAMES), dtype=np.uint8)
        else:
            self.runtime_class_map = np.arange(len(self.class_names), dtype=np.uint8)

        self.model = build_segmentation_model(
            self.architecture, num_classes=len(self.class_names), pretrained=False
        )
        state_dict = payload["model"]
        if self.architecture == "sctnet_s" and not any(k.startswith("net.") for k in state_dict):
            self.model.net.load_state_dict(state_dict, strict=True)
        else:
            self.model.load_state_dict(state_dict, strict=True)
        self.model.to(self.device).eval()

        # Pre-resident GPU constants for exact FP32 zero-CPU-copy preprocessing and 12->3 fusion.
        self._bgr_to_rgb_idx = torch.tensor([2, 1, 0], dtype=torch.long, device=self.device)
        self._mean_t = torch.from_numpy(
            np.asarray(IMAGENET_MEAN, dtype=np.float32).reshape(1, 3, 1, 1)
        ).to(self.device)
        self._std_t = torch.from_numpy(
            np.asarray(IMAGENET_STD, dtype=np.float32).reshape(1, 3, 1, 1)
        ).to(self.device)
        self._runtime_group_indices: tuple[torch.Tensor, ...] = tuple(
            torch.tensor(
                [src_id for src_id, dst_id in enumerate(self.runtime_class_map) if int(dst_id) == dst],
                dtype=torch.long,
                device=self.device,
            )
            for dst in range(len(LEGACY_3CLASS_NAMES))
        )
        self._pinned_input_buf: torch.Tensor | None = None
        self._pinned_shape: tuple[int, int] | None = None

    def _preprocess_bgr_gpu(self, image_bgr: np.ndarray) -> torch.Tensor:
        """Transfer uint8 BGR via pinned memory and fuse exact FP32 BGR->RGB + ImageNet norm on device."""
        h, w = image_bgr.shape[:2]
        if self.device.startswith("cuda"):
            if self._pinned_input_buf is None or self._pinned_shape != (h, w):
                self._pinned_input_buf = torch.empty((h, w, 3), dtype=torch.uint8, pin_memory=True)
                self._pinned_shape = (h, w)
            self._pinned_input_buf.numpy()[...] = image_bgr
            bgr_t = self._pinned_input_buf.to(self.device, non_blocking=True)
        else:
            bgr_t = torch.from_numpy(np.ascontiguousarray(image_bgr))
        rgb_nchw = bgr_t.index_select(2, self._bgr_to_rgb_idx).permute(2, 0, 1).unsqueeze(0).to(torch.float32)
        return ((rgb_nchw - self._mean_t) / self._std_t).contiguous()

    def _infer_probs_tensor(self, image_bgr: np.ndarray, *, tta_flip: bool = False) -> torch.Tensor:
        if image_bgr.ndim != 3 or image_bgr.shape[2] != 3 or image_bgr.dtype != np.uint8 or not image_bgr.size:
            raise ValueError("Expected H x W x 3 uint8 BGR image")
        tensor = self._preprocess_bgr_gpu(image_bgr)
        use_amp = self.half and self.device.startswith("cuda")
        with torch.inference_mode(), torch.autocast("cuda", enabled=use_amp):
            logits = self.model(tensor)
            if isinstance(logits, tuple):
                logits = logits[0]
            probs = logits.float().softmax(dim=1)
            if tta_flip:
                flipped_in = torch.flip(tensor, dims=[3])
                flipped_logits = self.model(flipped_in)
                if isinstance(flipped_logits, tuple):
                    flipped_logits = flipped_logits[0]
                flipped_probs = torch.flip(flipped_logits.float().softmax(dim=1), dims=[3])
                probs = 0.5 * (probs + flipped_probs)
        return probs

    def predict_full(
        self,
        image_bgr: np.ndarray,
        *,
        tta_flip: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict full-class semantic labels (H,W uint8), confidence (H,W float32), and probs (C,H,W)."""
        probs = self._infer_probs_tensor(image_bgr, tta_flip=tta_flip)
        with torch.inference_mode():
            confidence = torch.clamp(torch.amax(probs, dim=1), 0.0, 1.0)
            labels = torch.argmax(probs, dim=1).to(torch.uint8)
        return (
            labels[0].cpu().numpy(),
            confidence[0].cpu().numpy(),
            probs[0].cpu().numpy(),
        )

    def predict_runtime3(self, image_bgr: np.ndarray) -> SemanticResult:
        """Predict 3-class runtime SemanticResult (background, glass, obstacle) with GPU-fused 12->3 mapping."""
        probs = self._infer_probs_tensor(image_bgr, tta_flip=False)
        with torch.inference_mode():
            if self.class_names == LEGACY_3CLASS_NAMES:
                grouped = probs
            else:
                zero_plane = torch.zeros_like(probs[:, 0])
                grouped = torch.stack(
                    [
                        probs.index_select(1, grp).sum(dim=1) if grp.numel() > 0 else zero_plane
                        for grp in self._runtime_group_indices
                    ],
                    dim=1,
                )
            confidence = torch.clamp(torch.amax(grouped, dim=1), 0.0, 1.0)
            labels = torch.argmax(grouped, dim=1).to(torch.uint8)
        return SemanticResult(
            labels[0].cpu().numpy(),
            confidence[0].cpu().numpy(),
            class_names=LEGACY_3CLASS_NAMES,
        )

    def build_export_module(self, *, output_mode: str = "runtime3") -> ExportableSemanticModule:
        """Build an ONNX/TensorRT-exportable module fusing preprocessing, 12->3 mapping, and argmax."""
        export_backbone = _replace_adaptive_avg_pool2d_for_onnx(copy.deepcopy(self.model))
        return ExportableSemanticModule(
            export_backbone,
            self.runtime_class_map,
            output_mode=output_mode,
            num_runtime_classes=len(LEGACY_3CLASS_NAMES),
        ).to(self.device).eval()

    def __call__(self, image_bgr: np.ndarray) -> SemanticResult:
        """Return SemanticResult using GPU-fused preprocessing and argmax without downloading full probs."""
        if self.output_mode == "runtime3":
            return self.predict_runtime3(image_bgr)
        probs = self._infer_probs_tensor(image_bgr, tta_flip=False)
        with torch.inference_mode():
            confidence = torch.clamp(torch.amax(probs, dim=1), 0.0, 1.0)
            labels = torch.argmax(probs, dim=1).to(torch.uint8)
        return SemanticResult(
            labels[0].cpu().numpy(),
            confidence[0].cpu().numpy(),
            class_names=self.class_names,
        )


def load_segmenter(
    checkpoint: Path | str | None = None,
    device: str = "cuda:0",
    half: bool = True,
) -> UnifiedSegmenter | SctnetSegmenter:
    """Load either a multi-architecture underwater checkpoint or a legacy SCTNet checkpoint."""
    resolved = Path(checkpoint) if checkpoint is not None else DEFAULT_SEGMENTATION_CHECKPOINT
    payload = torch.load(resolved, map_location="cpu", weights_only=True)
    if "architecture" in payload or tuple(payload.get("class_names", ())) == FLOORDATA_CLASSES:
        return UnifiedSegmenter(resolved, device=device, half=half)
    return SctnetSegmenter(resolved, device=device, half=half)
