"""Comparison depth reconstruction module backed by NVlabs FoundationStereo."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from depth.geometry import shift_right_view_for_signed_disparity


DEFAULT_FOUNDATION_STEREO_REPO = "shriarul5273/FoundationStereo_models"
FOUNDATION_STEREO_VARIANTS: dict[str, tuple[str, str, str]] = {
    "standard": ("standard", "vits", "pretrained_models/11-33-40/model_best_bp2.pth"),
    "vits": ("standard", "vits", "pretrained_models/11-33-40/model_best_bp2.pth"),
    "foundation-stereo": ("standard", "vits", "pretrained_models/11-33-40/model_best_bp2.pth"),
    "large": ("large", "vitl", "pretrained_models/23-51-11/model_best_bp2.pth"),
    "vitl": ("large", "vitl", "pretrained_models/23-51-11/model_best_bp2.pth"),
    "foundation-stereo-large": ("large", "vitl", "pretrained_models/23-51-11/model_best_bp2.pth"),
}


def _pad_to_multiple(tensor, divis_by: int = 32):
    height, width = tensor.shape[-2:]
    pad_ht = (((height // divis_by) + 1) * divis_by - height) % divis_by
    pad_wd = (((width // divis_by) + 1) * divis_by - width) % divis_by
    pad = (pad_wd // 2, pad_wd - pad_wd // 2, pad_ht // 2, pad_ht - pad_ht // 2)
    if any(pad):
        import torch.nn.functional as F

        return F.pad(tensor, pad, mode="replicate"), pad
    return tensor, pad


def _unpad(tensor, pad: tuple[int, int, int, int]):
    left, right, top, bottom = pad
    height, width = tensor.shape[-2:]
    row_end = height - bottom if bottom > 0 else height
    col_end = width - right if right > 0 else width
    return tensor[..., top:row_end, left:col_end]


class FoundationStereoReconstructor:
    """FoundationStereo zero-shot depth reconstruction benchmark for evaluating LiteAnyStereo V2."""

    def __init__(
        self,
        *,
        variant: str = "standard",
        max_disp: int = 192,
        valid_iters: int = 32,
        shift_px: int = 0,
        mixed_precision: bool = True,
        low_memory: bool = False,
        device: str = "auto",
        hf_repo: str = DEFAULT_FOUNDATION_STEREO_REPO,
        hf_endpoint: str | None = None,
        checkpoint_path: str | Path | None = None,
        model: Any | None = None,
    ) -> None:
        if not isinstance(shift_px, int):
            raise ValueError("shift_px must be an integer")
        if not isinstance(max_disp, int) or max_disp <= 0:
            raise ValueError("max_disp must be a positive integer")
        if not isinstance(valid_iters, int) or valid_iters < 1:
            raise ValueError("valid_iters must be a positive integer")
        key = variant.lower()
        if key not in FOUNDATION_STEREO_VARIANTS:
            allowed = ", ".join(sorted(FOUNDATION_STEREO_VARIANTS))
            raise ValueError(
                f"Unsupported FoundationStereo variant {variant!r}; expected one of: {allowed}"
            )

        canonical_variant, vit_size, default_ckpt_file = FOUNDATION_STEREO_VARIANTS[key]
        self.variant = canonical_variant
        self.vit_size = vit_size
        self.max_disp = max_disp
        self.valid_iters = valid_iters
        self.shift_px = shift_px
        self.mixed_precision = bool(mixed_precision)
        self.low_memory = bool(low_memory)
        self.hf_repo = hf_repo
        self.hf_endpoint = hf_endpoint
        self.checkpoint_path = str(checkpoint_path) if checkpoint_path is not None else None

        if model is not None:
            self.device = "cpu" if device == "auto" else device
            self._model = model
            self._torch = None
            return

        if hf_endpoint and not os.environ.get("HF_ENDPOINT"):
            os.environ["HF_ENDPOINT"] = hf_endpoint

        try:
            import torch
        except ImportError as exc:
            raise ImportError(
                "FoundationStereoReconstructor requires PyTorch (torch) to be installed"
            ) from exc
        try:
            from stereo_matching.models.foundation_stereo import (
                FoundationStereoConfig,
                FoundationStereoModel,
            )
        except ImportError as exc:
            raise ImportError(
                "FoundationStereoReconstructor requires the 'stereo-matching' package "
                "(pip install stereo-matching einops timm omegaconf)"
            ) from exc

        self._torch = torch
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        ckpt_file = self.checkpoint_path
        if ckpt_file is None:
            from huggingface_hub import hf_hub_download

            ckpt_file = hf_hub_download(repo_id=self.hf_repo, filename=default_ckpt_file)
        self.checkpoint_path = str(ckpt_file)

        config = FoundationStereoConfig(
            variant=self.variant,
            vit_size=self.vit_size,
            hidden_dims=[128, 128, 128],
            max_disp=self.max_disp,
            mixed_precision=self.mixed_precision and self.device.startswith("cuda"),
            low_memory=self.low_memory,
        )
        config.vit_size = self.vit_size
        config.hidden_dims = [128, 128, 128]
        config.max_disp = self.max_disp

        built_model = FoundationStereoModel(config)
        try:
            raw = torch.load(self.checkpoint_path, map_location=self.device, weights_only=True)
        except Exception:
            raw = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        state = raw["model"] if (isinstance(raw, dict) and "model" in raw) else raw
        mapped_state = {f"net.{k.removeprefix('module.')}": v for k, v in state.items()}
        built_model.load_state_dict(mapped_state, strict=True)
        self._model = built_model.to(self.device).eval()

    def __call__(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        if left.shape != right.shape or left.ndim != 3 or left.shape[2] != 3:
            raise ValueError("Expected matching H x W x 3 uint8 BGR stereo views")
        shifted_right = shift_right_view_for_signed_disparity(right, self.shift_px)
        left_rgb = cv2.cvtColor(left, cv2.COLOR_BGR2RGB)
        right_rgb = cv2.cvtColor(shifted_right, cv2.COLOR_BGR2RGB)
        original_h, original_w = left.shape[:2]

        if self._torch is None:
            raw_disp = self._model(left_rgb, right_rgb, iters=self.valid_iters, test_mode=True)
            disparity = np.asarray(raw_disp, dtype=np.float32)
            if disparity.ndim == 4:
                disparity = disparity[0, 0]
            elif disparity.ndim == 3:
                disparity = disparity[0]
            if disparity.shape != (original_h, original_w):
                scale_x = original_w / disparity.shape[1]
                disparity = cv2.resize(
                    disparity, (original_w, original_h), interpolation=cv2.INTER_LINEAR
                ) * np.float32(scale_x)
            return (disparity - np.float32(self.shift_px)).astype(np.float32, copy=False)

        torch = self._torch
        left_t = (
            torch.as_tensor(left_rgb, device=self.device, dtype=torch.float32)
            .permute(2, 0, 1)
            .unsqueeze(0)
        )
        right_t = (
            torch.as_tensor(right_rgb, device=self.device, dtype=torch.float32)
            .permute(2, 0, 1)
            .unsqueeze(0)
        )
        left_t, pad = _pad_to_multiple(left_t, divis_by=32)
        right_t, _ = _pad_to_multiple(right_t, divis_by=32)

        with torch.inference_mode():
            prediction = self._model.net(
                left_t,
                right_t,
                iters=self.valid_iters,
                test_mode=True,
                low_memory=self.low_memory,
            )
            prediction = _unpad(prediction.float(), pad)
            if prediction.dim() == 4:
                disparity = prediction[0, 0]
            elif prediction.dim() == 3:
                disparity = prediction[0]
            else:
                disparity = prediction
            disparity_np = disparity.detach().cpu().numpy().astype(np.float32, copy=False)
        return (disparity_np - np.float32(self.shift_px)).astype(np.float32, copy=False)
