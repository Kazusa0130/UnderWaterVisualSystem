"""Primary stereo depth estimation algorithm based on LiteAnyStereo V2 (default: LAS2-M)."""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np

from config import (
    LITEANYSTEREO_CHECKPOINT_PATH,
    LITEANYSTEREO_MODEL_SIZE,
    LITEANYSTEREO_REPO_DIR,
    LITEANYSTEREO_VERSION,
    resolve_project_path,
)
from depth.geometry import shift_right_view_for_signed_disparity


LITEANYSTEREO_LAS2_FILES: dict[str, str] = {
    "s": "LAS2_S.pth",
    "m": "LAS2_M.pth",
    "l": "LAS2_L.pth",
    "h": "LAS2_H.pth",
}
DEFAULT_LITEANYSTEREO_VERSION = LITEANYSTEREO_VERSION
DEFAULT_LITEANYSTEREO_SIZE = LITEANYSTEREO_MODEL_SIZE
DEFAULT_LITEANYSTEREO_REPO = resolve_project_path(LITEANYSTEREO_REPO_DIR)


class LiteAnyStereoMatcher:
    """Primary GPU stereo matcher wrapping LiteAnyStereo V2 (defaults to LAS2-M)."""

    def __init__(
        self,
        *,
        version: str = DEFAULT_LITEANYSTEREO_VERSION,
        model_size: str = DEFAULT_LITEANYSTEREO_SIZE,
        max_disp: int = 192,
        shift_px: int = 0,
        device: str = "auto",
        precision: str = "fp32",
        hf_repo: str = "tomtomtommi/LiteAnyStereoV2",
        hf_endpoint: str | None = None,
        checkpoint_path: str | Path | None = (
            resolve_project_path(LITEANYSTEREO_CHECKPOINT_PATH)
            if LITEANYSTEREO_CHECKPOINT_PATH is not None
            else None
        ),
        repo_dir: str | Path | None = None,
        model: Any | None = None,
    ) -> None:
        if not isinstance(shift_px, int):
            raise ValueError("shift_px must be an integer")
        if not isinstance(max_disp, int) or max_disp <= 0:
            raise ValueError("max_disp must be a positive integer")
        if precision not in {"fp32", "bf16", "fp16"}:
            raise ValueError("precision must be one of 'fp32', 'bf16', or 'fp16'")

        self.version = version.lower()
        self.model_size = (
            model_size.lower() if model_size is not None else DEFAULT_LITEANYSTEREO_SIZE
        )
        if self.version in {"2", "v2", "las2", "liteanystereov2"}:
            if self.model_size not in LITEANYSTEREO_LAS2_FILES:
                raise ValueError(
                    f"Unsupported LAS2 model_size {self.model_size!r}; choose from s, m, l, h"
                )
        self.max_disp = max_disp
        self.shift_px = shift_px
        self.precision = precision
        self.hf_repo = hf_repo
        self.hf_endpoint = hf_endpoint
        self.checkpoint_path = checkpoint_path
        self.repo_dir = Path(repo_dir) if repo_dir is not None else DEFAULT_LITEANYSTEREO_REPO

        if model is not None:
            self.device = "cpu" if device == "auto" else device
            self._model = model
            self._torch = None
            self._padder_cls = None
            return

        if hf_endpoint and not os.environ.get("HF_ENDPOINT"):
            os.environ["HF_ENDPOINT"] = hf_endpoint

        try:
            import torch
        except ImportError as exc:
            raise ImportError(
                "LiteAnyStereoMatcher requires PyTorch (torch) to be installed"
            ) from exc

        if not self.repo_dir.is_dir():
            raise FileNotFoundError(
                f"LiteAnyStereo source repository not found at {self.repo_dir}"
            )
        repo_str = str(self.repo_dir)
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)

        from core.models import build_model, load_model_weights
        from core.utils.utils import InputPadder

        self._torch = torch
        self._padder_cls = InputPadder
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        ckpt_file = checkpoint_path
        if ckpt_file is None:
            if self.version in {"2", "v2", "las2", "liteanystereov2"}:
                filename = LITEANYSTEREO_LAS2_FILES[self.model_size]
            else:
                filename = "LiteAnyStereo.pth"
            from huggingface_hub import hf_hub_download

            ckpt_file = hf_hub_download(repo_id=self.hf_repo, filename=filename)

        self.checkpoint_path = str(ckpt_file)
        torch_device = torch.device(self.device)
        built_model = build_model(
            self.version,
            fnet_pretrained=False,
            model_size=self.model_size if self.version != "las1" else None,
            max_disp=self.max_disp,
        )
        checkpoint = torch.load(self.checkpoint_path, map_location=torch_device)
        load_model_weights(built_model, checkpoint, strict=True)
        self._model = built_model.to(torch_device).eval()
        self._pinned_left: Any | None = None
        self._pinned_right: Any | None = None
        self._pinned_shape: tuple[int, int] | None = None
        self._bgr_to_rgb_idx = torch.tensor([2, 1, 0], dtype=torch.long, device=torch_device)

    def infer_disparity_tensor(self, left: np.ndarray, right: np.ndarray):
        """Run GPU-fused right-shift, BGR->RGB, padding, LiteAnyStereoV2, and shift subtraction.

        Returns a device ``(H, W)`` float32 disparity tensor when backed by PyTorch, or ``None``
        when a custom non-PyTorch mock ``model`` was injected.
        """
        if self._torch is None:
            return None
        if left.shape != right.shape or left.ndim != 3 or left.shape[2] != 3:
            raise ValueError("Expected matching H x W x 3 uint8 BGR stereo views")
        original_h, original_w = left.shape[:2]
        if abs(self.shift_px) >= original_w:
            raise ValueError(
                f"shift_px magnitude ({self.shift_px}) must be smaller than image width ({original_w})"
            )

        torch = self._torch
        F = torch.nn.functional

        if self.device.startswith("cuda"):
            if self._pinned_left is None or self._pinned_shape != (original_h, original_w):
                self._pinned_left = torch.empty((original_h, original_w, 3), dtype=torch.uint8, pin_memory=True)
                self._pinned_right = torch.empty((original_h, original_w, 3), dtype=torch.uint8, pin_memory=True)
                self._pinned_shape = (original_h, original_w)
            self._pinned_left.numpy()[...] = left
            self._pinned_right.numpy()[...] = right
            left_u8 = self._pinned_left.to(self.device, non_blocking=True)
            right_u8 = self._pinned_right.to(self.device, non_blocking=True)
        else:
            left_u8 = torch.from_numpy(np.ascontiguousarray(left))
            right_u8 = torch.from_numpy(np.ascontiguousarray(right))

        # Fused GPU BGR->RGB + contiguous NCHW float32 conversion + replicate border shift.
        left_t = left_u8.index_select(2, self._bgr_to_rgb_idx).permute(2, 0, 1).unsqueeze(0).to(torch.float32).contiguous()
        right_t = right_u8.index_select(2, self._bgr_to_rgb_idx).permute(2, 0, 1).unsqueeze(0).to(torch.float32).contiguous()
        if self.shift_px > 0:
            right_t = F.pad(right_t[:, :, :, self.shift_px :], (0, self.shift_px, 0, 0), mode="replicate")
        elif self.shift_px < 0:
            pad = -self.shift_px
            right_t = F.pad(right_t[:, :, :, : original_w - pad], (pad, 0, 0, 0), mode="replicate")

        needs_pad = (original_h % 32 != 0) or (original_w % 32 != 0)
        padder = self._padder_cls(left_t.shape, divis_by=32) if needs_pad else None
        if padder is not None:
            left_t, right_t = padder.pad(left_t, right_t)

        amp_dtype = None
        if self.device.startswith("cuda"):
            if self.precision == "bf16":
                amp_dtype = torch.bfloat16
            elif self.precision == "fp16":
                amp_dtype = torch.float16

        with torch.inference_mode():
            if amp_dtype is not None:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    prediction = self._model(
                        left_t, right_t, max_disp=self.max_disp, test_mode=True
                    )
            else:
                prediction = self._model(
                    left_t, right_t, max_disp=self.max_disp, test_mode=True
                )
            prediction = prediction.float()
            if padder is not None:
                prediction = padder.unpad(prediction)
            if prediction.dim() == 4:
                disparity = prediction[0, 0]
            elif prediction.dim() == 3:
                disparity = prediction[0]
            else:
                disparity = prediction
            if self.shift_px != 0:
                disparity = disparity - float(self.shift_px)
        return disparity

    def __call__(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        if left.shape != right.shape or left.ndim != 3 or left.shape[2] != 3:
            raise ValueError("Expected matching H x W x 3 uint8 BGR stereo views")
        original_h, original_w = left.shape[:2]

        if self._torch is None:
            shifted_right = shift_right_view_for_signed_disparity(right, self.shift_px)
            left_rgb = cv2.cvtColor(left, cv2.COLOR_BGR2RGB)
            right_rgb = cv2.cvtColor(shifted_right, cv2.COLOR_BGR2RGB)
            raw_disp = self._model(left_rgb, right_rgb, max_disp=self.max_disp, test_mode=True)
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

        disparity_t = self.infer_disparity_tensor(left, right)
        assert disparity_t is not None
        return disparity_t.detach().cpu().numpy().astype(np.float32, copy=False)

    def build_export_module(self, *, projector_module: Any | None = None):
        """Build an ONNX/TensorRT-friendly static-shape wrapper around LiteAnyStereoV2 + _project."""
        if self._torch is None:
            raise RuntimeError("Export requires a real PyTorch-backed LiteAnyStereoMatcher")
        return build_exportable_liteanystereo_module(
            self._model,
            max_disp=self.max_disp,
            shift_px=self.shift_px,
            projector_module=projector_module,
        )


def build_exportable_liteanystereo_module(
    model: Any,
    *,
    max_disp: int = 192,
    shift_px: int = 0,
    projector_module: Any | None = None,
):
    """Wrap LiteAnyStereoV2 with ONNX-native correlation & context upsampling + fused depth projection.

    Replaces ``Tensor.unfold`` (unsupported in TorchScript ONNX opset 17) and ``F.unfold`` with exact
    ONNX/TensorRT-native ``Slice+Mul+Mean+Concat`` and a fixed 3x3 identity ``Conv2d``.

    Inputs:
      left_bgr:  float32 NCHW tensor (1, 3, H, W) in BGR order, range [0, 255] (H, W divisible by 32)
      right_bgr: float32 NCHW tensor (1, 3, H, W) in BGR order, range [0, 255]
    Outputs:
      - If ``projector_module`` is provided: ``(disparity_px, depth_m, valid_mask)`` each ``(1, 1, H, W)``
      - Otherwise: ``disparity_px`` ``(1, 1, H, W)``
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class ExportableLiteAnyStereoDepthModule(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = model
            self.max_disp = int(max_disp)
            self.max_disp_quarter = int(max_disp) // 4
            self.shift_px = int(shift_px)
            self.projector = projector_module

            # Fixed 1x1 conv for BGR->RGB channel swap (0 custom ops in ONNX/TensorRT).
            swap_w = torch.zeros((3, 3, 1, 1), dtype=torch.float32)
            swap_w[0, 2, 0, 0] = 1.0
            swap_w[1, 1, 0, 0] = 1.0
            swap_w[2, 0, 0, 0] = 1.0
            self.register_buffer("bgr_to_rgb_weight", swap_w)

            # Fixed 3x3 identity Conv2d replacing F.unfold(kernel_size=3, padding=1) in context_upsample.
            unfold_w = torch.eye(9, dtype=torch.float32).reshape(9, 1, 3, 3)
            self.register_buffer("unfold_3x3_weight", unfold_w)

            # Precomputed disparity regression range [0 .. max_disp//4 - 1]
            disp_vals = torch.arange(0, self.max_disp_quarter, dtype=torch.float32).view(
                1, self.max_disp_quarter, 1, 1
            )
            self.register_buffer("disp_values", disp_vals)

        def _correlation_volume_onnx(self, left_feat: torch.Tensor, right_feat: torch.Tensor) -> torch.Tensor:
            d_max = self.max_disp_quarter
            w = right_feat.shape[3]
            padded_right = F.pad(right_feat, (d_max - 1, 0, 0, 0), mode="constant", value=0.0)
            slices = []
            for d in range(d_max):
                start = d_max - 1 - d
                r_shifted = padded_right[:, :, :, start : start + w]
                slices.append((left_feat * r_shifted).mean(dim=1, keepdim=True))
            return torch.cat(slices, dim=1)

        def _context_upsample_onnx(self, depth_low: torch.Tensor, up_weights: torch.Tensor) -> torch.Tensor:
            unfolded = F.conv2d(depth_low, self.unfold_3x3_weight, padding=1)
            unfolded_up = F.interpolate(unfolded, scale_factor=4.0, mode="nearest")
            return torch.sum(unfolded_up * up_weights, dim=1, keepdim=True)

        def forward(self, left_bgr: torch.Tensor, right_bgr: torch.Tensor):
            left_rgb = F.conv2d(left_bgr, self.bgr_to_rgb_weight)
            right_rgb = F.conv2d(right_bgr, self.bgr_to_rgb_weight)
            if self.shift_px > 0:
                right_rgb = F.pad(right_rgb[:, :, :, self.shift_px :], (0, self.shift_px, 0, 0), mode="replicate")
            elif self.shift_px < 0:
                pad = -self.shift_px
                w = right_rgb.shape[3]
                right_rgb = F.pad(right_rgb[:, :, :, : w - pad], (pad, 0, 0, 0), mode="replicate")

            left_n = self.model.normalize_image(left_rgb)
            right_n = self.model.normalize_image(right_rgb)
            features_left = self.model.fnet(left_n)
            features_right = self.model.fnet(right_n)
            cost_volume = self._correlation_volume_onnx(features_left[0], features_right[0])
            cv = self.model.cost_agg(cost_volume, features_left)

            prob = F.softmax(cv, dim=1)
            disp = torch.sum(prob * self.disp_values, dim=1, keepdim=True)

            xspx = self.model.refine_1(features_left[0])
            xspx = self.model.refine_2(xspx, self.model.stem_2(left_n))
            xspx = self.model.refine_3(xspx)
            spx_pred = F.softmax(xspx, dim=1)
            disp_up = self._context_upsample_onnx(disp * 4.0, spx_pred.float())
            if self.shift_px != 0:
                disp_up = disp_up - float(self.shift_px)

            if self.projector is not None:
                return self.projector(disp_up)
            return disp_up

    return ExportableLiteAnyStereoDepthModule().eval()
