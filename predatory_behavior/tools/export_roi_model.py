# -*- coding: utf-8 -*-
"""Export a YOLO light-group ROI model to TensorRT (.engine) or ONNX for Jetson Orin NX.

Usage (run on the target Jetson Orin NX for TensorRT .engine):
  python tools/export_roi_model.py --weights models/roi_group_best.pt --format engine --half
  python tools/export_roi_model.py --weights models/roi_group_best.pt --format onnx --half
"""

import argparse
import os
from pathlib import Path
import tempfile

_PKG_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(tempfile.gettempdir(), "ultralytics_cfg"))
# Keep Ultralytics 8.3.x from auto-updating onnx 1.20.x inside the locked uv venv.
os.environ.setdefault("YOLO_AUTOINSTALL", "false")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export a YOLO group ROI detector for GPU/Orin NX deployment."
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=str(_PKG_ROOT / "models" / "roi_group_best.pt"),
        help="Input .pt weights path",
    )
    parser.add_argument(
        "--format",
        choices=["engine", "onnx"],
        default="engine",
        help="Target export format ('engine' builds TensorRT on the current GPU)",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Export input size")
    parser.add_argument("--device", type=str, default="0", help="CUDA device index")
    parser.add_argument("--half", action="store_true", help="Enable FP16 quantization")
    parser.add_argument("--simplify", action="store_true", help="Simplify ONNX graph")
    args = parser.parse_args()

    import torch
    from ultralytics import YOLO

    device = args.device
    use_half = bool(args.half)
    if device.lower() != "cpu" and not torch.cuda.is_available():
        print("[warn] CUDA unavailable; falling back to device='cpu' (half disabled).")
        device = "cpu"
    if device.lower() == "cpu" and use_half:
        print("[warn] --half requires CUDA; disabling half precision on CPU.")
        use_half = False

    model = YOLO(args.weights)
    export_path = model.export(
        format=args.format,
        imgsz=args.imgsz,
        device=device,
        half=use_half,
        simplify=args.simplify,
    )
    print(f"[done] exported ROI model -> {export_path}")
    print("Set ROI_MODEL_PATH to this file in src/config.py.")


if __name__ == "__main__":
    main()
