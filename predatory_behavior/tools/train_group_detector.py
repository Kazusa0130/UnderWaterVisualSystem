# -*- coding: utf-8 -*-
"""训练光点群检测网络 (YOLOv8n, 单类别 light_group)

用法:
  python tools/train_group_detector.py --data datasets/dataset_roi_combined/data.yaml --epochs 50
"""
import argparse
import os
import tempfile

_PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(tempfile.gettempdir(), "ultralytics_cfg"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

from ultralytics import YOLO  # noqa: E402

try:
    import ultralytics.engine.trainer as _trainer_mod
    _orig_check_amp = _trainer_mod.check_amp

    def _safe_check_amp(model):
        try:
            return _orig_check_amp(model)
        except (PermissionError, OSError):
            return True

    _trainer_mod.check_amp = _safe_check_amp
except Exception:
    pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=str,
                   default=os.path.join(_PKG_ROOT, "datasets", "dataset_roi_combined", "data.yaml"))
    p.add_argument("--model", type=str,
                   default=os.path.join(_PKG_ROOT, "models", "yolov8n.pt"))
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--project", type=str,
                   default=os.path.join(_PKG_ROOT, "outputs", "runs"),
                   help="训练输出目录 (基于项目根目录解析, 避免写入外部项目)")
    p.add_argument("--name", type=str, default="roi_group_yolov8n")
    p.add_argument("--lr0", type=float, default=None,
                   help="初始学习率 (默认用 ultralytics 内置值; 微调建议 0.001)")
    p.add_argument("--device", type=str, default="0")
    p.add_argument("--workers", type=int, default=(0 if os.name == "nt" else 4),
                   help="DataLoader 进程数 (Windows 默认 0 避免 OpenCV 多进程内存异常)")
    p.add_argument("--mosaic", type=float, default=0.5)
    p.add_argument("--close-mosaic", type=int, default=10)
    p.add_argument("--flipud", type=float, default=0.0,
                   help="上下翻转概率 (默认 0.0 以保留水面镜像在上、池底反光在下的重力先验)")
    p.add_argument("--fliplr", type=float, default=0.5)
    p.add_argument("--degrees", type=float, default=15.0)
    args = p.parse_args()

    model = YOLO(args.model)
    kwargs = dict(
        data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        device=args.device, project=args.project, name=args.name,
        workers=args.workers, mosaic=args.mosaic, close_mosaic=args.close_mosaic,
        hsv_h=0.015, hsv_s=0.35, hsv_v=0.35,
        degrees=args.degrees, scale=0.5,
        flipud=args.flipud, fliplr=args.fliplr,
        plots=False,
    )
    if args.lr0 is not None:
        kwargs["optimizer"] = "AdamW"
        kwargs["lr0"] = args.lr0
        kwargs["lrf"] = 0.05
        kwargs["warmup_epochs"] = 1.0
    model.train(**kwargs)
    print(model.val(data=args.data, project=args.project,
                    name=args.name + "_val", plots=False, exist_ok=True))


if __name__ == "__main__":
    main()
