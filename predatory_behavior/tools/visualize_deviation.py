# -*- coding: utf-8 -*-
"""用训练好的光点群检测模型在靠近视频帧序列上推理,
可视化每个光点群中心相对图像中心的 x/y 偏差。

输出:
  <src 上级>/approach_detect.mp4   标注视频 (框 + 中心连线 + 偏差读数)
  <src 上级>/deviation.png         各群 dx/dy 随帧变化曲线
  <src 上级>/deviation.csv         逐帧偏差数据

群身份跨帧一致性: 按检测框中心 x 坐标从左到右排序编号 (布局从左到右稳定)。

用法:
  python tools/visualize_deviation.py --weights models/scalene_group_best.pt \
      --src datasets/dataset_arc_45_130_approach/images
"""
import argparse
import csv
import os
import tempfile

os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(tempfile.gettempdir(), "ultralytics_cfg"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ultralytics import YOLO


def merge_duplicates(dets, iou_thr=0.3, center_frac=0.5):
    """按置信度贪心去重: IoU 高或中心间距小于框尺度一半时, 保留高置信度框。"""
    dets = sorted(dets, key=lambda d: -d[3])
    kept = []
    for d in dets:
        cx, cy, (x0, y0, x1, y1), conf = d
        dup = False
        for k in kept:
            kx0, ky0, kx1, ky1 = k[2]
            ix0, iy0 = max(x0, kx0), max(y0, ky0)
            ix1, iy1 = min(x1, kx1), min(y1, ky1)
            inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
            area = (x1 - x0) * (y1 - y0) + (kx1 - kx0) * (ky1 - ky0) - inter
            scale = ((x1 - x0) + (y1 - y0) + (kx1 - kx0) + (ky1 - ky0)) / 4
            if (area > 0 and inter / area > iou_thr) or \
               (abs(cx - k[0]) < center_frac * scale and
                    abs(cy - k[1]) < center_frac * scale):
                dup = True
                break
        if not dup:
            kept.append(d)
    return kept


def main():
    pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=str, required=True)
    p.add_argument("--src", type=str,
                   default=os.path.join(pkg_root, "datasets", "dataset_arc_45_130_approach", "images"))
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--out", type=str, default="")
    args = p.parse_args()

    out_dir = args.out or os.path.dirname(os.path.abspath(args.src.rstrip("/\\")))
    os.makedirs(out_dir, exist_ok=True)

    frames = sorted(f for f in os.listdir(args.src)
                    if f.endswith(".png") and "_check" not in f)
    model = YOLO(args.weights)

    first = cv2.imread(os.path.join(args.src, frames[0]))
    H, W = first.shape[:2]
    icx, icy = W / 2, H / 2

    video_path = os.path.join(out_dir, "approach_detect.mp4")
    writer = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"),
                             30, (W, H))
    rows = []
    for fi, name in enumerate(frames):
        img = cv2.imread(os.path.join(args.src, name))
        res = model.predict(img, conf=args.conf, verbose=False)[0]
        dets = []
        for b in res.boxes:
            x0, y0, x1, y1 = b.xyxy[0].tolist()
            dets.append(((x0 + x1) / 2, (y0 + y1) / 2,
                         (x0, y0, x1, y1), float(b.conf.item())))
        dets = merge_duplicates(dets)
        dets.sort(key=lambda d: d[0])          # 左 -> 右编号

        cv2.drawMarker(img, (int(icx), int(icy)), (255, 255, 255),
                       cv2.MARKER_CROSS, 18, 1)
        for gi, (cx, cy, bb, conf) in enumerate(dets):
            dx, dy = cx - icx, cy - icy        # 像素, +x 右, +y 下
            x0, y0, x1, y1 = map(int, bb)
            cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 0), 1)
            cv2.drawMarker(img, (int(cx), int(cy)), (0, 255, 0),
                           cv2.MARKER_CROSS, 12, 1)
            cv2.arrowedLine(img, (int(icx), int(icy)), (int(cx), int(cy)),
                            (0, 200, 255), 1, tipLength=0.02)
            cv2.putText(img, f"G{gi} dx={dx:+.0f} dy={dy:+.0f}",
                        (x0, max(14, y0 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.42, (0, 255, 0), 1)
            rows.append({"frame": fi, "group": gi, "dx": dx, "dy": dy,
                         "conf": conf})
        writer.write(img)
        if fi % 50 == 0:
            print(f"[infer] frame {fi}: {len(dets)} groups", flush=True)
    writer.release()
    print(f"[video] {video_path}")

    csv_path = os.path.join(out_dir, "deviation.csv")
    with open(csv_path, "w", newline="") as f:
        wcsv = csv.DictWriter(f, fieldnames=["frame", "group", "dx", "dy", "conf"])
        wcsv.writeheader()
        wcsv.writerows(rows)
    print(f"[csv] {csv_path}")

    # 偏差曲线
    group_ids = sorted({r["group"] for r in rows})
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for gi in group_ids:
        fs = [r["frame"] for r in rows if r["group"] == gi]
        dxs = [r["dx"] for r in rows if r["group"] == gi]
        dys = [r["dy"] for r in rows if r["group"] == gi]
        axes[0].plot(fs, dxs, lw=1, label=f"group {gi}")
        axes[1].plot(fs, dys, lw=1, label=f"group {gi}")
    axes[0].axhline(0, color="gray", lw=0.5)
    axes[1].axhline(0, color="gray", lw=0.5)
    axes[0].set_ylabel("dx (px, +right)")
    axes[1].set_ylabel("dy (px, +down)")
    axes[1].set_xlabel("frame (5m -> 2m)")
    axes[0].set_title("light-group center deviation from image center")
    axes[0].legend(loc="best", fontsize=8)
    fig.tight_layout()
    png_path = os.path.join(out_dir, "deviation.png")
    fig.savefig(png_path, dpi=120)
    print(f"[plot] {png_path}")


if __name__ == "__main__":
    main()
