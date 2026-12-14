# -*- coding: utf-8 -*-
"""把 dataset_triangle_approach/images 的帧序列合成主视相机靠近视频 (mp4),
并对首/中/末三帧叠加 YOLO 标注框生成 check 图用于快速核验。

用法:
  python tools/simulator/make_approach_video.py --dataset datasets/dataset_arc_45_130_approach
"""

import argparse
import json
import os

import cv2


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=str, default="../../datasets/dataset_arc_45_130_approach")
    p.add_argument("--fps", type=int, default=0, help="0 = 读 meta.json")
    args = p.parse_args()

    img_dir = os.path.join(args.dataset, "images")
    lbl_dir = os.path.join(args.dataset, "labels")
    frames = sorted(f for f in os.listdir(img_dir)
                    if f.endswith(".png") and "_check" not in f)
    assert frames, f"no frames in {img_dir}"

    fps = args.fps
    meta_path = os.path.join(args.dataset, "meta.json")
    if fps <= 0 and os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            fps = json.load(f)["fps"]
    fps = fps or 30

    first = cv2.imread(os.path.join(img_dir, frames[0]))
    h, w = first.shape[:2]
    out_path = os.path.join(args.dataset, "approach.mp4")
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for name in frames:
        img = cv2.imread(os.path.join(img_dir, name))
        writer.write(img)
    writer.release()
    print(f"[video] {len(frames)} frames @ {fps}fps -> {out_path}")

    # check 图: 首/中/末帧叠加标注框
    for idx in {0, len(frames) // 2, len(frames) - 1}:
        name = frames[idx]
        img = cv2.imread(os.path.join(img_dir, name))
        lbl_path = os.path.join(lbl_dir, name.replace(".png", ".txt"))
        if os.path.exists(lbl_path):
            with open(lbl_path) as f:
                for line in f:
                    _, cx, cy, bw, bh = map(float, line.split())
                    x0 = int((cx - bw / 2) * w)
                    y0 = int((cy - bh / 2) * h)
                    x1 = int((cx + bw / 2) * w)
                    y1 = int((cy + bh / 2) * h)
                    cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 0), 1)
        chk = os.path.join(img_dir, name.replace(".png", "_check.png"))
        cv2.imwrite(chk, img)
        print(f"[check] {chk}")


if __name__ == "__main__":
    main()
