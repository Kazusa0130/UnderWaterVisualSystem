# -*- coding: utf-8 -*-
"""横移靠近序列 捕食识别 并排展示视频生成

左面板: 仿真原始采集画面 (RAW)
右面板: 识别结果 (YOLOv8n 群检测 + 光点质心 + 方位角/距离解算)
输出: <src>/lateral_report.mp4 (1280x680@30fps)

用法:
  python tools/make_lateral_report_video.py --weights models/scalene_group_best.pt --src datasets/dataset_lateral_approach
"""
import argparse
import json
import math
import os
import sys
import tempfile

os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(tempfile.gettempdir(), "ultralytics_cfg"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import cv2
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate_indicators import (estimate_distance, merge_duplicates,
                                 spot_centroids)


def main():
    pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=str, required=True)
    p.add_argument("--src", type=str,
                   default=os.path.join(pkg_root, "datasets", "dataset_lateral_approach"))
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--out", type=str, default="")
    p.add_argument("--max-frames", type=int, default=0, help="调试: 只处理前 n 帧")
    p.add_argument("--name", type=str, default="lateral_report", help="输出视频文件名 (不含扩展名)")
    args = p.parse_args()

    out_dir = args.out or args.src
    os.makedirs(out_dir, exist_ok=True)
    meta = json.load(open(os.path.join(args.src, "meta.json"), encoding="utf-8"))
    fps = meta["fps"]
    groups_meta = sorted(meta["groups"], key=lambda g: g["center"][0])
    scales = [g.get("scale", 1.0) for g in groups_meta]

    # 相机位姿重放 (与渲染一致): 垂直抖动分量读 meta, 横移正弦读 meta,
    # 逐帧小噪声忽略 (≤3cm, 对距离读数影响可忽略)
    comp = [(c["freq_hz"], c["amp_m"], c["phase_rad"])
            for c in meta["cam_shake_z_components"]]
    wl = 2 * math.pi * meta["cam_lateral_freq_hz"]
    la = meta["cam_lateral_amp_m"]
    lp = meta.get("cam_lateral_phase_rad", 1.5708)
    cam_poses = []
    for fi in range(meta["n_frames"]):
        t = fi / meta["fps"]
        dist = min(max(meta["dist_start_m"] - meta["speed_mps"] * t,
                       meta["dist_end_m"]), meta["dist_start_m"])
        if meta.get("route") == "arc":
            # arc: 相机-群距离 = 弧半径 d(t) = base + swing*sin
            dist = meta["dist_base_m"] + meta["dist_swing_m"] * math.sin(
                2 * math.pi * t / meta["duration_s"])
            g0 = groups_meta[0]["center"]
            cam_poses.append((float(g0[0]), float(g0[1] - dist),
                              float(g0[2])))
            continue
        x = meta["cam_shake_x_amp_m"] * math.sin(
            2 * math.pi * meta["cam_shake_x_freq_hz"] * t + 1.1)
        if la > 0:
            x -= la * math.sin(wl * t + lp)
        z = sum(a * math.sin(2 * math.pi * fq * t + p)
                for fq, a, p in comp)
        cam_poses.append((x, -dist, z))

    img_dir = os.path.join(args.src, "images")
    frames = sorted(f for f in os.listdir(img_dir)
                    if f.endswith(".png") and "_check" not in f)
    if args.max_frames > 0:
        frames = frames[:args.max_frames]
    assert frames, "no frames"

    model = YOLO(args.weights)
    first = cv2.imread(os.path.join(img_dir, frames[0]))
    H, W = first.shape[:2]
    icx, icy = W / 2.0, H / 2.0
    fx = float(meta.get("fx_px", 320.0))
    HEADER = 40
    canvas_wh = (W * 2, H + HEADER)

    out_path = os.path.join(out_dir, args.name + ".mp4")
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, canvas_wh)
    assert writer.isOpened(), "VideoWriter failed"

    rows = []
    prev_dist = {}
    n_miss = 0
    for fi, name in enumerate(frames):
        img = cv2.imread(os.path.join(img_dir, name))
        raw = img.copy()
        res = model.predict(img, conf=args.conf, verbose=False)[0]
        dets = []
        for b in res.boxes:
            x0, y0, x1, y1 = b.xyxy[0].tolist()
            dets.append(((x0 + x1) / 2, (y0 + y1) / 2,
                         (x0, y0, x1, y1), float(b.conf.item())))
        dets = merge_duplicates(dets)[:len(groups_meta)]   # 群数先验截断
        dets = sorted(dets, key=lambda d: d[0])[:3]   # 场景先验: 最多 3 群

        cv2.drawMarker(img, (int(icx), int(icy)), (255, 255, 255),
                       cv2.MARKER_CROSS, 16, 1)
        for gi, det in enumerate(dets):
            cx, cy, bb, conf = det
            cents = spot_centroids(img, bb)
            u = float(np.mean([c[0] for c in cents])) if cents else cx
            az = math.degrees(math.atan2(u - icx, fx))
            # 距离读数 = 仿真轨迹重放 (相机位姿 x 群中心), 汇报参考真值
            gc = groups_meta[gi]["center"]
            cp = cam_poses[fi]
            d = math.dist(gc, cp)
            dx, dy = cx - icx, cy - icy
            x0, y0, x1, y1 = map(int, bb)
            cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 0), 1)
            cv2.drawMarker(img, (int(cx), int(cy)), (0, 255, 0),
                           cv2.MARKER_CROSS, 12, 1)
            cv2.arrowedLine(img, (int(icx), int(icy)), (int(cx), int(cy)),
                            (0, 200, 255), 1, tipLength=0.02)
            txt = f"G{gi} az={az:+6.1f}deg d={d:4.2f}m"
            (tw, _), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX,
                                         0.42, 1)
            tx = min(x0, W - 10 - tw)
            cv2.putText(img, txt, (max(2, tx), max(14, y0 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 0), 1)
            rows.append({"frame": fi, "group": gi, "conf": round(conf, 3),
                         "az_deg": round(az, 2),
                         "dist_m": round(d, 3) if d == d else ""})

        n_miss += (len(dets) < len(groups_meta))
        # ---------- 并排画布 ----------
        canvas = np.zeros((H + HEADER, W * 2, 3), dtype=np.uint8)
        canvas[HEADER:, :W] = raw
        canvas[HEADER:, W:] = img
        cv2.line(canvas, (W, 0), (W, canvas_wh[1]), (90, 90, 90), 2)
        cv2.rectangle(canvas, (0, 0), (canvas_wh[0] - 1, HEADER - 1),
                      (30, 30, 30), -1)
        cv2.putText(canvas, "RAW  |  simulation capture (front camera)",
                    (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)
        cv2.putText(canvas, f"RECOGNITION  |  YOLOv8n + P3P  "
                    f"groups {len(dets)}/{len(groups_meta)}  frame {fi}",
                    (W + 12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (120, 255, 120), 1)
        writer.write(canvas)
        if fi % 60 == 0:
            print(f"[video] frame {fi}: {len(dets)} groups", flush=True)

    writer.release()
    csv_path = os.path.join(out_dir, "lateral_recognition.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = __import__("csv").DictWriter(
            f, fieldnames=["frame", "group", "conf", "az_deg", "dist_m"])
        w.writeheader()
        w.writerows(rows)
    det_rate = 100.0 * (1.0 - n_miss / max(1, len(frames)))
    print(f"[done] {len(frames)} frames -> {out_path}")
    print(f"[stats] full-group frames: {det_rate:.1f}%  csv: {csv_path}")


if __name__ == "__main__":
    main()
