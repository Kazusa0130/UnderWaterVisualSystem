"""Generate a RAW | recognition report with group detection and 3-point P3P."""

import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from detector import GroupDetector
from solver import GroupSolver


def _value(item, key, digits=4):
    value = item.get(key)
    return "" if value is None else round(float(value), digits)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="", help="YOLO ROI weights (.pt/.onnx/.engine); empty uses config.ROI_MODEL_PATH")
    parser.add_argument("--src", required=True)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--out", default="")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--name", default="pose_report_45_130")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    out_dir = args.out or args.src
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(args.src, "meta.json"), encoding="utf-8") as stream:
        meta = json.load(stream)
    fps = meta["fps"]
    group_count = len(meta["groups"])
    image_dir = os.path.join(args.src, "images")
    frames = sorted(name for name in os.listdir(image_dir)
                    if name.endswith(".png") and "_check" not in name)
    if args.max_frames > 0:
        frames = frames[:args.max_frames]
    if not frames:
        raise RuntimeError("no rendered frames")

    first = cv2.imread(os.path.join(image_dir, frames[0]))
    height, width = first.shape[:2]
    fx = float(meta.get("fx_px", (width / 2.0) / np.tan(np.deg2rad(35.0))))
    # Blender's square render uses the image centre as its principal point.
    # The arc radius is 3-5 m, but the three groups have intentional
    # depth/height offsets, so their true camera distances span about
    # 1.5-6.5 m over the full 45-130 degree route.
    solver = GroupSolver(config_path="", dist_range=(1.2, 7.0),
                         jump_guard_m=8.0, rotation_jump_guard_deg=180.0)
    solver.fx = solver.fy = fx
    solver.cx = width / 2.0
    solver.cy = height / 2.0
    solver.camera_matrix = np.array([
        [fx, 0.0, solver.cx],
        [0.0, fx, solver.cy],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    detector = GroupDetector(
        max_groups=group_count,
        model_path=args.weights or None,
        conf=args.conf,
        device=args.device,
    )

    header = 40
    canvas_size = (width * 2, height + header)
    out_path = os.path.join(out_dir, args.name + ".mp4")
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, canvas_size)
    if not writer.isOpened():
        raise RuntimeError("VideoWriter failed")

    fields = ["frame", "group", "conf", "valid", "spot_count", "az_deg",
              "dist_m", "target_x_m", "target_y_m", "target_z_m",
              "roll_deg", "pitch_deg", "yaw_deg", "reproj_px"]
    rows = []
    full_group_frames = 0
    valid_poses = 0
    detected_groups = 0
    try:
        for frame_id, filename in enumerate(frames):
            image = cv2.imread(os.path.join(image_dir, filename))
            raw = image.copy()
            detector.detect(image)
            detections = detector.get_detections()
            items = []
            for group_id, detection in enumerate(detections):
                item = solver.solve_group(
                    group_id, image, detection["bbox"],
                    cents=detection.get("cents"),
                )
                item["group_id"] = group_id
                item["bbox"] = detection["bbox"]
                item["conf"] = detection["conf"]
                items.append(item)
                valid_poses += int(bool(item.get("valid")))
                rows.append({
                    "frame": frame_id,
                    "group": group_id,
                    "conf": round(float(detection["conf"]), 4),
                    "valid": int(bool(item.get("valid"))),
                    "spot_count": len(item.get("cents") or []),
                    "az_deg": round(float(item["az_deg"]), 3),
                    "dist_m": _value(item, "dist_m"),
                    "target_x_m": _value(item, "target_x_m"),
                    "target_y_m": _value(item, "target_y_m"),
                    "target_z_m": _value(item, "target_z_m"),
                    "roll_deg": _value(item, "roll_deg", 3),
                    "pitch_deg": _value(item, "pitch_deg", 3),
                    "yaw_deg": _value(item, "yaw_deg", 3),
                    "reproj_px": _value(item, "reproj_px"),
                })
            detected_groups += len(items)
            full_group_frames += int(len(items) == group_count)
            annotated = solver.visualize(detector.draw_spots(image), items)

            canvas = np.zeros((height + header, width * 2, 3), dtype=np.uint8)
            canvas[header:, :width] = raw
            canvas[header:, width:] = annotated
            cv2.line(canvas, (width, 0), (width, canvas_size[1]),
                     (90, 90, 90), 2)
            cv2.rectangle(canvas, (0, 0), (canvas_size[0] - 1, header - 1),
                          (30, 30, 30), -1)
            cv2.putText(canvas, "RAW  |  simulation capture",
                        (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (220, 220, 220), 1)
            valid_count = sum(bool(item.get("valid")) for item in items)
            title = (f"RECOGNITION  |  YOLO-ROI + SpotDetect + P3P/LM  "
                     f"groups {valid_count}/{group_count}  frame {frame_id}")
            cv2.putText(canvas, title, (width + 12, 27),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120, 255, 120), 1)
            writer.write(canvas)
            if frame_id % 60 == 0:
                print(f"[video] frame {frame_id}: detections={len(items)} "
                      f"valid_poses={valid_count}", flush=True)
    finally:
        writer.release()

    csv_path = os.path.join(out_dir, args.name + ".csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as stream:
        output = csv.DictWriter(stream, fieldnames=fields)
        output.writeheader()
        output.writerows(rows)
    detection_rate = 100.0 * full_group_frames / max(1, len(frames))
    pose_rate = 100.0 * valid_poses / max(1, detected_groups)
    print(f"[done] {len(frames)} frames -> {out_path}")
    print(f"[stats] full-group frames={detection_rate:.1f}% "
          f"valid-P3P={pose_rate:.1f}% csv={csv_path}")


if __name__ == "__main__":
    main()
