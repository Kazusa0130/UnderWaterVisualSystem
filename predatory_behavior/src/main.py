# -*- coding: utf-8 -*-
"""Robot-style light-group recognition and full-pose report pipeline."""
import os
import sys
import threading
import time

import cv2
import numpy as np

from config import (
    DEBUG, VIDEO_PATH, CONFIG_PATH, SAVE_PATH, SAVE_OUTPUT, FLIP,
    MAX_GROUPS, DIST_MIN_M, DIST_MAX_M,
    POSE_MAX_JUMP_M, SERIAL_ENABLED, SERIAL_PORT, SERIAL_BAUD,
)
from detector import GroupDetector
from solver import GroupSolver
from tools import count_files_in_directory


def make_output_frame(annotated_frame, frame_id, valid_count,
                      detected_count, fps=None):
    """Create the single-panel recognition output frame (no raw image on left)."""
    output = annotated_frame.copy()
    status = f"groups {valid_count}/{detected_count}  frame {frame_id}"
    if fps is not None:
        status += f"  {fps:.1f} FPS"
    text_width = cv2.getTextSize(status, cv2.FONT_HERSHEY_SIMPLEX,
                                 0.50, 1)[0][0]
    x = max(8, output.shape[1] - text_width - 10)
    cv2.putText(output, status, (x, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (95, 255, 130), 1, cv2.LINE_AA)
    return output


def make_report_frame(raw_frame, annotated_frame, frame_id, valid_count,
                      detected_count, fps=None):
    """Create the side-by-side RAW | RECOGNITION canvas for DEBUG cv2.imshow."""
    height, width = raw_frame.shape[:2]
    header_height = 40
    report = np.zeros((height + header_height, width * 2, 3), dtype=np.uint8)
    report[header_height:, :width] = raw_frame
    report[header_height:, width:width * 2] = annotated_frame
    report[:header_height, :] = (25, 31, 28)
    cv2.putText(report, "RGB  |  raw input (front camera)",
                (14, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (210, 220, 215), 1, cv2.LINE_AA)
    status = (f"RECOGNITION  |  ROI + SpotDetect + PnP  "
              f"groups {valid_count}/{detected_count}  frame {frame_id}")
    if fps is not None:
        status += f"  {fps:.1f} FPS"
    text_width = cv2.getTextSize(status, cv2.FONT_HERSHEY_SIMPLEX,
                                 0.55, 1)[0][0]
    cv2.putText(report, status, (width * 2 - text_width - 14, 27),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (95, 255, 130), 1, cv2.LINE_AA)
    cv2.line(report, (width, 0), (width, height + header_height),
             (110, 115, 112), 1, cv2.LINE_AA)
    return report


def _serial_message(items):
    """Serialize all detected groups using output frame O pose fields."""
    if not items:
        return "[0]\r\n"
    fields = [str(len(items))]
    for item in items:
        values = [
            item.get("group_id", -1),
            item.get("camera_x_m"), item.get("camera_y_m"),
            item.get("camera_z_m"), item.get("camera_roll_deg"),
            item.get("camera_pitch_deg"), item.get("camera_yaw_deg"),
            item.get("az_deg"), item.get("dist_m"),
            int(bool(item.get("valid"))),
        ]
        fields.append(str(values[0]))
        for value in values[1:]:
            fields.append("nan" if value is None else f"{value:.4f}" if isinstance(value, float) else str(value))
    return "[" + ",".join(fields) + "]\r\n"


def _csv_row(timestamp, frame_id, item):
    def value(key, default=""):
        v = item.get(key)
        return default if v is None else f"{v:.6f}" if isinstance(v, float) else str(v)

    return ",".join([
        f"{timestamp:.6f}", str(frame_id), str(item.get("group_id", -1)),
        value("az_deg", "0.0"), value("dist_m", ""),
        value("target_x_m"), value("target_y_m"), value("target_z_m"),
        value("roll_deg"), value("pitch_deg"), value("yaw_deg"),
        value("camera_x_m"), value("camera_y_m"), value("camera_z_m"),
        value("camera_roll_deg"), value("camera_pitch_deg"),
        value("camera_yaw_deg"), value("reproj_px"),
        value("dx_px", "0.0"), value("dy_px", "0.0"),
        value("conf", "0.0"), str(int(bool(item.get("valid")))),
        str(len(item.get("cents") or [])),
    ]) + "\n"


def build_output_paths(save_path: str):
    """Build output file paths suffixed by the file count in each subdir."""
    raw_count, output_count, trajectory_count = count_files_in_directory(save_path)
    return (
        os.path.join(save_path, "raw_data", f"raw_data_{raw_count}.avi"),
        os.path.join(save_path, "output_data", f"output_{output_count}.avi"),
        os.path.join(save_path, "traj_data", f"traj_{trajectory_count}.csv"),
    )


def main() -> None:
    detector = GroupDetector(max_groups=MAX_GROUPS, debug=DEBUG)
    print(f"ROI detector backend: {detector.roi_backend}")
    solver = GroupSolver(config_path=CONFIG_PATH,
                         dist_range=(DIST_MIN_M, DIST_MAX_M),
                         jump_guard_m=POSE_MAX_JUMP_M, debug=DEBUG)
    capture = cv2.VideoCapture(VIDEO_PATH)
    if not capture.isOpened():
        print("Unable to open video:", VIDEO_PATH)
        return

    raw_video_path, output_video_path, trajectory_path = build_output_paths(SAVE_PATH)
    raw_writer = None
    output_writer = None
    trajectory_file = None
    if SAVE_OUTPUT:
        fourcc = cv2.VideoWriter_fourcc(*"DIVX")
        trajectory_file = open(trajectory_path, "w", encoding="utf-8")
        trajectory_file.write(
            "timestamp,frame_id,group_id,az_deg,dist_m,target_x_m,target_y_m,target_z_m,"
            "roll_deg,pitch_deg,yaw_deg,camera_x_m,camera_y_m,camera_z_m,"
            "camera_roll_deg,camera_pitch_deg,camera_yaw_deg,reproj_px,dx_px,dy_px,"
            "conf,valid,spot_count\n"
        )

    serial = None
    if SERIAL_ENABLED:
        try:
            import serial as serial_module
            if not hasattr(serial_module, "Serial"):
                raise ImportError(
                    "Installed 'serial' package does not provide Serial(); "
                    "install 'pyserial' to enable UART output."
                )
            serial = serial_module.Serial(SERIAL_PORT, SERIAL_BAUD, timeout=0.1)
            time.sleep(2)
            print(f"Serial port opened: {SERIAL_PORT}")
        except Exception as exc:
            print(f"Failed to open serial port: {exc}")

    start_timestamp = time.time()
    frame_id = 0
    window_name = "Group Recognition (RGB | Visualization)"
    window_opened = False
    solver.reset()
    try:
        while True:
            tick = time.time()
            ok, frame = capture.read()
            if not ok:
                break
            if FLIP:
                frame = cv2.flip(frame, -1)
            raw_frame = frame.copy()
            if SAVE_OUTPUT and raw_writer is None:
                height, width = frame.shape[:2]
                raw_writer = cv2.VideoWriter(
                    raw_video_path, fourcc, 30.0, (width, height)
                )

            detector.detect(frame)
            detections = detector.get_detections()
            items = []
            for group_id, detection in enumerate(detections):
                item = solver.solve_group(
                    group_id, frame, detection["bbox"],
                    cents=detection.get("cents"),
                    frame_index=frame_id,
                )
                item["group_id"] = group_id
                item["bbox"] = detection["bbox"]
                item["conf"] = detection["conf"]
                items.append(item)

            if serial is not None:
                try:
                    serial.write(_serial_message(items).encode("utf-8"))
                except Exception as exc:
                    print(f"Serial write failed: {exc}")

            elapsed = max(time.time() - tick, 1e-6)
            valid_count = sum(1 for item in items if item.get("valid"))
            annotated = None
            output_frame = None
            report = None
            if SAVE_OUTPUT or DEBUG:
                spot_canvas = detector.draw_spots(frame)
                annotated = solver.visualize(spot_canvas, items)
            if SAVE_OUTPUT:
                output_frame = make_output_frame(
                    annotated, frame_id, valid_count, len(items), 1.0 / elapsed
                )
                raw_writer.write(raw_frame)
                if output_writer is None:
                    output_writer = cv2.VideoWriter(
                        output_video_path,
                        fourcc, 30.0, (output_frame.shape[1], output_frame.shape[0])
                    )
                output_writer.write(output_frame)
                timestamp = time.time() - start_timestamp
                if items:
                    for item in items:
                        trajectory_file.write(_csv_row(timestamp, frame_id, item))
                else:
                    empty_row = [f"{timestamp:.6f}", str(frame_id), "-1", "0.0"]
                    empty_row += [""] * 14
                    empty_row += ["0.0", "0.0", "0.0", "0", "0"]
                    trajectory_file.write(",".join(empty_row) + "\n")
                trajectory_file.flush()

            if DEBUG:
                report = make_report_frame(raw_frame, annotated, frame_id,
                                           valid_count, len(items), 1.0 / elapsed)
                if not window_opened:
                    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
                    window_opened = True
                cv2.imshow(window_name, report)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
            if frame_id % 30 == 0:
                print(f"frame={frame_id} rois={len(detector.rois)} "
                      f"spots={len(detector.spots)} detections={len(items)} "
                      f"valid_poses={valid_count} fps={1.0 / elapsed:.2f}")
            frame_id += 1
    except KeyboardInterrupt:
        print("Interrupted by user, shutting down...")
    finally:
        for name, resource, method in (
            ("raw_writer", raw_writer, "release"),
            ("output_writer", output_writer, "release"),
            ("trajectory_file", trajectory_file, "close"),
            ("serial", serial, "close"),
            ("capture", capture, "release"),
        ):
            if resource is not None:
                try:
                    getattr(resource, method)()
                except Exception as exc:
                    print(f"Cleanup error ({name}): {exc}")
        if window_opened:
            try:
                cv2.destroyWindow(window_name)
            except cv2.error:
                pass
        print(f"Processed {frame_id} frames.")
        print("Active threads:", threading.enumerate())


if __name__ == "__main__":
    main()
