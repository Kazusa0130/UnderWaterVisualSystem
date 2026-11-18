import cv2
import numpy as np
import time
import sys
import threading

from near_range import NearRangeTracker
from spot_detector import SpotDetector
from solver import Solver
from tools import count_files_in_directory
from pose_viz_live import LivePoseVisualizer
from config import (
    DEBUG,
    VIDEO_PATH,
    CONFIG_PATH,
    SAVE_PATH,
    SAVE_OUTPUT,
    FLIP,
    OBJ_WIDTH,
    OBJ_LENGTH,
    SERIAL_ENABLED,
    SERIAL_PORT,
    SERIAL_BAUD,
    ENABLE_LIVE_VIZ,
    LIVE_VIZ_BACKEND,
    LIVE_VIZ_FPS,
    CLOSE_DISTANCE_THRESHOLD_M,
    CLOSE_POSE_MAX_JUMP,
    CLOSE_POSE_MAX_REPROJ_PX,
    LOST_FRAMES_BEFORE_NEAR,
    NEAR_TRACK_GATE_PX,
    NEAR_AREA_RATIO,
    ENABLE_TRACK_MODE_COLUMN,
)

# ``mode`` field of the serial message and the CSV.
MODE_FAR = 0   # five-point PnP pose: meters and degrees in output frame O
MODE_NEAR = 1  # near layer: [dx_px, dy_px, z_m, 0, 0, 0]


def build_near_tracker() -> NearRangeTracker:
    """Near-layer state machine configured from ``config.py``."""
    return NearRangeTracker(
        close_distance_m=CLOSE_DISTANCE_THRESHOLD_M,
        max_jump=CLOSE_POSE_MAX_JUMP,
        lost_frames=LOST_FRAMES_BEFORE_NEAR,
        max_reproj_px=CLOSE_POSE_MAX_REPROJ_PX,
        gate_px=NEAR_TRACK_GATE_PX,
        area_ratio=NEAR_AREA_RATIO,
    )


def visualize_frame(
    frame: np.ndarray,
    rvec: np.ndarray | None,
    tvec: np.ndarray | None,
    solver: Solver,
    is_valid: bool = True,
    show_rotation: bool = True,
    pose_text: tuple | None = None,
    mode: int = 0,
) -> np.ndarray:
    """Visualizes 2D pose on a single frame.

    Args:
        frame: Input BGR image (H, W, 3).
        rvec: Rotation vector (3,) of the target in the camera frame.
        tvec: Translation vector (3,) of the target in the camera frame.
        solver: Solver instance for 2D pose visualization.
        is_valid: Whether the pose is valid (affects display color).
        show_rotation: Whether to show rotation info (axes + Yaw/Pitch/Roll).
            Recommended False for 4-point mode.
        pose_text: Optional ``(x, y, z, roll, pitch, yaw)`` in the docking
            output frame O (meters, degrees in ``(-180, 180]``). Passed through to
            :meth:`Solver.visualize_pose` so the on-image readout matches the
            serial/CSV output. When None, the legacy camera-frame decomposition
            is shown.
        mode: Point-mode hint for diagnostics, 0 for 4-point PnP and 1 for
            5-point PnP.  Nothing is drawn when ``rvec``/``tvec`` are None
            (the near layer draws its own overlay, ``NearRangeTracker.draw``).

    Returns:
        Output frame with pose information drawn.
    """
    out_frame = frame.copy()

    if rvec is not None and tvec is not None:
        solver.rvec = rvec
        solver.tvec = tvec
        out_frame = solver.visualize_pose(
            out_frame, length=0.2, show_rotation=show_rotation,
            pose_text=pose_text,
        )

        if DEBUG:
            h, w = out_frame.shape[:2]
            font_scale = 0.7
            thickness = 2

            # Status text (top-right)
            status_text = "Valid" if is_valid else "Invalid"
            status_color = (0, 255, 0) if is_valid else (0, 0, 255)
            text = f"Status: {status_text}"
            (tw, th), _ = cv2.getTextSize(
                text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
            )
            cv2.putText(
                out_frame,
                text,
                (w - tw - 10, th + 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                status_color,
                thickness,
            )

            # Bottom-right info block: mode + reprojection error.
            mode_text = "5-point" if mode == 1 else "4-point"
            err = getattr(solver, "_last_reproj_error", None)
            err_str = f"{err:.2f}px" if err is not None else "--"
            lines = [mode_text, f"Reproj: {err_str}"]
            line_height = 30
            for idx, line in enumerate(lines):
                (tw, th), _ = cv2.getTextSize(
                    line, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 3
                )
                y = h - 10 - (len(lines) - 1 - idx) * line_height
                color = (0, 255, 255)
                # Draw a black outline for better readability (bold effect).
                cv2.putText(
                    out_frame,
                    line,
                    (w - tw - 10, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 0, 0),
                    5,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    out_frame,
                    line,
                    (w - tw - 10, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    color,
                    3,
                    cv2.LINE_AA,
                )

    return out_frame


def main() -> None:
    """Main processing loop."""
    # The only detector: detect.py light spots + mirror removal.  The far layer
    # (five-point PnP) and the near layer both use its spots.  It is pure
    # OpenCV/numpy, so no model or GPU is needed.
    detector = SpotDetector(debug=DEBUG)
    near = build_near_tracker()  # fresh gate state for every run
    prev_mode = MODE_FAR
    solver = Solver(
        config_path=CONFIG_PATH, obj_width=OBJ_WIDTH, obj_length=OBJ_LENGTH
    )
    cap = cv2.VideoCapture(VIDEO_PATH)
    if sys.platform.startswith("linux"):
        cap.set(cv2.CAP_PROP_BUFFERSIZE,1)
        cap.set(cv2.CAP_PROP_FPS, 20)
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
        cap.set(cv2.CAP_PROP_EXPOSURE, 100)
    elif sys.platform.startswith("win"):
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.0)
        cap.set(cv2.CAP_PROP_EXPOSURE, -6.5)  # Adjust as needed for your camera
    raw_data_count, output_data_count, traj_data_count = (
        count_files_in_directory(SAVE_PATH)
    )

    raw_data_out = None
    output_data_out = None
    traj_file = None

    if SAVE_OUTPUT:
        fourcc = cv2.VideoWriter_fourcc(*"DIVX")
        raw_data_out = cv2.VideoWriter(
            SAVE_PATH + "raw_data/" + f"raw_data_{raw_data_count}.avi",
            fourcc,
            20.0,
            (640, 480),
        )
        output_data_out = cv2.VideoWriter(
            SAVE_PATH + "output_data/" + f"output_{output_data_count}.avi",
            fourcc,
            20.0,
            (640, 480),
        )
        traj_file = open(
            SAVE_PATH + "traj_data/" + f"traj_{traj_data_count}.csv", "w"
        )
        header = "timestamp,frame_id,x,y,z,yaw,pitch,roll"
        if ENABLE_TRACK_MODE_COLUMN:
            header += ",mode"
        traj_file.write(header + "\n")
        # mode 0: x,y,z in meters, yaw,pitch,roll in degrees (output frame O).
        # mode 1 (near layer): x,y = tracked spot minus image centre in pixels,
        # z in meters, angles 0.

    if not cap.isOpened():
        print("Unable to open video:", VIDEO_PATH)
        return

    # Serial port initialization (referencing swarm_following pattern).
    ser = None
    if SERIAL_ENABLED:
        try:
            import serial
            ser = serial.Serial(SERIAL_PORT, SERIAL_BAUD, timeout=0.1)
            time.sleep(2)  # Wait for serial port initialization
            print(f"Serial port opened: {SERIAL_PORT}")
        except Exception as e:
            print(f"Failed to open serial port: {e}")
            ser = None

    # Live matplotlib visualization window
    viz = None
    if ENABLE_LIVE_VIZ:
        viz = LivePoseVisualizer(
            history_size=300, backend=LIVE_VIZ_BACKEND, fps=LIVE_VIZ_FPS
        )
        print(f"Live pose visualization enabled (backend={LIVE_VIZ_BACKEND}, fps={LIVE_VIZ_FPS}).")

    start_timestamp = time.time()
    frame_id = 0

    try:
        while True:
            start_time = time.time()
            ret, frame = cap.read()
            if not ret:
                print("VideoStream end or cannot fetch the frame.")
                break
            if frame.shape[1] == 1280:
                # Side-by-side input: use the right half as the mono view.
                # NOTE: Do NOT flip here — calibration assumes original image
                # coordinates. Flipping is only applied to the display/output.
                left = cv2.flip(frame[:, 640:1280, :], -1)
            else:
                left = frame[:, 0:640 :]

            if SAVE_OUTPUT and raw_data_out is not None:
                # Flip for display if configured.
                raw_data_out.write(cv2.flip(left, -1) if FLIP else left)

            # One detect.py pass per frame; the far and the near layer both
            # use its spots.
            detector.detect(left)
            image_size = (left.shape[1], left.shape[0])
            out_frame = left.copy()
            rvec = tvec = None
            rvec_cam = tvec_cam = None
            roll = pitch = yaw = None
            pnp_point_mode = -1  # 1 = five or more candidate spots
            # (x, y, z, roll, pitch, yaw) sent over serial, written to the CSV
            # and drawn; None = no output this frame (zeros are sent).
            output = None

            # ------------------------------------------------------------------
            # Far layer: five-point PnP search over the candidate spots, on
            # every frame.  With four spots no pose is solved: the spots carry
            # no labels, and four of them are often three corners plus the
            # centre LED.
            # ------------------------------------------------------------------
            center_points, pnp_point_mode, out_frame = detector.get_points(
                left, out_frame
            )
            if pnp_point_mode == 1:
                success, rvec_raw, tvec_raw = solver.solver(center_points)
                err = solver._last_reproj_error
                err_str = f"{err:.2f}px" if err is not None else "None"
                print(
                    f"Diag: 5-point, "
                    f"candidates={solver._last_num_candidates}, "
                    f"reproj={err_str}"
                )
                if success and rvec_raw is not None and tvec_raw is not None:
                    # Number the five points the search settled on
                    # (corners 1-4, centre LED 5) on the output image.
                    out_frame = detector.draw_final_points(
                        out_frame, solver.last_points
                    )
                    rvec = rvec_raw.flatten()
                    tvec = tvec_raw.flatten()
                    # Camera pose in target frame O; angles in degrees,
                    # all in (-180, 180].
                    rvec_cam, tvec_cam, roll, pitch, yaw = (
                        solver.get_camera_pose_euler_in_target_frame(rvec, tvec)
                    )
                    output = (
                        tvec_cam[0], tvec_cam[1], tvec_cam[2],
                        np.degrees(roll), np.degrees(pitch), np.degrees(yaw),
                    )

            # ------------------------------------------------------------------
            # Near layer, gated per frame: no five-point pose on this frame nor
            # on the LOST_FRAMES_BEFORE_NEAR before it, and the last accepted
            # five-point distance below CLOSE_DISTANCE_THRESHOLD_M.  Then track
            # the spot at the image centre: pixel offset + z from its area.
            # ------------------------------------------------------------------
            est = near.step(
                detector.spots,
                detector.areas,
                image_size,
                pose_z=None if output is None else float(tvec_cam[2]),
                reproj_px=None if output is None else solver._last_reproj_error,
                five_points=None if output is None else solver.last_points,
            )
            mode = MODE_NEAR if near.active else MODE_FAR
            if mode == MODE_NEAR:
                out_frame = near.draw(out_frame, detector.spots, est)
                if est is not None:
                    output = (est.dx_px, est.dy_px, est.z_m, 0.0, 0.0, 0.0)
            if mode != prev_mode:
                print(
                    "Near layer on: no five-point pose for more than "
                    f"{LOST_FRAMES_BEFORE_NEAR} frames, last five-point distance "
                    f"below {CLOSE_DISTANCE_THRESHOLD_M} m."
                    if mode == MODE_NEAR
                    else "Near layer off: five-point pose again."
                )
                prev_mode = mode

            # Serial output; a frame without output sends zeros plus the mode.
            if output is not None:
                x_o, y_o, z_o, roll_o, pitch_o, yaw_o = output
                msg = (
                    f"[{x_o:.2f},{y_o:.2f},{z_o:.2f},"
                    f"{roll_o:.2f},{pitch_o:.2f},{yaw_o:.2f},{mode}]\r\n"
                )
                label = "Near (px, px, m):" if mode == MODE_NEAR else "Pose (cam in target):"
                print(label, msg.strip())
            else:
                msg = f"[0.00,0.00,0.00,0.00,0.00,0.00,{mode}]\r\n"
            if ser is not None:
                try:
                    ser.write(msg.encode("utf-8"))
                except Exception as e:
                    print(f"Serial write failed: {e}")

            # Save trajectory data (the same values as the serial message).
            if SAVE_OUTPUT and traj_file is not None:
                timestamp = time.time() - start_timestamp
                if output is not None:
                    x_o, y_o, z_o, roll_o, pitch_o, yaw_o = output
                    line = (
                        f"{timestamp:.6f},{frame_id},"
                        f"{x_o:.6f},{y_o:.6f},{z_o:.6f},"
                        f"{yaw_o:.6f},{pitch_o:.6f},{roll_o:.6f}"
                    )
                else:
                    line = f"{timestamp:.6f},{frame_id},0.0,0.0,0.0,0.0,0.0,0.0"
                if ENABLE_TRACK_MODE_COLUMN:
                    line += f",{mode}"
                traj_file.write(line + "\n")
                traj_file.flush()
                frame_id += 1

            # Visualization.  The far layer's readout uses the output values so
            # it matches the serial/CSV output exactly; the near layer has
            # already drawn its own overlay.
            out_frame = visualize_frame(
                frame=out_frame,
                rvec=rvec,
                tvec=tvec,
                solver=solver,
                is_valid=output is not None,
                show_rotation=True,
                pose_text=output if mode == MODE_FAR else None,
                mode=pnp_point_mode,
            )

            if DEBUG:
                cv2.imshow("Pose Visualization", out_frame)

            if SAVE_OUTPUT and output_data_out is not None:
                output_data_out.write(out_frame)

            # Update live visualization window with metric five-point poses
            # (pose_viz_live labels mode 1 "5-point").  Near-layer frames show
            # as invalid there because their x/y are pixels.
            if viz is not None:
                viz.update(
                    tvec_cam, rvec_cam, is_valid=tvec_cam is not None, roll=roll,
                    pitch=pitch, yaw=yaw, mode=1,
                )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

            if viz is not None and viz.should_quit():
                print("Visualization window closed, exiting...")
                break

            end_time = time.time()
            print(f"FPS: {1 / (end_time - start_time):.2f}")

    except KeyboardInterrupt:
        print("Interrupted by user (Ctrl+C), shutting down...")
    finally:
        def _cleanup(name: str, fn) -> None:
            t0 = time.time()
            try:
                fn()
            except Exception as e:
                print(f"Cleanup error ({name}): {e}")
            print(f"Cleanup [{name}] took {(time.time() - t0) * 1000:.1f} ms")

        if SAVE_OUTPUT:
            if raw_data_out is not None:
                _cleanup("raw_data_out.release", raw_data_out.release)
            if output_data_out is not None:
                _cleanup("output_data_out.release", output_data_out.release)
            if traj_file is not None:
                _cleanup("traj_file.close", traj_file.close)
                print(
                    f"Trajectory data saved to "
                    f"{SAVE_PATH}traj_data/traj_{traj_data_count}.csv"
                )

        # Close serial port.
        if ser is not None:
            _cleanup("serial.close", ser.close)
            print("Serial port closed.")

        # Release video capture before tearing down GUI windows to reduce
        # cross-backend contention on Windows.
        _cleanup("cap.release", cap.release)

        # Destroy only the OpenCV window we created; destroyAllWindows() can
        # stall the Windows message queue if the Open3D/Filament context is
        # still active in the background GUI thread.
        if DEBUG:
            _cleanup("cv2.destroyWindow", lambda: cv2.destroyWindow("Pose Visualization"))

        # Close live visualization.
        if viz is not None:
            _cleanup("viz.close", viz.close)

        print("Shutdown complete.")
        print("Active threads:", threading.enumerate())


if __name__ == "__main__":
    main()
