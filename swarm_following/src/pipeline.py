"""Compose and run the main stereo tracking application."""

import time
from contextlib import ExitStack

import cv2

import config as cfg
from depth_module import build_depth_runner
from depth_visualizer import compose_tracking_and_depth, draw_target_telemetry_hud
from detector import create_detector
from frame_source import StereoFrameSource
from perception_factory import build_frame_processor, build_motion_guard, build_motion_visualizer
from pipeline_control import FollowController, FollowPolicy, SerialSink, serial_send_decision
from pipeline_output import StreamOutput, draw_measurement
from stereo_depth import StereoRectifier, load_stereo_config
from target_measurement import TargetMeasurer
from tools import open_serial_log, open_video_writers
from track import create_tracker
from vision_utils import classify_in_roi


def _setup_camera():
    """按 cfg.INPUT_MODE 打开帧源。

    - "following_data1"（旧模式）：单 VideoCapture，原行为逐行不变；
    - "stereo_new"：左右目两个独立 640x480 正立文件，直读（返回 (left, right)）。
    """
    if getattr(cfg, "INPUT_MODE", "following_data1") == "stereo_new":
        cap_left = cv2.VideoCapture(cfg.CAMERA_INDEX_LEFT)
        cap_right = cv2.VideoCapture(cfg.CAMERA_INDEX_RIGHT)
        for cap in (cap_left, cap_right):
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not (cap_left.isOpened() and cap_right.isOpened()):
            cap_left.release()
            cap_right.release()
            raise RuntimeError(
                f"stereo_new 输入打开失败: left={cfg.CAMERA_INDEX_LEFT} right={cfg.CAMERA_INDEX_RIGHT}"
            )
        return cap_left, cap_right
    cap = cv2.VideoCapture(cfg.CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FPS, cfg.FPS)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc("M", "J", "P", "G"))
    return cap


def _build_processor(fps, depth_runner):
    detector = create_detector()
    processor = build_frame_processor(
        lambda packet: detector.predict(packet.left), fps, depth_runner=depth_runner,
        tracker_factory=create_tracker,
    )
    return detector, processor.process, processor


def _open_serial(resources: ExitStack):
    try:
        import serial
        port = serial.Serial(cfg.SERIAL_PORT, cfg.SERIAL_BAUD, timeout=0.1)
    except Exception as exc:
        print(f"Failed to open serial port: {exc}")
        return None

    def close():
        port.close()
        print("Serial port closed.")

    resources.callback(close)
    time.sleep(2)
    print(f"Serial port opened: {cfg.SERIAL_PORT}")
    return port


def _open_output(resources: ExitStack, fps: float, size: tuple[int, int], *,
                 log_serial: bool, output_size: tuple[int, int] | None = None):
    raw_writer = video_writer = serial_log = None
    if cfg.SAVE_OUTPUT:
        raw, video, raw_path, video_path = open_video_writers(
            cfg.SAVE_PATH, fps, size, output_size=output_size or size
        )
        resources.callback(raw.release)
        resources.callback(video.release)
        if cfg.SAVE_RAW_VIDEO:
            if not raw.isOpened():
                raise RuntimeError(f"无法打开原始视频输出: {raw_path}")
            raw_writer = raw
        if cfg.SAVE_OUTPUT_VIDEO:
            if not video.isOpened():
                raise RuntimeError(f"无法打开标注视频输出: {video_path}")
            video_writer = video
        print("Video writers opened.")
        if log_serial and cfg.SAVE_SERIAL_LOG:
            serial_log, _ = open_serial_log(cfg.SAVE_PATH)
            resources.callback(serial_log.close)
    return StreamOutput(raw_writer, video_writer, cfg.WINDOW_NAME if cfg.SHOW_IMSHOW else None,
                        cfg.SHOW_FPS), serial_log


def _render_frame(packet, result, detector, measurer, controller, visualizer):
    annotated = result.diagnostic_frame
    if annotated is None:
        annotated = (
            detector.annotate(packet.left, result.detection)
            if result.tracked else packet.left.copy()
        )
    if not result.tracked:
        controller.on_empty()

    depth_unverified = (
        controller.policy.depth_runner_enabled and not controller.policy.depth_scale_verified
    )
    measurements = []
    # Classify on the same canvas used for diagnostic masks, in track order.
    for target in result.tracked:
        bounds = measurer.bounds(packet, target)
        if bounds is None:
            continue
        label, area = classify_in_roi(annotated, *bounds)
        measurement = measurer.measure(packet, target, bounds)
        if measurement is None:
            continue
        measurements.append(measurement)
        smoothed = controller.on_measurement(
            measurement, is_reflection=measurement.track_id in result.roles
        )
        draw_measurement(
            annotated, measurement, bounds, label, area, result.roles, smoothed,
            depth_unverified=depth_unverified,
        )

    if visualizer is not None:
        visualizer.overlay(annotated, result.tracked, result.roles,
                           frame_idx=packet.index, t_s=packet.timestamp_s)

    if getattr(cfg, "DEPTH_VIS_ENABLED", True):
        draw_target_telemetry_hud(
            annotated, measurements, result.roles, depth_unverified=depth_unverified
        )
        if result.depth_frame is not None:
            annotated = compose_tracking_and_depth(
                annotated,
                result.depth_frame,
                result.tracked,
                result.roles,
                side_by_side=bool(getattr(cfg, "DEPTH_VIS_SIDE_BY_SIDE", True)),
                max_depth_m=float(getattr(cfg, "DEPTH_VIS_MAX_M", 4.0)),
                track_ms=result.track_ms,
                total_ms=result.total_ms,
                depth_unverified=depth_unverified,
                show_colorbar=bool(getattr(cfg, "DEPTH_VIS_SHOW_COLORBAR", True)),
                draw_badges_on_left=False,
            )
    return annotated


def _run_stream(source, process, output, detector, measurer, controller, visualizer, processor):
    pair_frames = 0
    pairs: dict[int, int] = {}
    depth_frames = 0
    depth_ms_sum = 0.0
    track_ms_sum = 0.0
    total_ms_sum = 0.0
    targets_total = 0
    targets_depth_ok = 0
    index = 0
    try:
        while True:
            started = time.time()
            packet = source.read(index)
            if packet is None:
                print("Failed to read frame or video ended.")
                break
            output.write_raw(packet.left)
            result = process(packet)
            if result.roles:
                pair_frames += 1
                pairs.update(result.roles)
            if result.depth_frame is not None:
                depth_frames += 1
                depth_ms_sum += result.depth_frame.total_ms
                track_ms_sum += result.track_ms
                total_ms_sum += result.total_ms
            for tgt in result.tracked:
                targets_total += 1
                if getattr(tgt, "depth_valid", False):
                    targets_depth_ok += 1
            annotated = _render_frame(packet, result, detector, measurer, controller, visualizer)
            if not output.present(annotated, has_tracks=bool(result.tracked), started=started):
                break
            index += 1
    finally:
        if processor is not None and processor.recognizer.enabled:
            print("[pipeline] 轨迹运动倒影识别: "
                  f"frames={pair_frames} pairs={len(pairs)} pairs_map={sorted(pairs.items())} "
                  f"serial_gated={controller.motion_gated} suppress={processor.suppress} "
                  f"serial_gate={controller.policy.motion_serial_gate}")
        if depth_frames > 0:
            ok_ratio = (targets_depth_ok / targets_total) if targets_total > 0 else 0.0
            print(
                "[pipeline] 并行深度估计: "
                f"frames={depth_frames} backend={getattr(cfg, 'DEPTH_BACKEND', 'liteanystereo')} "
                f"depth_ms={depth_ms_sum / depth_frames:.1f} "
                f"track_ms={track_ms_sum / depth_frames:.1f} "
                f"total_ms={total_ms_sum / depth_frames:.1f} "
                f"target_depth_ok={targets_depth_ok}/{targets_total} ({ok_ratio:.1%})"
            )


def process_stream():
    with ExitStack() as resources:
        resources.callback(cv2.destroyAllWindows)
        capture = _setup_camera()
        input_mode = getattr(cfg, "INPUT_MODE", "following_data1")
        separate = input_mode == "stereo_new"
        for cap in capture if separate else (capture,):
            resources.callback(cap.release)
        size = (cfg.WIDTH, cfg.HEIGHT)
        stereo_config = load_stereo_config(cfg.CAMERA_YAML, size)
        estimator = StereoRectifier(stereo_config)
        source = StereoFrameSource(capture, separate=separate, size=size,
                                   fallback_fps=float(cfg.FPS), rectify=estimator.rectify)
        depth_runner = build_depth_runner(input_mode=input_mode, size=size)
        if depth_runner is not None:
            resources.callback(depth_runner.close)

        detector, process, processor = _build_processor(source.fps, depth_runner)
        production = processor is not None
        visualizer = (build_motion_visualizer(source.fps)
                      if production and cfg.TRACK_MOTION_VISUALIZATION_ENABLED else None)
        port = _open_serial(resources) if production and cfg.SERIAL_ENABLED else None
        side_by_side = (
            depth_runner is not None
            and bool(getattr(cfg, "DEPTH_VIS_ENABLED", True))
            and bool(getattr(cfg, "DEPTH_VIS_SIDE_BY_SIDE", True))
        )
        output_size = (size[0] * 2, size[1]) if side_by_side else size
        output, serial_log = _open_output(
            resources, source.fps, size, log_serial=production, output_size=output_size
        )
        policy = FollowPolicy(cfg.MAX_DEPTH, cfg.MAX_AXIS, depth_runner is not None,
                              cfg.DEPTH_SCALE_VERIFIED, cfg.DEPTH_GATE_SERIAL,
                              cfg.TRACK_MOTION_GUARD_SERIAL_GATE, cfg.SEND_ON_EMPTY)
        controller = FollowController(policy, SerialSink(port, serial_log))
        _run_stream(source, process, output, detector, TargetMeasurer(estimator, depth_runner),
                    controller, visualizer, processor)
