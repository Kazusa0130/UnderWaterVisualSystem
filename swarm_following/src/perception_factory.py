"""Compose the shared perception path from repository configuration."""

import config as cfg
from frame_processor import FrameProcessor
from motion_mirror_recognizer import MotionMirrorConfig, MotionMirrorRecognizer
from motion_mirror_visualizer import MotionMirrorVisualizationConfig, MotionMirrorVisualizer
from rescue_gate import RescueGate
from track import create_tracker


def build_motion_guard(fps: float, *, enabled: bool | None = None,
                       mean_normalize: bool = False) -> MotionMirrorRecognizer:
    return MotionMirrorRecognizer(
        config=MotionMirrorConfig(
            fps=float(fps),
            window_s=cfg.TRACK_MOTION_GUARD_WINDOW_S,
            pair_score_min=cfg.TRACK_MOTION_GUARD_PAIR_SCORE_MIN,
            position_weight=cfg.TRACK_MOTION_GUARD_POSITION_WEIGHT,
            velocity_weight=cfg.TRACK_MOTION_GUARD_VELOCITY_WEIGHT,
            release_score_min=cfg.TRACK_MOTION_GUARD_RELEASE_SCORE_MIN,
            release_hold_s=cfg.TRACK_MOTION_GUARD_RELEASE_HOLD_S,
            mean_normalize=mean_normalize,
        ),
        enabled=cfg.TRACK_MOTION_GUARD_ENABLED if enabled is None else enabled,
    )


def build_motion_visualizer(fps: float) -> MotionMirrorVisualizer:
    return MotionMirrorVisualizer(MotionMirrorVisualizationConfig(
        trail_len=max(2, int(round(fps * cfg.TRACK_MOTION_VISUALIZATION_TRAIL_S))),
        show_trails=cfg.TRACK_MOTION_VISUALIZATION_TRAILS,
        show_labels=cfg.TRACK_MOTION_VISUALIZATION_LABELS,
        show_boxes=cfg.TRACK_MOTION_VISUALIZATION_BOXES,
    ))


def build_frame_processor(detect, fps: float, *, tracker_name: str | None = None,
                          motion_only: bool = False,
                          mean_normalize: bool = False,
                          depth_runner=None, tracker_factory=create_tracker) -> FrameProcessor:
    """倒影统一在跟踪后识别；motion_only 诊断模式跳过救援门并保留全部轨迹。"""
    tracker = tracker_factory(
        tracker_name or cfg.TRACKER_NAME,
        high_thresh=cfg.CONF, low_thresh=cfg.CONF_DET,
        max_age=cfg.TRACK_MAX_AGE, min_hits=cfg.TRACK_MIN_HITS,
        iou_thresh=cfg.TRACK_IOU_THRESH,
    )
    return FrameProcessor(
        detect, tracker, build_motion_guard(fps, enabled=True if motion_only else None,
                                            mean_normalize=mean_normalize),
        rescue_gate=None if motion_only else RescueGate(),
        depth_runner=depth_runner,
        suppress=not motion_only and cfg.TRACK_MOTION_GUARD_SUPPRESS,
    )
