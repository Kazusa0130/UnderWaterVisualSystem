"""Visualization utilities for avoidance replay, semantics, and 3D point clouds."""

from visualization.depth_report import (
    _ACCENT,
    _BACKGROUND,
    _DIVIDER,
    _FOOTER,
    _TEXT,
    _TEXT_MUTED,
    _UNAVAILABLE,
    _WARNING,
    _color_scale,
    _colored_depth,
    _label,
)
from visualization.preview import render_preview
from visualization.pointcloud import (
    PointCloudData,
    PointCloudRenderStats,
    PointCloudViewConfig,
    PointCloudVisualizer,
    backproject_depth_to_pointcloud,
    render_pointcloud_depth,
    render_rgb_and_pointcloud,
    save_pointcloud_ply,
)
from visualization.recorder import (
    PipelineRecordingConfig,
    PipelineVideoRecorder,
    allocate_recording_paths,
    build_pipeline_recorder,
    parse_pointcloud_view_config,
)

__all__ = [
    "render_preview",
    "PipelineRecordingConfig",
    "PipelineVideoRecorder",
    "PointCloudData",
    "PointCloudRenderStats",
    "PointCloudViewConfig",
    "PointCloudVisualizer",
    "allocate_recording_paths",
    "backproject_depth_to_pointcloud",
    "build_pipeline_recorder",
    "parse_pointcloud_view_config",
    "render_pointcloud_depth",
    "render_rgb_and_pointcloud",
    "save_pointcloud_ply",
    "_ACCENT",
    "_BACKGROUND",
    "_DIVIDER",
    "_FOOTER",
    "_TEXT",
    "_TEXT_MUTED",
    "_UNAVAILABLE",
    "_WARNING",
    "_color_scale",
    "_colored_depth",
    "_label",
]
