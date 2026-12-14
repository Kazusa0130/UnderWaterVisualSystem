"""Automatic per-run video recording for the main stereo semantic-depth perception pipeline."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
import re
import shutil
import subprocess
from typing import TYPE_CHECKING

import cv2
import numpy as np

from config import (
    DEFAULT_FPS,
    OUTPUT_DATA_SUBDIR,
    OUTPUT_DIR,
    PROJECT_ROOT,
    RAW_DATA_SUBDIR,
    REPROJECT_DATA_SUBDIR,
    RECORDING_CODEC,
    RECORDING_ENABLED,
    RECORDING_EXTENSION,
    RECORDING_INDEX_WIDTH,
    RECORDING_SYNC_PAIR_INDEX,
)
from visualization.pointcloud import (
    PointCloudRenderStats,
    PointCloudViewConfig,
    PointCloudVisualizer,
    render_rgb_and_pointcloud,
)
from visualization.semantic import render_rgb_waypoint_debug

if TYPE_CHECKING:
    from depth.geometry import StereoGeometry
    from segmentation.pipeline import PerceptionResult


@dataclass(frozen=True)
class PipelineRecordingConfig:
    """Configuration for automatic raw stereo, RGB overlay, and pointcloud video saving."""

    enabled: bool = RECORDING_ENABLED
    output_root: Path | str = OUTPUT_DIR
    raw_subdir: str = RAW_DATA_SUBDIR
    output_subdir: str = OUTPUT_DATA_SUBDIR
    fps: float = DEFAULT_FPS
    codec: str = RECORDING_CODEC
    extension: str = RECORDING_EXTENSION
    index_width: int = RECORDING_INDEX_WIDTH
    sync_pair_index: bool = RECORDING_SYNC_PAIR_INDEX
    reproject_subdir: str = REPROJECT_DATA_SUBDIR

    def __post_init__(self) -> None:
        if not all((self.raw_subdir, self.output_subdir, self.reproject_subdir)):
            raise ValueError("Recording subdirectories must be nonempty")
        if self.fps <= 0:
            raise ValueError("fps must be positive")
        if self.index_width < 1:
            raise ValueError("index_width must be at least 1")
        if not str(self.extension).startswith("."):
            raise ValueError("extension must start with '.' (e.g. '.mp4')")
        if self.codec not in ("h264", "mp4v"):
            raise ValueError(f"Unsupported codec {self.codec!r}; expected 'h264' or 'mp4v'")


def parse_pointcloud_view_config(raw: Mapping | None) -> PointCloudViewConfig:
    """Parse a YAML/dict pointcloud_visualization block into PointCloudViewConfig."""
    if not raw:
        return PointCloudViewConfig()
    cfg = dict(raw)
    if "camera_pos_m" in cfg:
        cfg["camera_pos_m"] = tuple(float(v) for v in cfg["camera_pos_m"])
    if "look_at_m" in cfg:
        cfg["look_at_m"] = tuple(float(v) for v in cfg["look_at_m"])
    if "obstacle_color_bgr" in cfg:
        cfg["obstacle_color_bgr"] = tuple(int(v) for v in cfg["obstacle_color_bgr"])
    if "glass_color_bgr" in cfg:
        cfg["glass_color_bgr"] = tuple(int(v) for v in cfg["glass_color_bgr"])
    return PointCloudViewConfig(**cfg)


def _next_folder_index(directory: Path) -> int:
    """Return the next 1-based sequential index for files in ``directory``.

    Uses both the current file count and the highest existing ``<folder>_<num>`` suffix
    so numbering increments cleanly with folder contents while never overwriting files.
    """
    existing_files = [item for item in directory.iterdir() if item.is_file()]
    pattern = re.compile(rf"^{re.escape(directory.name)}_(\d+)(?:\.[^.]+)?$")
    max_numbered = 0
    for item in existing_files:
        match = pattern.match(item.name)
        if match:
            max_numbered = max(max_numbered, int(match.group(1)))
    return max(len(existing_files), max_numbered) + 1


def allocate_recording_paths(
    output_root: Path | str,
    *,
    raw_subdir: str = "raw_data",
    output_subdir: str = "output_data",
    reproject_subdir: str = REPROJECT_DATA_SUBDIR,
    extension: str = ".mp4",
    index_width: int = 3,
    sync_pair_index: bool = True,
) -> tuple[Path, Path, Path, int]:
    """Allocate non-colliding ``<parent>_<index>.<ext>`` paths under ``output_root``."""
    root = Path(output_root)
    directories = [root / name for name in (raw_subdir, output_subdir, reproject_subdir)]
    if len({directory.resolve() for directory in directories}) != len(directories):
        raise ValueError("Recording subdirectories must be distinct")
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
    indices = [_next_folder_index(directory) for directory in directories]
    if sync_pair_index:
        indices = [max(indices)] * len(directories)
    raw_path, output_path, reproject_path = [
        directory / f"{directory.name}_{idx:0{index_width}d}{extension}"
        for directory, idx in zip(directories, indices)
    ]
    return raw_path, output_path, reproject_path, indices[0]


class _VideoStreamWriter:
    """MP4 video writer preferring ffmpeg H.264 (yuv420p) with OpenCV mp4v fallback."""

    def __init__(
        self,
        path: Path,
        width: int,
        height: int,
        fps: float,
        *,
        codec: str = "h264",
    ) -> None:
        self.path = Path(path)
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self._proc: subprocess.Popen | None = None
        self._cv_writer: cv2.VideoWriter | None = None
        self.actual_codec = codec

        self.path.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg_bin = (
            shutil.which("ffmpeg")
            if (codec == "h264" and self.width % 2 == 0 and self.height % 2 == 0)
            else None
        )
        if ffmpeg_bin is not None:
            cmd = [
                ffmpeg_bin,
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{self.width}x{self.height}",
                "-r",
                f"{self.fps:.6f}",
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "20",
                "-preset",
                "fast",
                "-movflags",
                "+faststart",
                str(self.path),
            ]
            self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            self.actual_codec = "h264"
        else:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._cv_writer = cv2.VideoWriter(
                str(self.path), fourcc, self.fps, (self.width, self.height)
            )
            if not self._cv_writer.isOpened():
                raise OSError(f"Cannot open video writer for {self.path}")
            self.actual_codec = "mp4v"

    def write(self, frame_bgr: np.ndarray) -> None:
        if frame_bgr.shape[1] != self.width or frame_bgr.shape[0] != self.height:
            raise ValueError(
                f"Expected frame size ({self.width}x{self.height}), "
                f"got ({frame_bgr.shape[1]}x{frame_bgr.shape[0]})"
            )
        contiguous = np.ascontiguousarray(frame_bgr, dtype=np.uint8)
        if self._proc is not None and self._proc.stdin is not None:
            self._proc.stdin.write(contiguous.tobytes())
        elif self._cv_writer is not None:
            self._cv_writer.write(contiguous)

    def close(self) -> None:
        if self._proc is not None:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
            ret = self._proc.wait()
            self._proc = None
            if ret != 0:
                raise RuntimeError(f"ffmpeg failed with exit code {ret} for {self.path}")
        if self._cv_writer is not None:
            self._cv_writer.release()
            self._cv_writer = None


def _pack_raw_stereo(left_bgr: np.ndarray, right_bgr: np.ndarray) -> np.ndarray:
    """Pack raw left/right stereo frames side-by-side into a single BGR frame."""
    if left_bgr.ndim != 3 or right_bgr.ndim != 3 or left_bgr.shape[2] != 3 or right_bgr.shape[2] != 3:
        raise ValueError("Expected H x W x 3 uint8 BGR stereo frames")
    if left_bgr.shape[:2] != right_bgr.shape[:2]:
        right_bgr = cv2.resize(
            right_bgr, (left_bgr.shape[1], left_bgr.shape[0]), interpolation=cv2.INTER_LINEAR
        )
    return np.hstack((np.ascontiguousarray(left_bgr, dtype=np.uint8), np.ascontiguousarray(right_bgr, dtype=np.uint8)))


class PipelineVideoRecorder:
    """Save raw stereo, RGB overlay, and reprojected pointcloud videos per pipeline run."""

    def __init__(
        self,
        config: PipelineRecordingConfig | None = None,
        *,
        pointcloud_config: PointCloudViewConfig | None = None,
        visualizer: PointCloudVisualizer | None = None,
        project_root: Path | None = None,
    ) -> None:
        self.config = config or PipelineRecordingConfig()
        root = Path(self.config.output_root)
        if not root.is_absolute():
            root = (project_root or PROJECT_ROOT) / root
        self.output_root = root
        self.pointcloud_config = pointcloud_config or PointCloudViewConfig()
        self._visualizer = visualizer
        self.raw_video_path: Path | None = None
        self.output_video_path: Path | None = None
        self.reproject_video_path: Path | None = None
        self.run_index: int | None = None
        self._raw_writer: _VideoStreamWriter | None = None
        self._output_writer: _VideoStreamWriter | None = None
        self._reproject_writer: _VideoStreamWriter | None = None
        self.frames_recorded: int = 0
        self.last_rgb_panel: np.ndarray | None = None
        self.last_pointcloud_panel: np.ndarray | None = None
        self._last_pair_panel: np.ndarray | None = None
        self.last_pointcloud_stats: PointCloudRenderStats | None = None
        self._closed = False

    @property
    def last_pair_panel(self) -> np.ndarray | None:
        """Compose the latest side-by-side preview only when a consumer requests it."""
        if self.last_rgb_panel is None or self.last_pointcloud_panel is None:
            return None
        if self._last_pair_panel is None:
            self._last_pair_panel = render_rgb_and_pointcloud(self.last_rgb_panel, self.last_pointcloud_panel)
        return self._last_pair_panel

    def _ensure_visualizer(self) -> PointCloudVisualizer:
        if self._visualizer is None:
            self._visualizer = PointCloudVisualizer(self.pointcloud_config)
        return self._visualizer

    def _ensure_writers(
        self, raw_frame: np.ndarray, output_frame: np.ndarray, reproject_frame: np.ndarray
    ) -> None:
        if self._reproject_writer is not None:
            return
        raw_path, output_path, reproject_path, run_idx = allocate_recording_paths(
            self.output_root,
            raw_subdir=self.config.raw_subdir,
            output_subdir=self.config.output_subdir,
            reproject_subdir=self.config.reproject_subdir,
            extension=self.config.extension,
            index_width=self.config.index_width,
            sync_pair_index=self.config.sync_pair_index,
        )
        self.raw_video_path = raw_path
        self.output_video_path = output_path
        self.reproject_video_path = reproject_path
        self.run_index = run_idx

        def open_writer(path: Path, frame: np.ndarray) -> _VideoStreamWriter:
            height, width = frame.shape[:2]
            return _VideoStreamWriter(path, width, height, self.config.fps, codec=self.config.codec)

        try:
            self._raw_writer = open_writer(raw_path, raw_frame)
            self._output_writer = open_writer(output_path, output_frame)
            self._reproject_writer = open_writer(reproject_path, reproject_frame)
        except Exception:
            self.close()
            raise

    def record(
        self,
        raw_left_bgr: np.ndarray,
        raw_right_bgr: np.ndarray,
        result: PerceptionResult,
        *,
        geometry: StereoGeometry,
    ) -> None:
        """Append the raw stereo, RGB overlay, and pointcloud frames for one input."""
        if not self.config.enabled or self._closed:
            return
        raw_stereo = _pack_raw_stereo(raw_left_bgr, raw_right_bgr)
        rgb_panel = render_rgb_waypoint_debug(result)
        sem_obs_mask = (
            result.fusion.obstacle_only_mask
            if result.fusion.obstacle_only_mask is not None
            else result.fusion.semantic_obstacle_mask
        )
        sem_glass_mask = result.fusion.glass_mask
        eff_depth = (
            result.fusion.effective_depth_m
            if result.fusion.effective_depth_m is not None
            else result.depth.depth_m
        )
        eff_valid = (
            result.fusion.effective_valid_mask
            if result.fusion.effective_valid_mask is not None
            else result.depth.valid_mask
        )
        visualizer = self._ensure_visualizer()
        pc_panel, pc_stats = visualizer.render(
            eff_depth,
            eff_valid,
            fx=float(geometry.fx),
            fy=float(geometry.fy),
            cx=float(geometry.cx),
            cy=float(geometry.cy),
            left_bgr=result.depth.left,
            obstacle_mask=sem_obs_mask,
            glass_mask=sem_glass_mask,
            waypoint_plan=result.fusion.waypoint_plan,
            frame_id=result.frame_id,
        )
        self._ensure_writers(raw_stereo, rgb_panel, pc_panel)
        assert self._raw_writer is not None and self._output_writer is not None
        assert self._reproject_writer is not None
        self._raw_writer.write(raw_stereo)
        self._output_writer.write(rgb_panel)
        self._reproject_writer.write(pc_panel)
        self.frames_recorded += 1
        self.last_rgb_panel = rgb_panel
        self.last_pointcloud_panel = pc_panel
        self._last_pair_panel = None
        self.last_pointcloud_stats = pc_stats

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        errors: list[Exception] = []
        for writer in (self._raw_writer, self._output_writer, self._reproject_writer):
            if writer is not None:
                try:
                    writer.close()
                except Exception as exc:
                    errors.append(exc)
        self._raw_writer = None
        self._output_writer = None
        self._reproject_writer = None
        if errors:
            raise errors[0]

    def summary(self) -> dict:
        return {
            "reproject_video_path": str(self.reproject_video_path) if self.reproject_video_path is not None else None,
            "enabled": bool(self.config.enabled),
            "run_index": self.run_index,
            "frames_recorded": int(self.frames_recorded),
            "fps": float(self.config.fps),
            "raw_video_path": str(self.raw_video_path) if self.raw_video_path is not None else None,
            "output_video_path": str(self.output_video_path) if self.output_video_path is not None else None,
        }


def build_pipeline_recorder(
    config: Mapping | None,
    *,
    fps: float = DEFAULT_FPS,
    enabled_override: bool | None = None,
    output_root_override: Path | str | None = None,
    visualizer: PointCloudVisualizer | None = None,
    project_root: Path | None = None,
) -> PipelineVideoRecorder | None:
    """Create a PipelineVideoRecorder from a semantic_avoidance.yaml mapping when enabled."""
    cfg_map = config or {}
    rec_raw = dict(cfg_map.get("recording") or {})
    enabled = (
        bool(rec_raw.get("enabled", RECORDING_ENABLED))
        if enabled_override is None
        else bool(enabled_override)
    )
    if not enabled:
        return None
    rec_raw["enabled"] = True
    if output_root_override is not None:
        rec_raw["output_root"] = output_root_override
    rec_raw.setdefault("output_root", OUTPUT_DIR)
    rec_raw.setdefault("raw_subdir", RAW_DATA_SUBDIR)
    rec_raw.setdefault("output_subdir", OUTPUT_DATA_SUBDIR)
    rec_raw.setdefault("fps", float(fps))
    if fps > 0:
        rec_raw["fps"] = float(fps)
    rec_cfg = PipelineRecordingConfig(**rec_raw)
    pc_cfg = parse_pointcloud_view_config(cfg_map.get("pointcloud_visualization"))
    return PipelineVideoRecorder(
        rec_cfg,
        pointcloud_config=pc_cfg,
        visualizer=visualizer,
        project_root=project_root,
    )
