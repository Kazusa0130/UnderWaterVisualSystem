"""Interactive PyQt5 visual demo and offline comparison exporter for LiteAnyStereo V2-M (Primary) vs comparison benchmarks."""

from __future__ import annotations

import argparse
import json
from math import ceil, degrees
from pathlib import Path
import sys

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from algorithms.avoidance import AvoidanceResult
from config import REPLAY_CONFIG_PATH, VIDEO_PATH, resolve_project_path
from depth import (
    COMPARISON_MATCHER_TYPE,
    PRIMARY_MATCHER_TYPE,
)
from pipeline import (
    DEFAULT_COMPARE_KEYS,
    DEPTH_METHODS,
    DEPTH_METHOD_MAP,
    DepthMethodSpec,
    MethodFrameOutput,
    StereoVideoPipeline,
    compute_depth_agreement,
)
from visualization import (
    _ACCENT,
    _BACKGROUND,
    _DIVIDER,
    _FOOTER,
    _TEXT_MUTED,
    _UNAVAILABLE,
    _WARNING,
    _color_scale,
    _colored_depth,
    _label,
)

DemoMethodSpec = DepthMethodSpec
DemoPipeline = StereoVideoPipeline
DEMO_METHODS: tuple[DepthMethodSpec, ...] = DEPTH_METHODS
DEFAULT_GRID_KEYS: tuple[str, ...] = DEFAULT_COMPARE_KEYS
_METHOD_MAP: dict[str, DepthMethodSpec] = DEPTH_METHOD_MAP
LAPLACIAN_STENCIL = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))

_FREE_COLOR = (113, 195, 70)
_OCCUPIED_COLOR = (57, 69, 240)
_UNKNOWN_COLOR = (123, 119, 114)
_SELECTED_COLOR = (69, 219, 254)


def _draw_avoidance_overlay(
    canvas_left: np.ndarray,
    plan: AvoidanceResult,
) -> np.ndarray:
    overlay = canvas_left.copy()
    height, width = overlay.shape[:2]
    roi_row = plan.roi_start_row
    cv2.line(overlay, (0, roi_row), (width - 1, roi_row), (240, 239, 227), 1)
    states = np.full((width, 3), _FREE_COLOR, dtype=np.uint8)
    states[plan.unknown_columns] = _UNKNOWN_COLOR
    states[plan.occupied_columns] = _OCCUPIED_COLOR
    overlay[-8:] = states
    if plan.selected is not None and plan.heading_rad is not None:
        center_col = round(plan.selected.center_col)
        cv2.rectangle(
            overlay,
            (plan.selected.start_col, roi_row),
            (plan.selected.stop_col - 1, height - 1),
            _SELECTED_COLOR,
            1,
        )
        cv2.line(overlay, (center_col, roi_row), (center_col, height - 1), _SELECTED_COLOR, 1)
    return overlay


def render_single_method_canvas(
    output: MethodFrameOutput,
    *,
    frame_id: int,
    fps: float,
    display_max_m: float,
    geometry_verified: bool,
    show_avoidance: bool = True,
) -> np.ndarray:
    """Render a side-by-side single-method demo frame with telemetry and depth scale."""
    left_pane = _draw_avoidance_overlay(output.depth.left, output.plan) if show_avoidance else output.depth.left
    depth_pane = _colored_depth(output.active_depth_m, output.active_valid, display_max_m)
    height, width = left_pane.shape[:2]
    header_h, footer_h = 56, 48
    canvas = np.full((header_h + height + footer_h, width * 2, 3), _BACKGROUND, dtype=np.uint8)
    canvas[header_h:header_h + height, :width] = left_pane
    canvas[header_h:header_h + height, width:] = depth_pane
    canvas[32:header_h + height, width] = _DIVIDER
    canvas[31:33] = _DIVIDER

    _label(canvas, f"STEREO DEPTH DEMO  /  {output.spec.label}", (16, 23), scale=0.68, bold=True)
    _label(
        canvas,
        f"FRAME {frame_id:04d}   /   {frame_id / fps:06.1f} s",
        (canvas.shape[1] - 16, 23),
        color=_TEXT_MUTED,
        right_aligned=True,
    )

    if output.plan.selected is not None and output.plan.heading_rad is not None:
        nav_text = (
            f"HEADING {degrees(output.plan.heading_rad):+.1f} deg  |  "
            f"gap {output.plan.selected.width_columns}/{output.plan.selected.min_columns} px  |  "
            f"{output.plan.selected.passage_depth_m:.2f} m"
        )
        nav_color = _SELECTED_COLOR
    else:
        nav_text = f"STOP ({output.plan.stop_reason or 'no_safe_corridor'})"
        nav_color = _OCCUPIED_COLOR

    _label(canvas, f"RECTIFIED LEFT  |  {nav_text}", (16, 48), scale=0.48, color=nav_color, bold=True)
    med = output.median_depth_m
    med_str = f"{med:.2f} m" if med is not None else "n/a"
    _label(
        canvas,
        f"VALID {output.valid_ratio:.1%}  |  MEDIAN {med_str}  |  {output.latency_ms:.1f} ms",
        (canvas.shape[1] - 16, 48),
        scale=0.48,
        color=_ACCENT,
        right_aligned=True,
        bold=True,
    )

    footer_top = header_h + height
    canvas[footer_top:] = _FOOTER
    footer_y = footer_top + 29
    scale_label = "METRIC DEPTH" if geometry_verified else "REPLAY  /  ESTIMATED SCALE"
    _label(canvas, scale_label, (16, footer_y), color=_TEXT_MUTED if geometry_verified else _WARNING)
    scale_w = min(320, width - 80)
    scale_start = width + (width - scale_w) // 2
    scale_end = scale_start + scale_w
    canvas[footer_top + 16:footer_top + 31, scale_start:scale_end] = _color_scale(scale_w)
    _label(canvas, "NEAR 0", (scale_start - 10, footer_y), right_aligned=True)
    _label(canvas, f"{display_max_m:g}+ m", (scale_end + 10, footer_y))
    invalid_x = canvas.shape[1] - 120
    cv2.rectangle(canvas, (invalid_x, footer_top + 16), (invalid_x + 15, footer_top + 30), _DIVIDER, 1)
    canvas[footer_top + 17:footer_top + 30, invalid_x + 1:invalid_x + 15] = _UNAVAILABLE
    _label(canvas, "NO DEPTH", (invalid_x + 22, footer_y), color=_TEXT_MUTED)
    return canvas


def render_grid_canvas(
    left_bgr: np.ndarray,
    method_outputs: list[MethodFrameOutput],
    *,
    frame_id: int,
    fps: float,
    display_max_m: float,
    geometry_verified: bool,
    tile_width: int = 520,
) -> np.ndarray:
    """Render Left View alongside primary LiteAnyStereo V2-M and comparison benchmark depths."""
    src_h, src_w = left_bgr.shape[:2]
    tile_w = tile_width + (tile_width % 2)
    tile_h = round(src_h * tile_w / src_w)
    tile_h += tile_h % 2

    by_key = {out.spec.key: out for out in method_outputs}
    primary_out = by_key.get(PRIMARY_MATCHER_TYPE)

    left_tile = cv2.resize(left_bgr, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
    panes: list[tuple[str, np.ndarray, str, tuple[int, int, int]]] = [
        ("RECTIFIED LEFT", left_tile, f"{src_w}x{src_h}", (238, 241, 244))
    ]
    for out in method_outputs:
        colored = _colored_depth(out.active_depth_m, out.active_valid, display_max_m)
        tile = cv2.resize(colored, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        nav = (
            f"{degrees(out.plan.heading_rad):+.0f}deg"
            if out.plan.heading_rad is not None
            else "STOP"
        )
        diff_tag = ""
        if primary_out is not None and out.spec.role != "primary":
            agreement = compute_depth_agreement(primary_out, out)
            if agreement["median_abs_diff_m"] is not None:
                diff_tag = f" | d{agreement['median_abs_diff_m']:.2f}m"
        meta = f"{out.valid_ratio:.1%} | {out.latency_ms:.0f}ms | {nav}{diff_tag}"
        title_color = _SELECTED_COLOR if out.spec.role == "primary" else _ACCENT
        panes.append((out.spec.label, tile, meta, title_color))

    if len(panes) in {2, 4}:
        cols = 2
    elif len(panes) <= 9:
        cols = 3
    else:
        cols = 4
    rows = ceil(len(panes) / cols)
    header_h, cell_bar_h, footer_h = 44, 28, 46
    cell_h = cell_bar_h + tile_h
    total_w = cols * tile_w
    total_h = header_h + rows * cell_h + footer_h

    canvas = np.full((total_h, total_w, 3), _BACKGROUND, dtype=np.uint8)
    compare_names = [
        out.spec.label.replace(" [COMPARE]", "").replace(" RT", "")
        for out in method_outputs
        if out.spec.role != "primary"
    ]
    compare_suffix = " & ".join(compare_names) if compare_names else "DEPTH"
    frame_meta = f"FRAME {frame_id:04d}  /  {frame_id / fps:06.1f} s"
    meta_w = cv2.getTextSize(frame_meta, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)[0][0]
    max_title_w = max(160, total_w - meta_w - 48)
    title_text = f"STEREO DEPTH  /  LITEANYSTEREO V2-M vs {compare_suffix}"
    title_scale = 0.54 if cols == 2 else 0.60
    while (
        title_scale > 0.36
        and cv2.getTextSize(title_text, cv2.FONT_HERSHEY_DUPLEX, title_scale, 1)[0][0] > max_title_w
    ):
        title_scale -= 0.03
    _label(
        canvas,
        title_text,
        (16, 30),
        scale=title_scale,
        bold=True,
    )
    _label(
        canvas,
        frame_meta,
        (total_w - 16, 29),
        color=_TEXT_MUTED,
        right_aligned=True,
    )
    canvas[header_h - 2:header_h] = _DIVIDER

    for idx, (title, tile, meta, title_color) in enumerate(panes):
        row = idx // cols
        col = idx % cols
        y0 = header_h + row * cell_h
        x0 = col * tile_w
        _label(canvas, title, (x0 + 10, y0 + 20), scale=0.46, color=title_color, bold=True)
        _label(canvas, meta, (x0 + tile_w - 10, y0 + 20), scale=0.42, color=_TEXT_MUTED, right_aligned=True)
        canvas[y0 + cell_bar_h:y0 + cell_h, x0:x0 + tile_w] = tile
        if col > 0:
            canvas[y0:y0 + cell_h, x0] = _DIVIDER
        if row > 0:
            canvas[y0, x0:x0 + tile_w] = _DIVIDER

    footer_top = header_h + rows * cell_h
    canvas[footer_top:] = _FOOTER
    footer_y = footer_top + 28
    scale_label = "METRIC DEPTH" if geometry_verified else "REPLAY  /  ESTIMATED SCALE"
    footer_scale = 0.46 if total_w < 1100 else 0.50
    _label(
        canvas,
        scale_label,
        (16, footer_y),
        scale=footer_scale,
        color=_TEXT_MUTED if geometry_verified else _WARNING,
    )

    left_end = 16 + cv2.getTextSize(scale_label, cv2.FONT_HERSHEY_SIMPLEX, footer_scale, 1)[0][0]
    near_w = cv2.getTextSize("NEAR 0", cv2.FONT_HERSHEY_SIMPLEX, footer_scale, 1)[0][0]
    far_text = f"{display_max_m:g}+ m"
    far_w = cv2.getTextSize(far_text, cv2.FONT_HERSHEY_SIMPLEX, footer_scale, 1)[0][0]
    invalid_x = total_w - 126
    available_bar = invalid_x - left_end - near_w - far_w - 56
    scale_w = max(60, min(320, available_bar))
    bar_region_left = left_end + near_w + 24
    bar_region_right = invalid_x - far_w - 24
    scale_start = min(
        max(bar_region_left, (bar_region_left + bar_region_right - scale_w) // 2),
        max(0, total_w - scale_w),
    )
    scale_end = scale_start + scale_w
    canvas[footer_top + 15:footer_top + 30, scale_start:scale_end] = _color_scale(scale_w)
    _label(canvas, "NEAR 0", (scale_start - 10, footer_y), scale=footer_scale, right_aligned=True)
    _label(canvas, far_text, (scale_end + 10, footer_y), scale=footer_scale)
    cv2.rectangle(canvas, (invalid_x, footer_top + 15), (invalid_x + 15, footer_top + 29), _DIVIDER, 1)
    canvas[footer_top + 16:footer_top + 29, invalid_x + 1:invalid_x + 15] = _UNAVAILABLE
    _label(canvas, "NO DEPTH", (invalid_x + 22, footer_y), scale=footer_scale, color=_TEXT_MUTED)
    return canvas


def export_demo_video(
    pipeline: DemoPipeline,
    output_dir: Path,
    *,
    method_keys: list[str],
    start_frame: int,
    max_frames: int,
    stride: int,
    display_max_m: float,
    tile_width: int,
) -> dict:
    """Render an offline primary-vs-comparison depth video, keyframes, and quantitative summary."""
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"choose a new output directory: {output_dir}")

    frame_ids = [
        fid
        for fid in range(start_frame, min(pipeline.total_frames, start_frame + max_frames * stride), stride)
    ]
    if not frame_ids:
        raise ValueError("No frames selected for export")

    per_method_outputs: dict[str, list[MethodFrameOutput]] = {}
    method_summaries: list[dict] = []
    for key in method_keys:
        # Warm up first frame so GPU kernel init is excluded from per-frame latency
        _ = pipeline.run_method(frame_ids[0], key)
        outputs: list[MethodFrameOutput] = []
        roughness_sum = 0.0
        roughness_count = 0
        depth_samples: list[np.ndarray] = []
        for fid in frame_ids:
            out = pipeline.run_method(fid, key)
            outputs.append(out)
            active_disp = out.depth.disparity_px
            stencil = cv2.erode(out.active_valid.astype(np.uint8), LAPLACIAN_STENCIL).astype(bool)
            if stencil.any():
                lap = cv2.Laplacian(np.nan_to_num(active_disp, nan=0.0), cv2.CV_32F, ksize=1)
                roughness_sum += float(np.abs(lap[stencil]).sum(dtype=np.float64))
                roughness_count += int(np.count_nonzero(stencil))
            if out.active_valid.any():
                depth_samples.append(out.active_depth_m[out.active_valid][::32])
        per_method_outputs[key] = outputs
        latencies = [o.latency_ms for o in outputs]
        valids = [o.valid_ratio for o in outputs]
        headings = sum(1 for o in outputs if o.plan.heading_rad is not None)
        all_depths = (
            np.concatenate(depth_samples) if depth_samples else np.array([], dtype=np.float32)
        )
        percentiles = (
            np.percentile(all_depths, [10, 50, 90]).tolist()
            if all_depths.size
            else [None, None, None]
        )
        mean_ms = float(np.mean(latencies))
        method_summaries.append(
            {
                "method": key,
                "role": _METHOD_MAP[key].role,
                "label": _METHOD_MAP[key].label,
                "mean_valid_ratio": float(np.mean(valids)),
                "mean_latency_ms": mean_ms,
                "processing_fps": float(1000.0 / mean_ms) if mean_ms > 0 else 0.0,
                "mean_abs_disparity_laplacian_px": (
                    roughness_sum / roughness_count if roughness_count else None
                ),
                "depth_p10_m": percentiles[0],
                "depth_p50_m": percentiles[1],
                "depth_p90_m": percentiles[2],
                "heading_frames": headings,
                "stop_frames": len(outputs) - headings,
                "mean_occupied_column_ratio": float(
                    np.mean([float(o.plan.occupied_columns.mean()) for o in outputs])
                ),
                "mean_unknown_column_ratio": float(
                    np.mean([float(o.plan.unknown_columns.mean()) for o in outputs])
                ),
            }
        )
        print(
            f"[export] {_METHOD_MAP[key].label:28s} | valid={np.mean(valids):5.1%} | "
            f"{mean_ms:6.1f} ms ({1000.0 / mean_ms:4.1f} FPS) | heading={headings}/{len(outputs)}",
            flush=True,
        )
        if _METHOD_MAP[key].is_gpu:
            pipeline.release_estimators()

    comparison_benchmarks: dict[str, dict] = {}
    if PRIMARY_MATCHER_TYPE in per_method_outputs:
        for ref_key in method_keys:
            if ref_key == PRIMARY_MATCHER_TYPE:
                continue
            agreements = [
                compute_depth_agreement(p, r)
                for p, r in zip(
                    per_method_outputs[PRIMARY_MATCHER_TYPE],
                    per_method_outputs[ref_key],
                )
            ]
            maes = [a["mean_abs_diff_m"] for a in agreements if a["mean_abs_diff_m"] is not None]
            meds = [a["median_abs_diff_m"] for a in agreements if a["median_abs_diff_m"] is not None]
            comparison_benchmarks[ref_key] = {
                "primary": PRIMARY_MATCHER_TYPE,
                "reference": ref_key,
                "mean_overlap_ratio": float(np.mean([a["overlap_ratio"] for a in agreements])),
                "mean_abs_depth_diff_m": float(np.mean(maes)) if maes else None,
                "median_abs_depth_diff_m": float(np.mean(meds)) if meds else None,
                "nav_state_agreement_ratio": float(
                    np.mean([1.0 if a["nav_state_match"] else 0.0 for a in agreements])
                ),
            }
    comparison_vs_reference = comparison_benchmarks.get(COMPARISON_MATCHER_TYPE)

    output_dir.mkdir(parents=True, exist_ok=False)
    video_path = output_dir / "demo_comparison.mp4"
    key_indices = sorted({0, len(frame_ids) // 2, len(frame_ids) - 1})
    keyframe_names: list[str] = []
    writer = None
    try:
        for idx, fid in enumerate(frame_ids):
            frame_outputs = [per_method_outputs[key][idx] for key in method_keys]
            rect_left = frame_outputs[0].depth.left
            canvas = render_grid_canvas(
                rect_left,
                frame_outputs,
                frame_id=fid,
                fps=pipeline.fps,
                display_max_m=display_max_m,
                geometry_verified=pipeline.geometry.verified,
                tile_width=tile_width,
            )
            if writer is None:
                gh, gw = canvas.shape[:2]
                writer = cv2.VideoWriter(
                    str(video_path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    pipeline.fps / max(1, stride),
                    (gw, gh),
                )
                if not writer.isOpened():
                    raise OSError(f"cannot create demo video: {video_path}")
            writer.write(canvas)
            if idx in key_indices:
                kf_name = f"keyframe_{fid:04d}.png"
                cv2.imwrite(str(output_dir / kf_name), canvas)
                keyframe_names.append(kf_name)
    finally:
        if writer is not None:
            writer.release()

    check = cv2.VideoCapture(str(video_path))
    try:
        ok, check_frame = check.read()
        if not ok or check_frame is None:
            raise OSError(f"failed to verify demo video: {video_path}")
    finally:
        check.release()

    summary = {
        "video": str(pipeline.video_path),
        "output_dir": str(output_dir),
        "demo_video": video_path.name,
        "keyframes": keyframe_names,
        "frames": len(frame_ids),
        "frame_ids": frame_ids,
        "display_max_m": display_max_m,
        "geometry_verified": pipeline.geometry.verified,
        "methods": method_summaries,
        "comparison_vs_reference": comparison_vs_reference,
        "comparison_benchmarks": comparison_benchmarks,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return summary


def launch_gui(
    pipeline: DemoPipeline,
    *,
    initial_method: str = "__compare__",
    initial_frame: int = 1820,
    display_max_m: float = 5.0,
) -> int:
    """Launch an interactive PyQt5 visual demo window."""
    from PyQt5 import QtCore, QtGui, QtWidgets

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)

    class StereoDemoWindow(QtWidgets.QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self.setWindowTitle(
                "Underwater Stereo Depth — LiteAnyStereo V2-M (Primary) vs FoundationStereo (Reference)"
            )
            self.resize(1380, 860)
            self.setStyleSheet(
                "QMainWindow { background-color: #16181c; color: #eef1f4; }"
                "QLabel { color: #eef1f4; font-size: 13px; }"
                "QComboBox, QPushButton, QCheckBox, QDoubleSpinBox { "
                "background-color: #23272e; color: #eef1f4; border: 1px solid #3a404a; "
                "padding: 5px 10px; border-radius: 4px; }"
                "QPushButton:hover { background-color: #2f353f; }"
            )

            self.current_frame = max(0, min(initial_frame, pipeline.total_frames - 1))
            self.playing = False
            self._last_bgr: np.ndarray | None = None

            central = QtWidgets.QWidget()
            self.setCentralWidget(central)
            layout = QtWidgets.QVBoxLayout(central)
            layout.setContentsMargins(12, 10, 12, 10)
            layout.setSpacing(8)

            controls = QtWidgets.QHBoxLayout()
            controls.addWidget(QtWidgets.QLabel("Method:"))
            self.method_combo = QtWidgets.QComboBox()
            self.method_combo.addItem(
                "Compare: LiteAnyStereo V2-M (Primary) vs FoundationStereo (Reference)",
                "__compare__",
            )
            for spec in DEMO_METHODS:
                self.method_combo.addItem(spec.label, spec.key)
            target_mode = "__compare__" if initial_method == "__grid__" else initial_method
            default_idx = self.method_combo.findData(target_mode)
            if default_idx >= 0:
                self.method_combo.setCurrentIndex(default_idx)
            self.method_combo.currentIndexChanged.connect(self.render_current)
            controls.addWidget(self.method_combo)

            self.avoidance_check = QtWidgets.QCheckBox("Avoidance Overlay")
            self.avoidance_check.setChecked(True)
            self.avoidance_check.stateChanged.connect(self.render_current)
            controls.addWidget(self.avoidance_check)

            controls.addWidget(QtWidgets.QLabel("Max Depth (m):"))
            self.depth_max_spin = QtWidgets.QDoubleSpinBox()
            self.depth_max_spin.setRange(1.0, 20.0)
            self.depth_max_spin.setSingleStep(0.5)
            self.depth_max_spin.setValue(display_max_m)
            self.depth_max_spin.valueChanged.connect(self.render_current)
            controls.addWidget(self.depth_max_spin)

            controls.addStretch(1)
            self.prev_btn = QtWidgets.QPushButton("< Prev")
            self.prev_btn.clicked.connect(lambda: self.step_frame(-1))
            controls.addWidget(self.prev_btn)

            self.play_btn = QtWidgets.QPushButton("Play")
            self.play_btn.clicked.connect(self.toggle_play)
            controls.addWidget(self.play_btn)

            self.next_btn = QtWidgets.QPushButton("Next >")
            self.next_btn.clicked.connect(lambda: self.step_frame(1))
            controls.addWidget(self.next_btn)
            layout.addLayout(controls)

            self.image_label = QtWidgets.QLabel()
            self.image_label.setAlignment(QtCore.Qt.AlignCenter)
            self.image_label.setMinimumSize(640, 360)
            self.image_label.setStyleSheet("background-color: #101215; border: 1px solid #2c313a;")
            layout.addWidget(self.image_label, stretch=1)

            slider_row = QtWidgets.QHBoxLayout()
            self.frame_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            self.frame_slider.setRange(0, pipeline.total_frames - 1)
            self.frame_slider.setValue(self.current_frame)
            self.frame_slider.valueChanged.connect(self.on_slider)
            slider_row.addWidget(self.frame_slider, stretch=1)

            self.frame_info = QtWidgets.QLabel()
            self.frame_info.setMinimumWidth(190)
            slider_row.addWidget(self.frame_info)
            layout.addLayout(slider_row)

            self.status_bar = self.statusBar()
            self.timer = QtCore.QTimer(self)
            self.timer.timeout.connect(lambda: self.step_frame(1))

            self.render_current()

        def toggle_play(self) -> None:
            self.playing = not self.playing
            if self.playing:
                self.play_btn.setText("Pause")
                interval = max(40, int(1000 / pipeline.fps))
                self.timer.start(interval)
            else:
                self.play_btn.setText("Play")
                self.timer.stop()

        def step_frame(self, delta: int) -> None:
            nxt = (self.current_frame + delta) % pipeline.total_frames
            self.frame_slider.setValue(nxt)

        def on_slider(self, value: int) -> None:
            self.current_frame = value
            self.render_current()

        def render_current(self) -> None:
            mode = self.method_combo.currentData()
            max_m = float(self.depth_max_spin.value())
            self.frame_info.setText(
                f"Frame {self.current_frame:04d} / {pipeline.total_frames - 1}  "
                f"({self.current_frame / pipeline.fps:.1f}s)"
            )
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
            try:
                if mode in {"__compare__", "__grid__"}:
                    outputs = [pipeline.run_method(self.current_frame, k) for k in DEFAULT_GRID_KEYS]
                    canvas = render_grid_canvas(
                        outputs[0].depth.left,
                        outputs,
                        frame_id=self.current_frame,
                        fps=pipeline.fps,
                        display_max_m=max_m,
                        geometry_verified=pipeline.geometry.verified,
                        tile_width=480,
                    )
                    total_ms = sum(o.latency_ms for o in outputs)
                    self.status_bar.showMessage(
                        f"Rendered Primary vs Comparison benchmarks in {total_ms:.0f} ms"
                    )
                else:
                    out = pipeline.run_method(self.current_frame, mode)
                    canvas = render_single_method_canvas(
                        out,
                        frame_id=self.current_frame,
                        fps=pipeline.fps,
                        display_max_m=max_m,
                        geometry_verified=pipeline.geometry.verified,
                        show_avoidance=self.avoidance_check.isChecked(),
                    )
                    self.status_bar.showMessage(
                        f"{out.spec.label} | Valid {out.valid_ratio:.1%} | {out.latency_ms:.1f} ms"
                    )
                self._last_bgr = canvas
                self._update_pixmap()
            except Exception as exc:
                self.status_bar.showMessage(f"Error: {exc}")
            finally:
                QtWidgets.QApplication.restoreOverrideCursor()

        def _update_pixmap(self) -> None:
            if self._last_bgr is None:
                return
            rgb = cv2.cvtColor(self._last_bgr, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb.shape
            qimg = QtGui.QImage(rgb.data, w, h, ch * w, QtGui.QImage.Format_RGB888)
            pix = QtGui.QPixmap.fromImage(qimg).scaled(
                self.image_label.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation
            )
            self.image_label.setPixmap(pix)

        def resizeEvent(self, event) -> None:
            super().resizeEvent(event)
            self._update_pixmap()

        def closeEvent(self, event) -> None:
            self.timer.stop()
            pipeline.close()
            super().closeEvent(event)

    window = StereoDemoWindow()
    window.show()
    return app.exec_()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=resolve_project_path(REPLAY_CONFIG_PATH))
    parser.add_argument("--video", type=Path, default=resolve_project_path(VIDEO_PATH), help="override input side-by-side stereo video")
    parser.add_argument(
        "--method",
        default="__compare__",
        choices=("__compare__", "__grid__", *(spec.key for spec in DEMO_METHODS)),
        help="initial mode selected in the interactive GUI",
    )
    parser.add_argument("--start-frame", type=int, default=1800, help="initial frame or export start frame")
    parser.add_argument("--display-max-m", type=float, default=5.0, help="depth color scale upper bound in metres")
    parser.add_argument("--export-dir", type=Path, help="export an offline comparison video and metrics instead of GUI")
    parser.add_argument(
        "--export-methods",
        default=",".join(DEFAULT_GRID_KEYS),
        help="comma-separated methods for --export-dir",
    )
    parser.add_argument("--max-frames", type=int, default=60, help="number of frames to export")
    parser.add_argument("--stride", type=int, default=1, help="frame stride for --export-dir")
    parser.add_argument("--tile-width", type=int, default=520, help="tile width in pixels for grid export")
    args = parser.parse_args(argv)

    pipeline = DemoPipeline(args.config, args.video)
    try:
        if args.export_dir is not None:
            keys = [k.strip() for k in args.export_methods.split(",") if k.strip()]
            unknown = [k for k in keys if k not in _METHOD_MAP]
            if unknown:
                parser.error(f"Unknown export methods: {', '.join(unknown)}")
            summary = export_demo_video(
                pipeline,
                args.export_dir,
                method_keys=keys,
                start_frame=args.start_frame,
                max_frames=args.max_frames,
                stride=args.stride,
                display_max_m=args.display_max_m,
                tile_width=args.tile_width,
            )
            print(json.dumps(summary, ensure_ascii=False, allow_nan=False))
            return 0
        return launch_gui(
            pipeline,
            initial_method=args.method,
            initial_frame=args.start_frame,
            display_max_m=args.display_max_m,
        )
    finally:
        pipeline.close()


if __name__ == "__main__":
    raise SystemExit(main())
