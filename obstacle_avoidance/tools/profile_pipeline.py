"""Comprehensive CPU/GPU performance benchmark and interactive SVG flamegraph generator.

Profiles the underwater stereo obstacle avoidance pipeline without polluting ``outputs/``:
  1. Clean uninstrumented steady-state benchmark (pure perception vs full w/ recording,
     solo vs dual-stream CUDA parallelism, per-stage latency breakdown, VRAM/RAM/CPU).
  2. Multi-thread high-frequency Python stack sampling (~1000 Hz) -> interactive CPU/Wall
     SVG flamegraph + folded stacks.
  3. PyTorch Profiler (CPU + CUDA) with stage annotations -> Chrome trace JSON +
     hierarchical GPU CUDA kernel interactive SVG flamegraph + top operator tables.
  4. High-DPI static overview charts (PNG) and structured Markdown/JSON performance reports.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import ctypes
from dataclasses import dataclass
from datetime import datetime
import gc
import html
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from time import perf_counter
import xml.etree.ElementTree as ET

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import cv2
import numpy as np
import psutil
import torch
import yaml

import config as cfg
from algorithms.waypoint_planner import RGBDWaypointPlanner, WaypointPlannerConfig
from config import PROJECT_ROOT, resolve_project_path
from depth.estimator import PRIMARY_MATCHER_TYPE
from pipeline import StereoVideoPipeline
from segmentation.architectures import load_segmenter
from segmentation.base import (
    CLASS_NAMES,
    resolve_class_ids,
    resolve_glass_class_ids,
    resolve_reflection_class_ids,
)
from segmentation.fusion import (
    FusionResult,
    SemanticObject,
    fuse_semantic_depth,
    reconstruct_glass_depth,
)
from segmentation.pipeline import PerceptionResult, SemanticDepthPipeline
from visualization.pointcloud import PointCloudVisualizer
from visualization.recorder import (
    PipelineRecordingConfig,
    PipelineVideoRecorder,
    _pack_raw_stereo,
    build_pipeline_recorder,
    parse_pointcloud_view_config,
)
from visualization.semantic import render_rgb_waypoint_debug


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------


def _stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"count": 0, "mean": 0.0, "std": 0.0, "min": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": round(float(np.mean(arr)), 3),
        "std": round(float(np.std(arr)), 3),
        "min": round(float(np.min(arr)), 3),
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "p99": round(float(np.percentile(arr, 99)), 3),
        "max": round(float(np.max(arr)), 3),
    }


def _query_nvidia_smi() -> dict[str, str]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return {}
    try:
        out = subprocess.check_output(
            [
                smi,
                "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu,utilization.memory,power.draw,temperature.gpu,clocks.sm",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        if not out:
            return {}
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        keys = [
            "gpu_name",
            "driver_version",
            "vram_total_mib",
            "vram_used_mib",
            "gpu_util_pct",
            "mem_util_pct",
            "power_w",
            "temp_c",
            "sm_clock_mhz",
        ]
        return dict(zip(keys, parts))
    except Exception:
        return {}


class _GpuMonitor:
    """Background nvidia-smi poller during active steady-state execution."""

    def __init__(self, interval_s: float = 0.25) -> None:
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples: list[dict[str, float]] = []

    def _run(self) -> None:
        smi = shutil.which("nvidia-smi")
        if not smi:
            return
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    [
                        smi,
                        "--query-gpu=utilization.gpu,utilization.memory,memory.used,power.draw,temperature.gpu,clocks.sm",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=2,
                ).strip()
                if out:
                    vals = [p.strip() for p in out.splitlines()[0].split(",")]
                    self.samples.append(
                        {
                            "gpu_util_pct": float(vals[0]),
                            "mem_util_pct": float(vals[1]),
                            "vram_used_mib": float(vals[2]),
                            "power_w": float(vals[3]),
                            "temp_c": float(vals[4]),
                            "sm_clock_mhz": float(vals[5]),
                        }
                    )
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="gpu_monitor", daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, dict[str, float]]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if not self.samples:
            return {}
        out: dict[str, dict[str, float]] = {}
        for k in self.samples[0].keys():
            out[k] = _stats([s[k] for s in self.samples])
        return out


# ---------------------------------------------------------------------------
# High-frequency multi-thread Python stack sampler
# ---------------------------------------------------------------------------


def _format_frame_label(frame) -> str:
    code = frame.f_code
    filename = code.co_filename.replace("\\", "/")
    func = code.co_name
    lineno = code.co_firstlineno
    proj = str(PROJECT_ROOT).replace("\\", "/")
    if filename.startswith(proj + "/"):
        short = filename[len(proj) + 1 :]
    elif "/site-packages/" in filename:
        short = filename.split("/site-packages/", 1)[1]
    elif "/Lib/" in filename:
        short = filename.split("/Lib/", 1)[1]
    else:
        parts = filename.split("/")
        short = "/".join(parts[-2:]) if len(parts) >= 2 else filename
    # Keep basename or last 2 path components so function name stays readable first
    sparts = short.split("/")
    short_file = "/".join(sparts[-2:]) if len(sparts) >= 2 else short
    cls_prefix = ""
    if "self" in frame.f_locals:
        try:
            cls_name = type(frame.f_locals["self"]).__name__
            if cls_name and cls_name != "module":
                cls_prefix = f"{cls_name}."
        except Exception:
            pass
    elif "cls" in frame.f_locals and isinstance(frame.f_locals["cls"], type):
        cls_prefix = f"{frame.f_locals['cls'].__name__}."
    return f"{cls_prefix}{func} ({short_file}:L{lineno})"


class MultiThreadStackSampler:
    """Lightweight multi-thread Python stack sampler using sys._current_frames()."""

    def __init__(
        self,
        *,
        interval_s: float = 0.001,
        main_thread_id: int | None = None,
    ) -> None:
        self.interval_s = interval_s
        self.main_thread_id = main_thread_id or threading.get_ident()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._sampler_tid: int | None = None
        self.stacks: Counter[str] = Counter()
        self.total_ticks: int = 0
        self.active_samples: int = 0
        self.wall_duration_s: float = 0.0

    def _classify_thread_root(self, tid: int, thread_map: dict[int, threading.Thread], frames: list[str]) -> str | None:
        if tid == self._sampler_tid:
            return None
        t = thread_map.get(tid)
        tname = t.name if t is not None else f"Thread-{tid}"
        if tname == "gpu_monitor":
            return None
        if tid == self.main_thread_id:
            return "[MainThread] pipeline"
        if tname.startswith("perception"):
            joined = " ".join(frames)
            # Filter idle ThreadPoolExecutor waiting between frames
            if "_worker (" in joined and "_run_branch" not in joined:
                return None
            if "estimate_rectified" in joined or "liteanystereo" in joined or "depth/" in joined:
                return "[DepthWorker] LiteAnyStereo V2-M"
            if "_segment" in joined or "segmentation/" in joined or "architectures.py" in joined:
                return "[SegWorker] ConvNeXt-Tiny FPN"
            return f"[{tname}] worker"
        return None

    def _sample_loop(self) -> None:
        self._sampler_tid = threading.get_ident()
        winmm = None
        if os.name == "nt":
            try:
                winmm = ctypes.windll.winmm
                winmm.timeBeginPeriod(1)
            except Exception:
                winmm = None
        t0 = perf_counter()
        try:
            while not self._stop.is_set():
                self.total_ticks += 1
                thread_map = {t.ident: t for t in threading.enumerate() if t.ident is not None}
                current_frames = sys._current_frames()
                for tid, top_frame in current_frames.items():
                    if tid == self._sampler_tid:
                        continue
                    chain: list[str] = []
                    f = top_frame
                    depth = 0
                    while f is not None and depth < 64:
                        chain.append(_format_frame_label(f))
                        f = f.f_back
                        depth += 1
                    chain.reverse()
                    root_label = self._classify_thread_root(tid, thread_map, chain)
                    if root_label is None:
                        continue
                    # Trim profiling harness outer frames on main thread
                    trimmed = chain
                    for idx, lbl in enumerate(chain):
                        if (
                            "run_sampling_pass (" in lbl
                            or "SemanticDepthPipeline._run_branch (" in lbl
                        ):
                            trimmed = chain[idx:]
                            break
                    # Collapse PyTorch nn.Module boilerplate & consecutive duplicates
                    dedup: list[str] = [root_label]
                    for lbl in trimmed:
                        if "._wrapped_call_impl (" in lbl or "._call_impl (" in lbl:
                            continue
                        if not dedup or dedup[-1] != lbl:
                            dedup.append(lbl)
                    self.stacks[";".join(dedup)] += 1
                    self.active_samples += 1
                time.sleep(self.interval_s)
        finally:
            self.wall_duration_s = perf_counter() - t0
            if winmm is not None:
                try:
                    winmm.timeEndPeriod(1)
                except Exception:
                    pass

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._sample_loop, name="stack_sampler", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# Interactive Brendan Gregg-style SVG Flamegraph Generator
# ---------------------------------------------------------------------------


def _classify_flame_color(name: str, is_cuda: bool = False, context: str = "") -> str:
    low = name.lower()
    ctx = context.lower()
    # Deterministic minor shade variation via hash
    h = sum(ord(c) * (i + 1) for i, c in enumerate(name)) % 100
    t = h / 99.0

    def _rgb(r0, g0, b0, r1, g1, b1) -> str:
        r = int(r0 + (r1 - r0) * t)
        g = int(g0 + (g1 - g0) * t)
        b = int(b0 + (b1 - b0) * t)
        return f"rgb({r},{g},{b})"

    if is_cuda and ctx:
        if "liteanystereo" in ctx:
            return _rgb(66, 138, 214, 128, 192, 244)
        if "convnext" in ctx:
            return _rgb(164, 88, 210, 214, 140, 242)
        if "pointcloud" in ctx:
            return _rgb(232, 136, 48, 250, 184, 92)

    if any(k in low for k in ("depthworker", "liteanystereo", "depth/", "stereo", "3a_depth", "disparity", "cost_volume", "corr", "warp", "grid_sample")):
        return _rgb(66, 138, 214, 108, 178, 238)
    if any(k in low for k in ("segworker", "convnext", "segmentation", "3b_seg", "architectures", "fpn", "ppm", "timm")):
        return _rgb(168, 92, 212, 208, 132, 238)
    if any(k in low for k in ("pointcloud", "8_record_pointcloud", "7_record_rgb", "visualization/", "render_")):
        return _rgb(232, 142, 56, 248, 182, 92)
    if any(k in low for k in ("waypoint", "avoidance", "fusion", "4_fusion", "5_waypoint", "6_connected", "connectedcomponents")):
        return _rgb(58, 174, 112, 104, 208, 148)
    if any(k in low for k in ("ffmpeg", "videostreamwriter", "videocapture", "read_stereo", "1_videoread", "2_rectify", "rectify", "9_record_ffmpeg", "recorder")):
        return _rgb(218, 86, 86, 240, 126, 114)
    if any(k in low for k in ("synchronize", "wait", "result", "future", "threading", "lock", "cuda::", "memcpy")):
        return _rgb(176, 162, 118, 206, 192, 148)
    if is_cuda:
        return _rgb(228, 118, 52, 248, 178, 76)
    return _rgb(212, 134, 68, 242, 176, 104)


def _build_flame_nodes(folded: dict[str, float]) -> list[tuple[int, float, float, str, float, str]]:
    """Build merged flamegraph intervals: list of (depth, x_start, width, name, value, root_ctx)."""
    class Node:
        __slots__ = ("name", "total", "children")

        def __init__(self, name: str) -> None:
            self.name = name
            self.total = 0.0
            self.children: dict[str, Node] = {}

    root = Node("all")
    for stack_str, val in folded.items():
        if val <= 0:
            continue
        parts = [p for p in stack_str.split(";") if p]
        root.total += val
        cur = root
        for part in parts:
            nxt = cur.children.get(part)
            if nxt is None:
                nxt = Node(part)
                cur.children[part] = nxt
            nxt.total += val
            cur = nxt

    boxes: list[tuple[int, float, float, str, float, str]] = []

    def _emit(node: Node, depth: int, x0: float, root_ctx: str) -> None:
        cur_ctx = node.name if depth == 1 else root_ctx
        boxes.append((depth, x0, node.total, node.name, node.total, cur_ctx))
        cx = x0
        for child_name in sorted(node.children.keys()):
            child = node.children[child_name]
            _emit(child, depth + 1, cx, cur_ctx)
            cx += child.total

    _emit(root, 0, 0.0, "")
    return boxes


def write_interactive_flamegraph_svg(
    folded: dict[str, float],
    output_svg: Path,
    *,
    title: str,
    subtitle: str,
    unit_label: str,
    per_frame_divisor: float,
    unit_to_ms: float,
    is_cuda: bool = False,
    width_px: int = 1600,
    min_width_px: float = 0.6,
) -> dict[str, float]:
    """Generate a self-contained interactive Brendan Gregg-style SVG flamegraph."""
    boxes = _build_flame_nodes(folded)
    total_val = boxes[0][4] if boxes else 0.0
    if total_val <= 0:
        raise ValueError(f"Empty folded stack data for {output_svg}")

    max_depth = max(b[0] for b in boxes)
    frame_h = 19
    pad_top = 84
    pad_bottom = 44
    pad_x = 16
    usable_w = width_px - 2 * pad_x
    height_px = pad_top + (max_depth + 1) * frame_h + pad_bottom

    legend_items = [
        ("Depth (LiteAnyStereo)", "rgb(86,158,226)"),
        ("Semantic (ConvNeXt-FPN)", "rgb(188,112,225)"),
        ("Avoidance / 3D Waypoint", "rgb(80,192,130)"),
        ("3D PointCloud / Viz", "rgb(240,162,74)"),
        ("Video IO / Rectify / FFmpeg", "rgb(228,106,100)"),
        ("Sync / Wait / Other", "rgb(190,176,132)"),
    ]

    svg_lines: list[str] = [
        '<?xml version="1.0" standalone="no"?>',
        '<!DOCTYPE svg PUBLIC "-//W3C//DTD SVG 1.1//EN" "http://www.w3.org/Graphics/SVG/1.1/DTD/svg11.dtd">',
        f'<svg version="1.1" width="{width_px}" height="{height_px}" '
        f'viewBox="0 0 {width_px} {height_px}" xmlns="http://www.w3.org/2000/svg" '
        f'onload="init(evt)">',
        "<defs>",
        '  <linearGradient id="bg" y1="0" y2="1" x1="0" x2="0">',
        '    <stop stop-color="#f8fafc" offset="0%"/>',
        '    <stop stop-color="#f1f5f9" offset="100%"/>',
        "  </linearGradient>",
        "</defs>",
        "<style type=\"text/css\">",
        "  text { font-family: 'Segoe UI', 'Microsoft YaHei', Consolas, monospace; fill: #0f172a; }",
        "  .title { font-size: 18px; font-weight: 700; }",
        "  .subtitle { font-size: 12px; fill: #475569; }",
        "  .btn { font-size: 12px; fill: #1d4ed8; cursor: pointer; font-weight: 600; }",
        "  .btn:hover { text-decoration: underline; }",
        "  .details { font-size: 12px; fill: #0f172a; }",
        "  .matched { font-size: 12px; fill: #7c3aed; font-weight: 600; }",
        "  .fg_g { cursor: pointer; }",
        "  .fg_g:hover rect { stroke: #0f172a; stroke-width: 1; }",
        "  .fg_t { font-size: 11px; fill: #0f172a; pointer-events: none; }",
        "  .hide { display: none; }",
        "  .parent { opacity: 0.45; }",
        "</style>",
        f'<rect x="0" y="0" width="{width_px}" height="{height_px}" fill="url(#bg)"/>',
        f'<text class="title" x="{width_px / 2:.1f}" y="26" text-anchor="middle">{html.escape(title)}</text>',
        f'<text class="subtitle" x="{width_px / 2:.1f}" y="45" text-anchor="middle">{html.escape(subtitle)}</text>',
        # Controls
        f'<text id="unzoom" class="btn hide" x="{pad_x}" y="26" onclick="unzoom()">[Reset Zoom]</text>',
        f'<text id="search" class="btn" x="{width_px - pad_x}" y="26" text-anchor="end" onclick="search_prompt()">[Search (Ctrl+F)]</text>',
        f'<text id="matched" class="matched" x="{width_px - pad_x}" y="45" text-anchor="end"></text>',
    ]

    # Color legend strip
    lx = pad_x
    ly = 66
    for lbl, col in legend_items:
        svg_lines.append(
            f'<rect x="{lx}" y="{ly - 10}" width="12" height="12" rx="2" fill="{col}" stroke="#64748b" stroke-width="0.5"/>'
        )
        svg_lines.append(
            f'<text x="{lx + 16}" y="{ly}" style="font-size:11px; fill:#334155;">{html.escape(lbl)}</text>'
        )
        lx += 16 + len(lbl) * 6.8 + 18

    svg_lines.append('<g id="frames">')
    scale = usable_w / total_val
    drawn = 0
    for depth, x0, w_val, name, val, root_ctx in boxes:
        w_px = w_val * scale
        if w_px < min_width_px and depth > 0:
            continue
        x_px = pad_x + x0 * scale
        y_px = height_px - pad_bottom - (depth + 1) * frame_h
        pct = 100.0 * val / total_val
        ms_per_frame = (val * unit_to_ms) / max(per_frame_divisor, 1.0)
        color = "#cbd5e1" if depth == 0 else _classify_flame_color(name, is_cuda=is_cuda, context=root_ctx)
        safe_name = html.escape(name)
        tip = (
            f"{safe_name} ({val:,.0f} {html.escape(unit_label)}, "
            f"{ms_per_frame:.2f} ms/frame, {pct:.2f}%)"
        )
        # Initial truncated label
        max_chars = int((w_px - 6) / 6.3)
        disp = ""
        if max_chars >= 3:
            disp = name if len(name) <= max_chars else name[: max_chars - 2] + ".."
        safe_disp = html.escape(disp)
        svg_lines.append(
            f'<g class="fg_g" data-name="{safe_name}" data-tip="{tip}">'
            f"<title>{tip}</title>"
            f'<rect x="{x_px:.2f}" y="{y_px:.1f}" width="{max(w_px, 0.5):.2f}" height="{frame_h - 1}" '
            f'fill="{color}" rx="1.5" ry="1.5" data-x="{x_px:.4f}" data-w="{w_px:.4f}" data-fill="{color}"/>'
            f'<text class="fg_t" x="{x_px + 3:.2f}" y="{y_px + 13:.1f}">{safe_disp}</text>'
            f"</g>"
        )
        drawn += 1

    svg_lines.append("</g>")
    svg_lines.append(
        f'<text id="details" class="details" x="{pad_x}" y="{height_px - 16}">'
        f"Hover a frame for details · Click to zoom · Ctrl+F to search</text>"
    )

    # Embedded vanilla JS for hover/zoom/search
    js = f"""<script type="text/ecmascript"><![CDATA[
"use strict";
var padX = {pad_x};
var usableW = {usable_w};
var framesG, detailsEl, unzoomEl, searchEl, matchedEl;
var searching = false;

function init(evt) {{
  framesG = document.getElementById("frames");
  detailsEl = document.getElementById("details");
  unzoomEl = document.getElementById("unzoom");
  searchEl = document.getElementById("search");
  matchedEl = document.getElementById("matched");
  var gs = framesG.getElementsByTagName("g");
  for (var i = 0; i < gs.length; i++) {{
    gs[i].addEventListener("mouseover", onOver);
    gs[i].addEventListener("mouseout", onOut);
    gs[i].addEventListener("click", onClick);
  }}
  window.addEventListener("keydown", function(e) {{
    if (e.keyCode === 114 || (e.ctrlKey && e.keyCode === 70)) {{
      e.preventDefault();
      search_prompt();
    }} else if (e.keyCode === 27) {{
      unzoom();
      reset_search();
    }}
  }});
}}

function onOver(e) {{
  var g = e.currentTarget;
  detailsEl.textContent = "Function: " + g.getAttribute("data-tip");
}}
function onOut() {{
  detailsEl.textContent = "Hover a frame for details · Click to zoom · Ctrl+F to search";
}}
function updateText(g, x, w) {{
  var t = g.getElementsByTagName("text")[0];
  var name = g.getAttribute("data-name") || "";
  t.setAttribute("x", (x + 3).toFixed(2));
  var maxChars = Math.floor((w - 6) / 6.3);
  if (maxChars < 3) {{
    t.textContent = "";
  }} else if (name.length <= maxChars) {{
    t.textContent = name;
  }} else {{
    t.textContent = name.substring(0, maxChars - 2) + "..";
  }}
}}
function onClick(e) {{
  var target = e.currentTarget;
  var tr = target.getElementsByTagName("rect")[0];
  var zx = parseFloat(tr.getAttribute("data-x"));
  var zw = parseFloat(tr.getAttribute("data-w"));
  var zy = parseFloat(tr.getAttribute("y"));
  if (zw <= 0) return;
  var mult = usableW / zw;
  var gs = framesG.getElementsByTagName("g");
  for (var i = 0; i < gs.length; i++) {{
    var g = gs[i];
    var r = g.getElementsByTagName("rect")[0];
    var ox = parseFloat(r.getAttribute("data-x"));
    var ow = parseFloat(r.getAttribute("data-w"));
    var oy = parseFloat(r.getAttribute("y"));
    g.classList.remove("hide");
    g.classList.remove("parent");
    if (oy > zy) {{
      // ancestor or lower row
      if (ox + ow <= zx + 1e-6 || ox >= zx + zw - 1e-6) {{
        g.classList.add("hide");
      }} else {{
        g.classList.add("parent");
        r.setAttribute("x", padX.toFixed(2));
        r.setAttribute("width", usableW.toFixed(2));
        updateText(g, padX, usableW);
      }}
    }} else {{
      if (ox + ow <= zx + 1e-6 || ox >= zx + zw - 1e-6) {{
        g.classList.add("hide");
      }} else {{
        var nx = padX + (ox - zx) * mult;
        var nw = ow * mult;
        if (nx < padX) {{ nw -= (padX - nx); nx = padX; }}
        if (nx + nw > padX + usableW) {{ nw = padX + usableW - nx; }}
        r.setAttribute("x", nx.toFixed(2));
        r.setAttribute("width", Math.max(nw, 0.5).toFixed(2));
        updateText(g, nx, nw);
      }}
    }}
  }}
  unzoomEl.classList.remove("hide");
}}
function unzoom() {{
  unzoomEl.classList.add("hide");
  var gs = framesG.getElementsByTagName("g");
  for (var i = 0; i < gs.length; i++) {{
    var g = gs[i];
    var r = g.getElementsByTagName("rect")[0];
    var ox = parseFloat(r.getAttribute("data-x"));
    var ow = parseFloat(r.getAttribute("data-w"));
    g.classList.remove("hide");
    g.classList.remove("parent");
    r.setAttribute("x", ox.toFixed(2));
    r.setAttribute("width", Math.max(ow, 0.5).toFixed(2));
    updateText(g, ox, ow);
  }}
}}
function reset_search() {{
  searching = false;
  searchEl.textContent = "[Search (Ctrl+F)]";
  matchedEl.textContent = "";
  var gs = framesG.getElementsByTagName("g");
  for (var i = 0; i < gs.length; i++) {{
    var r = gs[i].getElementsByTagName("rect")[0];
    r.setAttribute("fill", r.getAttribute("data-fill"));
  }}
}}
function search_prompt() {{
  if (searching) {{ reset_search(); return; }}
  var term = prompt("Search function/kernel (regex, case-insensitive):", "");
  if (!term) return;
  var re;
  try {{ re = new RegExp(term, "i"); }} catch (err) {{ alert("Invalid regex: " + err); return; }}
  searching = true;
  searchEl.textContent = "[Reset Search]";
  var gs = framesG.getElementsByTagName("g");
  var intervals = [];
  for (var i = 0; i < gs.length; i++) {{
    var g = gs[i];
    var r = g.getElementsByTagName("rect")[0];
    var name = g.getAttribute("data-name") || "";
    if (!g.classList.contains("hide") && re.test(name)) {{
      r.setAttribute("fill", "rgb(217,70,239)");
      var x = parseFloat(r.getAttribute("x"));
      var w = parseFloat(r.getAttribute("width"));
      intervals.push([x, x + w]);
    }} else {{
      r.setAttribute("fill", r.getAttribute("data-fill"));
    }}
  }}
  // Merge intervals to avoid double-counting nested matches
  intervals.sort(function(a, b) {{ return a[0] - b[0]; }});
  var mergedW = 0;
  var curStart = -1, curEnd = -1;
  for (var j = 0; j < intervals.length; j++) {{
    if (intervals[j][0] > curEnd) {{
      if (curEnd > curStart) mergedW += (curEnd - curStart);
      curStart = intervals[j][0]; curEnd = intervals[j][1];
    }} else if (intervals[j][1] > curEnd) {{
      curEnd = intervals[j][1];
    }}
  }}
  if (curEnd > curStart) mergedW += (curEnd - curStart);
  var pct = (100.0 * mergedW / usableW).toFixed(1);
  matchedEl.textContent = "Matched '" + term + "': " + pct + "%";
}}
]]></script>"""
    svg_lines.append(js)
    svg_lines.append("</svg>")

    output_svg.parent.mkdir(parents=True, exist_ok=True)
    svg_text = "\n".join(svg_lines)
    # Validate strict XML well-formedness before returning
    ET.fromstring(svg_text.encode("utf-8"))
    output_svg.write_text(svg_text, encoding="utf-8")
    return {"total_value": float(total_val), "frames_drawn": int(drawn), "max_depth": int(max_depth)}


# ---------------------------------------------------------------------------
# Hardware GPU CUDA-Event Layer-by-Layer Profiler & Torch CPU-Op Trace Parser
# ---------------------------------------------------------------------------


class CudaEventModuleProfiler:
    """Exact hardware GPU timing profiler using torch.cuda.Event forward hooks.

    Works on all CUDA GPUs (including Blackwell / RTX 50-series on Windows where
    CUPTI returns CUPTI_ERROR_INVALID_DEVICE) and attributes exact hardware GPU
    microseconds to every nn.Module layer in a clean call-tree without double-counting.
    """

    def __init__(self, root_label: str, model: torch.nn.Module, *, max_depth: int = 3) -> None:
        self.root_label = root_label
        self.model = model
        self.max_depth = max_depth
        self._handles: list = []
        self._active_stack: list[int] = []
        # nodes: list of dicts {id, parent, label, cls_name, start_ev, end_ev, children}
        self._nodes: list[dict] = []

    def reset_records(self) -> None:
        torch.cuda.synchronize()
        self._nodes.clear()
        self._active_stack.clear()

    def _register(self) -> None:
        for mod_name, mod in self.model.named_modules():
            if mod_name != "":
                depth = mod_name.count(".") + 1
                if depth > self.max_depth:
                    continue
            cls_name = type(mod).__name__
            if mod_name == "":
                label = f"{self.root_label} ({cls_name})"
            else:
                leaf = mod_name.split(".")[-1]
                label = f"{leaf}:{cls_name}"

            def _make_pre(lbl: str, cname: str):
                def _pre(_m, _inp):
                    ev_start = torch.cuda.Event(enable_timing=True)
                    ev_start.record()
                    parent_id = self._active_stack[-1] if self._active_stack else -1
                    node_id = len(self._nodes)
                    node = {
                        "id": node_id,
                        "parent": parent_id,
                        "label": lbl,
                        "cls_name": cname,
                        "start_ev": ev_start,
                        "end_ev": None,
                        "children": [],
                    }
                    self._nodes.append(node)
                    if parent_id >= 0:
                        self._nodes[parent_id]["children"].append(node_id)
                    self._active_stack.append(node_id)

                return _pre

            def _make_post():
                def _post(_m, _inp, _out):
                    ev_end = torch.cuda.Event(enable_timing=True)
                    ev_end.record()
                    if self._active_stack:
                        nid = self._active_stack.pop()
                        self._nodes[nid]["end_ev"] = ev_end

                return _post

            self._handles.append(mod.register_forward_pre_hook(_make_pre(label, cls_name)))
            self._handles.append(mod.register_forward_hook(_make_post()))

    def __enter__(self) -> CudaEventModuleProfiler:
        self._nodes.clear()
        self._active_stack.clear()
        self._register()
        return self

    def __exit__(self, *exc) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def build_folded_stacks(self) -> tuple[dict[str, float], dict[str, float], float]:
        """Synchronize GPU, compute exclusive self GPU microseconds per node, return folded stacks."""
        torch.cuda.synchronize()
        dur_us: dict[int, float] = {}
        for n in self._nodes:
            if n["end_ev"] is not None:
                try:
                    dur_us[n["id"]] = max(0.0, float(n["start_ev"].elapsed_time(n["end_ev"])) * 1000.0)
                except Exception:
                    dur_us[n["id"]] = 0.0
            else:
                dur_us[n["id"]] = 0.0

        # Scale children slightly only if event overhead causes sum(children) > parent
        adj_us = dict(dur_us)

        def _reconcile(nid: int) -> None:
            children = self._nodes[nid]["children"]
            if not children:
                return
            child_sum = sum(adj_us[c] for c in children)
            parent_t = adj_us[nid]
            if child_sum > parent_t and child_sum > 0:
                ratio = parent_t / child_sum
                for c in children:
                    adj_us[c] *= ratio
            for c in children:
                _reconcile(c)

        roots = [n["id"] for n in self._nodes if n["parent"] == -1]
        for r in roots:
            _reconcile(r)

        folded: dict[str, float] = defaultdict(float)
        layer_inclusive_us: dict[str, float] = defaultdict(float)
        total_root_us = sum(adj_us[r] for r in roots)

        def _emit(nid: int, path: list[str]) -> None:
            node = self._nodes[nid]
            cur_path = path + [node["label"]]
            children = node["children"]
            inc = adj_us[nid]
            # Record leaf-most architectural blocks (no children within max_depth) for clean non-overlapping ranking
            if not children and len(cur_path) >= 2:
                short_parts = [p.split(":")[0] for p in cur_path[1:]]
                key = f"{self.root_label} :: {'/'.join(short_parts)} ({node['cls_name']})"
                layer_inclusive_us[key] += inc
            child_sum = sum(adj_us[c] for c in children)
            self_t = max(0.0, inc - child_sum)
            if self_t > 0.05:
                folded[";".join(cur_path)] += self_t
            for c in children:
                _emit(c, cur_path)

        for r in roots:
            _emit(r, [])

        return dict(folded), dict(layer_inclusive_us), total_root_us


def extract_cpu_op_stacks_from_trace(trace_path: Path) -> tuple[dict[str, float], dict]:
    """Build a Stage -> PyTorch CPU Operator folded stack tree from torch_trace.json."""
    data = json.loads(trace_path.read_text(encoding="utf-8"))
    events = data.get("traceEvents", [])

    spans_by_tid: dict[int, list[tuple[float, float, str, str]]] = defaultdict(list)
    op_self_us: dict[str, float] = defaultdict(float)
    stage_cpu_us: dict[str, float] = defaultdict(float)

    for ev in events:
        if ev.get("ph") != "X":
            continue
        cat = str(ev.get("cat", ""))
        if cat not in ("user_annotation", "cpu_op"):
            continue
        dur = float(ev.get("dur", 0.0))
        if dur <= 0:
            continue
        name = str(ev.get("name", ""))
        if name.startswith("ProfilerStep"):
            continue
        ts = float(ev.get("ts", 0.0))
        tid = int(ev.get("tid", 0))
        spans_by_tid[tid].append((ts, ts + dur, cat, name))

    folded: dict[str, float] = defaultdict(float)
    total_events = 0

    for tid, spans in spans_by_tid.items():
        spans.sort(key=lambda s: (s[0], -(s[1] - s[0])))
        total_events += len(spans)
        # Reconstruct parent-child nesting stack via single linear pass
        nodes: list[dict] = []
        stack: list[int] = []
        for s_start, s_end, scat, sname in spans:
            while stack and nodes[stack[-1]]["end"] < s_start + 1e-6:
                stack.pop()
            parent = stack[-1] if stack else -1
            nid = len(nodes)
            nodes.append(
                {
                    "id": nid,
                    "parent": parent,
                    "start": s_start,
                    "end": s_end,
                    "dur": s_end - s_start,
                    "cat": scat,
                    "name": sname,
                    "children": [],
                }
            )
            if parent >= 0:
                nodes[parent]["children"].append(nid)
            stack.append(nid)

        roots = [n["id"] for n in nodes if n["parent"] == -1]

        def _emit(nid: int, path: list[str], stage_lbl: str) -> None:
            node = nodes[nid]
            name = node["name"]
            cur_stage = name if name.startswith("[Stage]") else stage_lbl
            cur_path = path + [name] if (not path or path[-1] != name) else path
            child_dur = sum(nodes[c]["dur"] for c in node["children"])
            self_dur = max(0.0, node["dur"] - child_dur)
            if self_dur > 0.5:
                folded[";".join(cur_path)] += self_dur
                stage_cpu_us[cur_stage] += self_dur
                if node["cat"] == "cpu_op":
                    op_self_us[name] += self_dur
            for c in node["children"]:
                _emit(c, cur_path, cur_stage)

        for r in roots:
            _emit(r, [], "[Stage] Other_PyTorch_CPU")

    total_us = sum(folded.values())
    summary = {
        "total_cpu_op_events": total_events,
        "total_cpu_op_ms": round(total_us / 1000.0, 3),
        "stage_cpu_op_ms": {
            k: round(v / 1000.0, 3) for k, v in sorted(stage_cpu_us.items(), key=lambda kv: -kv[1])
        },
        "top_cpu_self_ops_ms": [
            {"op": k, "total_ms": round(v / 1000.0, 3), "pct": round(100.0 * v / max(total_us, 1.0), 2)}
            for k, v in sorted(op_self_us.items(), key=lambda kv: -kv[1])[:20]
        ],
    }
    return dict(folded), summary


# ---------------------------------------------------------------------------
# Detailed Stage Instrumentation Helpers
# ---------------------------------------------------------------------------


def _run_fusion_timed(
    depth,
    semantics,
    planner,
    *,
    fx: float,
    cx: float,
    fy: float,
    cy: float,
    confidence_threshold: float,
    min_component_pixels: int,
    obstacle_class_ids: frozenset[int],
    waypoint_planner: RGBDWaypointPlanner,
    prev_heading_rad: float | None,
    left_rgb: np.ndarray,
    record_annotations: bool = False,
):
    """Exact replica of fuse_semantic_depth with per-substage timing & optional torch annotations."""
    from contextlib import nullcontext

    rf = torch.profiler.record_function if record_annotations else (lambda _name: nullcontext())
    timings: dict[str, float] = {}

    t0 = perf_counter()
    with rf("[Stage] 4A_Fusion_MaskPrep"):
        semantics.validate(depth.depth_m.shape)
        class_names = semantics.class_names
        resolved_glass_ids = resolve_glass_class_ids(class_names) & obstacle_class_ids
        physical_obstacle_ids = obstacle_class_ids - resolved_glass_ids
        reflection_ids = resolve_reflection_class_ids(class_names)
        confident = semantics.confidence >= confidence_threshold
        valid = depth.valid_mask & np.isfinite(depth.depth_m) & (depth.depth_m > 0)
        obstacle_only_mask = (
            confident & np.isin(semantics.labels, tuple(physical_obstacle_ids))
            if physical_obstacle_ids
            else np.zeros(depth.depth_m.shape, dtype=bool)
        )
        glass_only_mask = (
            confident & np.isin(semantics.labels, tuple(resolved_glass_ids))
            if resolved_glass_ids
            else np.zeros(depth.depth_m.shape, dtype=bool)
        )
        semantic_obstacle = obstacle_only_mask | glass_only_mask
        semantic_unknown = (semantics.labels == 0) | ~confident
        excl = (
            obstacle_only_mask | (confident & np.isin(semantics.labels, tuple(reflection_ids)))
            if reflection_ids
            else obstacle_only_mask
        )
        eff_depth, eff_valid = reconstruct_glass_depth(
            depth.depth_m, valid, glass_only_mask, exclude_mask=excl
        )
        navigation_depth = np.where(valid & ~semantic_obstacle, depth.depth_m, np.nan)
    t1 = perf_counter()
    timings["mask_prep_ms"] = (t1 - t0) * 1000.0

    with rf("[Stage] 4B_ColumnAvoidance"):
        plan = planner.plan(navigation_depth, fx=fx, cx=cx)
    t2 = perf_counter()
    timings["column_avoidance_ms"] = (t2 - t1) * 1000.0

    with rf("[Stage] 5_Waypoint3DPlanner"):
        waypoint_plan = waypoint_planner.plan(
            eff_depth,
            eff_valid,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            obstacle_mask=obstacle_only_mask if physical_obstacle_ids else semantic_obstacle,
            glass_mask=glass_only_mask if np.any(glass_only_mask) else None,
            prev_heading_rad=prev_heading_rad,
            left_rgb=left_rgb,
        )
    t3 = perf_counter()
    timings["waypoint_3d_ms"] = (t3 - t2) * 1000.0

    with rf("[Stage] 6_ConnectedComponents"):
        traversable = valid & ~semantic_obstacle
        traversable[: plan.roi_start_row] = False
        traversable[:, plan.occupied_columns | plan.unknown_columns] = False
        objects = []
        for class_id in sorted(obstacle_class_ids):
            mask = ((semantics.labels == class_id) & confident).astype(np.uint8)
            count, components, stats_arr, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            for component_id in range(1, count):
                left, top, width, height, area = (int(v) for v in stats_arr[component_id])
                if area < min_component_pixels:
                    continue
                component = components == component_id
                ranges = eff_depth[component & eff_valid]
                objects.append(
                    SemanticObject(
                        class_name=class_names[class_id],
                        bbox_xyxy=(left, top, left + width, top + height),
                        pixel_count=area,
                        depth_valid_ratio=float(ranges.size / area),
                        median_depth_m=float(np.median(ranges)) if ranges.size else None,
                        near_depth_m=float(np.percentile(ranges, 10)) if ranges.size else None,
                    )
                )
    t4 = perf_counter()
    timings["connected_components_ms"] = (t4 - t3) * 1000.0
    timings["fusion_total_ms"] = (t4 - t0) * 1000.0

    fusion = FusionResult(
        semantics,
        tuple(objects),
        traversable,
        semantic_obstacle,
        semantic_unknown,
        plan,
        waypoint_plan,
        obstacle_only_mask=obstacle_only_mask,
        glass_mask=glass_only_mask,
        effective_depth_m=eff_depth,
        effective_valid_mask=eff_valid,
        confidence_threshold=float(confidence_threshold),
    )
    return fusion, timings


def _record_frame_timed(
    recorder: PipelineVideoRecorder,
    left_raw: np.ndarray,
    right_raw: np.ndarray,
    result: PerceptionResult,
    geometry,
    *,
    record_annotations: bool = False,
) -> dict[str, float]:
    """Run recorder.record with fine-grained stage timing & optional torch profiler markers."""
    from contextlib import nullcontext

    rf = torch.profiler.record_function if record_annotations else (lambda _name: nullcontext())
    t0 = perf_counter()
    with rf("[Stage] 7A_Record_PackRawStereo"):
        raw_stereo = _pack_raw_stereo(left_raw, right_raw)
    t1 = perf_counter()

    with rf("[Stage] 7B_Record_RGBDebugViz"):
        rgb_panel = render_rgb_waypoint_debug(result)
    t2 = perf_counter()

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
    visualizer = recorder._ensure_visualizer()
    with rf("[Stage] 8_Record_PointCloud3D"):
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
    t3 = perf_counter()

    with rf("[Stage] 9_Record_FFmpegWrite"):
        recorder._ensure_writers(raw_stereo, rgb_panel, pc_panel)
        assert recorder._raw_writer is not None and recorder._output_writer is not None
        assert recorder._reproject_writer is not None
        recorder._raw_writer.write(raw_stereo)
        t5 = perf_counter()
        recorder._output_writer.write(rgb_panel)
        t6 = perf_counter()
        recorder._reproject_writer.write(pc_panel)
        t7 = perf_counter()

    recorder.frames_recorded += 1
    recorder.last_rgb_panel = rgb_panel
    recorder.last_pointcloud_panel = pc_panel
    recorder._last_pair_panel = None
    recorder.last_pointcloud_stats = pc_stats

    return {
        "pack_raw_ms": (t1 - t0) * 1000.0,
        "rgb_debug_ms": (t2 - t1) * 1000.0,
        "pointcloud_3d_ms": (t3 - t2) * 1000.0,
        "ffmpeg_raw_ms": (t5 - t3) * 1000.0,
        "ffmpeg_output_ms": (t6 - t5) * 1000.0,
        "ffmpeg_reproject_ms": (t7 - t6) * 1000.0,
        "recorder_total_ms": (t7 - t0) * 1000.0,
        "point_count": float(pc_stats.point_count),
        "obstacle_point_count": float(pc_stats.obstacle_point_count),
    }


# ---------------------------------------------------------------------------
# Static High-DPI Matplotlib Charts
# ---------------------------------------------------------------------------


def generate_overview_charts(metrics: dict, output_dir: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5), dpi=160)
    fig.patch.set_facecolor("#f8fafc")
    fig.suptitle(
        "Obstacle Avoidance Pipeline — Performance Overview\n"
        f"{metrics['hardware']['gpu_name']} · 640×480 Stereo · LiteAnyStereo V2-M + ConvNeXt-Tiny FPN",
        fontsize=14,
        fontweight="bold",
        color="#0f172a",
        y=0.98,
    )

    # Panel 1: Stage-by-stage mean latency breakdown (Full w/ Recording)
    ax = axes[0, 0]
    rec_stages = metrics["full_with_record"]["stages"]
    stage_spec = [
        ("Video Read", rec_stages["video_read_ms"]["mean"], "#dc2626"),
        ("Stereo Rectify", rec_stages["rectify_ms"]["mean"], "#ef4444"),
        ("Parallel GPU\n(Depth ∥ Seg)", rec_stages["parallel_gpu_wall_ms"]["mean"], "#2563eb"),
        ("Fusion: Mask & Col", rec_stages["mask_prep_ms"]["mean"] + rec_stages["column_avoidance_ms"]["mean"], "#10b981"),
        ("3D Waypoint Plan", rec_stages["waypoint_3d_ms"]["mean"], "#059669"),
        ("Connected Comps", rec_stages["connected_components_ms"]["mean"], "#34d399"),
        ("RGB Debug Viz", rec_stages["rgb_debug_ms"]["mean"] + rec_stages["pack_raw_ms"]["mean"], "#f59e0b"),
        ("3D PointCloud Viz", rec_stages["pointcloud_3d_ms"]["mean"], "#ea580c"),
        ("FFmpeg H.264 Pipe", rec_stages["ffmpeg_raw_ms"]["mean"] + rec_stages["ffmpeg_output_ms"]["mean"] + rec_stages["ffmpeg_reproject_ms"]["mean"], "#b91c1c"),
    ]
    labels = [s[0] for s in stage_spec][::-1]
    vals = [s[1] for s in stage_spec][::-1]
    colors = [s[2] for s in stage_spec][::-1]
    total_rec = metrics["full_with_record"]["e2e_ms"]["mean"]
    bars = ax.barh(labels, vals, color=colors, edgecolor="#1e293b", linewidth=0.5, alpha=0.9)
    for bar, v in zip(bars, vals):
        pct = 100.0 * v / max(total_rec, 1e-6)
        ax.text(v + max(vals) * 0.015, bar.get_y() + bar.get_height() / 2, f"{v:.2f} ms ({pct:.1f}%)", va="center", fontsize=8.5)
    ax.set_xlim(0, max(vals) * 1.38)
    ax.set_xlabel("Mean Latency (ms / frame)")
    ax.set_title(f"1. Per-Stage Latency Breakdown (Full w/ Record = {total_rec:.1f} ms)", fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    # Panel 2: Per-frame latency stability across video timeline
    ax = axes[0, 1]
    f_ids = metrics["pure_perception"]["frame_ids"]
    pure_ms = metrics["pure_perception"]["per_frame_e2e_ms"]
    full_ms = metrics["full_with_record"]["per_frame_e2e_ms"]
    ax.plot(f_ids, pure_ms, label=f"Perception Only (mean {metrics['pure_perception']['e2e_ms']['mean']:.1f} ms, {metrics['pure_perception']['fps']:.1f} FPS)", color="#2563eb", linewidth=1.8, marker="o", markersize=2.5)
    ax.plot(f_ids, full_ms, label=f"Full w/ Recording (mean {metrics['full_with_record']['e2e_ms']['mean']:.1f} ms, {metrics['full_with_record']['fps']:.1f} FPS)", color="#ea580c", linewidth=1.8, marker="s", markersize=2.5)
    ax.axhline(200.0, color="#16a34a", linestyle="--", linewidth=1.3, label="5 FPS Camera Budget (200 ms)")
    ax.axhline(100.0, color="#9333ea", linestyle=":", linewidth=1.2, label="10 FPS Target (100 ms)")
    ax.set_xlabel("Source Video Frame Index")
    ax.set_ylabel("End-to-End Frame Latency (ms)")
    ax.set_title("2. Latency Stability Across Video Timeline", fontweight="bold")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.35)

    # Panel 3: Solo vs Dual-Stream Parallelism Analysis
    ax = axes[1, 0]
    par = metrics["parallelism"]
    cat_labels = [
        "Depth\n(Solo)",
        "Semantic\n(Solo)",
        "Sequential\n(A + B)",
        "Dual-Stream\nParallel",
        "Parallel:\nDepth",
        "Parallel:\nSemantic",
    ]
    cat_vals = [
        par["solo_depth_wall_ms"]["mean"],
        par["solo_seg_wall_ms"]["mean"],
        par["sequential_sum_ms"],
        par["parallel_wall_ms"]["mean"],
        par["parallel_depth_branch_ms"]["mean"],
        par["parallel_seg_branch_ms"]["mean"],
    ]
    cat_colors = ["#3b82f6", "#a855f7", "#64748b", "#059669", "#60a5fa", "#c084fc"]
    x_pos = np.arange(len(cat_labels))
    bars3 = ax.bar(x_pos, cat_vals, color=cat_colors, edgecolor="#1e293b", linewidth=0.6, alpha=0.92, width=0.62)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(cat_labels, fontsize=8.5)
    for bar, v in zip(bars3, cat_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + max(cat_vals) * 0.02, f"{v:.1f} ms", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_ylim(0, max(cat_vals) * 1.22)
    ax.set_ylabel("Mean Latency (ms)")
    ax.set_title(
        f"3. Dual CUDA Stream Parallelism (Speedup = {par['speedup']:.2f}×, Saved {par['saved_ms']:.1f} ms)",
        fontweight="bold",
    )
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    # Panel 4: Top 10 Non-Overlapping GPU Architectural Blocks by Hardware CUDA-Event Time
    ax = axes[1, 1]
    top_layers = metrics["gpu_module_profiler"]["top_gpu_layers_ms"][:10]
    if top_layers:
        op_names = [
            o["layer"]
            .replace("[GPU] LiteAnyStereo V2-M :: ", "LAS2: ")
            .replace("[GPU] ConvNeXt-Tiny FPN :: ", "Seg: ")
            .replace("[GPU] PointCloudVisualizer :: ", "PC3D: ")
            for o in top_layers
        ][::-1]
        op_vals = [o["ms_per_frame"] for o in top_layers][::-1]
        op_pcts = [o["pct"] for o in top_layers][::-1]
        bar_cols = [
            "#2563eb" if n.startswith("LAS2:") else ("#9333ea" if n.startswith("Seg:") else "#ea580c")
            for n in op_names
        ]
        y_pos = np.arange(len(op_names))
        bars4 = ax.barh(y_pos, op_vals, color=bar_cols, edgecolor="#1e293b", linewidth=0.5, alpha=0.88)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([n if len(n) <= 34 else n[:32] + ".." for n in op_names], fontsize=8.0)
        for bar, v, p in zip(bars4, op_vals, op_pcts):
            ax.text(v + max(op_vals) * 0.015, bar.get_y() + bar.get_height() / 2, f"{v:.2f} ms ({p:.1f}%)", va="center", fontsize=8.2)
        ax.set_xlim(0, max(op_vals) * 1.44)
    ax.set_xlabel("Hardware GPU CUDA-Event Time (ms / frame)")
    ax.set_title("4. Top 10 GPU Architectural Blocks (torch.cuda.Event)", fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    plt.tight_layout(rect=[0, 0.01, 1, 0.93])
    out_png = output_dir / "perf_overview.png"
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    return out_png


def generate_static_flamegraph_png(
    folded: dict[str, float],
    output_png: Path,
    *,
    title: str,
    subtitle: str,
    is_cuda: bool = False,
) -> None:
    """Render a clean static high-DPI PNG view of a flamegraph for markdown/IDE preview."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    boxes = _build_flame_nodes(folded)
    total = boxes[0][4]
    max_depth = min(max(b[0] for b in boxes), 26)

    fig_h = max(6.5, min(12.0, 2.2 + max_depth * 0.34))
    fig, ax = plt.subplots(figsize=(16, fig_h), dpi=150)
    fig.patch.set_facecolor("#f8fafc")
    ax.set_facecolor("#f8fafc")

    for depth, x0, w_val, name, val, root_ctx in boxes:
        if depth > max_depth:
            continue
        frac_w = w_val / total
        if frac_w < 0.002 and depth > 0:
            continue
        frac_x = x0 / total
        col_str = "rgb(203,213,225)" if depth == 0 else _classify_flame_color(name, is_cuda=is_cuda, context=root_ctx)
        rgb = tuple(int(c) / 255.0 for c in col_str[4:-1].split(","))
        rect = patches.Rectangle(
            (frac_x, depth),
            frac_w,
            0.90,
            facecolor=rgb,
            edgecolor="#ffffff",
            linewidth=0.35,
        )
        ax.add_patch(rect)
        if frac_w >= 0.032:
            pct = 100.0 * frac_w
            max_chars = max(4, int(frac_w * 175))
            label = f"{name} ({pct:.1f}%)" if frac_w >= 0.085 else name
            if len(label) > max_chars:
                label = label[: max_chars - 2] + ".."
            ax.text(
                frac_x + 0.003,
                depth + 0.45,
                label,
                va="center",
                ha="left",
                fontsize=7.2,
                color="#0f172a",
                clip_on=True,
            )

    ax.set_xlim(0, 1)
    ax.set_ylim(-0.2, max_depth + 1.2)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(f"{title}\n{subtitle}", fontsize=12.5, fontweight="bold", color="#0f172a", pad=10)
    plt.tight_layout()
    fig.savefig(output_png, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Profiling Orchestrator
# ---------------------------------------------------------------------------


def run_profiling(
    *,
    output_dir: Path,
    bench_frames: int = 50,
    stride: int = 45,
    start_frame: int = 100,
    warmup_frames: int = 10,
    parallel_frames: int = 20,
    trace_frames: int = 8,
    sample_frames: int = 40,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    if cfg.HF_ENDPOINT:
        os.environ.setdefault("HF_ENDPOINT", cfg.HF_ENDPOINT)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    proc = psutil.Process(os.getpid())
    proc.cpu_percent(interval=None)
    rss_start_mb = proc.memory_info().rss / (1024**2)

    config_path = resolve_project_path(cfg.SEMANTIC_CONFIG_PATH)
    video_path = resolve_project_path(cfg.VIDEO_PATH)
    model_path = resolve_project_path(cfg.SEMANTIC_MODEL_PATH)
    raw_cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    seg_cfg = dict(raw_cfg.get("segmentation") or {})
    device = str(seg_cfg.get("device", cfg.DEVICE))
    use_half = bool(seg_cfg.get("half", cfg.USE_HALF))
    conf_thresh = float(seg_cfg.get("confidence_threshold", cfg.CONFIDENCE_THRESHOLD))
    min_comp_px = int(seg_cfg.get("min_component_pixels", cfg.MIN_COMPONENT_PIXELS))
    detection_classes = seg_cfg.get("detection_classes", list(cfg.DETECTION_CLASSES))
    obstacle_class_ids = resolve_class_ids(CLASS_NAMES, detection_classes)
    glass_class_ids = resolve_glass_class_ids(
        CLASS_NAMES, seg_cfg.get("glass_classes", list(cfg.GLASS_CLASSES))
    )
    physical_obs_ids = obstacle_class_ids - glass_class_ids

    base_cfg_path = config_path.parent / raw_cfg["base_config"]

    # --- Cold-start timing ---
    print("[1/5] Loading video source and models (measuring cold start)...", flush=True)
    t0 = perf_counter()
    source = StereoVideoPipeline(base_cfg_path, video_path)
    t_video_open_ms = (perf_counter() - t0) * 1000.0

    t1 = perf_counter()
    estimator = source.get_estimator(PRIMARY_MATCHER_TYPE)
    torch.cuda.synchronize()
    t_depth_load_ms = (perf_counter() - t1) * 1000.0
    vram_after_depth_mb = torch.cuda.memory_allocated() / (1024**2)

    t2 = perf_counter()
    segmenter = load_segmenter(model_path, device, use_half)
    torch.cuda.synchronize()
    t_seg_load_ms = (perf_counter() - t2) * 1000.0
    vram_after_models_mb = torch.cuda.memory_allocated() / (1024**2)

    wp_cfg = WaypointPlannerConfig(**(raw_cfg.get("waypoint_planner") or {}))
    waypoint_planner = RGBDWaypointPlanner(wp_cfg)
    pc_cfg = parse_pointcloud_view_config(raw_cfg.get("pointcloud_visualization"))

    frame_ids = [
        min(source.total_frames - 1, start_frame + i * stride)
        for i in range(bench_frames)
    ]

    cuda_dev = device if (device.startswith("cuda") and torch.cuda.is_available()) else None
    props = torch.cuda.get_device_properties(0)
    hardware = {
        "python": platform.python_version(),
        "os": platform.platform(),
        "cpu_cores_logical": os.cpu_count(),
        "pytorch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu_name": props.name,
        "gpu_vram_gib": round(props.total_memory / (1024**3), 2),
        "gpu_sm_count": int(props.multi_processor_count),
        "nvidia_smi_snapshot": _query_nvidia_smi(),
    }

    # --- Phase 1A: Solo vs Dual-Stream Parallelism Benchmark ---
    print(f"[2/5] Benchmarking solo models vs dual CUDA-stream parallelism ({parallel_frames} frames)...", flush=True)
    first_left, first_right = source.read_stereo(frame_ids[0])
    rect_l0, rect_r0 = estimator.rectify_pair(first_left, first_right)

    # First-frame cold inference latency (JIT / cuDNN autotune)
    t_cf0 = perf_counter()
    _ = estimator.estimate_rectified(rect_l0, rect_r0)
    torch.cuda.synchronize()
    first_depth_ms = (perf_counter() - t_cf0) * 1000.0

    t_cf1 = perf_counter()
    _ = segmenter(rect_l0.copy())
    torch.cuda.synchronize()
    first_seg_ms = (perf_counter() - t_cf1) * 1000.0

    # Warmup both solo models
    for _ in range(warmup_frames):
        _ = estimator.estimate_rectified(rect_l0, rect_r0)
        _ = segmenter(rect_l0.copy())
    torch.cuda.synchronize()

    solo_depth_wall: list[float] = []
    solo_depth_gpu: list[float] = []
    solo_seg_wall: list[float] = []
    solo_seg_gpu: list[float] = []

    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)
    for fid in frame_ids[:parallel_frames]:
        l_raw, r_raw = source.read_stereo(fid)
        rl, rr = estimator.rectify_pair(l_raw, r_raw)
        torch.cuda.synchronize()
        ev_s.record()
        ts = perf_counter()
        _ = estimator.estimate_rectified(rl, rr)
        ev_e.record()
        torch.cuda.synchronize()
        solo_depth_wall.append((perf_counter() - ts) * 1000.0)
        solo_depth_gpu.append(float(ev_s.elapsed_time(ev_e)))

        ev_s.record()
        ts = perf_counter()
        _ = segmenter(rl.copy())
        ev_e.record()
        torch.cuda.synchronize()
        solo_seg_wall.append((perf_counter() - ts) * 1000.0)
        solo_seg_gpu.append(float(ev_s.elapsed_time(ev_e)))

    # Parallel dual-stream check on same frames
    par_wall: list[float] = []
    par_depth_b: list[float] = []
    par_seg_b: list[float] = []
    with SemanticDepthPipeline(
        estimator,
        segmenter,
        source.planner,
        confidence_threshold=conf_thresh,
        min_component_pixels=min_comp_px,
        cuda_device=cuda_dev,
        obstacle_class_ids=obstacle_class_ids,
        waypoint_planner=waypoint_planner,
        recorder=None,
    ) as pipe_par:
        for _ in range(5):
            pipe_par.process(frame_ids[0], first_left, first_right, record=False)
        for fid in frame_ids[:parallel_frames]:
            l_raw, r_raw = source.read_stereo(fid)
            rl, rr = estimator.rectify_pair(l_raw, r_raw)
            torch.cuda.synchronize()
            ts = perf_counter()
            f_d = pipe_par._workers.submit(pipe_par._run_branch, 0, estimator.estimate_rectified, rl, rr)
            f_s = pipe_par._workers.submit(pipe_par._run_branch, 1, pipe_par._segment, rl.copy())
            _, d_ms = f_d.result()
            _, s_ms = f_s.result()
            par_wall.append((perf_counter() - ts) * 1000.0)
            par_depth_b.append(d_ms)
            par_seg_b.append(s_ms)

    seq_sum_mean = float(np.mean(solo_depth_wall) + np.mean(solo_seg_wall))
    par_wall_mean = float(np.mean(par_wall))
    parallelism = {
        "frames": parallel_frames,
        "solo_depth_wall_ms": _stats(solo_depth_wall),
        "solo_depth_gpu_ms": _stats(solo_depth_gpu),
        "solo_seg_wall_ms": _stats(solo_seg_wall),
        "solo_seg_gpu_ms": _stats(solo_seg_gpu),
        "sequential_sum_ms": round(seq_sum_mean, 3),
        "parallel_wall_ms": _stats(par_wall),
        "parallel_depth_branch_ms": _stats(par_depth_b),
        "parallel_seg_branch_ms": _stats(par_seg_b),
        "speedup": round(seq_sum_mean / max(par_wall_mean, 1e-6), 3),
        "saved_ms": round(seq_sum_mean - par_wall_mean, 3),
        "depth_contention_ratio": round(float(np.mean(par_depth_b)) / max(float(np.mean(solo_depth_wall)), 1e-6), 3),
        "seg_contention_ratio": round(float(np.mean(par_seg_b)) / max(float(np.mean(solo_seg_wall)), 1e-6), 3),
    }

    # --- Phase 1B: Pure Perception + Avoidance (Clean Steady-State) ---
    print(f"[3/5] Clean steady-state benchmark: Pure Perception vs Full w/ Recording ({bench_frames} frames each)...", flush=True)
    pure_stages: dict[str, list[float]] = defaultdict(list)
    pure_e2e_list: list[float] = []

    with SemanticDepthPipeline(
        estimator,
        segmenter,
        source.planner,
        confidence_threshold=conf_thresh,
        min_component_pixels=min_comp_px,
        cuda_device=cuda_dev,
        obstacle_class_ids=obstacle_class_ids,
        waypoint_planner=waypoint_planner,
        recorder=None,
    ) as pipe:
        for _ in range(warmup_frames):
            pipe.process(frame_ids[0], first_left, first_right, record=False)
        pipe.reset_temporal_state()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        gpu_mon_pure = _GpuMonitor(0.2)
        gpu_mon_pure.start()
        proc.cpu_percent(interval=None)
        prev_h = None
        for fid in frame_ids:
            t_frame_start = perf_counter()
            left_raw, right_raw = source.read_stereo(fid)
            t_read = perf_counter()
            rl, rr = estimator.rectify_pair(left_raw, right_raw)
            t_rect = perf_counter()

            f_d = pipe._workers.submit(pipe._run_branch, 0, estimator.estimate_rectified, rl, rr)
            f_s = pipe._workers.submit(pipe._run_branch, 1, pipe._segment, rl.copy())
            depth_res, d_ms = f_d.result()
            sem_res, s_ms = f_s.result()
            t_par = perf_counter()

            fusion, f_times = _run_fusion_timed(
                depth_res,
                sem_res,
                source.planner,
                fx=estimator.geometry.fx,
                cx=estimator.geometry.cx,
                fy=estimator.geometry.fy,
                cy=estimator.geometry.cy,
                confidence_threshold=conf_thresh,
                min_component_pixels=min_comp_px,
                obstacle_class_ids=obstacle_class_ids,
                waypoint_planner=waypoint_planner,
                prev_heading_rad=prev_h,
                left_rgb=depth_res.left,
            )
            if fusion.waypoint_plan is not None and fusion.waypoint_plan.heading_rad is not None:
                prev_h = fusion.waypoint_plan.heading_rad
            t_end = perf_counter()

            pure_stages["video_read_ms"].append((t_read - t_frame_start) * 1000.0)
            pure_stages["rectify_ms"].append((t_rect - t_read) * 1000.0)
            pure_stages["parallel_gpu_wall_ms"].append((t_par - t_rect) * 1000.0)
            pure_stages["depth_branch_ms"].append(d_ms)
            pure_stages["seg_branch_ms"].append(s_ms)
            for k, v in f_times.items():
                pure_stages[k].append(v)
            pure_stages["perception_total_ms"].append((t_end - t_read) * 1000.0)
            pure_e2e_list.append((t_end - t_frame_start) * 1000.0)

        pure_cpu_pct = proc.cpu_percent(interval=None)
        pure_gpu_mon = gpu_mon_pure.stop()
        pure_peak_alloc_mb = torch.cuda.max_memory_allocated() / (1024**2)
        pure_peak_res_mb = torch.cuda.max_memory_reserved() / (1024**2)

    # --- Phase 1C: Full End-to-End WITH Automatic Recording (Temp Dir) ---
    full_stages: dict[str, list[float]] = defaultdict(list)
    full_e2e_list: list[float] = []
    tmp_rec_dir = Path(tempfile.mkdtemp(prefix="oa_perf_rec_"))
    try:
        visualizer = PointCloudVisualizer(pc_cfg)
        recorder = build_pipeline_recorder(
            raw_cfg,
            fps=max(1.0, source.fps),
            enabled_override=True,
            output_root_override=tmp_rec_dir,
            visualizer=visualizer,
            project_root=PROJECT_ROOT,
        )
        assert recorder is not None
        with SemanticDepthPipeline(
            estimator,
            segmenter,
            source.planner,
            confidence_threshold=conf_thresh,
            min_component_pixels=min_comp_px,
            cuda_device=cuda_dev,
            obstacle_class_ids=obstacle_class_ids,
            waypoint_planner=waypoint_planner,
            recorder=None,
        ) as pipe:
            # Full steady-state warmup (including PointCloud CUDA allocator + FFmpeg writer spawn)
            for _ in range(3):
                w_res = pipe.process(frame_ids[0], first_left, first_right, record=False)
                _ = _record_frame_timed(recorder, first_left, first_right, w_res, estimator.geometry)
            pipe.reset_temporal_state()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

            gpu_mon_full = _GpuMonitor(0.2)
            gpu_mon_full.start()
            proc.cpu_percent(interval=None)
            prev_h = None
            for fid in frame_ids:
                t_frame_start = perf_counter()
                left_raw, right_raw = source.read_stereo(fid)
                t_read = perf_counter()
                rl, rr = estimator.rectify_pair(left_raw, right_raw)
                t_rect = perf_counter()

                f_d = pipe._workers.submit(pipe._run_branch, 0, estimator.estimate_rectified, rl, rr)
                f_s = pipe._workers.submit(pipe._run_branch, 1, pipe._segment, rl.copy())
                depth_res, d_ms = f_d.result()
                sem_res, s_ms = f_s.result()
                t_par = perf_counter()

                fusion, f_times = _run_fusion_timed(
                    depth_res,
                    sem_res,
                    source.planner,
                    fx=estimator.geometry.fx,
                    cx=estimator.geometry.cx,
                    fy=estimator.geometry.fy,
                    cy=estimator.geometry.cy,
                    confidence_threshold=conf_thresh,
                    min_component_pixels=min_comp_px,
                    obstacle_class_ids=obstacle_class_ids,
                    waypoint_planner=waypoint_planner,
                    prev_heading_rad=prev_h,
                    left_rgb=depth_res.left,
                )
                if fusion.waypoint_plan is not None and fusion.waypoint_plan.heading_rad is not None:
                    prev_h = fusion.waypoint_plan.heading_rad
                t_perc_end = perf_counter()

                perc_result = PerceptionResult(
                    fid, depth_res, fusion, d_ms, s_ms, (t_perc_end - t_read) * 1000.0
                )
                r_times = _record_frame_timed(recorder, left_raw, right_raw, perc_result, estimator.geometry)
                t_end = perf_counter()

                full_stages["video_read_ms"].append((t_read - t_frame_start) * 1000.0)
                full_stages["rectify_ms"].append((t_rect - t_read) * 1000.0)
                full_stages["parallel_gpu_wall_ms"].append((t_par - t_rect) * 1000.0)
                full_stages["depth_branch_ms"].append(d_ms)
                full_stages["seg_branch_ms"].append(s_ms)
                for k, v in f_times.items():
                    full_stages[k].append(v)
                for k, v in r_times.items():
                    full_stages[k].append(v)
                full_stages["perception_total_ms"].append((t_perc_end - t_read) * 1000.0)
                full_e2e_list.append((t_end - t_frame_start) * 1000.0)

            full_cpu_pct = proc.cpu_percent(interval=None)
            full_gpu_mon = gpu_mon_full.stop()
            full_peak_alloc_mb = torch.cuda.max_memory_allocated() / (1024**2)
            full_peak_res_mb = torch.cuda.max_memory_reserved() / (1024**2)
            t_close0 = perf_counter()
            recorder.close()
            recorder_close_ms = (perf_counter() - t_close0) * 1000.0
    finally:
        shutil.rmtree(tmp_rec_dir, ignore_errors=True)

    # --- Phase 2: Multi-Thread High-Frequency Sampling Pass (CPU/Wall Flamegraph) ---
    print(f"[4/5] Sampling multi-thread Python call stacks at ~1000 Hz ({sample_frames} full frames)...", flush=True)
    tmp_samp_dir = Path(tempfile.mkdtemp(prefix="oa_perf_samp_"))
    sampler = MultiThreadStackSampler(interval_s=0.001)

    def run_sampling_pass() -> None:
        rec_s = build_pipeline_recorder(
            raw_cfg,
            fps=max(1.0, source.fps),
            enabled_override=True,
            output_root_override=tmp_samp_dir,
            visualizer=PointCloudVisualizer(pc_cfg),
            project_root=PROJECT_ROOT,
        )
        assert rec_s is not None
        with SemanticDepthPipeline(
            estimator,
            segmenter,
            source.planner,
            confidence_threshold=conf_thresh,
            min_component_pixels=min_comp_px,
            cuda_device=cuda_dev,
            obstacle_class_ids=obstacle_class_ids,
            waypoint_planner=waypoint_planner,
            recorder=rec_s,
        ) as pipe_s:
            for _ in range(3):
                pipe_s.process(frame_ids[0], first_left, first_right, record=False)
            pipe_s.reset_temporal_state()
            torch.cuda.synchronize()
            sampler.start()
            try:
                for fid in frame_ids[:sample_frames]:
                    l_raw, r_raw = source.read_stereo(fid)
                    pipe_s.process(fid, l_raw, r_raw, record=True)
            finally:
                torch.cuda.synchronize()
                sampler.stop()

    try:
        run_sampling_pass()
    finally:
        shutil.rmtree(tmp_samp_dir, ignore_errors=True)

    cpu_folded_path = output_dir / "stacks_cpu_wall.folded"
    cpu_folded_lines = [f"{stack} {cnt}" for stack, cnt in sorted(sampler.stacks.items())]
    cpu_folded_path.write_text("\n".join(cpu_folded_lines) + "\n", encoding="utf-8")

    # Compute ms per sample across wall clock (each tick represents wall_duration / total_ticks ms)
    ms_per_sample = (sampler.wall_duration_s * 1000.0) / max(sampler.total_ticks, 1)
    cpu_svg_path = output_dir / "flamegraph_cpu_wall.svg"
    cpu_svg_stats = write_interactive_flamegraph_svg(
        {k: float(v) for k, v in sampler.stacks.items()},
        cpu_svg_path,
        title="Obstacle Avoidance Pipeline — Multi-Thread CPU/Wall Call-Stack Flamegraph",
        subtitle=(
            f"{sample_frames} full frames (w/ recording) · {sampler.active_samples:,} active stack samples "
            f"({sampler.total_ticks:,} ticks @ {sampler.total_ticks / max(sampler.wall_duration_s, 1e-6):.0f} Hz) · "
            f"MainThread + DepthWorker (LiteAnyStereo V2-M) + SegWorker (ConvNeXt-Tiny FPN)"
        ),
        unit_label="samples",
        per_frame_divisor=float(sample_frames),
        unit_to_ms=ms_per_sample,
        is_cuda=False,
    )
    generate_static_flamegraph_png(
        {k: float(v) for k, v in sampler.stacks.items()},
        output_dir / "flamegraph_cpu_wall.png",
        title="Multi-Thread CPU/Wall Call-Stack Flamegraph (Static Preview)",
        subtitle=f"{sample_frames} frames w/ recording · Open flamegraph_cpu_wall.svg in browser for zoom & search",
        is_cuda=False,
    )

    # --- Phase 3A: Hardware GPU CUDA-Event Layer-by-Layer Flamegraph ---
    print(f"[5/5] Profiling GPU nn.Module hardware CUDA-Event layers & PyTorch CPU ops ({trace_frames} frames)...", flush=True)
    gpu_folded: dict[str, float] = defaultdict(float)
    all_layer_inc: dict[str, float] = defaultdict(float)
    stage_gpu_hw_ms: dict[str, float] = {}

    # 3A-1: LiteAnyStereo V2-M layer-by-layer hardware GPU timing (max_depth=3 keeps hook overhead < 1 ms)
    depth_model = getattr(estimator.matcher, "_model", None)
    depth_gpu_us = 0.0
    if isinstance(depth_model, torch.nn.Module):
        with CudaEventModuleProfiler("[GPU] LiteAnyStereo V2-M", depth_model, max_depth=3) as prof_d:
            for _ in range(2):
                _ = estimator.estimate_rectified(rect_l0, rect_r0)
            prof_d.reset_records()
            for fid in frame_ids[:trace_frames]:
                l_raw, r_raw = source.read_stereo(fid)
                rl, rr = estimator.rectify_pair(l_raw, r_raw)
                _ = estimator.estimate_rectified(rl, rr)
            d_folded, d_layers, depth_gpu_us = prof_d.build_folded_stacks()
        for k, v in d_folded.items():
            gpu_folded[k] += v
        for k, v in d_layers.items():
            all_layer_inc[k] += v
        stage_gpu_hw_ms["[GPU] LiteAnyStereo V2-M"] = round(depth_gpu_us / 1000.0 / trace_frames, 3)

    # 3A-2: ConvNeXt-Tiny FPN layer-by-layer hardware GPU timing
    seg_model = getattr(segmenter, "model", None)
    seg_gpu_us = 0.0
    if isinstance(seg_model, torch.nn.Module):
        with CudaEventModuleProfiler("[GPU] ConvNeXt-Tiny FPN", seg_model, max_depth=3) as prof_s:
            for _ in range(2):
                _ = segmenter(rect_l0)
            prof_s.reset_records()
            for fid in frame_ids[:trace_frames]:
                l_raw, r_raw = source.read_stereo(fid)
                rl, _ = estimator.rectify_pair(l_raw, r_raw)
                _ = segmenter(rl)
            s_folded, s_layers, seg_gpu_us = prof_s.build_folded_stacks()
        for k, v in s_folded.items():
            gpu_folded[k] += v
        for k, v in s_layers.items():
            all_layer_inc[k] += v
        stage_gpu_hw_ms["[GPU] ConvNeXt-Tiny FPN"] = round(seg_gpu_us / 1000.0 / trace_frames, 3)

    # 3A-3: PointCloudVisualizer CUDA Z-buffer hardware GPU timing
    vis_gpu = PointCloudVisualizer(pc_cfg)
    pc_gpu_us = 0.0
    for fid in frame_ids[:trace_frames]:
        l_raw, r_raw = source.read_stereo(fid)
        rl, rr = estimator.rectify_pair(l_raw, r_raw)
        d_out = estimator.estimate_rectified(rl, rr)
        s_out = segmenter(rl)
        conf_m = s_out.confidence >= conf_thresh
        obs_m = conf_m & np.isin(s_out.labels, tuple(physical_obs_ids))
        glass_m = conf_m & np.isin(s_out.labels, tuple(glass_class_ids))
        eff_d, eff_v = reconstruct_glass_depth(d_out.depth_m, d_out.valid_mask, glass_m, exclude_mask=obs_m)
        torch.cuda.synchronize()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        _ = vis_gpu.render(
            eff_d,
            eff_v,
            fx=float(estimator.geometry.fx),
            fy=float(estimator.geometry.fy),
            cx=float(estimator.geometry.cx),
            cy=float(estimator.geometry.cy),
            left_bgr=d_out.left,
            obstacle_mask=obs_m,
            glass_mask=glass_m,
            waypoint_plan=None,
            frame_id=fid,
        )
        ev1.record()
        torch.cuda.synchronize()
        pc_gpu_us += max(0.0, float(ev0.elapsed_time(ev1)) * 1000.0)
    gpu_folded["[GPU] PointCloudVisualizer (3D Z-Buffer);_rasterize_cuda (backproject + scatter_reduce_)"] += pc_gpu_us
    all_layer_inc["[GPU] PointCloudVisualizer :: _rasterize_cuda"] = pc_gpu_us
    stage_gpu_hw_ms["[GPU] PointCloudVisualizer (3D Z-Buffer)"] = round(pc_gpu_us / 1000.0 / trace_frames, 3)

    gpu_total_us = sum(gpu_folded.values())
    # Rank informative submodules (excluding root nodes themselves)
    top_gpu_layers = [
        {
            "layer": k,
            "ms_per_frame": round(v / 1000.0 / trace_frames, 3),
            "pct": round(100.0 * v / max(gpu_total_us, 1.0), 2),
        }
        for k, v in sorted(all_layer_inc.items(), key=lambda kv: -kv[1])
        if ":: [GPU]" not in k
    ][:20]

    gpu_folded_path = output_dir / "stacks_gpu_cuda.folded"
    gpu_folded_path.write_text(
        "\n".join(f"{stack} {int(round(us))}" for stack, us in sorted(gpu_folded.items()) if us >= 1.0) + "\n",
        encoding="utf-8",
    )

    gpu_svg_path = output_dir / "flamegraph_gpu_cuda.svg"
    gpu_svg_stats = write_interactive_flamegraph_svg(
        dict(gpu_folded),
        gpu_svg_path,
        title="Obstacle Avoidance Pipeline — Hardware GPU CUDA-Event Layer Flamegraph",
        subtitle=(
            f"{trace_frames} steady-state frames · torch.cuda.Event hardware GPU timing · "
            f"Total GPU Compute {gpu_total_us / 1000.0 / trace_frames:.2f} ms/frame "
            f"(Depth {stage_gpu_hw_ms.get('[GPU] LiteAnyStereo V2-M', 0.0):.2f} ms + "
            f"Seg {stage_gpu_hw_ms.get('[GPU] ConvNeXt-Tiny FPN', 0.0):.2f} ms + "
            f"PointCloud3D {stage_gpu_hw_ms.get('[GPU] PointCloudVisualizer (3D Z-Buffer)', 0.0):.2f} ms)"
        ),
        unit_label="us",
        per_frame_divisor=float(trace_frames),
        unit_to_ms=0.001,
        is_cuda=True,
    )
    generate_static_flamegraph_png(
        dict(gpu_folded),
        output_dir / "flamegraph_gpu_cuda.png",
        title="Hardware GPU CUDA-Event Layer Flamegraph (Static Preview)",
        subtitle=f"{trace_frames} steady-state frames · Open flamegraph_gpu_cuda.svg in browser for zoom & search",
        is_cuda=True,
    )

    # --- Phase 3B: PyTorch Profiler (CPU Operator Dispatch + Chrome Trace) ---
    trace_path = output_dir / "torch_trace.json"
    tmp_trace_dir = Path(tempfile.mkdtemp(prefix="oa_perf_trace_"))
    try:
        vis_t = PointCloudVisualizer(pc_cfg)
        rec_t = build_pipeline_recorder(
            raw_cfg,
            fps=max(1.0, source.fps),
            enabled_override=True,
            output_root_override=tmp_trace_dir,
            visualizer=vis_t,
            project_root=PROJECT_ROOT,
        )
        assert rec_t is not None
        with SemanticDepthPipeline(
            estimator,
            segmenter,
            source.planner,
            confidence_threshold=conf_thresh,
            min_component_pixels=min_comp_px,
            cuda_device=cuda_dev,
            obstacle_class_ids=obstacle_class_ids,
            waypoint_planner=waypoint_planner,
            recorder=None,
        ) as pipe_t:
            for _ in range(3):
                w_r = pipe_t.process(frame_ids[0], first_left, first_right, record=False)
                _ = vis_t.render(
                    w_r.fusion.effective_depth_m if w_r.fusion.effective_depth_m is not None else w_r.depth.depth_m,
                    w_r.fusion.effective_valid_mask if w_r.fusion.effective_valid_mask is not None else w_r.depth.valid_mask,
                    fx=float(estimator.geometry.fx),
                    fy=float(estimator.geometry.fy),
                    cx=float(estimator.geometry.cx),
                    cy=float(estimator.geometry.cy),
                    left_bgr=w_r.depth.left,
                    obstacle_mask=w_r.fusion.obstacle_only_mask,
                    glass_mask=w_r.fusion.glass_mask,
                    waypoint_plan=w_r.fusion.waypoint_plan,
                    frame_id=w_r.frame_id,
                )
            pipe_t.reset_temporal_state()
            torch.cuda.synchronize()

            def _run_depth_annotated(rl, rr):
                with torch.profiler.record_function("[Stage] 3A_Depth_LiteAnyStereo"):
                    return pipe_t._run_branch(0, estimator.estimate_rectified, rl, rr)

            def _run_seg_annotated(rl_copy):
                with torch.profiler.record_function("[Stage] 3B_Seg_ConvNeXtTinyFPN"):
                    return pipe_t._run_branch(1, pipe_t._segment, rl_copy)

            prev_h = None
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU],
                record_shapes=False,
                profile_memory=True,
                with_stack=False,
            ) as prof:
                for fid in frame_ids[:trace_frames]:
                    with torch.profiler.record_function("[Stage] 1_VideoRead"):
                        l_raw, r_raw = source.read_stereo(fid)
                    with torch.profiler.record_function("[Stage] 2_StereoRectify"):
                        rl, rr = estimator.rectify_pair(l_raw, r_raw)
                    f_d = pipe_t._workers.submit(_run_depth_annotated, rl, rr)
                    f_s = pipe_t._workers.submit(_run_seg_annotated, rl.copy())
                    depth_res, d_ms = f_d.result()
                    sem_res, s_ms = f_s.result()
                    fusion, _ = _run_fusion_timed(
                        depth_res,
                        sem_res,
                        source.planner,
                        fx=estimator.geometry.fx,
                        cx=estimator.geometry.cx,
                        fy=estimator.geometry.fy,
                        cy=estimator.geometry.cy,
                        confidence_threshold=conf_thresh,
                        min_component_pixels=min_comp_px,
                        obstacle_class_ids=obstacle_class_ids,
                        waypoint_planner=waypoint_planner,
                        prev_heading_rad=prev_h,
                        left_rgb=depth_res.left,
                        record_annotations=True,
                    )
                    if fusion.waypoint_plan is not None and fusion.waypoint_plan.heading_rad is not None:
                        prev_h = fusion.waypoint_plan.heading_rad
                    pr = PerceptionResult(fid, depth_res, fusion, d_ms, s_ms, 0.0)
                    _record_frame_timed(rec_t, l_raw, r_raw, pr, estimator.geometry, record_annotations=True)
                    prof.step()

            rec_t.close()
            prof.export_chrome_trace(str(trace_path))

            key_avgs = prof.key_averages()
            top_cpu_ops = []
            for item in sorted(key_avgs, key=lambda x: -x.self_cpu_time_total)[:15]:
                top_cpu_ops.append(
                    {
                        "name": item.key,
                        "calls": int(item.count),
                        "self_cpu_ms_per_frame": round(item.self_cpu_time_total / 1000.0 / trace_frames, 3),
                        "cpu_total_ms_per_frame": round(item.cpu_time_total / 1000.0 / trace_frames, 3),
                    }
                )
    finally:
        shutil.rmtree(tmp_trace_dir, ignore_errors=True)

    torch_ops_folded, torch_ops_summary = extract_cpu_op_stacks_from_trace(trace_path)
    torch_ops_summary["profiled_frames"] = trace_frames
    torch_ops_summary["top_cpu_ops"] = top_cpu_ops

    torch_folded_path = output_dir / "stacks_torch_ops.folded"
    torch_folded_path.write_text(
        "\n".join(f"{stack} {int(round(us))}" for stack, us in sorted(torch_ops_folded.items()) if us >= 1.0) + "\n",
        encoding="utf-8",
    )
    torch_svg_path = output_dir / "flamegraph_torch_ops.svg"
    torch_svg_stats = write_interactive_flamegraph_svg(
        torch_ops_folded,
        torch_svg_path,
        title="Obstacle Avoidance Pipeline — PyTorch Stage & aten::* CPU Operator Flamegraph",
        subtitle=(
            f"{trace_frames} steady-state frames · {torch_ops_summary['total_cpu_op_events']:,} PyTorch stage/op spans · "
            f"Recorded Total {torch_ops_summary['total_cpu_op_ms'] / trace_frames:.2f} ms/frame across all threads"
        ),
        unit_label="us",
        per_frame_divisor=float(trace_frames),
        unit_to_ms=0.001,
        is_cuda=False,
    )

    gpu_module_summary = {
        "profiled_frames": trace_frames,
        "total_gpu_compute_ms_per_frame": round(gpu_total_us / 1000.0 / trace_frames, 3),
        "stage_gpu_ms_per_frame": stage_gpu_hw_ms,
        "top_gpu_layers_ms": top_gpu_layers,
        "svg_stats": gpu_svg_stats,
    }

    rss_end_mb = proc.memory_info().rss / (1024**2)
    source.close()

    # Top CPU sampled leaf & inclusive functions
    leaf_counts: Counter[str] = Counter()
    incl_counts: Counter[str] = Counter()
    for stack_str, cnt in sampler.stacks.items():
        parts = stack_str.split(";")
        leaf_counts[parts[-1]] += cnt
        for p in set(parts):
            incl_counts[p] += cnt

    top_sampled_leaves = [
        {
            "frame": k,
            "samples": int(v),
            "pct_active": round(100.0 * v / max(sampler.active_samples, 1), 2),
            "est_ms_per_frame": round((v * ms_per_sample) / sample_frames, 2),
        }
        for k, v in leaf_counts.most_common(15)
    ]

    pure_e2e_stats = _stats(pure_e2e_list)
    full_e2e_stats = _stats(full_e2e_list)

    metrics = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "hardware": hardware,
        "benchmark_config": {
            "video": cfg.VIDEO_PATH,
            "semantic_model": cfg.SEMANTIC_MODEL_PATH,
            "depth_model": "LiteAnyStereo V2-M (LAS2_M.pth, fp16)",
            "resolution": "640x480 stereo (1280x480 packed)",
            "video_fps": round(float(source.fps), 2),
            "bench_frames": bench_frames,
            "warmup_frames": warmup_frames,
            "start_frame": start_frame,
            "stride": stride,
            "sample_frames": sample_frames,
            "trace_frames": trace_frames,
        },
        "cold_start": {
            "video_open_ms": round(t_video_open_ms, 2),
            "depth_model_load_ms": round(t_depth_load_ms, 2),
            "seg_model_load_ms": round(t_seg_load_ms, 2),
            "first_depth_infer_ms": round(first_depth_ms, 2),
            "first_seg_infer_ms": round(first_seg_ms, 2),
            "vram_after_depth_mb": round(vram_after_depth_mb, 2),
            "vram_after_models_mb": round(vram_after_models_mb, 2),
            "rss_start_mb": round(rss_start_mb, 2),
            "rss_end_mb": round(rss_end_mb, 2),
        },
        "parallelism": parallelism,
        "pure_perception": {
            "frame_ids": frame_ids,
            "per_frame_e2e_ms": [round(x, 3) for x in pure_e2e_list],
            "e2e_ms": pure_e2e_stats,
            "fps": round(1000.0 / max(pure_e2e_stats["mean"], 1e-6), 2),
            "perception_only_fps": round(1000.0 / max(_stats(pure_stages["perception_total_ms"])["mean"], 1e-6), 2),
            "stages": {k: _stats(v) for k, v in pure_stages.items()},
            "peak_vram_allocated_mb": round(pure_peak_alloc_mb, 2),
            "peak_vram_reserved_mb": round(pure_peak_res_mb, 2),
            "process_cpu_pct": round(float(pure_cpu_pct), 1),
            "gpu_monitor": pure_gpu_mon,
        },
        "full_with_record": {
            "frame_ids": frame_ids,
            "per_frame_e2e_ms": [round(x, 3) for x in full_e2e_list],
            "e2e_ms": full_e2e_stats,
            "fps": round(1000.0 / max(full_e2e_stats["mean"], 1e-6), 2),
            "stages": {k: _stats(v) for k, v in full_stages.items()},
            "recorder_close_ms": round(recorder_close_ms, 2),
            "peak_vram_allocated_mb": round(full_peak_alloc_mb, 2),
            "peak_vram_reserved_mb": round(full_peak_res_mb, 2),
            "process_cpu_pct": round(float(full_cpu_pct), 1),
            "gpu_monitor": full_gpu_mon,
        },
        "stack_sampling": {
            "sample_frames": sample_frames,
            "wall_duration_s": round(sampler.wall_duration_s, 3),
            "total_ticks": sampler.total_ticks,
            "effective_hz": round(sampler.total_ticks / max(sampler.wall_duration_s, 1e-6), 1),
            "active_samples": sampler.active_samples,
            "unique_stacks": len(sampler.stacks),
            "svg_stats": cpu_svg_stats,
            "top_leaf_frames": top_sampled_leaves,
        },
        "gpu_module_profiler": gpu_module_summary,
        "torch_ops_profiler": {
            **torch_ops_summary,
            "svg_stats": torch_svg_stats,
        },
    }

    (output_dir / "perf_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    generate_overview_charts(metrics, output_dir)
    write_markdown_report(metrics, output_dir)
    return metrics


def write_markdown_report(m: dict, output_dir: Path) -> Path:
    hw = m["hardware"]
    cs = m["cold_start"]
    par = m["parallelism"]
    pure = m["pure_perception"]
    full = m["full_with_record"]
    gpu_p = m["gpu_module_profiler"]
    tops = m["torch_ops_profiler"]
    samp = m["stack_sampling"]

    total_full = full["e2e_ms"]["mean"]
    total_pure = pure["e2e_ms"]["mean"]
    fs = full["stages"]
    ps = pure["stages"]
    tf = max(gpu_p["profiled_frames"], 1)

    # Calculate budget headroom against 5 FPS camera (200 ms)
    headroom_pure = 200.0 / max(total_pure, 1e-6)
    headroom_full = 200.0 / max(total_full, 1e-6)

    def _row(name: str, pure_d: dict | None, full_d: dict) -> str:
        p_str = f"{pure_d['mean']:.2f} / {pure_d['p95']:.2f}" if pure_d else "—"
        pct = 100.0 * full_d["mean"] / max(total_full, 1e-6)
        return (
            f"| {name} | {p_str} | {full_d['mean']:.2f} | {full_d['p50']:.2f} | "
            f"{full_d['p95']:.2f} | {full_d['max']:.2f} | {pct:.1f}% |"
        )

    lines = [
        "# 水下双目避障工程性能分析报告（Perf & Flamegraph）",
        "",
        f"> 生成时间：`{m['generated_at']}` · 采样视频：`{m['benchmark_config']['video']}`（`{m['benchmark_config']['resolution']}` @ `{m['benchmark_config']['video_fps']} FPS`）",
        "",
        "## 1. 产物导航（`docs/perf/`）",
        "",
        "| 文件 | 说明 | 推荐打开方式 |",
        "| --- | --- | --- |",
        "| `flamegraph_cpu_wall.svg` | **多线程 CPU/Wall 调用栈交互式火焰图**（含 MainThread + DepthWorker + SegWorker，支持点击缩放与 Ctrl+F 搜索） | 浏览器直接打开 |",
        "| `flamegraph_gpu_cuda.svg` | **GPU 硬件分层执行交互式火焰图**（基于 `torch.cuda.Event` 精确测量 `LiteAnyStereo V2-M`、`ConvNeXt-Tiny FPN` 逐层与 `3D 点云 Z-Buffer` GPU 硬件耗时） | 浏览器直接打开 |",
        "| `flamegraph_torch_ops.svg` | **PyTorch 阶段 → `aten::*` 算子交互式火焰图**（基于 `torch.profiler` 全流程算子调度树） | 浏览器直接打开 |",
        "| `perf_overview.png` | 4 联性能总览图（分阶段拆解、时序延迟稳定性、双 CUDA Stream 并行度、Top-10 GPU 子模块） | Markdown / 图片查看器 |",
        "| `flamegraph_cpu_wall.png` / `flamegraph_gpu_cuda.png` | 两张核心火焰图的静态高清预览图 | Markdown / IDE 预览 |",
        "| `torch_trace.json` | PyTorch 阶段与算子时间线 Chrome Trace | 拖入 `https://ui.perfetto.dev` 或 `chrome://tracing` |",
        "| `stacks_cpu_wall.folded` / `stacks_gpu_cuda.folded` / `stacks_torch_ops.folded` | 标准 Brendan Gregg 折叠栈原始文本（可复用于任意火焰图工具） | 文本 / `flamegraph.pl` |",
        "| `perf_metrics.json` | 全部原始统计指标与逐帧耗时数据 | 程序化分析 |",
        "",
        "![性能总览图](perf_overview.png)",
        "",
        "---",
        "",
        "## 2. 测试环境与核心性能摘要",
        "",
        f"- **GPU**：`{hw['gpu_name']}`（`{hw['gpu_vram_gib']} GiB VRAM`，`{hw['gpu_sm_count']} SMs`，CUDA `{hw['cuda']}`，PyTorch `{hw['pytorch']}`）",
        f"- **CPU / OS**：`{hw['cpu_cores_logical']}` 逻辑核 · `{hw['os']}` · Python `{hw['python']}`",
        f"- **模型配置**：主体深度 `{m['benchmark_config']['depth_model']}` + 语义分割 `ConvNeXt-Tiny FPN`（`{m['benchmark_config']['semantic_model']}`，FP16）",
        f"- **评测规模**：预热 `{m['benchmark_config']['warmup_frames']}` 帧后，横跨整段视频采样 `{m['benchmark_config']['bench_frames']}` 帧（步长 `{m['benchmark_config']['stride']}`），与采样分析器解耦执行无侵入计时。",
        "",
        "### 核心性能指标总表",
        "",
        "| 运行模式 | 平均帧耗时 (ms) | P50 (ms) | P95 (ms) | P99 (ms) | 稳态帧率 (FPS) | 相对 5 FPS 采集余量 | 峰值 PyTorch 显存 (Alloc / Reserved) | 进程平均 CPU |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| **纯感知 + 避障规划**（`--no-record`） | **{total_pure:.2f}** | {pure['e2e_ms']['p50']:.2f} | {pure['e2e_ms']['p95']:.2f} | {pure['e2e_ms']['p99']:.2f} | **{pure['fps']:.2f} FPS** | **{headroom_pure:.2f}×** | {pure['peak_vram_allocated_mb']:.1f} / {pure['peak_vram_reserved_mb']:.1f} MiB | {pure['process_cpu_pct']:.0f}% |",
        f"| **全流程含三路视频自动录制**（默认模式） | **{total_full:.2f}** | {full['e2e_ms']['p50']:.2f} | {full['e2e_ms']['p95']:.2f} | {full['e2e_ms']['p99']:.2f} | **{full['fps']:.2f} FPS** | **{headroom_full:.2f}×** | {full['peak_vram_allocated_mb']:.1f} / {full['peak_vram_reserved_mb']:.1f} MiB | {full['process_cpu_pct']:.0f}% |",
        "",
        "### 冷启动与内存占用",
        "",
        f"- 视频打开：`{cs['video_open_ms']:.1f} ms` · 加载 `LiteAnyStereo V2-M`：`{cs['depth_model_load_ms']:.1f} ms`（常驻显存 `{cs['vram_after_depth_mb']:.1f} MiB`）· 加载 `ConvNeXt-Tiny FPN`：`{cs['seg_model_load_ms']:.1f} ms`（两模型合计常驻 `{cs['vram_after_models_mb']:.1f} MiB`）。",
        f"- 首帧冷推理（含 CUDA kernel / cuDNN 初始化）：深度 `{cs['first_depth_infer_ms']:.1f} ms`，语义 `{cs['first_seg_infer_ms']:.1f} ms`（预热后即回落至稳态）。",
        f"- 进程常驻内存（RSS）：`{cs['rss_start_mb']:.0f} MiB` → 稳态 `{cs['rss_end_mb']:.0f} MiB`；录像结束封装耗时：`{full['recorder_close_ms']:.1f} ms`。",
        "",
        "---",
        "",
        "## 3. 分阶段耗时精准拆解",
        "",
        "| 流水线阶段 | 纯感知 Mean / P95 (ms) | 含录制 Mean (ms) | 含录制 P50 (ms) | 含录制 P95 (ms) | 含录制 Max (ms) | 占全流程耗时 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        _row("1. 视频读取与双目拆分 (`read_stereo`)", ps["video_read_ms"], fs["video_read_ms"]),
        _row("2. 立体矫正 (`rectify_pair`)", ps["rectify_ms"], fs["rectify_ms"]),
        _row("3. **双 CUDA Stream 并行推理墙钟 (`Depth ∥ Seg`)**", ps["parallel_gpu_wall_ms"], fs["parallel_gpu_wall_ms"]),
        _row("   ├─ 深度分支 (`LiteAnyStereo V2-M`)", ps["depth_branch_ms"], fs["depth_branch_ms"]),
        _row("   └─ 语义分支 (`ConvNeXt-Tiny FPN`)", ps["seg_branch_ms"], fs["seg_branch_ms"]),
        _row("4A. 掩膜对齐与预处理 (`mask_prep`)", ps["mask_prep_ms"], fs["mask_prep_ms"]),
        _row("4B. 列投影避障 (`ColumnAvoidancePlanner`)", ps["column_avoidance_ms"], fs["column_avoidance_ms"]),
        _row("5. 3D RGB-D 航点规划 (`RGBDWaypointPlanner`)", ps["waypoint_3d_ms"], fs["waypoint_3d_ms"]),
        _row("6. 连通域目标统计 (`connectedComponents`)", ps["connected_components_ms"], fs["connected_components_ms"]),
        _row("7A. 原始双目帧拼接 (`_pack_raw_stereo`)", None, fs["pack_raw_ms"]),
        _row("7B. 左侧 RGB+掩膜+轨迹绘制 (`render_rgb_waypoint_debug`)", None, fs["rgb_debug_ms"]),
        _row("8. **右侧 3D 点云反投影与 Z-Buffer 渲染 (`PointCloudVisualizer`)**", None, fs["pointcloud_3d_ms"]),
        _row("9A. FFmpeg H.264 写入 (`raw_data` 管道)", None, fs["ffmpeg_raw_ms"]),
        _row("9B. FFmpeg H.264 写入 (`output_data` 管道)", None, fs["ffmpeg_output_ms"]),
        _row("9C. FFmpeg H.264 写入 (`reproject_data` 管道)", None, fs["ffmpeg_reproject_ms"]),
        f"| **合计：单帧端到端总耗时** | **{pure['e2e_ms']['mean']:.2f} / {pure['e2e_ms']['p95']:.2f}** | **{full['e2e_ms']['mean']:.2f}** | **{full['e2e_ms']['p50']:.2f}** | **{full['e2e_ms']['p95']:.2f}** | **{full['e2e_ms']['max']:.2f}** | **100.0%** |",
        "",
        f"> 注：3D 点云每帧平均反投影有效点数 **`{fs['point_count']['mean']:,.0f}`** 点，语义高亮障碍点数 **`{fs['obstacle_point_count']['mean']:,.0f}`** 点。",
        "",
        "---",
        "",
        "## 4. 双 CUDA Stream 并行度与 GPU 硬件耗时分析",
        "",
        "| 测试项 | 墙钟均值 (ms) | GPU Event 均值 (ms) | P95 (ms) | 备注 |",
        "| --- | ---: | ---: | ---: | --- |",
        f"| `LiteAnyStereo V2-M` 单独运行 | {par['solo_depth_wall_ms']['mean']:.2f} | {par['solo_depth_gpu_ms']['mean']:.2f} | {par['solo_depth_wall_ms']['p95']:.2f} | 主体深度估计（含 H2D/D2H 与视差投影） |",
        f"| `ConvNeXt-Tiny FPN` 单独运行 | {par['solo_seg_wall_ms']['mean']:.2f} | {par['solo_seg_gpu_ms']['mean']:.2f} | {par['solo_seg_wall_ms']['p95']:.2f} | 12类语义分割（含预处理与12→3映射） |",
        f"| 严格串行合计（Solo A + Solo B） | **{par['sequential_sum_ms']:.2f}** | — | — | 理论无并行基线 |",
        f"| 双 Stream 同帧并行墙钟 (`SemanticDepthPipeline`) | **{par['parallel_wall_ms']['mean']:.2f}** | — | {par['parallel_wall_ms']['p95']:.2f} | **加速比 `{par['speedup']:.2f}×`（每帧节省 `{par['saved_ms']:.2f} ms`）** |",
        f"| ├─ 并行态深度分支耗时 | {par['parallel_depth_branch_ms']['mean']:.2f} | — | {par['parallel_depth_branch_ms']['p95']:.2f} | 竞争系数 `{par['depth_contention_ratio']:.2f}×` |",
        f"| └─ 并行态语义分支耗时 | {par['parallel_seg_branch_ms']['mean']:.2f} | — | {par['parallel_seg_branch_ms']['p95']:.2f} | 竞争系数 `{par['seg_contention_ratio']:.2f}×` |",
        "",
        "### 三大 GPU 计算模块纯硬件耗时拆解（`torch.cuda.Event` 实测）",
        "",
        f"> 说明：当前环境为 Windows + RTX 5060 (Blackwell `sm_120`)，PyTorch Kineto 的 CUPTI 回调返回 `CUPTI_ERROR_INVALID_DEVICE`，因此本报告采用原生 CUDA Runtime `torch.cuda.Event` 前向钩子对每个 `nn.Module` 与点云 CUDA 渲染路径进行零重复计数的真机硬件计时（采样 `{tf}` 帧稳态均值）。",
        "",
        "| GPU 计算子系统 | 纯硬件 GPU 耗时 (ms / frame) | 占 GPU 总计算量 |",
        "| --- | ---: | ---: |",
    ]

    gpu_sum_ms = max(gpu_p["total_gpu_compute_ms_per_frame"], 1e-6)
    for stg, ms_val in gpu_p["stage_gpu_ms_per_frame"].items():
        lines.append(f"| `{stg}` | {ms_val:.2f} | {100.0 * ms_val / gpu_sum_ms:.1f}% |")
    lines.append(f"| **GPU 硬件计算合计** | **{gpu_sum_ms:.2f}** | **100.0%** |")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 5. 火焰图预览与 Top 热点函数 / GPU 子模块",
            "",
            "### 5.1 多线程 CPU/Wall 调用栈火焰图（静态预览 · 交互版见 `flamegraph_cpu_wall.svg`）",
            "",
            f"- 采样参数：`{samp['sample_frames']}` 帧全流程，共采集 `{samp['active_samples']:,}` 个活跃线程栈样本（`{samp['effective_hz']:.0f} Hz`，`{samp['unique_stacks']}` 条唯一调用栈，已过滤线程池空闲等待与 PyTorch `_call_impl` 冗余封装层）。",
            "",
            "![CPU/Wall 火焰图预览](flamegraph_cpu_wall.png)",
            "",
            "#### Top 10 活跃调用栈叶子节点（CPU / 同步阻塞热点）",
            "",
            "| 排名 | 函数位置 | 采样次数 | 活跃样本占比 | 估算每帧耗时 (ms) |",
            "| ---: | --- | ---: | ---: | ---: |",
        ]
    )

    for i, item in enumerate(samp["top_leaf_frames"][:10], 1):
        lines.append(
            f"| {i} | `{item['frame']}` | {item['samples']} | {item['pct_active']:.2f}% | {item['est_ms_per_frame']:.2f} |"
        )

    lines.extend(
        [
            "",
            "### 5.2 GPU 硬件分层执行火焰图（静态预览 · 交互版见 `flamegraph_gpu_cuda.svg`）",
            "",
            "![GPU CUDA 火焰图预览](flamegraph_gpu_cuda.png)",
            "",
            "#### Top 10 GPU 耗时网络层 / 模块（`torch.cuda.Event` 含子层归因）",
            "",
            "| 排名 | GPU 模块层级 | GPU 硬件耗时 (ms / frame) | 占 GPU 总计算量 |",
            "| ---: | --- | ---: | ---: |",
        ]
    )
    for i, item in enumerate(gpu_p["top_gpu_layers_ms"][:10], 1):
        lines.append(
            f"| {i} | `{item['layer']}` | {item['ms_per_frame']:.2f} | {item['pct']:.1f}% |"
        )

    lines.extend(
        [
            "",
            "#### Top 10 PyTorch 算子 CPU 调度耗时（`torch.profiler`，完整树见 `flamegraph_torch_ops.svg`）",
            "",
            "| 排名 | PyTorch 算子 / 阶段 | 调用次数（{0}帧） | Self CPU (ms / frame) | Total CPU (ms / frame) |".format(tf),
            "| ---: | --- | ---: | ---: | ---: |",
        ]
    )
    for i, item in enumerate(tops["top_cpu_ops"][:10], 1):
        lines.append(
            f"| {i} | `{item['name']}` | {item['calls']} | {item['self_cpu_ms_per_frame']:.2f} | {item['cpu_total_ms_per_frame']:.2f} |"
        )

    # Data-driven engineering optimization recommendations
    rec_overhead_ms = fs["recorder_total_ms"]["mean"]
    fusion_ms = fs["fusion_total_ms"]["mean"]
    cc_ms = fs["connected_components_ms"]["mean"]
    wp_ms = fs["waypoint_3d_ms"]["mean"]
    pc_ms = fs["pointcloud_3d_ms"]["mean"]
    ff_ms = fs["ffmpeg_raw_ms"]["mean"] + fs["ffmpeg_output_ms"]["mean"] + fs["ffmpeg_reproject_ms"]["mean"]
    seg_cpu_gap = max(0.0, par["solo_seg_wall_ms"]["mean"] - gpu_p["stage_gpu_ms_per_frame"].get("[GPU] ConvNeXt-Tiny FPN", 0.0))

    lines.extend(
        [
            "",
            "---",
            "",
            "## 6. 瓶颈诊断与针对性优化建议",
            "",
            f"1. **当前实时性评估**：面向当前水下双目相机 `5 FPS`（`200 ms/帧` 预算），纯感知避障（`{total_pure:.1f} ms`，`{pure['fps']:.1f} FPS`）与含三路视频录制全流程（`{total_full:.1f} ms`，`{full['fps']:.1f} FPS`）均显著满足实时要求，余量分别为 **`{headroom_pure:.2f}×`** 与 **`{headroom_full:.2f}×`**。",
            f"2. **第一大瓶颈 — 深度 + 语义联合推理（`{fs['parallel_gpu_wall_ms']['mean']:.1f} ms`，占全流程 `{100.0 * fs['parallel_gpu_wall_ms']['mean'] / total_full:.1f}%`）**：",
            f"   - `LiteAnyStereo V2-M`（纯模型 GPU `{gpu_p['stage_gpu_ms_per_frame'].get('[GPU] LiteAnyStereo V2-M', 0.0):.1f} ms`，整分支 `{par['solo_depth_wall_ms']['mean']:.1f} ms`）中主要计算集中在 `Aggregation`（`FasterNetResidual` + `PartialConv3`）与特征编码；`ConvNeXt-Tiny FPN` 纯模型 GPU 仅 `{gpu_p['stage_gpu_ms_per_frame'].get('[GPU] ConvNeXt-Tiny FPN', 0.0):.1f} ms`，但整分支耗时 `{par['solo_seg_wall_ms']['mean']:.1f} ms`（前后处理与 D2H 搬运占约 **`{seg_cpu_gap:.1f} ms`**）。",
            "   - **立即可落地的高收益优化**：在 `UnifiedSegmenter.__call__()` 中将 **12 类→3 类概率聚合与 argmax 移至 GPU 上完成**，仅回传 `labels (307 KB uint8)` + `confidence (1.2 MB fp32)` 而非整张 12 类 `probs (14.75 MB fp32)`，可直接削减约 **10~15 ms** 的语义分支 D2H 与 CPU NumPy 聚合耗时！",
            "   - **部署级加速**：实机/Jetson 部署时对两模型导出 **TensorRT FP16 引擎**（或 `torch.compile(mode='reduce-overhead')`），预计可将并行感知进一步压至 **25~35 ms（30+ FPS）**。",
            f"3. **第二大瓶颈 — 同步视频渲染与录制开销（`{rec_overhead_ms:.1f} ms`，其中 3D 点云 `{pc_ms:.1f} ms`、FFmpeg 管道 `{ff_ms:.1f} ms`）**：",
            "   - 当前 `recorder.record()` 在主线程同步阻塞执行；若将其解耦为独立后台消费者线程（有界队列 `maxsize=2` + 异步点云渲染与 FFmpeg 编码），主避障控制环路可立即恢复至纯感知帧率，彻底消除录制对控制周期的影响。",
            f"4. **CPU 融合与规划（合计 `{fusion_ms:.1f} ms`，其中 3D 航点 `{wp_ms:.1f} ms`、连通域 `{cc_ms:.1f} ms`）**：",
            "   - `fuse_semantic_depth()` 中 `components == component_id` 全图布尔索引可改为仅在每个组件 `bbox` 切片上索引，且在仅需航点控制时支持跳过目标框统计。",
            "5. **主机↔显存搬运优化**：",
            "   - `LiteAnyStereoMatcher` 与 `UnifiedSegmenter` 可将 `cvtColor` + ImageNet 归一化移入 GPU 并配合 `pin_memory()` + `non_blocking=True` 上传，消除分页内存同步拷贝停顿。",
            "",
            "---",
            "",
            "## 7. 复现命令",
            "",
            "```powershell",
            "$py = 'D:\\Documents\\Project\\BJTU_Under_Water_Visual_System\\.venv\\Scripts\\python.exe'",
            "& $py tools/profile_pipeline.py --output-dir docs/perf",
            "```",
            "",
        ]
    )

    report_path = output_dir / "perf_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Profile obstacle avoidance pipeline & generate flamegraphs.")
    parser.add_argument("--output-dir", type=Path, default=resolve_project_path("docs/perf"))
    parser.add_argument("--bench-frames", type=int, default=50)
    parser.add_argument("--stride", type=int, default=45)
    parser.add_argument("--start-frame", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--parallel-frames", type=int, default=20)
    parser.add_argument("--sample-frames", type=int, default=40)
    parser.add_argument("--trace-frames", type=int, default=8)
    args = parser.parse_args(argv)

    out_dir = args.output_dir if args.output_dir.is_absolute() else resolve_project_path(args.output_dir)
    metrics = run_profiling(
        output_dir=out_dir,
        bench_frames=args.bench_frames,
        stride=args.stride,
        start_frame=args.start_frame,
        warmup_frames=args.warmup,
        parallel_frames=args.parallel_frames,
        sample_frames=args.sample_frames,
        trace_frames=args.trace_frames,
    )
    print("\n=== Profiling Summary ===")
    print(
        json.dumps(
            {
                "output_dir": str(out_dir),
                "pure_perception_mean_ms": metrics["pure_perception"]["e2e_ms"]["mean"],
                "pure_perception_fps": metrics["pure_perception"]["fps"],
                "full_with_record_mean_ms": metrics["full_with_record"]["e2e_ms"]["mean"],
                "full_with_record_fps": metrics["full_with_record"]["fps"],
                "dual_stream_speedup": metrics["parallelism"]["speedup"],
                "cpu_flamegraph_samples": metrics["stack_sampling"]["active_samples"],
                "gpu_compute_ms_per_frame": metrics["gpu_module_profiler"]["total_gpu_compute_ms_per_frame"],
                "torch_cpu_op_events": metrics["torch_ops_profiler"]["total_cpu_op_events"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
