# -*- coding: utf-8 -*-
"""目标深度/三维距离与稠密深度图输出可视化子模块。

复用 obstacle_avoidance/src/visualization/depth_report.py 的 Turbo 伪彩与深色 HUD 配色风格，
负责在追踪视图与并排深度图面板上直观展示每个识别/追踪目标的深度 Z 与三维欧氏距离 D。
"""
from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Mapping, Optional, Sequence

import cv2
import numpy as np

from motion_mirror_visualizer import FONT, center, id_color

if TYPE_CHECKING:
    from depth_module import DepthFrame


_UNAVAILABLE_BGR = (41, 36, 34)
_HUD_BG_BGR = (24, 21, 18)
_DIVIDER_BGR = (74, 65, 53)
_TEXT_BGR = (248, 246, 238)
_TEXT_MUTED_BGR = (176, 168, 156)
_CYAN_BGR = (235, 224, 96)
_NEAR_COLOR_INDEX = 226
_FAR_COLOR_INDEX = 20


@lru_cache(maxsize=8)
def _colorbar_strip(width: int) -> np.ndarray:
    indices = np.linspace(_NEAR_COLOR_INDEX, _FAR_COLOR_INDEX, max(2, int(width)), dtype=np.uint8)
    return cv2.applyColorMap(indices.reshape(1, -1), cv2.COLORMAP_TURBO)


def colorize_depth_map(
    depth_m: np.ndarray,
    valid: np.ndarray,
    max_depth_m: float = 4.0,
) -> np.ndarray:
    """将米制深度图渲染为 Turbo 伪彩图（近处暖色、远处冷色、无效区深灰）。"""
    display_max = max(float(max_depth_m), 0.5)
    depth = np.asarray(depth_m, dtype=np.float32)
    mask = np.asarray(valid, dtype=bool) & np.isfinite(depth) & (depth > 0.0)
    fraction = np.clip(np.where(mask, depth, display_max), 0.0, display_max) / display_max
    color_index = np.full(depth.shape, _FAR_COLOR_INDEX, dtype=np.uint8)
    color_index[mask] = (
        _NEAR_COLOR_INDEX - (_NEAR_COLOR_INDEX - _FAR_COLOR_INDEX) * fraction[mask]
    ).astype(np.uint8)
    colored = cv2.applyColorMap(color_index, cv2.COLORMAP_TURBO)
    colored[~mask] = _UNAVAILABLE_BGR
    return colored


def format_depth_distance(
    depth_mm: Optional[float],
    distance_mm: Optional[float],
    valid: bool,
    *,
    unverified: bool = False,
) -> str:
    """格式化目标深度 Z 与三维距离 D（纯 ASCII，避免 OpenCV putText 中文乱码）。"""
    if not valid or depth_mm is None or depth_mm <= 0:
        return "Z:-- D:--"
    z_m = float(depth_mm) / 1000.0
    d_m = (float(distance_mm) / 1000.0) if (distance_mm is not None and distance_mm > 0) else z_m
    prefix = "~" if unverified else ""
    return f"Z:{prefix}{z_m:.2f}m D:{prefix}{d_m:.2f}m"


def _draw_pill(
    frame: np.ndarray,
    text: str,
    x: int,
    y: int,
    *,
    accent_color: tuple[int, int, int],
    text_color: tuple[int, int, int] = _TEXT_BGR,
    scale: float = 0.44,
    alpha: float = 0.72,
) -> None:
    """在 (x, y) 左上角绘制半透明深底圆角风格标签条（带左侧色彩标识线）。"""
    h, w = frame.shape[:2]
    (tw, th), baseline = cv2.getTextSize(text, FONT, scale, 1)
    pad_x, pad_y = 5, 3
    box_w = tw + pad_x * 2 + 3
    box_h = th + baseline + pad_y * 2
    x1 = max(2, min(int(x), w - box_w - 2))
    y1 = max(2, min(int(y), h - box_h - 2))
    x2 = min(w - 1, x1 + box_w)
    y2 = min(h - 1, y1 + box_h)
    if x2 <= x1 or y2 <= y1:
        return

    roi = frame[y1:y2, x1:x2]
    bg = np.full_like(roi, _HUD_BG_BGR)
    cv2.addWeighted(bg, alpha, roi, 1.0 - alpha, 0.0, dst=roi)
    cv2.rectangle(frame, (x1, y1), (min(x1 + 2, x2), y2 - 1), accent_color, -1)
    cv2.putText(
        frame,
        text,
        (x1 + pad_x + 2, y1 + pad_y + th),
        FONT,
        scale,
        text_color,
        1,
        cv2.LINE_AA,
    )


def draw_target_depth_badge(
    frame: np.ndarray,
    target,
    roles: Optional[Mapping[int, int]] = None,
    *,
    depth_unverified: bool = False,
) -> None:
    """在目标框下沿绘制单个目标的深度 Z 与三维距离 D 标签。"""
    h, w = frame.shape[:2]
    tid = int(target.track_id)
    role_map = roles or {}
    display_id = int(role_map.get(tid, tid))
    color = id_color(display_id)
    valid = bool(getattr(target, "depth_valid", False))
    depth_mm = getattr(target, "depth_mm", None)
    distance_mm = getattr(target, "distance_mm", None)
    text = format_depth_distance(depth_mm, distance_mm, valid, unverified=depth_unverified)

    x1 = max(0, min(int(round(target.x1)), w - 1))
    y2 = max(0, min(int(round(target.y2)), h - 1))
    (_, th), baseline = cv2.getTextSize(text, FONT, 0.44, 1)
    pill_h = th + baseline + 6
    # 优先贴框下缘，贴近画面底边时折回框内下沿
    pill_y = y2 + 2 if (y2 + pill_h + 2) < h else max(2, y2 - pill_h - 2)
    _draw_pill(
        frame,
        text,
        x1,
        pill_y,
        accent_color=color,
        text_color=_CYAN_BGR if valid else _TEXT_MUTED_BGR,
        scale=0.44,
    )


def draw_target_telemetry_hud(
    frame: np.ndarray,
    measurements: Sequence,
    roles: Optional[Mapping[int, int]] = None,
    *,
    depth_unverified: bool = False,
    max_rows: int = 4,
) -> None:
    """在画面左上角绘制非重叠的目标深度/距离摘要表（按距离由近到远排序）。"""
    valid_items = [m for m in measurements if getattr(m, "depth_ok", False)]
    if not valid_items:
        return
    role_map = roles or {}
    # 优先展示真实目标，再按 3D 距离由近到远排序
    valid_items.sort(
        key=lambda m: (
            1 if int(m.track_id) in role_map else 0,
            float(getattr(m, "distance_mm", 0.0) or m.depth_mm),
        )
    )
    rows = valid_items[:max(1, int(max_rows))]
    header = "TARGETS (Z=depth, D=3D dist)" + (" [uncal]" if depth_unverified else "")
    lines = [header]
    row_colors = [_TEXT_BGR]
    for m in rows:
        tid = int(m.track_id)
        display_id = int(role_map.get(tid, tid))
        tag = f"M{display_id}" if tid in role_map else f"ID{display_id}"
        z_m = float(m.depth_mm) / 1000.0
        d_mm = float(getattr(m, "distance_mm", 0.0) or m.depth_mm)
        d_m = d_mm / 1000.0
        x_m = float(m.cam_x) / 1000.0
        y_m = float(m.cam_y) / 1000.0
        lines.append(f"{tag:>4s}  Z:{z_m:4.2f}m  D:{d_m:4.2f}m  ({x_m:+.2f},{y_m:+.2f})m")
        row_colors.append(id_color(display_id))

    scale = 0.42
    line_h = 17
    max_w = max(cv2.getTextSize(line, FONT, scale, 1)[0][0] for line in lines)
    pad = 6
    x1, y1 = 8, 8
    x2 = min(frame.shape[1] - 4, x1 + max_w + pad * 2)
    y2 = min(frame.shape[0] - 4, y1 + line_h * len(lines) + pad * 2 - 3)
    roi = frame[y1:y2, x1:x2]
    bg = np.full_like(roi, _HUD_BG_BGR)
    cv2.addWeighted(bg, 0.72, roi, 0.28, 0.0, dst=roi)
    cv2.rectangle(frame, (x1, y1), (x2, y2), _DIVIDER_BGR, 1)

    for idx, (line, color) in enumerate(zip(lines, row_colors)):
        ty = y1 + pad + 11 + idx * line_h
        cv2.putText(frame, line, (x1 + pad, ty), FONT, scale, color, 1, cv2.LINE_AA)


def render_depth_panel(
    depth_frame: DepthFrame,
    tracked: Sequence,
    roles: Optional[Mapping[int, int]] = None,
    *,
    max_depth_m: float = 4.0,
    track_ms: Optional[float] = None,
    total_ms: Optional[float] = None,
    depth_unverified: bool = False,
    show_colorbar: bool = True,
) -> np.ndarray:
    """渲染稠密深度伪彩面板：叠加追踪框/深度距离、顶部并行耗时栏与底部色阶标尺。"""
    depth_m = depth_frame.depth_map_m()
    panel = colorize_depth_map(depth_m, depth_frame.valid, max_depth_m=max_depth_m)
    h, w = panel.shape[:2]
    role_map = roles or {}

    # 1. 在深度图上投影全部追踪目标框与中心点，便于核对目标与深度图空间对齐
    for target in tracked:
        tid = int(target.track_id)
        is_mirror = tid in role_map
        display_id = int(role_map.get(tid, tid))
        color = id_color(display_id)
        x1 = max(0, min(int(round(target.x1)), w - 1))
        y1 = max(0, min(int(round(target.y1)), h - 1))
        x2 = max(0, min(int(round(target.x2)), w - 1))
        y2 = max(0, min(int(round(target.y2)), h - 1))
        thickness = 1 if is_mirror else 2
        cv2.rectangle(panel, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
        cx, cy = center(target)
        cx = max(0, min(cx, w - 1))
        cy = max(0, min(cy, h - 1))
        cv2.drawMarker(panel, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 8, 1, cv2.LINE_AA)

        valid = bool(getattr(target, "depth_valid", False))
        depth_mm = getattr(target, "depth_mm", None)
        distance_mm = getattr(target, "distance_mm", None)
        id_prefix = f"M{display_id}" if is_mirror else f"ID{display_id}"
        label = f"{id_prefix} {format_depth_distance(depth_mm, distance_mm, valid, unverified=depth_unverified)}"
        (_, th), baseline = cv2.getTextSize(label, FONT, 0.42, 1)
        pill_h = th + baseline + 6
        pill_y = max(28, y1 - pill_h - 2) if y1 > (28 + pill_h + 2) else min(h - 32 - pill_h, y2 + 2)
        _draw_pill(
            panel,
            label,
            x1,
            pill_y,
            accent_color=color,
            text_color=_TEXT_BGR if valid else _TEXT_MUTED_BGR,
            scale=0.42,
            alpha=0.78,
        )

    # 2. 顶部半透明信息条（后端名称、有效率与并行耗时对比）
    header_h = 26
    roi_top = panel[:header_h, :]
    cv2.addWeighted(np.full_like(roi_top, _HUD_BG_BGR), 0.78, roi_top, 0.22, 0.0, dst=roi_top)
    cv2.line(panel, (0, header_h - 1), (w - 1, header_h - 1), _DIVIDER_BGR, 1)

    backend_name = "LiteAnyStereo V2-M" if depth_frame.backend == "liteanystereo" else "StereoSGBM"
    valid_pct = float(depth_frame.valid.mean()) * 100.0
    parts = [f"DEPTH [{backend_name}]", f"valid:{valid_pct:4.1f}%", f"d:{depth_frame.total_ms:4.1f}ms"]
    if track_ms is not None and track_ms > 0:
        parts.append(f"trk:{track_ms:4.1f}ms")
    if total_ms is not None and total_ms > 0:
        parts.append(f"tot:{total_ms:4.1f}ms")
    cv2.putText(panel, "  ".join(parts), (8, 17), FONT, 0.42, _TEXT_BGR, 1, cv2.LINE_AA)

    # 3. 底部深度色阶标尺（0.0m -> max_depth_m）
    if show_colorbar and h >= 64 and w >= 160:
        footer_h = 32
        roi_bot = panel[h - footer_h :, :]
        cv2.addWeighted(np.full_like(roi_bot, _HUD_BG_BGR), 0.82, roi_bot, 0.18, 0.0, dst=roi_bot)
        cv2.line(panel, (0, h - footer_h), (w - 1, h - footer_h), _DIVIDER_BGR, 1)

        bar_x1 = 14
        bar_x2 = w - 14
        bar_y1 = h - 13
        bar_y2 = h - 5
        if bar_x2 - bar_x1 >= 80:
            strip = _colorbar_strip(bar_x2 - bar_x1)
            panel[bar_y1:bar_y2, bar_x1:bar_x2] = strip
            cv2.rectangle(panel, (bar_x1, bar_y1), (bar_x2, bar_y2), _DIVIDER_BGR, 1)
            label_y = h - 17
            cv2.putText(panel, "0.0m (near)", (bar_x1, label_y), FONT, 0.36, _TEXT_BGR, 1, cv2.LINE_AA)
            mid_x = (bar_x1 + bar_x2) // 2
            cv2.line(panel, (mid_x, bar_y1), (mid_x, bar_y2), _TEXT_BGR, 1)
            mid_label = f"{float(max_depth_m) * 0.5:.1f}m"
            mw = cv2.getTextSize(mid_label, FONT, 0.36, 1)[0][0]
            cv2.putText(panel, mid_label, (mid_x - mw // 2, label_y), FONT, 0.36, _TEXT_MUTED_BGR, 1, cv2.LINE_AA)
            far_label = f"{float(max_depth_m):.1f}m (far)"
            fw = cv2.getTextSize(far_label, FONT, 0.36, 1)[0][0]
            cv2.putText(panel, far_label, (bar_x2 - fw, label_y), FONT, 0.36, _TEXT_BGR, 1, cv2.LINE_AA)
    return panel


def compose_tracking_and_depth(
    tracking_frame: np.ndarray,
    depth_frame: Optional[DepthFrame],
    tracked: Sequence,
    roles: Optional[Mapping[int, int]] = None,
    *,
    side_by_side: bool = True,
    max_depth_m: float = 4.0,
    track_ms: Optional[float] = None,
    total_ms: Optional[float] = None,
    depth_unverified: bool = False,
    show_colorbar: bool = True,
    draw_badges_on_left: bool = True,
) -> np.ndarray:
    """合成最终输出可视化画面：左屏追踪+目标深度距离标注，右屏稠密深度伪彩+目标投影。"""
    left_panel = tracking_frame
    if draw_badges_on_left and depth_frame is not None:
        for target in tracked:
            draw_target_depth_badge(
                left_panel, target, roles, depth_unverified=depth_unverified
            )

    if not side_by_side or depth_frame is None:
        return left_panel

    right_panel = render_depth_panel(
        depth_frame,
        tracked,
        roles,
        max_depth_m=max_depth_m,
        track_ms=track_ms,
        total_ms=total_ms,
        depth_unverified=depth_unverified,
        show_colorbar=show_colorbar,
    )
    if right_panel.shape[:2] != left_panel.shape[:2]:
        right_panel = cv2.resize(
            right_panel,
            (left_panel.shape[1], left_panel.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
    combined = np.hstack((left_panel, right_panel))
    cv2.line(combined, (left_panel.shape[1], 0), (left_panel.shape[1], left_panel.shape[0] - 1), _DIVIDER_BGR, 2)
    return combined
