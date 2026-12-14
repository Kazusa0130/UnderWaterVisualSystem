# -*- coding: utf-8 -*-
"""双目深度并行模块：封装拷贝自 obstacle_avoidance 的 LiteAnyStereo V2-M 深度估计，
与目标检测/追踪流水线同帧并行执行，并在追踪结束后估计各目标的深度 Z 与三维欧氏距离 D。

设计要点
--------
1. **深度主体（拷贝自 obstacle_avoidance/src/depth/）**：
   - `LiteAnyStereoDepthModule` 直接调用 `depth.StereoDepthEstimator`、`depth.LiteAnyStereoMatcher`
     与 `depth.build_stereo_geometry`；
   - 支持 `raw_affine`（`stereo_new` 默认，保持左目原图 1:1 像素对齐、右目亚像素仿射行对齐）、
     `rectified`（`following_data1` 已矫正输入）、`npu_rect` / `npu_rect_dyshift` /
     `itr_rect` / `itr_rect_dyshift` / `raw` 等多种标定剖面；
2. **与追踪同帧并行**：
   - `ParallelDepthRunner` 在独立工作线程（GPU 模式下绑定独立 `torch.cuda.Stream`）中执行
     `perceive(left, right)`；
   - 主线程同步执行检测 → 倒影守卫 → 追踪（HybridSORT）→ 运动倒影识别，随后在末端
     `future.result()` 汇合并查询每个最终追踪目标的深度 Z 与三维欧氏距离 D。
3. **目标深度与三维距离估计**：
   - `estimate_box_depth_and_distance()` 优先对目标框中心核心区（默认 60%）取有效深度中位数
     以降低水体背景污染，核心区有效像素不足时自动回退整框；
   - 按针孔模型反投影目标中心得到相机系 `(cam_x_mm, cam_y_mm, depth_mm)`，并计算三维欧氏距离
     `distance_mm = sqrt(X^2 + Y^2 + Z^2)` 与近端深度 `depth_near_mm`（15 分位）。

自检 CLI：
    python src/depth_module.py --probe --backend liteanystereo --profile raw_affine --frames 15
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import cv2
import numpy as np
import yaml

import config as cfg

ITR_YAML = str(Path(cfg.BASE_DIR) / "config/stereo_camera_itr/camera_parameters.yaml")
SIZE = (cfg.WIDTH, cfg.HEIGHT)
MIN_DISP = 0.5

PROFILES = {
    "raw_affine": {"calib": "npu", "rectify": False, "dy": 0, "affine": True},
    "rectified": {"calib": "npu", "rectify": False, "dy": 0, "rectified_input": True},
    "raw": {"calib": None, "rectify": False, "dy": 0},
    "npu_rect": {"calib": "npu", "rectify": True, "dy": 0},
    "npu_rect_dyshift": {"calib": "npu", "rectify": True, "dy": "cfg"},
    "itr_rect": {"calib": "itr", "rectify": True, "dy": 0},
    "itr_rect_dyshift": {"calib": "itr", "rectify": True, "dy": "cfg"},
}

BACKENDS = ("liteanystereo",)


@dataclass
class DepthFrame:
    """一帧的稠密深度结果（左目坐标系）。"""

    disparity: np.ndarray               # float32, 像素（左目为参考）
    valid: np.ndarray                   # bool，有效像素掩码
    fx: float
    fy: float
    cx: float
    cy: float
    baseline_m: float
    profile: str
    verified: bool = False
    rectify_ms: float = 0.0
    sgbm_ms: float = 0.0                # 兼容字段：推理耗时（ms）
    meta: dict = field(default_factory=dict)
    depth_m: Optional[np.ndarray] = None  # float32, 单位 m（无效像素为 NaN）
    backend: str = "liteanystereo"
    infer_ms: float = 0.0

    @property
    def total_ms(self) -> float:
        return self.rectify_ms + (self.infer_ms if self.infer_ms > 0 else self.sgbm_ms)

    def depth_mm(self, disparity_px) -> np.ndarray:
        """z = fx * B / d（mm）；disparity<=0 或无效应由调用方先过滤。"""
        with np.errstate(divide="ignore", invalid="ignore"):
            return (self.fx * self.baseline_m * 1000.0) / np.maximum(disparity_px, 1e-6)

    def depth_map_m(self) -> np.ndarray:
        """返回 HxW float32 深度图（单位 m，无效像素为 NaN）。"""
        if self.depth_m is not None:
            return self.depth_m
        depth = np.full(self.disparity.shape, np.nan, dtype=np.float32)
        if self.valid.any():
            depth_mm = self.depth_mm(self.disparity[self.valid])
            depth[self.valid] = (depth_mm / 1000.0).astype(np.float32)
        self.depth_m = depth
        return depth


def _read_calib_yaml(path: str) -> dict:
    text = Path(path).read_text(encoding="utf-8")
    # itr 标定文件数据行含 tab（yaml 禁止），只做读取侧归一化，不改文件
    return yaml.safe_load(text.replace("\t", " "))


def _resolve_profile(profile: Optional[str], input_mode: Optional[str] = None) -> str:
    raw = (profile or getattr(cfg, "DEPTH_PROFILE", "raw_affine")).strip().lower()
    if profile is None and input_mode == "following_data1" and raw in {"raw_affine", "npu_rect_dyshift"}:
        # following_data1 在 StereoFrameSource 中已完成立体矫正，直接走 rectified 几何
        return "rectified"
    if raw not in PROFILES:
        raise ValueError(f"未知深度剖面 '{raw}'，可选 {sorted(PROFILES)}")
    return raw


def _build_geometry_for_profile(profile: str, size: tuple[int, int]):
    """按剖面构造 obstacle_avoidance 的 StereoGeometry（统一在左目坐标系输出米制深度）。"""
    from depth.geometry import StereoGeometry, build_stereo_geometry

    spec = PROFILES[profile]
    width, height = int(size[0]), int(size[1])
    yaml_path = ITR_YAML if spec.get("calib") == "itr" else cfg.CAMERA_YAML

    if spec.get("affine"):
        data = _read_calib_yaml(yaml_path)
        k1 = np.array(data["Left"]["CameraMatrix"]["data"], dtype=np.float64).reshape(3, 3)
        t = np.array(data["TranslationVector"]["data"], dtype=np.float64).reshape(3, 1)
        baseline_m = abs(float(np.asarray(t).ravel()[0])) / 1000.0
        right_affine = [list(row) for row in getattr(
            cfg, "DEPTH_RIGHT_AFFINE", ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
        )]
        return build_stereo_geometry(
            {
                "mode": "replay_approximate",
                "image_size": [width, height],
                "fx": float(k1[0, 0]),
                "fy": float(k1[1, 1]),
                "cx": float(k1[0, 2]),
                "cy": float(k1[1, 2]),
                "tx_m": -baseline_m,
                "disparity_offset_px": float(getattr(cfg, "DEPTH_DISPARITY_OFFSET_PX", 0.0)),
                "right_affine": right_affine,
                "verified": bool(getattr(cfg, "DEPTH_SCALE_VERIFIED", False)),
            },
            (width, height),
        )

    if spec.get("rectified_input"):
        data = _read_calib_yaml(yaml_path)
        k1 = np.array(data["Left"]["CameraMatrix"]["data"], dtype=np.float64).reshape(3, 3)
        d1 = np.array(data["Left"]["distortion_coefficients"]["data"], dtype=np.float64).reshape(1, 5)
        k2 = np.array(data["Right"]["CameraMatrix"]["data"], dtype=np.float64).reshape(3, 3)
        d2 = np.array(data["Right"]["distortion_coefficients"]["data"], dtype=np.float64).reshape(1, 5)
        r = np.array(data["RotationMatrix"]["data"], dtype=np.float64).reshape(3, 3)
        t = np.array(data["TranslationVector"]["data"], dtype=np.float64).reshape(3, 1) * 0.001
        _, _, p1, p2, _, _, _ = cv2.stereoRectify(
            k1, d1, k2, d2, (width, height), r, t, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0
        )
        tx_m = float(p2[0, 3] / p2[0, 0]) if abs(p2[0, 0]) > 1e-6 else -abs(float(t.ravel()[0]))
        return build_stereo_geometry(
            {
                "mode": "rectified",
                "image_size": [width, height],
                "fx": float(p1[0, 0]),
                "fy": float(p1[1, 1]),
                "cx": float(p1[0, 2]),
                "cy": float(p1[1, 2]),
                "tx_m": tx_m,
                "disparity_offset_px": float(p1[0, 2] - p2[0, 2]),
                "verified": bool(getattr(cfg, "DEPTH_SCALE_VERIFIED", False)),
            },
            (width, height),
        )

    if spec["rectify"]:
        calib_rel = Path(yaml_path)
        geom = build_stereo_geometry(
            {
                "mode": "calibration",
                "path": str(calib_rel),
                "image_size": [width, height],
                "rotation_convention": "opencv",
                "translation_unit": "mm",
                "verified": bool(getattr(cfg, "DEPTH_SCALE_VERIFIED", False)),
            },
            (width, height),
            base_dir=Path("."),
        )
        dy = int(cfg.DEPTH_RIGHT_DY_PX) if spec["dy"] == "cfg" else int(spec["dy"])
        if dy != 0 and geom.right_maps is not None:
            # 将垂直平移合并到右目 remap 映射中（避免 np.roll 环回伪影）
            rmap_x, rmap_y = geom.right_maps
            shifted_x = np.full_like(rmap_x, -1.0)
            shifted_y = np.full_like(rmap_y, -1.0)
            if dy > 0:
                shifted_x[dy:, :] = rmap_x[:-dy, :]
                shifted_y[dy:, :] = rmap_y[:-dy, :]
            else:
                shift = -dy
                shifted_x[:-shift, :] = rmap_x[shift:, :]
                shifted_y[:-shift, :] = rmap_y[shift:, :]
            geom = StereoGeometry(
                image_size=geom.image_size,
                fx=geom.fx,
                cx=geom.cx,
                tx_m=geom.tx_m,
                disparity_offset_px=geom.disparity_offset_px,
                description=f"{geom.description}+dy{dy}",
                verified=geom.verified,
                swap_views=geom.swap_views,
                left_maps=geom.left_maps,
                right_maps=(shifted_x, shifted_y),
                fy=geom.fy,
                cy=geom.cy,
            )
        return geom

    # raw：不矫正，直接采用左目内参与基线
    data = _read_calib_yaml(cfg.CAMERA_YAML)
    k1 = np.array(data["Left"]["CameraMatrix"]["data"], dtype=np.float64).reshape(3, 3)
    t = np.array(data["TranslationVector"]["data"], dtype=np.float64).reshape(3, 1)
    baseline_m = abs(float(np.asarray(t).ravel()[0])) / 1000.0
    return build_stereo_geometry(
        {
            "mode": "rectified",
            "image_size": [width, height],
            "fx": float(k1[0, 0]),
            "fy": float(k1[1, 1]),
            "cx": float(k1[0, 2]),
            "cy": float(k1[1, 2]),
            "tx_m": -baseline_m,
            "disparity_offset_px": 0.0,
            "verified": bool(getattr(cfg, "DEPTH_SCALE_VERIFIED", False)),
        },
        (width, height),
    )


def estimate_box_depth_and_distance(
    frame: DepthFrame,
    box: Sequence[float],
    *,
    center_xy: Optional[tuple[float, float]] = None,
    core_frac: Optional[float] = None,
) -> dict[str, Any]:
    """基于稠密深度图估计单个目标框的深度 Z 与三维欧氏距离 D。

    优先在目标框中心核心区（默认 60% 宽高）统计有效深度中位数以抑制背景水体干扰；
    若核心区有效像素不足则自动回退到整框。返回毫米与米双单位字段。
    """
    empty = {
        "depth_mm": None,
        "depth_m": None,
        "depth_near_mm": None,
        "depth_near_m": None,
        "cam_x_mm": None,
        "cam_y_mm": None,
        "distance_mm": None,
        "distance_m": None,
        "valid": False,
        "conf": 0.0,
        "ratio": 0.0,
        "npx": 0,
        "used_core": False,
    }
    x1, y1, x2, y2 = (int(round(v)) for v in box[:4])
    depth_map_m = frame.depth_map_m()
    h, w = depth_map_m.shape[:2]
    x1, x2 = max(0, min(x1, w - 1)), max(1, min(x2, w))
    y1, y2 = max(0, min(y1, h - 1)), max(1, min(y2, h))
    bw, bh = x2 - x1, y2 - y1
    if bw < 8 or bh < 8:
        return empty

    valid_map = frame.valid & np.isfinite(depth_map_m) & (depth_map_m > 0.0)
    full_valid = valid_map[y1:y2, x1:x2]
    full_npx = int(full_valid.sum())
    full_ratio = float(full_npx) / float(full_valid.size) if full_valid.size else 0.0

    min_px = int(getattr(cfg, "DEPTH_MIN_VALID_PIXELS", 20))
    min_ratio = float(getattr(cfg, "DEPTH_MIN_VALID_RATIO", 0.25))
    frac = float(getattr(cfg, "DEPTH_BOX_CORE_FRAC", 0.60)) if core_frac is None else float(core_frac)
    frac = min(max(frac, 0.2), 1.0)

    sample_depths = None
    used_core = False
    sample_ratio = full_ratio
    sample_npx = full_npx

    if frac < 0.99 and bw >= 14 and bh >= 14:
        margin_x = int(round(bw * (1.0 - frac) * 0.5))
        margin_y = int(round(bh * (1.0 - frac) * 0.5))
        cx1, cx2 = x1 + margin_x, x2 - margin_x
        cy1, cy2 = y1 + margin_y, y2 - margin_y
        if cx2 - cx1 >= 4 and cy2 - cy1 >= 4:
            core_valid = valid_map[cy1:cy2, cx1:cx2]
            core_npx = int(core_valid.sum())
            core_ratio = float(core_npx) / float(core_valid.size) if core_valid.size else 0.0
            core_min_px = max(8, int(round(min_px * frac * frac)))
            if core_npx >= core_min_px and core_ratio >= min_ratio:
                sample_depths = depth_map_m[cy1:cy2, cx1:cx2][core_valid]
                used_core = True
                sample_ratio = core_ratio
                sample_npx = core_npx

    if sample_depths is None:
        if full_npx < min_px or full_ratio < min_ratio:
            return {
                **empty,
                "conf": round(full_ratio, 3),
                "ratio": round(full_ratio, 3),
                "npx": full_npx,
            }
        sample_depths = depth_map_m[y1:y2, x1:x2][full_valid]

    if sample_depths.size == 0:
        return empty

    near_m, med_m = (float(v) for v in np.percentile(sample_depths, (15.0, 50.0)))
    z_mm = med_m * 1000.0
    near_mm = near_m * 1000.0
    max_mm = float(getattr(cfg, "DEPTH_MAX_MM", cfg.MAX_DEPTH))
    ok = math.isfinite(z_mm) and (200.0 < z_mm < max_mm)
    if not ok:
        return {
            **empty,
            "conf": round(sample_ratio, 3),
            "ratio": round(sample_ratio, 3),
            "npx": sample_npx,
            "used_core": used_core,
        }

    if center_xy is None:
        u = 0.5 * (x1 + x2)
        v = 0.5 * (y1 + y2)
    else:
        u, v = float(center_xy[0]), float(center_xy[1])

    cam_x_mm = (u - frame.cx) * z_mm / max(frame.fx, 1e-6)
    cam_y_mm = (v - frame.cy) * z_mm / max(frame.fy, 1e-6)
    dist_mm = math.sqrt(cam_x_mm * cam_x_mm + cam_y_mm * cam_y_mm + z_mm * z_mm)
    return {
        "depth_mm": round(z_mm, 1),
        "depth_m": round(z_mm / 1000.0, 3),
        "depth_near_mm": round(near_mm, 1),
        "depth_near_m": round(near_mm / 1000.0, 3),
        "cam_x_mm": round(cam_x_mm, 1),
        "cam_y_mm": round(cam_y_mm, 1),
        "distance_mm": round(dist_mm, 1),
        "distance_m": round(dist_mm / 1000.0, 3),
        "valid": True,
        "conf": round(sample_ratio, 3),
        "ratio": round(sample_ratio, 3),
        "npx": sample_npx,
        "used_core": used_core,
    }


class LiteAnyStereoDepthModule:
    """基于拷贝自 obstacle_avoidance/src/depth/ 的 LiteAnyStereo V2-M 深度估计模块。"""

    backend = "liteanystereo"

    def __init__(
        self,
        profile: Optional[str] = None,
        size: tuple[int, int] = SIZE,
        *,
        input_mode: Optional[str] = None,
        matcher: Any | None = None,
        device: Optional[str] = None,
        precision: Optional[str] = None,
        max_disp: Optional[int] = None,
        shift_px: Optional[int] = None,
    ) -> None:
        from depth import LiteAnyStereoMatcher, StereoDepthEstimator

        self.profile = _resolve_profile(profile, input_mode=input_mode)
        self.size = (int(size[0]), int(size[1]))
        self.geometry = _build_geometry_for_profile(self.profile, self.size)
        self.fx = float(self.geometry.fx)
        self.fy = float(self.geometry.fy)
        self.cx = float(self.geometry.cx)
        self.cy = float(self.geometry.cy)
        self.baseline_m = abs(float(self.geometry.tx_m))
        self._dy = int(cfg.DEPTH_RIGHT_DY_PX) if PROFILES[self.profile]["dy"] == "cfg" else int(PROFILES[self.profile]["dy"])
        self._lock = threading.Lock()

        if matcher is None:
            resolved_device = device or str(getattr(cfg, "LITEANYSTEREO_DEVICE", "auto"))
            resolved_precision = precision or str(getattr(cfg, "LITEANYSTEREO_PRECISION", "fp16"))
            matcher = LiteAnyStereoMatcher(
                version=str(getattr(cfg, "LITEANYSTEREO_VERSION", "las2")),
                model_size=str(getattr(cfg, "LITEANYSTEREO_MODEL_SIZE", "m")),
                max_disp=int(max_disp if max_disp is not None else getattr(cfg, "LITEANYSTEREO_MAX_DISP", 192)),
                shift_px=int(shift_px if shift_px is not None else getattr(cfg, "LITEANYSTEREO_SHIFT_PX", 24)),
                device=resolved_device,
                precision=resolved_precision,
                hf_endpoint=getattr(cfg, "HF_ENDPOINT", None),
                checkpoint_path=(
                    cfg.resolve_project_path(cfg.LITEANYSTEREO_CHECKPOINT_PATH)
                    if getattr(cfg, "LITEANYSTEREO_CHECKPOINT_PATH", None) is not None
                    else None
                ),
            )
        self.matcher = matcher
        self.device = str(getattr(self.matcher, "device", "cpu"))
        self.estimator = StereoDepthEstimator(self.geometry, self.matcher)

    def perceive(self, left_bgr: np.ndarray, right_bgr: np.ndarray) -> DepthFrame:
        width, height = self.size
        if left_bgr.shape[:2] != (height, width):
            left_bgr = cv2.resize(left_bgr, (width, height), interpolation=cv2.INTER_AREA)
        if right_bgr.shape[:2] != (height, width):
            right_bgr = cv2.resize(right_bgr, (width, height), interpolation=cv2.INTER_AREA)

        with self._lock:
            t0 = time.perf_counter()
            rect_left, rect_right = self.estimator.rectify_pair(left_bgr, right_bgr)
            rect_ms = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            stereo_depth = self.estimator.estimate_rectified(rect_left, rect_right)
            infer_ms = (time.perf_counter() - t1) * 1000.0

        return DepthFrame(
            disparity=stereo_depth.disparity_px,
            valid=stereo_depth.valid_mask,
            fx=self.fx,
            fy=self.fy,
            cx=self.cx,
            cy=self.cy,
            baseline_m=self.baseline_m,
            profile=self.profile,
            verified=bool(getattr(cfg, "DEPTH_SCALE_VERIFIED", False)),
            rectify_ms=rect_ms,
            sgbm_ms=infer_ms,
            depth_m=stereo_depth.depth_m,
            backend=self.backend,
            infer_ms=infer_ms,
            meta={
                "backend": self.backend,
                "geometry": self.geometry.description,
                "device": self.device,
                "version": getattr(self.matcher, "version", "las2"),
                "model_size": getattr(self.matcher, "model_size", "m"),
                "precision": getattr(self.matcher, "precision", "fp32"),
                "dy_px": self._dy,
            },
        )

    def box_depth(self, frame: DepthFrame, box: Sequence[float]) -> dict[str, Any]:
        return estimate_box_depth_and_distance(frame, box)

    def estimate_target(
        self,
        frame: DepthFrame,
        box: Sequence[float],
        *,
        center_xy: Optional[tuple[float, float]] = None,
    ) -> dict[str, Any]:
        return estimate_box_depth_and_distance(frame, box, center_xy=center_xy)




class ParallelDepthRunner:
    """与目标追踪并行的深度执行器（单工作线程 + GPU 独立 CUDA Stream）。"""

    def __init__(self, module: LiteAnyStereoDepthModule):
        self.module = module
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="depth")
        self._torch = None
        self._stream = None
        device = str(getattr(module, "device", "cpu"))
        if device.startswith("cuda"):
            try:
                import torch

                if torch.cuda.is_available():
                    self._torch = torch
                    self._stream = torch.cuda.Stream(device=device)
                    self._stream.wait_stream(torch.cuda.current_stream(device))
            except Exception:
                self._torch = None
                self._stream = None

    def _run_perceive(self, left_bgr: np.ndarray, right_bgr: np.ndarray) -> DepthFrame:
        if self._torch is not None and self._stream is not None:
            with self._torch.cuda.stream(self._stream):
                result = self.module.perceive(left_bgr, right_bgr)
            self._stream.synchronize()
            return result
        return self.module.perceive(left_bgr, right_bgr)

    def submit(self, left_bgr: np.ndarray, right_bgr: np.ndarray) -> Future:
        # 拷贝视图以隔离后台深度线程与主线程渲染/追踪对缓冲区的并发读写
        return self._pool.submit(self._run_perceive, left_bgr.copy(), right_bgr.copy())

    def close(self) -> None:
        self._pool.shutdown(wait=True, cancel_futures=True)


class SyncDepthRunner:
    """同步执行器：接口与 ParallelDepthRunner 一致，便于管线无分支地调用。"""

    def __init__(self, module: LiteAnyStereoDepthModule):
        self.module = module

    def submit(self, left_bgr: np.ndarray, right_bgr: np.ndarray) -> Future:
        fut: Future = Future()
        try:
            fut.set_result(self.module.perceive(left_bgr, right_bgr))
        except BaseException as exc:  # noqa: BLE001 - 透传给 result()
            fut.set_exception(exc)
        return fut

    def close(self) -> None:
        pass


def build_depth_module(
    *,
    backend: Optional[str] = None,
    profile: Optional[str] = None,
    size: tuple[int, int] = SIZE,
    input_mode: Optional[str] = None,
    matcher: Any | None = None,
):
    """按配置构造深度估计模块（默认 LiteAnyStereo V2-M）。"""
    chosen = (backend or getattr(cfg, "DEPTH_BACKEND", "liteanystereo")).strip().lower()
    if chosen == "liteanystereo":
        return LiteAnyStereoDepthModule(
            profile=profile, size=size, input_mode=input_mode, matcher=matcher
        )
    raise ValueError(f"未知深度后端 '{chosen}'，可选 {BACKENDS}")


def build_depth_runner(
    *,
    backend: Optional[str] = None,
    profile: Optional[str] = None,
    size: tuple[int, int] = SIZE,
    input_mode: Optional[str] = None,
    parallel: Optional[bool] = None,
    matcher: Any | None = None,
):
    """按 config 构造深度执行器（DEPTH_ENABLED=False 时返回 None）。"""
    if not getattr(cfg, "DEPTH_ENABLED", False):
        return None
    module = build_depth_module(
        backend=backend, profile=profile, size=size, input_mode=input_mode, matcher=matcher
    )
    use_parallel = getattr(cfg, "DEPTH_PARALLEL", True) if parallel is None else bool(parallel)
    if use_parallel:
        return ParallelDepthRunner(module)
    return SyncDepthRunner(module)


def attach_depth(detections, frame: DepthFrame, module) -> None:
    """兼容旧接口：把逐框深度写回 track.Detection（字段 depth_mm / depth_valid / depth_conf）。"""
    for d in detections:
        info = module.box_depth(frame, (d.x1, d.y1, d.x2, d.y2))
        d.depth_mm = info["depth_mm"]
        d.depth_valid = info["valid"]
        d.depth_conf = info["conf"]


def attach_target_depth(targets, frame: DepthFrame, module) -> None:
    """追踪后汇合：基于稠密深度图为每个最终识别/追踪目标估计深度 Z 与三维距离 D。"""
    estimator = getattr(module, "estimate_target", None)
    for target in targets:
        box = (target.x1, target.y1, target.x2, target.y2)
        info = estimator(frame, box) if callable(estimator) else estimate_box_depth_and_distance(frame, box)
        target.depth_mm = info["depth_mm"]
        target.depth_valid = bool(info["valid"])
        target.depth_conf = float(info["conf"])
        target.distance_mm = info["distance_mm"]
        target.cam_x_mm = info["cam_x_mm"]
        target.cam_y_mm = info["cam_y_mm"]
        target.depth_near_mm = info["depth_near_mm"]


# ---------------- 自检 CLI ----------------
def _probe(args) -> int:
    module = build_depth_module(backend=args.backend, profile=args.profile)
    cap_l = cv2.VideoCapture(str(Path(cfg.BASE_DIR) / "videos/left.mp4v"))
    cap_r = cv2.VideoCapture(str(Path(cfg.BASE_DIR) / "videos/right.mp4v"))
    if not (cap_l.isOpened() and cap_r.isOpened()):
        print(json.dumps({"status": "failed", "error": "无法打开 videos/left.mp4v 或 right.mp4v"}))
        return 1
    cap_l.set(cv2.CAP_PROP_POS_FRAMES, args.start)
    cap_r.set(cv2.CAP_PROP_POS_FRAMES, args.start)
    rect_ms, infer_ms, ratios, zs = [], [], [], []
    frames = 0
    while frames < args.frames:
        ok_l, left = cap_l.read()
        ok_r, right = cap_r.read()
        if not (ok_l and ok_r):
            break
        df = module.perceive(left, right)
        rect_ms.append(df.rectify_ms)
        infer_ms.append(df.infer_ms if df.infer_ms > 0 else df.sgbm_ms)
        ratios.append(float(df.valid.mean()))
        v = df.valid
        if v.any():
            depth_mm = df.depth_map_m()[v] * 1000.0
            depth_mm = depth_mm[np.isfinite(depth_mm) & (depth_mm > 100) & (depth_mm < 20000)]
            if depth_mm.size:
                zs.append(float(np.median(depth_mm)))
        if frames == 0 and args.out_jpg:
            vis = np.clip(np.nan_to_num(df.disparity, nan=0.0) / 80.0, 0, 1)
            color = cv2.applyColorMap((vis * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
            color[~v] = (0, 0, 0)
            Path(args.out_jpg).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(args.out_jpg, color)
        frames += 1
    cap_l.release()
    cap_r.release()
    if frames == 0:
        print(json.dumps({"status": "failed", "error": "未读到帧"}))
        return 1
    agg = lambda a: {
        "mean": round(float(np.mean(a)), 3),
        "p50": round(float(np.median(a)), 3),
        "p90": round(float(np.percentile(a, 90)), 3),
    }
    out = {
        "status": "ok",
        "backend": module.backend,
        "profile": module.profile,
        "frames": frames,
        "valid_ratio": agg(ratios),
        "rectify_ms": agg(rect_ms),
        "sgbm_ms": agg(infer_ms),
        "infer_ms": agg(infer_ms),
        "total_ms_serial": round(float(np.mean(np.add(rect_ms, infer_ms))), 3),
        "depth_mm_median_full": agg(zs) if zs else None,
        "calibration": {
            "fx": round(module.fx, 3),
            "baseline_m": round(module.baseline_m, 6),
            "dy_px": module._dy,
            "scale_verified": bool(getattr(cfg, "DEPTH_SCALE_VERIFIED", False)),
        },
        "out_jpg": args.out_jpg,
    }
    print(json.dumps(out, ensure_ascii=False))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="双目深度并行模块自检（支持 LiteAnyStereo V2-M 与 SGBM）")
    ap.add_argument("--probe", action="store_true", help="跑 probe 自检")
    ap.add_argument("--backend", type=str, default=cfg.DEPTH_BACKEND, choices=list(BACKENDS))
    ap.add_argument("--profile", type=str, default=cfg.DEPTH_PROFILE, choices=sorted(PROFILES))
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--start", type=int, default=3179)
    ap.add_argument("--out-jpg", type=str, default=None, help="首帧视差伪彩图输出路径")
    args = ap.parse_args()
    if args.probe:
        return _probe(args)
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
