"""Export static 640x480 ONNX models (LiteAnyStereo V2-M + semantic candidates) with ORT consistency check.

Designed for Jetson Orin NX TensorRT FP16/INT8 & NVDLA deployment:
  - LiteAnyStereo V2-M: fuses BGR->RGB, signed-disparity right-view replicate shift, ONNX-native
    correlation volume & 3x3-conv context upsample, and exact StereoDepthProjectorModule (_project).
  - Semantic models (ConvNeXt-Tiny FPN, MobileNetV4-FPN, SCTNet-S): fuse BGR->RGB ImageNet
    normalization (1x1 Conv2d), 12->3 probability aggregation (1x1 Conv2d), and argmax/amax.

Every exported model is validated with ``onnx.checker.check_model`` and numerically verified
against PyTorch using ``onnxruntime`` on a real rectified underwater stereo frame.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import numpy as np
import onnx
import onnxruntime as ort
import torch
import yaml

import config as cfg
from config import PROJECT_ROOT, resolve_project_path
from depth.estimator import PRIMARY_MATCHER_TYPE
from pipeline import StereoVideoPipeline
from segmentation.architectures import UnifiedSegmenter


DEFAULT_SEMANTIC_CHECKPOINTS: dict[str, str] = {
    "convnext_tiny_fpn": "models/convnext_tiny_fpn_best.pt",
    "mobilenetv4_fpn": "dev/combined_seg_benchmark/mobilenetv4_fpn/best.pt",
    "sctnet_s": "dev/combined_seg_benchmark/sctnet_s/best.pt",
}


def _load_sample_rectified_pair(
    replay_cfg_path: Path,
    video_path: Path,
    frame_id: int = 1875,
) -> tuple[StereoVideoPipeline, np.ndarray, np.ndarray]:
    source = StereoVideoPipeline(replay_cfg_path, video_path)
    fid = min(max(0, frame_id), source.total_frames - 1)
    raw_left, raw_right = source.read_stereo(fid)
    estimator = source.get_estimator(PRIMARY_MATCHER_TYPE)
    rect_left, rect_right = estimator.rectify_pair(raw_left, raw_right)
    return source, rect_left, rect_right


def _bgr_hwc_to_nchw_f32(img_bgr: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(img_bgr.transpose(2, 0, 1)[None, ...], dtype=np.float32)


def _create_ort_session(onnx_path: Path) -> ort.InferenceSession:
    providers = ["CPUExecutionProvider"]
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)


def export_semantic_onnx(
    *,
    arch_name: str,
    checkpoint_path: Path,
    output_path: Path,
    sample_bgr: np.ndarray,
    output_mode: str = "runtime3",
    opset: int = 17,
) -> dict:
    """Export one semantic segmentation checkpoint to static 640x480 ONNX and verify vs PyTorch."""
    t0 = perf_counter()
    segmenter = UnifiedSegmenter(checkpoint_path, device="cpu", half=False)
    export_mod = segmenter.build_export_module(output_mode=output_mode).to("cpu").eval()

    h, w = sample_bgr.shape[:2]
    inp_np = _bgr_hwc_to_nchw_f32(sample_bgr)
    inp_t = torch.from_numpy(inp_np)

    if output_mode == "runtime3":
        output_names = ["runtime_labels", "runtime_conf"]
    elif output_mode == "raw":
        output_names = ["raw_labels", "raw_conf"]
    else:
        output_names = ["raw_labels", "raw_conf", "runtime_labels", "runtime_conf"]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        pt_outs = export_mod(inp_t)
        torch.onnx.export(
            export_mod,
            (inp_t,),
            str(output_path),
            export_params=True,
            opset_version=opset,
            do_constant_folding=True,
            input_names=["image_bgr"],
            output_names=output_names,
            dynamo=False,
        )

    # Validate ONNX graph schema
    onnx.checker.check_model(str(output_path))
    model_proto = onnx.load(str(output_path))
    input_shape = [d.dim_value for d in model_proto.graph.input[0].type.tensor_type.shape.dim]
    assert input_shape == [1, 3, h, w], f"Expected static input [1, 3, {h}, {w}], got {input_shape}"

    # Verify numerical consistency via ONNXRuntime
    sess = _create_ort_session(output_path)
    ort_outs = sess.run(output_names, {"image_bgr": inp_np})
    pt_np = [o.detach().cpu().numpy() for o in pt_outs]

    metrics: dict[str, object] = {
        "name": arch_name,
        "architecture": segmenter.architecture,
        "checkpoint": str(checkpoint_path),
        "onnx_path": str(output_path),
        "onnx_size_mb": round(output_path.stat().st_size / (1024**2), 2),
        "input_shape": input_shape,
        "output_mode": output_mode,
        "opset": opset,
        "export_sec": round(perf_counter() - t0, 2),
        "consistency": {},
    }

    for out_name, pt_arr, ort_arr in zip(output_names, pt_np, ort_outs):
        if "labels" in out_name:
            match_rate = float(np.mean(pt_arr == ort_arr))
            mismatches = int(np.count_nonzero(pt_arr != ort_arr))
            metrics["consistency"][out_name] = {
                "dtype": str(ort_arr.dtype),
                "shape": list(ort_arr.shape),
                "exact_match_rate": round(match_rate, 6),
                "mismatch_pixels": mismatches,
            }
        else:
            diff = np.abs(pt_arr.astype(np.float64) - ort_arr.astype(np.float64))
            metrics["consistency"][out_name] = {
                "dtype": str(ort_arr.dtype),
                "shape": list(ort_arr.shape),
                "max_abs_diff": float(f"{diff.max():.3e}"),
                "mean_abs_diff": float(f"{diff.mean():.3e}"),
            }

    # Also verify runtime3 export agrees with UnifiedSegmenter.predict_runtime3()
    if output_mode in {"runtime3", "both"}:
        ref_rt3 = segmenter.predict_runtime3(sample_bgr)
        lbl_idx = output_names.index("runtime_labels")
        conf_idx = output_names.index("runtime_conf")
        rt_match = float(np.mean(ref_rt3.labels == ort_outs[lbl_idx][0]))
        rt_conf_diff = float(np.max(np.abs(ref_rt3.confidence - ort_outs[conf_idx][0])))
        metrics["consistency"]["vs_unified_segmenter_runtime3"] = {
            "label_match_rate": round(rt_match, 6),
            "max_conf_diff": float(f"{rt_conf_diff:.3e}"),
        }

    # Jetson trtexec hint
    if arch_name == "sctnet_s":
        metrics["jetson_trtexec_cmd"] = (
            f"trtexec --onnx={output_path.name} --saveEngine={output_path.stem}_dla_int8.engine "
            f"--fp16 --int8 --useDLACore=0 --allowGPUFallback --memPoolSize=workspace:512M"
        )
    else:
        metrics["jetson_trtexec_cmd"] = (
            f"trtexec --onnx={output_path.name} --saveEngine={output_path.stem}_fp16.engine "
            f"--fp16 --memPoolSize=workspace:1024M"
        )
    return metrics


def export_liteanystereo_onnx(
    *,
    source: StereoVideoPipeline,
    output_path: Path,
    sample_left_bgr: np.ndarray,
    sample_right_bgr: np.ndarray,
    include_depth_projection: bool = True,
    opset: int = 17,
) -> dict:
    """Export static 640x480 LiteAnyStereo V2-M (+ fused _project) to ONNX and verify vs PyTorch."""
    t0 = perf_counter()
    estimator = source.get_estimator(PRIMARY_MATCHER_TYPE)
    matcher = estimator.matcher

    # Move model copy/reference onto CPU fp32 for clean deterministic ONNX tracing
    orig_device = str(matcher.device)
    matcher._model.to("cpu").eval()
    projector = estimator.build_projector_module(device="cpu") if include_depth_projection else None
    export_mod = matcher.build_export_module(projector_module=projector).to("cpu").eval()

    h, w = sample_left_bgr.shape[:2]
    left_np = _bgr_hwc_to_nchw_f32(sample_left_bgr)
    right_np = _bgr_hwc_to_nchw_f32(sample_right_bgr)
    left_t = torch.from_numpy(left_np)
    right_t = torch.from_numpy(right_np)

    output_names = (
        ["disparity_px", "depth_m", "valid_mask"]
        if include_depth_projection
        else ["disparity_px"]
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with torch.inference_mode():
            pt_outs = export_mod(left_t, right_t)
            if not isinstance(pt_outs, tuple):
                pt_outs = (pt_outs,)
            torch.onnx.export(
                export_mod,
                (left_t, right_t),
                str(output_path),
                export_params=True,
                opset_version=opset,
                do_constant_folding=True,
                input_names=["left_bgr", "right_bgr"],
                output_names=output_names,
                dynamo=False,
            )
    finally:
        # Restore matcher model back to its original device
        matcher._model.to(orig_device).eval()

    onnx.checker.check_model(str(output_path))
    model_proto = onnx.load(str(output_path))
    in_shapes = [
        [d.dim_value for d in inp.type.tensor_type.shape.dim]
        for inp in model_proto.graph.input
    ]
    assert in_shapes == [[1, 3, h, w], [1, 3, h, w]], f"Unexpected ONNX inputs: {in_shapes}"

    sess = _create_ort_session(output_path)
    ort_outs = sess.run(output_names, {"left_bgr": left_np, "right_bgr": right_np})
    pt_np = [o.detach().cpu().numpy() for o in pt_outs]

    # Compare against original live StereoDepthEstimator.estimate_rectified() (GPU fp16/fp32)
    live_depth = estimator.estimate_rectified(sample_left_bgr, sample_right_bgr)

    consistency: dict[str, object] = {}
    if include_depth_projection:
        pt_disp, pt_depth, pt_valid = pt_np[0][0, 0], pt_np[1][0, 0], pt_np[2][0, 0].astype(bool)
        ort_disp, ort_depth, ort_valid = ort_outs[0][0, 0], ort_outs[1][0, 0], ort_outs[2][0, 0].astype(bool)
        both_valid = pt_valid & ort_valid
        disp_diff = np.abs(pt_disp[both_valid] - ort_disp[both_valid])
        depth_diff = np.abs(pt_depth[both_valid] - ort_depth[both_valid])

        # Also check ONNX FP32 vs live GPU FP16 runtime estimator
        both_live = ort_valid & live_depth.valid_mask
        live_depth_diff = np.abs(ort_depth[both_live] - live_depth.depth_m[both_live])

        consistency["export_pt_fp32_vs_ort"] = {
            "valid_mask_exact_match": round(float(np.mean(pt_valid == ort_valid)), 6),
            "valid_pixels": int(np.count_nonzero(both_valid)),
            "disparity_max_abs_diff_px": float(f"{disp_diff.max():.3e}") if disp_diff.size else 0.0,
            "disparity_mean_abs_diff_px": float(f"{disp_diff.mean():.3e}") if disp_diff.size else 0.0,
            "depth_max_abs_diff_m": float(f"{depth_diff.max():.3e}") if depth_diff.size else 0.0,
            "depth_mean_abs_diff_m": float(f"{depth_diff.mean():.3e}") if depth_diff.size else 0.0,
        }
        consistency["ort_fp32_vs_live_gpu_estimator"] = {
            "valid_mask_match": round(float(np.mean(ort_valid == live_depth.valid_mask)), 6),
            "depth_median_abs_diff_m": float(f"{np.median(live_depth_diff):.3e}") if live_depth_diff.size else 0.0,
            "depth_mean_abs_diff_m": float(f"{live_depth_diff.mean():.3e}") if live_depth_diff.size else 0.0,
        }
    else:
        diff = np.abs(pt_np[0] - ort_outs[0])
        consistency["disparity_px"] = {
            "max_abs_diff_px": float(f"{diff.max():.3e}"),
            "mean_abs_diff_px": float(f"{diff.mean():.3e}"),
        }

    return {
        "name": "liteanystereo_v2_m",
        "onnx_path": str(output_path),
        "onnx_size_mb": round(output_path.stat().st_size / (1024**2), 2),
        "input_shapes": in_shapes,
        "output_names": output_names,
        "include_depth_projection": include_depth_projection,
        "shift_px": int(matcher.shift_px),
        "max_disp": int(matcher.max_disp),
        "opset": opset,
        "export_sec": round(perf_counter() - t0, 2),
        "consistency": consistency,
        "jetson_trtexec_cmd": (
            f"trtexec --onnx={output_path.name} --saveEngine={output_path.stem}_fp16.engine "
            f"--fp16 --memPoolSize=workspace:1024M"
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export static 640x480 ONNX models for LiteAnyStereo V2-M and semantic architectures."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=resolve_project_path("dev/onnx_export"),
        help="Output directory for exported ONNX files and summary JSON.",
    )
    parser.add_argument(
        "--models",
        type=str,
        default="liteanystereo_v2_m,convnext_tiny_fpn,mobilenetv4_fpn,sctnet_s",
        help="Comma-separated models to export.",
    )
    parser.add_argument(
        "--semantic-mode",
        choices=("runtime3", "raw", "both"),
        default="runtime3",
        help="Semantic exit head mode fused into ONNX (default: runtime3 = 12->3 + argmax/amax).",
    )
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--sample-frame", type=int, default=1875)
    parser.add_argument("--replay-config", type=Path, default=resolve_project_path(cfg.REPLAY_CONFIG_PATH))
    parser.add_argument("--video", type=Path, default=resolve_project_path(cfg.VIDEO_PATH))
    parser.add_argument("--no-depth-project", action="store_true", help="Export raw disparity without fused _project.")
    args = parser.parse_args(argv)

    if cfg.HF_ENDPOINT:
        os.environ.setdefault("HF_ENDPOINT", cfg.HF_ENDPOINT)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    out_dir = args.output_dir if args.output_dir.is_absolute() else resolve_project_path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = [m.strip() for m in args.models.split(",") if m.strip()]

    source, rect_left, rect_right = _load_sample_rectified_pair(
        args.replay_config, args.video, frame_id=args.sample_frame
    )
    results: list[dict] = []
    try:
        for name in targets:
            print(f"[export] Exporting static 640x480 ONNX: {name} ...", flush=True)
            if name == "liteanystereo_v2_m":
                suffix = "_depth" if not args.no_depth_project else "_disp"
                onnx_path = out_dir / f"liteanystereo_v2_m_640x480{suffix}.onnx"
                res = export_liteanystereo_onnx(
                    source=source,
                    output_path=onnx_path,
                    sample_left_bgr=rect_left,
                    sample_right_bgr=rect_right,
                    include_depth_projection=not args.no_depth_project,
                    opset=args.opset,
                )
            elif name in DEFAULT_SEMANTIC_CHECKPOINTS:
                ckpt = resolve_project_path(DEFAULT_SEMANTIC_CHECKPOINTS[name])
                if not ckpt.is_file():
                    raise FileNotFoundError(f"Checkpoint for {name} not found: {ckpt}")
                onnx_path = out_dir / f"{name}_640x480_{args.semantic_mode}.onnx"
                res = export_semantic_onnx(
                    arch_name=name,
                    checkpoint_path=ckpt,
                    output_path=onnx_path,
                    sample_bgr=rect_left,
                    output_mode=args.semantic_mode,
                    opset=args.opset,
                )
            else:
                raise ValueError(
                    f"Unknown model {name!r}; expected liteanystereo_v2_m or one of {tuple(DEFAULT_SEMANTIC_CHECKPOINTS)}"
                )
            results.append(res)
            print(
                f"  [OK] {Path(res['onnx_path']).name} ({res['onnx_size_mb']} MB, {res['export_sec']}s) "
                f"consistency={json.dumps(res['consistency'], ensure_ascii=False)}",
                flush=True,
            )
    finally:
        source.close()

    summary_path = out_dir / "export_summary.json"
    summary_payload = {
        "project_root": str(PROJECT_ROOT),
        "sample_frame": args.sample_frame,
        "opset": args.opset,
        "semantic_mode": args.semantic_mode,
        "models": results,
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved export summary to {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
