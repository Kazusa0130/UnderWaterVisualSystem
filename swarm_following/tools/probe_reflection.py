# -*- coding: utf-8 -*-
"""倒影实证探针：水面线标定（NCC 镜像对称扫描）+ 带内检出镜像对统计 + QC 网格。

背景（用户指认 + 带假设二次目检，见 README_REFLECTION.md）：
  left/right.mp4v 画面上部为水面镜面反射区（Snell 窗），顶部内容是下方场景/目标的
  垂直镜像。此前认定的"顶部悬挂条状物"主误检源实为池底锥形柱等结构的倒影。

流程（不跑任何推理，全部复用既有缓存）：
  1) 水面线扫描：对候选水面线 s，把上方带 [s-d, s] 垂直翻转后与下方带 [s, s+d] 算 NCC，
     对全部 894 张缩略图（160x120，outputs/feature_analysis/probe_thumbs_*.npz）取均值，
     NCC 峰值即水面线；另按左/中/右三条竖带各扫一次，估计弧形（Snell 窗曲率）。
  2) 镜像对统计：对各后端的逐框缓存（[帧,x1,y1,x2,y2,conf]），带内（中心 y < s-margin？——
     定义：中心 y 在水面线上方 REF_BAND 采样内）检出找同帧镜像对（x 近、到水面线距离近似相等、
     尺寸相近），统计"倒影幽灵存量"：带内总数 / 有镜像证据 / 无镜像证据。
  3) QC 网格：抽 12 帧画水面线与带内框（红=有镜像对，橙=无），落 outputs/reflection_eval/。

用法（主仓根目录）:
    python worktrees/reflection/src/probe_reflection.py                # 左目全流程
    python worktrees/reflection/src/probe_reflection.py --eye right   # 右目
stdout 末行输出单行 JSON 摘要。
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

SRC_DIR = Path(__file__).resolve().parent
WORKTREE = SRC_DIR.parent
MAIN_ROOT = WORKTREE.parents[1]
OUT_DIR = WORKTREE / "outputs" / "reflection_eval"

# NCC 扫描参数（缩略图空间：120 高 = 全图 480/4）
THUMB_SCALE = 4
SCAN_LO, SCAN_HI = 15, 105     # 候选水面线范围（缩略图 y）
BAND_D = 12                    # 对比半带宽（缩略图，≈全图 48px）
STRIP_N = 3                    # 曲率估计的竖带数

# 镜像对判据（全图像素空间）
PAIR_TOL_X = 25.0              # 镜像对中心 x 容差
PAIR_TOL_DY_FRAC = 0.35        # (s - cy_top) 与 (cy_bot - s) 的相对容差
PAIR_TOL_DY_MIN = 20.0         # 距离差绝对下限
PAIR_SIZE_RATIO = (0.45, 2.2)  # 镜像对面积比容限
GRID_N, GRID_ROWS, GRID_COLS = 12, 3, 4
JPEG_QUALITY = 90


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    """两灰度带的归一化互相关（零均值/单位方差后内积均值）；退化返回 0。"""
    af = a.astype(np.float32) - a.mean()
    bf = b.astype(np.float32) - b.mean()
    na = np.linalg.norm(af)
    nb = np.linalg.norm(bf)
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return float((af * bf).sum() / (na * nb))


def scan_surface(thumbs: np.ndarray, lo: int = SCAN_LO, hi: int = SCAN_HI, d: int = BAND_D):
    """对候选水面线 s：flip([s-d,s]) vs [s,s+d] 的平均 NCC 曲线。返回 (s_list, mean_ncc, per_frame_at_best)。"""
    n, h, w = thumbs.shape
    s_list = list(range(lo, hi + 1))
    mean_curve = []
    per_frame = {s: [] for s in s_list}
    for s in s_list:
        vals = []
        for t in range(n):
            top = thumbs[t, s - d:s, :][::-1]   # 垂直翻转
            bot = thumbs[t, s:s + d, :]
            vals.append(ncc(top, bot))
        per_frame[s] = vals
        mean_curve.append(float(np.mean(vals)))
    best_i = int(np.argmax(mean_curve))
    return s_list, mean_curve, per_frame, best_i


def strip_curves(thumbs: np.ndarray):
    """左/中/右三条竖带各自的水面线（弧形/Snell 窗曲率估计）。"""
    n, h, w = thumbs.shape
    edges = [(0, w // STRIP_N), (w // STRIP_N, 2 * w // STRIP_N), (2 * w // STRIP_N, w)]
    out = []
    for x0, x1 in edges:
        s_list, curve, _, best_i = scan_surface(thumbs[:, :, x0:x1])
        out.append({"strip_x": [x0 * THUMB_SCALE, x1 * THUMB_SCALE], "s_thumb": s_list[best_i],
                    "s_full": s_list[best_i] * THUMB_SCALE, "ncc": curve[best_i]})
    return out


def load_boxes(path: Path):
    """统一成 [帧号, x1, y1, x2, y2, conf] 列表。

    两种来源格式：feature_analysis 缓存 = {video, stride, boxes: {帧号: [[x1,y1,x2,y2,conf],...]}}；
    backbone accept_*.json = {summary, boxes: [[帧,x1,y1,x2,y2,conf],...]}。
    """
    data = json.loads(path.read_text())
    boxes = data["boxes"] if isinstance(data, dict) else data
    out = []
    if isinstance(boxes, dict):
        for f, dets in boxes.items():
            for (x1, y1, x2, y2, conf) in dets:
                out.append([int(f), float(x1), float(y1), float(x2), float(y2), float(conf)])
    else:
        for b in boxes:
            out.append([int(b[0]), float(b[1]), float(b[2]), float(b[3]), float(b[4]), float(b[5])])
    return out


def mirror_pairs(boxes, s_full: float, margin: float):
    """带内检出的镜像配对。带内=中心 y 在 [s-PAIR_BAND_UP, s) 内（水面线略上方缓冲）。

    返回 (in_band, paired, unpaired)。配对判据：同帧、中心 x 近、到水面线距离近似相等、面积比合理。
    """
    by_frame = {}
    for b in boxes:
        f, x1, y1, x2, y2, conf = b[0], b[1], b[2], b[3], b[4], b[5]
        by_frame.setdefault(f, []).append((x1, y1, x2, y2, conf))
    in_band, paired, unpaired = [], [], []
    for f, dets in by_frame.items():
        used = set()
        for i, (x1, y1, x2, y2, conf) in enumerate(dets):
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            area = max((x2 - x1) * (y2 - y1), 1e-6)
            if not (s_full - margin < cy < s_full):
                continue
            in_band.append([f, x1, y1, x2, y2, conf])
            best_j, best_score = -1, 1e18
            for j, (X1, Y1, X2, Y2, C) in enumerate(dets):
                if j == i or j in used:
                    continue
                cx2, cy2 = (X1 + X2) / 2.0, (Y1 + Y2) / 2.0
                if cy2 <= s_full:
                    continue
                area2 = max((X2 - X1) * (Y2 - Y1), 1e-6)
                ratio = area2 / area
                if not (PAIR_SIZE_RATIO[0] <= ratio <= PAIR_SIZE_RATIO[1]):
                    continue
                dx = abs(cx2 - cx)
                dt, db = s_full - cy, cy2 - s_full
                ddy = abs(dt - db)
                if ddy > max(PAIR_TOL_DY_MIN, PAIR_TOL_DY_FRAC * max(dt, db)):
                    continue
                score = dx + ddy
                if dx <= PAIR_TOL_X and score < best_score:
                    best_j, best_score = j, score
            if best_j >= 0:
                used.add(best_j)
                paired.append([f, x1, y1, x2, y2, conf])
            else:
                unpaired.append([f, x1, y1, x2, y2, conf])
    return in_band, paired, unpaired


def qc_grid(video: Path, boxes, s_full: float, margin: float, paired_set, out_path: Path, frame_idx_list):
    """抽帧画水面线与带内框（绿=带外保留，红=带内有镜像对，橙=带内无镜像对）。"""
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cells = []
    for f in frame_idx_list:
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(f, total - 1))
        ok, frame = cap.read()
        if not ok:
            continue
        dets = [b for b in boxes if b[0] == f]
        for (F, x1, y1, x2, y2, conf) in dets:
            cy = (y1 + y2) / 2.0
            if s_full - margin < cy < s_full:
                color = (0, 0, 255) if (F, round(x1, 1), round(y1, 1)) in paired_set else (0, 165, 255)
            else:
                color = (0, 255, 0)
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        cv2.line(frame, (0, int(s_full)), (frame.shape[1], int(s_full)), (255, 0, 255), 2)
        cv2.putText(frame, f"f{f} s={s_full:.0f}", (6, frame.shape[0] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        cells.append(frame)
    cap.release()
    if not cells:
        return
    ch, cw = cells[0].shape[:2]
    grid = np.zeros((GRID_ROWS * ch, GRID_COLS * cw, 3), dtype=np.uint8)
    for i, c in enumerate(cells[: GRID_ROWS * GRID_COLS]):
        r, cc = divmod(i, GRID_COLS)
        grid[r * ch:(r + 1) * ch, cc * cw:(cc + 1) * cw] = c
    cv2.imwrite(str(out_path), grid, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eye", default="left", choices=["left", "right"])
    ap.add_argument("--surface-y", type=float, default=None, help="覆盖水面线（全图像素 y）")
    ap.add_argument("--margin", type=float, default=30.0, help="带内判定的水面线上方缓冲（像素）")
    ap.add_argument("--skip-qc", action="store_true")
    args = ap.parse_args()
    eye = args.eye
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    thumbs_npz = np.load(MAIN_ROOT / "outputs" / "feature_analysis" / f"probe_thumbs_{eye}.npz")
    thumbs = thumbs_npz["thumbs"]
    idx = thumbs_npz["idx"].tolist() if "idx" in thumbs_npz else None

    s_list, curve, per_frame, best_i = scan_surface(thumbs)
    s_thumb = s_list[best_i]
    s_full = args.surface_y if args.surface_y is not None else s_thumb * THUMB_SCALE
    strips = strip_curves(thumbs)
    ncc_at_best = per_frame[s_thumb]
    ncc_arr = np.array(ncc_at_best)

    # 各后端逐框缓存：基线 + backbone 分支 accept_*（yolo/yolo11 同口径）
    sources = {"baseline": MAIN_ROOT / "outputs" / "feature_analysis" / f"probe_boxes_{eye}.json"}
    acc_dir = MAIN_ROOT / "worktrees" / "backbone" / "outputs" / "branch_eval"
    for name in ("yolo11",):
        p = acc_dir / f"accept_{eye}_{name}_imgsz640.json"
        if p.exists():
            sources[name] = p

    per_source = {}
    for name, path in sources.items():
        boxes = load_boxes(path)
        in_band, paired, unpaired = mirror_pairs(boxes, s_full, args.margin)
        confs = [b[5] for b in in_band]
        per_source[name] = {
            "boxes_path": str(path.relative_to(MAIN_ROOT)),
            "total_dets": len(boxes),
            "in_band": len(in_band),
            "paired": len(paired),
            "unpaired": len(unpaired),
            "in_band_conf_median": float(np.median(confs)) if confs else None,
            "in_band_conf_max": float(np.max(confs)) if confs else None,
        }
        (OUT_DIR / f"inband_{eye}_{name}.json").write_text(json.dumps(
            {"in_band": in_band, "paired": paired, "unpaired": unpaired}, ensure_ascii=False))

    if not args.skip_qc:
        base_boxes = load_boxes(sources["baseline"])
        frame_ids = sorted({b[0] for b in base_boxes})
        pick = [frame_ids[i] for i in np.linspace(0, len(frame_ids) - 1, GRID_N).astype(int)]
        in_band, paired, unpaired = mirror_pairs(base_boxes, s_full, args.margin)
        paired_set = {(b[0], round(b[1], 1), round(b[2], 1)) for b in paired}
        qc_grid(MAIN_ROOT / "videos" / f"{eye}.mp4v", base_boxes, s_full, args.margin,
                paired_set, OUT_DIR / f"qc_grid_{eye}.jpg", pick)

    summary = {
        "eye": eye,
        "surface_y_full": s_full,
        "surface_y_thumb": s_thumb,
        "ncc_curve_top5": sorted(zip(curve, s_list), reverse=True)[:5],
        "ncc_at_best_median": float(np.median(ncc_arr)),
        "ncc_at_best_p25": float(np.percentile(ncc_arr, 25)),
        "strips": strips,
        "margin": args.margin,
        "per_source": per_source,
    }
    (OUT_DIR / f"probe_summary_{eye}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps({k: summary[k] for k in ("eye", "surface_y_full", "ncc_at_best_median",
                                              "ncc_at_best_p25", "per_source")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
