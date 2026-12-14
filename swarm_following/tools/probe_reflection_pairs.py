# -*- coding: utf-8 -*-
"""目标级镜像配对探针（第二轮，替代被否掉的全局水平线 NCC 模型）。

第一轮结论（probe_reflection.py，保留在库里作记录）：
  全局"上下带翻转 NCC"在 y≈120-160（目检分界带）无峰（0.37-0.39），y≈308 的强峰（0.677）
  是池底亮带边界的假象——水面区受 Snell 窗透视压缩，不是关于单条水平线的线性翻转。

本探针改为目标级证据：
  对每个顶部检出（cy < TOP_Y），在全部检出里找镜像伙伴（下方、x 中心近、尺寸相近、
  y 间距不设等距约束——透视压缩下不成立），并用缩略图补丁做翻转相似度验证：
  伙伴区向上镜像到顶部检出位置的补丁 NCC。输出：
  - 配对数 / 配对的补丁 NCC 分布 / 隐含镜像轴 (cy_top+cy_bot)/2 的分布
  - 顶部未配对数（按 conf 分档）——这些更可能是上层水体的真蝠鲼（直接像）
  - QC 图：配对用线连起来（红=补丁验证通过，橙=几何配对但验证弱），未配对顶部框黄框

用法（主仓根目录）: python worktrees/reflection/src/probe_reflection_pairs.py --eye left
stdout 末行单行 JSON。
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
sys.path.insert(0, str(SRC_DIR))
from probe_reflection import load_boxes, ncc  # noqa: E402

# 顶部区（目检 Snell 窗分界 y≈120-160，取 170 留余量；全图 640x480）
TOP_Y = 170.0
PAIR_TOL_X = 30.0        # 中心 x 容差（镜面反射保持水平位置）
PAIR_AREA_RATIO = (0.4, 2.5)
PATCH_FLIP_NCC = 0.25    # 补丁翻转相似度过线（缩略图上算）
GRID_N = 12
JPEG_QUALITY = 90
THUMB_SCALE = 4


def patch_at(thumb: np.ndarray, box, flip: bool) -> np.ndarray:
    """缩略图上取框对应补丁（外扩 20%），可选垂直翻转。"""
    h, w = thumb.shape
    x1, y1, x2, y2 = [v / THUMB_SCALE for v in box]
    ex = (x2 - x1) * 0.2
    ey = (y2 - y1) * 0.2
    x1, x2 = max(0, int(x1 - ex)), min(w, int(x2 + ex))
    y1, y2 = max(0, int(y1 - ey)), min(h, int(y2 + ey))
    p = thumb[y1:y2, x1:x2]
    return p[::-1] if flip else p


def patch_ncc(thumb: np.ndarray, top_box, bot_box) -> float:
    """镜像相似度：顶部补丁翻转 vs 底部补丁。尺寸对齐到小者（最近邻缩放）。"""
    a = patch_at(thumb, top_box, flip=True)
    b = patch_at(thumb, bot_box, flip=False)
    if a.size == 0 or b.size == 0:
        return 0.0
    hh = min(a.shape[0], b.shape[0])
    ww = min(a.shape[1], b.shape[1])
    if hh < 4 or ww < 4:
        return 0.0
    return ncc(a[:hh, :ww], b[:hh, :ww])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eye", default="left", choices=["left", "right"])
    ap.add_argument("--top-y", type=float, default=TOP_Y)
    ap.add_argument("--skip-qc", action="store_true")
    args = ap.parse_args()
    eye = args.eye
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    zn = np.load(MAIN_ROOT / "outputs" / "feature_analysis" / f"probe_thumbs_{eye}.npz")
    thumbs, thumb_ids = zn["thumbs"], zn["idx"].tolist()
    id2thumb = {int(f): thumbs[i] for i, f in enumerate(thumb_ids)}

    sources = {"baseline": MAIN_ROOT / "outputs" / "feature_analysis" / f"probe_boxes_{eye}.json"}
    acc_dir = MAIN_ROOT / "worktrees" / "backbone" / "outputs" / "branch_eval"
    for name in ("yolo11",):
        p = acc_dir / f"accept_{eye}_{name}_imgsz640.json"
        if p.exists():
            sources[name] = p

    per_source = {}
    qc_store = {}
    for name, path in sources.items():
        boxes = load_boxes(path)
        by_frame = {}
        for b in boxes:
            by_frame.setdefault(b[0], []).append(b)
        top_dets = [b for b in boxes if (b[2] + b[4]) / 2.0 < args.top_y]
        pairs, unpaired = [], []
        axes, nccs = [], []
        for f in sorted(by_frame):
            dets = by_frame[f]
            thumb = id2thumb.get(f)
            tops = [d for d in dets if (d[2] + d[4]) / 2.0 < args.top_y]
            bots = [d for d in dets if (d[2] + d[4]) / 2.0 >= args.top_y]
            used = set()
            for t in tops:
                cx, cy = (t[1] + t[3]) / 2.0, (t[2] + t[4]) / 2.0
                ta = max((t[3] - t[1]) * (t[4] - t[2]), 1e-6)
                best, best_n = None, -2.0
                for j, b in enumerate(bots):
                    if j in used:
                        continue
                    bx, by = (b[1] + b[3]) / 2.0, (b[2] + b[4]) / 2.0
                    if by <= cy:
                        continue
                    ba = max((b[3] - b[1]) * (b[4] - b[2]), 1e-6)
                    r = ba / ta
                    if not (0.4 <= r <= 2.5):
                        continue
                    if abs(bx - cx) > 30.0:
                        continue
                    nv = patch_ncc(thumb, t[1:5], b[1:5]) if thumb is not None else 0.0
                    if nv > best_n:
                        best, best_n, best_j = b, nv, j
                if best is not None and best_n >= PATCH_FLIP_NCC:
                    used.add(best_j)
                    pairs.append({"frame": f, "top": t, "bot": best, "ncc": float(best_n),
                                  "axis": float((cy + (best[2] + best[4]) / 2.0) / 2.0)})
                    axes.append(pairs[-1]["axis"])
                    nccs.append(float(best_n))
                else:
                    unpaired.append(t)
        confs_u = [b[5] for b in unpaired]
        per_source[name] = {
            "boxes_path": str(path.relative_to(MAIN_ROOT)),
            "total_dets": len(boxes),
            "top_dets": len(top_dets),
            "paired": len(pairs),
            "unpaired_top": len(unpaired),
            "unpaired_conf_median": float(np.median(confs_u)) if confs_u else None,
            "unpaired_conf_ge07": int(sum(1 for c in confs_u if c >= 0.7)),
            "pair_ncc_median": float(np.median(nccs)) if nccs else None,
            "axis_median": float(np.median(axes)) if axes else None,
            "axis_p10_p90": ([float(np.percentile(axes, 10)), float(np.percentile(axes, 90))] if axes else None),
        }
        qc_store[name] = pairs
        (OUT_DIR / f"pairs_{eye}_{name}.json").write_text(json.dumps(
            {"pairs": pairs, "unpaired_top": unpaired}, ensure_ascii=False))

    if not args.skip_qc:
        base = load_boxes(sources["baseline"])
        by_frame = {}
        for b in base:
            by_frame.setdefault(b[0], []).append(b)
        frame_ids = sorted(by_frame)
        pick = [frame_ids[i] for i in np.linspace(0, len(frame_ids) - 1, GRID_N).astype(int)]
        pair_map = {}
        for p in qc_store["baseline"]:
            pair_map.setdefault(p["frame"], []).append(p)
        cap = cv2.VideoCapture(str(MAIN_ROOT / "videos" / f"{eye}.mp4v"))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cells = []
        for f in pick:
            cap.set(cv2.CAP_PROP_POS_FRAMES, min(f, total - 1))
            ok, frame = cap.read()
            if not ok:
                continue
            for b in by_frame[f]:
                cy = (b[2] + b[4]) / 2.0
                in_top = cy < args.top_y
                cv2.rectangle(frame, (int(b[1]), int(b[2])), (int(b[3]), int(b[4])),
                              (0, 255, 255) if in_top else (0, 255, 0), 2)
            for p in pair_map.get(f, []):
                t, bt = p["top"], p["bot"]
                cv2.line(frame, (int((t[1] + t[3]) / 2), int((t[2] + t[4]) / 2)),
                         (int((bt[1] + bt[3]) / 2), int((bt[2] + bt[4]) / 2)),
                         (0, 0, 255) if p["ncc"] >= PATCH_FLIP_NCC else (0, 165, 255), 2)
            cv2.line(frame, (0, int(args.top_y)), (frame.shape[1], int(args.top_y)), (255, 0, 255), 1)
            cv2.putText(frame, f"f{f}", (6, frame.shape[0] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            cells.append(frame)
        cap.release()
        if cells:
            ch, cw = cells[0].shape[:2]
            grid = np.zeros((3 * ch, 4 * cw, 3), dtype=np.uint8)
            for i, c in enumerate(cells[:12]):
                r, cc = divmod(i, 4)
                grid[r * ch:(r + 1) * ch, cc * cw:(cc + 1) * cw] = c
            cv2.imwrite(str(OUT_DIR / f"qc_pairs_{eye}.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])

    summary = {"eye": eye, "top_y": args.top_y, "per_source": per_source}
    (OUT_DIR / f"pairs_summary_{eye}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
