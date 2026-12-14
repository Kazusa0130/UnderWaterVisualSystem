# -*- coding: utf-8 -*-
"""历史离线分析：由镜像配对数据标定分界曲线，不被主线倒影识别调用。

输入：probe_reflection_pairs.py 产出的 pairs_<eye>_<model>.json（三方模型取并集增强稳健性）。
方法：只取补丁验证强的配对（ncc>=STRONG_NCC，排除"形似真蝠鲼"的假配对），
     按 x 中心分 N_COLS 列，各列取隐含镜像轴 (cy_top+cy_bot)/2 的中位数，
     再对逐列中位数做中位数平滑（防单列样本稀疏），得到分界折线。
输出：outputs/reflection_eval/boundary_<eye>.json（含逐列样本数），stdout 单行 JSON。

用法：python worktrees/reflection/src/calibrate_boundary.py --eye left
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

WORKTREE = Path(__file__).resolve().parents[1]
OUT_DIR = WORKTREE / "outputs" / "reflection_eval"

N_COLS = 8          # x 分列数
STRONG_NCC = 0.35   # 强配对阈值
MIN_PER_COL = 5     # 单列最少强配对数，不足则用邻列中位填补


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eye", default="left", choices=["left", "right"])
    args = ap.parse_args()
    eye = args.eye

    axes_all = []  # (cx, axis)
    used_models = []
    for name in ("baseline", "yolo11"):
        p = OUT_DIR / f"pairs_{eye}_{name}.json"
        if not p.exists():
            continue
        data = json.loads(p.read_text())
        for pr in data["pairs"]:
            if pr["ncc"] < STRONG_NCC:
                continue
            t, b = pr["top"], pr["bot"]
            cx = (t[1] + t[3] + b[1] + b[3]) / 4.0
            axes_all.append((cx, pr["axis"]))
        used_models.append(name)
    if not axes_all:
        print(json.dumps({"error": "no strong pairs", "eye": eye}))
        return 1

    arr = np.array(axes_all)
    col_w = 640.0 / N_COLS
    cols = []
    for i in range(N_COLS):
        x0, x1 = i * col_w, (i + 1) * col_w
        sel = arr[(arr[:, 0] >= x0) & (arr[:, 0] < x1)][:, 1]
        cols.append({"x0": x0, "x1": x1, "n": int(len(sel)),
                     "axis_median": float(np.median(sel)) if len(sel) else None,
                     "axis_p25_p75": ([float(np.percentile(sel, 25)), float(np.percentile(sel, 75))]
                                      if len(sel) >= MIN_PER_COL else None)})

    # 中位数平滑（窗口 3），稀疏列用相邻有效列中位填补
    meds = [c["axis_median"] for c in cols]
    valid = [m for m in meds if m is not None]
    fill = float(np.median(valid)) if valid else None
    smoothed = []
    for i, m in enumerate(meds):
        if m is None:
            smoothed.append(fill)
            continue
        neigh = [meds[j] for j in (i - 1, i, i + 1) if 0 <= j < N_COLS and meds[j] is not None]
        smoothed.append(float(np.median(neigh)))

    boundary = [{"x": int((i + 1) * col_w), "y": int(round(smoothed[i]))} for i in range(N_COLS)]
    out = {"eye": eye, "models": used_models, "n_strong_pairs": int(len(axes_all)),
           "cols": cols, "boundary": boundary}
    (OUT_DIR / f"boundary_{eye}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({"eye": eye, "n_strong_pairs": len(axes_all), "boundary": boundary}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
