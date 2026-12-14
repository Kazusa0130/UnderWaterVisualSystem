# -*- coding: utf-8 -*-
"""捕食行为视觉感知技术指标仿真验证

在 dataset_triangle_approach (451 帧, 5m->2m 靠近序列) 上验证:
  1. 目标识别准确率 >= 90%
  2. 目标信息更新速率 >= 10 Hz
  3. 方位角误差 < 10 deg
  4. 距离误差 < 50 mm
  5. 同时识别 >= 3 群 (每群 2~20 个目标点), 输出每群方位角与距离

方位角: 群质心像素 -> atan2(u-u0, fx)  (相机光轴固定朝 +Y)
距离:   群内 3 光点质心 + 已知等边三角形几何 -> solvePnP(IPPE 平面) 解算
真值:   meta.json 群中心 + 按 seed 重放的相机抖动轨迹

用法:
  python tools/evaluate_indicators.py --weights <best.pt> --src datasets/dataset_triangle_approach
"""
import argparse
import csv
import itertools
import json
import math
import os
import random
import tempfile
import time

os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(tempfile.gettempdir(), "ultralytics_cfg"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import cv2
import numpy as np
from ultralytics import YOLO

RES = 640
FX = 320.0          # 18mm 镜头 / 36mm 传感器 * 640px
CX = CY = 320.0
K = np.array([[FX, 0, CX], [0, FX, CY], [0, 0, 1.0]])


# ---------------- 相机轨迹重放 (与 blender_triangle_approach.py 同一 rng 序列) --
def replay_camera_poses(meta):
    rng = random.Random(0)
    comps = [(rng.uniform(*band), rng.uniform(0.03, 0.08),
              rng.uniform(0, 2 * math.pi))
             for band in [(0.5, 1.2), (1.6, 2.6), (3.2, 4.5)]]
    # 与 meta 中记录的分量核对 (四舍五入值)
    for c, m in zip(comps, meta["cam_shake_z_components"]):
        assert abs(c[0] - m["freq_hz"]) < 5e-4, (c, m)
    fps = meta["fps"]
    poses = []
    for f in range(-1, meta["n_frames"] + 2):
        t = f / fps
        dist = min(max(meta["dist_start_m"] - meta["speed_mps"] * t,
                       meta["dist_end_m"]), meta["dist_start_m"])
        x = meta["cam_shake_x_amp_m"] * math.sin(
            2 * math.pi * meta["cam_shake_x_freq_hz"] * t + 1.1) \
            + rng.uniform(-0.01, 0.01)
        z = sum(a * math.sin(2 * math.pi * fq * t + ph)
                for fq, a, ph in comps) + rng.uniform(-0.02, 0.02)
        poses.append((x, -dist, z))  # f 从 -1 开始 -> 渲染帧 i 对应 f=i
    return {f + 1: p for f, p in zip(range(-1, len(poses) - 1), poses)}


# ---------------- 检测后处理 --------------------------------------------------
def merge_duplicates(dets, iou_thr=0.3, center_frac=0.5):
    dets = sorted(dets, key=lambda d: -d[3])
    kept = []
    for d in dets:
        cx, cy, (x0, y0, x1, y1), conf = d
        dup = False
        for k in kept:
            kx0, ky0, kx1, ky1 = k[2]
            ix0, iy0 = max(x0, kx0), max(y0, ky0)
            ix1, iy1 = min(x1, kx1), min(y1, ky1)
            inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
            area = (x1 - x0) * (y1 - y0) + (kx1 - kx0) * (ky1 - ky0) - inter
            scale = ((x1 - x0) + (y1 - y0) + (kx1 - kx0) + (ky1 - ky0)) / 4
            if (area > 0 and inter / area > iou_thr) or \
               (abs(cx - k[0]) < center_frac * scale
                    and abs(cy - k[1]) < center_frac * scale):
                dup = True
                break
        if not dup:
            kept.append(d)
    return kept


def _tri_area_px(cents):
    (xa, ya), (xb, yb), (xc, yc) = cents
    return abs((xb - xa) * (yc - ya) - (xc - xa) * (yb - ya)) / 2.0


def _cents_ok(cents):
    """质心组有效性: 两两间距 >= 5px 且非共线 (三角形面积 >= 30px^2),
    拒绝辉光纹波产生的近共线退化组 (P3P 对退化组重投影恒为 0)。"""
    if cents is None or len(cents) != 3:
        return False
    for i in range(3):
        for j in range(i + 1, 3):
            if math.dist(cents[i], cents[j]) < 5.0:
                return False
    return _tri_area_px(cents) >= 30.0


def _split_two(g, ys, xs):
    """粘连双核心分组: 沿组分主轴取强度轮廓, 按谷底一分为二,
    返回两段强度加权质心 (图像系内); 无法二分返回 None。"""
    pts = np.stack([xs, ys]).astype(np.float64)
    mu = pts.mean(axis=1, keepdims=True)
    _, sv, u = np.linalg.svd(pts - mu, full_matrices=False)
    axis = u[:, 0]
    proj = (pts - mu).T @ axis
    order = np.argsort(proj)
    xs_s, ys_s = xs[order], ys[order]
    prof = g[ys_s, xs_s].astype(np.float64)
    k = 5
    sm = np.convolve(prof, np.ones(k) / k, mode="same")
    i1 = int(np.argmax(sm))
    guard = max(2, k)
    sm2 = sm.copy()
    sm2[max(0, i1 - guard): i1 + guard] = -1.0
    i2 = int(np.argmax(sm2))
    if i2 == i1 or sm2[i2] <= 0:
        return None
    lo, hi = (i1, i2) if i1 < i2 else (i2, i1)
    cut = lo + int(np.argmin(sm[lo:hi + 1]))
    segs = []
    for a, b in ((0, cut + 1), (cut, len(order))):
        if b - a < 2:
            return None
        idx = order[a:b]
        w = g[ys_s[idx], xs_s[idx]]
        segs.append((float((xs_s[idx] * w).sum() / w.sum()),
                     float((ys_s[idx] * w).sum() / w.sum())))
    return segs


def spot_centroids(img, bbox, n_spots=3):
    """检测框内提取光点质心: 绿色通道自适应阈值 + 连通域 + 强度加权质心。"""
    x0, y0, x1, y1 = [int(round(v)) for v in bbox]
    pad = 12
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(RES, x1 + pad), min(RES, y1 + pad)
    g = img[y0:y1, x0:x1, 1].astype(np.float32)
    if g.size == 0 or g.max() < 60:
        return None
    # 高阈值优先 (只用饱和核心, 排除光晕不对称性), 逐级递减直到分离出 3 点
    for thr in (200, 180, 160, 140, 120):
        if g.max() <= thr + 5:
            continue
        mask = (g > thr).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
        comps = sorted((j for j in range(1, n)),
                       key=lambda j: -stats[j, 4])[:n_spots]
        largest = stats[comps[0], 4] if comps else 0
        comps = [j for j in comps
                 if stats[j, 4] >= max(3, 0.15 * largest)]
        if len(comps) >= n_spots:
            cents = []
            for j in comps:
                ys, xs = np.nonzero(lab == j)
                wts = g[ys, xs]
                cents.append(((xs * wts).sum() / wts.sum() + x0,
                              (ys * wts).sum() / wts.sum() + y0))
            if _cents_ok(cents):
                return cents
        # 光点粘连: 距离变换 + 局部极大值分裂
        if 1 <= len(comps) < n_spots and thr == 120:
            # 最大组分为两上光点粘连: 沿主轴按强度谷底一分为二,
            # 其余组分质心 + 分裂质心 合计 n_spots
            jbig = comps[0]
            ysb, xsb = np.nonzero(lab == jbig)
            segs = _split_two(g, ysb, xsb)
            if segs is not None:
                cents = [(s[0] + x0, s[1] + y0) for s in segs]
                for j in comps[1:]:
                    ys, xs = np.nonzero(lab == j)
                    w = g[ys, xs]
                    cents.append(((xs * w).sum() / w.sum() + x0,
                                  (ys * w).sum() / w.sum() + y0))
                if len(cents) == n_spots and _cents_ok(cents):
                    return cents
            dist_t = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
            peaks = []
            dm = cv2.dilate(dist_t, np.ones((5, 5), np.uint8))
            for y, x in np.argwhere((dist_t == dm) & (dist_t > 1.5)):
                peaks.append((dist_t[y, x], x, y))
            peaks.sort(reverse=True)
            if len(peaks) >= n_spots:
                cents = []
                for _, px, py in peaks[:n_spots]:
                    y0w = max(0, py - 3); y1w = min(g.shape[0], py + 4)
                    x0w = max(0, px - 3); x1w = min(g.shape[1], px + 4)
                    yy, xx = np.mgrid[y0w:y1w, x0w:x1w]
                    wts = g[yy, xx].astype(float)
                    if wts.sum() > 0:
                        cents.append(((xx * wts).sum() / wts.sum() + x0,
                                      (yy * wts).sum() / wts.sum() + y0))
                if len(cents) == n_spots:
                    if _cents_ok(cents):
                        return cents
    return None


MARKER_OBJ = (( 0.100, -0.300, 0.0),   # 右上
              (-0.245,  0.300, 0.0),   # 左下
              ( 0.245,  0.300, 0.0))   # 右下
MARKER_EDGES = ((0, 1), (1, 2), (0, 2))


def estimate_distance(cents, scale=1.0, prev_dist=None):
    """3 光点质心 + 非等边三点标记模板 -> P3P -> 距离 (m)。

    非等边三边 (0.490/0.617/0.692m, scale 缩放) 互异: 枚举全部 6 种顶点
    对应关系逐个 P3P(+LM 精化), 仅真实对应能给出近零重投影误差;
    候选再经 场景距离范围 [1.2, 5.6] 与 时序连续性 (距上帧 <0.6m) 消歧,
    按重投影误差选优。重投影门限 (0.5px) 与 跳变守卫由调用方把关。
    """
    obj_base = np.array([[x * scale, y * scale, 0.0] for x, y, _ in MARKER_OBJ],
                        dtype=np.float64)
    img_pts = np.array(cents, dtype=np.float64)
    cands = []  # (reproj, dist)
    for perm in itertools.permutations(range(3)):
        obj = obj_base[list(perm)]
        try:
            ok, rvecs, tvecs = cv2.solveP3P(obj, img_pts, K, None,
                                            flags=cv2.SOLVEPNP_P3P)
        except cv2.error:
            continue
        if not ok or rvecs is None:
            continue
        for rv, tv in zip(rvecs, tvecs):
            rv, tv = rv.reshape(3), tv.reshape(3)
            if tv[2] <= 0:
                continue
            try:
                rv, tv = cv2.solvePnPRefineLM(obj, img_pts, K, None,
                                              rv.copy(), tv.copy())
                rv, tv = rv.reshape(3), tv.reshape(3)
            except cv2.error:
                pass
            proj, _ = cv2.projectPoints(obj, rv, tv, K, None)
            err = float(np.linalg.norm(proj.reshape(-1, 2) - img_pts,
                                       axis=1).mean())
            dist = float(np.linalg.norm(tv))
            if 1.2 <= dist <= 5.6:          # 场景物理范围
                cands.append((err, dist))
    if not cands:
        return None
    if prev_dist is not None:
        near = [c for c in cands if abs(c[1] - prev_dist) < 0.6]
        if near:
            cands = near
    err, dist = min(cands)
    return err, dist


# ---------------- 主流程 ------------------------------------------------------
def main():
    pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=str, required=True)
    p.add_argument("--src", type=str,
                   default=os.path.join(pkg_root, "datasets", "dataset_triangle_approach"))
    p.add_argument("--conf", type=float, default=0.35)
    args = p.parse_args()

    meta = json.load(open(os.path.join(args.src, "meta.json"), encoding="utf-8"))
    poses = replay_camera_poses(meta)
    gt_groups = sorted(meta["groups"], key=lambda g: g["center"][0])

    frames = sorted(f for f in os.listdir(os.path.join(args.src, "images"))
                    if f.endswith(".png") and "_check" not in f)
    model = YOLO(args.weights)

    rows = []
    n_gt = 0
    n_ok = 0
    t_det = t_pipe = 0.0
    prev_dist = {}
    for fi, name in enumerate(frames):
        img = cv2.imread(os.path.join(args.src, "images", name))
        camx, camy, camz = poses[fi]

        t0 = time.perf_counter()
        res = model.predict(img, conf=args.conf, verbose=False)[0]
        t1 = time.perf_counter()
        dets = []
        for b in res.boxes:
            x0, y0, x1, y1 = b.xyxy[0].tolist()
            dets.append(((x0 + x1) / 2, (y0 + y1) / 2,
                         (x0, y0, x1, y1), float(b.conf.item())))
        dets = merge_duplicates(dets)
        dets.sort(key=lambda d: d[0])

        for gi, gt in enumerate(gt_groups):
            n_gt += 1
            gx, gy, gz = gt["center"]
            az_gt = math.degrees(math.atan2(gx - camx, gy - camy))
            dis_gt = math.dist((gx, gy, gz), (camx, camy, camz))
            rec = {"frame": fi, "group": gi, "az_gt": az_gt, "dist_gt": dis_gt,
                   "az_det": "", "dist_det": "", "az_err": "", "dist_err_mm": "",
                   "reproj_px": "", "conf": ""}
            if gi < len(dets):
                cx, cy, bb, conf = dets[gi]
                # 识别成功判据: 检测中心与真值投影偏差 < 20px
                u_gt = CX + FX * (gx - camx) / (gy - camy)
                v_gt = CY - FX * (gz - camz) / (gy - camy)
                hit = abs(cx - u_gt) < 20 and abs(cy - v_gt) < 20
                rec["conf"] = round(conf, 3)
                if hit:
                    n_ok += 1
                    cents = spot_centroids(img, bb)
                    if cents is not None:
                        ax = sum(c[0] for c in cents) / 3
                        az_det = math.degrees(math.atan2(ax - CX, FX))
                        rec["az_det"] = round(az_det, 3)
                        rec["az_err"] = round(az_det - az_gt, 3)
                        est = estimate_distance(cents, gt.get("scale", 1.0),
                                                prev_dist.get(gi))
                        if est is not None:
                            # 重投影门限: >=0.5px 判为无效解 (模糊峰值帧)
                            if est[0] < 0.5:
                                # 跳变守卫: 与上帧偏差 >0.4m 不更新跟踪状态
                                if gi not in prev_dist or \
                                        abs(est[1] - prev_dist[gi]) <= 0.4:
                                    prev_dist[gi] = est[1]
                                rec["dist_det"] = round(est[1], 4)
                                rec["dist_err_mm"] = round(
                                    (est[1] - dis_gt) * 1000, 1)
                                rec["reproj_px"] = round(est[0], 3)
            rows.append(rec)
        t2 = time.perf_counter()
        t_det += t1 - t0
        t_pipe += t2 - t0
        if fi % 100 == 0:
            print(f"[eval] frame {fi}: {len(dets)} det", flush=True)

    # ---------------- 汇总 ----------------------------------------------------
    n_frames = len(frames)
    acc = n_ok / n_gt * 100
    hz_det = n_frames / t_det
    hz_pipe = n_frames / t_pipe
    az_errs = [abs(r["az_err"]) for r in rows if r["az_err"] != ""]
    d_errs = [abs(r["dist_err_mm"]) for r in rows if r["dist_err_mm"] != ""]
    reproj = [r["reproj_px"] for r in rows if r["reproj_px"] != ""]
    valid = len(d_errs)

    # 5 帧滑动中值滤波 (每群独立), 评估滤波后的稳定输出误差
    az_err_f, d_err_f = [], []
    for gi in range(len(gt_groups)):
        gr = [r for r in rows if r["group"] == gi]
        for i, r in enumerate(gr):
            win = gr[max(0, i - 2): i + 3]
            if r["az_err"] != "":
                azs = [w["az_det"] for w in win if w["az_det"] != ""]
                az_err_f.append(abs(float(np.median(azs)) - r["az_gt"]))
            if r["dist_err_mm"] != "":
                ds = [w["dist_det"] for w in win if w["dist_det"] != ""]
                d_err_f.append(abs(float(np.median(ds)) - r["dist_gt"]) * 1000)

    summary = {
        "frames": n_frames,
        "groups_per_frame": len(gt_groups),
        "spots_per_group": 3,
        "recognition_accuracy_pct": round(acc, 2),
        "update_rate_det_hz": round(hz_det, 1),
        "update_rate_pipeline_hz": round(hz_pipe, 1),
        "azimuth_err_deg": {"mean": round(float(np.mean(az_errs)), 3),
                            "p95": round(float(np.percentile(az_errs, 95)), 3),
                            "max": round(float(np.max(az_errs)), 3)},
        "azimuth_err_deg_median5": {
            "mean": round(float(np.mean(az_err_f)), 3),
            "max": round(float(np.max(az_err_f)), 3)},
        "distance_err_mm": {"mean": round(float(np.mean(d_errs)), 1),
                            "p95": round(float(np.percentile(d_errs, 95)), 1),
                            "max": round(float(np.max(d_errs)), 1)},
        "distance_err_mm_median5": {
            "mean": round(float(np.mean(d_err_f)), 1),
            "max": round(float(np.max(d_err_f)), 1)},
        "pnp_valid_rate_pct": round(valid / n_gt * 100, 1),
        "reproj_err_px_mean": round(float(np.mean(reproj)), 3),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    out_csv = os.path.join(args.src, "indicators.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(args.src, "indicators_summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("[done]", out_csv)


if __name__ == "__main__":
    main()
