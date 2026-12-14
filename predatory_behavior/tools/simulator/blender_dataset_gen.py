# -*- coding: utf-8 -*-
"""光点群检测训练集批量生成 (无头运行)

与 blender_triangle_approach.py 的区别: 每帧重新随机化场景 (群数量/位置/朝向/
自转/边长/相机距离/水体浊度), 标注为【光点群级别】的 YOLO 包围盒
(class 0 = light_group, 框由三角形三顶点投影 + padding 得到)。

用法:
  blender.exe -b -P blender_dataset_gen.py -- \
      --n 800 --out D:\...\dataset_groups --res 640 --seed 1

输出 YOLO 数据集结构:
  dataset_groups/images/train|val/*.png
  dataset_groups/labels/train|val/*.txt
  dataset_groups/data.yaml
  dataset_groups/meta.jsonl   (每帧场景真值)
"""

import argparse
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bpy
from mathutils import Euler, Vector

import blender_disturbances as D
import blender_triangle_approach as B


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=1000, help="总帧数")
    p.add_argument("--out", type=str, default="../../datasets/dataset_groups_scalene")
    p.add_argument("--res", type=int, default=640)
    p.add_argument("--res-y", type=int, default=0,
                   help="图像高度 (0=与 --res 相同; 配合 --aspect-mix 可随机混合 640x480 与 640x640)")
    p.add_argument("--aspect-mix", action="store_true",
                   help="随机在 4:3 (如 640x480 匹配真实水下相机) 与 1:1 (640x640) 之间切换分辨率")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--groups-min", type=int, default=3)
    p.add_argument("--groups-max", type=int, default=4)
    p.add_argument("--dist-min", type=float, default=2.0, help="相机最近距离 m")
    p.add_argument("--dist-max", type=float, default=5.0, help="相机最远距离 m")
    p.add_argument("--pad-min", type=float, default=5.0,
                   help="三点外接框外扩像素下限 (默认 5 px)")
    p.add_argument("--pad-max", type=float, default=10.0,
                   help="三点外接框外扩像素上限 (默认 10 px)")
    p.add_argument("--az-min", type=float, default=None,
                   help="相机绝对方位角下限 (度); 与 --az-max 一起使用")
    p.add_argument("--az-max", type=float, default=None,
                   help="相机绝对方位角上限 (度); 与 --az-min 一起使用")
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--engine", type=str, default="BLENDER_EEVEE")
    p.add_argument("--light-style", choices=["flashlight", "bare", "random"],
                   default="flashlight",
                   help="光点光学模型; random=逐帧随机混合 bare 与 flashlight")
    p.add_argument("--domain-rand", action="store_true",
                   help="开启 Sim2Real 域随机化 (FOV/横滚角/光晕/灯珠尺寸与强度/水体浊度/近远距分布)")
    p.add_argument("--neg-ratio", type=float, default=0.0,
                   help="纯干扰/残缺光点无目标负样本比例 (0.0~1.0, 配合 --disturbance 使用)")
    p.add_argument("--no-partial-neg", action="store_true",
                   help="禁用负样本中的 1-2 点残缺灯珠与强反光斑点合成")
    D.add_disturbance_args(p)
    return p.parse_args(argv)


def random_group(rng, idx, dist, domain_rand=False):
    """在视场安全范围内随机一个光点群, 返回 (props, center, verts, tilt)。"""
    lim = 0.65 * dist if dist < 1.5 else 0.72 * dist   # 水平/垂直安全边界
    center = Vector((rng.uniform(-min(1.6, lim), min(1.6, lim)),
                     rng.uniform(-0.45, 0.45),
                     rng.uniform(-min(0.65, lim), min(0.65, lim))))
    if rng.random() < 0.45:                # 45% 概率近似正对相机
        rpy = [90 + rng.uniform(-12, 12), rng.uniform(-12, 12), 0]
    else:
        rpy = [90 + rng.uniform(-45, 45), rng.uniform(-45, 45), 0]
    tilt = Euler(tuple(math.radians(a) for a in rpy)).to_matrix()
    spin = rng.uniform(0, 360)             # 面内自转全周随机
    scale = rng.uniform(0.92, 1.08) if domain_rand else 1.0
    verts = B.marker_group_verts(center, tilt, spin, scale)
    if domain_rand:
        spot_r = rng.uniform(0.036, 0.072)
        strength = rng.uniform(13.0, 34.0)
        color = [rng.uniform(0.02, 0.14), 1.0, rng.uniform(0.08, 0.30)]
    else:
        spot_r = 0.06
        strength = rng.uniform(16, 26)
        color = [rng.uniform(0.03, 0.1), 1.0, rng.uniform(0.1, 0.25)]
    props = {"name": f"group_{idx}", "scale": scale,
             "spot_radius": spot_r,
             "color": color,
             "strength": strength}
    return props, center, verts, tilt


def group_bbox(cam, scene, verts, res_x, res_y, pad_px=8.0, max_clip=0.15):
    """三顶点投影的外接框 (+pad_px); 中心出画或截断面积超过 max_clip 的群跳过
    (边缘截断标记的歧义标签不参与训练/验证)。"""
    from bpy_extras.object_utils import world_to_camera_view
    pts = []
    for v in verts:
        co_cam = cam.matrix_world.inverted() @ Vector(v)
        if co_cam.z > -0.1:
            return None
        ndc = world_to_camera_view(scene, cam, Vector(v))
        pts.append((ndc.x * res_x, (1.0 - ndc.y) * res_y))
    cx = sum(p[0] for p in pts) / 3.0
    cy = sum(p[1] for p in pts) / 3.0
    if not (0 <= cx <= res_x and 0 <= cy <= res_y):
        return None
    ux0 = min(p[0] for p in pts) - pad_px
    uy0 = min(p[1] for p in pts) - pad_px
    ux1 = max(p[0] for p in pts) + pad_px
    uy1 = max(p[1] for p in pts) + pad_px
    area_u = max(0.0, ux1 - ux0) * max(0.0, uy1 - uy0)
    if area_u <= 0:
        return None
    cx0, cy0 = max(0.0, ux0), max(0.0, uy0)
    cx1, cy1 = min(float(res_x), ux1), min(float(res_y), uy1)
    if max(0.0, cx1 - cx0) * max(0.0, cy1 - cy0) / area_u < (1.0 - max_clip):
        return None
    return (cx0, cy0, cx1, cy1)


def main():
    args = parse_args()
    args.out = os.path.abspath(args.out)
    rng = random.Random(args.seed)

    for split in ("train", "val"):
        os.makedirs(os.path.join(args.out, "images", split), exist_ok=True)
        os.makedirs(os.path.join(args.out, "labels", split), exist_ok=True)
    meta_f = open(os.path.join(args.out, "meta.jsonl"), "w", encoding="utf-8")

    render_args = type("A", (), {"engine": args.engine, "res": args.res,
                                 "fps": 30, "samples": 64})()

    for frame in range(args.n):
        B.clear_scene()
        B.setup_world()
        res_x = int(args.res)
        if args.aspect_mix:
            res_y = int(round(res_x * 0.75)) if rng.random() < 0.60 else res_x
        else:
            res_y = int(args.res_y) if args.res_y > 0 else res_x
        B.setup_render(render_args)
        scene = bpy.context.scene
        scene.render.resolution_x = res_x
        scene.render.resolution_y = res_y
        scene.render.use_motion_blur = False   # 数据集静态帧, 关闭运动模糊
        if args.domain_rand:
            B.setup_glare(
                scene,
                threshold=rng.uniform(0.08, 0.28),
                size=rng.randint(6, 9),
                strength=rng.uniform(0.75, 1.95),
            )
            water_density = rng.uniform(0.03, 0.17)
            fov_deg = rng.uniform(62.0, 82.0)
            lens_mm = B.lens_from_fov(fov_deg)
        else:
            B.setup_glare(scene)
            water_density = rng.uniform(0.06, 0.15)
            lens_mm = 18.0
        B.make_water_volume(density=water_density)
        floor_obj = B.make_floor()
        cam = B.make_camera(res_x, lens=lens_mm)

        dist = rng.uniform(args.dist_min, args.dist_max)
        is_neg = args.neg_ratio > 0.0 and rng.random() < args.neg_ratio
        groups = []
        if not is_neg:
            # Close-range frames (<1.4m) naturally fit 1-2 groups cleanly
            max_g = min(args.groups_max, 2) if (args.domain_rand and dist < 1.35) else args.groups_max
            min_g = min(args.groups_min, max_g)
            n_groups = rng.randint(min_g, max_g)
            for gi in range(n_groups):
                props, center, verts, tilt = random_group(rng, gi, dist, domain_rand=args.domain_rand)
                # 群间最小间距, 避免严重重叠
                if any((center - c).length < 0.85 for _, c, _, _ in groups):
                    continue
                groups.append((props, center, verts, tilt))
            while len(groups) < min_g:   # 保底群数
                props, center, verts, tilt = random_group(rng, len(groups), dist, domain_rand=args.domain_rand)
                groups.append((props, center, verts, tilt))

        if args.az_min is not None or args.az_max is not None:
            if args.az_min is None or args.az_max is None:
                raise ValueError("--az-min 与 --az-max 必须同时提供")
            target = (sum((g[1] for g in groups), Vector((0.0, 0.0, 0.0))) / len(groups)
                      if groups else Vector((0.0, 0.0, 0.0)))
            az = math.radians(rng.uniform(min(args.az_min, args.az_max),
                                           max(args.az_min, args.az_max)))
            cam.location = target + Vector((dist * math.sin(az),
                                            -dist * math.cos(az),
                                            rng.uniform(-0.6, 0.6)))
            aim = target + Vector((rng.uniform(-0.4, 0.4), 0,
                                   rng.uniform(-0.25, 0.25)))
        else:
            cam.location = (rng.uniform(-0.6, 0.6), -dist, rng.uniform(-0.55, 0.55))
            # 瞄准点偏移: 近距缩小偏移避免目标整体出画, 远距覆盖斜视与边缘视角
            aim_x_lim = min(1.4, 0.35 * dist) if args.domain_rand else 1.5
            aim_z_lim = min(0.5, 0.20 * dist) if args.domain_rand else 0.5
            aim = Vector((rng.uniform(-aim_x_lim, aim_x_lim), 0, rng.uniform(-aim_z_lim, aim_z_lim)))
        q_track = (aim - cam.location).to_track_quat("-Z", "Y")
        if args.domain_rand:
            # Real underwater AUV roll jitter (+/- 16 deg)
            roll_q = Euler((0.0, 0.0, math.radians(rng.uniform(-16.0, 16.0)))).to_quaternion()
            cam.rotation_euler = (q_track @ roll_q).to_euler()
        else:
            cam.rotation_euler = q_track.to_euler()

        frame_style = (
            ("bare" if rng.random() < 0.62 else "flashlight")
            if args.light_style == "random" else args.light_style
        )
        labels, meta_groups = [], []
        decoy_groups = []
        neg_kind = "none"
        if is_neg and not args.no_partial_neg:
            roll = rng.random()
            if roll < 0.55:
                # 1-LED or 2-LED incomplete cluster + intense floor/dome green reflections
                neg_kind = "partial_1_2_led"
                d_props, d_center, d_verts, d_tilt = random_group(
                    rng, 0, dist, domain_rand=True
                )
                k_keep = rng.choice((1, 2))
                kept_verts = rng.sample(list(d_verts), k_keep)
                for k, v in enumerate(kept_verts):
                    if frame_style == "bare":
                        B.make_spot(
                            f"NEG_P{k}", Vector(v), d_props["spot_radius"],
                            color=tuple(d_props["color"]),
                            strength=d_props["strength"] * rng.uniform(0.85, 1.35),
                        )
                    else:
                        B.make_flashlight(
                            f"NEG_P{k}", Vector(v), d_tilt,
                            d_props.get("scale", 1.0),
                            d_props["strength"] * rng.uniform(0.85, 1.35),
                            tuple(d_props["color"]),
                        )
                decoy_groups.append((d_props, d_center, kept_verts, d_tilt))
            elif roll < 0.85:
                # Dim stray green wall/window reflection specks + heavy glare
                neg_kind = "stray_specks"
                n_specks = rng.randint(1, 3)
                speck_verts = []
                for k in range(n_specks):
                    lim_s = min(1.8, 0.75 * dist)
                    sv = Vector((
                        rng.uniform(-lim_s, lim_s),
                        rng.uniform(-0.3, 0.6),
                        rng.uniform(-0.75 * lim_s, 0.75 * lim_s),
                    ))
                    B.make_spot(
                        f"NEG_S{k}", sv, rng.uniform(0.015, 0.032),
                        color=(rng.uniform(0.05, 0.18), 1.0, rng.uniform(0.15, 0.45)),
                        strength=rng.uniform(3.0, 9.5),
                    )
                    speck_verts.append(sv)
                d_props = {"name": "neg_specks", "color": [0.08, 1.0, 0.25], "strength": 10.0}
                decoy_groups.append((d_props, Vector((0.0, 0.0, 0.0)), speck_verts, Euler((0, 0, 0)).to_matrix()))
            else:
                neg_kind = "pure_env"

        for gi, (props, center, verts, tilt) in enumerate(groups):
            for k, v in enumerate(verts):
                if frame_style == "bare":
                    B.make_spot(f"G{gi}_S{k}", Vector(v), props["spot_radius"],
                                color=tuple(props["color"]),
                                strength=props["strength"])
                else:
                    B.make_flashlight(f"G{gi}_S{k}", Vector(v), tilt,
                                      props.get("scale", 1.0),
                                      props["strength"], tuple(props["color"]))
        dist_meta = D.apply_scene_disturbances(
            args, rng, Vector(cam.location), aim,
            groups if groups else decoy_groups,
            floor_obj=floor_obj,
        )
        if is_neg:
            dist_meta["neg_kind"] = neg_kind
        bpy.context.view_layer.update()
        pad_lo = min(args.pad_min, args.pad_max)
        pad_hi = max(args.pad_min, args.pad_max)
        for props, center, verts, _ in groups:
            box_pad = rng.uniform(pad_lo, pad_hi)
            bb = group_bbox(cam, scene, verts, res_x, res_y, pad_px=box_pad)
            if bb is None:
                continue
            x0, y0, x1, y1 = bb
            labels.append((0, (x0 + x1) / 2.0 / res_x, (y0 + y1) / 2.0 / res_y,
                           (x1 - x0) / res_x, (y1 - y0) / res_y))
            meta_groups.append({"center": list(center),
                                "pad_px": round(box_pad, 2),
                                "bbox": [round(v, 1) for v in bb]})

        split = "val" if rng.random() < args.val_ratio else "train"
        stem = f"{frame:06d}"
        scene.render.filepath = os.path.join(
            args.out, "images", split, stem + ".png")
        bpy.ops.render.render(write_still=True)
        with open(os.path.join(args.out, "labels", split, stem + ".txt"), "w") as f:
            for (cls, cx, cy, bw, bh) in labels:
                f.write(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
        meta_f.write(json.dumps({"frame": stem, "split": split, "dist": dist,
                                 "res": [res_x, res_y], "style": frame_style,
                                 "groups": meta_groups,
                                 "disturbance": dist_meta}) + "\n")
        print(f"[gen] {stem} ({split}): {res_x}x{res_y} {frame_style} dist={dist:.2f}m, {len(labels)} groups",
              flush=True)

    meta_f.close()
    with open(os.path.join(args.out, "data.yaml"), "w", encoding="utf-8") as f:
        f.write(f"path: {os.path.abspath(args.out)}\n"
                "train: images/train\nval: images/val\n"
                "nc: 1\nnames: ['light_group']\n")
    print(f"[done] {args.n} frames -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
