# -*- coding: utf-8 -*-
"""
Blender 水下多光点仿真数据生成脚本（无头运行）

用法:
  blender -b -P tools/simulator/blender_lightspot_gen.py -- \
      --n 8 --out datasets/dataset_sim --res 640 --samples 64 \
      --spots-min 2 --spots-max 8 --seed 0

场景构成:
  - 相机位于 y=0 处朝 +Y 方向拍摄, 带小幅随机俯仰/偏航
  - 大水盒子 =  Principled Volume 体积介质 (吸收 + 散射, 蓝绿色调)
  - N 个自发光球体作为光点, 随机位置/半径/颜色/强度, 光晕由体积散射自然形成
  - 深色水底平面 + 弱环境光

标签: 每个光点中心经相机矩阵投影为像素坐标, 包围盒由球体半径投影估算,
      导出 YOLO 格式 (class cx cy w h, 归一化)。完全落在画幅外的光点不标注。
"""

import argparse
import math
import os
import sys

import bpy
from mathutils import Vector


# ---------------------------------------------------------------- args

def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=8, help="渲染帧数")
    p.add_argument("--out", type=str, default="../../datasets/dataset_sim", help="数据集输出目录")
    p.add_argument("--res", type=int, default=640, help="图像分辨率(正方形)")
    p.add_argument("--samples", type=int, default=64, help="Cycles 采样数")
    p.add_argument("--spots-min", type=int, default=2)
    p.add_argument("--spots-max", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--engine", type=str, default="BLENDER_EEVEE",
                   choices=["BLENDER_EEVEE", "BLENDER_EEVEE_NEXT", "CYCLES"])
    return p.parse_args(argv)


# ---------------------------------------------------------------- scene

def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_water_volume(density=0.03, size=(20, 24, 14), location=(0, 11, 1)):
    bpy.ops.mesh.primitive_cube_add(size=1, location=location)
    cube = bpy.context.active_object
    cube.name = "WaterVolume"
    cube.scale = (size[0] / 2, size[1] / 2, size[2] / 2)
    bpy.ops.object.transform_apply(scale=True)

    mat = bpy.data.materials.new("Water")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    vol = nt.nodes.new("ShaderNodeVolumePrincipled")
    vol.inputs["Color"].default_value = (0.35, 0.55, 0.60, 1.0)
    vol.inputs["Density"].default_value = density
    vol.inputs["Anisotropy"].default_value = 0.3  # 前向散射为主
    vol.inputs["Absorption Color"].default_value = (0.45, 0.75, 0.80, 1.0)
    nt.links.new(vol.outputs["Volume"], out.inputs["Volume"])
    cube.data.materials.append(mat)
    # 体积物体自身不挡光线几何
    cube.visible_shadow = False
    return cube


def make_floor():
    bpy.ops.mesh.primitive_plane_add(size=60, location=(0, 12, -2.5))
    floor = bpy.context.active_object
    floor.name = "Seabed"
    mat = bpy.data.materials.new("SeabedMat")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.02, 0.03, 0.035, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.9
    floor.data.materials.append(mat)
    return floor


def make_camera(res):
    cam_data = bpy.data.cameras.new("Cam")
    cam = bpy.data.objects.new("Cam", cam_data)
    bpy.context.scene.collection.objects.link(cam)
    cam.location = (0, 0, 1.2)
    cam.rotation_euler = (math.radians(90), 0, 0)  # 朝 +Y 看
    cam_data.lens = 24  # mm, 广角
    cam_data.sensor_width = 36
    bpy.context.scene.camera = cam
    return cam


SPOT_PALETTE = [
    (1.0, 0.85, 0.6),   # 暖白
    (1.0, 0.55, 0.25),  # 橙
    (0.45, 0.85, 1.0),  # 青蓝
    (0.55, 1.0, 0.55),  # 绿
    (1.0, 1.0, 1.0),    # 白
]


def make_spot(idx, location, radius, color, strength):
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=24, ring_count=12, radius=radius, location=location)
    sp = bpy.context.active_object
    sp.name = f"Spot_{idx:02d}"
    mat = bpy.data.materials.new(f"SpotMat_{idx:02d}")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*color, 1.0)
    em.inputs["Strength"].default_value = strength
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    sp.data.materials.append(mat)
    return sp


def setup_world():
    scene = bpy.context.scene
    world = bpy.data.worlds.new("Underwater")
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.004, 0.012, 0.020, 1.0)
    bg.inputs["Strength"].default_value = 1.0
    scene.world = world


def setup_render(args):
    scene = bpy.context.scene
    scene.render.engine = args.engine
    scene.render.resolution_x = args.res
    scene.render.resolution_y = args.res
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    if args.engine == "CYCLES":
        scene.cycles.samples = args.samples
        scene.cycles.use_denoising = True
        scene.cycles.volume_bounces = 2
        scene.cycles.max_bounces = 4
    else:
        scene.render.image_settings.color_mode = "RGB"
        scene.world.color = (0.004, 0.012, 0.020)


# ---------------------------------------------------------------- labels

def project_bbox(cam, scene, center, radius, pad=2.0):
    """球心 + 半径(沿相机右方向)投影 -> 像素包围盒; 不在视内返回 None。
    pad 把包围盒从球体几何半径扩到包含体积散射光晕的范围。"""
    from bpy_extras.object_utils import world_to_camera_view
    w = scene.render.resolution_x
    h = scene.render.resolution_y

    center_w = Vector(center)
    # 深度(相机系 -Z 前方距离)
    co_cam = cam.matrix_world.inverted() @ center_w
    if co_cam.z > -0.1:
        return None  # 在相机背后

    ndc = world_to_camera_view(scene, cam, center_w)
    cx_px, cy_px = ndc.x * w, (1.0 - ndc.y) * h

    right = cam.matrix_world.to_quaternion() @ Vector((1, 0, 0))
    edge_w = center_w + right * radius
    ndc_e = world_to_camera_view(scene, cam, edge_w)
    r_px = abs(ndc_e.x - ndc.x) * w * pad

    x0, x1 = cx_px - r_px, cx_px + r_px
    y0, y1 = cy_px - r_px, cy_px + r_px
    if x1 < 0 or y1 < 0 or x0 > w or y0 > h:
        return None  # 完全在画幅外
    # 截断到画幅
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    return (x0, y0, x1, y1)


def to_yolo(bbox, res):
    x0, y0, x1, y1 = bbox
    cx = (x0 + x1) / 2 / res
    cy = (y0 + y1) / 2 / res
    bw = (x1 - x0) / res
    bh = (y1 - y0) / res
    return (0, cx, cy, bw, bh)


# ---------------------------------------------------------------- main

def random_spot_pose(rng, cam, scene):
    """在相机前方视锥内随机一个光点位姿, 用投影检查保证可见(带边距)。"""
    from bpy_extras.object_utils import world_to_camera_view
    for _ in range(200):
        y = rng.uniform(3.0, 16.0)           # 距离
        half_w = math.tan(math.radians(36.9 / 2)) * y  # 24mm 镜头水平半视角
        x = rng.uniform(-half_w * 0.85, half_w * 0.85)
        z = rng.uniform(-1.5, 5.5)
        ndc = world_to_camera_view(scene, cam, Vector((x, y, z)))
        if 0.05 < ndc.x < 0.95 and 0.05 < ndc.y < 0.95:
            return (x, y, z)
    return None


def main():
    args = parse_args()
    import random
    rng = random.Random(args.seed)

    img_dir = os.path.join(args.out, "images")
    lbl_dir = os.path.join(args.out, "labels")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)

    for frame in range(args.n):
        clear_scene()
        setup_world()
        setup_render(args)
        cam = make_camera(args.res)
        # 相机小幅随机扰动
        cam.rotation_euler = (
            math.radians(90) + rng.uniform(-0.08, 0.08),
            rng.uniform(-0.05, 0.05),
            rng.uniform(-0.06, 0.06),
        )
        # 水体密度逐帧随机(浊度)
        make_water_volume(density=rng.uniform(0.01, 0.06))
        make_floor()

        scene = bpy.context.scene
        bpy.context.view_layer.update()

        n_spots = rng.randint(args.spots_min, args.spots_max)
        labels = []
        for i in range(n_spots):
            pose = random_spot_pose(rng, cam, scene)
            if pose is None:
                continue
            radius = rng.uniform(0.04, 0.18)
            color = SPOT_PALETTE[rng.randrange(len(SPOT_PALETTE))]
            strength = rng.uniform(30, 300)
            make_spot(i, pose, radius, color, strength)

            bbox = project_bbox(cam, scene, pose, radius)
            if bbox is None:
                continue
            labels.append(to_yolo(bbox, args.res))

        stem = f"{frame:06d}"
        scene.render.filepath = os.path.join(img_dir, stem + ".png")
        bpy.ops.render.render(write_still=True)

        with open(os.path.join(lbl_dir, stem + ".txt"), "w") as f:
            for (cls, cx, cy, bw, bh) in labels:
                f.write(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
        print(f"[gen] frame {stem}: {len(labels)} spots -> {scene.render.filepath}")


if __name__ == "__main__":
    main()








