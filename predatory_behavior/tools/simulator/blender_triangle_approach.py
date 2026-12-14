# -*- coding: utf-8 -*-
"""
Blender 水下光点群(等边三角形编队)靠近过程仿真 (无头运行)

任务设定:
  - 场景中有 >=3 个光点群, 每个光点群由 3 个绿色光点组成,
    三点共面并构成等边三角形 (三角形平面大致朝向相机, 带随机小倾角)
  - 主视相机初始距光点群参考面 5m, 以 0.2 m/s 匀速靠近, 到 2m 处停下
    (全程 15s), 采集完整过程图像序列
  - 相机带垂直(Z向)抖动, 经关键帧动画 + Eevee 运动模糊形成真实运动模糊

用法:
  blender.exe -b -P tools/simulator/blender_triangle_approach.py -- \
      --out D:\Documents\Project\predatory_behavior\datasets\dataset_triangle_approach \
      --res 640 --fps 30 --groups 3 --seed 0

输出:
  <out>/images/000000.png ...   逐帧图像
  <out>/labels/000000.txt ...   YOLO 标签 (class cx cy w h 归一化, 每个光点一行)
  <out>/meta.json               仿真参数与光点群布局真值
"""

import argparse
import json
import math
import os
import sys

import bpy
from mathutils import Euler, Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blender_disturbances as D


# ---------------------------------------------------------------- args

def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=str, default="../../datasets/dataset_triangle_approach")
    p.add_argument("--res", type=int, default=640, help="图像分辨率(正方形)")
    p.add_argument("--fps", type=int, default=30, help="采集帧率")
    p.add_argument("--speed", type=float, default=0.2, help="靠近速度 m/s")
    p.add_argument("--dist-start", type=float, default=5.0, help="起始距离 m")
    p.add_argument("--dist-end", type=float, default=2.0, help="停止距离 m")
    p.add_argument("--groups", type=int, default=3, help="光点群数量 (>=3)")
    p.add_argument("--config", type=str, default="",
                   help="光点群布局配置文件 (JSON, 逐群 xyz+rpy); 给定后忽略 --groups/--group-spacing/--side")
    p.add_argument("--group-spacing", type=float, default=1.5, help="相邻光点群中心间距 m")
    p.add_argument("--scale", type=float, default=1.0,
                   help="标记模板缩放倍数 (1.0 = 物理尺寸 0.490m x 0.6m)")
    p.add_argument("--spot-radius", type=float, default=0.06, help="光点球半径 m")
    p.add_argument("--shake-amp", type=float, default=0.15, help="相机垂直抖动幅度 m")
    p.add_argument("--shake-freq", type=float, default=2.0, help="相机垂直抖动频率 Hz")
    p.add_argument("--shake-amp-x", type=float, default=0.06, help="相机左右晃动幅度 m")
    p.add_argument("--shake-freq-x", type=float, default=1.3, help="相机左右晃动频率 Hz")
    p.add_argument("--lateral-amp", type=float, default=0.0,
                   help="机器人左右横移幅度 m (0=关闭; >0 时相机偏航跟随场景中心)")
    p.add_argument("--lateral-freq", type=float, default=0.1, help="左右横移频率 Hz")
    p.add_argument("--lateral-phase", type=float, default=0.0, help="左右横移相位 rad")
    p.add_argument("--heading", type=str, default="center", choices=["center", "tangent"],
                   help="横移时的航向模式: center=注视跟踪场景中心, tangent=沿曲线切线前进")
    p.add_argument("--fov-deg", type=float, default=70.0, help="相机水平 FOV (度)")
    p.add_argument("--light-style", type=str, default="flashlight",
                   choices=["flashlight", "bare"],
                   help="flashlight=发光球+遮光壳+亚克力镜片 (手电效果), bare=裸球")
    p.add_argument("--route", type=str, default="forward", choices=["forward", "arc"],
                   help="相机路径: forward=直线接近, arc=绕光点群 3-5m 弧线左右摆动")
    p.add_argument("--dist-base", type=float, default=4.0, help="arc: 基准距离 m")
    p.add_argument("--dist-swing", type=float, default=0.8, help="arc: 距离摆动幅度 m")
    p.add_argument("--az-swing", type=float, default=20.0, help="arc: 方位角摆动幅度 (度)")
    p.add_argument("--az-cycles", type=float, default=2.0, help="arc: 左右摆动周期数")
    p.add_argument("--az-phase", type=float, default=0.0, help="arc: 方位角相位 (度; 90=从左端出发)")
    p.add_argument("--az-min", type=float, default=None,
                   help="arc: 绝对方位角下限 (度, 与 --az-max 一起使用)")
    p.add_argument("--az-max", type=float, default=None,
                   help="arc: 绝对方位角上限 (度, 与 --az-min 一起使用)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n", type=int, default=0, help="只渲染前 n 帧 (0=全部, 调试用)")
    p.add_argument("--engine", type=str, default="BLENDER_EEVEE",
                   choices=["BLENDER_EEVEE", "BLENDER_EEVEE_NEXT", "CYCLES"])
    p.add_argument("--samples", type=int, default=64, help="Cycles 采样数")
    D.add_disturbance_args(p)
    return p.parse_args(argv)


# ---------------------------------------------------------------- scene

GREEN = (0.05, 1.0, 0.15)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_water_volume(density=0.12, size=(16, 12, 10), location=(0, 2.5, 0.5)):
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
    vol.inputs["Anisotropy"].default_value = 0.5
    vol.inputs["Absorption Color"].default_value = (0.45, 0.75, 0.80, 1.0)
    nt.links.new(vol.outputs["Volume"], out.inputs["Volume"])
    cube.data.materials.append(mat)
    cube.visible_shadow = False
    return cube


def make_floor():
    bpy.ops.mesh.primitive_plane_add(size=60, location=(0, 6, -2.0))
    floor = bpy.context.active_object
    floor.name = "Seabed"
    mat = bpy.data.materials.new("SeabedMat")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.004, 0.008, 0.008, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.9
    floor.data.materials.append(mat)
    return floor


def make_camera(res, lens=18.0):
    cam_data = bpy.data.cameras.new("Cam")
    cam = bpy.data.objects.new("Cam", cam_data)
    bpy.context.scene.collection.objects.link(cam)
    cam_data.lens = lens
    cam_data.sensor_width = 36
    bpy.context.scene.camera = cam
    return cam


def lens_from_fov(fov_deg, sensor=36.0):
    """水平 FOV (度) -> 等效焦距 (mm, sensor_width=sensor)。"""
    return (sensor / 2.0) / math.tan(math.radians(fov_deg / 2.0))


def make_flashlight(name, center, tilt_mat, scale=1.0, strength=20.0,
                    color=GREEN, emitter_radius=0.028):
    """手电式光点组件: 发光球 + 不透光半球反光罩
    (前部开孔, 遮住后向与侧向) + 高透亚克力镜片盖在开孔处。
    出光方向 = tilt_mat · 局部 +z (rpy=(90,0,0) 时指向相机)。
    返回发光球对象。"""
    import bmesh

    def place(obj, off):
        obj.location = tuple(center + tilt_mat @ (Vector(off) * scale))
        obj.rotation_euler = tilt_mat.to_euler()
        return obj

    def _emission_mat(mname):
        mat = bpy.data.materials.new(mname)
        mat.use_nodes = True
        b = mat.node_tree.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = (*color, 1.0)
        b.inputs["Emission Color"].default_value = (*color, 1.0)
        b.inputs["Emission Strength"].default_value = strength
        return mat

    def _cup_mat(mname):
        mat = bpy.data.materials.new(mname)
        mat.use_nodes = True
        b = mat.node_tree.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = (0.02, 0.02, 0.022, 1.0)
        b.inputs["Metallic"].default_value = 0.9
        b.inputs["Roughness"].default_value = 0.4
        return mat

    # 1) 发光球 (置于罩体内)
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=24, ring_count=12, radius=emitter_radius * scale,
        location=(center.x, center.y, center.z))
    em = place(bpy.context.active_object, (0, 0, 0))
    em.name = f"{name}_emitter"
    em.data.materials.append(_emission_mat(f"{name}_em"))

    # 2) 不透光半球反光罩: 前部开孔 (半角 55°), 遮住其余方向
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=32, ring_count=16, radius=0.07 * scale,
        location=(center.x, center.y, center.z))
    cup = place(bpy.context.active_object, (0, 0, 0))
    cup.name = f"{name}_cup"
    bm = bmesh.new()
    bm.from_mesh(cup.data)
    hole_cos = math.cos(math.radians(55.0))
    del_f = [f for f in bm.faces
             if f.calc_center_median().normalized().z > hole_cos]
    bmesh.ops.delete(bm, geom=del_f, context="FACES")
    bm.to_mesh(cup.data)
    bm.free()
    cup.data.materials.append(_cup_mat(f"{name}_cup_m"))

    # 3) 亚克力镜片盖在开孔前方 (Fresnel · 透明 · 微光泽)
    rim_r = 0.07 * scale * math.sin(math.radians(55.0))
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=32, radius=rim_r * 1.05, depth=0.008 * scale,
        location=(center.x, center.y, center.z))
    lens = place(bpy.context.active_object,
                 (0, 0, 0.07 * scale * math.cos(math.radians(55.0)) + 0.006))
    lens.name = f"{name}_lens"
    lmat = bpy.data.materials.new(f"{name}_lens_m")
    lmat.use_nodes = True
    lnt = lmat.node_tree
    lnt.nodes.clear()
    lout = lnt.nodes.new("ShaderNodeOutputMaterial")
    lmix = lnt.nodes.new("ShaderNodeMixShader")
    lfres = lnt.nodes.new("ShaderNodeFresnel")
    lfres.inputs["IOR"].default_value = 1.49
    ltr = lnt.nodes.new("ShaderNodeBsdfTransparent")
    lgls = lnt.nodes.new("ShaderNodeBsdfGlossy")
    lgls.inputs["Roughness"].default_value = 0.08
    lnt.links.new(lfres.outputs[0], lmix.inputs[0])
    lnt.links.new(ltr.outputs[0], lmix.inputs[1])
    lnt.links.new(lgls.outputs[0], lmix.inputs[2])
    lnt.links.new(lmix.outputs[0], lout.inputs["Surface"])
    lens.data.materials.append(lmat)
    return em


def make_spot(name, location, radius, color=GREEN, strength=20.0):
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=24, ring_count=12, radius=radius, location=location)
    sp = bpy.context.active_object
    sp.name = name
    mat = bpy.data.materials.new(name + "_mat")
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
    bg.inputs["Color"].default_value = (0.003, 0.010, 0.012, 1.0)
    bg.inputs["Strength"].default_value = 1.0
    scene.world = world


def setup_render(args):
    scene = bpy.context.scene
    scene.render.engine = args.engine
    scene.render.resolution_x = args.res
    scene.render.resolution_y = args.res
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.fps = args.fps
    # Standard 视图变换保住绿色色相 (AgX 会把高亮拉白)
    scene.view_settings.view_transform = "Standard"
    # 运动模糊: 快门 1 帧时长, 配合相机关键帧动画形成垂直抖动模糊
    scene.render.use_motion_blur = True
    scene.render.motion_blur_shutter = 1.0
    if args.engine == "CYCLES":
        scene.cycles.samples = args.samples
        scene.cycles.use_denoising = True
        scene.cycles.volume_bounces = 2
        scene.cycles.max_bounces = 4


def setup_glare(scene, threshold=0.1, size=8, strength=1.6):
    """合成器 Fog Glow: 增强光点外围光斑亮度 (不改发光强度, 保住绿色核心)。
    兼容 Blender 5.x (compositing_node_group) 与 4.x (scene.use_nodes)。"""
    try:
        ng = bpy.data.node_groups.new("GlareComp", "CompositorNodeTree")
        ng.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        out = ng.nodes.new("NodeGroupOutput")
        rl = ng.nodes.new("CompositorNodeRLayers")
        glare = ng.nodes.new("CompositorNodeGlare")
        glare.inputs["Type"].default_value = "Fog Glow"
        glare.inputs["Quality"].default_value = "High"
        glare.inputs["Threshold"].default_value = float(threshold)
        glare.inputs["Size"].default_value = int(size)
        glare.inputs["Strength"].default_value = float(strength)
        ng.links.new(rl.outputs["Image"], glare.inputs["Image"])
        ng.links.new(glare.outputs["Image"], out.inputs["Image"])
        scene.compositing_node_group = ng
    except (AttributeError, TypeError):
        scene.use_nodes = True
        nt = scene.node_tree
        rl = nt.nodes.new("CompositorNodeRLayers")
        glare = nt.nodes.new("CompositorNodeGlare")
        glare.glare_type = "FOG_GLOW"
        glare.quality = "HIGH"
        glare.threshold = float(threshold)
        glare.size = int(size)
        comp = nt.nodes.new("CompositorNodeComposite")
        nt.links.new(rl.outputs["Image"], glare.inputs["Image"])
        nt.links.new(glare.outputs["Image"], comp.inputs["Image"])


# ---------------------------------------------------------------- groups

# 非等边三点标记模板 (Blender 局部系, m; 用户坐标 y 向下, 此处 y 取负,
# 使 rpy=(90,0,0) 正对相机时渲染为 右上/右下/左下):
#   顶点顺序仅为空间位置说明, 不构成绕向/手性约定;
#   平面朝向由 rpy 决定 ((90,0,0) 时法向 -Y 指向机器人相机)
MARKER_VERTS_LOCAL = (
    Vector((0.100, 0.300, 0.0)),
    Vector((0.245, -0.300, 0.0)),
    Vector((-0.245, -0.300, 0.0)),
)


def marker_group_verts(center, tilt_mat, spin_deg=0.0, scale=1.0):
    """三点标记模板: 面内自转(spin) x 平面旋转(tilt) x 缩放 + 平移到世界系。
    spin_deg 为面内自转 (度), 不改变平面法向; scale 缩放模板尺寸 (默认 1.0)。"""
    cs, sn = math.cos(math.radians(spin_deg)), math.sin(math.radians(spin_deg))
    rz = Matrix(((cs, -sn, 0.0), (sn, cs, 0.0), (0.0, 0.0, 1.0)))
    verts = []
    for v in MARKER_VERTS_LOCAL:
        verts.append(center + tilt_mat @ (rz @ (v * scale)))
    return verts


def load_groups_from_config(path):
    """从 JSON 配置实例化光点群。

    配置格式:
      {
        "defaults": {"scale": 1.0, "spot_radius": 0.06,
                     "color": [0.05, 1.0, 0.15], "strength": 20.0},
        "groups": [
          {"name": "g0", "center": [x, y, z], "rpy_deg": [r, p, y],
           "scale": 1.0, ...},  # 每群可选覆盖 defaults
          ...
        ]
      }

    坐标约定: 世界系 y≈0 是 5m 参考面 (相机从 y=-5 走到 y=-2, 朝 +Y 看);
    rpy_deg 为欧拉角 XYZ (度), (90, 0, 0) 时三角形平面法向朝 -Y 即正对相机;
    面内自转用独立字段 spin_deg (度, 默认 0), 不影响法向。

    返回 [(props, center, verts), ...], props 含 scale/spot_radius/color/strength。
    """
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    defaults = {"scale": 1.0, "spot_radius": 0.06,
                "color": list(GREEN), "strength": 20.0}
    defaults.update(cfg.get("defaults", {}))

    groups = []
    for g in cfg["groups"]:
        props = dict(defaults)
        props.update({k: v for k, v in g.items()
                      if k in ("scale", "side", "spot_radius",
                               "color", "strength")})
        if "scale" not in props and "side" in props:
            props["scale"] = props["side"]   # 旧配置兼容: side 视作 scale
        props["name"] = g.get("name", f"group_{len(groups)}")
        center = Vector(g["center"])
        rpy = g.get("rpy_deg", [90.0, 0.0, 0.0])
        tilt = Euler(tuple(math.radians(a) for a in rpy)).to_matrix()
        spin = g.get("spin_deg", 0.0)
        props["spin_deg"] = spin
        verts = marker_group_verts(center, tilt, spin, props["scale"])
        groups.append((props, center, verts, tilt))
    return groups

def build_groups(rng, args):
    """程序化生成 args.groups 个光点群 (未给 --config 时的默认布局)。
    返回 [(props, center, [v0,v1,v2]), ...], 与 load_groups_from_config 同构。

    每群 3 个光点在局部平面内构成等边三角形 (外接圆半径 side/sqrt(3)),
    平面法向大致朝 -Y (朝相机), 带随机小倾角; 第二个群 (索引1) 平面
    正对相机 (不加倾角, 仅面内自转); 群中心在相机正前方 y≈5m 参考面
    附近从左到右 (X 负->正) 依次排开, 相邻群中心间距 args.group_spacing,
    群间前后(y)/上下(z) 有明显落差。
    """
    n = args.groups
    groups = []
    # 确定性交错落差: 相邻群前后/上下方向相反, 保证群间落差 >= ~0.3m
    gy_pattern = [0.30, -0.25, 0.15, -0.35, 0.25, -0.15]
    gz_pattern = [0.35, -0.05, -0.40, 0.20, -0.25, 0.45]
    for g in range(n):
        gx = (g - (n - 1) / 2.0) * args.group_spacing + rng.uniform(-0.03, 0.03)
        gy = gy_pattern[g % len(gy_pattern)] + rng.uniform(-0.08, 0.08)
        gz = gz_pattern[g % len(gz_pattern)] + rng.uniform(-0.08, 0.08)
        center = Vector((gx, gy, gz))
        # 三角形平面: 局部 XY -> 旋转使其法向朝 -Y, 加随机小倾角和绕法向自转
        if g == 1:
            # 第二个光点群: 平面正对相机, 仅保留面内自转
            tilt = Euler((math.radians(90), 0.0,
                          rng.uniform(0, math.pi))).to_matrix()
        else:
            tilt = Euler((
                math.radians(90) + rng.uniform(-0.35, 0.35),  # 俯仰倾角
                rng.uniform(-0.35, 0.35),                      # 偏航倾角
                rng.uniform(0, math.pi),                       # 面内自转
            )).to_matrix()
        verts = marker_group_verts(center, tilt, 0.0, args.scale)
        props = {"name": f"group_{g}", "scale": args.scale,
                 "spot_radius": args.spot_radius,
                 "color": list(GREEN), "strength": 20.0}
        groups.append((props, center, verts, tilt))
    return groups


# ---------------------------------------------------------------- labels

def project_bbox(cam, scene, center, radius, pad=2.0):
    """球心投影 + 半径估算包围盒; 完全出画返回 None。"""
    from bpy_extras.object_utils import world_to_camera_view
    w = scene.render.resolution_x
    h = scene.render.resolution_y

    center_w = Vector(center)
    co_cam = cam.matrix_world.inverted() @ center_w
    if co_cam.z > -0.1:
        return None

    ndc = world_to_camera_view(scene, cam, center_w)
    cx_px, cy_px = ndc.x * w, (1.0 - ndc.y) * h

    right = cam.matrix_world.to_quaternion() @ Vector((1, 0, 0))
    ndc_e = world_to_camera_view(scene, cam, center_w + right * radius)
    r_px = abs(ndc_e.x - ndc.x) * w * pad

    x0, x1 = cx_px - r_px, cx_px + r_px
    y0, y1 = cy_px - r_px, cy_px + r_px
    if x1 < 0 or y1 < 0 or x0 > w or y0 > h:
        return None
    return (max(0, x0), max(0, y0), min(w, x1), min(h, y1))


def to_yolo(bbox, res):
    x0, y0, x1, y1 = bbox
    return (0, (x0 + x1) / 2 / res, (y0 + y1) / 2 / res,
            (x1 - x0) / res, (y1 - y0) / res)


# ---------------------------------------------------------------- main

def main():
    args = parse_args()
    args.out = os.path.abspath(args.out)
    if not args.config:
        assert args.groups >= 3, "光点群数量必须 >= 3"
    import random
    rng = random.Random(args.seed)

    duration = (args.dist_start - args.dist_end) / args.speed  # 15s
    n_frames = int(round(duration * args.fps)) + 1
    if args.n > 0:
        n_frames = min(n_frames, args.n)

    img_dir = os.path.join(args.out, "images")
    lbl_dir = os.path.join(args.out, "labels")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)

    clear_scene()
    setup_world()
    setup_render(args)
    setup_glare(bpy.context.scene)
    make_water_volume()
    floor_obj = make_floor()
    cam = make_camera(args.res, lens_from_fov(args.fov_deg))
    scene = bpy.context.scene

    # 光点群布局 (世界系 y≈0 为参考面, 相机从 y=-5 走到 y=-2)
    # 优先从 --config 实例化 (逐群 xyz+rpy), 否则程序化默认布局
    if args.config:
        groups = load_groups_from_config(args.config)
    else:
        groups = build_groups(rng, args)
    assert len(groups) >= 1, "光点群数量必须 >= 1"
    spots = []  # (object, world_position, radius)
    for g, (props, center, verts, tilt) in enumerate(groups):
        for k, v in enumerate(verts):
            if args.light_style == "flashlight":
                sp = make_flashlight(f"G{g}_S{k}", Vector(v), tilt,
                                     props.get("scale", 1.0),
                                     props["strength"], tuple(props["color"]))
            else:
                sp = make_spot(f"G{g}_S{k}", v, props["spot_radius"],
                               color=tuple(props["color"]),
                               strength=props["strength"])
            spots.append((sp, Vector(v), props["spot_radius"]))

    # 相机初始位置: 参考面前方 dist_start 处, 对准群几何中心
    ref_y = 0.0
    aim = Vector((0, ref_y, 0))
    cam.location = (0, ref_y - args.dist_start, 0)
    cam.rotation_euler = (aim - cam.location).to_track_quat("-Z", "Y").to_euler()
    dist_center = (sum((g[1] for g in groups), Vector((0.0, 0.0, 0.0))) / len(groups)
                   if groups else aim)
    dist_meta = D.apply_scene_disturbances(
        args, rng, Vector(cam.location), dist_center, groups, floor_obj=floor_obj
    )
    bpy.context.view_layer.update()

    # 相机轨迹打关键帧 (前进 + 垂直抖动), 供运动模糊采样子帧位置;
    # 前后各多打 1 帧, 保证首末帧在居中快门窗口内也有子帧运动
    # 垂直抖动: 多分量随机正弦叠加, 频率从低/中/高三个分带抽取避免拍频,
    # 幅度/相位由种子随机, 轨迹非周期化
    shake_comps_z = [(rng.uniform(*band), rng.uniform(0.03, 0.08),
                      rng.uniform(0, 2 * math.pi))
                     for band in [(0.5, 1.2), (1.6, 2.6), (3.2, 4.5)]]

    # arc 路线: 相机在所有光点群整体中心周围、半径 3-5m 的圆弧上
    # 方位角正弦往返，始于下限并向上限运动，始终注视整体目标中心。
    if groups:
        mc = sum((g[1] for g in groups), Vector((0.0, 0.0, 0.0))) / len(groups)
    else:
        mc = Vector((0.0, 0.0, 0.0))
    w_d = 2 * math.pi / duration
    w_az = 2 * math.pi * args.az_cycles / duration
    az_r = math.radians(args.az_swing)
    absolute_az = args.az_min is not None or args.az_max is not None
    if absolute_az and (args.az_min is None or args.az_max is None):
        raise ValueError("--az-min 与 --az-max 必须同时提供")
    if absolute_az:
        az_lo = math.radians(min(args.az_min, args.az_max))
        az_hi = math.radians(max(args.az_min, args.az_max))
        az_mid = 0.5 * (az_lo + az_hi)
        az_half = 0.5 * (az_hi - az_lo)
        # phase=0 means the first frame is at az_lo, then moves toward az_hi.
        az_phase = math.radians(args.az_phase) - math.pi / 2.0

    def cam_pose(f):
        t = f / args.fps
        z = sum(a * math.sin(2 * math.pi * fq * t + ph)
                for fq, a, ph in shake_comps_z) + rng.uniform(-0.02, 0.02)
        if args.route == "arc":
            d = args.dist_base + args.dist_swing * math.sin(w_d * t)
            if absolute_az:
                az = az_mid + az_half * math.sin(w_az * t + az_phase)
            else:
                az = az_r * math.sin(w_az * t + math.radians(args.az_phase))
            return mc + Vector((d * math.sin(az), -d * math.cos(az), z))
        dist = min(max(args.dist_start - args.speed * t, args.dist_end),
                   args.dist_start)
        x = args.shake_amp_x * math.sin(2 * math.pi * args.shake_freq_x * t
                                        + 1.1) + rng.uniform(-0.01, 0.01)
        if args.lateral_amp > 0:   # 左-右横移 (先向左), 偏航由注视跟踪补偿
            x -= args.lateral_amp * math.sin(
                2 * math.pi * args.lateral_freq * t + args.lateral_phase)
        return Vector((x, ref_y - dist, z))

    # tangent 航向: 航向 = 轨迹切线 (水平面内解析速度, 不含随机抖动噪声),
    # 机器人朝运动方向转弯, 不做注视补偿
    def cam_heading(f):
        t = f / args.fps
        raw_d = args.dist_start - args.speed * t
        vy = args.speed if raw_d >= args.dist_end else 0.0
        if args.lateral_amp > 0:
            # 只反映有意的 S 曲线, 不含高频抖动 (抖动是振动不是路径)
            vx = -args.lateral_amp * 2 * math.pi * args.lateral_freq * \
                math.cos(2 * math.pi * args.lateral_freq * t + args.lateral_phase)
        return Vector((vx, vy, 0.0))

    for f in range(-1, n_frames + 2):
        pose = cam_pose(f)
        cam.location = pose
        cam.keyframe_insert("location", frame=f + 1)
        if args.route == "arc":
            cam.rotation_euler = (mc - pose).to_track_quat(
                "-Z", "Y").to_euler()
            cam.keyframe_insert("rotation_euler", frame=f + 1)
        elif args.heading == "tangent" and args.lateral_amp > 0:
            # padding 帧航向钳制到 [0, n_frames], 避免首尾樁向突变模糊
            cam.rotation_euler = cam_heading(
                min(max(f, 0), n_frames)).to_track_quat(
                "-Z", "Y").to_euler()
            cam.keyframe_insert("rotation_euler", frame=f + 1)
        elif args.lateral_amp > 0:
            # 注视跟踪: 横移时偏航/俯仰跟随场景中心, 光点群保持在视场内
            cam.rotation_euler = (aim - pose).to_track_quat(
                "-Z", "Y").to_euler()
            cam.keyframe_insert("rotation_euler", frame=f + 1)

    # meta: 记录布局真值
    meta = {
        "fps": args.fps, "speed_mps": args.speed,
        "dist_start_m": args.dist_start, "dist_end_m": args.dist_end,
        "duration_s": duration, "n_frames": n_frames, "res": args.res,
        "config_file": args.config or None,
        "cam_shake_z_components": [
            {"freq_hz": round(fq, 3), "amp_m": round(a, 4),
             "phase_rad": round(ph, 3)} for fq, a, ph in shake_comps_z
        ],
        "cam_shake_x_amp_m": args.shake_amp_x,
        "cam_shake_x_freq_hz": args.shake_freq_x,
        "cam_lateral_amp_m": args.lateral_amp,
        "cam_lateral_freq_hz": args.lateral_freq,
        "cam_lateral_phase_rad": args.lateral_phase,
        "cam_track": ("tangent" if args.heading == "tangent"
                      else "aim_center" if args.lateral_amp > 0 else "fixed"),
        "marker_template": "scalene_v2",
        "marker_local_verts_m": [[0.100, 0.300, 0.0],
                                 [0.245, -0.300, 0.0],
                                 [-0.245, -0.300, 0.0]],
        "marker_user_verts_m": [[0.100, -0.300, 0.0],
                                [-0.245, 0.300, 0.0],
                                [0.245, 0.300, 0.0]],
        "route": args.route,
        "light_style": args.light_style,
        "dist_base_m": args.dist_base, "dist_swing_m": args.dist_swing,
        "az_swing_deg": args.az_swing, "az_cycles": args.az_cycles,
        "az_min_deg": min(args.az_min, args.az_max) if absolute_az else None,
        "az_max_deg": max(args.az_min, args.az_max) if absolute_az else None,
        "arc_center": list(mc),
        "arc_direction": "camera_azimuth_deg; 0=front(-Y), +90=+X",
        "fov_deg": args.fov_deg,
        "fx_px": round((args.res / 2.0) / math.tan(math.radians(args.fov_deg / 2.0)), 2),
        "motion_blur": True,
        "disturbance": dist_meta,
        "n_groups": len(groups), "spots_per_group": 3,
        "groups": [
            {"name": props["name"], "center": list(center),
             "scale": props["scale"], "spot_radius": props["spot_radius"],
             "spin_deg": props.get("spin_deg", 0.0),
             "color": props["color"], "strength": props["strength"],
             "verts": [list(v) for v in verts]}
            for props, center, verts, tilt in groups
        ],
    }
    with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    # 逐帧: 相机匀速靠近 + 垂直抖动 (朝向固定, 对准光点群中心)
    for frame in range(n_frames):
        scene.frame_set(frame + 1)
        bpy.context.view_layer.update()
        dist = (cam.location - mc).length

        labels = []
        for sp, pos, radius in spots:
            bbox = project_bbox(cam, scene, pos, radius)
            if bbox is not None:
                labels.append(to_yolo(bbox, args.res))

        stem = f"{frame:06d}"
        scene.render.filepath = os.path.join(img_dir, stem + ".png")
        bpy.ops.render.render(write_still=True)

        with open(os.path.join(lbl_dir, stem + ".txt"), "w") as f:
            for (cls, cx, cy, bw, bh) in labels:
                f.write(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
        print(f"[gen] frame {stem}: dist={dist:.2f}m, {len(labels)} spots",
              flush=True)

    print(f"[done] {n_frames} frames -> {args.out}", flush=True)


if __name__ == "__main__":
    main()









