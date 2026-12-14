# -*- coding: utf-8 -*-
"""Underwater reflection and backlight disturbance builders for Blender simulator.

Constructs physically motivated disturbances modeled after real indoor pool
recordings (``videos/real/data_01..03.mp4``) for both sequence generation
(``blender_triangle_approach.py``) and randomized dataset generation
(``blender_dataset_gen.py``):

1. **Backlit pool viewing window** (``pool_window``):
   Glowing cyan-white rectangular glass pane(s) behind the target markers with
   dark structural mullions/bars and an area backlight that scatters hazy glare
   through the water volume.
2. **Overhead / wall blue-white spotlights** (``ceiling_lights``):
   Scattered blue, cyan-white, and occasional amber-orange point light fixtures
   in the upper/side background.
3. **Water-surface mirror & total-internal-reflection ghosts** (``water_surface``):
   Rippled glossy water surface above the markers plus physically reflected
   (unlabeled!) mirror ghosts of marker LEDs and windows.
4. **Wet glossy pool floor reflections** (``floor_reflection``):
   Low-roughness rippled pool floor + EEVEE raytracing + real green point lights
   at marker positions casting elongated shimmering green floor streaks.
5. **Metallic / acrylic specular glints & backlit haze** (``wall_glint``,
   ``backlight_haze``):
   Grazing specular rails/streaks and uneven volumetric backlight scattering.

All distractor objects are strictly excluded from YOLO ground-truth labels so
trained detectors and downstream spot filters learn to ignore them.
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Sequence, Tuple

import bpy
from mathutils import Euler, Matrix, Vector


DISTURBANCE_MODES = ("none", "light", "realistic", "heavy", "random")


def add_disturbance_args(parser) -> None:
    """Attach common disturbance CLI options to an ``argparse.ArgumentParser``."""
    g = parser.add_argument_group("disturbances (反光与背光干扰)")
    g.add_argument(
        "--disturbance",
        type=str,
        default="none",
        choices=DISTURBANCE_MODES,
        help=(
            "干扰预设: none=关闭(默认兼容旧脚本), light=轻度反光/背光, "
            "realistic=拟真水池(池窗背光+蓝顶灯+水面镜像+池底反光), "
            "heavy=强干扰压力测试, random=逐帧随机组合(推荐用于训练集生成)"
        ),
    )
    g.add_argument(
        "--disturbance-strength",
        type=float,
        default=1.0,
        help="干扰整体强度缩放系数 (默认 1.0, 推荐范围 0.5~1.8)",
    )
    g.add_argument(
        "--no-backlight-window",
        action="store_true",
        help="禁用背光池窗干扰",
    )
    g.add_argument(
        "--no-ceiling-lights",
        action="store_true",
        help="禁用顶部/壁面蓝白点光源干扰",
    )
    g.add_argument(
        "--no-water-surface",
        action="store_true",
        help="禁用水面镜面反射与光点倒影干扰",
    )
    g.add_argument(
        "--no-floor-reflection",
        action="store_true",
        help="禁用湿滑池底拉长绿光反光干扰",
    )
    g.add_argument(
        "--no-wall-glint",
        action="store_true",
        help="禁用侧壁金属/亚克力反光条纹干扰",
    )
    g.add_argument(
        "--no-backlight-haze",
        action="store_true",
        help="禁用体积散射背光雾效",
    )


def resolve_disturbance_plan(args, rng: random.Random) -> Dict[str, object]:
    """Resolve CLI options and preset mode into concrete per-scene switches."""
    mode = getattr(args, "disturbance", "none") or "none"
    strength = max(0.0, float(getattr(args, "disturbance_strength", 1.0)))

    if mode == "none" or strength <= 0.0:
        return {
            "mode": "none",
            "strength": 0.0,
            "pool_window": False,
            "ceiling_lights": False,
            "water_surface": False,
            "floor_reflection": False,
            "wall_glint": False,
            "backlight_haze": False,
        }

    if mode == "light":
        plan = {
            "mode": "light",
            "strength": 0.65 * strength,
            "pool_window": rng.random() < 0.45,
            "ceiling_lights": rng.random() < 0.65,
            "water_surface": rng.random() < 0.40,
            "floor_reflection": True,
            "wall_glint": rng.random() < 0.30,
            "backlight_haze": rng.random() < 0.60,
        }
    elif mode == "realistic":
        plan = {
            "mode": "realistic",
            "strength": 1.0 * strength,
            "pool_window": True,
            "ceiling_lights": True,
            "water_surface": True,
            "floor_reflection": True,
            "wall_glint": rng.random() < 0.55,
            "backlight_haze": True,
        }
    elif mode == "heavy":
        plan = {
            "mode": "heavy",
            "strength": 1.45 * strength,
            "pool_window": True,
            "ceiling_lights": True,
            "water_surface": True,
            "floor_reflection": True,
            "wall_glint": True,
            "backlight_haze": True,
        }
    else:  # "random": varied per-frame mix ideal for training generalization
        tier = rng.random()
        if tier < 0.12:
            # Keep ~12% nearly clean frames (mild floor only) so clean scenes stay sharp
            plan = {
                "mode": "random_clean",
                "strength": 0.5 * strength,
                "pool_window": False,
                "ceiling_lights": False,
                "water_surface": False,
                "floor_reflection": rng.random() < 0.5,
                "wall_glint": False,
                "backlight_haze": False,
            }
        else:
            s_mult = rng.uniform(0.65, 1.45) * strength
            plan = {
                "mode": "random",
                "strength": s_mult,
                "pool_window": rng.random() < 0.72,
                "ceiling_lights": rng.random() < 0.78,
                "water_surface": rng.random() < 0.68,
                "floor_reflection": rng.random() < 0.85,
                "wall_glint": rng.random() < 0.50,
                "backlight_haze": rng.random() < 0.70,
            }

    if getattr(args, "no_backlight_window", False):
        plan["pool_window"] = False
    if getattr(args, "no_ceiling_lights", False):
        plan["ceiling_lights"] = False
    if getattr(args, "no_water_surface", False):
        plan["water_surface"] = False
    if getattr(args, "no_floor_reflection", False):
        plan["floor_reflection"] = False
    if getattr(args, "no_wall_glint", False):
        plan["wall_glint"] = False
    if getattr(args, "no_backlight_haze", False):
        plan["backlight_haze"] = False
    return plan


# ---------------------------------------------------------------- helpers


def _camera_basis(cam_loc: Vector, target: Vector) -> Tuple[Vector, Vector, Vector]:
    """Return orthonormal ``(forward, right, up)`` from camera toward target."""
    fwd = Vector(target) - Vector(cam_loc)
    if fwd.length < 1e-4:
        fwd = Vector((0.0, 1.0, 0.0))
    else:
        fwd.normalize()
    world_up = Vector((0.0, 0.0, 1.0))
    right = fwd.cross(world_up)
    if right.length < 1e-4:
        right = Vector((1.0, 0.0, 0.0))
    else:
        right.normalize()
    up = right.cross(fwd).normalized()
    return fwd, right, up


def _enable_eevee_reflections(scene) -> None:
    """Enable raytraced reflections safely across Blender 4.2-5.2 EEVEE."""
    eevee = getattr(scene, "eevee", None)
    if eevee is None:
        return
    for attr, val in (
        ("use_raytracing", True),
        ("use_ssr", True),
        ("use_ssr_refraction", False),
    ):
        if hasattr(eevee, attr):
            try:
                setattr(eevee, attr, val)
            except Exception:
                pass


def _make_emission_material(
    name: str,
    color: Tuple[float, float, float],
    strength: float,
    noise_scale: float = 0.0,
    noise_contrast: float = 0.0,
):
    """Create an emissive material with optional subtle spatial variation."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*color, 1.0)
    if noise_scale > 0.0 and noise_contrast > 0.0:
        tex_coord = nt.nodes.new("ShaderNodeTexCoord")
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = noise_scale
        noise.inputs["Detail"].default_value = 3.0
        noise.inputs["Roughness"].default_value = 0.55
        map_r = nt.nodes.new("ShaderNodeMapRange")
        map_r.inputs["From Min"].default_value = 0.25
        map_r.inputs["From Max"].default_value = 0.78
        map_r.inputs["To Min"].default_value = max(0.15, strength * (1.0 - noise_contrast))
        map_r.inputs["To Max"].default_value = strength * (1.0 + noise_contrast * 0.5)
        nt.links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])
        nt.links.new(noise.outputs["Fac"], map_r.inputs["Value"])
        nt.links.new(map_r.outputs["Result"], em.inputs["Strength"])
    else:
        em.inputs["Strength"].default_value = strength
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def _make_dark_structural_material(name: str, roughness: float = 0.45):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.008, 0.014, 0.018, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.25
    bsdf.inputs["Roughness"].default_value = roughness
    return mat


def _place_box(
    name: str,
    location: Vector,
    size_xyz: Tuple[float, float, float],
    rot_mat: Matrix,
    mat,
    cast_shadow: bool = False,
):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=tuple(location))
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = (size_xyz[0], size_xyz[1], size_xyz[2])
    obj.rotation_euler = rot_mat.to_euler()
    bpy.ops.object.transform_apply(scale=True)
    obj.data.materials.append(mat)
    if hasattr(obj, "visible_shadow"):
        obj.visible_shadow = cast_shadow
    return obj


def _place_plane(
    name: str,
    location: Vector,
    width: float,
    height: float,
    rot_mat: Matrix,
    mat,
):
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=tuple(location))
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = (width, height, 1.0)
    obj.rotation_euler = rot_mat.to_euler()
    bpy.ops.object.transform_apply(scale=True)
    obj.data.materials.append(mat)
    if hasattr(obj, "visible_shadow"):
        obj.visible_shadow = False
    return obj


def _facing_rot_matrix(right: Vector, up: Vector, normal_toward_cam: Vector) -> Matrix:
    """Build 3x3 rotation matrix whose local +X=right, +Y=up, +Z=normal_toward_cam."""
    return Matrix((
        (right.x, up.x, normal_toward_cam.x),
        (right.y, up.y, normal_toward_cam.y),
        (right.z, up.z, normal_toward_cam.z),
    ))


# ---------------------------------------------------------------- builders


def upgrade_floor_with_reflections(
    floor_obj,
    groups: Sequence[Tuple[dict, Vector, Sequence[Vector], object]],
    rng: random.Random,
    strength: float = 1.0,
) -> dict:
    """Turn the matte seabed into a wet glossy rippled pool floor lit by LEDs."""
    scene = bpy.context.scene
    _enable_eevee_reflections(scene)

    floor_z = rng.uniform(-1.95, -1.45)
    if floor_obj is not None:
        floor_obj.location.z = floor_z
        mat = bpy.data.materials.new("WetPoolFloorMat")
        mat.use_nodes = True
        nt = mat.node_tree
        bsdf = nt.nodes["Principled BSDF"]
        bsdf.inputs["Base Color"].default_value = (
            rng.uniform(0.003, 0.008),
            rng.uniform(0.008, 0.017),
            rng.uniform(0.010, 0.020),
            1.0,
        )
        rough = max(0.18, min(0.45, rng.uniform(0.24, 0.38) / max(0.6, math.sqrt(strength))))
        bsdf.inputs["Roughness"].default_value = rough
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = min(0.80, 0.52 * strength)

        # Rippled tile/water-caustic normal perturbation elongates reflections vertically
        tc = nt.nodes.new("ShaderNodeTexCoord")
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = rng.uniform(3.2, 6.8)
        noise.inputs["Detail"].default_value = 4.0
        noise.inputs["Roughness"].default_value = 0.55
        noise.inputs["Distortion"].default_value = rng.uniform(0.2, 0.7)
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = rng.uniform(0.12, 0.26)
        bump.inputs["Distance"].default_value = 0.08
        nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
        nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

        floor_obj.data.materials.clear()
        floor_obj.data.materials.append(mat)
    else:
        rough = 0.30

    # Attach real Blender green POINT lights at LED positions so EEVEE casts
    # authentic shimmering elongated green light streaks on the wet pool floor.
    n_lights = 0
    for gi, (props, _center, verts, _tilt) in enumerate(groups):
        col = tuple(props.get("color", (0.05, 1.0, 0.15)))
        for k, v in enumerate(verts):
            ldata = bpy.data.lights.new(f"DistFloorLight_G{gi}_S{k}", type="POINT")
            ldata.color = col
            ldata.energy = rng.uniform(12.0, 24.0) * strength
            ldata.shadow_soft_size = rng.uniform(0.08, 0.16)
            lobj = bpy.data.objects.new(f"DistFloorLight_G{gi}_S{k}", ldata)
            lobj.location = tuple(Vector(v))
            scene.collection.objects.link(lobj)
            n_lights += 1

    return {
        "floor_z": round(floor_z, 3),
        "roughness": round(rough, 3),
        "point_lights": n_lights,
    }


def add_backlit_pool_window(
    cam_loc: Vector,
    target: Vector,
    rng: random.Random,
    strength: float = 1.0,
) -> dict:
    """Add a realistic bright cyan backlit pool viewing window behind targets.

    Matches the rectangular glowing cyan glass panes with dark structural
    mullions seen behind the LEDs in ``videos/real/data_01..03.mp4``.
    """
    fwd, right, up = _camera_basis(cam_loc, target)
    # Slight roll tilt (up to +/-12 deg) like underwater camera roll in real footage
    roll_rad = math.radians(rng.uniform(-10.0, 10.0))
    cs, sn = math.cos(roll_rad), math.sin(roll_rad)
    w_right = (right * cs + up * sn).normalized()
    w_up = (-right * sn + up * cs).normalized()
    rot_mat = _facing_rot_matrix(w_right, w_up, -fwd)

    depth_behind = rng.uniform(2.2, 4.6)
    lat_off = rng.uniform(-1.1, 1.1)
    vert_off = rng.uniform(-0.25, 0.55)
    win_center = Vector(target) + fwd * depth_behind + right * lat_off + up * vert_off

    win_w = rng.uniform(1.6, 3.2)
    win_h = rng.uniform(0.55, 1.05)
    stacked = rng.random() < 0.70  # Two stacked glass panes (window + upper reflection/pane)

    # Cyan-white backlit glass color closely matching pool observation windows
    # Kept moderate so Fog Glow preserves cyan hue & dark mullions without blinding white washout
    cyan_col = (
        rng.uniform(0.08, 0.24),
        rng.uniform(0.72, 0.92),
        rng.uniform(0.90, 1.00),
    )
    win_strength = rng.uniform(0.85, 2.05) * strength
    glass_mat = _make_emission_material(
        "DistPoolWindowGlass",
        color=cyan_col,
        strength=win_strength,
        noise_scale=2.2,
        noise_contrast=0.32,
    )
    frame_mat = _make_dark_structural_material("DistPoolWindowFrame", roughness=0.55)

    panes_meta = []
    pane_offsets = [0.0]
    if stacked:
        gap = rng.uniform(0.14, 0.28)
        pane_offsets.append(win_h + gap)

    for pi, dz in enumerate(pane_offsets):
        pc = win_center + w_up * dz
        p_h = win_h * (1.0 if pi == 0 else rng.uniform(0.75, 1.05))
        p_mat = glass_mat if pi == 0 else _make_emission_material(
            f"DistPoolWindowGlass_{pi}",
            color=cyan_col,
            strength=win_strength * rng.uniform(0.65, 1.00),
            noise_scale=2.8,
            noise_contrast=0.35,
        )
        _place_plane(f"DistPoolWindowPane_{pi}", pc, win_w, p_h, rot_mat, p_mat)
        panes_meta.append({"center": [round(v, 3) for v in pc], "w": round(win_w, 2), "h": round(p_h, 2)})

        # Dark perimeter bezel + internal vertical/horizontal mullions slightly in front
        bar_front = pc - fwd * 0.04
        bar_thick = rng.uniform(0.045, 0.085)
        n_vbars = rng.randint(2, 4)
        for bi in range(n_vbars):
            u = -0.5 + (bi + 1) / (n_vbars + 1) + rng.uniform(-0.04, 0.04)
            _place_box(
                f"DistWinVBar_{pi}_{bi}",
                bar_front + w_right * (u * win_w),
                (bar_thick, p_h * 1.02, 0.03),
                rot_mat,
                frame_mat,
            )
        # Optional horizontal crossbar across the pane
        if rng.random() < 0.75:
            hv = rng.uniform(-0.22, 0.22) * p_h
            _place_box(
                f"DistWinHBar_{pi}",
                bar_front + w_up * hv,
                (win_w * 1.02, bar_thick * 0.95, 0.03),
                rot_mat,
                frame_mat,
            )

    # Soft cyan Area light right in front of the window for subtle backlit water haze
    ldata = bpy.data.lights.new("DistPoolWindowArea", type="AREA")
    ldata.shape = "RECTANGLE"
    ldata.size = win_w
    ldata.size_y = win_h * (1.8 if stacked else 1.0)
    ldata.color = cyan_col
    ldata.energy = rng.uniform(4.5, 14.0) * strength
    lobj = bpy.data.objects.new("DistPoolWindowArea", ldata)
    lobj.location = tuple(win_center - fwd * 0.08 + w_up * (0.4 * win_h if stacked else 0.0))
    lobj.rotation_euler = (-fwd).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.collection.objects.link(lobj)

    return {
        "depth_behind_m": round(depth_behind, 2),
        "panes": panes_meta,
        "strength": round(win_strength, 2),
    }


def add_ceiling_spotlights(
    cam_loc: Vector,
    target: Vector,
    rng: random.Random,
    strength: float = 1.0,
) -> dict:
    """Add scattered blue/cyan-white/amber overhead & background spotlights."""
    fwd, right, up = _camera_basis(cam_loc, target)
    n_lamps = rng.randint(4, 11)
    lamp_positions = []

    for i in range(n_lamps):
        depth = rng.uniform(1.8, 5.8)
        lat = rng.uniform(-3.2, 3.2)
        elev = rng.uniform(-0.2, 2.2)
        pos = Vector(target) + fwd * depth + right * lat + up * elev
        radius = rng.uniform(0.032, 0.085)

        kind = rng.random()
        if kind < 0.62:
            # Blue pool wall/ceiling LEDs (dominant distractor in data_01..03)
            col = (rng.uniform(0.10, 0.28), rng.uniform(0.22, 0.52), 1.0)
            em_str = rng.uniform(10.0, 28.0) * strength
        elif kind < 0.88:
            # Cool cyan-white overhead halogen/LED
            col = (rng.uniform(0.55, 0.85), rng.uniform(0.82, 0.98), 1.0)
            em_str = rng.uniform(8.0, 22.0) * strength
        else:
            # Occasional warm orange-amber pool fixture
            col = (1.0, rng.uniform(0.32, 0.56), rng.uniform(0.05, 0.14))
            em_str = rng.uniform(10.0, 24.0) * strength

        bpy.ops.mesh.primitive_uv_sphere_add(
            segments=16, ring_count=8, radius=radius, location=tuple(pos)
        )
        lamp = bpy.context.active_object
        lamp.name = f"DistCeilingLamp_{i}"
        lamp.data.materials.append(
            _make_emission_material(f"DistCeilingLampMat_{i}", col, em_str)
        )
        if hasattr(lamp, "visible_shadow"):
            lamp.visible_shadow = False
        lamp_positions.append([round(v, 2) for v in pos])

    return {"count": n_lamps, "positions": lamp_positions}


def add_water_surface_reflection(
    groups: Sequence[Tuple[dict, Vector, Sequence[Vector], object]],
    rng: random.Random,
    strength: float = 1.0,
) -> dict:
    """Add rippled water surface plane + physical TIR mirror ghosts (unlabeled!).

    Places a rippled glossy/translucent water surface above the markers and
    synthesizes physically reflected virtual LED ghosts at
    ``z_mirror = 2 * z_surface - z`` with ripple perturbation and attenuated
    brightness. Because these emitters are NOT added to the label list, YOLO
    and downstream mirror filters are tested/trained to reject them.
    """
    _enable_eevee_reflections(bpy.context.scene)

    max_z = max((v.z for _, _, verts, _ in groups for v in verts), default=0.5)
    z_surface = max_z + rng.uniform(0.55, 1.25)

    # Rippled translucent glossy water-air interface plane
    bpy.ops.mesh.primitive_plane_add(size=40.0, location=(0.0, 4.0, z_surface))
    surf = bpy.context.active_object
    surf.name = "DistWaterSurface"
    mat = bpy.data.materials.new("DistWaterSurfaceMat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    mix = nt.nodes.new("ShaderNodeMixShader")
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    tr.inputs["Color"].default_value = (0.78, 0.90, 0.92, 1.0)
    glossy = nt.nodes.new("ShaderNodeBsdfGlossy")
    glossy.inputs["Color"].default_value = (0.08, 0.24, 0.28, 1.0)
    glossy.inputs["Roughness"].default_value = rng.uniform(0.08, 0.18)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = rng.uniform(4.2, 8.2)
    noise.inputs["Detail"].default_value = 3.5
    noise.inputs["Distortion"].default_value = 0.45
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = rng.uniform(0.08, 0.18)
    bump.inputs["Distance"].default_value = 0.05
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], glossy.inputs["Normal"])
    mix.inputs["Fac"].default_value = rng.uniform(0.14, 0.26)
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(glossy.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    surf.data.materials.append(mat)
    if hasattr(surf, "visible_shadow"):
        surf.visible_shadow = False

    # Physical total-internal-reflection virtual mirror emitters (unlabeled!)
    mirror_count = 0
    atten = rng.uniform(0.18, 0.42) * min(1.30, strength)
    for gi, (props, _center, verts, _tilt) in enumerate(groups):
        col = tuple(props.get("color", (0.05, 1.0, 0.15)))
        # Slightly shift tint toward cyan-green like real water-surface TIR
        m_col = (
            min(1.0, col[0] * 1.10),
            col[1],
            min(1.0, col[2] + 0.12),
        )
        m_strength = float(props.get("strength", 20.0)) * atten
        base_r = float(props.get("spot_radius", 0.06))
        for k, v in enumerate(verts):
            mv = Vector((
                v.x + rng.uniform(-0.04, 0.04),
                v.y + rng.uniform(-0.03, 0.03),
                2.0 * z_surface - v.z + rng.uniform(-0.03, 0.03),
            ))
            bpy.ops.mesh.primitive_uv_sphere_add(
                segments=16, ring_count=8, radius=base_r * rng.uniform(0.95, 1.30),
                location=tuple(mv),
            )
            mobj = bpy.context.active_object
            mobj.name = f"DistMirrorSpot_G{gi}_S{k}"
            # Water-wave stretch along horizontal/vertical axis
            mobj.scale = (rng.uniform(1.15, 1.85), 1.0, rng.uniform(0.55, 0.95))
            bpy.ops.object.transform_apply(scale=True)
            mobj.data.materials.append(
                _make_emission_material(f"DistMirrorMat_G{gi}_S{k}", m_col, m_strength)
            )
            if hasattr(mobj, "visible_shadow"):
                mobj.visible_shadow = False
            mirror_count += 1

    return {
        "z_surface": round(z_surface, 3),
        "mirror_spots": mirror_count,
        "attenuation": round(atten, 3),
    }


def add_wall_glints_and_haze(
    cam_loc: Vector,
    target: Vector,
    rng: random.Random,
    enable_glint: bool,
    enable_haze: bool,
    strength: float = 1.0,
) -> dict:
    """Add metallic/acrylic grazing glint streaks and volumetric backlight haze."""
    fwd, right, up = _camera_basis(cam_loc, target)
    rot_mat = _facing_rot_matrix(right, up, -fwd)
    info: Dict[str, object] = {}

    if enable_haze:
        scene = bpy.context.scene
        if scene.world and scene.world.use_nodes and "Background" in scene.world.node_tree.nodes:
            bg = scene.world.node_tree.nodes["Background"]
            # Raise ambient teal-blue underwater background slightly for backlit veil
            haze_lvl = rng.uniform(0.004, 0.011) * min(1.4, strength)
            bg.inputs["Color"].default_value = (
                haze_lvl * 0.35,
                haze_lvl * 1.10,
                haze_lvl * 1.45,
                1.0,
            )
            bg.inputs["Strength"].default_value = 1.0
        # Back-side volumetric sun/area light creating subtle forward scattering glow
        ldata = bpy.data.lights.new("DistBacklightHaze", type="AREA")
        ldata.size = rng.uniform(3.0, 6.0)
        ldata.color = (
            rng.uniform(0.14, 0.32),
            rng.uniform(0.68, 0.90),
            1.0,
        )
        ldata.energy = rng.uniform(6.0, 22.0) * strength
        lobj = bpy.data.objects.new("DistBacklightHaze", ldata)
        lobj.location = tuple(
            Vector(target) + fwd * rng.uniform(4.0, 6.5)
            + right * rng.uniform(-1.5, 1.5)
            + up * rng.uniform(0.5, 2.2)
        )
        lobj.rotation_euler = (Vector(cam_loc) - lobj.location).to_track_quat("-Z", "Y").to_euler()
        bpy.context.scene.collection.objects.link(lobj)
        info["haze_energy"] = round(ldata.energy, 1)

    if enable_glint:
        n_streaks = rng.randint(1, 3)
        glint_meta = []
        for i in range(n_streaks):
            side = rng.choice((-1.0, 1.0))
            pos = (
                Vector(target)
                + fwd * rng.uniform(1.2, 4.2)
                + right * (side * rng.uniform(1.1, 2.6))
                + up * rng.uniform(-1.1, 1.0)
            )
            # Elongated metallic / acrylic specular streak (ratio 6:1 to 18:1)
            vertical = rng.random() < 0.65
            w_s = rng.uniform(0.015, 0.035) if vertical else rng.uniform(0.25, 0.70)
            h_s = rng.uniform(0.30, 0.85) if vertical else rng.uniform(0.015, 0.035)
            col = (
                rng.uniform(0.08, 0.25),
                rng.uniform(0.75, 1.00),
                rng.uniform(0.35, 0.85),
            )
            em_str = rng.uniform(2.5, 8.5) * strength
            mat = _make_emission_material(
                f"DistWallGlintMat_{i}",
                color=col,
                strength=em_str,
                noise_scale=5.0,
                noise_contrast=0.45,
            )
            _place_plane(f"DistWallGlint_{i}", pos, w_s, h_s, rot_mat, mat)
            glint_meta.append({"pos": [round(v, 2) for v in pos], "w": round(w_s, 3), "h": round(h_s, 3)})
        info["glints"] = glint_meta

    return info


# ---------------------------------------------------------------- entry point


def apply_scene_disturbances(
    args,
    rng: random.Random,
    cam_loc: Vector,
    target: Vector,
    groups: Sequence[Tuple[dict, Vector, Sequence[Vector], object]],
    floor_obj=None,
) -> Dict[str, object]:
    """Build all enabled reflection & backlight disturbances in the active scene.

    Returns a JSON-serializable metadata dictionary summarizing what was added.
    """
    plan = resolve_disturbance_plan(args, rng)
    if plan["mode"] == "none":
        return {"mode": "none"}

    strength = float(plan["strength"])
    meta: Dict[str, object] = {
        "mode": plan["mode"],
        "strength": round(strength, 3),
        "enabled": {
            k: bool(plan[k])
            for k in (
                "pool_window",
                "ceiling_lights",
                "water_surface",
                "floor_reflection",
                "wall_glint",
                "backlight_haze",
            )
        },
    }

    if plan["floor_reflection"]:
        meta["floor_reflection"] = upgrade_floor_with_reflections(
            floor_obj, groups, rng, strength=strength
        )
    if plan["pool_window"]:
        meta["pool_window"] = add_backlit_pool_window(
            cam_loc, target, rng, strength=strength
        )
    if plan["ceiling_lights"]:
        meta["ceiling_lights"] = add_ceiling_spotlights(
            cam_loc, target, rng, strength=strength
        )
    if plan["water_surface"] and groups:
        meta["water_surface"] = add_water_surface_reflection(
            groups, rng, strength=strength
        )
    if plan["wall_glint"] or plan["backlight_haze"]:
        meta["glint_and_haze"] = add_wall_glints_and_haze(
            cam_loc,
            target,
            rng,
            enable_glint=bool(plan["wall_glint"]),
            enable_haze=bool(plan["backlight_haze"]),
            strength=strength,
        )
    return meta
