import math
import os
import sys

import bpy

_DEBUG_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_DEBUG_DIR), "simulator"))
import blender_triangle_approach as B

args = type("RenderArgs", (), {
    "engine": "BLENDER_EEVEE", "res": 256, "fps": 30, "samples": 1
})()
B.clear_scene()
B.setup_world()
B.setup_render(args)

front = B.make_camera(args.res)
front.location = (0.0, 5.0, 0.0)
front.rotation_euler = (-math.pi / 2, 0.0, 0.0)  # look -Y

back = B.make_camera(args.res)
back.location = (0.0, -5.0, 0.0)
back.rotation_euler = (math.pi / 2, 0.0, 0.0)   # look +Y

B.make_spot(
    "DirectionalProbe", (0.0, 0.0, 0.0), 0.12,
    color=(0.05, 1.0, 0.15), strength=20.0,
    cam=front, beam_half_angle_deg=18.0,
)
bpy.context.view_layer.update()
for label, camera in (("front", front), ("back", back)):
    bpy.context.scene.camera = camera
    bpy.context.view_layer.update()
    bpy.context.scene.render.filepath = os.path.join(_DEBUG_DIR, "_probe_directionality_verify_" + label + ".png")
    bpy.ops.render.render(write_still=True)
