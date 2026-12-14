import math, os, sys
import bpy
from mathutils import Vector
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "simulator"))
import blender_triangle_approach as B
B.clear_scene()
front = B.make_camera(256); front.location=(0,5,0); front.rotation_euler=(0,0,0)
back = B.make_camera(256); back.location=(0,-5,0); back.rotation_euler=(0,0,math.pi)
sp = B.make_spot("P",(0,0,0),.12,cam=front,strength=20)
bpy.context.view_layer.update()
dg=bpy.context.evaluated_depsgraph_get()
e=sp.evaluated_get(dg)
nz=e.matrix_world.to_3x3() @ e.data.polygons[0].normal
for name,c in (("front",front),("back",back)):
    view=c.matrix_world.to_3x3() @ Vector((0,0,-1))
    tocam=(c.matrix_world.translation-sp.matrix_world.translation).normalized()
    print(name,"camloc",tuple(c.matrix_world.translation),"view",tuple(view),"tocam",tuple(tocam),"dotview",view.dot(nz),"dotto",tocam.dot(nz))
print("obj_normal",tuple(nz),"constraint",sp.constraints[0].track_axis)
