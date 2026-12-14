# -*- coding: utf-8 -*-
import os, sys, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "simulator"))
from mathutils import Euler, Vector
import blender_triangle_approach as B

center = Vector((0.0, -0.25, -0.05))
tilt = Euler((math.radians(90), 0, 0)).to_matrix()
verts = B.marker_group_verts(center, tilt, 0.0, 1.0)
print('DBG verts:', [tuple(round(c, 3) for c in v) for v in verts])
e1 = verts[1] - verts[0]
e2 = verts[2] - verts[0]
n = e1.cross(e2)
print('DBG RH-normal world:', (round(n.x, 4), round(n.y, 4), round(n.z, 4)))
