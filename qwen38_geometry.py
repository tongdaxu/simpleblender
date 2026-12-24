"""Standalone Blender helpers embedded in the generated script."""
import bpy
import math
from math import sin, cos, tau

_sx, _sz = _frame_scale
_palette = {}


def point(x, y, d):
    return ((x-128)*_sx, d, (128-y)*_sz)


def material(color):
    if isinstance(color, bpy.types.Material):
        return color
    if isinstance(color, str):
        s = color.lstrip('#')
        if len(s) == 3:
            s = ''.join(c*2 for c in s)
        color = tuple(int(s[i:i+2],16) for i in (0,2,4))
    rgb = tuple(color[:3])
    if rgb not in _palette:
        mat = bpy.data.materials.new('RGB ' + str(rgb))
        scale = 255 if max(rgb)>1 else 1
        mat.diffuse_color = tuple((v/scale)**2.2 for v in rgb)+(1,)
        _palette[rgb] = mat
    return _palette[rgb]


def mesh(name, verts, faces, color):
    data = bpy.data.meshes.new(name)
    data.from_pydata(verts, [], faces)
    data.update()
    ob = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(ob)
    data.materials.append(material(color))
    return ob


def rings(name, rows, color):
    n = len(rows[0])
    verts = [p for row in rows for p in row]
    faces = [tuple(reversed(range(n)))]
    for a in range(0,len(verts)-n,n):
        for j in range(n):
            k = (j+1)%n
            faces.append((a+j,a+k,a+n+k,a+n+j))
    faces.append(tuple(range(len(verts)-n,len(verts))))
    return mesh(name, verts, faces, color)


def panel(name, points, layer, color):
    d = -10*layer
    return rings(name, [[point(x,y,z) for x,y in points] for z in (d,d+3)], color)


def box(name, x0, y0, x1, y1, layer, color):
    return panel(name, [(x0,y0),(x1,y0),(x1,y1),(x0,y1)], layer, color)


def loft(name, rows, layer, color):
    return rings(name, [[point(x+w*cos(tau*j/20),y,-10*layer+min(4,w)*(1+sin(tau*j/20)))
                         for j in range(20)] for x,y,w in rows], color)


def oval(name, x, y, rx, ry, layer, color, tilt=0):
    a = math.radians(tilt)
    def vertex(u,v,d):
        return point(x+u*cos(a)-v*sin(a),y+u*sin(a)+v*cos(a),d)
    rows = []
    for i in range(-5,6):
        b = i*tau/20.1
        rows.append([vertex(rx*cos(b)*cos(tau*j/24), ry*sin(b),
                            -10*layer+min(4,rx,ry)*(1+cos(b)*sin(tau*j/24))) for j in range(24)])
    return rings(name, rows, color)


def tube(name, path, radius, layer, color):
    rows = []
    for i,(x,y) in enumerate(path):
        x0,y0 = path[max(0,i-1)]
        x1,y1 = path[min(len(path)-1,i+1)]
        a = math.atan2(y1-y0,x1-x0)
        rows.append([point(x-radius*sin(a)*cos(tau*j/12),y+radius*cos(a)*cos(tau*j/12),
                           -10*layer+min(4,radius)*(1+sin(tau*j/12))) for j in range(12)])
    return rings(name,rows,color)


def rod(name, a, b, radius, layer, color):
    return tube(name,[a,b],radius,layer,color)


bpy.ops.object.camera_add(location=(0,-800,0),rotation=(math.pi/2,0,0))
_camera = bpy.context.object
bpy.context.scene.camera = _camera
_camera.data.type = 'ORTHO'
_camera.data.ortho_scale = 256
_camera.data.clip_end = 2000
