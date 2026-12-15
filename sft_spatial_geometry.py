"""Blender-side geometry extraction; no rendering or third-party dependencies."""
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view


def extract(source, width, height):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    exec(compile(source.read_text(encoding='utf-8'), str(source), 'exec'),
         {'__name__': '__main__', '__file__': str(source)})
    scene = bpy.context.scene
    camera = scene.camera
    if camera is None or camera.data.type not in {'PERSP', 'ORTHO'}:
        raise ValueError('Expected an active perspective or orthographic camera')
    scene.render.resolution_x, scene.render.resolution_y = width, height
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    camera = camera.evaluated_get(dg)
    cw = camera.matrix_world.normalized()
    view = cw.inverted()
    near, far = camera.data.clip_start, camera.data.clip_end
    projection = camera.calc_matrix_camera(dg, x=width, y=height, scale_x=1, scale_y=1)
    inverse_projection = projection.inverted()

    def center_depth(x, y):
        ndc = (2*x/width-1, 1-2*y/height)
        a = inverse_projection @ Vector((*ndc, -1, 1))
        b = inverse_projection @ Vector((*ndc, 1, 1))
        a, b = cw @ (a.to_3d()/a.w), cw @ (b.to_3d()/b.w)
        delta = b-a
        hit, loc, _, _, obj, _ = scene.ray_cast(dg, a, delta.normalized(), distance=delta.length)
        if hit and not obj.hide_render:
            return float(-(view @ loc).z), obj.original.name
        return None, None

    def clip_polygon(poly, distance):
        if not poly:
            return []
        result = []
        a = poly[-1]
        da = distance(a)
        for b in poly:
            db = distance(b)
            if (da >= 0) != (db >= 0):
                result.append(a.lerp(b, da/(da-db)))
            if db >= 0:
                result.append(b)
            a, da = b, db
        return result

    records = []
    for obj in scene.objects:
        if obj.type != 'MESH' or obj.hide_render:
            continue
        evaluated = obj.evaluated_get(dg)
        mesh = evaluated.to_mesh()
        try:
            if not mesh.vertices or not mesh.polygons:
                continue
            transform = view @ evaluated.matrix_world
            vertices = [transform @ v.co for v in mesh.vertices]
            # Clip faces in homogeneous camera coordinates, including image edges.
            projected = [projection @ Vector((v.x, v.y, v.z, 1.0)) for v in vertices]
            planes = (lambda v: v.w+v.x, lambda v: v.w-v.x,
                      lambda v: v.w+v.y, lambda v: v.w-v.y,
                      lambda v: v.w+v.z, lambda v: v.w-v.z)
            xmin, ymin, xmax, ymax = width, height, 0., 0.
            mesh.calc_loop_triangles()
            for tri in mesh.loop_triangles:
                poly = [projected[i] for i in tri.vertices]
                for plane in planes:
                    poly = clip_polygon(poly, plane)
                    if not poly:
                        break
                for p in poly:
                    if p.w <= 1e-12:
                        continue
                    x = (p.x/p.w+1)*width/2
                    y = (1-p.y/p.w)*height/2
                    xmin, xmax = min(xmin,x), max(xmax,x)
                    ymin, ymax = min(ymin,y), max(ymax,y)
            box = [max(0,math.floor(xmin)), max(0,math.floor(ymin)),
                   min(width,math.ceil(xmax)), min(height,math.ceil(ymax))]
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            cx, cy = (box[0]+box[2])/2, (box[1]+box[3])/2
            depth, hit_name = center_depth(cx,cy)
            depths = [-v.z for v in vertices]
            records.append(dict(name=obj.name, bbox=box,
                depth_center=depth if hit_name == obj.name else None,
                depth_3d_center=(min(depths)+max(depths))/2,
                center_hit_object=hit_name))
        finally:
            evaluated.to_mesh_clear()
    return dict(width=width, height=height, objects=records)


if __name__ == '__main__':
    source, output, width, height = sys.argv[sys.argv.index('--')+1:]
    result = extract(Path(source), int(width), int(height))
    Path(output).write_text(json.dumps(result, allow_nan=False), encoding='utf-8')
