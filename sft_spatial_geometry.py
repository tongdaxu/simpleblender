"""Blender-side geometry extraction; no rendering or third-party dependencies."""
import json
import math
import re
import sys
from pathlib import Path

import bpy
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view


def annotation_root(obj, object_level='top'):
    """Top-level Blender parent (including Empty), or the mesh itself."""
    if object_level == 'mesh':
        return obj
    if object_level != 'top':
        raise ValueError(f'Unknown object level: {object_level}')
    while obj.parent is not None:
        obj = obj.parent
    return obj


def add_projected_mesh(groups, root_name, mesh_name, box, depth_min, depth_max):
    if root_name not in groups:
        groups[root_name] = dict(bbox=list(box), members=set(),
                                 depth_min=depth_min, depth_max=depth_max)
    group = groups[root_name]
    old = group['bbox']
    group['bbox'] = [min(old[0], box[0]), min(old[1], box[1]),
                     max(old[2], box[2]), max(old[3], box[3])]
    group['members'].add(mesh_name)
    group['depth_min'] = min(group['depth_min'], depth_min)
    group['depth_max'] = max(group['depth_max'], depth_max)


def group_records(groups, center_depth):
    records = []
    for name, group in groups.items():
        box = group['bbox']
        cx, cy = (box[0]+box[2])/2, (box[1]+box[3])/2
        depth, hit_name = center_depth(cx, cy)
        records.append(dict(name=name, bbox=box,
            depth_center=depth if hit_name in group['members'] else None,
            depth_3d_center=(group['depth_min']+group['depth_max'])/2,
            center_hit_object=hit_name))
    return records


def extract(source, width, height, object_level='top'):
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

    groups = {}
    for obj in scene.objects:
        if obj.type != 'MESH' or obj.hide_render:
            continue
        # Skip Blender's automatically numbered duplicate names.
        if re.search(r'\.[0-9]+$', obj.name):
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
            depths = [-v.z for v in vertices]
            root = annotation_root(obj, object_level)
            add_projected_mesh(groups, root.name, obj.name, box,
                               min(depths), max(depths))
        finally:
            evaluated.to_mesh_clear()
    return dict(width=width, height=height, object_level=object_level,
                objects=group_records(groups, center_depth))


if __name__ == '__main__':
    source, output, width, height, *options = sys.argv[sys.argv.index('--')+1:]
    result = extract(Path(source), int(width), int(height),
                     options[0] if options else 'top')
    Path(output).write_text(json.dumps(result, allow_nan=False), encoding='utf-8')
