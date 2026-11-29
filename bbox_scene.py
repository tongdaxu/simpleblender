"""Validate LLM scene JSON and compile it into trusted Blender Python."""
import json
import math
import re

BBOX_SYSTEM_PROMPT = '''Reconstruct the reference as a coarse 3D scene. Return ONLY one JSON object, no Python or explanations.
Schema example:
{"objects":[{"name":"Object 1","type":"box","center":[0,0,0.5],"dimensions":[2,1,1],"rotation":[0,0,0],"color":[0.5,0.3,0.2]}, {"name":"Ground","type":"plane","center":[0,0,0],"dimensions":[10,10],"rotation":[0,0,0],"color":[0.7,0.6,0.5]}],"camera":{"projection":"perspective","location":[4,-6,5],"target":[0,0,0],"focal_length":50,"roll":0}}
Use exactly one box per distinct object instance; planes only for flat environmental surfaces. List each instance explicitly. No custom meshes, components, or other types. Z up, rotations and camera roll in degrees, XYZ Euler rotation, RGB in [0,1], positive dimensions (3 for box, 2 for plane). Preserve counts, dominant colors, projected sizes, positions, orientation, occlusion and framing. Estimate depth plausibly. Camera projection must be perspective (focal_length in mm, 36 mm sensor width) or orthographic (replace focal_length with ortho_scale, the horizontal or vertical view span depending on aspect ratio). Camera location and target must differ. Match target aspect ratio. During repair/refinement return the entire corrected JSON object, preserving correct objects. Never return Blender code.'''


def parse_scene(text):
    text = text.strip()
    match = re.fullmatch(r'```(?:json)?\s*\n(.*?)\n?```', text, re.S | re.I)
    if match:
        text = match.group(1).strip()
    try:
        scene = json.loads(text)
    except (ValueError, RecursionError) as exc:
        raise ValueError(f'Invalid scene JSON: {exc}') from exc
    def mapping(x, path):
        if not isinstance(x, dict):
            raise ValueError(f'{path} must be an object')
        return x
    def number(x, path, positive=False):
        if type(x) not in (int, float) or not math.isfinite(x) or abs(x) > 1e6 or (positive and x <= 0):
            raise ValueError(f'{path} must be a finite {"positive " if positive else ""}number within scene limits')
        return float(x)
    def vector(x, n, path, positive=False):
        if not isinstance(x, list) or len(x) != n:
            raise ValueError(f'{path} must have {n} numbers')
        return [number(v, path, positive) for v in x]
    mapping(scene, 'scene')
    objects = scene.get('objects')
    if not isinstance(objects, list) or not 1 <= len(objects) <= 10000:
        raise ValueError('objects must be a nonempty list of at most 10000 instances')
    result = []
    for i, obj in enumerate(objects):
        p = f'objects[{i}]'
        mapping(obj, p)
        kind = obj.get('type')
        if kind not in ('box', 'plane'):
            raise ValueError(f'{p}.type must be box or plane')
        name = obj.get('name')
        if not isinstance(name, str) or not name.strip() or '\x00' in name:
            raise ValueError(f'{p}.name must be a nonempty string without NUL')
        color = vector(obj.get('color'), 3, p+'.color')
        if any(not 0 <= v <= 1 for v in color):
            raise ValueError(f'{p}.color must be in [0,1]')
        result.append(dict(name=name, type=kind, center=vector(obj.get('center'),3,p+'.center'), dimensions=vector(obj.get('dimensions'),3 if kind=='box' else 2,p+'.dimensions',True), rotation=vector(obj.get('rotation'),3,p+'.rotation'), color=color))
    cam = mapping(scene.get('camera'), 'camera')
    projection = cam.get('projection')
    if projection not in ('perspective','orthographic'):
        raise ValueError('camera.projection must be perspective or orthographic')
    location = vector(cam.get('location'),3,'camera.location')
    target = vector(cam.get('target'),3,'camera.target')
    if math.dist(location,target) < 1e-6:
        raise ValueError('camera location and target must differ')
    camera = dict(projection=projection, location=location, target=target, roll=number(cam.get('roll',0),'camera.roll'))
    key = 'focal_length' if projection=='perspective' else 'ortho_scale'
    camera[key] = number(cam.get(key), 'camera.'+key, True)
    if projection=='perspective' and not 1 <= camera[key] <= 5000:
        raise ValueError('camera.focal_length must be between 1 and 5000 mm')
    return dict(objects=result,camera=camera)


def compile_scene(scene):
    # repr of validated data is a Python literal, never executable model code.
    return 'import bpy\nimport math\nfrom mathutils import Vector, Quaternion\n\nSCENE = '+repr(scene)+'''\nfor spec in SCENE['objects']:
    rotation = tuple(math.radians(v) for v in spec['rotation'])
    if spec['type'] == 'box':
        bpy.ops.mesh.primitive_cube_add(size=1, location=spec['center'], rotation=rotation)
        scale = spec['dimensions']
    else:
        bpy.ops.mesh.primitive_plane_add(size=1, location=spec['center'], rotation=rotation)
        scale = (*spec['dimensions'], 1)
    obj = bpy.context.object
    obj.name = spec['name']
    obj.scale = scale
    mat = bpy.data.materials.new(name=spec['name'] + '_color')
    mat.diffuse_color = (*spec['color'], 1.0)
    obj.data.materials.append(mat)
cam = SCENE['camera']
bpy.ops.object.camera_add(location=cam['location'])
obj = bpy.context.object
obj.name = 'Scene Camera'
direction = Vector(cam['target']) - obj.location
obj.rotation_mode = 'QUATERNION'
obj.rotation_quaternion = direction.to_track_quat('-Z', 'Y') @ Quaternion((0,0,1), math.radians(cam['roll']))
obj.data.type = 'PERSP' if cam['projection'] == 'perspective' else 'ORTHO'
obj.data.sensor_width = 36
obj.data.sensor_fit = 'HORIZONTAL' if obj.data.type == 'PERSP' else 'AUTO'
if obj.data.type == 'PERSP':
    obj.data.lens = cam['focal_length']
else:
    obj.data.ortho_scale = cam['ortho_scale']
obj.data.clip_start = 0.001
obj.data.clip_end = max(1000, direction.length * 10, max((Vector(s['center'])-obj.location).length + sum(s['dimensions']) for s in SCENE['objects']) * 2)
bpy.context.scene.camera = obj
'''
