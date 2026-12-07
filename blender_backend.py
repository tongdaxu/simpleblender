"""Headless Blender 5.x backend. Generated scripts must be trusted."""
import ast
import json
import subprocess
from pathlib import Path

# Executed by Blender's Python, not the caller's Python.
_RUNNER = r'''
import sys
import os
sys.path.insert(
    0, os.path.expanduser("~/.blender_packages")
)

import bpy
import sys
import json
import os
from pathlib import Path
packages = Path(os.environ.get("BLENDER_PYTHON_PACKAGES", "~/.blender_packages")).expanduser()
if packages.is_dir():
    sys.path.append(str(packages))
import numpy as np
print('blender_backend: direct-color-v3', flush=True)

cfg = json.loads(Path(sys.argv[sys.argv.index('--') + 1]).read_text())
out = Path(cfg['output_dir'])
bpy.ops.wm.read_factory_settings(use_empty=True)
source = out / 'scene.py'
if cfg.get('patch_grids'):
    sys.path.insert(0, cfg['provenance_module_dir'])
    from scene_provenance import execute_traced, export_attribution
    provenance, executed = execute_traced(source)
else:
    exec(compile(source.read_text(), str(source), 'exec'), {'__name__': '__main__', '__file__': str(source)})
s = bpy.context.scene
if s.camera is None:
    raise RuntimeError('Scene script must set bpy.context.scene.camera')
s.render.resolution_x, s.render.resolution_y = cfg['resolution']
s.render.resolution_percentage = 100
s.render.pixel_aspect_x = s.render.pixel_aspect_y = 1
s.render.film_transparent = False
s.render.image_settings.file_format = 'PNG'
s.render.image_settings.color_mode = 'RGB'
s.render.image_settings.color_depth = '8'
s.view_settings.view_transform = 'Standard'
s.view_settings.look = 'None'
s.view_settings.exposure = 0
s.view_settings.gamma = 1
s.render.engine = 'CYCLES'
s.cycles.samples = cfg['samples']
s.cycles.device = 'CPU'
s.cycles.use_denoising = False
s.world = bpy.data.worlds.new('Neutral world')
s.world.use_nodes = True
s.world.node_tree.nodes.get('Background').inputs[0].default_value = (0.15,0.15,0.15,1)
for obj in list(s.objects):
    if obj.type == 'LIGHT':
        bpy.data.objects.remove(obj, do_unlink=True)
# Convert basic materials to emission for a lighting-independent color pass.
for mat in bpy.data.materials:
    color = tuple(mat.diffuse_color)
    if mat.use_nodes and all(abs(a-b) < 1e-5 for a,b in zip(color, (0.8,0.8,0.8,1.0))):
        bsdf = next((n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
        if bsdf is not None:
            color = tuple(bsdf.inputs['Base Color'].default_value)
    mat.use_nodes = True
    t = mat.node_tree
    t.nodes.clear()
    e = t.nodes.new('ShaderNodeEmission')
    e.inputs['Color'].default_value = (*color[:3], 1.0)
    e.inputs['Strength'].default_value = 1.0
    print('Color material:', mat.name, color, flush=True)
    t.links.new(e.outputs[0], t.nodes.new('ShaderNodeOutputMaterial').inputs['Surface'])
# Ensure unassigned faces have a material.
default = bpy.data.materials.new('Default gray')
default.use_nodes = True
t = default.node_tree
t.nodes.clear()
e = t.nodes.new('ShaderNodeEmission'); e.inputs[0].default_value = (.5,.5,.5,1)
t.links.new(e.outputs[0], t.nodes.new('ShaderNodeOutputMaterial').inputs['Surface'])
for obj in s.objects:
    if obj.type == 'MESH':
        if not obj.data.materials:
            obj.data.materials.append(default)
        for i, mat in enumerate(obj.data.materials):
            if mat is None: obj.data.materials[i] = default
if cfg.get('rgb_only', False):
    s.render.use_compositing = False
    s.render.use_sequencer = False
    s.render.filepath = str(out / 'render.png')
    bpy.context.view_layer.material_override = None
    bpy.ops.render.render(write_still=True)
    sys.exit(0)
layer = bpy.context.view_layer
layer.use_pass_z = not cfg.get('combined_index')
layer.use_pass_normal = not cfg.get('combined_index')
layer.use_pass_object_index = True
layer.update_render_passes()
bpy.context.view_layer.update()
for i, obj in enumerate((o for o in s.objects if o.type == 'MESH'), 1):
    obj.pass_index = min(i, 32767)
# Blender 5 compositor: route the main pass and optionally export index separately.
tree = bpy.data.node_groups.new('Backend compositor', 'CompositorNodeTree')
s.compositing_node_group = tree
tree.interface.new_socket(name='Image', in_out='OUTPUT', socket_type='NodeSocketColor')
r = tree.nodes.new('CompositorNodeRLayers')
r.scene = s
r.layer = layer.name
print('Available render passes:', list(r.outputs.keys()), flush=True)
g = tree.nodes.new('NodeGroupOutput')
def route(socket):
    for link in list(g.inputs['Image'].links): tree.links.remove(link)
    tree.links.new(socket, g.inputs['Image'])
def render(name, socket, exr=False):
    route(socket)
    s.render.image_settings.file_format = 'OPEN_EXR' if exr else 'PNG'
    s.render.image_settings.color_depth = '32' if exr else '8'
    s.render.filepath = str(out / name)
    bpy.ops.render.render(write_still=True)
index_socket = None
for socket_name in ('Object Index', 'IndexOB'):
    candidate = r.outputs.get(socket_name)
    if candidate is not None and candidate.enabled:
        index_socket = candidate
        break
has_index = index_socket is not None
layer.material_override = None
s.render.use_compositing = False
s.render.use_sequencer = False
s.render.filepath = str(out / 'render.png')
bpy.ops.wm.save_as_mainfile(filepath=str(out / 'scene.blend'))
if cfg.get('combined_index'):
    if not has_index:
        raise RuntimeError('Spatial attribution requires the Object Index pass')
    # Keep the main output as RGB PNG; write the raw index via a side output.
    # A private directory avoids frame-number naming and stale-file ambiguity.
    import tempfile
    with tempfile.TemporaryDirectory(prefix='_index_', dir=str(out)) as tmp:
        route(r.outputs['Image'])
        index_out = tree.nodes.new('CompositorNodeOutputFile')
        index_out.directory = tmp
        index_out.file_name = 'index'
        index_out.format.file_format = 'OPEN_EXR'
        index_out.format.color_mode = 'RGB'
        index_out.format.color_depth = '32'
        index_out.save_as_render = False
        index_out.file_output_items.clear()
        index_out.file_output_items.new('RGBA', 'ObjectID')
        tree.links.new(index_socket, index_out.inputs['ObjectID'])
        s.render.use_compositing = True
        print('Rendering RGB + Object Index together', flush=True)
        bpy.ops.render.render(write_still=True)
        files = list(Path(tmp).rglob('*.exr'))
        if len(files) != 1:
            raise RuntimeError(f'Expected one Object Index EXR, got {files}')
        files[0].replace(out / '_index.exr')
        tree.nodes.remove(index_out)
    # Reuse the original reader/export path below without another render.
else:
    bpy.ops.render.render(write_still=True)
s.render.use_compositing = True
if not cfg.get('attribution_only'):
    render('depth.exr', r.outputs['Depth'], True)
    render('_normal.exr', r.outputs['Normal'], True)
if has_index:
    if not cfg.get('combined_index'):
        render('_index.exr', index_socket, True)
else:
    print('Object index pass unavailable; using depth and normal contours.', flush=True)
if not cfg.get('attribution_only'):
    # AO shader is independent of lighting and original material colors.
    ao = bpy.data.materials.new('Backend AO')
    ao.use_nodes = True
    t = ao.node_tree; t.nodes.clear()
    a = t.nodes.new('ShaderNodeAmbientOcclusion')
    a.inputs['Distance'].default_value = cfg['ao_distance']
    e = t.nodes.new('ShaderNodeEmission')
    t.links.new(a.outputs['AO'], e.inputs['Color'])
    t.links.new(e.outputs[0], t.nodes.new('ShaderNodeOutputMaterial').inputs['Surface'])
    layer.material_override = ao
    render('ao.png', r.outputs['Image'])
    layer.material_override = None
# Read raw EXR passes in linear space and derive depth/contours.
w,h = cfg['resolution']
def read(name):
    im = bpy.data.images.load(str(out / name), check_existing=False)
    arr = np.empty(w*h*4, dtype=np.float32)
    im.pixels.foreach_get(arr)
    bpy.data.images.remove(im)
    return arr.reshape(h,w,4)
def save_gray(name, gray):
    im = bpy.data.images.new(name, width=w, height=h, alpha=False, float_buffer=True)
    im.colorspace_settings.name = 'Non-Color'
    rgba = np.ones((h,w,4), dtype=np.float32)
    rgba[:,:,:3] = gray[:,:,None]
    im.pixels.foreach_set(rgba.ravel())
    im.filepath_raw = str(out / name)
    im.file_format = 'PNG'
    im.save()
    bpy.data.images.remove(im)
if cfg.get('attribution_only'):
    if not has_index:
        raise RuntimeError('Spatial attribution requires the Object Index pass')
    i = read('_index.exr')[:,:,0]
    export_attribution(out, s, provenance, executed, i, cfg['patch_grids'])
    (out / '_index.exr').unlink(missing_ok=True)
    sys.exit(0)

d = read('depth.exr')[:,:,0]
n = read('_normal.exr')[:,:,:3]
i = read('_index.exr')[:,:,0] if has_index else np.zeros_like(d)
if cfg.get('patch_grids'):
    if not has_index:
        raise RuntimeError('Spatial attribution requires the Object Index pass')
    export_attribution(out, s, provenance, executed, i, cfg['patch_grids'])
valid = np.isfinite(d) & (d > 0) & (d < s.camera.data.clip_end)
normalized = np.zeros_like(d)
if valid.any():
    near, far = float(d[valid].min()), float(d[valid].max())
    normalized[valid] = 1 - (d[valid]-near)/max(far-near,1e-6)
save_gray('depth.png', normalized)
edge = np.zeros((h,w), dtype=bool)
for a,b in [(np.s_[:,1:],np.s_[:,:-1]), (np.s_[1:,:],np.s_[:-1,:])]:
    both = valid[a] & valid[b]
    with np.errstate(invalid='ignore', over='ignore'):
        delta = np.abs(d[a]-d[b]) / np.maximum(np.minimum(d[a],d[b]),1e-6)
    hit = (valid[a] != valid[b]) | (both & ((delta > cfg['depth_edge_threshold']) | (np.linalg.norm(n[a]-n[b],axis=-1)>cfg['normal_edge_threshold']) | (np.abs(i[a]-i[b])>.5)))
    edge[a] |= hit
save_gray('contour.png', (~edge).astype(np.float32))
for name in ('_normal.exr','_index.exr'):
    (out/name).unlink(missing_ok=True)
'''


def render_scene(script: str, output_dir, resolution=(512, 512), *,
                 blender_path='blender', samples=32, ao_distance=1.0,
                 depth_edge_threshold=0.03, normal_edge_threshold=0.6,
                 timeout=900, rgb_only=False, threads=None, patch_grids=None, attribution_only=False, combined_index=False):
    """Execute trusted geometry code and return absolute output paths as strings.

    script is Python source, not a filename. Blender 5.x and NumPy compatible with its Python are required.
    Optional package directory: BLENDER_PYTHON_PACKAGES (default ~/.blender_packages). Use a separate output directory for each concurrent call.
    """
    if combined_index and not attribution_only:
        raise ValueError("combined_index requires attribution_only=True")
    if attribution_only and (not patch_grids or rgb_only):
        raise ValueError("attribution_only requires patch_grids and rgb_only=False")
    ast.parse(script)
    if isinstance(resolution, int): resolution = (resolution, resolution)
    if len(resolution) != 2 or any(not isinstance(x,int) or x <= 0 for x in resolution):
        raise ValueError('resolution must be positive (width, height)')
    if samples < 1 or ao_distance <= 0: raise ValueError('Invalid render settings')
    out = Path(output_dir).resolve(); out.mkdir(parents=True, exist_ok=True)
    names = dict(script='scene.py', blend='scene.blend', render='render.png', ao='ao.png', contour='contour.png', depth='depth.png', depth_raw='depth.exr', log='blender.log')
    if patch_grids:
        if rgb_only:
            raise ValueError('patch_grids requires rgb_only=False')
        patch_grids = sorted(set(int(g) for g in patch_grids))
        if any(g < 1 or g > min(resolution) for g in patch_grids):
            raise ValueError('patch grid must be between 1 and min(resolution)')
        names.update(instance_id='instance_id.npy', provenance='provenance.json',
                     patch_attribution='patch_attribution.npz')
    if rgb_only: names = {k:v for k,v in names.items() if k in ("script", "render", "log")}
    paths = {k: str(out/v) for k,v in names.items()}
    for k,p in paths.items():
        if k != 'script': Path(p).unlink(missing_ok=True)
    for name in ('_normal.exr', '_index.exr'):
        (out / name).unlink(missing_ok=True)
    if attribution_only:
        paths = {k:v for k,v in paths.items() if k not in ('ao', 'contour', 'depth', 'depth_raw')}
    Path(paths['script']).write_text(script, encoding='utf-8')
    runner = out/'_render_runner.py'; runner.write_text(_RUNNER, encoding='utf-8')
    config = out/'_render_config.json'
    config.write_text(json.dumps(dict(rgb_only=rgb_only, attribution_only=attribution_only, combined_index=combined_index, patch_grids=patch_grids, provenance_module_dir=str(Path(__file__).resolve().parent), output_dir=str(out), resolution=resolution, samples=samples, ao_distance=ao_distance, depth_edge_threshold=depth_edge_threshold, normal_edge_threshold=normal_edge_threshold)))
    import os
    env = os.environ.copy()
    for key in ('OPENAI_API_KEY','GH_TOKEN','GITHUB_TOKEN','COPILOT_GITHUB_TOKEN'):
        env.pop(key,None)
    with open(paths['log'],'w') as log:
        result = subprocess.run([blender_path,'--background','--factory-startup', *(['--threads', str(threads)] if threads else []), '--python-exit-code','1','--python',str(runner),'--',str(config)], cwd=out, stdout=log, stderr=subprocess.STDOUT, timeout=timeout, env=env)
    missing = [k for k,p in paths.items() if not Path(p).is_file()]
    if result.returncode or missing:
        log_tail = Path(paths["log"]).read_text(encoding="utf-8", errors="replace")[-12000:]
        raise RuntimeError(f'Blender failed: exit={result.returncode}, missing={missing}. See {paths["log"]}\n{log_tail}')
    return paths
