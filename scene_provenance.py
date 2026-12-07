"""Runtime approximate provenance for simpleblender's explicit geometry subset."""
import ast
import hashlib
import json
import os
import sys
from pathlib import Path
from collections import defaultdict
import numpy as np


def execute_traced(source):
    import bpy
    source = Path(source).resolve()
    text = source.read_text(encoding='utf-8')
    tree = ast.parse(text)
    # Smallest executable statement for each line; compound headers only.
    spans = {}
    for n in ast.walk(tree):
        if not isinstance(n, ast.stmt):
            continue
        end = n.end_lineno
        if hasattr(n, 'body') and isinstance(n.body, list) and n.body:
            end = max(n.lineno, n.body[0].lineno - 1)
        for line in range(n.lineno, end + 1):
            old = spans.get(line)
            if old is None or end - n.lineno < old[1] - old[0]:
                spans[line] = (n.lineno, end)
    mode = os.environ.get('SCENE_PROVENANCE_DEPENDENCIES', 'backward').lower()
    if mode not in ('direct', 'backward'):
        raise ValueError('SCENE_PROVENANCE_DEPENDENCIES must be direct or backward')
    dependencies = None
    if mode == 'backward':
        from scene_dependencies import BackwardDependencies
        dependencies = BackwardDependencies(tree, spans, str(source))
    history = defaultdict(set)
    mesh_history = defaultdict(set)
    material_history = defaultdict(set)
    executed = set()
    previous = ()

    def digest(collection, prop, width, dtype):
        arr = np.empty(len(collection) * width, dtype=dtype)
        collection.foreach_get(prop, arr)
        return hashlib.blake2b(arr.tobytes(), digest_size=12).digest()

    def snapshot():
        objects, meshes, materials = {}, {}, {}
        for m in bpy.data.materials:
            materials[m.as_pointer()] = tuple(m.diffuse_color)
        for m in bpy.data.meshes:
            meshes[m.as_pointer()] = (
                digest(m.vertices, 'co', 3, np.float32),
                digest(m.loops, 'vertex_index', 1, np.int32),
                digest(m.polygons, 'loop_total', 1, np.int32),
                digest(m.polygons, 'material_index', 1, np.int32),
                digest(m.polygons, 'use_smooth', 1, np.bool_),
                tuple(x.as_pointer() if x else 0 for x in m.materials),
            )
        for o in bpy.data.objects:
            if o.type != 'MESH':
                continue
            objects[o.as_pointer()] = (
                o.name, tuple(o.location), tuple(o.rotation_euler),
                tuple(o.rotation_quaternion), tuple(o.rotation_axis_angle),
                o.rotation_mode, tuple(o.scale), o.hide_render,
                o.parent.as_pointer() if o.parent else 0,
                o.data.as_pointer(),
                tuple(x.material.as_pointer() if x.material else 0 for x in o.material_slots),
            )
        return objects, meshes, materials

    old = snapshot()
    def flush():
        nonlocal old
        new = snapshot()
        for before, after, hist in zip(old, new, (history, mesh_history, material_history)):
            for key, value in after.items():
                if key not in before or before[key] != value:
                    hist[key].update(previous)
            for key in before.keys() - after.keys():
                hist.pop(key, None)
        old = new

    def trace(frame, event, arg):
        nonlocal previous
        if frame.f_code.co_filename != str(source):
            return None
        if event in ('line', 'return', 'exception', 'call'):
            flush()
            if dependencies is not None:
                dependencies.trace(frame, event, arg)
                previous = dependencies.active_stack(frame)
            if event == 'line':
                stack = []
                while frame:
                    if frame.f_code.co_filename == str(source):
                        span = spans.get(frame.f_lineno, (frame.f_lineno, frame.f_lineno))
                        stack.append(span)
                    frame = frame.f_back
                if dependencies is None:
                    previous = tuple(stack)
                executed.update(stack)
        return trace

    old_trace = sys.gettrace()
    try:
        sys.settrace(trace)
        exec(compile(text, str(source), 'exec'), {'__name__': '__main__', '__file__': str(source)})
    finally:
        sys.settrace(old_trace)
    flush()
    # Conservative data dependency propagation for unique module-level assignments.
    # Ambiguous reassignments and local variables are deliberately not guessed.
    definitions = defaultdict(list)
    for n in tree.body:
        if isinstance(n, (ast.Assign, ast.AnnAssign)):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            for target in targets:
                if isinstance(target, ast.Name):
                    definitions[target.id].append(n)
    reads = defaultdict(set)
    for n in ast.walk(tree):
        if isinstance(n, ast.stmt) and not isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.For, ast.While, ast.If, ast.Try, ast.With)):
            span = spans.get(n.lineno, (n.lineno, n.end_lineno))
            reads[span].update(x.id for x in ast.walk(n) if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Load))
    def expand(items):
        items = set(items)
        pending = list(items)
        while pending:
            span = pending.pop()
            for name in reads[span]:
                defs = definitions[name]
                if len(defs) == 1 and defs[0].end_lineno < span[0]:
                    n = defs[0]; dep = spans.get(n.lineno, (n.lineno, n.end_lineno))
                    if dep in executed and dep not in items:
                        items.add(dep); pending.append(dep)
        return sorted(items)
    result = {}
    for o in bpy.context.scene.objects:
        if o.type != 'MESH':
            continue
        items = set(history[o.as_pointer()]) | mesh_history[o.data.as_pointer()]
        for slot in o.material_slots:
            if slot.material:
                items.update(material_history[slot.material.as_pointer()])
        result[o.as_pointer()] = (dependencies.expand(items) if dependencies is not None
                                  else expand(items))
    return result, sorted(executed)


def export_attribution(out, scene, provenance, executed, index_bottom_up, grids):
    out = Path(out)
    index = np.rint(index_bottom_up[::-1]).astype(np.int32).copy()
    objects = [o for o in scene.objects if o.type == 'MESH']
    if len(objects) > 32767:
        raise ValueError('Object index capacity exceeded')
    spans = sorted({tuple(s) for o in objects for s in provenance.get(o.as_pointer(), [])})
    span_ids = {s: j for j, s in enumerate(spans)}
    C = np.zeros((len(objects), len(spans)), np.float32)
    meta = []
    for j, o in enumerate(objects):
        ids = [span_ids[tuple(s)] for s in provenance.get(o.as_pointer(), [])]
        C[j, ids] = 1
        meta.append(dict(id=o.pass_index, name=o.name, snippet_ids=ids,
                         visible_pixels=int(np.count_nonzero(index == o.pass_index))))
    np.save(out / 'instance_id.npy', index)
    arrays = {'object_to_snippet': C, 'object_ids': np.array([o.pass_index for o in objects], dtype=np.int32)}
    h, w = index.shape
    for g in grids:
        if not 1 <= g <= min(h,w):
            raise ValueError(f'Invalid grid {g} for {h}x{w}')
        V = np.zeros((g*g, len(objects)), np.float32)
        lookup = {o.pass_index:j for j,o in enumerate(objects)}
        for y in range(g):
            for x in range(g):
                patch = index[y*h//g:(y+1)*h//g, x*w//g:(x+1)*w//g]
                labels, counts = np.unique(patch, return_counts=True)
                for label, count in zip(labels, counts):
                    if label in lookup:
                        V[y*g+x, lookup[label]] = count / patch.size
        arrays[f'patch_to_object_{g}'] = V
        arrays[f'patch_to_snippet_{g}'] = V @ C
    np.savez_compressed(out / 'patch_attribution.npz', **arrays)
    lines = (out/'scene.py').read_text(encoding='utf-8').splitlines(keepends=True)
    offsets = np.cumsum([0]+[len(l) for l in lines]).tolist()
    snippets = [dict(id=j, start_line=a, end_line=b, start_char=offsets[a-1], end_char=offsets[b], source=''.join(lines[a-1:b])) for j,(a,b) in enumerate(spans)]
    (out/'provenance.json').write_text(json.dumps(dict(image_size=[w,h], grids=grids, snippets=snippets, objects=meta, unattributed_executed_spans=[s for s in executed if tuple(s) not in span_ids], coordinate_system='top-left, row-major patches'), indent=2), encoding='utf-8')
