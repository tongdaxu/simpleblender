"""Host-side extraction and formatting of spatial SFT targets."""
import json
import math
import subprocess
import tempfile
from pathlib import Path


def extract_geometry(code_path, size, blender, timeout, threads, object_level='top'):
    runner = Path(__file__).with_name('sft_spatial_geometry.py').resolve()
    with tempfile.TemporaryDirectory(prefix='spatial_sft_') as tmp:
        target = Path(tmp) / 'geometry.json'
        cmd = [blender, '--background', '--factory-startup', '--threads', str(threads),
               '--python-exit-code', '1', '--python', str(runner), '--',
               str(code_path.resolve()), str(target), str(size[0]), str(size[1]), object_level]
        with (Path(tmp)/'blender.log').open('wb') as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT,
                           timeout=timeout, check=True, cwd=tmp)
        return json.loads(target.read_text(encoding='utf-8'))


def format_thinking(geometry, min_area=16, max_objects=64):
    width, height = geometry['width'], geometry['height']
    rows = []
    for obj in geometry['objects']:
        box = obj['bbox']
        area = (box[2]-box[0])*(box[3]-box[1])
        if area < min_area:
            continue
        depth = obj['depth_center']
        if depth is not None and not math.isfinite(depth):
            depth = None
        name = obj['name'].replace('<', '[').replace('>', ']')
        rows.append((area, dict(name=name, bbox=box,
                     depth=None if depth is None else round(depth,3))))
    rows.sort(key=lambda item: (-item[0], item[1]['name']))
    if not rows:
        raise ValueError('No eligible projected meshes')
    unit = 'top-level object' if geometry.get('object_level') == 'top' else 'mesh'
    return (f'Plan the scene in a {width}x{height} image. '
            f'Use projected {unit} boxes [xmin,ymin,xmax,ymax] in pixels, '
            'with top-left origin. Depth is camera-axis distance in scene units '
            f'at the box center, or null if the center does not hit this {unit}. '
            'Boxes may include occluded geometry.\n' +
            '\n'.join(json.dumps(row, ensure_ascii=False, separators=(',', ':'))
                      for _, row in rows[:max_objects]))
