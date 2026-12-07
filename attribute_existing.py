"""Replay an existing generated scene using the patched backend, without a VLM call."""
import argparse
from pathlib import Path
from blender_backend import render_scene
from PIL import Image

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('scene', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--resolution', type=int, nargs=2)
    p.add_argument('--patch-grids', type=int, nargs='+', default=[4,8,16])
    p.add_argument('--blender', default='blender')
    p.add_argument('--samples', type=int, default=8)
    args = p.parse_args()
    resolution = args.resolution or Image.open(args.scene.parent/'render.png').size
    if args.output.resolve() == args.scene.parent.resolve():
        p.error('Use a separate output directory to preserve original render')
    print(render_scene(args.scene.read_text(encoding='utf-8'), args.output,
                       resolution=tuple(resolution), blender_path=args.blender,
                       samples=args.samples, patch_grids=args.patch_grids))
