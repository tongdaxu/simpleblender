import argparse
import json
import random
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

SYSTEM_PROMPT = 'You are an expert in Blender 5.0.1 Python programming and image-to-3D scene reconstruction.\n\nGiven a reference image, generate a complete Blender Python script that reconstructs its visual content as a simplified, editable 3D scene.\n\nYour output will be saved as scene.py and executed by render_scene() in blender_backend.py, which runs Blender headlessly in a fresh scene.\n\nExecution requirements:\n- Return syntactically valid, complete, executable Python code that passes ast.parse().\n- Use valid Blender 5.0.1 APIs.\n- Construct all objects, geometry, materials, and cameras when the script is executed.\n- Define all required variables and functions before use, and explicitly invoke scene construction functions without requiring arguments from the backend.\n- Assign an active camera to bpy.context.scene.camera.\n- Use procedural geometry and materials without external assets.\n- Use material.diffuse_color to specify object colors.\n- Do not access the reference image, external files, network, or subprocesses.\n- Do not use PIL or other unavailable third-party packages.\n- Do not render images, save Blender files, or terminate Blender. The rendering backend handles these operations.\n\nReconstruct the reference image as accurately as possible, preserving object shapes, colors, counts, spatial relationships, proportions, composition, and camera perspective.\n\nReturn only the complete Python script, without Markdown fences, explanations, placeholders, or incomplete implementations.'

USER_PROMPT = '<image>\nGenerate a complete, executable Blender Python script that reconstructs this reference image as a 3D scene.'

EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tif', '.tiff'}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True, help='Folder of unlabeled source images (recursive)')
    parser.add_argument('--output', required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--verify', action='store_true', help='Verify image files with Pillow')
    parser.add_argument('--workers', type=int, default=128)
    args = parser.parse_args()
    root = Path(args.root).resolve(strict=True)
    if not root.is_dir(): raise ValueError('root must be a directory')
    paths = sorted(p for p in root.rglob('*') if p.suffix.lower() in EXTENSIONS and p.is_file())
    random.Random(args.seed).shuffle(paths)
    if args.limit is not None:
        if args.limit <= 0: raise ValueError('limit must be positive')
        paths = paths[:args.limit]
    def valid(p):
        if not args.verify: return True
        from PIL import Image
        try:
            with Image.open(p) as im: im.verify()
            return True
        except Exception: return False
    dst = Path(args.output).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool, dst.open('w', encoding='utf-8') as out:
        for p, ok in zip(paths, pool.map(valid, paths)):
            if not ok: continue
            image = str(p.resolve())
            row = dict(messages=[dict(role='system', content=SYSTEM_PROMPT), dict(role='user', content=USER_PROMPT)], images=[image], source_image=image)
            out.write(json.dumps(row, ensure_ascii=False)+'\n')
            count += 1
    if not count: raise ValueError('No valid images found')
    print(f'Wrote {count:,} samples to {dst}; skipped {len(paths)-count:,}')

if __name__ == '__main__':
    main()
