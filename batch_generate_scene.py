"""Generate one Blender scene per image, at its native resolution."""
import argparse
import json
import shutil
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path

from PIL import Image
from generate_scene import main as generate_scene

EXTENSIONS = {'.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tif', '.tiff'}


def process_image(image, args):
    out = (args.output / image.stem).resolve()
    out.mkdir(parents=True, exist_ok=True)
    marker = out / 'outputs.json'
    try:
        if args.skip_existing and marker.is_file():
            saved = json.loads(marker.read_text())
            if all(Path(saved.get(k, '')).is_file() for k in ('script','blend','render','ao','contour','depth','depth_raw','log','original_image')):
                print('Skipping completed scene', flush=True)
                return "skipped"
        marker.unlink(missing_ok=True)
        with Image.open(image) as im:
            width, height = im.size
        original = out / ('original' + image.suffix.lower())
        shutil.copy2(image, original)
        scene_args = argparse.Namespace(**vars(args))
        scene_args.image = str(original)
        scene_args.output = str(out)
        scene_args.resolution = (width, height)
        print(f'Resolution: {width} x {height}', flush=True)
        outputs = generate_scene(scene_args)
        outputs['original_image'] = str(original)
        outputs['resolution'] = [width, height]
        marker.write_text(json.dumps(outputs, indent=2) + '\n')
        (out / 'error.log').unlink(missing_ok=True)
        return "successful"
    except Exception:
        error = traceback.format_exc()
        (out / "error.log").write_text(error)
        raise


def run_image(image, args):
    out = (args.output / image.stem).resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / "batch.log").open("w", encoding="utf-8", buffering=1) as log:
        with redirect_stdout(log), redirect_stderr(log):
            return process_image(image, args)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', '--image-dir', dest='input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--prompt', default=None)
    p.add_argument('--backend', choices=['openai', 'copilot', 'qwen', 'vllm'], default='openai')
    p.add_argument("--qwen-url", default=None)
    p.add_argument("--vllm-url", default=None)
    p.add_argument("--vllm-max-tokens", type=int, default=32768)
    p.add_argument("--vllm-thinking", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--qwen-max-tokens", type=int, default=32768)
    p.add_argument("--qwen-thinking", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--model', default=None)
    p.add_argument('--reasoning-effort', default='medium')
    p.add_argument('--copilot', default='copilot')
    p.add_argument('--blender', default='blender')
    p.add_argument('--parallel', type=int, default=8, help='Number of concurrent image workers (default: 8)')
    p.add_argument('--iterations', type=int, default=1)
    p.add_argument('--samples', type=int, default=32)
    p.add_argument('--timeout', type=int, default=600)
    p.add_argument('--llm-timeout', type=int, default=1200)
    p.add_argument('--ao-distance', type=float, default=1.0)
    p.add_argument('--depth-edge-threshold', type=float, default=0.03)
    p.add_argument('--normal-edge-threshold', type=float, default=0.6)
    p.add_argument('--prompt-expansion', action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--skip-existing', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--bbox-only", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--max-retries", type=int, default=3)
    args = p.parse_args()
    if args.backend == "qwen":
        p.error("Native PyTorch qwen is not supported in batch mode; use vllm instead")
    if args.max_retries < 0 or args.vllm_max_tokens <= 0:
        p.error("Invalid retry or token limit")
    if args.parallel < 1:
        p.error("--parallel must be positive")
    if not args.input.is_dir():
        p.error('Input must be an existing directory')
    if min(args.iterations, args.samples, args.timeout, args.llm_timeout, args.ao_distance) <= 0:
        p.error('Iterations, samples, timeouts and AO distance must be positive')
    images = sorted(
        x for x in args.input.rglob("*")
        if x.is_file() and x.suffix.lower() in EXTENSIONS
    )    
    if not images:
        p.error('No supported images found')
    if len({x.stem for x in images}) != len(images):
        p.error('Duplicate image stems: rename images with the same stem before running')
    args.output.mkdir(parents=True, exist_ok=True)
    failed = []
    workers = min(args.parallel, len(images))
    print(f'Processing {len(images)} images with {workers} parallel workers.', flush=True)
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(run_image, image, args): image for image in images}
        for i, future in enumerate(as_completed(futures), 1):
            image = futures[future]
            try:
                status = future.result()
                print(f'[{i}/{len(images)}] {image.name}: {status}', flush=True)
            except Exception as exc:
                failed.append(image.name)
                print(f'[{i}/{len(images)}] {image.name}: failed: {exc}', flush=True)
                print(f'  Logs: {args.output / image.stem}', flush=True)
    print(f'Finished: {len(images)-len(failed)}/{len(images)} successful or skipped.')
    if failed:
        print('Failed:', ', '.join(failed))
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
