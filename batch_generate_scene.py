"""Generate one Blender scene per image, at its native resolution."""
import argparse
from glob import glob
import json
import shutil
import traceback
import io
import hashlib
from itertools import islice
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path

from PIL import Image
from generate_scene import main as generate_scene

EXTENSIONS = {'.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tif', '.tiff'}


def process_image(image, args, sample=None):
    out = (args.output / image.stem).resolve()
    out.mkdir(parents=True, exist_ok=True)
    marker = out / 'outputs.json'
    rejected = out / "rejected.json"
    try:
        if args.skip_existing and args.natural_images_only and rejected.is_file():
            return "rejected"
        if args.skip_existing and marker.is_file():
            saved = json.loads(marker.read_text())
            if all(Path(saved.get(k, '')).is_file() for k in ('script','blend','render','ao','contour','depth','depth_raw','log','original_image')):
                print('Skipping completed scene', flush=True)
                return "skipped"
        marker.unlink(missing_ok=True)
        if sample is None:
            with Image.open(image) as im:
                width, height = im.size
            original = out / ('original' + image.suffix.lower())
            shutil.copy2(image, original)
        else:
            original = out / ('original' + sample['suffix'])
            original.write_bytes(sample['data'])
            with Image.open(original) as im:
                width, height = im.size
            metadata = {k: v for k, v in sample.items() if k != 'data'}
            (out / 'dataset.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
            (out / 'caption.txt').write_text(sample['caption'] + '\n', encoding='utf-8')
        scene_args = argparse.Namespace(**vars(args))
        if sample is not None and args.use_caption and sample['caption']:
            scene_args.prompt = (args.prompt or 'Reconstruct the reference image as a coarse 3D scene.') + '\nReference caption: ' + sample['caption']
        scene_args.image = str(original)
        scene_args.output = str(out)
        scene_args.resolution = (width, height)
        print(f'Resolution: {width} x {height}', flush=True)
        outputs = generate_scene(scene_args)
        if outputs.get('status') == 'rejected':
            return "rejected"
        rejected.unlink(missing_ok=True)
        outputs['original_image'] = str(original)
        outputs['resolution'] = [width, height]
        marker.write_text(json.dumps(outputs, indent=2) + '\n')
        (out / 'error.log').unlink(missing_ok=True)
        return "successful"
    except Exception:
        error = traceback.format_exc()
        (out / "error.log").write_text(error)
        raise


def run_image(image, args, sample=None):
    root = args.output.resolve()
    out = root / image.stem
    if out.parent != root or out.resolve() != out:
        raise ValueError(f'Invalid sample output path: {out}')
    out.mkdir(parents=True, exist_ok=True)
    with (out / "batch.log").open("w", encoding="utf-8", buffering=1) as log:
        with redirect_stdout(log), redirect_stderr(log):
            status = process_image(image, args, sample)
    if status == "rejected":
        shutil.rmtree(out)
    return status


def dataset_images(args):
    from datasets import load_dataset, Image as HFImage
    ds = load_dataset(
        'webdataset', data_files={'train': args.local_shards}, split='train', streaming=True
    )
    # Preserve the original encoded image bytes rather than re-encoding JPEGs.
    for name in ('jpg', 'jpeg', 'png', 'webp'):
        if name in (ds.features or {}) and isinstance(ds.features[name], HFImage):
            ds = ds.cast_column(name, HFImage(decode=False))
    if args.shuffle_buffer:
        ds = ds.shuffle(seed=args.seed, buffer_size=args.shuffle_buffer)
    for i, row in enumerate(islice(ds, args.start, None if args.limit is None else args.start + args.limit), args.start):
        key = str(row.get('__key__', i))
        url = str(row.get('__url__', ''))
        sample_id = hashlib.sha256((url + '\0' + key).encode()).hexdigest()[:24] if url else f'{i:012d}'
        for ext in ('jpg', 'jpeg', 'png', 'webp'):
            value = row.get(ext)
            if value is not None:
                break
        else:
            raise ValueError(f'No image found in sample {key}: {list(row)}')
        if isinstance(value, dict):
            data = value.get('bytes')
            if data is None and value.get('path'):
                data = Path(value['path']).read_bytes()
        elif isinstance(value, bytes):
            data = value
        elif isinstance(value, Image.Image):
            buf = io.BytesIO()
            value.convert('RGB').save(buf, format='PNG')
            data, ext = buf.getvalue(), 'png'
        else:
            raise TypeError(f'Unexpected image type: {type(value)}')
        if not data:
            raise ValueError(f'Empty image: {key}')
        caption = row.get('txt') or row.get('caption') or ''
        if isinstance(caption, bytes):
            caption = caption.decode('utf-8', errors='replace')
        yield Path(sample_id + '.' + ext), {'data': data, 'suffix': '.' + ext, 'caption': str(caption), 'key': key, 'url': url, 'index': i, 'dataset': args.dataset}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--input', '--image-dir', dest='input', type=Path)
    source.add_argument('--dataset', choices=['diffusion-bench/blip3o-256'])
    p.add_argument('--dataset-dir', type=Path, help='Local root of the downloaded BLIP3o dataset')
    p.add_argument('--dataset-files', help='Local shard path or glob (default under --dataset-dir: short-caption/*.tar)')
    p.add_argument('--natural-images-only', action=argparse.BooleanOptionalAction, default=None)
    p.add_argument('--use-caption', action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--limit', type=int, default=None)
    p.add_argument('--shuffle-buffer', type=int, default=0)
    p.add_argument('--seed', type=int, default=42)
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
    if args.natural_images_only is None:
        args.natural_images_only = bool(args.dataset)
    if args.backend == "qwen":
        p.error("Native PyTorch qwen is not supported in batch mode; use vllm instead")
    if args.max_retries < 0 or args.vllm_max_tokens <= 0:
        p.error("Invalid retry or token limit")
    if args.parallel < 1:
        p.error("--parallel must be positive")
    if args.input is not None and not args.input.is_dir():
        p.error('Input must be an existing directory')
    if min(args.iterations, args.samples, args.timeout, args.llm_timeout, args.ao_distance) <= 0:
        p.error('Iterations, samples, timeouts and AO distance must be positive')
    if args.start < 0 or args.shuffle_buffer < 0 or (args.limit is not None and args.limit < 1):
        p.error('Invalid start, limit or shuffle buffer')
    if args.dataset:
        if args.dataset_dir is None and args.dataset_files is None:
            p.error('--dataset requires --dataset-dir or --dataset-files pointing to local shards')
        pattern = Path(args.dataset_files or 'short-caption/*.tar').expanduser()
        if args.dataset_dir is not None:
            pattern = args.dataset_dir.expanduser() / pattern
        args.local_shards = sorted(
            str(Path(path).absolute()) for path in glob(str(pattern), recursive=True)
            if Path(path).is_file()
        )
        if not args.local_shards:
            p.error(f'No local dataset shards matched {pattern}')
        items = iter(dataset_images(args))
    else:
        images = sorted(x for x in args.input.iterdir() if x.is_file() and x.suffix.lower() in EXTENSIONS)
        if len({x.stem for x in images}) != len(images):
            p.error('Duplicate image stems')
        items = ((image, None) for image in islice(images, args.start, None if args.limit is None else args.start + args.limit))
    args.output.mkdir(parents=True, exist_ok=True)
    failed = []
    count = 0
    rejected_count = 0
    print(f'Processing with {args.parallel} parallel workers.', flush=True)
    # Bound the number of pending futures so streaming does not consume the entire dataset.
    with ProcessPoolExecutor(max_workers=args.parallel) as executor:
        pending = {}
        exhausted = False
        while pending or not exhausted:
            while not exhausted and len(pending) < 2 * args.parallel:
                try:
                    image, sample = next(items)
                except StopIteration:
                    exhausted = True
                    break
                pending[executor.submit(run_image, image, args, sample)] = image
            if not pending:
                break
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                image = pending.pop(future)
                count += 1
                try:
                    status = future.result()
                    rejected_count += int(status == "rejected")
                    print(f'[{count}] {image.name}: {status}', flush=True)
                except Exception as exc:
                    failed.append(image.name)
                    print(f'[{count}] {image.name}: failed: {exc}', flush=True)
                    print(f'  Logs: {args.output / image.stem}', flush=True)
    if not count:
        p.error('No images selected')
    print(f'Finished: {count-len(failed)-rejected_count}/{count} successful or previously completed; {rejected_count} rejected; {len(failed)} failed.')
    if failed:
        print('Failed:', ', '.join(failed))
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
