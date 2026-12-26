import argparse
import ast
import json
import random
from functools import partial
import subprocess

from sft_spatial_targets import extract_geometry, format_thinking
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from PIL import Image
from tqdm import tqdm


SYSTEM_PROMPT = """You are an expert in Blender 5.0.1 Python programming and image-to-3D scene reconstruction.

Given a reference image, generate a complete Blender Python script that reconstructs its visual content as a simplified, editable 3D scene.

Your output will be saved as scene.py and executed by render_scene() in blender_backend.py, which runs Blender headlessly in a fresh scene.

Execution requirements:
- Return syntactically valid, complete, executable Python code that passes ast.parse().
- Use valid Blender 5.0.1 APIs.
- Construct all objects, geometry, materials, and cameras when the script is executed.
- Define all required variables and functions before use, and explicitly invoke scene construction functions without requiring arguments from the backend.
- Assign an active camera to bpy.context.scene.camera.
- Use procedural geometry and materials without external assets.
- Use material.diffuse_color to specify object colors.
- Do not access the reference image, external files, network, or subprocesses.
- Do not use PIL or other unavailable third-party packages.
- Do not render images, save Blender files, or terminate Blender. The rendering backend handles these operations.

Reconstruct the reference image as accurately as possible, preserving object shapes, colors, counts, spatial relationships, proportions, composition, and camera perspective.

Return only the complete Python script, without Markdown fences, explanations, placeholders, or incomplete implementations."""


USER_PROMPT = (
    "<image>\n"
    "Generate a complete, executable Blender Python script that "
    "reconstructs this reference image as a 3D scene."
)


def process_sample(sample_dir, *, thinking=False, blender='blender',
                   timeout=120, blender_threads=1, min_area=16, max_objects=64, object_level='top'):
    image_path = sample_dir / "original.jpg"
    code_path = sample_dir / "iter_00" / "scene.py"

    if not image_path.is_file():
        return None, "missing_image"

    if not code_path.is_file():
        return None, "missing_code"

    try:
        code = code_path.read_text(
            encoding="utf-8"
        ).strip()

        if not code:
            return None, "empty_code"

        # Check Python syntax without executing the code.
        ast.parse(code)

        # Check image validity and resolution.
        with Image.open(image_path) as image:
            if image.size != (256, 256):
                return None, "invalid_resolution"

            image.verify()

        system_prompt = SYSTEM_PROMPT
        if thinking:
            try:
                geometry = extract_geometry(code_path, (256, 256), blender,
                                            timeout, blender_threads, object_level)
                reasoning = format_thinking(geometry, min_area, max_objects)
            except subprocess.TimeoutExpired:
                return None, "geometry_timeout"
            except (subprocess.CalledProcessError, OSError, ValueError, KeyError):
                return None, "geometry_failed"
            if any(tag in code for tag in ("<think>", "</think>")):
                return None, "unexpected_think_tag"
            code = f"<think>\n{reasoning}\n</think>\n\n{code}"
            system_prompt = SYSTEM_PROMPT.rsplit("Return only", 1)[0] + (
                f"First plan the scene using projected {'top-level object' if object_level == 'top' else 'mesh'} bounding boxes in pixels "
                "and camera-axis depth at each box center, using null when unknown. "
                "Then return the complete executable Python script without Markdown fences."
            )

        sample = {
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": USER_PROMPT,
                },
                {
                    "role": "assistant",
                    "content": code,
                },
            ],
            "images": [
                str(image_path.resolve())
            ],
        }

        return sample, None

    except SyntaxError:
        return None, "invalid_python"

    except Exception as e:
        return None, type(e).__name__


def write_jsonl(samples, output_path):
    with open(output_path, "w", encoding="utf-8") as f:
        for sample in samples:
            f.write(
                json.dumps(
                    sample,
                    ensure_ascii=False,
                ) + "\n"
            )


def main(args):
    root = Path(args.root).resolve()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)

    sample_dirs = sorted(
        p for p in root.iterdir()
        if p.is_dir()
    )

    print(f"Found {len(sample_dirs):,} sample folders")

    samples = []
    errors = {}

    with ThreadPoolExecutor(
        max_workers=args.workers
    ) as executor:

        results = executor.map(
            partial(process_sample, thinking=args.enable_thinking,
                    blender=args.blender, timeout=args.blender_timeout,
                    blender_threads=args.blender_threads,
                    min_area=args.min_box_area, max_objects=args.max_objects,
                    object_level=args.object_level),
            sample_dirs,
        )

        for sample, error in tqdm(
            results,
            total=len(sample_dirs),
            desc="Preparing dataset",
        ):
            if sample is not None:
                samples.append(sample)
            else:
                errors[error] = errors.get(error, 0) + 1

    print(f"Valid samples: {len(samples):,}")
    print(f"Invalid samples: {errors}")

    random.Random(args.seed).shuffle(samples)

    num_val = args.num_val

    if not 0 < num_val < len(samples):
        raise ValueError("Invalid validation set size")

    val_samples = samples[:num_val]
    train_samples = samples[num_val:]

    write_jsonl(
        train_samples,
        output / "train.jsonl",
    )

    write_jsonl(
        val_samples,
        output / "val.jsonl",
    )

    print(f"Training samples: {len(train_samples):,}")
    print(f"Validation samples: {len(val_samples):,}")
    print(f"Dataset saved to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        required=True,
        type=str,
    )
    parser.add_argument(
        "--output",
        default="./sftdata",
    )
    parser.add_argument(
        "--num-val",
        type=int,
        default=16,
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=32,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument("--enable-thinking", action="store_true",
                        help="Generate spatial thinking labels by executing trusted scene scripts")
    parser.add_argument("--blender", default="blender")
    parser.add_argument("--blender-timeout", type=float, default=120)
    parser.add_argument("--blender-threads", type=int, default=1)
    parser.add_argument("--min-box-area", type=int, default=16)
    parser.add_argument("--max-objects", type=int, default=64)
    parser.add_argument("--object-level", choices=("top", "mesh"), default="top",
                        help="Annotate top-level parent groups or individual meshes")
    args = parser.parse_args()
    if min(args.workers, args.blender_threads, args.max_objects, args.blender_timeout) <= 0 or args.min_box_area < 0:
        parser.error("Invalid worker, timeout or geometry limits")
    main(args)