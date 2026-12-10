"""Generate source Blender code and edit it using CompBench instructions."""
import argparse
import hashlib
import json
import random
import os
import shutil
import traceback
from pathlib import Path

from scene_edit_agent import ensure_render_passes
from generate_scene import SYSTEM_PROMPT
from model_backend import LLMBackend, extract_python

DATASET = "BohanJia/CompBench"
SOURCE_PROMPT = """Reconstruct the input image as an editable 3D Blender scene.
Represent distinct visible objects separately with descriptive names and reusable functions
or parameters for their geometry and transforms. Include objects that are important to the
composition or could be edited independently. Preserve the camera and spatial layout.
Return the full Python script."""
EDIT_PROMPT = """Apply the editing instruction below to the previous Blender script.
The attached image is the unedited reference. Use it to identify the target object and
interpret screen-relative directions. Preserve the camera, unrelated objects, and materials
unless the instruction explicitly changes them. For moves, change the object's 3D transform
and preserve its geometry. For removals, omit all parts of the requested object. Keep shared
builders that other objects still use. Return the complete revised script."""


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def save_code(path, code):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(extract_python(code) + "\n", encoding="utf-8")
    temporary.replace(path)


def run_sample(row, index, args, llm, cache_key):
    image = row["input_image"].convert("RGB")
    width, height = image.size
    source_id = digest(f"{width}x{height}:".encode() + image.tobytes())
    source_dir = args.output / "sources" / cache_key / source_id
    source_dir.mkdir(parents=True, exist_ok=True)
    image_path = source_dir / "input.png"
    if not image_path.is_file():
        image.save(image_path)
    source_code = source_dir / "scene.py"
    task = row["task"]
    if not task or Path(task).name != task or task in {".", ".."}:
        raise ValueError(f"Invalid task directory name: {task!r}")
    example = args.output / "runs" / cache_key / task / f"{index:06d}"
    example.mkdir(parents=True, exist_ok=True)
    source_link = example / "source"
    if not source_link.is_symlink():
        source_link.symlink_to(os.path.relpath(source_dir, example), target_is_directory=True)
    if source_link.resolve() != source_dir.resolve():
        raise ValueError(f"Source image changed for existing example {example}")
    destination = example / "edit"
    legacy = args.output / "edits" / cache_key / f"{index:06d}"
    if legacy.is_dir() and not destination.exists():
        shutil.copytree(legacy, destination, ignore=shutil.ignore_patterns("target_edited.png", "instruction.txt"))
    destination.mkdir(exist_ok=True)
    metadata_path = destination / "sample.json"
    instruction = row["instruction"]
    metadata = {
        "dataset": DATASET, "split": "train", "revision": args.revision,
        "row_index": index, "task": row["task"], "image_path": row["image_path"],
        "instruction": instruction, "source_code": str(source_code.relative_to(args.output)),
        "source_image": str(image_path.relative_to(args.output)),
    }
    if metadata_path.exists() and json.loads(metadata_path.read_text()) != metadata:
        raise ValueError(f"Dataset row changed for existing output {destination}")
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
    target_path = example / "target_edited.png"
    if not target_path.is_file():
        temporary = target_path.with_suffix(".tmp")
        row["edited_image"].save(temporary, format="PNG")
        temporary.replace(target_path)
    (example / "instruction.txt").write_text(instruction + "\n", encoding="utf-8")

    source_goal = f"{SOURCE_PROMPT}\nMatch the {width} × {height} framing."
    edit_goal = f"{EDIT_PROMPT}\n\nEditing instruction:\n{instruction}"
    resolution = (width, height)
    if args.agent_iterations:
        from scene_edit_agent import run_stage

        run_stage(llm, source_goal, SYSTEM_PROMPT, image_path, source_dir, resolution, args)
        run_stage(llm, edit_goal, SYSTEM_PROMPT, image_path, destination, resolution, args,
                  previous_code=extract_python(source_code.read_text(encoding="utf-8")),
                  previous_render=source_dir / "render.png")
    else:
        if not source_code.is_file():
            save_code(source_code, llm.generate_code(
                prompt=source_goal, system_prompt=SYSTEM_PROMPT, reference_image=image_path))
        edited_code = destination / "scene.py"
        if not edited_code.is_file():
            save_code(edited_code, llm.generate_code(
                prompt=edit_goal, system_prompt=SYSTEM_PROMPT, reference_image=image_path,
                previous_code=extract_python(source_code.read_text(encoding="utf-8"))))
        if args.render:
            for script in (source_code, edited_code):
                ensure_render_passes(script, resolution, args)

    if args.target_guided:
        from scene_edit_agent import run_stage

        guided_dir = example / "target_guided"
        guided_dir.mkdir(exist_ok=True)
        guided_args = argparse.Namespace(**vars(args))
        guided_args.agent_iterations = args.agent_iterations or 1
        run_stage(llm, edit_goal + "\nUse the additional ground-truth edited image as the visual target.",
                  SYSTEM_PROMPT, image_path, guided_dir, resolution, guided_args,
                  previous_code=extract_python(source_code.read_text(encoding="utf-8")),
                  target_image=target_path)
    return example


def select_indices(tasks, *, start, allowed, limit, per_task, seed):
    eligible = (index for index, task in enumerate(tasks)
                if index >= start and (not allowed or task in allowed))
    if per_task is None:
        from itertools import islice

        return islice(eligible, limit)
    groups = {}
    for index in eligible:
        groups.setdefault(tasks[index], []).append(index)
    rng = random.Random(seed)
    selected = []
    for task, indices in sorted(groups.items()):
        count = min(per_task, len(indices))
        selected.extend(rng.sample(indices, count))
        print(f"{task}: selected {count} of {len(indices)} eligible rows", flush=True)
    return sorted(selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("openai", "vllm", "copilot"), default="openai")
    parser.add_argument("--model")
    parser.add_argument("--reasoning-effort", default="medium")
    parser.add_argument("--llm-timeout", type=int, default=1200)
    parser.add_argument("--vllm-url")
    parser.add_argument("--vllm-max-tokens", type=int, default=32768)
    parser.add_argument("--vllm-thinking", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--copilot", default="copilot")
    parser.add_argument("--task", action="append", help="Filter by dataset task. Repeat to select multiple tasks.")
    parser.add_argument("--revision", help="Optional Hugging Face dataset revision")
    parser.add_argument("--start", type=int, default=0, help="First original dataset row index")
    parser.add_argument("--limit", type=int, help="Maximum number of matching rows to attempt")
    parser.add_argument("--samples-per-task", type=int,
                        help="Randomly sample up to this many rows per task, without replacement")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for per-task sampling")
    parser.add_argument("--agent-iterations", type=int,
                        help="Maximum attempts per stage. Retry only when a candidate cannot render.")
    parser.add_argument("--target-guided", action=argparse.BooleanOptionalAction, default=True,
                        help="Generate and render a separate edit conditioned on the ground-truth image")
    parser.add_argument("--render", action="store_true", help="Render the generated scripts using the configured Blender launcher")
    parser.add_argument("--blender", default="blender")
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--render-timeout", type=int, default=120)
    args = parser.parse_args()
    if args.start < 0 or (args.limit is not None and args.limit < 1):
        parser.error("--start must be nonnegative and --limit must be positive")

    if args.samples_per_task is not None:
        if args.samples_per_task < 1:
            parser.error("--samples-per-task must be positive")
        if args.limit is not None:
            parser.error("Use --samples-per-task or --limit")
    if args.agent_iterations is not None and args.agent_iterations < 1:
        parser.error("--agent-iterations must be positive")

    from datasets import load_dataset

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    # Materialize the split in the HF cache before iteration. A limited run
    # can then exit without interrupting a streaming Parquet scanner.
    dataset = load_dataset(DATASET, split="train", revision=args.revision)
    dataset = dataset.select_columns(["task", "image_path", "input_image", "edited_image", "instruction"])
    llm = LLMBackend(backend=args.backend, model=args.model, copilot=args.copilot,
                     reasoning_effort=args.reasoning_effort, timeout=args.llm_timeout,
                     vllm_url=args.vllm_url, vllm_max_tokens=args.vllm_max_tokens,
                     vllm_thinking=args.vllm_thinking)
    settings = (DATASET, args.revision, llm.backend, llm.model, args.reasoning_effort,
                args.vllm_url, args.vllm_max_tokens, args.vllm_thinking,
                SYSTEM_PROMPT, SOURCE_PROMPT, EDIT_PROMPT)
    if args.agent_iterations is not None:
        settings += ("agent-render-repair", args.agent_iterations, args.blender,
                     args.samples, args.render_timeout)
    cache_key = digest(json.dumps(settings, ensure_ascii=False).encode())[:16]

    attempted = failed = 0
    tasks = list(dataset["task"])
    indices = select_indices(tasks, start=args.start, allowed=args.task, limit=args.limit,
                             per_task=args.samples_per_task, seed=args.seed)
    for index in indices:
        attempted += 1
        try:
            row = dataset[index]
            output = run_sample(row, index, args, llm, cache_key)
            print(f"[{index}] {row['task']}: {output}", flush=True)
        except Exception:
            failed += 1
            print(f"[{index}] failed\n{traceback.format_exc()}", flush=True)
    print(f"Processed {attempted} examples, {failed} failed.")
    return int(failed > 0 or attempted == 0)


if __name__ == "__main__":
    raise SystemExit(main())
