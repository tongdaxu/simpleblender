"""Bounded generation and render repair for CompBench scenes."""
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from blender_backend import render_scene
from model_backend import extract_python


def atomic_write(path, text):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def write_json(path, data):
    atomic_write(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")


RENDER_FILES = ("render.png", "ao.png", "contour.png", "depth.png", "depth.exr",
                "scene.blend", "blender.log")


def has_render_passes(folder):
    return all((folder / name).is_file() for name in RENDER_FILES)


def publish_render_passes(source, destination):
    for name in RENDER_FILES:
        target = destination / name
        temporary = target.with_suffix(target.suffix + ".tmp")
        shutil.copyfile(source / name, temporary)
        temporary.replace(target)


def ensure_render_passes(script, resolution, args):
    folder = script.parent
    if has_render_passes(folder):
        return
    # Keep existing artifacts available if a backfill render fails.
    with TemporaryDirectory(prefix=".render-", dir=folder) as directory:
        staging = Path(directory)
        render_scene(script.read_text(encoding="utf-8"), staging, resolution=resolution,
                     blender_path=args.blender, samples=args.samples,
                     timeout=args.render_timeout, rgb_only=False)
        publish_render_passes(staging, folder)


def run_stage(llm, goal, system_prompt, reference, output, resolution, args,
              *, previous_code=None, previous_render=None, target_image=None):
    """Publish the first valid render within the attempt budget."""
    final_code = output / "scene.py"
    final_render = output / "render.png"
    manifest = output / "agent_result.json"
    if manifest.is_file() and final_code.is_file() and final_render.is_file():
        ensure_render_passes(final_code, resolution, args)
        return

    attempts_dir = output / "attempts"
    attempts_dir.mkdir(parents=True, exist_ok=True)
    feedback = None
    seen = {}
    for index in range(1, args.agent_iterations + 1):
        attempt = attempts_dir / f"{index:02d}"
        attempt.mkdir(exist_ok=True)
        state_path = attempt / "result.json"
        code_path = attempt / "candidate.py"
        if state_path.is_file():
            state = json.loads(state_path.read_text(encoding="utf-8"))
            code = code_path.read_text(encoding="utf-8") if code_path.is_file() else None
        else:
            code = code_path.read_text(encoding="utf-8") if code_path.is_file() else None
            try:
                if code is None:
                    code = llm.generate_code(
                        prompt=goal, system_prompt=system_prompt, reference_image=reference,
                        previous_code=previous_code, previous_render=previous_render, feedback=feedback,
                        **({"target_image": target_image} if target_image is not None else {}),
                    )
                code = extract_python(code) + "\n"
            except (SyntaxError, ValueError) as exc:
                code = getattr(exc, "generated_code", None) or code
                if code:
                    atomic_write(code_path, code)
                state = {"status": "invalid_code", "feedback": f"Fix the Python parse failure: {exc}"}
            else:
                atomic_write(code_path, code)
                code_id = hashlib.sha256(code.encode()).hexdigest()
                if code_id in seen:
                    state = {"status": "duplicate", "feedback":
                             f"This script repeats attempt {seen[code_id]}. Make a substantive revision. "
                             f"Previous feedback: {feedback or 'Address the stage goal.'}"}
                else:
                    rendered = attempt / "render.png"
                    try:
                        render_ok = attempt / "render.ok"
                        if not render_ok.is_file() or not has_render_passes(attempt):
                            render_scene(code, attempt, resolution=resolution, blender_path=args.blender,
                                         samples=args.samples, timeout=args.render_timeout, rgb_only=False)
                        with Image.open(rendered) as image:
                            if image.size != resolution:
                                raise ValueError(f"Rendered image has unexpected size {image.size}")
                            image.verify()
                        atomic_write(render_ok, "ok\n")
                    except (RuntimeError, subprocess.SubprocessError, ValueError, OSError) as exc:
                        if isinstance(exc, (FileNotFoundError, PermissionError)) and not rendered.exists():
                            raise
                        log_file = attempt / "blender.log"
                        log = log_file.read_text(encoding="utf-8", errors="replace")[-4000:] if log_file.is_file() else ""
                        state = {"status": "render_failed", "feedback":
                                 f"Fix the Blender failure and keep the scene executable.\n{str(exc)[-2000:]}\n{log}"}
                    else:
                        state = {"status": "rendered"}
            write_json(state_path, state)

        if state["status"] == "rendered":
            ensure_render_passes(code_path, resolution, args)
            atomic_write(final_code, code)
            publish_render_passes(attempt, output)
            write_json(manifest, {"status": "rendered", "selected_attempt": attempt.name,
                                  "attempts_used": index})
            return

        if code and state["status"] != "duplicate":
            seen.setdefault(hashlib.sha256(code.encode()).hexdigest(), index)
            previous_code = code
        previous_render = None
        feedback = state["feedback"]

    raise RuntimeError(f"No renderable candidate after {args.agent_iterations} attempts in {output}")
