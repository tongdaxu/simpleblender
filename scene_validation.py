"""Checkpoint-based validation; workers never import Swift or DeepSpeed."""
import json
import os
import random
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path


def prepare(row, root, processor, *, enable_thinking=False):
    from PIL import Image
    images = iter(row['images'])
    refs, messages = [], []
    for msg in row['messages']:
        if msg['role'] == 'assistant':
            break
        content = []
        for part in re.split(r'(<image>)', msg['content']):
            if part == '<image>':
                with Image.open(root / next(images)) as im:
                    ref = im.convert('RGB')
                refs.append(ref)
                content.append({'type': 'image', 'image': ref})
            elif part:
                content.append({'type': 'text', 'text': part})
        messages.append({'role': msg['role'], 'content': content})
    if len(refs) != 1:
        raise ValueError('Expected one image')
    return refs[0], processor.apply_chat_template(messages, tokenize=True,
        add_generation_prompt=True, return_dict=True, return_tensors='pt', enable_thinking=enable_thinking)


def worker(job_path):
    import torch
    from PIL import Image
    from transformers import AutoProcessor, AutoModelForImageTextToText
    from blender_backend import render_scene
    from model_backend import extract_python, LLMBackend
    from scene_thinking import scene_answer
    job = json.loads(Path(job_path).read_text())
    root = Path(job['root'])
    processor = AutoProcessor.from_pretrained(job['processor'])
    config = json.loads((Path(job['checkpoint']) / 'config.json').read_text())
    model_class = AutoModelForImageTextToText
    if config.get('scene_vggt'):
        from scene_vggt import SceneQwen38
        model_class = SceneQwen38
    model = model_class.from_pretrained(job['checkpoint'],
        torch_dtype=torch.bfloat16, attn_implementation=job['attention']).to('cuda:0').eval()
    if config.get('scene_vggt'):
        checkpoint = os.environ.get('SCENE_SFT_VGGT_CHECKPOINT')
        if not checkpoint:
            raise ValueError('VGGT checkpoint is required to validate this SFT model')
        model.configure_vggt(checkpoint, processor)
    records = []
    for i, row in job['rows']:
        out = root / f'{i:03d}'
        out.mkdir(exist_ok=True)
        ref = Image.open(Path(job['data_root']) / row['images'][0]).convert('RGB')
        ref.save(out / 'reference.png')
        error = ''
        try:
            thinking = job.get('enable_thinking', False)
            _, inputs = prepare(row, Path(job['data_root']), processor, enable_thinking=thinking)
            if config.get('scene_vggt_mode') == 'concatenation':
                from scene_vggt_tokens import expand_image_tokens

                encoded = {key: inputs[key][0] for key in
                           ('input_ids', 'attention_mask', 'mm_token_type_ids') if key in inputs}
                encoded['image_grid_thw'] = inputs['image_grid_thw']
                expand_image_tokens(encoded, model.config)
                inputs['image_grid_thw'] = encoded.pop('image_grid_thw')
                inputs.update({key: value.unsqueeze(0) for key, value in encoded.items()})
            inputs = inputs.to('cuda:0')
            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=job['max_tokens'],
                    do_sample=False, use_cache=True, synced_gpus=False)
            tokens = generated[0, inputs['input_ids'].shape[1]:]
            if thinking:
                # Preserve only the reasoning delimiters among special tokens.
                tokenizer = processor.tokenizer
                specials = set(tokenizer.all_special_ids)
                token_ids = tokens.tolist()
                pieces = tokenizer.convert_ids_to_tokens(token_ids)
                kept = [token for token, piece in zip(token_ids, pieces, strict=True)
                        if token not in specials or piece in {'<think>', '</think>'}]
                decoded = tokenizer.decode(kept, skip_special_tokens=False)
                (out / 'generated_raw.txt').write_text(decoded, encoding='utf-8')
                text = scene_answer('<think>\n' + decoded)
            else:
                text = scene_answer(processor.decode(tokens, skip_special_tokens=True))
            (out / 'generated.txt').write_text(text, encoding='utf-8')
            del generated, tokens, inputs
            records.append((i, out, ref, text, error))
        except Exception:
            records.append((i, out, ref, '', traceback.format_exc()))
    del model
    torch.cuda.empty_cache()
    from transformers import AutoImageProcessor, AutoModel
    import torch.nn.functional as F
    teacher = LLMBackend(backend='copilot', model=job['repair_model'],
                         copilot=job['copilot'], timeout=job['repair_timeout'])
    dino = AutoModel.from_pretrained(job['dino'], torch_dtype=torch.float32).to('cuda:0').eval()
    dino_processor = AutoImageProcessor.from_pretrained(job['dino'])

    @torch.inference_mode()
    def features(images):
        inputs = dino_processor(images=images, return_tensors='pt').to('cuda:0')
        return F.normalize(dino(**inputs).last_hidden_state[:, 0].float(), dim=-1)

    def render(code, folder, ref):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'candidate.txt').write_text(code, encoding='utf-8')
        try:
            outputs = render_scene(script=extract_python(code), output_dir=folder,
                resolution=ref.size, blender_path=job['blender'], samples=job['samples'], timeout=job['render_timeout'])
            with Image.open(outputs['render']) as im:
                rendered = im.convert('RGB')
            if rendered.size != ref.size:
                raise ValueError('Unexpected render size')
            return rendered, ''
        except Exception:
            return None, traceback.format_exc()

    for i, out, ref, text, error in records:
        # Preserve raw outputs even when syntax checking or rendering fails.
        (out / 'code_before_repair.py').write_text(text, encoding='utf-8')
        after_path = out / 'code_after_repair.py'
        after_path.unlink(missing_ok=True)
        final_code = None
        original, error = (None, error) if error else render(text, out / 'original', ref)
        repaired, repair_error = original, ''
        attempts = 0
        if original is None and text.strip():
            candidate, feedback = text, error
            for attempt in range(job['repair_attempts']):
                attempts += 1
                folder = out / f'repair_{attempt:02d}'
                folder.mkdir(exist_ok=True)
                try:
                    candidate = teacher.generate_code(
                        prompt=(
                            'Repair the supplied script using the traceback. The returned code will be '
                            'saved verbatim as scene.py and executed by render_scene() in blender_backend.py. '
                            'It must pass ast.parse() and execute successfully in Blender 5.0.1.'),
                        system_prompt=(
                            'You are a Blender 5.0.1 Python expert repairing generated scene.py files. '
                            'The backend runs Blender headlessly and executes scene.py in a fresh scene. '
                            'Your script must construct the complete scene at execution time, including '
                            'geometry, materials and an active camera assigned to bpy.context.scene.camera. '
                            'Define all required variables and functions and invoke any scene-building '
                            'functions yourself without requiring arguments from the backend. '
                            'Use valid Python syntax and Blender 5.0.1 bpy APIs; fix indentation, imports, '
                            'undefined names, invalid properties, operator context and runtime errors as needed. '
                            'Do not require PIL, external assets, source image files, command-line arguments, '
                            'network access or subprocesses. Do not render, save files or exit Blender; '
                            'blender_backend.py handles resolution, rendering and output files. '
                            'Make minimal corrections only. Preserve geometry, materials, layout and camera. '
                            'Do not redesign the scene or remove objects to bypass errors. '
                            'Return the entire executable Python script only, without Markdown fences, '
                            'explanations, placeholders or a diff.'),
                        previous_code=candidate, feedback=feedback[-8000:])
                    final_code = candidate
                    (folder / 'code_output.py').write_text(candidate, encoding='utf-8')
                    repaired, repair_error = render(candidate, folder, ref)
                except Exception as exc:
                    repair_error = traceback.format_exc()
                    failed_code = getattr(exc, 'generated_code', None)
                    if isinstance(failed_code, str):
                        candidate = final_code = failed_code
                        (folder / 'code_output.py').write_text(failed_code, encoding='utf-8')
                (folder / 'error.log').write_text(repair_error, encoding='utf-8')
                if repaired is not None:
                    break
                feedback = repair_error
        elif original is None:
            repair_error = 'No generated code to repair'
        if original is not None:
            final_code = text
        if final_code is not None:
            after_path.write_text(final_code, encoding='utf-8')
        images = [original, repaired]
        names = ['original', 'repaired']
        result = dict(success=original is not None, error=error, repair_attempts=attempts,
                      repaired_success=repaired is not None, repair_error=repair_error,
                      code_before_repair='code_before_repair.py',
                      code_after_repair=after_path.name if final_code is not None else None)
        for name, im in zip(names, images):
            (im if im is not None else Image.new('RGB', ref.size, 'white')).save(out / f'{name}_render.png')
            result[name + '_dino'] = None
        try:
            valid = [(name, im) for name, im in zip(names, images) if im is not None]
            if valid:
                f = features([ref] + [im for _, im in valid])
                for (name, _), score in zip(valid, (f[1:] @ f[0]).clamp(-1, 1).tolist()):
                    result[name + '_dino'] = score
        except Exception:
            result['dino_error'] = traceback.format_exc()
        (out / 'result.json').write_text(json.dumps(result))


# Import the callback base only in the training process.
if __name__ != '__main__':
    from transformers import TrainerCallback

    class SceneValidationCallback(TrainerCallback):
        def __init__(self, trainer, processor=None, *, enable_thinking=False):
            self.trainer = trainer
            override = os.getenv('SCENE_VAL_ENABLE_THINKING')
            if override not in (None, '0', '1'):
                raise ValueError('SCENE_VAL_ENABLE_THINKING must be 0 or 1')
            self.enable_thinking = override == '1' if override is not None else bool(enable_thinking)
            path = Path(os.environ['SCENE_VAL_JSONL']).resolve()
            self.data_root = path.parent
            rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
            n = min(int(os.getenv('SCENE_VAL_NUM_IMAGES', '8')), len(rows))
            self.rows = random.Random(42).sample(rows, n)
            self.every = int(os.getenv('SCENE_VAL_EVERY', '1'))
            if os.getenv('SCENE_VAL_ALLOW_COPILOT') != '1':
                raise RuntimeError('Set SCENE_VAL_ALLOW_COPILOT=1 to permit sending generated code and errors to Copilot')
            if n < 1 or self.every < 1:
                raise ValueError('Empty validation set or invalid interval')
            if os.getenv('SCENE_VAL_ALLOW_EXECUTION') != '1':
                raise RuntimeError('Configure isolated Blender execution before enabling SCENE_VAL_ALLOW_EXECUTION=1')
            self.calls = 0
            self.last_step = None

        def on_save(self, args, state, control, **kwargs):
            import torch
            import torch.distributed as dist
            from PIL import Image
            if self.last_step == state.global_step:
                return control
            self.last_step = state.global_step
            self.calls += 1
            if (self.calls - 1) % self.every:
                return control
            acc = self.trainer.accelerator
            rank, world = acc.process_index, acc.num_processes
            checkpoint = (Path(args.output_dir) / f'checkpoint-{state.global_step}').resolve()
            root = (Path(args.output_dir) / 'scene_validation' / f'step_{state.global_step:08d}').resolve()
            root.mkdir(parents=True, exist_ok=True)
            acc.wait_for_everyone()
            started = time.monotonic()
            assigned = [(i, self.rows[i]) for i in range(rank, len(self.rows), world)]
            error = ''
            try:
                if assigned:
                    if not (checkpoint / 'config.json').is_file() or not any((checkpoint / x).is_file() for x in ('model.safetensors','model.safetensors.index.json','pytorch_model.bin','pytorch_model.bin.index.json')):
                        raise RuntimeError(f'No consolidated HF model at {checkpoint}')
                    processor = os.getenv('SCENE_VAL_PROCESSOR') or (str(checkpoint) if (checkpoint / 'preprocessor_config.json').exists() else 'Qwen/Qwen3.5-9B')
                    job = dict(root=str(root), checkpoint=str(checkpoint), processor=processor,
                        data_root=str(self.data_root), rows=assigned,
                        attention=os.getenv('SCENE_VAL_ATTN_IMPL','sdpa'),
                        max_tokens=int(os.getenv('SCENE_VAL_MAX_NEW_TOKENS','16384')),
                        enable_thinking=self.enable_thinking,
                        blender=os.getenv('SCENE_VAL_BLENDER','blender'),
                        samples=int(os.getenv('SCENE_VAL_RENDER_SAMPLES','8')),
                        render_timeout=int(os.getenv('SCENE_VAL_RENDER_TIMEOUT','120')),
                        dino=os.getenv('SCENE_VAL_DINO','facebook/dinov3-vitb16-pretrain-lvd1689m'),
                        repair_model=os.getenv('SCENE_VAL_REPAIR_MODEL','gpt-6-astra'),
                        copilot=os.getenv('SCENE_VAL_COPILOT','copilot'),
                        repair_timeout=int(os.getenv('SCENE_VAL_REPAIR_TIMEOUT','1200')),
                        repair_attempts=int(os.getenv('SCENE_VAL_REPAIR_ATTEMPTS','1')))
                    job_path = root / f'job_{rank}.json'
                    job_path.write_text(json.dumps(job))
                    env = os.environ.copy()
                    visible = env.get('CUDA_VISIBLE_DEVICES')
                    device = torch.cuda.current_device()
                    env['CUDA_VISIBLE_DEVICES'] = visible.split(',')[device] if visible else str(device)
                    for key in list(env):
                        if key in ('RANK','LOCAL_RANK','WORLD_SIZE','LOCAL_WORLD_SIZE','MASTER_ADDR','MASTER_PORT','GROUP_RANK','ROLE_RANK','ROLE_WORLD_SIZE','GROUP_WORLD_SIZE','NODE_RANK','ACCELERATE_USE_DEEPSPEED','ACCELERATE_USE_FSDP') or key.startswith(('TORCHELASTIC_','PMI_','OMPI_COMM_WORLD_','SLURM_PROCID','SLURM_LOCALID')):
                            env.pop(key, None)
                    env['OMP_NUM_THREADS'] = os.getenv('SCENE_VAL_CPU_THREADS','4')
                    torch.cuda.empty_cache()
                    with (root / f'worker_{rank}.log').open('w') as log:
                        subprocess.run([sys.executable, str(Path(__file__).resolve()), str(job_path)],
                            env=env, stdout=log, stderr=subprocess.STDOUT, check=True,
                            timeout=int(os.getenv('SCENE_VAL_WORKER_TIMEOUT','7200')))
            except Exception:
                error = traceback.format_exc()
                (root / f'worker_{rank}_error.log').write_text(error)
            # Files are shared across ranks; recover missing results after worker failures.
            for i, row in assigned:
                out = root / f'{i:03d}'
                out.mkdir(exist_ok=True)
                if not (out / 'result.json').exists():
                    with Image.open(self.data_root / row['images'][0]) as im:
                        ref = im.convert('RGB')
                    ref.save(out / 'reference.png')
                    for name in ('original','repaired'):
                        Image.new('RGB', ref.size, 'white').save(out / f'{name}_render.png')
                    (out / 'result.json').write_text(json.dumps({'success': False, 'error': error or 'Missing worker result'}))
            acc.wait_for_everyone()
            if acc.is_main_process:
                try:
                    import wandb
                    names = ['original', 'repaired']
                    table = wandb.Table(columns=['sample','reference'] + names +
                        [n+'_success' for n in names] + [n+'_dino' for n in names] +
                        ['repair_attempts','error','repair_error','dino_error'])
                    metrics = {'eval/scene_validation_seconds':time.monotonic()-started,
                               'train/global_step':state.global_step}
                    scores = {n: [] for n in names}
                    counts = {n: 0 for n in names}
                    attempted = rescued = 0
                    for i in range(len(self.rows)):
                        out = root / f'{i:03d}'
                        result = json.loads((out / 'result.json').read_text())
                        success = [bool(result.get('success' if n == 'original' else n+'_success', False)) for n in names]
                        values = [result.get(n+'_dino') for n in names]
                        for n, ok, score in zip(names, success, values):
                            counts[n] += int(ok)
                            if score is not None:
                                scores[n].append(score)
                        attempted += int(result.get('repair_attempts',0)>0)
                        rescued += int(not success[0] and success[1])
                        table.add_data(i, wandb.Image(str(out / 'reference.png')),
                            *[wandb.Image(str(out / f'{n}_render.png')) for n in names],
                            *success, *values, result.get('repair_attempts',0),
                            *[result.get(k,'')[-1000:] for k in ('error','repair_error','dino_error')])
                    for n in names:
                        metrics[f'eval/{n}_render_success_rate'] = counts[n]/len(self.rows)
                        metrics[f'eval/{n}_dino_count'] = len(scores[n])
                        if scores[n]:
                            metrics[f'eval/{n}_dino_cos'] = sum(scores[n])/len(scores[n])
                    metrics['eval/render_success_rate'] = counts['original']/len(self.rows)
                    metrics['eval/render_success_count'] = counts['original']
                    metrics['eval/repair_attempted_count'] = attempted
                    metrics['eval/repair_rescued_count'] = rescued
                    if attempted:
                        metrics['eval/repair_rescue_rate'] = rescued/attempted
                    metrics['eval/scene_examples'] = table
                    if wandb.run is not None:
                        wandb.log(metrics)
                except Exception:
                    traceback.print_exc()
            acc.wait_for_everyone()
            return control


if __name__ == '__main__':
    worker(sys.argv[1])
