"""MS-Swift GRPO reward: original correctness + repair-assisted DINO cosine."""
import os
import time
import sys
import json
import traceback
import uuid
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import threading

import torch
import torch.nn.functional as F
from PIL import Image
try:
    from swift.rewards import ORM, orms
except ImportError:
    from swift.plugin import ORM, orms

sys.path.insert(0, os.environ.get('SCENE_PROJECT_DIR', str(Path(__file__).resolve().parent)))
from blender_backend import render_scene
from model_backend import extract_python, LLMBackend
from scene_thinking import scene_answer_offset

import torch
from transformers import AutoModel, AutoImageProcessor
from transformers.integrations.deepspeed import (
    unset_hf_deepspeed_config,
    set_hf_deepspeed_config,
)
import transformers.integrations.deepspeed as hf_ds

def load_dino(model_name, device):
    # Preserve the policy model's DeepSpeed configuration.
    ref = getattr(hf_ds, "_hf_deepspeed_config_weak_ref", None)
    old_config = ref() if ref is not None else None

    unset_hf_deepspeed_config()

    try:
        processor = AutoImageProcessor.from_pretrained(
            model_name
        )

        model = AutoModel.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        )

        model = model.to(device)
        model.eval()
        model.requires_grad_(False)

    finally:
        if old_config is not None:
            set_hf_deepspeed_config(old_config)

    return processor, model

REPAIR_SYSTEM = '''You are a Blender 5.0.1 Python expert. Repair the supplied script using the error traceback. Your output will be saved as scene.py and executed by render_scene() in blender_backend.py in a fresh headless Blender scene. It must pass ast.parse() and execute successfully, construct all geometry and materials at execution time, and assign an active camera to bpy.context.scene.camera. Define variables and invoke scene construction functions. Fix syntax, indentation, imports, undefined names and invalid Blender APIs. Do not access source images, external files, network, subprocesses or PIL. Do not render, save or exit Blender. Make minimal corrections only; preserve geometry, materials, object counts, layout and camera. Do not redesign the scene or remove objects to bypass errors. Return the entire executable Python script only, without Markdown fences or explanations.'''

class SceneReward(ORM):
    require_thinking = False

    def __init__(self, *args, **kwargs):
        super().__init__()
        self.root = Path(os.getenv('SCENE_REWARD_DIR', './reward_outputs')).resolve()
        self.workers = int(os.getenv('SCENE_REWARD_WORKERS', '2'))
        self.attempts = int(os.getenv('SCENE_REPAIR_ATTEMPTS', '1'))
        self.rank = int(os.getenv('RANK', '0'))
        device = os.getenv('SCENE_DINO_DEVICE', 'cuda')
        if device == 'cuda':
            local_rank = int(os.getenv('LOCAL_RANK', '0'))
            device = f'cuda:{local_rank if torch.cuda.device_count() > 1 else 0}'
        self.device = torch.device(device)
        self.dino_dtype = torch.bfloat16 if self.device.type == 'cuda' else torch.float32
        self.dino = None
        self.patch_grpo_enabled = False
        if os.getenv('SCENE_ALLOW_EXECUTION') != '1':
            raise RuntimeError('Configure isolated Blender execution before setting SCENE_ALLOW_EXECUTION=1')

    def render(self, text, folder, size, *, attribution=False):
        folder.mkdir(parents=True, exist_ok=True)
        (folder/'candidate.txt').write_text(text, encoding='utf-8')
        try:
            fast_mode = os.getenv('SCENE_PATCH_FAST_RENDER', '1')
            paths = render_scene(extract_python(text), folder, resolution=size,
                blender_path=os.environ['SCENE_BLENDER'], samples=int(os.getenv('SCENE_RENDER_SAMPLES','8')),
                timeout=int(os.getenv('SCENE_RENDER_TIMEOUT','120')),
                rgb_only=not attribution and os.getenv('SCENE_RGB_ONLY','1') == '1',
                **({'patch_grids': [16], 'attribution_only': fast_mode in ('1', '2'), 'combined_index': fast_mode == '2'} if attribution else {}),
                threads=int(os.getenv('SCENE_BLENDER_THREADS','2')))
            with Image.open(paths['render']) as im:
                result = im.convert('RGB')
            if result.size != size: raise ValueError('Unexpected render size')
            return result, ''
        except Exception:
            error = traceback.format_exc()
            (folder/'error.log').write_text(error)
            return None, error

    def evaluate_render(self, task):
        text, source, folder = task
        folder.mkdir(parents=True, exist_ok=True)
        if text is None:
            return dict(source=source, folder=folder, chosen=None, original_success=False,
                        final_success=False, repair_attempts=0, format_error=True)
        with Image.open(source) as im: ref = im.convert('RGB')
        ref.save(folder/'reference.png')
        (folder/'code_before_repair.py').write_text(text, encoding='utf-8')
        t0 = time.perf_counter()
        original_dir = folder / 'original'
        attribute = self.patch_grpo_enabled and min(ref.size) >= 16
        original, error = self.render(text, original_dir, ref.size, attribution=attribute)
        patch_ready = attribute and original is not None
        if attribute and original is None:
            # Preserve the baseline render/repair reward if attribution fails.
            original, error = self.render(text, folder/'original_scalar_fallback', ref.size)

        timings = dict(original_render=time.perf_counter()-t0, copilot=0.0, repaired_render=0.0)
        chosen, candidate = original, text
        repair_error = ''
        final_code = text if original is not None else None
        attempts = 0
        if original is None and text.strip() and self.attempts:
            teacher = LLMBackend(backend='copilot', model=os.getenv('SCENE_REPAIR_MODEL') or None,
                copilot=os.getenv('SCENE_COPILOT','copilot'), timeout=int(os.getenv('SCENE_REPAIR_TIMEOUT','1200')))
            feedback = error
            for i in range(self.attempts):
                attempts += 1
                attempt = folder/f'repair_{i:02d}'
                attempt.mkdir(exist_ok=True)
                try:
                    t0 = time.perf_counter()
                    candidate = teacher.generate_code(prompt='Fix the execution errors in scene.py.',
                        system_prompt=REPAIR_SYSTEM, previous_code=candidate, feedback=feedback[-8000:])
                    timings["copilot"] += time.perf_counter()-t0
                    final_code = candidate
                    t0 = time.perf_counter()
                    chosen, repair_error = self.render(candidate, attempt, ref.size)
                    timings["repaired_render"] += time.perf_counter()-t0
                except SyntaxError as exc:
                    timings["copilot"] += time.perf_counter()-t0
                    repair_error = traceback.format_exc()
                    candidate = getattr(exc, 'generated_code', candidate)
                    final_code = candidate
                except Exception:
                    # Provider/auth/network failures are infrastructure failures, not policy failures.
                    (attempt/'provider_error.log').write_text(traceback.format_exc())
                    raise
                if final_code is not None: (attempt/'code_output.py').write_text(final_code, encoding='utf-8')
                (attempt/'error.log').write_text(repair_error)
                if chosen is not None: break
                feedback = repair_error
        if final_code is not None: (folder/'code_after_repair.py').write_text(final_code, encoding='utf-8')
        white = Image.new('RGB', ref.size, 'white')
        (original if original is not None else white).save(folder/'original_render.png')
        (chosen if chosen is not None else white).save(folder/'repaired_render.png')
        result = dict(source=source, folder=folder, chosen=chosen, original_success=original is not None,
                      final_success=chosen is not None, repair_attempts=attempts, timings=timings,
                      error=error, repair_error=repair_error)
        if self.patch_grpo_enabled:
            result['patch_ready'] = patch_ready
        return result

    def load_dino(self):
        if self.dino is None:
            from transformers import AutoImageProcessor, AutoModel
            device = self.device

            self.processor, self.dino = load_dino(
                "facebook/dinov2-base",
                device,
            )
    @torch.inference_mode()
    def features(self, images):
        self.load_dino()
        inputs = self.processor(images=images, return_tensors='pt').to(self.device)
        inputs = {k: v.to(self.dino_dtype) if v.is_floating_point() else v for k, v in inputs.items()}
        return F.normalize(self.dino(**inputs).last_hidden_state[:,0].float(), dim=-1).cpu()

    @lru_cache(maxsize=4096)
    def source_feature(self, path):
        with Image.open(path) as im: return self.features([im.convert('RGB')])[0]

    @torch.inference_mode()
    def patch_features(self, images):
        self.load_dino()
        size = self.dino.config.patch_size * 16
        # Resize the entire frame so the DINO grid and Blender attribution
        # share the same top-left origin; the scalar reward keeps its transform.
        resized = [image.resize((size, size), Image.Resampling.BICUBIC) for image in images]
        inputs = self.processor(images=resized, do_resize=False, do_center_crop=False,
                                return_tensors='pt').to(self.device)
        inputs = {k: v.to(self.dino_dtype) if v.is_floating_point() else v for k, v in inputs.items()}
        features = self.dino(**inputs).last_hidden_state[:, -256:].float()
        if features.shape[1] != 256:
            raise ValueError('Expected a 16 x 16 DINO patch grid')
        return F.normalize(features, dim=-1).cpu()

    @lru_cache(maxsize=128)
    def source_patches(self, path):
        with Image.open(path) as im:
            return self.patch_features([im.convert('RGB')])[0]

    def collect_patch_rewards(self, results, batch_size):
        records = [None] * len(results)
        indices = [i for i, result in enumerate(results) if result.pop('patch_ready', False)
                   and (result['folder'] / 'original' / 'patch_attribution.npz').is_file()
                   and (result['folder'] / 'original' / 'provenance.json').is_file()]
        for start in range(0, len(indices), batch_size):
            batch = indices[start:start+batch_size]
            features = self.patch_features([results[i]['chosen'] for i in batch])
            for i, feature in zip(batch, features):
                result = results[i]
                scores = (self.source_patches(result['source']) * feature).sum(-1).clamp(-1, 1)
                records[i] = (scores.numpy(), result['folder'] / 'original')
        return records

    def task_key(self, text, path):
        if not isinstance(text, str) or not isinstance(path, str):
            raise TypeError('Expected text completions and source_image path strings')
        offset = scene_answer_offset(text, require_thinking=self.require_thinking)
        # Keep format failures distinct from a valid block with an empty answer.
        return (None if offset is None else text[offset:].strip()), path

    def __call__(self, completions, source_image=None, images=None, **kwargs):
        if source_image is None:
            if images is None: raise ValueError('Reward requires source_image or images column')
            source_image = [x[0] for x in images]
        if len(source_image) != len(completions): raise ValueError('Completion/image alignment mismatch')
        keys = [self.task_key(text, path) for text, path in zip(completions, source_image)]
        pipeline = getattr(self, '_async_pipeline', None)
        if pipeline is not None:
            rewards, records = pipeline.collect(keys)
        else:
            batch = self.root / f'rank_{self.rank:03d}' / uuid.uuid4().hex
            tasks = [(text, path, batch/f'{i:04d}') for i, (text, path) in enumerate(keys)]
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                results = list(pool.map(self.evaluate_render, tasks))
            rewards, records = self.score_results(results)
        if self.patch_grpo_enabled:
            self.patch_records = records
        return rewards

    def score_results(self, results):
        """Score a microbatch without mutating the rollout's patch_records."""
        scores = [0.0]*len(results)
        valid = [i for i,r in enumerate(results) if r['final_success']]
        bs = int(os.getenv('SCENE_DINO_BATCH','8'))
        for start in range(0,len(valid),bs):
            ids = valid[start:start+bs]
            feats = self.features([results[i]['chosen'] for i in ids])
            for i, feat in zip(ids, feats):
                scores[i] = float(torch.dot(self.source_feature(results[i]['source']), feat).clamp(-1,1))
        records = self.collect_patch_rewards(results, bs) if self.patch_grpo_enabled else [None] * len(results)
        rewards = []
        for r, cosine in zip(results,scores):
            if r.get('format_error', False):
                reward = -1.0
            else:
                corr = 0.0 if r['original_success'] else -0.1
                reward = corr + cosine
                r.update(R_corr=corr, R_cos=cosine)
            rewards.append(reward)
            folder = r.pop('folder'); r.pop('chosen')
            r['reward'] = reward
            (folder/'result.json').write_text(json.dumps(r,indent=2))
        return rewards, records

orms['scene_reward'] = SceneReward
