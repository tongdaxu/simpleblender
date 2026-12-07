"""Within-rollout vLLM/Blender/DINO overlap, with exact reward-key matching.

No trainer collectives or policy updates run on background threads. One DINO
consumer per rank owns the feature caches during a rollout.
"""
from collections import defaultdict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from functools import wraps
from pathlib import Path
from queue import Queue, Empty
from threading import Thread
from unittest.mock import patch
import os
import time
import uuid
import warnings


class RewardPipeline:
    def __init__(self, reward, *, batch_size=8, batch_wait=0.02):
        if reward.workers < 1 or batch_size < 1 or batch_wait < 0:
            raise ValueError('Invalid asynchronous reward worker/batch settings')
        self.reward = reward
        self.batch_size = batch_size
        self.batch_wait = batch_wait
        self.root = reward.root / f'rank_{reward.rank:03d}' / uuid.uuid4().hex
        self.pool = ThreadPoolExecutor(max_workers=reward.workers)
        self.ready = Queue()
        self.pending = defaultdict(deque)
        self.count = self.hits = self.misses = 0
        self.dino_wall = 0.0
        self.started = time.perf_counter()
        self.first_submit = None
        self.first_scored = None
        self.consumer = Thread(target=self._consume, name='scene-dino')
        self.consumer.start()

    def submit(self, key):
        text, path = key
        result = Future()
        task = (text, path, self.root / f'{self.count:04d}')
        self.count += 1
        if self.first_submit is None:
            self.first_submit = time.perf_counter() - self.started
        render = self.pool.submit(self.reward.evaluate_render, task)
        render.add_done_callback(lambda done: self.ready.put((done, result)))
        self.pending[key].append(result)
        return result

    def _consume(self):
        # CUDA current-device state is thread-local; do not use the policy's
        # DeepSpeed configuration or distributed collectives in this thread.
        stream = None
        while True:
            item = self.ready.get()
            if item is None:
                return
            batch = [item]
            deadline = time.monotonic() + self.batch_wait
            while len(batch) < self.batch_size:
                try:
                    batch.append(self.ready.get(timeout=max(0, deadline-time.monotonic())))
                except Empty:
                    break
                # close() sends the sentinel only after every render callback.
                if batch[-1] is None:
                    batch.pop()
                    self.ready.put(None)
                    break
            valid, results = [], []
            for render, result in batch:
                try:
                    results.append(render.result())
                    valid.append(result)
                except BaseException as exc:
                    result.set_exception(exc)
            if not results:
                continue
            t0 = time.perf_counter()
            try:
                device = getattr(self.reward, 'device', None)
                if getattr(device, 'type', None) == 'cuda':
                    import torch
                    context = torch.cuda.device(device)
                else:
                    context = nullcontext()
                with context:
                    if getattr(device, 'type', None) == 'cuda':
                        if stream is None:
                            stream = torch.cuda.Stream(device=device)
                        with torch.cuda.stream(stream):
                            scores, records = self.reward.score_results(results)
                        stream.synchronize()
                    else:
                        scores, records = self.reward.score_results(results)
                pairs = list(zip(scores, records, valid, strict=True))
                for score, record, future in pairs:
                    future.set_result((score, record))
                if self.first_scored is None:
                    self.first_scored = time.perf_counter() - self.started
            except BaseException as exc:
                for future in valid:
                    if not future.done():
                        future.set_exception(exc)
            finally:
                self.dino_wall += time.perf_counter() - t0

    def collect(self, keys):
        # Submit all misses before waiting, and consume each duplicate once.
        futures = []
        for key in keys:
            pending = self.pending[key]
            if pending:
                self.hits += 1
            else:
                self.misses += 1
                self.submit(key)
            futures.append(pending.popleft())
        pairs = [future.result() for future in futures]
        return [p[0] for p in pairs], [p[1] for p in pairs]

    def close(self):
        self.pool.shutdown(wait=True)
        self.ready.put(None)
        self.consumer.join()
        unused = sum(map(len, self.pending.values()))
        print(f'[scene async] rank={self.reward.rank} submitted={self.count} '
              f'hits={self.hits} misses={self.misses} unused={unused} '
              f'first_submit={self.first_submit} first_scored={self.first_scored} '
              f'dino_wall={self.dino_wall:.2f}s total={time.perf_counter()-self.started:.2f}s',
              flush=True)


def source_path(request):
    """Only use explicit local paths, never infer identity from pixel content."""
    def get(key):
        return request.get(key) if isinstance(request, dict) else getattr(request, key, None)
    extra = get('extra')
    source = get('source_image') or (extra.get('source_image') if isinstance(extra, dict) else None)
    if not isinstance(source, str):
        images = get('images')
        if isinstance(images, (list, tuple)) and len(images) == 1:
            source = images[0]
            if isinstance(source, dict):
                source = source.get('path')
    return source if isinstance(source, str) and Path(source).is_file() else None


def install_async_reward(trainer):
    """Hook the synchronous colocated engine's finished RequestOutput events.

    The original Swift inference call is untouched (including seed, batching,
    logprobs, VGGT hooks, and output ordering). If early decoding cannot be
    matched to the final reward inputs, the regular reward call submits misses.
    """
    args = trainer.args
    if (not getattr(args, 'use_vllm', False) or getattr(args, 'vllm_mode', None) != 'colocate'
            or getattr(args, 'vllm_tensor_parallel_size', 1) != 1
            or getattr(args, 'async_generate', False)
            or getattr(trainer, 'dynamic_num_samples', False)
            or getattr(trainer, 'dynamic_sample', False)
            or getattr(args, 'dynamic_sample', False)
            or getattr(trainer, 'multi_turn_scheduler', None)
            or getattr(trainer, 'enable_server_multi_turn', False)):
        raise ValueError('Scene async reward requires synchronous colocate TP=1, fixed single-turn GRPO')
    rewards = [r for r in trainer.reward_funcs if hasattr(r, 'score_results') and hasattr(r, 'task_key')]
    if len(rewards) != 1:
        raise ValueError('Scene async reward requires exactly one scene_reward plugin')
    reward, = rewards
    swift_engine = trainer.engine
    engine = swift_engine.engine
    if getattr(swift_engine, 'use_async_engine', False) or not all(
            callable(getattr(obj, name, None)) for obj, name in (
                (swift_engine, 'infer'), (swift_engine, '_batch_encode'),
                (swift_engine, '_add_request'), (engine, 'step'),
                (trainer, '_generate_and_score_completions'))):
        raise RuntimeError('Unsupported Swift/vLLM engine for scene async reward')
    infer = swift_engine.infer
    rollout = trainer._generate_and_score_completions
    batch_size = int(os.getenv('SCENE_ASYNC_DINO_BATCH', os.getenv('SCENE_DINO_BATCH', '8')))
    batch_wait = float(os.getenv('SCENE_ASYNC_DINO_WAIT_MS', '20')) / 1000

    @wraps(infer)
    def infer_with_rewards(*args, **kwargs):
        pipeline = getattr(reward, '_async_pipeline', None)
        if pipeline is None:
            return infer(*args, **kwargs)
        encode, add, step = swift_engine._batch_encode, swift_engine._add_request, engine.step
        encoded_sources, requests, seen = {}, {}, set()
        early_count = 0
        hook_error = None
        t0 = time.perf_counter()

        def track_encode(*a, **kw):
            original = a[0] if a else kw.get('infer_requests')
            # Capture paths BEFORE Swift/VGGT preprocessing turns them into tensors.
            paths = [source_path(req) for req in original] if isinstance(original, (list, tuple)) else []
            inputs, errors = encode(*a, **kw)
            if not errors and len(paths) == len(inputs):
                encoded_sources.update((id(item), (item, path)) for item, path in zip(inputs, paths) if path)
            return inputs, errors

        def track_add(inputs, generation_config, *a, **kw):
            request_id = kw.get('request_id', a[0] if a else None)
            entry = encoded_sources.get(id(inputs))
            result = add(inputs, generation_config, *a, **kw)
            if entry is not None and request_id is not None:
                requests[str(request_id)] = entry
            return result

        def track_step(*a, **kw):
            nonlocal early_count, hook_error
            outputs = step(*a, **kw)
            if hook_error is not None:
                return outputs
            for output in outputs:
                entry = requests.get(str(output.request_id))
                if entry is None or not output.finished:
                    continue
                inputs, path = entry
                for choice in output.outputs:
                    identity = (str(output.request_id), choice.index)
                    if identity in seen:
                        continue
                    try:
                        text = swift_engine.template.decode_generate_ids(
                            list(choice.token_ids), template_inputs=inputs['template_inputs'])
                        pipeline.submit(reward.task_key(text, path))
                        seen.add(identity)
                        early_count += 1
                    except Exception as exc:
                        hook_error = exc
                        warnings.warn(f'Scene early reward hook disabled for this inference: {exc}')
                        return outputs
            return outputs

        with ExitStack() as stack:
            stack.enter_context(patch.object(swift_engine, '_batch_encode', track_encode))
            stack.enter_context(patch.object(swift_engine, '_add_request', track_add))
            stack.enter_context(patch.object(engine, 'step', track_step))
            result = infer(*args, **kwargs)
        print(f'[scene async] rank={reward.rank} vllm_wall={time.perf_counter()-t0:.2f}s '
              f'early_completions={early_count} mapped_requests={len(requests)}', flush=True)
        return result

    @wraps(rollout)
    def rollout_with_rewards(*args, **kwargs):
        if getattr(reward, '_async_pipeline', None) is not None:
            raise RuntimeError('Nested scene reward rollout')
        # Model construction changes HF's global DeepSpeed config: perform it
        # on the trainer thread before starting generation or DINO workers.
        reward.load_dino()
        if reward.device.type == 'cuda':
            import torch
            torch.cuda.synchronize(reward.device)
        pipeline = RewardPipeline(reward, batch_size=batch_size, batch_wait=batch_wait)
        reward._async_pipeline = pipeline
        try:
            return rollout(*args, **kwargs)
        finally:
            try:
                pipeline.close()
            finally:
                reward._async_pipeline = None

    swift_engine.infer = infer_with_rewards
    trainer._generate_and_score_completions = rollout_with_rewards
