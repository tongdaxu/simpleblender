"""Patch-conditioned token advantages for the Swift HF GRPO trainer."""
import json
from itertools import accumulate

import numpy as np
import torch

from scene_thinking import scene_answer_offset

GRID = 16


def byte_level_decoder():
    """Build the reversible byte alphabet used by Qwen's byte-level BPE."""
    visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
    decoder = {chr(byte): byte for byte in visible}
    escaped = (byte for byte in range(256) if byte not in visible)
    decoder.update((chr(256 + i), byte) for i, byte in enumerate(escaped))
    return decoder


BYTE_LEVEL_DECODER = byte_level_decoder()


def token_byte_spans(tokenizer, token_ids):
    """Recover sampled byte spans, even for noncanonical BPE segmentations."""
    specials = set(tokenizer.all_special_ids)
    pieces = tokenizer.convert_ids_to_tokens(token_ids)
    kept = [token for token, piece in zip(token_ids, pieces, strict=True)
            if token not in specials or piece in {"<think>", "</think>"}]
    try:
        raw = [b'' if token in specials and piece not in {'<think>', '</think>'} else bytes(BYTE_LEVEL_DECODER[c] for c in piece)
               for token, piece in zip(token_ids, pieces, strict=True)]
    except (KeyError, TypeError):
        return None
    text = b''.join(raw)
    decoded = tokenizer.decode(kept, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if text != decoded.encode('utf-8'):
        return None
    end = np.array(list(accumulate(map(len, raw))), dtype=np.int64)
    return text, end - np.array(list(map(len, raw))), end


def token_patch_advantages(tokenizer, token_ids, folder, patch_advantage, *, require_thinking=False):
    spans = token_byte_spans(tokenizer, token_ids)
    if spans is None:
        return None
    decoded, starts, ends = spans
    source = (folder / 'scene.py').read_text(encoding='utf-8')
    source_bytes = source.encode('utf-8')
    text = decoded.decode("utf-8")
    answer_offset = scene_answer_offset(text, require_thinking=require_thinking)
    if answer_offset is None:
        return None
    offset = decoded.find(source_bytes, len(text[:answer_offset].encode("utf-8")))
    if offset < 0 or decoded.find(source_bytes, offset + 1) >= 0:
        return None
    snippets = json.loads((folder / 'provenance.json').read_text())['snippets']
    with np.load(folder / 'patch_attribution.npz', allow_pickle=False) as data:
        weights = data[f'patch_to_snippet_{GRID}']
    if weights.shape != (GRID**2, len(snippets)):
        raise ValueError(f'Invalid attribution matrix at {folder}')
    # Merge overlapping snippets by max, so multiple traces of the same
    # source span do not multiply the reward of the patch.
    credit = np.zeros((GRID**2, len(token_ids)), dtype=np.float32)
    positions = list(accumulate((len(c.encode('utf-8')) for c in source), initial=0))
    for snippet in snippets:
        left = offset + positions[snippet['start_char']]
        right = offset + positions[snippet['end_char']]
        first = np.searchsorted(ends, left, side='right')
        last = np.searchsorted(starts, right, side='left')
        section = credit[:, first:last]
        np.maximum(section, weights[:, snippet['id'], None], out=section)
    mass = credit.sum(axis=0)
    valid = (mass > 0) & (ends > starts)
    advantage = (patch_advantage @ credit) / np.maximum(mass, 1e-8)
    return advantage, valid


def grouped_patch_advantages(scores, valid, group_size):
    scores = scores.reshape(-1, group_size, GRID**2)
    valid = valid.reshape(-1, group_size, 1)
    count = valid.sum(dim=1, keepdim=True)
    mean = (scores * valid).sum(dim=1, keepdim=True) / count.clamp_min(1)
    centered = (scores - mean) * valid
    std = (centered.square().sum(dim=1, keepdim=True) / (count - 1).clamp_min(1)).sqrt()
    return (centered / (std + 1e-4)).reshape(-1, GRID**2)


def install_patch_grpo(trainer, weight):
    from swift.rlhf_trainers.utils import get_even_process_data

    rewards = [func for func in trainer.reward_funcs if hasattr(func, 'collect_patch_rewards')]
    if len(rewards) != 1:
        raise ValueError('Patch GRPO requires exactly one scene_reward plugin')
    if (getattr(trainer, 'dynamic_num_samples', False) or getattr(trainer, 'dynamic_sample', False)
            or getattr(trainer, 'multi_turn_scheduler', None)
            or getattr(trainer, 'enable_server_multi_turn', False)
            or getattr(trainer.template, 'sequence_parallel_size', 1) != 1
            or getattr(trainer.args, 'use_liger_kernel', False)):
        raise ValueError('Patch GRPO needs fixed single-turn groups, sequence parallel 1, and Liger disabled')
    if not hasattr(trainer, '_postprocess_batch'):
        raise ValueError('Patch GRPO requires the Swift trainer with per-token GRPOBatch advantages')
    reward, = rewards
    reward.patch_grpo_enabled = True
    postprocess = trainer._postprocess_batch
    tokenizer = trainer.template.tokenizer

    def add_patch_advantages(samples, batches):
        postprocess(samples, batches)
        if getattr(trainer, 'dynamic_num_samples', False):
            raise ValueError('Patch GRPO does not support dynamic completion groups')
        records = reward.patch_records
        if len(records) != len(samples):
            raise RuntimeError('Patch rewards are not aligned with Swift rollout samples')
        chunks = trainer.split_by_mini_batches(samples)
        if len(chunks) != len(batches) or any(
                a is not b for a, b in zip((x for chunk in chunks for x in chunk), samples, strict=True)):
            raise RuntimeError('Unexpected Swift per-token batch ordering')
        device = trainer.accelerator.device
        local = np.zeros((len(records), GRID**2 + 1), dtype=np.float32)
        for i, record in enumerate(records):
            if record is not None:
                local[i, :-1], local[i, -1] = record[0], 1
        gathered = trainer.accelerator.gather(torch.from_numpy(local).to(device))
        mode = 'train' if trainer.model.training else 'eval'
        size = trainer.num_generations if mode == 'train' else trainer.num_generations_eval
        global_adv = grouped_patch_advantages(gathered[:, :-1], gathered[:, -1:].bool(), size)
        local_adv = get_even_process_data(trainer, global_adv).cpu().numpy()
        metric = np.zeros(3, dtype=np.float64)
        cursor = 0
        for chunk, batch in zip(chunks, batches, strict=True):
            grpo = batch['grpo_batch']
            for row, sample in enumerate(chunk):
                record = records[cursor]
                patch_adv = local_adv[cursor]
                cursor += 1
                mask = grpo.completion_mask[row].bool()
                encoded = sample.encoded
                labels = encoded['labels']
                token_ids = [int(token) for token in labels if int(token) != -100]
                metric[0] += len(token_ids)
                if record is None or not np.any(patch_adv):
                    continue
                if len(token_ids) != int(mask.sum()):
                    raise RuntimeError('Patch GRPO token count does not match Swift completion mask')
                mapped = token_patch_advantages(tokenizer, token_ids, record[1], patch_adv,
                                                require_thinking=reward.require_thinking)
                if mapped is None:
                    continue
                values, valid = mapped
                grpo.advantages[row, mask] += weight * torch.as_tensor(values, device=device,
                                                                      dtype=grpo.advantages.dtype)
                metric[1] += valid.sum()
                metric[2] += np.abs(values[valid]).sum()
        totals = trainer.accelerator.reduce(torch.as_tensor(metric, device=device), reduction='sum').tolist()
        available = gathered[:, -1].bool()
        trainer._metrics[mode]['patch_grpo/reward_mean'].append(
            gathered[available, :-1].mean().item() if available.any() else 0.0)
        trainer._metrics[mode]['patch_grpo/render_coverage'].append(available.float().mean().item())
        trainer._metrics[mode]['patch_grpo/token_coverage'].append(totals[1] / max(totals[0], 1))
        trainer._metrics[mode]['patch_grpo/advantage_abs_mean'].append(totals[2] / max(totals[1], 1))

    trainer._postprocess_batch = add_patch_advantages
