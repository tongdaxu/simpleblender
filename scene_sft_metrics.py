"""Log code-only SFT metrics without changing the training objective."""
import functools

import torch
import torch.nn.functional as F


def code_mask(labels, close_id, open_id):
    """Single assistant response per row; markers are Qwen special tokens.

    An opening marker may be masked by the chat template. A supervised
    closing marker is enough to identify the reasoning prefix. Code-only
    rows remain unchanged. An unclosed supervised think block has no code.
    """
    valid = labels.ne(-100)
    closed = labels.eq(close_id)
    opened = labels.eq(open_id)
    positions = torch.arange(labels.shape[-1], device=labels.device)
    first_close = torch.where(closed, positions, labels.shape[-1]).amin(-1, keepdim=True)
    has_close = closed.any(-1, keepdim=True)
    has_open = opened.any(-1, keepdim=True)
    return valid & torch.where(has_close, positions > first_close, ~has_open)


@torch.no_grad()
def token_stats(logits, labels, close_id, open_id, chunk_size=128):
    """Return [all NLL, all correct, all count, code NLL, code correct, code count]."""
    if logits.ndim != 3 or labels.ndim != 2 or logits.shape[:2] != labels.shape:
        raise RuntimeError('Scene SFT metrics require full, unshifted causal LM logits')
    code = code_mask(labels, close_id, open_id)[:, 1:]
    targets = labels[:, 1:]
    stats = torch.zeros(6, dtype=torch.float64, device=logits.device)
    for b in range(labels.shape[0]):
        indices = targets[b].ne(-100).nonzero(as_tuple=True)[0]
        for idx in indices.split(chunk_size):
            if idx.numel() == 0:
                continue
            scores = logits[b, idx].detach().float()
            y = targets[b, idx]
            nll = F.cross_entropy(scores, y, reduction='none')
            correct = scores.argmax(-1).eq(y)
            mask = code[b, idx]
            stats += torch.stack((nll.sum(dtype=torch.float64), correct.sum().double(),
                                  torch.ones_like(y).sum().double(),
                                  (nll * mask).sum(dtype=torch.float64),
                                  (correct & mask).sum().double(), mask.sum().double()))
    return stats


def install_scene_sft_metrics(trainer, tokenizer):
    """Wrap the existing trainer, using its original forward and loss."""
    args = trainer.args
    template = trainer.template
    if (getattr(template, 'packing', False) or getattr(template, 'padding_free', False)
            or getattr(template, 'sequence_parallel_size', 1) != 1
            or getattr(args, 'use_liger_kernel', False)
            or getattr(args, 'predict_with_generate', False)
            or getattr(args, 'tuner_backend', None) == 'unsloth'):
        raise ValueError('Scene SFT metrics require unpacked, padded teacher-forced batches, '
                         'sequence_parallel_size=1, no Liger or Unsloth')
    # Keep the thinking delimiter in the label sequence and align logits.
    args.use_logits_to_keep = False
    def marker_id(text):
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) != 1 or tokenizer.decode(ids, skip_special_tokens=False) != text:
            raise ValueError(f'Scene SFT metrics require a single token for {text}')
        return ids[0]
    close_id, open_id = marker_id('</think>'), marker_id('<think>')
    original_compute = trainer.compute_loss
    original_log = trainer.log
    totals = {}

    @functools.wraps(original_compute)
    def compute_loss(model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get('labels')
        loss, outputs = original_compute(model, inputs, return_outputs=True, **kwargs)
        if labels is None or getattr(outputs, 'logits', None) is None:
            raise RuntimeError('Scene SFT metrics require labels and logits; disable fused loss')
        mode = 'train' if model.training else 'eval'
        stats = token_stats(outputs.logits, labels, close_id, open_id)
        if mode not in totals:
            totals[mode] = stats
        else:
            totals[mode] += stats
        return (loss, outputs) if return_outputs else loss

    @functools.wraps(original_log)
    def log(logs, *args, **kwargs):
        # Swift adds native token_acc in its own log method. Let it do so,
        # but replace that metric at the HF logging boundary via the callback
        # below (installed before reporting integrations).
        mode = 'eval' if 'eval_loss' in logs else 'train' if 'loss' in logs else None
        if mode is not None and mode in totals:
            stats = trainer.accelerator.reduce(totals.pop(mode), reduction='sum').cpu().tolist()
            nll, correct, count, code_nll, code_correct, code_count = stats
            prefix = 'eval_' if mode == 'eval' else ''
            logs = dict(logs)
            logs[prefix + 'loss_overall'] = logs[prefix + 'loss']
            if count:
                logs[prefix + 'nll_overall'] = nll / count
                logs[prefix + 'token_acc_overall'] = correct / count
            logs[prefix + 'code_tokens'] = int(code_count)
            if code_count:
                logs[prefix + 'loss'] = code_nll / code_count
                logs[prefix + 'token_acc_code'] = code_correct / code_count
            else:
                logs.pop(prefix + 'loss', None)
        return original_log(logs, *args, **kwargs)

    from transformers import TrainerCallback

    class CodeAccuracyCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs is None:
                return
            for prefix in ('', 'eval_'):
                key = prefix + 'token_acc_code'
                if prefix + 'code_tokens' in logs:
                    logs.pop(prefix + 'token_acc', None)
                    if key in logs:
                        logs[prefix + 'token_acc'] = logs.pop(key)
            # HF may already have copied the log into state.log_history.
            if state.log_history:
                last = state.log_history[-1]
                for prefix in ('', 'eval_'):
                    key = prefix + 'token_acc_code'
                    if prefix + 'code_tokens' in last:
                        last.pop(prefix + 'token_acc', None)
                        if key in last:
                            last[prefix + 'token_acc'] = last.pop(key)

    trainer.compute_loss = compute_loss
    trainer.log = log
    trainer.callback_handler.callbacks.insert(0, CodeAccuracyCallback())
