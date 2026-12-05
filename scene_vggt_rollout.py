"""Feed the GRPO policy's fused visual embeddings to native vLLM Qwen."""
from unittest.mock import patch

import torch

from scene_vggt_tokens import expand_image_tokens


def prepare_request(inputs, config, processor):
    images = inputs.get('images')
    if inputs.get('videos') or inputs.get('audios'):
        raise ValueError('VGGT rollout expects still images')
    if not images:
        return None

    media = processor.image_processor(images=images, return_tensors='pt', do_resize=False)
    pixels, grid = media['pixel_values'], media['image_grid_thw']
    prompt = list(inputs['input_ids'])
    if prompt.count(config.image_token_id) != len(images):
        raise ValueError('Expected one unexpanded Qwen image placeholder per rollout image')
    if config.scene_vggt_mode == 'concatenation':
        # vLLM expands each placeholder using the corresponding embedding grid.
        merge = config.vision_config.spatial_merge_size
        placeholders = grid.new_tensor([[1, merge, merge]] * len(images))
        layout = {'input_ids': prompt, 'image_grid_thw': placeholders}
        expand_image_tokens(layout, config, placeholder_only=True)
        prompt = layout['input_ids']
        expanded = layout['image_grid_thw']
        expanded[::3] = grid
        grid = expanded
    return prompt, pixels, grid


@torch.no_grad()
def embed_requests(policy, prepared, device=None):
    visual = policy.model.visual
    anchor = next(visual.parameters())
    device = anchor.device if device is None else device
    pixels = torch.cat([item[1] for item in prepared])
    grid = torch.cat([item[2] for item in prepared])
    output = visual(pixels.to(device=device, dtype=anchor.dtype), grid_thw=grid.to(device))
    embeds = output if isinstance(output, torch.Tensor) else output.pooler_output
    merge = policy.config.vision_config.spatial_merge_size
    counts = [int(item[2].prod(dim=-1).sum()) // merge**2 for item in prepared]
    if embeds.shape != (sum(counts), policy.config.text_config.hidden_size):
        raise RuntimeError(f'Invalid fused vLLM image embedding shape {embeds.shape}')
    return embeds.detach().cpu().contiguous().split(counts)


def pack_request(inputs, prepared, embeds):
    prompt, _, grid = prepared
    return {**inputs, 'input_ids': prompt, 'images': [
        {'image_embeds': embeds, 'image_grid_thw': grid.cpu()}
    ]}


def fused_request(inputs, policy, processor):
    prepared = prepare_request(inputs, policy.config, processor)
    if prepared is None:
        return inputs
    (embeds,) = embed_requests(policy, [prepared])
    return pack_request(inputs, prepared, embeds)


def prepare_zero3_batch(trainer, policy, processor, inputs, local_error=None):
    """All ZeRO ranks enter one vision forward, including text-only ranks."""
    from PIL import Image

    device = trainer.accelerator.device
    config = policy.config
    jobs = []
    prepared = []
    try:
        if local_error is not None:
            raise local_error
        for index, request in enumerate(inputs):
            item = prepare_request(request, config, processor)
            if item is not None:
                jobs.append(index)
                prepared.append(item)
        if not prepared:
            # Dummy image has a valid placeholder and executes the same modules.
            size = config.vision_config.patch_size * config.vision_config.spatial_merge_size
            dummy = {'images': [Image.new('RGB', (size, size))],
                     'input_ids': [config.vision_start_token_id, config.image_token_id,
                                   config.vision_end_token_id]}
            prepared.append(prepare_request(dummy, config, processor))
    except Exception as exc:
        local_error = exc
    status = torch.tensor([int(local_error is not None), int(bool(jobs))], device=device)
    if torch.distributed.is_initialized():
        torch.distributed.all_reduce(status, op=torch.distributed.ReduceOp.MAX)
    failed, has_images = status.tolist()
    if failed:
        if local_error is not None:
            raise local_error
        raise RuntimeError('VGGT rollout image preparation failed on another rank')
    if not has_images:
        return inputs

    result = list(inputs)
    for index, item, embeds in zip(jobs, prepared, embed_requests(policy, prepared, device)):
        result[index] = pack_request(inputs[index], item, embeds)
    return result


def add_precomputed_request(engine, add_request, request, generation_config, *args, **kwargs):
    """Skip Qwen's pixel preprocessing for vLLM's embeddings-only dummy prompt."""
    from transformers import BatchFeature

    processor = engine.input_processor.input_preprocessor.renderer.get_mm_processor()
    call_processor = processor._call_hf_processor
    image_block = '<|vision_start|><|image_pad|><|vision_end|>'

    def process(prompt, mm_data, mm_kwargs, tok_kwargs):
        if not mm_data and image_block in prompt and not prompt.replace(image_block, '').strip():
            # vLLM merges passthrough embeddings and grids after this call.
            # The dummy text IDs are discarded by the mm-only path.
            return BatchFeature({'input_ids': torch.empty((1, 0), dtype=torch.long)})
        return call_processor(prompt, mm_data, mm_kwargs, tok_kwargs)

    with patch.object(processor, '_call_hf_processor', process):
        return add_request(request, generation_config, *args, **kwargs)


def install_vggt_rollout(trainer, policy, processor):
    add_request = trainer.engine._add_request
    plugin = trainer.accelerator.state.deepspeed_plugin
    zero3 = plugin is not None and plugin.zero_stage == 3
    if zero3:
        batch_encode = trainer.engine._batch_encode

        def encode_fused_batch(*args, **kwargs):
            try:
                inputs, errors = batch_encode(*args, **kwargs)
            except Exception as exc:
                return prepare_zero3_batch(trainer, policy, processor, [], local_error=exc)
            return prepare_zero3_batch(trainer, policy, processor, inputs), errors

        trainer.engine._batch_encode = encode_fused_batch

    def add_fused_request(inputs, generation_config, *args, **kwargs):
        request = inputs if zero3 else fused_request(inputs, policy, processor)
        images = request.get('images') or []
        if images and isinstance(images[0], dict) and 'image_embeds' in images[0]:
            payload = request['images'][0]
            # Swift computes the budget before the multimodal processor expands
            # placeholders. Account for every resulting image position.
            length = (len(request['input_ids']) - len(payload['image_grid_thw'])
                      + len(payload['image_embeds']))
            cap = trainer.engine.engine.model_config.max_model_len
            if length + generation_config.max_tokens > cap:
                raise ValueError(
                    f'Fused vLLM prompt ({length}) plus completion budget '
                    f'({generation_config.max_tokens}) exceeds context ({cap})'
                )
            return add_precomputed_request(trainer.engine.engine, add_request, request,
                                           generation_config, *args, **kwargs)
        return add_request(request, generation_config, *args, **kwargs)

    load_weights = trainer._load_state_dict_to_vllm

    def load_native_weights(state_dict):
        return load_weights({key: value for key, value in state_dict.items()
                             if 'scene_vggt_projector' not in key.split('.')})

    trainer.engine._add_request = add_fused_request
    trainer._load_state_dict_to_vllm = load_native_weights
