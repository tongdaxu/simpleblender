"""Feed the GRPO policy's fused visual embeddings to native vLLM Qwen."""
from unittest.mock import patch

import torch

from scene_vggt_tokens import expand_image_tokens


def fused_request(inputs, policy, processor):
    images = inputs.get('images')
    if inputs.get('videos') or inputs.get('audios'):
        raise ValueError('VGGT rollout expects still images')
    if not images:
        return inputs

    visual = policy.model.visual
    with torch.no_grad():
        media = processor.image_processor(images=images, return_tensors='pt', do_resize=False)
        pixels, grid = media['pixel_values'], media['image_grid_thw']
        config = policy.config
        prompt = list(inputs['input_ids'])
        if prompt.count(config.image_token_id) != len(images):
            raise ValueError('Expected one unexpanded Qwen image placeholder per rollout image')
        if config.scene_vggt_mode == 'concatenation':
            # expand_image_tokens checks the incoming grid against the placeholder
            # length. Here vLLM owns the expansion, so each span has length one.
            merge = config.vision_config.spatial_merge_size
            placeholders = grid.new_tensor([[1, merge, merge]] * len(images))
            layout = {'input_ids': prompt, 'image_grid_thw': placeholders}
            expand_image_tokens(layout, config, placeholder_only=True)
            prompt = layout['input_ids']
            expanded = layout['image_grid_thw']
            expanded[::3] = grid
            grid = expanded

        anchor = next(visual.parameters())
        output = visual(pixels.to(device=anchor.device, dtype=anchor.dtype),
                        grid_thw=grid.to(anchor.device))
        embeds = output if isinstance(output, torch.Tensor) else output.pooler_output
        merge = config.vision_config.spatial_merge_size
        expected = int(grid.prod(dim=-1).sum()) // merge**2
        if embeds.shape != (expected, config.text_config.hidden_size):
            raise RuntimeError(f'Invalid fused vLLM image embedding shape {embeds.shape}')
    return {**inputs, 'input_ids': prompt, 'images': [
        {'image_embeds': embeds.detach().cpu().contiguous(), 'image_grid_thw': grid.cpu()}
    ]}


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

    def add_fused_request(inputs, generation_config, *args, **kwargs):
        request = fused_request(inputs, policy, processor)
        if request is not inputs:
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
