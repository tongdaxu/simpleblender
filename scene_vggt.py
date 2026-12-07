"""VGGT-Omega feature fusion for the HF Qwen image path."""
from contextlib import nullcontext
from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F

from transformers import Qwen3_5ForConditionalGeneration

from scene_vggt_tokens import VGGT_GRID


@lru_cache(maxsize=1)
def load_aggregator(checkpoint, device):
    from vggt_omega.models import VGGTOmega

    model = VGGTOmega(enable_camera=False, enable_depth=False)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    prefix = 'aggregator.'
    model.aggregator.load_state_dict({
        key[len(prefix):]: tensor for key, tensor in state.items() if key.startswith(prefix)
    })
    return model.aggregator.requires_grad_(False).eval().to(device)


def unpack_image(patches, height, width, patch, temporal, merge):
    """Invert Qwen's merged-block ordering and select the first repeated frame."""
    blocks = patches.reshape(
        height // merge, width // merge, merge, merge, 3, temporal, patch, patch
    )
    frame = blocks[:, :, :, :, :, 0]
    return frame.permute(4, 0, 2, 5, 1, 3, 6).reshape(3, height * patch, width * patch)


class SceneQwen38(Qwen3_5ForConditionalGeneration):
    """Qwen3.8-27B with an optional native checkpointed visual residual."""

    def __init__(self, config):
        super().__init__(config)
        if getattr(config, 'scene_vggt', False):
            self.model.visual.scene_vggt_projector = self.new_projector()

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *args, config=None,
                        enable_scene_vggt=False, scene_vggt_mode=None, **kwargs):
        fresh = False
        if enable_scene_vggt:
            if config is None:
                raise ValueError('VGGT SFT requires the Qwen config from the Swift loader')
            saved = getattr(config, 'scene_vggt', False)
            saved_mode = getattr(config, 'scene_vggt_mode', 'addition')
            if saved and scene_vggt_mode is not None and scene_vggt_mode != saved_mode:
                raise ValueError(f'Checkpoint uses VGGT mode {saved_mode}, received {scene_vggt_mode}')
            config.scene_vggt = True
            config.scene_vggt_mode = scene_vggt_mode or saved_mode
            fresh = not saved

        loaded = super().from_pretrained(pretrained_model_name_or_path, *args, config=config, **kwargs)
        if fresh:
            model = loaded[0] if isinstance(loaded, tuple) else loaded
            model.initialize_vggt_projector()
        return loaded

    def initialize_vggt_projector(self):
        projector = self.model.visual.scene_vggt_projector
        weight = projector.weight
        partitioned = hasattr(weight, 'ds_id')
        context = nullcontext()
        if partitioned:
            from deepspeed import zero

            context = zero.GatheredParameters([weight], modifier_rank=0)
        with context:
            if not partitioned or torch.distributed.get_rank() == 0:
                if self.config.scene_vggt_mode == 'addition':
                    nn.init.zeros_(weight)
                else:
                    projector.reset_parameters()

    def new_projector(self):
        return nn.Linear(2048, self.config.text_config.hidden_size, bias=False)

    def configure_vggt(self, checkpoint, processor, mode=None):
        if getattr(self, '_scene_vggt_hook', None) is not None:
            raise ValueError('VGGT is already configured')
        saved_mode = getattr(self.config, 'scene_vggt_mode', 'addition')
        if getattr(self.config, 'scene_vggt', False) and mode and mode != saved_mode:
            raise ValueError(f'Checkpoint uses VGGT mode {saved_mode}, received {mode}')
        mode = mode or saved_mode
        if mode not in {'addition', 'concatenation'}:
            raise ValueError(f'Invalid VGGT mode: {mode}')
        visual = self.model.visual
        if not hasattr(visual, 'scene_vggt_projector'):
            anchor = next(visual.parameters())
            projector = self.new_projector().to(device=anchor.device, dtype=anchor.dtype)
            if mode == 'addition':
                nn.init.zeros_(projector.weight)
            visual.scene_vggt_projector = projector
        self.config.scene_vggt = True
        self.config.scene_vggt_mode = mode
        self._scene_vggt_hook = install_adapter(self, processor.image_processor, checkpoint, mode)


def install_adapter(model, image_processor, checkpoint, mode):
    visual = model.model.visual
    projector = visual.scene_vggt_projector
    config = model.config.vision_config
    patch, temporal, merge = config.patch_size, config.temporal_patch_size, config.spatial_merge_size
    mean, std = image_processor.image_mean, image_processor.image_std
    if not image_processor.do_normalize or not image_processor.do_rescale:
        raise ValueError('VGGT fusion expects normalized, rescaled Qwen image patches')

    def original_grid(_visual, args, kwargs):
        pixels = args[0] if args else kwargs['hidden_states']
        grid = kwargs.get('grid_thw', args[1] if len(args) > 1 else None)
        if grid is None:
            raise ValueError('Qwen visual grid metadata is missing')
        sizes = grid.tolist()
        if sum(t * h * w for t, h, w in sizes) == pixels.shape[0]:
            # Swift calls the vision tower with a dummy image on text-only batches.
            return None
        original = sizes[::3]
        expected_patch = [1, VGGT_GRID * merge, VGGT_GRID * merge]
        if (len(sizes) % 3 or any(row != expected_patch for row in sizes[1::3])
                or any(row != [1, merge, merge] for row in sizes[2::3])
                or sum(t * h * w for t, h, w in original) != pixels.shape[0]):
            raise ValueError('Invalid VGGT concatenation image grid')
        grid = grid[::3].contiguous()
        if len(args) > 1:
            return (args[0], grid, *args[2:]), kwargs
        return args, {**kwargs, 'grid_thw': grid}

    def fuse(_visual, args, kwargs, output):
        pixels = args[0] if args else kwargs['hidden_states']
        grid = kwargs.get('grid_thw', args[1] if len(args) > 1 else None)
        if grid is None:
            raise ValueError('Qwen visual grid metadata is missing')
        sizes = grid.tolist()
        # Single-frame scene inputs only. Leave videos with multiple temporal patches alone.
        if any(t != 1 for t, _, _ in sizes):
            return output
        embeddings = output if isinstance(output, torch.Tensor) else output.pooler_output
        images = []
        for rows, (_, h, w) in zip(pixels.split([h * w for _, h, w in sizes]), sizes):
            image = unpack_image(rows.float(), h, w, patch, temporal, merge)
            image = image * image.new_tensor(std)[:, None, None] + image.new_tensor(mean)[:, None, None]
            images.append(F.interpolate(image[None], (256, 256), mode='bilinear',
                                        align_corners=False, antialias=True).clamp_(0, 1))
        vggt = load_aggregator(checkpoint, pixels.device)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16,
                                             enabled=pixels.is_cuda):
            layers, start = vggt(torch.cat(images)[:, None])
            final = layers[-1][:, 0]
            spatial = final[:, start:].float()
            if mode == 'addition':
                spatial = spatial.reshape(len(images), VGGT_GRID, VGGT_GRID, 2048)
                aligned = [
                    F.interpolate(feature[None], (h // merge, w // merge), mode='bilinear',
                                  align_corners=False)[0].flatten(1).T
                    for feature, (_, h, w) in zip(spatial.permute(0, 3, 1, 2), sizes)
                ]
            else:
                vggt_tokens = torch.cat((spatial, final[:, :1].float()), dim=1)
        if mode == 'addition':
            residual = projector(torch.cat(aligned).to(projector.weight.dtype))
            if residual.shape != embeddings.shape:
                raise RuntimeError(f'VGGT/Qwen image token mismatch: {residual.shape} vs {embeddings.shape}')
            fused = embeddings + residual.to(embeddings.dtype)
        else:
            projected = projector(vggt_tokens.to(projector.weight.dtype)).to(embeddings.dtype)
            per_image = embeddings.split([h * w // merge**2 for _, h, w in sizes])
            fused = torch.cat([torch.cat((qwen, vggt)) for qwen, vggt in zip(per_image, projected)])
        if isinstance(output, torch.Tensor):
            return fused
        output.pooler_output = fused
        return output

    if mode == 'concatenation':
        visual.register_forward_pre_hook(original_grid, with_kwargs=True)
    return visual.register_forward_hook(fuse, with_kwargs=True)
