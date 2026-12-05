"""Residual VGGT-Omega features for the standard HF Qwen image path."""
from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F

from transformers import Qwen3_5ForConditionalGeneration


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

    def new_projector(self):
        return nn.Linear(2048, self.config.text_config.hidden_size, bias=False)

    def configure_vggt(self, checkpoint, processor):
        if getattr(self, '_scene_vggt_hook', None) is not None:
            raise ValueError('VGGT is already configured')
        visual = self.model.visual
        if not hasattr(visual, 'scene_vggt_projector'):
            anchor = next(visual.parameters())
            projector = self.new_projector().to(device=anchor.device, dtype=anchor.dtype)
            nn.init.zeros_(projector.weight)
            visual.scene_vggt_projector = projector
        self.config.scene_vggt = True
        self._scene_vggt_hook = install_adapter(self, processor.image_processor, checkpoint)


def install_adapter(model, image_processor, checkpoint):
    visual = model.model.visual
    projector = visual.scene_vggt_projector
    config = model.config.vision_config
    patch, temporal, merge = config.patch_size, config.temporal_patch_size, config.spatial_merge_size
    mean, std = image_processor.image_mean, image_processor.image_std
    if not image_processor.do_normalize or not image_processor.do_rescale:
        raise ValueError('VGGT fusion expects normalized, rescaled Qwen image patches')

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
            spatial = layers[-1][:, 0, start:].float()
            spatial = spatial.reshape(len(images), 16, 16, 2048).permute(0, 3, 1, 2)
            aligned = [
                F.interpolate(feature[None], (h // merge, w // merge), mode='bilinear',
                              align_corners=False)[0].flatten(1).T
                for feature, (_, h, w) in zip(spatial, sizes)
            ]
        residual = projector(torch.cat(aligned).to(projector.weight.dtype))
        if residual.shape != embeddings.shape:
            raise RuntimeError(f'VGGT/Qwen image token mismatch: {residual.shape} vs {embeddings.shape}')
        fused = embeddings + residual.to(embeddings.dtype)
        if isinstance(output, torch.Tensor):
            return fused
        output.pooler_output = fused
        return output

    return visual.register_forward_hook(fuse, with_kwargs=True)
