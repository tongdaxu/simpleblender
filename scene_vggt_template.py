"""Apply the VGGT image layout before Swift measures or packs a training row."""
from swift.template.templates import qwen

from scene_vggt_tokens import expand_image_tokens


class VggtConcatMixin:
    def _encode(self, inputs):
        if inputs.videos:
            raise ValueError('VGGT concatenation expects still images')
        encoded = super()._encode(inputs)
        expand_image_tokens(encoded, self.config)
        return encoded


class VggtConcatQwen35(VggtConcatMixin, qwen.Qwen3_5Template):
    pass


class VggtConcatQwen38(VggtConcatMixin, getattr(qwen, 'Qwen3_8Template', qwen.Qwen3_5Template)):
    pass


def enable_vggt_concat(template):
    base = type(template)
    if base is qwen.Qwen3_5Template:
        template.__class__ = VggtConcatQwen35
    elif base is getattr(qwen, 'Qwen3_8Template', None):
        template.__class__ = VggtConcatQwen38
    else:
        raise ValueError('VGGT concatenation requires the Qwen3.5 or Qwen3.8 Swift template')
