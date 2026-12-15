"""torchrun entry point for GRPO with scene validation and optional VGGT."""

import argparse
import math
import os
import sys
from pathlib import Path

from swift.pipelines.train.rlhf import SwiftRLHF
from scene_validation import SceneValidationCallback


class SceneGRPO(SwiftRLHF):
    vggt_checkpoint = None
    vggt_mode = None
    patch_grpo_weight = 0.0

    def _prepare_model_tokenizer(self):
        if not self.vggt_checkpoint:
            return super()._prepare_model_tokenizer()

        from scene_vggt import SceneQwen38

        args = self.args
        if (args.rlhf_type != 'grpo' or not args.use_vllm or args.vllm_mode != 'colocate'
                or args.vllm_tensor_parallel_size != 1 or args.tuner_type != 'full'):
            raise ValueError('VGGT GRPO requires full tuning and vLLM colocate with TP=1')
        if getattr(args, 'offload_model', False) or getattr(args, 'fsdp', None):
            raise ValueError('VGGT GRPO requires DDP or DeepSpeed with Swift model offload disabled')

        normal_loader = args.get_model_processor

        def load_model(**kwargs):
            is_policy = 'model' not in kwargs
            is_reference = args.ref_model is not None and kwargs.get('model') == args.ref_model
            if is_policy or is_reference:
                kwargs['auto_model_cls'] = SceneQwen38
            model, processor = normal_loader(**kwargs)
            if is_policy or is_reference:
                if not isinstance(model, SceneQwen38) or not getattr(model.config, 'scene_vggt', False):
                    raise ValueError('Start VGGT GRPO from VGGT SFT policy and reference checkpoints')
                model.configure_vggt(self.vggt_checkpoint, processor, self.vggt_mode)
            return model, processor

        args.get_model_processor = load_model
        try:
            super()._prepare_model_tokenizer()
        finally:
            del args.get_model_processor
        if self.ref_model is not None:
            if self.ref_model.config.scene_vggt_mode != self.model.config.scene_vggt_mode:
                raise ValueError('The policy and KL reference must use the same VGGT fusion mode')
        elif getattr(args, 'beta', 0):
            raise ValueError('Set --ref_model to the VGGT SFT checkpoint for nonzero beta')

    def _prepare_template(self):
        super()._prepare_template()
        if self.vggt_checkpoint and self.model.config.scene_vggt_mode == 'concatenation':
            from scene_vggt_template import enable_vggt_concat

            enable_vggt_concat(self.template)

    def run(self):
        if self.vggt_checkpoint:
            # Ignore the custom projector in the initial vLLM load. Swift's first
            # rollout synchronizes the live policy weights before decoding.
            training_args = self.args.training_args
            if self.model.config.scene_vggt_mode == 'concatenation':
                limits = dict(training_args.vllm_limit_mm_per_prompt or {})
                if 'image' in limits:
                    image_limit = limits['image']
                    if isinstance(image_limit, int):
                        limits['image'] = 3 * image_limit
                    elif image_limit.get('count') is not None:
                        limits['image'] = {**image_limit, 'count': 3 * image_limit['count']}
                training_args.vllm_limit_mm_per_prompt = limits
            options = dict(training_args.vllm_engine_kwargs or {})
            if options.get('model_impl', 'auto') not in {'auto', 'vllm'}:
                raise ValueError('VGGT GRPO uses the native vLLM Qwen backend')
            overrides = dict(options.get('hf_overrides') or {})
            overrides['architectures'] = ['Qwen3_5ForConditionalGeneration']
            options.update(enable_mm_embeds=True, load_format='dummy',
                           model_impl='vllm', hf_overrides=overrides)
            training_args.vllm_engine_kwargs = options
        return super().run()

    def train(self, trainer, *args, **kwargs):
        for reward in trainer.reward_funcs:
            if hasattr(reward, 'require_thinking'):
                reward.require_thinking = bool(trainer.template.enable_thinking)
                if reward.require_thinking:
                    # Keep truncated completions in the policy loss so the
                    # format penalty can update the policy.
                    trainer.overlong_filter = False
        if self.vggt_checkpoint:
            from scene_vggt_rollout import install_vggt_rollout

            self.model.model.visual.requires_grad_(False).eval()
            install_vggt_rollout(trainer, self.model, self.processor)
        if self.patch_grpo_weight:
            from scene_patch_grpo import install_patch_grpo

            install_patch_grpo(trainer, self.patch_grpo_weight)
        if os.getenv('SCENE_ASYNC_REWARD', '0') == '1':
            from scene_async_reward import install_async_reward

            install_async_reward(trainer)
        if os.environ.get('SCENE_VAL_JSONL'):
            trainer.add_callback(SceneValidationCallback(trainer, enable_thinking=self.args.enable_thinking))
        return super().train(trainer, *args, **kwargs)


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('--vggt-checkpoint', '--vggt_checkpoint')
    parser.add_argument('--vggt-mode', '--vggt_mode', choices=('addition', 'concatenation'))
    parser.add_argument('--patch-grpo-weight', '--patch_grpo_weight', type=float, default=0.0,
                        help='Add this weight times the spatial token advantage to standard GRPO')
    settings, swift_args = parser.parse_known_args()
    if not math.isfinite(settings.patch_grpo_weight) or settings.patch_grpo_weight < 0:
        parser.error('--patch-grpo-weight must be finite and nonnegative')
    SceneGRPO.patch_grpo_weight = settings.patch_grpo_weight
    if settings.vggt_mode and not settings.vggt_checkpoint:
        parser.error('--vggt-mode requires --vggt-checkpoint')
    if settings.vggt_checkpoint:
        SceneGRPO.vggt_checkpoint = str(Path(settings.vggt_checkpoint).expanduser().resolve(strict=True))
        SceneGRPO.vggt_mode = settings.vggt_mode
        os.environ['SCENE_SFT_VGGT_CHECKPOINT'] = SceneGRPO.vggt_checkpoint
    sys.argv[1:] = swift_args
    SceneGRPO().main()


if __name__ == '__main__':
    main()
