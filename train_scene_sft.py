import argparse
import os
import sys

from swift.pipelines.train.sft import SwiftSft
from scene_validation import SceneValidationCallback


class SceneSft(SwiftSft):
    vggt_checkpoint = None
    projector_only = False
    vggt_mode = None

    def _prepare_model_tokenizer(self, **kwargs):
        if not self.vggt_checkpoint:
            return super()._prepare_model_tokenizer(**kwargs)

        from scene_vggt import SceneQwen38

        if self.args.tuner_type != "full" or self.args.tuner_backend == "unsloth":
            raise ValueError("VGGT SFT requires the standard Swift loader and --tuner_type full")
        model_kwargs = dict(kwargs.pop("model_kwargs", None) or {})
        model_kwargs.update(enable_scene_vggt=True, scene_vggt_mode=self.vggt_mode)
        super()._prepare_model_tokenizer(auto_model_cls=SceneQwen38, model_kwargs=model_kwargs, **kwargs)
        if not isinstance(self.model, SceneQwen38):
            raise RuntimeError("The Swift loader did not instantiate SceneQwen38")
        self.model.configure_vggt(self.vggt_checkpoint, self.processor, self.vggt_mode)

    def _prepare_template(self):
        super()._prepare_template()
        if self.vggt_checkpoint and self.model.config.scene_vggt_mode == "concatenation":
            from scene_vggt_template import enable_vggt_concat

            enable_vggt_concat(self.template)

    def train(self, trainer, *args, **kwargs):
        if self.vggt_checkpoint:
            plugin = trainer.accelerator.state.deepspeed_plugin
            if plugin is not None and plugin.zero_stage == 3:
                zero_config = plugin.deepspeed_config["zero_optimization"]
                zero_config.pop("gather_16bit_weights_on_model_save", None)
                zero_config["stage3_gather_16bit_weights_on_model_save"] = True
            if self.projector_only:
                self.model.requires_grad_(False)
            self.model.model.visual.scene_vggt_projector.requires_grad_(True)
        if os.getenv("SCENE_SFT_CODE_METRICS", "1" if self.args.enable_thinking else "0") == "1":
            from scene_sft_metrics import install_scene_sft_metrics

            tokenizer = getattr(self.processor, "tokenizer", self.processor)
            install_scene_sft_metrics(trainer, tokenizer)
        if os.environ.get("SCENE_VAL_JSONL"):
            trainer.add_callback(
                SceneValidationCallback(trainer, enable_thinking=self.args.enable_thinking)
            )

        return super().train(
            trainer, *args, **kwargs
        )


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--vggt-checkpoint", "--vggt_checkpoint")
    parser.add_argument("--vggt-projector-only", "--vggt_projector_only", action="store_true")
    parser.add_argument("--vggt-mode", "--vggt_mode", choices=("addition", "concatenation"),
                        help="VGGT fusion mode (default: checkpoint mode or addition)")
    settings, swift_args = parser.parse_known_args()
    if settings.vggt_mode and not settings.vggt_checkpoint:
        parser.error("--vggt-mode requires --vggt-checkpoint")
    if settings.vggt_projector_only and not settings.vggt_checkpoint:
        parser.error("--vggt-projector-only requires --vggt-checkpoint")
    if settings.vggt_checkpoint:
        from pathlib import Path
        checkpoint = str(Path(settings.vggt_checkpoint).expanduser().resolve(strict=True))
        SceneSft.vggt_checkpoint = checkpoint
        SceneSft.projector_only = settings.vggt_projector_only
        SceneSft.vggt_mode = settings.vggt_mode
        os.environ["SCENE_SFT_VGGT_CHECKPOINT"] = checkpoint
    sys.argv[1:] = swift_args
    SceneSft().main()


if __name__ == "__main__":
    main()
