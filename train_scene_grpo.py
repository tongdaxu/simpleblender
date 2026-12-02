"""torchrun entry point for GRPO with scene validation."""

import os

from swift.pipelines.train.rlhf import SwiftRLHF
from scene_validation import SceneValidationCallback


class SceneGRPO(SwiftRLHF):

    def train(self, trainer, *args, **kwargs):

        if os.environ.get("SCENE_VAL_JSONL"):
            trainer.add_callback(
                SceneValidationCallback(trainer)
            )

        return super().train(
            trainer, *args, **kwargs
        )


if __name__ == "__main__":
    SceneGRPO().main()