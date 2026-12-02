import os

from swift.pipelines.train.sft import SwiftSft
from scene_validation import SceneValidationCallback


class SceneSft(SwiftSft):
    def train(self, trainer, *args, **kwargs):
        if os.environ.get("SCENE_VAL_JSONL"):
            trainer.add_callback(
                SceneValidationCallback(trainer)
            )

        return super().train(
            trainer, *args, **kwargs
        )


if __name__ == "__main__":
    SceneSft().main()