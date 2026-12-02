import os

from PIL import Image
from vllm import LLM, SamplingParams


def main():
    model_path = os.environ.get(
        "SFT_CHECKPOINT",
        "Qwen/Qwen3.5-9B",
    )

    llm = LLM(
        model=model_path,
        tensor_parallel_size=1,
        dtype="bfloat16",
        gpu_memory_utilization=0.4,
        max_model_len=18432,
        enforce_eager=True,
        trust_remote_code=True,

        # Fix Transformers processor compatibility.
        mm_processor_cache_gb=0,

        limit_mm_per_prompt={
            "image": 1,
            "video": 0,
        },

        # Avoid vLLM's bundled FA4 for vision encoding.
        mm_encoder_attn_backend="TORCH_SDPA",

        # Use FlashInfer for language model attention.
        attention_config={
            "backend": "FLASHINFER",
        },
    )
    print("Model loaded successfully!")

    # Test actual multimodal inference.
    image = Image.new("RGB", (256, 256), "red")

    prompt = (
        "<|im_start|>user\n"
        "<|vision_start|><|image_pad|><|vision_end|>"
        "What color is this image?"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
    )

    outputs = llm.generate(
        [{
            "prompt": prompt,
            "multi_modal_data": {
                "image": image,
            },
        }],
        SamplingParams(
            temperature=0,
            max_tokens=256,
        ),
    )

    print(outputs[0].outputs[0].text)


if __name__ == "__main__":
    main()