import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

model_id = "/data/v-xutongda/simpleblender/output/qwen3.5-9b-blender-full/v12-20261129-153723/checkpoint-2"

processor = AutoProcessor.from_pretrained(model_id)

model = AutoModelForImageTextToText.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    attn_implementation="sdpa",
).cuda().eval()

image = Image.open("/root/v-xutongda/lsunbedroom_split_train1/256-3033022/original.webp").convert("RGB")

messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {
                "type": "text",
                "text": "Describe this image in detail.",
            },
        ],
    }
]

inputs = processor.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_dict=True,
    return_tensors="pt",
    enable_thinking=False,
).to("cuda")

for use_cache in [False, True]:
    print(f"\n{'=' * 60}")
    print(f"use_cache={use_cache}")

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False,
            use_cache=use_cache,
        )

    text = processor.decode(
        output[0, inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    )

    print(text)