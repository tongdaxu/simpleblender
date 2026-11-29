import json
import numpy as np

from tqdm import tqdm
from transformers import AutoTokenizer


tokenizer = AutoTokenizer.from_pretrained(
    "Qwen/Qwen3.5-9B",
    trust_remote_code=True,
)

with open("./sftdata/train.jsonl", "r") as f:
    samples = [json.loads(line) for line in f]

codes = [
    sample["messages"][-1]["content"]
    for sample in samples
]

lengths = []

batch_size = 128

for i in tqdm(range(0, len(codes), batch_size)):
    batch = codes[i:i + batch_size]

    tokens = tokenizer(
        batch,
        add_special_tokens=False,
        truncation=False,
        return_length=True,
    )

    lengths.extend(tokens["length"])

lengths = np.array(lengths)

print(f"Mean: {lengths.mean():.0f}")
print(f"Max:  {lengths.max()}")

for p in [50, 75, 90, 95, 99, 100]:
    print(
        f"P{p}: "
        f"{np.percentile(lengths, p):.0f}"
    )

for max_length in [2048, 4096, 8192, 16384, 32768]:
    # Reserve tokens for image, instruction, and template.
    valid = (lengths <= max_length - 256).mean()

    print(
        f"max_length={max_length}: "
        f"{valid * 100:.2f}% retained (estimated)"
    )