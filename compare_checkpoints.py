import os
import json
from pathlib import Path
from collections import Counter

from huggingface_hub import hf_hub_download


base_model = "Qwen/Qwen3.5-9B"
sft_path = Path(os.environ["SFT_CHECKPOINT"])

base_index = hf_hub_download(
    repo_id=base_model,
    filename="model.safetensors.index.json",
)

base_config = hf_hub_download(
    repo_id=base_model,
    filename="config.json",
)

base_keys = set(
    json.loads(Path(base_index).read_text())["weight_map"]
)

sft_keys = set(
    json.loads(
        (sft_path / "model.safetensors.index.json").read_text()
    )["weight_map"]
)

print("Base model tensors:", len(base_keys))
print("SFT model tensors:", len(sft_keys))
print("Matching tensors:", len(base_keys & sft_keys))

for name, keys in [
    ("BASE", base_keys),
    ("SFT", sft_keys),
]:
    print(f"\n========== {name} PREFIXES ==========")

    prefixes = Counter(
        ".".join(k.split(".")[:3]) for k in keys
    )

    for prefix, count in prefixes.most_common(20):
        print(prefix, count)

    print(f"\n========== {name} LAYER 0 ==========")

    for key in sorted(keys):
        if ".layers.0." in key:
            print(key)

print("\n========== MISSING FROM SFT ==========")
for key in sorted(base_keys - sft_keys)[:30]:
    print(key)

print("\n========== EXTRA IN SFT ==========")
for key in sorted(sft_keys - base_keys)[:30]:
    print(key)

print("\n========== CONFIG DIFFERENCES ==========")

base_cfg = json.loads(Path(base_config).read_text())
sft_cfg = json.loads((sft_path / "config.json").read_text())

for key in sorted(set(base_cfg) | set(sft_cfg)):
    a = base_cfg.get(key)
    b = sft_cfg.get(key)

    if a != b:
        print(f"\n{key}:")
        print("  BASE:", a)
        print("  SFT: ", b)