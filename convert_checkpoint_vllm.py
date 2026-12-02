
import argparse
import json
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import save_file
from tqdm import tqdm


OLD_PREFIX = "model.language_model.model.language_model."
NEW_PREFIX = "model.language_model."


def rename_key(key):
    if key.startswith(OLD_PREFIX):
        return NEW_PREFIX + key[len(OLD_PREFIX):]
    return key


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--base_model",
        default="Qwen/Qwen3.5-9B",
    )
    args = parser.parse_args()

    src = args.input.resolve()
    dst = args.output.resolve()

    assert src.is_dir(), src
    assert src != dst
    assert not dst.exists(), f"Output already exists: {dst}"

    # Read checkpoint index.
    index_path = src / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    old_weight_map = index["weight_map"]

    new_weight_map = {
        rename_key(k): v
        for k, v in old_weight_map.items()
    }

    assert len(new_weight_map) == len(old_weight_map), (
        "Duplicate keys after conversion"
    )

    # Verify converted names against the original Qwen model.
    base_index_path = hf_hub_download(
        repo_id=args.base_model,
        filename="model.safetensors.index.json",
    )

    base_index = json.loads(
        Path(base_index_path).read_text()
    )

    base_keys = set(base_index["weight_map"])
    expected_keys = {
        k for k in base_keys
        if not k.startswith("mtp.")
    }

    converted_keys = set(new_weight_map)

    missing = expected_keys - converted_keys
    extra = converted_keys - expected_keys

    print("Missing non-MTP tensors:", sorted(missing))
    print("Unexpected tensors:", sorted(extra))

    assert not missing, "Missing required tensors"
    assert not extra, "Unexpected tensors"

    dst.mkdir(parents=True)

    # Copy model configuration, tokenizer and processor.
    for f in src.iterdir():
        if not f.is_file():
            continue

        if f.name == "model.safetensors.index.json":
            continue

        if f.suffix == ".safetensors":
            continue

        if f.suffix in {".json", ".jinja", ".txt", ".model"}:
            if f.name not in {
                "trainer_state.json",
                "args.json",
            }:
                shutil.copy2(f, dst / f.name)

    # Convert one shard at a time on CPU.
    shard_names = sorted(set(old_weight_map.values()))
    renamed_count = 0
    actual_keys = set()

    for shard_name in tqdm(shard_names, desc="Converting"):
        tensors = {}

        with safe_open(
            str(src / shard_name),
            framework="pt",
            device="cpu",
        ) as f:
            metadata = f.metadata() or {"format": "pt"}

            for key in f.keys():
                new_key = rename_key(key)

                assert new_key not in actual_keys
                assert new_weight_map[new_key] == shard_name

                tensors[new_key] = f.get_tensor(key)
                actual_keys.add(new_key)

                if new_key != key:
                    renamed_count += 1

            save_file(
                tensors,
                str(dst / shard_name),
                metadata=metadata,
            )

            tensors.clear()

    assert actual_keys == converted_keys

    # Update checkpoint index.
    index["weight_map"] = new_weight_map

    (dst / "model.safetensors.index.json").write_text(
        json.dumps(index, indent=2) + "\n"
    )

    print("\nConversion complete.")
    print("Renamed tensors:", renamed_count)
    print("Total tensors:", len(actual_keys))
    print("Output:", dst)


if __name__ == "__main__":
    main()
