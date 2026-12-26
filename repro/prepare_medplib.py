"""Build the local Transformers index and CLIP tower from the official safe shards."""
import argparse
import json
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file


def prepare(root):
    source = json.loads((root / "pytorch_model.bin.index.json").read_text())
    weights = source["weight_map"]
    mapped = {}
    clip_weights = {}
    prefix = "model.vision_tower.vision_tower."
    for original in sorted(set(weights.values())):
        shard = Path(original).with_suffix(".safetensors").name
        with safe_open(root / shard, framework="pt", device="cpu") as tensors:
            expected = {name for name, part in weights.items() if part == original}
            if set(tensors.keys()) != expected:
                raise ValueError(f"Keys differ from the official index: {shard}")
            for name in tensors.keys():
                mapped[name] = shard
                if name.startswith(prefix):
                    clip_weights[name[len(prefix):]] = tensors.get_tensor(name)
    if len(clip_weights) != 391:
        raise ValueError("Expected 391 CLIP vision tensors in the released model")
    clip = root / "clip-vit-large-patch14-336"
    for config in ("config.json", "preprocessor_config.json"):
        json.loads((clip / config).read_text())
    temp = clip / "model.safetensors.partial"
    save_file(clip_weights, str(temp), metadata={"format": "pt"})
    temp.replace(clip / "model.safetensors")
    source["weight_map"] = mapped
    index = root / "model.safetensors.index.json.partial"
    index.write_text(json.dumps(source, indent=2) + "\n")
    index.replace(root / "model.safetensors.index.json")
    print(f"Prepared {len(mapped)} weights, including {len(clip_weights)} vision tensors.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    prepare(p.parse_args().checkpoint)
