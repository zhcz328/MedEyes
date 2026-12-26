"""Offline integration fixture: a randomly initialized small Qwen2.5-VL, not medical weights."""

import argparse
import io
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    Qwen2TokenizerFast,
    Qwen2VLImageProcessor,
    Qwen2VLVideoProcessor,
    Qwen2_5_VLConfig,
    Qwen2_5_VLForConditionalGeneration,
    Qwen2_5_VLProcessor,
)

from .data import convert_files


def build(root):
    root.mkdir(parents=True, exist_ok=False)
    base = root / "base"
    base.mkdir()
    torch.manual_seed(17)
    special = [
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<|image_pad|>",
        "<|video_pad|>",
    ]
    words = (
        special
        + list("ABCDE")
        + "yes no user assistant the question short phrase image zoom quadrant is bright".split()
    )
    vocab = {s: i for i, s in enumerate(words)}
    backend = Tokenizer(models.WordLevel(vocab, unk_token=special[0]))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = Qwen2TokenizerFast(
        tokenizer_object=backend,
        additional_special_tokens=special[1:],
        eos_token=special[2],
    )
    processor = Qwen2_5_VLProcessor(
        Qwen2VLImageProcessor(min_pixels=784, max_pixels=3136),
        tokenizer,
        Qwen2VLVideoProcessor(),
    )
    processor.save_pretrained(base)
    config = Qwen2_5_VLConfig(
        text_config=dict(
            vocab_size=len(tokenizer),
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            rope_scaling={"rope_type": "default", "mrope_section": [1, 1, 2]},
        ),
        vision_config=dict(
            depth=1,
            hidden_size=32,
            intermediate_size=64,
            num_heads=4,
            out_hidden_size=32,
            fullatt_block_indexes=[0],
        ),
        image_token_id=vocab[special[5]],
        video_token_id=vocab[special[6]],
        vision_start_token_id=vocab[special[3]],
        vision_end_token_id=vocab[special[4]],
        eos_token_id=vocab[special[2]],
        pad_token_id=0,
    )
    from safetensors.torch import save_model

    model = Qwen2_5_VLForConditionalGeneration(config)
    config.save_pretrained(base)
    save_model(model, str(base / "model.safetensors"), metadata={"format": "pt"})
    shards = []
    for j, split in enumerate(("train", "test")):
        rows = []
        for i in range(3):
            arr = np.full((56, 56, 3), i * 25 + j, np.uint8)
            arr[:28:2, :28] = 245
            buf = io.BytesIO()
            Image.fromarray(arr).save(buf, format="PNG")
            rows.append(
                dict(
                    image={"bytes": buf.getvalue()},
                    question="is the image bright",
                    answer="no" if i == 1 else "yes",
                )
            )
        path = root / f"{split}.parquet"
        pq.write_table(pa.Table.from_pylist(rows), path)
        shards.append((path.name, path))
    convert_files(shards, root / "data", "synthetic-fixture", "v1")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    build(p.parse_args().root)
