"""Canonical JSON splits and a revision-recorded VQA-RAD / PathVQA converter."""

import argparse
import hashlib
import io
import json
import re
from pathlib import Path

from PIL import Image


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def load_split(root, split):
    if split not in ("train", "validation", "test"):
        raise ValueError(split)
    rows = json.loads((root / f"{split}.json").read_text())
    ids = set()
    for row in rows:
        if not all(
            isinstance(row.get(k), str) and row[k].strip()
            for k in ("id", "image", "question", "answer")
        ):
            raise ValueError(
                f"Invalid {split} record: expected nonempty id/image/question/answer"
            )
        if row["id"] in ids:
            raise ValueError(f"Duplicate id {row['id']}")
        ids.add(row["id"])
        for key in ("image", "mask"):
            if key in row:
                p = (root / row[key]).resolve()
                if not p.is_relative_to(root.resolve()) or not p.is_file():
                    raise ValueError(f"Invalid {key} file: {p}")
    if not rows:
        raise ValueError(f"Empty {split} split")
    return rows


def convert(args):
    from huggingface_hub import HfApi, hf_hub_download

    info = HfApi().dataset_info(args.repo, revision=args.revision)
    files = [s.rfilename for s in info.siblings if s.rfilename.endswith(".parquet")]
    convert_files(
        [
            (
                f,
                Path(
                    hf_hub_download(
                        args.repo, f, repo_type="dataset", revision=info.sha
                    )
                ),
            )
            for f in files
        ],
        args.output,
        args.repo,
        info.sha,
    )


def convert_files(files, output, source, revision):
    splits = {}
    for name, path in sorted(files):
        match = re.fullmatch(
            r"(train|test|validation|val)(?:-\d+-of-\d+(?:-[0-9a-f]+)?)?\.parquet",
            Path(name).name,
        )
        if match:
            split = match[1] if match[1] != "val" else "validation"
            splits.setdefault(split, []).append((name, path))
    if not {"train", "test"}.issubset(splits):
        raise ValueError(
            "Expected train and test parquet shards with image/question/answer columns"
        )
    import pyarrow.parquet as pq

    output.mkdir(parents=True, exist_ok=False)
    (output / "images").mkdir()
    counts = {}
    for split, shards in splits.items():
        rows = []
        for name, path in shards:
            for batch in pq.ParquetFile(path).iter_batches(
                batch_size=32, columns=["image", "question", "answer"]
            ):
                for item in batch.to_pylist():
                    raw = item["image"]["bytes"]
                    im = Image.open(io.BytesIO(raw)).convert("RGB")
                    key = digest(str(im.size).encode() + im.tobytes())
                    rel = f"images/{key}.png"
                    if not (output / rel).exists():
                        im.save(output / rel)
                    rows.append(
                        dict(
                            id=f"{split}-{len(rows)}",
                            image=rel,
                            question=item["question"],
                            answer=item["answer"],
                        )
                    )
        write_json(output / f"{split}.json", rows)
        counts[split] = len(load_split(output, split))
    write_json(
        output / "source.json",
        dict(
            repo=source, revision=revision, shards=[n for n, _ in files], counts=counts
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="flaviagiammarino/vqa-rad")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--output", type=Path, required=True)
    convert(parser.parse_args())
