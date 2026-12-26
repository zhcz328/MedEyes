"""Single-device, offline training and evaluation. Run as python -m repro.run."""

import argparse
import json
import math
import os
import random
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .data import digest, load_split, write_json
from .policy import Event, Policy, normalized


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_image(root, row, teacher):
    with Image.open(root / row["image"]) as f:
        im = f.convert("RGB")
    mask = None
    if teacher == "mask":
        if "mask" not in row:
            raise ValueError(f"Missing training mask for {row['id']}")
        with Image.open(root / row["mask"]) as f:
            mask = f.convert("L").point(lambda p: 255 if p else 0)
        if mask.size != im.size:
            raise ValueError(f"Misaligned mask for {row['id']}")
    return im, mask


def signature(root):
    # Bind adapters to the exact local snapshot, not just a mutable directory name.
    import hashlib

    h = hashlib.sha256()
    for path in sorted(
        p
        for p in root.iterdir()
        if p.suffix in {".json", ".safetensors", ".bin", ".txt", ".jinja", ".model"}
    ):
        h.update(path.name.encode() + b"\0")
        h.update(str(path.stat().st_size).encode() + b"\0")
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(4 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


def dataset_signature(root, rows, split, teacher):
    import hashlib

    h = hashlib.sha256((root / f"{split}.json").read_bytes())
    paths = {
        r[k]
        for r in rows
        for k in (("image", "mask") if teacher == "mask" else ("image",))
    }
    for rel in sorted(paths):
        h.update(rel.encode() + b"\0" + digest((root / rel).read_bytes()).encode())
    return h.hexdigest()


def group_backward(policy, group, weight, clip):
    rewards = torch.tensor([r for _, r in group])
    advantages = (rewards - rewards.mean()) / rewards.std(unbiased=False).clamp_min(
        1e-6
    )
    for (events, _), advantage in zip(group, advantages):
        if advantage == 0:
            continue
        n_tokens = sum(len(e.tokens) for e in events)
        for e in events:
            lp = policy.log_probs(e)
            ratio = (lp - e.behavior).clamp(-20, 20).exp()
            obj = torch.minimum(
                ratio * float(advantage),
                ratio.clamp(1 - clip, 1 + clip) * float(advantage),
            )
            (-weight * obj.sum() / (len(group) * n_tokens)).backward()
    return float(rewards.mean()), float(rewards.std(unbiased=False))


def train(args):
    rows = load_split(args.data, "train")
    base = args.base.resolve()
    seed_all(args.seed)
    if args.teacher == "mask" and any("mask" not in r for r in rows):
        raise ValueError("mask teacher requires a mask for every training row")
    if args.teacher == "traces":
        for row in rows:
            paths = row.get("expert_paths")
            if (
                not row.get("expert_source")
                or not isinstance(paths, list)
                or not paths
                or not all(
                    isinstance(s, str) and re.fullmatch("[ABCD]*E", s) for s in paths
                )
            ):
                raise ValueError(
                    f"Expected expert_source and original paths ending in E for {row['id']}"
                )
    manifest = dict(
        base=str(base),
        base_sha256=signature(base),
        train_sha256=dataset_signature(args.data, rows, "train", args.teacher),
        args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        torch=torch.__version__,
    )
    medplib = None
    if args.teacher == "medplib":
        from models.medplib_integration import MedPLIBWrapper

        medplib = MedPLIBWrapper(args.medplib_checkpoint, device=args.device)
        manifest["medplib_checkpoint_sha256"] = signature(args.medplib_checkpoint)
    policy = Policy(base, args.device, args.pixels, args.rank)
    params = [p for p in policy.net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "run.json", manifest)
    steps = updates = rl_updates = 0
    with (args.output / "steps.jsonl").open("x", buffering=1) as log:
        for epoch in range(args.epochs):
            order = list(range(len(rows)))
            random.shuffle(order)
            for i in order:
                row = rows[i]
                image, mask = load_image(args.data, row, args.teacher)
                optimizer.zero_grad(set_to_none=True)
                record = dict(step=steps + 1, id=row["id"], epoch=epoch + 1)
                if medplib is not None and steps >= args.warmup:
                    prompt = f"Clinical question: {row['question']}\nPlease segment the relevant region in the image."
                    guided = medplib.for_image(image, row["question"], prompt)
                    mask = Image.fromarray(guided.mask * 255)
                    record["medplib_foreground_pixels"] = int(guided.mask.sum())
                    record["medplib_seg_token_requested"] = guided.seg_token_requested
                    record["medplib_segment_response"] = guided.segment_text
                if steps < args.warmup:
                    inp = policy.prompt(
                        image, (0, 0, *image.size), row["question"], False
                    )
                    ids = policy.processor.tokenizer.encode(
                        row["answer"], add_special_tokens=False
                    )[: args.length - 1] + [policy.eos]
                    loss = -policy.log_probs(Event(inp, ids, False, None)).mean()
                    loss.backward()
                    record["sft_loss"] = float(loss.detach())
                else:
                    streams = [False, True] if args.off_group else [False]
                    for expert in streams:
                        group = []
                        for _ in range(args.off_group if expert else args.group):
                            ev, ans, trace, quality = policy.rollout(
                                image,
                                row["question"],
                                mask,
                                expert,
                                False,
                                args.depth,
                                args.length,
                                args.top_p,
                                row.get("expert_paths")
                                if args.teacher == "traces"
                                else None,
                                use_cvs=not args.no_cvs,
                            )
                            reward = (
                                float(normalized(ans) == normalized(row["answer"]))
                                + args.focus_reward * quality
                            )
                            group.append((ev, reward))
                        mean, std = group_backward(
                            policy, group, 1 / len(streams), args.clip
                        )
                        record["off" if expert else "on"] = dict(mean=mean, std=std)
                grad = float(
                    torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                )
                record["grad_norm"] = grad
                if grad > 0:
                    optimizer.step()
                    updates += 1
                    rl_updates += int(steps >= args.warmup)
                steps += 1
                log.write(json.dumps(record) + "\n")
                if args.steps and steps >= args.steps:
                    break
            if args.steps and steps >= args.steps:
                break
    if medplib is not None:
        medplib.close()
    if not updates:
        raise RuntimeError(
            "Zero nonzero-gradient steps. Inspect group reward variance in steps.jsonl."
        )
    policy.net.save_pretrained(args.output / "adapter")
    write_json(
        args.output / "complete.json",
        dict(steps=steps, updates=updates, rl_updates=rl_updates),
    )
    print(
        f"Saved adapter: {args.output} | steps={steps}, nonzero_grad={updates}, rl_nonzero_grad={rl_updates}"
    )


def evaluate(args):
    rows = load_split(args.data, args.split)
    seed_all(args.seed)
    adapter = None
    if args.limit:
        rows = rows[: args.limit]
    if args.run:
        manifest = json.loads((args.run / "run.json").read_text())
        json.loads((args.run / "complete.json").read_text())
        base = args.base or Path(manifest["base"])
        base_hash = signature(base)
        if base_hash != manifest["base_sha256"]:
            raise ValueError("Base snapshot differs from training")
        adapter = args.run / "adapter"
        protocol = manifest["args"]
        args.depth, args.length, args.pixels = (
            protocol[k] for k in ("depth", "length", "pixels")
        )
    else:
        if not args.base:
            raise ValueError("Provide --base or --run")
        base = args.base
        base_hash = signature(base)
    policy = Policy(base, args.device, args.pixels, 0, adapter)
    args.output.mkdir(parents=True, exist_ok=False)
    counts = {}
    matched = 0
    with (args.output / "predictions.jsonl").open("x", buffering=1) as out:
        for row in rows:
            image, _ = load_image(args.data, row, "none")
            _, ans, trace, _ = policy.rollout(
                image, row["question"], None, False, True, args.depth, args.length, 1.0
            )
            correct = normalized(ans) == normalized(row["answer"])
            matched += correct
            kind = "yes/no" if normalized(row["answer"]) in ("yes", "no") else "other"
            pair = counts.setdefault(kind, [0, 0])
            pair[0] += correct
            pair[1] += 1
            out.write(
                json.dumps(
                    dict(
                        id=row["id"],
                        question=row["question"],
                        answer=row["answer"],
                        prediction=ans,
                        correct=correct,
                        trace=trace,
                    ),
                    ensure_ascii=False,
                )
                + "\n"
            )
    result = dict(
        split=args.split,
        n=len(rows),
        correct=matched,
        normalized_exact_match=matched / len(rows),
        by_type_correct_total=counts,
        base_sha256=base_hash,
        data_sha256=dataset_signature(args.data, rows, args.split, "none"),
        run=str(args.run) if args.run else None,
        depth=args.depth,
        length=args.length,
        pixels=args.pixels,
    )
    write_json(args.output / "metrics.json", result)
    print(json.dumps(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    e = sub.add_parser("eval")
    for p in (t, e):
        p.add_argument("--base", type=Path, required=p is t)
        p.add_argument("--data", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True)
        p.add_argument(
            "--device", default="cuda" if torch.cuda.is_available() else "cpu"
        )
        p.add_argument("--depth", type=int, default=2)
        p.add_argument("--length", type=int, default=16)
        p.add_argument("--pixels", type=int, default=336**2)
        p.add_argument("--seed", type=int, default=42)
    t.add_argument(
        "--teacher",
        choices=["contrast", "mask", "traces", "medplib"],
        default="contrast",
    )
    t.add_argument(
        "--medplib-checkpoint", type=Path, default=os.environ.get("MEDPLIB_CHECKPOINT")
    )
    t.add_argument("--rank", type=int, default=8)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--epochs", type=int, default=1)
    t.add_argument("--steps", type=int, default=0)
    t.add_argument("--warmup", type=int, default=0)
    t.add_argument("--group", type=int, default=4)
    t.add_argument("--off-group", type=int, default=4)
    t.add_argument("--focus-reward", type=float, default=0.2)
    t.add_argument(
        "--no-cvs",
        action="store_true",
        help="Use untruncated teacher probabilities without confidence stopping",
    )
    t.add_argument("--clip", type=float, default=0.2)
    t.add_argument("--top-p", type=float, default=0.9)
    e.add_argument("--run", type=Path)
    e.add_argument("--split", choices=["test", "validation"], default="test")
    e.add_argument("--limit", type=int, default=0)
    a = parser.parse_args()
    if a.depth < 0 or a.length < 1 or a.pixels < 28**2:
        parser.error("Invalid trajectory length or pixel budget")
    if a.command == "train":
        if a.teacher == "medplib" and (
            a.medplib_checkpoint is None or not a.device.startswith("cuda")
        ):
            parser.error(
                "MedPLIB training requires CUDA and --medplib-checkpoint or MEDPLIB_CHECKPOINT"
            )
        if not (
            a.group >= 2
            and (a.off_group == 0 or a.off_group >= 2)
            and a.rank > 0
            and a.epochs > 0
            and 0 < a.top_p <= 1
            and 0 < a.clip < 1
            and math.isfinite(a.lr)
            and a.lr > 0
            and a.warmup >= 0
            and a.steps >= 0
        ):
            parser.error("Invalid training configuration")
        train(a)
    else:
        evaluate(a)


if __name__ == "__main__":
    main()
