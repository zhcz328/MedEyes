"""Execute the original GRN.forward and CVS.sample_trajectories APIs without Qwen or network."""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageStat
from models import CVSConfig, ConfidenceValueSampler, GazeGuidedReasoningNavigator
from models.region_guide import RegionGuide


def run(image, mask, question, seed, samples, length, top_p, threshold):
    torch.manual_seed(seed)
    w, h = image.size
    if min(w, h) < 2:
        raise ValueError("Image must be at least 2x2")
    if mask is not None and mask.size != image.size:
        raise ValueError("Mask and image sizes differ")
    x, y = w // 2, h // 2
    boxes = [(0, 0, x, y), (x, 0, w, y), (0, y, x, h), (x, y, w, h)]
    if mask is None:
        scores = [
            min(1.0, ImageStat.Stat(image.crop(b).convert("L")).stddev[0] / 127.5)
            for b in boxes
        ]
    else:
        mask = mask.convert("L").point(lambda p: 255 if p else 0)
        scores = [ImageStat.Stat(mask.crop(b)).mean[0] / 255 for b in boxes]
    provider = RegionGuide(boxes, scores)
    navigator = GazeGuidedReasoningNavigator(n_regions=4)
    cvs = ConfidenceValueSampler(
        CVSConfig(
            nucleus_p=top_p,
            max_trajectory_length=length,
            n_expert_trajectories=samples,
            termination_confidence=threshold,
        )
    )
    trajectories = cvs.sample_trajectories(navigator, image, provider, question)
    return dict(
        provider="mask" if mask else "contrast_proxy",
        bbox_format="xyxy_pixels",
        seed=seed,
        trajectories=trajectories,
        dialogs=cvs.parse_trajectories(trajectories),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inp = parser.add_mutually_exclusive_group(required=True)
    inp.add_argument("--image", type=Path)
    inp.add_argument(
        "--data",
        type=Path,
        help="Run the contrast-proxy module check on a whole canonical split",
    )
    parser.add_argument(
        "--split", choices=["train", "validation", "test"], default="test"
    )
    parser.add_argument("--mask", type=Path)
    parser.add_argument("--question", default="Which region should be examined?")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument("--length", type=int, default=4)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--threshold", type=float, default=0.85)
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    if a.data:
        from collections import Counter
        from .data import digest, load_split, write_json

        if a.mask:
            parser.error("--mask applies to a single --image only")
        rows = load_split(a.data, a.split)
        a.output.mkdir(parents=True, exist_ok=False)
        counts = Counter()
        traced = 0
        with (a.output / "trajectories.jsonl").open("x") as out:
            for row in rows:
                with Image.open(a.data / row["image"]) as im:
                    tracks = run(
                        im.convert("RGB"),
                        None,
                        row["question"],
                        a.seed,
                        a.samples,
                        a.length,
                        a.top_p,
                        a.threshold,
                    )["trajectories"]
                for track in tracks:
                    for step in track["steps"]:
                        action = step["action"]
                        counts[action["action_type"]] += 1
                        if action["action_type"] == "drill":
                            x1, y1, x2, y2 = action["region"]["bbox"]
                            if action["analysis"]["size"] != [x2 - x1, y2 - y1]:
                                raise RuntimeError(
                                    "Drill feedback did not match selected box"
                                )
                traced += len(tracks)
                out.write(
                    json.dumps(
                        dict(id=row["id"], image=row["image"], trajectories=tracks)
                    )
                    + "\n"
                )
        summary = dict(
            split=a.split,
            provider="contrast_proxy",
            n_questions=len(rows),
            trajectories=traced,
            actions=dict(counts),
            seed=a.seed,
            has_vqa_predictions=False,
            split_sha256=digest((a.data / f"{a.split}.json").read_bytes()),
        )
        write_json(a.output / "summary.json", summary)
        print(json.dumps(summary))
        return
    with Image.open(a.image) as f:
        image = f.convert("RGB")
    mask = None
    if a.mask:
        with Image.open(a.mask) as f:
            mask = f.convert("L")
    result = run(
        image, mask, a.question, a.seed, a.samples, a.length, a.top_p, a.threshold
    )
    with a.output.open("x") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"{len(result['trajectories'])} trajectories -> {a.output}")


if __name__ == "__main__":
    main()
