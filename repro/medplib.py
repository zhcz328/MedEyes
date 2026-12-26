"""Run the official MedPLIB segmentation expert through MedEyes GRN and CVS."""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from models import (
    CVSConfig,
    ConfidenceValueSampler,
    GazeGuidedReasoningNavigator,
    MedPLIBWrapper,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "checkpoint", "image", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--segment-prompt", required=True)
    p.add_argument("--question", required=True)
    args = p.parse_args()
    model = MedPLIBWrapper(args.checkpoint, source=args.source)
    with Image.open(args.image) as file:
        image = file.convert("RGB")
    expert = model.for_image(image, args.question, args.segment_prompt)
    torch.manual_seed(42)
    grn = GazeGuidedReasoningNavigator(scanning_prompt=args.segment_prompt)
    sampler = ConfidenceValueSampler(
        CVSConfig(
            n_expert_trajectories=1, max_trajectory_length=2, termination_confidence=1.0
        )
    )
    paths = sampler.sample_trajectories(grn, image, expert, args.question)
    model.close()
    args.output.mkdir(parents=True, exist_ok=False)
    Image.fromarray(expert.mask * 255).save(args.output / "mask.png")
    report = dict(
        model="Huangxs/MedPLIB-7b-2e",
        checkpoint=str(args.checkpoint.resolve()),
        image=str(args.image.resolve()),
        image_size=image.size,
        question=args.question,
        segment_prompt=args.segment_prompt,
        segment_response=expert.segment_text,
        seg_token_requested=expert.seg_token_requested,
        mask_threshold=0.1,
        foreground_pixels=int(expert.mask.sum()),
        regions=expert.regions,
        trajectories=paths,
    )
    (args.output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(args.output / "result.json")


if __name__ == "__main__":
    main()
