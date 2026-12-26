"""Render the model's saved binary mask on its original image."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("mask", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with Image.open(args.image) as src, Image.open(args.mask) as segmentation:
        if src.size != segmentation.size:
            parser.error("Image and mask sizes must match")
        pixels = np.array(src.convert("RGB"))
        selected = np.asarray(segmentation.convert("L")) > 0
    pixels[selected] = np.rint(0.65 * pixels[selected] + 0.35 * np.array([0, 216, 184]))
    Image.fromarray(pixels).save(args.output)
