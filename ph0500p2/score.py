"""Score probability TIFFs against the published 0500P2 reference mask."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def counts(image, reference):
    if image.shape != reference.shape or image.ndim != 2:
        raise ValueError("Expected a 2D probability map on the reference pixel grid")
    if image.dtype != np.uint8:
        raise ValueError("Expected a uint8 probability map")
    if not np.isin(reference, (0, 128, 255)).all():
        raise ValueError("Unexpected reference value")
    valid = reference != 128
    gold = reference[valid] == 255
    hit = image[valid] >= 128
    tp = int(np.count_nonzero(hit & gold))
    fp = int(np.count_nonzero(hit & ~gold))
    fn = int(np.count_nonzero(~hit & gold))
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "dice": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("predictions", nargs="+", type=Path)
    args = parser.parse_args()
    with Image.open(args.reference) as mask:
        reference = np.array(mask)
    results = {}
    for path in args.predictions:
        with Image.open(path) as image:
            results[str(path)] = counts(np.asarray(image), reference)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
