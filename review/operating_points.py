"""Fix cutoffs for three competing probability maps on the previous benchmark."""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def gray(path):
    with Image.open(path) as img:
        return np.array(img)


def blend(a, b):
    if a.shape != b.shape or a.dtype != np.uint8 or b.dtype != np.uint8:
        raise ValueError("Both maps must be registered uint8 images")
    return ((a.astype(np.uint16) + b + 1) // 2).astype(np.uint8)


def maps(root, name):
    first = gray(root / "seed42" / name / "centered/max-reverse.tif")
    second = gray(root / "seed43" / name / "centered/max-reverse.tif")
    return {
        "seed42": first,
        "two_seed": blend(first, second),
        "mirror42": gray(root / "mirror42" / name / "single-reverse.tif"),
    }


def fit(root):
    dev = json.loads(
        (Path(__file__).resolve().parents[1] / "depth_windows/crops.json").read_text()
    )
    hist = {}
    for row in dev:
        name = f"{row['specimen']}_{row['y']}_{row['x']}"
        gold = gray(root / "inputs" / name / "reference.png")
        for method, im in maps(root, name).items():
            bins = np.bincount(im[gold == 255], minlength=256)
            count = hist.setdefault((row["specimen"], method), np.zeros(256, np.int64))
            count += bins[::-1].cumsum()[::-1]
    specs = sorted({c["specimen"] for c in dev})
    return {
        m: max(
            t
            for t in range(256)
            if all(hist[s, m][t] >= 0.98 * hist[s, "seed42"][128] for s in specs)
        )
        for m in ("seed42", "two_seed", "mirror42")
    }


if __name__ == "__main__":
    print(json.dumps(fit(Path(sys.argv[1])), indent=2))
