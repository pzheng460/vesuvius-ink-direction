"""Keep three-window ink candidates near a location supported by two windows."""

import argparse
import os
import tempfile
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import maximum_filter


def support_mask(maps, radius, support_cutoff):
    if not 0 <= support_cutoff <= 255 or radius < 0:
        raise ValueError("Invalid support cutoff or radius")
    if len(maps) != 3 or any(
        a.shape != maps[0].shape or a.dtype != np.uint8 or a.ndim != 2 for a in maps
    ):
        raise ValueError("Expected three registered grayscale uint8 maps")
    votes = sum((a >= support_cutoff).astype(np.uint8) for a in maps)
    support = maximum_filter(
        votes >= 2, size=2 * radius + 1, mode="constant", cval=False
    )
    candidates = np.maximum.reduce(maps) >= 128
    return candidates, candidates & support


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("minus", type=Path)
    p.add_argument("central", type=Path)
    p.add_argument("plus", type=Path)
    p.add_argument(
        "output",
        type=Path,
        help="New 8-bit TIFF: background 0, flagged 128, retained ink 255",
    )
    p.add_argument("--rule", type=Path, default=Path(__file__).with_name("rule.json"))
    args = p.parse_args()
    import json

    rule = json.loads(args.rule.read_text())
    data = [tifffile.imread(f) for f in (args.minus, args.central, args.plus)]
    hit, keep = support_mask(data, rule["radius"], rule["support_cutoff"])
    state = np.where(keep, 255, np.where(hit, 128, 0)).astype("u1")
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        staged = Path(temp) / "states.tif"
        tifffile.imwrite(staged, state, photometric="minisblack", metadata=None)
        os.link(staged, args.output)


if __name__ == "__main__":
    main()
