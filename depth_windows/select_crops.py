"""Choose annotated test locations before prediction, excluding earlier experiments."""

import argparse
import json
from pathlib import Path

import numpy as np
from prepare import PROFILES, read_labels

# Earlier inspected (Y, X, side) in the same 4x downsampled grid.
SEEN = {
    "0500p2": [(4864, 1024, 512), (4864, 1536, 512)],
    "841": [(512, 3456, 768), (2560, 2560, 768)],
    "0009b": [(4608, 3584, 768)],
}
SIDE = 384


def select(cache):
    picks = []
    for specimen in PROFILES:
        ink, valid = read_labels(specimen, cache)
        candidates = []
        for y in range(0, ink.shape[0] - SIDE + 1, 128):
            for x in range(0, ink.shape[1] - SIDE + 1, 128):
                if any(
                    y < a + s and a < y + SIDE and x < b + s and b < x + SIDE
                    for a, b, s in SEEN[specimen]
                ):
                    continue
                roi = np.s_[y + 64 : y + SIDE - 64, x + 64 : x + SIDE - 64]
                pos = int((ink[roi] & valid[roi]).sum())
                neg = int(valid[roi].sum()) - pos
                if min(pos, neg) >= 1024:
                    candidates.append((-min(pos, neg), y, x, pos, neg))
        chosen = []
        for _, y, x, pos, neg in sorted(candidates):
            if any(max(abs(y - a), abs(x - b)) < 2 * SIDE for a, b in chosen):
                continue
            chosen.append((y, x))
            picks.append(
                {
                    "specimen": specimen,
                    "y": y,
                    "x": x,
                    "side": SIDE,
                    "ink": pos,
                    "background": neg,
                }
            )
            if len(chosen) == 3:
                break
    return picks


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    print(json.dumps(select(p.parse_args().cache), indent=2))
