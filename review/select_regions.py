"""Select unused labeled crops by ink density, without loading predictions."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "depth_windows"))
from prepare import PROFILES, read_labels
from select_crops import SEEN

SIDE = 384
STRATA = (
    ("blank", 0, 0, 0),
    ("sparse", 0, 0.10, 0.05),
    ("medium", 0.10, 0.30, 0.20),
    ("dense", 0.30, 1, 0.45),
)


def overlaps(y, x, rect):
    a, b, side = rect
    return y < a + side and a < y + SIDE and x < b + side and b < x + SIDE


def select(cache):
    past = json.loads((ROOT / "depth_windows/crops.json").read_text())
    output = []
    for specimen in PROFILES:
        ink, valid = read_labels(specimen, cache)
        excluded = list(SEEN[specimen]) + [
            (i["y"], i["x"], i["side"]) for i in past if i["specimen"] == specimen
        ]
        candidates = []
        for y in range(0, ink.shape[0] - SIDE + 1, 128):
            for x in range(0, ink.shape[1] - SIDE + 1, 128):
                if any(overlaps(y, x, r) for r in excluded):
                    continue
                region = np.s_[y + 64 : y + SIDE - 64, x + 64 : x + SIDE - 64]
                n = int(valid[region].sum())
                if n < 8192:
                    continue
                pos = int(np.count_nonzero(ink[region] & valid[region]))
                candidates.append((y, x, n, pos))
        for label, lo, hi, target in reversed(STRATA):
            ranked = []
            for y, x, n, pos in candidates:
                f = pos / n
                if (pos == 0 if label == "blank" else lo < f <= hi) and not any(
                    overlaps(y, x, r) for r in excluded
                ):
                    ranked.append((abs(f - target), -n, y, x, pos))
            if ranked:
                _, minus_n, y, x, pos = min(ranked)
                excluded.append((y, x, SIDE))
                output.append(
                    {
                        "specimen": specimen,
                        "y": y,
                        "x": x,
                        "side": SIDE,
                        "stratum": label,
                        "ink": pos,
                        "background": -minus_n - pos,
                    }
                )
    return output


if __name__ == "__main__":
    cache = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".cache")
    print(json.dumps(select(cache), indent=2))
