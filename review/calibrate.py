"""Choose one neighbor-support rule and one scalar cutoff on the previous seven crops."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from support import support_mask

HERE = Path(__file__).resolve().parent


def load_maps(folder):
    maps = []
    for name in ("minus", "single", "plus"):
        with Image.open(folder / f"{name}-reverse.tif") as image:
            maps.append(np.array(image))
    return maps


def retained(pred, gold):
    return np.array(
        [np.count_nonzero(pred & (gold == 255)), np.count_nonzero(pred & (gold == 0))]
    )


def fit(root):
    crops = json.loads((HERE.parent / "depth_windows/crops.json").read_text())
    rules = [(r, t) for r in (1, 2, 4, 8, 12, 16) for t in (120, 124, 128)]
    cutoffs = list(range(128, 161))
    groups = {}
    for c in crops:
        name = f"{c['specimen']}_{c['y']}_{c['x']}"
        with Image.open(root / "inputs" / name / "reference.png") as im:
            ref = np.array(im)
        for seed in (42, 43):
            maps = load_maps(root / f"seed{seed}" / name / "centered")
            maximum = np.maximum.reduce(maps)
            group = groups.setdefault((seed, c["specimen"]), {})
            for key in rules + cutoffs:
                pred = (
                    support_mask(maps, *key)[1]
                    if isinstance(key, tuple)
                    else maximum >= key
                )
                group[key] = group.get(key, np.zeros(2, dtype=int)) + retained(
                    pred, ref
                )

    def utility(key):
        ratios = np.array([m[key] / m[128] for m in groups.values()])
        return float(1 - ratios[:, 1].mean()) if ratios[:, 0].min() >= 0.98 else -1

    # Stable ties favor the first candidate as listed. The scalar cutoff is fit independently.
    best = max(rules, key=utility)
    if utility(best) < 0:
        raise ValueError(
            "No support rule met the six development retention constraints"
        )
    scalar = max(cutoffs, key=utility)
    return {
        "radius": best[0],
        "support_cutoff": best[1],
        "candidate_cutoff": 128,
        "scalar_control": scalar,
        "calibration_crops": 7,
        "minimum_development_tp_retention": 0.98,
        "development_mean_fraction_fp_removed": utility(best),
        "development_scalar_mean_fraction_fp_removed": utility(scalar),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("downloaded_examples", type=Path)
    print(json.dumps(fit(p.parse_args().downloaded_examples), indent=2))
