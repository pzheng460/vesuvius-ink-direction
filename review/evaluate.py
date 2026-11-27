"""Score the locked false-positive study on labeled positives and negatives."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from calibrate import load_maps
from operating_points import gray, maps
from support import support_mask

HERE = Path(__file__).resolve().parent


def counts(hit, ref):
    ink = ref == 255
    return np.array(
        [
            np.count_nonzero(hit & ink),
            np.count_nonzero(hit & (ref == 0)),
            np.count_nonzero(~hit & ink),
        ],
        dtype=np.int64,
    )


def stats(v):
    tp, fp, fn = map(int, v)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "dice": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
    }


def evaluate(root):
    rule = json.loads((HERE / "rule.json").read_text())
    cut = json.loads((HERE / "cutoffs.json").read_text())
    items = json.loads((HERE / "regions.json").read_text())
    totals = defaultdict(lambda: defaultdict(lambda: np.zeros(3, np.int64)))
    hist = defaultdict(lambda: np.zeros((2, 256), np.int64))
    changes = defaultdict(lambda: np.zeros(3, np.int64))
    out = []
    for c in items:
        name = f"{c['specimen']}_{c['y']}_{c['x']}"
        ref = gray(root / "inputs" / name / "reference.png")
        if np.sum(ref == 255) != c["ink"] or np.sum(ref == 0) != c["background"]:
            raise ValueError(f"Wrong evaluation mask for {name}")
        pp = maps(root, name)
        hits = {}
        for seed in [42, 43]:
            prob = load_maps(root / f"seed{seed}" / name / "centered")
            raw, filtered = support_mask(prob, rule["radius"], rule["support_cutoff"])
            maximum = np.maximum.reduce(prob)
            assert np.array_equal(
                maximum, gray(root / f"seed{seed}" / name / "centered/max-reverse.tif")
            )
            hits[f"max{seed}"] = raw
            hits[f"scalar{seed}"] = maximum >= rule["scalar_control"]
            hits[f"support{seed}"] = filtered
        for key, im in pp.items():
            hits["calibrated_" + key] = im >= cut[key]
            for i, val in enumerate((255, 0)):
                hist[key][i] += np.bincount(im[ref == val], minlength=256)
        for key in pp:
            before = hits["max42"] & (ref == 255)
            after = hits["calibrated_" + key] & (ref == 255)
            changes[key] += [
                np.count_nonzero(before & after),
                np.count_nonzero(before & ~after),
                np.count_nonzero(~before & after),
            ]
        scores = {}
        for key, hit in hits.items():
            n = counts(hit, ref)
            for group in ("all", c["specimen"], "stratum_" + c["stratum"]):
                totals[group][key] += n
            scores[key] = stats(n)
        out.append({"region": name, "stratum": c["stratum"], "results": scores})
    summed = {g: {k: stats(v) for k, v in ms.items()} for g, ms in totals.items()}
    curves = {k: ar[:, ::-1].cumsum(axis=1)[:, ::-1] for k, ar in hist.items()}
    ranking = {}
    for key, (pos, neg) in curves.items():
        target = summed["all"]["calibrated_" + key]["tp"]
        thresh = int(np.flatnonzero(curves["seed42"][0] >= target)[-1])
        precision = np.divide(pos, pos + neg, out=np.zeros(256), where=(pos + neg) > 0)
        ap = float(np.dot(hist[key][0], precision) / pos[0])
        ranking[key] = {
            "pooled_ap": ap,
            "diagnostic_seed42_threshold": thresh,
            "diagnostic_seed42_tp": int(curves["seed42"][0, thresh]),
            "diagnostic_seed42_fp": int(curves["seed42"][1, thresh]),
        }
    verdict = {}
    for seed in (42, 43):
        base = summed["all"][f"max{seed}"]
        alt = summed["all"][f"support{seed}"]
        scalar = summed["all"][f"scalar{seed}"]
        retention = alt["tp"] / base["tp"]
        verdict[str(seed)] = {
            "tp_retained_fraction": retention,
            "fp_removed": base["fp"] - alt["fp"],
            "fp_below_scalar": alt["fp"] < scalar["fp"],
            "passed": retention >= 0.98 and alt["fp"] < scalar["fp"],
        }
    return {
        "crops": len(items),
        "annotated_ink": sum(c["ink"] for c in items),
        "annotated_background": sum(c["background"] for c in items),
        "cutoffs": cut,
        "primary": verdict,
        "groups": summed,
        "ranking": ranking,
        "true_ink_locations_vs_max42": {
            k: {"shared": int(v[0]), "lost": int(v[1]), "gained": int(v[2])}
            for k, v in changes.items()
        },
        "per_crop": out,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    print(json.dumps(evaluate(p.parse_args().root), indent=2))
