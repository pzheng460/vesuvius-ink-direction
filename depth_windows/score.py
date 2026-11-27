"""Score every locked crop from probability TIFFs, then average within specimens."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


def measures(prediction, reference):
    if (
        prediction.shape != reference.shape
        or prediction.dtype != np.uint8
        or prediction.ndim != 2
    ):
        raise ValueError("Expected a registered, single-channel uint8 prediction")
    if not np.isin(reference, (0, 128, 255)).all():
        raise ValueError("Unknown reference value")
    positive = np.bincount(prediction[reference == 255], minlength=256)[::-1].cumsum()
    negative = np.bincount(prediction[reference == 0], minlength=256)[::-1].cumsum()
    if not positive[-1] or not negative[-1]:
        raise ValueError("Reference must include annotated ink and background")
    precision = np.divide(
        positive, positive + negative, out=np.zeros(256), where=positive + negative > 0
    )
    # Each distinct uint8 score enters as one whole group, including ties.
    ap = float(np.dot(np.diff(positive, prepend=0), precision) / positive[-1])
    res = {"ap": ap}
    for threshold in (119, 128):
        i = 255 - threshold
        tp, fp, fn = map(int, (positive[i], negative[i], positive[-1] - positive[i]))
        res[str(threshold)] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "dice": 2 * tp / (2 * tp + fp + fn),
            "precision": float(precision[i]),
            "recall": tp / (tp + fn),
        }
    return res


def summarize(per_crop):
    rows = defaultdict(list)
    for crop in per_crop:
        for prediction, metrics in crop["scores"].items():
            rows[(crop["specimen"], prediction)].append(metrics)
    specimen = {}
    for (name, pred), ms in rows.items():
        specimen.setdefault(name, {})[pred] = {
            "ap": float(np.mean([m["ap"] for m in ms])),
            **{
                str(t): {
                    key: float(np.mean([m[str(t)][key] for m in ms]))
                    for key in ("dice", "precision", "recall")
                }
                for t in (119, 128)
            },
        }
    overall = {}
    for pred in per_crop[0]["scores"]:
        ms = [s[pred] for s in specimen.values()]
        overall[pred] = {
            "ap": float(np.mean([m["ap"] for m in ms])),
            **{
                str(t): {
                    key: float(np.mean([m[str(t)][key] for m in ms]))
                    for key in ("dice", "precision", "recall")
                }
                for t in (119, 128)
            },
        }
    return {
        "per_crop": per_crop,
        "per_specimen_macro": specimen,
        "specimen_macro": overall,
    }


def score(root, manifest):
    crops = []
    for item in manifest:
        name = f"{item['specimen']}_{item['y']}_{item['x']}"
        folder = root / name
        with Image.open(folder / "reference.png") as img:
            ref = np.array(img)
        if (
            int((ref == 255).sum()) != item["ink"]
            or int((ref == 0).sum()) != item["background"]
        ):
            raise ValueError(f"Manifest and reference labels disagree at {name}")
        scores = {}
        for sampling in ("block", "centered"):
            for direction in ("forward", "reverse"):
                for window in ("single", "max"):
                    path = folder / sampling / f"{window}-{direction}.tif"
                    with Image.open(path) as image:
                        scores[f"{sampling}/{window}-{direction}"] = measures(
                            np.asarray(image), ref
                        )
        crops.append(dict(**item, scores=scores))
    return summarize(crops)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "--manifest", type=Path, default=Path(__file__).with_name("crops.json")
    )
    args = p.parse_args()
    print(json.dumps(score(args.root, json.loads(args.manifest.read_text())), indent=2))
