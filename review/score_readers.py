"""Score a pair of independent, complementary reader exports against public ink labels."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def summarize(rows):
    time = sum(r["active_ms"] for r in rows)
    ink = sum(r["traced_ink_pixels"] for r in rows)
    background = sum(r["traced_background_pixels"] for r in rows)
    return {
        "regions": len(rows),
        "active_seconds": time / 1000,
        "ink_pixels": ink,
        "background_pixels": background,
        "annotated_ink_fraction": ink / (ink + background)
        if ink + background
        else None,
        "ink_pixels_per_active_minute": 60000 * ink / time if time else None,
        "no_confident_stroke": sum(r["no_confident_stroke"] for r in rows),
    }


def trace_mask(strokes):
    if not isinstance(strokes, list):
        raise TypeError("Invalid stroke list")
    image = Image.new("L", (256, 256))
    draw = ImageDraw.Draw(image)
    for line in strokes:
        if not isinstance(line, list) or not line:
            raise ValueError("Empty stroke path")
        for p in line:
            if (
                not isinstance(p, list)
                or len(p) != 2
                or any(type(v) is not int or not 0 <= v <= 255 for v in p)
            ):
                raise ValueError("Stroke point outside the trial image")
        pts = list(map(tuple, line))
        if len(pts) > 1:
            draw.line(pts, fill=255, width=3, joint="curve")
        for x, y in (pts[0], pts[-1]):
            draw.ellipse((x - 1, y - 1, x + 1, y + 1), fill=255)
    return np.asarray(image) > 0


def score_pair(root, key, reports):
    if (
        len(reports) != 2
        or {r["form"] for r in reports} != {"A", "B"}
        or len({r["session"] for r in reports}) != 2
    ):
        raise ValueError("Expected distinct sessions, one from each form")
    rows = []
    for r in reports:
        if (
            r["version"] != 1
            or r["study"] != key["study"]
            or not isinstance(r["session"], str)
            or not r["session"]
        ):
            raise ValueError("Unknown study or session")
        lookup = key["forms"][r["form"]]
        if [t["item"] for t in r["trials"]] != list(lookup):
            raise ValueError("Expected a complete form in its assigned order")
        for t in r["trials"]:
            arm = lookup[t["item"]]
            ms = t["active_ms"]
            if (
                type(ms) is not int
                or ms < 0
                or type(t["pauses"]) is not int
                or t["pauses"] < 0
            ):
                raise ValueError("Invalid timing data")
            if type(t["no_confident_stroke"]) is not bool or t[
                "no_confident_stroke"
            ] != (not t["strokes"]):
                raise ValueError("Stroke and abstention records disagree")
            with Image.open(root / "inputs" / arm["region"] / "reference.png") as image:
                ref = np.array(image.crop((64, 64, 320, 320)))
            mark = trace_mask(t["strokes"])
            rows.append(
                dict(
                    form=r["form"],
                    **arm,
                    active_ms=ms,
                    no_confident_stroke=t["no_confident_stroke"],
                    traced_ink_pixels=int(np.count_nonzero(mark & (ref == 255))),
                    traced_background_pixels=int(np.count_nonzero(mark & (ref == 0))),
                    traced_excluded_pixels=int(np.count_nonzero(mark & (ref == 128))),
                )
            )
    return {
        "study": key["study"],
        "methods": {
            m: summarize([r for r in rows if r["method"] == m])
            for m in ("single", "max")
        },
        "per_region": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence_root", type=Path)
    p.add_argument("report", type=Path, nargs=2)
    p.add_argument(
        "--key", type=Path, default=Path(__file__).with_name("reader-key.json")
    )
    a = p.parse_args()
    print(
        json.dumps(
            score_pair(
                a.evidence_root,
                json.loads(a.key.read_text()),
                [json.loads(f.read_text()) for f in a.report],
            ),
            indent=2,
        )
    )
