"""Build two complementary, offline reader forms using raw predictions and a fixed display scale."""

import argparse
import base64
import hashlib
import io
import json
import random
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
STUDY = "ink-strokes-2026-11-v1"


def build(root, out):
    rows = json.loads((HERE / "regions.json").read_text())
    if len(rows) != 10:
        raise ValueError("This study is balanced for ten regions")
    rng = random.Random(20261127)
    rng.shuffle(rows)
    methods = ["single"] * 5 + ["max"] * 5
    rng.shuffle(methods)
    template = (HERE / "reader.template.html").read_text()
    out.mkdir(parents=True, exist_ok=True)
    key = {"study": STUDY, "forms": {}}
    for form in ("A", "B"):
        trials = []
        assignments = {}
        for row, arm_a in zip(rows, methods, strict=True):
            name = f"{row['specimen']}_{row['y']}_{row['x']}"
            method = (
                arm_a if form == "A" else ("max" if arm_a == "single" else "single")
            )
            item = (
                "r" + hashlib.sha256(f"{STUDY}/{form}/{name}".encode()).hexdigest()[:12]
            )
            f = root / "seed42" / name / "centered" / f"{method}-reverse.tif"
            with Image.open(f) as image:
                im = image.crop((64, 64, 320, 320))
                if im.mode != "L":
                    raise ValueError("Expected a raw 8-bit map")
                # Strip TIFF metadata and preserve original grayscale intensities.
                buf = io.BytesIO()
                Image.frombytes("L", im.size, im.tobytes()).save(buf, format="PNG")
            trials.append(
                {
                    "id": item,
                    "image": "data:image/png;base64,"
                    + base64.b64encode(buf.getvalue()).decode(),
                }
            )
            assignments[item] = {"region": name, "method": method}
        payload = {"study": STUDY, "form": form, "trials": trials}
        (out / f"reader-{form}.html").write_text(
            template.replace("__ITEMS__", json.dumps(payload, separators=(",", ":")))
        )
        key["forms"][form] = assignments
    (out / "reader-key.json").write_text(json.dumps(key, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    build(args.root, args.output)
