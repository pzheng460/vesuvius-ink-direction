"""Run or score the secondary Villa mirror comparison on the locked crops."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from score import measures, summarize


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference_root", type=Path)
    p.add_argument("mirror_root", type=Path)
    p.add_argument(
        "--checkpoint",
        type=Path,
        help="Generate TIFFs from the prepared inputs before scoring",
    )
    args = p.parse_args()
    if args.checkpoint is not None:
        from predict import load_engine, predict

        if args.mirror_root.exists():
            p.error("Choose a new output directory")
        engine = load_engine(args.checkpoint, mirror=True)
    manifest = json.loads(Path(__file__).with_name("crops.json").read_text())
    crops = []
    for item in manifest:
        name = f"{item['specimen']}_{item['y']}_{item['x']}"
        folder = args.reference_root / name
        dest = args.mirror_root / name
        if args.checkpoint is not None:
            predict(folder / "centered.zarr", dest, engine, ("reverse",))
        with Image.open(folder / "reference.png") as img:
            ref = np.array(img)
        scores = {}
        for mode in ("single", "max"):
            with Image.open(dest / f"{mode}-reverse.tif") as img:
                scores[f"mirror/{mode}-reverse"] = measures(np.asarray(img), ref)
        crops.append(dict(**item, scores=scores))
    # Villa emits model setup messages to stdout, so write scores to a named file.
    (args.mirror_root / "metrics.json").write_text(
        json.dumps(summarize(crops), indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
