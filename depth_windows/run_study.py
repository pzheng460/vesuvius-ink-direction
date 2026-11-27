"""Predict both depth methods and directions for every manifest crop with one checkpoint."""

import argparse
import json
import shutil
from pathlib import Path

from predict import load_engine, predict


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("results", type=Path)
    args = p.parse_args()
    manifest = json.loads(Path(__file__).with_name("crops.json").read_text())
    if args.results.exists():
        p.error("Choose a new directory for this checkpoint's predictions")
    engine = load_engine(args.checkpoint)
    for crop in manifest:
        name = f"{crop['specimen']}_{crop['y']}_{crop['x']}"
        src = args.inputs / name
        out = args.results / name
        out.mkdir(parents=True)
        shutil.copyfile(src / "reference.png", out / "reference.png")
        for method in ("block", "centered"):
            predict(
                src / (method + ".zarr"), out / method, engine, ("forward", "reverse")
            )
        print(f"Finished {name}", flush=True)


if __name__ == "__main__":
    main()
