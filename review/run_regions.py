"""Rebuild the evaluation inputs or predict the locked reverse-direction outputs."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "depth_windows"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["inputs", "seed42", "seed43", "mirror42"])
    p.add_argument("root", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    args = p.parse_args()
    if args.mode != "inputs":
        if not args.checkpoint:
            p.error("Prediction requires the matching --checkpoint")
        from predict import load_engine, predict
        from vesuvius.ink_detection.inference import infer as villa

        engine = load_engine(args.checkpoint, mirror=args.mode == "mirror42")
    for row in json.loads((ROOT / "review/regions.json").read_text()):
        name = f"{row['specimen']}_{row['y']}_{row['x']}"
        src = args.root / "inputs" / name
        if args.mode == "inputs":
            from prepare import prepare

            prepare(
                row["specimen"], row["y"], row["x"], row["side"], src, args.cache, 12
            )
        elif args.mode == "mirror42":
            out = args.root / args.mode / name
            out.mkdir(parents=True, exist_ok=False)
            cfg, model, device = engine
            villa.infer_single_zarr(
                args=cfg,
                input_zarr=src / "centered.zarr",
                configured_model=model,
                device=device,
                output_tiff=out / "single-reverse.tif",
                layer_direction="reverse",
            )
        else:
            predict(
                src / "centered.zarr",
                args.root / args.mode / name / "centered",
                engine,
                ("reverse",),
            )


if __name__ == "__main__":
    main()
