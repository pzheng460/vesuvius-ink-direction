"""Rebuild the evaluation inputs or predict the locked reverse-direction outputs."""

import argparse
import json
import sys
import tempfile
from hashlib import file_digest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "depth_windows"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["inputs", "seed42", "seed43", "mirror42"])
    p.add_argument("root", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    args = p.parse_args()
    final = args.root / args.mode
    args.root.mkdir(parents=True, exist_ok=True)
    if final.exists():
        p.error(f"Output already exists: {final}")
    if args.mode != "inputs":
        if not args.checkpoint:
            p.error("Prediction requires the matching --checkpoint")
        expected = (
            "2aeaa85a35ef28d7bc7bf3e848c4a6a91385e9132710927fdba41133c4ecb28f"
            if args.mode == "seed43"
            else "e635558ae6a1a807a7e5ec1e83adfd45bc3c0ac53883ea43f1d4e085d62a9cab"
        )
        with args.checkpoint.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != expected:
                p.error(
                    f"Checkpoint does not match the published weights for {args.mode}"
                )
        from predict import load_engine, predict
        from vesuvius.ink_detection.inference import infer as villa

        engine = load_engine(args.checkpoint, mirror=args.mode == "mirror42")
    with tempfile.TemporaryDirectory(dir=args.root) as temp:
        staged = Path(temp) / "run"
        staged.mkdir()
        for row in json.loads((ROOT / "review/regions.json").read_text()):
            name = f"{row['specimen']}_{row['y']}_{row['x']}"
            src = args.root / "inputs" / name
            if args.mode == "inputs":
                from prepare import prepare

                prepare(
                    row["specimen"],
                    row["y"],
                    row["x"],
                    row["side"],
                    staged / name,
                    args.cache,
                    12,
                )
            elif args.mode == "mirror42":
                out = staged / name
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
                    staged / name / "centered",
                    engine,
                    ("reverse",),
                )
        staged.rename(final)


if __name__ == "__main__":
    main()
