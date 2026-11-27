"""Apply three depth windows to a 17-plane local Zarr with the pinned Villa model."""

import argparse
import logging
import tempfile
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

import numpy as np
import tifffile
import torch
import zarr
from vesuvius.ink_detection.inference import infer as villa


def load_engine(checkpoint, mirror=False):
    # Use the same model, preprocessing, precision and tiling settings as Villa's CLI.
    args = villa.parse_args(
        [
            "surface.zarr",
            str(checkpoint),
            "ink.tif",
            "--resolution",
            "0",
            "--direction",
            "both",
            "--amp-dtype",
            "bf16",
            "--no-compile",
            "--batch-size",
            "4",
            "--num-workers",
            "0",
            "--overlap",
            "0.5",
            "--blend-mode",
            "hann",
        ]
    )
    args.tta_mirror = mirror
    torch.set_float32_matmul_precision("high")
    model = villa.configure_model(args)
    net, device = villa.prepare_model_for_inference(
        model.model,
        gpu_ids=args.gpu_ids,
        compile_model=args.compile_model,
        compile_mode=args.compile_mode,
    )
    if model.input_depth != 17:
        raise ValueError("This depth-window experiment requires a 17-plane checkpoint")
    return args, replace(model, model=net), device


def padded_volume(source, destination):
    root = zarr.open(str(source), mode="r")
    array = root if hasattr(root, "shape") else root["0"]
    if (
        array.ndim != 3
        or array.shape[0] != 17
        or min(array.shape[1:]) < 128
        or array.dtype != np.uint8
    ):
        raise ValueError("Expected a uint8 (17,Y,X) array with both image axes >=128")
    h, w = array.shape[1:]
    group = zarr.open_group(str(destination), mode="w", zarr_format=2)
    padded = group.create_array(
        "0", shape=(19, h, w), chunks=(19, 128, 128), dtype="u1"
    )
    for y in range(0, h, 512):
        for x in range(0, w, 512):
            area = np.s_[:, y : y + 512, x : x + 512]
            tile = array[area]
            padded[area] = np.concatenate([tile[:1], tile, tile[-1:]], axis=0)


def fuse(paths, destination):
    # Villa writes tiled TIFFs. Decode only the tiles needed for the output tile.
    with ExitStack() as stack:
        arrays = []
        for path in paths:
            tif = stack.enter_context(tifffile.TiffFile(path))
            store = stack.enter_context(tif.pages[0].aszarr())
            arrays.append(zarr.open_array(store, mode="r"))
        h, w = arrays[0].shape

        def tiles():
            for y in range(0, h, 128):
                for x in range(0, w, 128):
                    area = np.s_[y : y + 128, x : x + 128]
                    yield np.maximum.reduce([a[area] for a in arrays])

        tifffile.imwrite(
            destination,
            tiles(),
            shape=(h, w),
            dtype=np.uint8,
            tile=(128, 128),
            compression="lzw",
            bigtiff=True,
            metadata=None,
        )


def predict(source, output, engine, directions):
    if output.exists():
        raise FileExistsError(output)
    args, model, device = engine
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        root = Path(temp)
        dest = root / "results"
        dest.mkdir()
        padded = root / "padded.zarr"
        padded_volume(source, padded)
        for index, name in enumerate(("minus", "single", "plus")):
            window = argparse.Namespace(**vars(args))
            window.layer_start = index
            window.layer_end = index + 17
            for direction in directions:
                villa.infer_single_zarr(
                    args=window,
                    input_zarr=padded,
                    configured_model=model,
                    device=device,
                    output_tiff=dest / f"{name}-{direction}.tif",
                    layer_direction=direction,
                )
        for direction in directions:
            fuse(
                [
                    dest / f"{name}-{direction}.tif"
                    for name in ("minus", "single", "plus")
                ],
                dest / f"max-{direction}.tif",
            )
        dest.rename(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--direction", choices=("forward", "reverse", "both"), default="both"
    )
    p.add_argument(
        "--mirror",
        action="store_true",
        help="Also apply Villa's XY mirror averaging per depth window",
    )
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO)
    directions = (
        ("forward", "reverse") if args.direction == "both" else (args.direction,)
    )
    predict(
        args.input, args.output, load_engine(args.checkpoint, args.mirror), directions
    )
