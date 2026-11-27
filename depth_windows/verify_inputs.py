"""Verify the block-mean control, source hashes, and samples of all v2 label grids."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import zarr
from numcodecs import get_codec
from PIL import Image
from prepare import KINDS, PROFILES, fetch, mask_paths, metadata


def check(item, root, cache, upstream):
    k, y, x, side = item["specimen"], item["y"], item["x"], item["side"]
    folder = root / f"{k}_{y}_{x}"
    origin = json.loads((folder / "sources.json").read_text())
    meta = metadata(k, cache)
    sg, label, _ = PROFILES[k]
    codec = get_codec(meta["compressor"]) if meta["compressor"] else None
    prepared = zarr.open_group(str(folder / "block.zarr"), mode="r")["0"][:]
    for dy in range(side // 32):
        for dx in range(side // 32):
            key = f"{sg}.zarr/0/0.{y // 32 + dy}.{x // 32 + dx}"
            data = fetch(k, key, cache).read_bytes()
            assert hashlib.sha256(data).hexdigest() == origin["sha256"][key]
            chunk = np.frombuffer(
                codec.decode(data) if codec else data, np.uint8
            ).reshape(meta["chunks"])
            prior = np.rint(upstream.block_mean(chunk, (4, 4, 4))).astype("u1")
            np.testing.assert_array_equal(
                prior, prepared[:, 32 * dy : 32 * dy + 32, 32 * dx : 32 * dx + 32]
            )
    with Image.open(folder / "reference.png") as img:
        ref = np.asarray(img)
    blocks = []
    for dy in range(side // 32):
        for dx in range(side // 32):
            b = ref[32 * dy : 32 * dy + 32, 32 * dx : 32 * dx + 32]
            blocks.append((min(int((b == 255).sum()), int((b == 0).sum())), dy, dx))
    diversity, dy, dx = max(blocks)
    if not diversity:
        raise ValueError("No mixed block for the label check")
    row, col = y // 32 + dy, x // 32 + dx
    for kind, path in zip(KINDS, mask_paths(k, cache)):
        assert (
            hashlib.sha256(path.read_bytes()).hexdigest() == origin["sha256"][path.name]
        )
        prefix = f"{label}_{kind}_v2.zarr/0/"
        lm = json.loads(fetch(k, prefix + ".zarray", cache).read_bytes())
        assert lm["shape"] == meta["shape"] and lm["chunks"] == meta["chunks"]
        key = prefix + lm.get("dimension_separator", ".").join(map(str, [0, row, col]))
        buf = fetch(k, key, cache).read_bytes()
        a = np.frombuffer(get_codec(lm["compressor"]).decode(buf), np.uint8).reshape(
            lm["chunks"]
        )
        with Image.open(path) as image:
            tile = np.array(
                image.crop((128 * col, 128 * row, 128 * (col + 1), 128 * (row + 1)))
            )[2::4, 2::4]
        np.testing.assert_array_equal(tile > 0, a[32, 2::4, 2::4] > 0)
    return {
        "crop": folder.name,
        "source_chunks": (side // 32) ** 2,
        "block_mean_equal": True,
        "matched_label_layers": list(KINDS),
        "probe_chunk_yx": [row, col],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("published_pool_script", type=Path)
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    args = p.parse_args()
    spec = importlib.util.spec_from_file_location(
        "published_pool_surface", args.published_pool_script
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    crops = json.loads(Path(__file__).with_name("crops.json").read_text())
    print(json.dumps([check(c, args.root, args.cache, mod) for c in crops], indent=2))
