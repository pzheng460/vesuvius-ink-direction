"""Prepare public Level 0 ink crops on the same grid as the v2 labels."""

import argparse
import hashlib
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import sleep
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
import zarr
from numcodecs import get_codec
from PIL import Image

PROFILES = {
    "0500p2": ("-1", "-1", 2.215),
    "841": ("w00", "w00", 2.403),
    "0009b": (
        "auto_grown_20250919055754487_inp_hr_2um",
        "auto_grown_20250919055754487_inp_hr",
        2.401,
    ),
}
KINDS = ("inklabels", "supervision_mask", "validation_mask")
ORIGIN = "https://huggingface.co/buckets/scrollprize/datasets/resolve/ink"
Image.MAX_IMAGE_PIXELS = 560_000_000


def fetch(specimen, key, cache):
    segment = PROFILES[specimen][0]
    path = cache / specimen / segment / key
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"{ORIGIN}/{specimen}/{segment}/{key}"
    for attempt in range(4):
        try:
            with urlopen(url, timeout=45) as response:
                data = response.read()
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
                temp.write(data)
            Path(temp.name).replace(path)
            return path
        except OSError as exc:
            if attempt == 3 or isinstance(exc, HTTPError) and exc.code == 404:
                raise
            sleep(2**attempt)


def metadata(specimen, cache):
    segment, _, spacing = PROFILES[specimen]
    prefix = f"{segment}.zarr"
    meta = json.loads(fetch(specimen, prefix + "/0/.zarray", cache).read_bytes())
    attrs = json.loads(fetch(specimen, prefix + "/.zattrs", cache).read_bytes())
    if (
        meta["chunks"] != [65, 128, 128]
        or meta["shape"][0] != 65
        or meta["dtype"] != "|u1"
        or meta["order"] != "C"
        or meta.get("filters")
        or meta.get("dimension_separator", ".") != "."
        or attrs["slice_step"] != 1
        or attrs["source_group"] != 0
        or f"{spacing}um" not in attrs["source_zarr"]
    ):
        raise ValueError(f"Unexpected Level 0 layout or spacing for {specimen}")
    return meta


def mask_paths(specimen, cache):
    return [
        fetch(specimen, f"{PROFILES[specimen][1]}_{kind}_v2.tif", cache)
        for kind in KINDS
    ]


def read_labels(specimen, cache, box=None):
    dims = metadata(specimen, cache)["shape"][1:][::-1]
    masks = []
    for path in mask_paths(specimen, cache):
        with Image.open(path) as image:
            if list(image.size) != dims:
                raise ValueError(f"Label canvas and CT differ for {path}")
            region = image.crop(box) if box else image
            masks.append(np.asarray(region)[2::4, 2::4] > 0)
    return masks[0], masks[1] & masks[2]


def pool(chunk):
    xy = chunk.reshape(65, 32, 4, 32, 4).mean(axis=(2, 4))
    centers = np.arange(0, 65, 4)
    centered = sum(
        w * xy[np.clip(centers + d, 0, 64)]
        for d, w in [(-2, 0.125), (-1, 0.25), (0, 0.25), (1, 0.25), (2, 0.125)]
    )
    # This is the public block-mean comparator's valid-voxel rule for the last slab.
    block = np.concatenate([xy[:64].reshape(16, 4, 32, 32).mean(axis=1), xy[64:]])
    return [np.rint(arr).astype(np.uint8) for arr in (block, centered)]


def prepare(specimen, y, x, side, out, cache, workers):
    meta = metadata(specimen, cache)
    seg, _, um = PROFILES[specimen]
    if min(y, x) < 0 or side < 160 or any(value % 32 for value in (x, y, side)):
        raise ValueError(
            "Use nonnegative origins and a side >=160, all multiples of 32 on the output grid"
        )
    if (y + side) * 4 > meta["shape"][1] or (x + side) * 4 > meta["shape"][2]:
        raise ValueError("Crop exceeds the boundaries of this render")
    if workers < 1:
        raise ValueError("workers must be positive")
    arrays = [np.empty((17, side, side), np.uint8) for _ in range(2)]
    tiles = side // 32
    keys = [
        f"{seg}.zarr/0/0.{y // 32 + row}.{x // 32 + col}"
        for row in range(tiles)
        for col in range(tiles)
    ]
    codec = get_codec(meta["compressor"]) if meta["compressor"] else None

    def read(key):
        raw = fetch(specimen, key, cache).read_bytes()
        chunk = np.frombuffer(codec.decode(raw) if codec else raw, np.uint8).reshape(
            65, 128, 128
        )
        return pool(chunk), hashlib.sha256(raw).hexdigest()

    digests = {}
    with ThreadPoolExecutor(workers) as executor:
        for i, (planes, digest) in enumerate(executor.map(read, keys)):
            row, col = divmod(i, tiles)
            for arr, tile in zip(arrays, planes):
                arr[:, row * 32 : row * 32 + 32, col * 32 : col * 32 + 32] = tile
            digests[keys[i]] = digest
    labels, valid = read_labels(
        specimen, cache, (x * 4, y * 4, (x + side) * 4, (y + side) * 4)
    )
    for path in mask_paths(specimen, cache):
        digests[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    valid[:64] = valid[-64:] = False
    valid[:, :64] = valid[:, -64:] = False
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        dest = Path(temp) / "crop"
        dest.mkdir()
        for method, arr in zip(("block", "centered"), arrays):
            group = zarr.open_group(
                str(dest / (method + ".zarr")), mode="w", zarr_format=2
            )
            group.create_array("0", data=arr, chunks=(17, 128, 128))
            # The block mean's last slab contains only plane 64. Its affine describes interior centers.
            z0 = 1.5 if method == "block" else 0
            group.attrs["multiscales"] = [
                {
                    "version": "0.4",
                    "axes": [
                        {"name": n, "type": "space", "unit": "micrometer"}
                        for n in "zyx"
                    ],
                    "datasets": [
                        {
                            "path": "0",
                            "coordinateTransformations": [
                                {"type": "scale", "scale": [um * 4] * 3},
                                {
                                    "type": "translation",
                                    "translation": [
                                        (z0 - 32) * um,
                                        (4 * y + 1.5) * um,
                                        (4 * x + 1.5) * um,
                                    ],
                                },
                            ],
                        }
                    ],
                }
            ]
        Image.fromarray(np.where(valid, labels * 255, 128).astype(np.uint8)).save(
            dest / "reference.png"
        )
        (dest / "sources.json").write_text(
            json.dumps(
                {
                    "specimen": specimen,
                    "segment": seg,
                    "origin_yx": [y, x],
                    "side": side,
                    "source_um": um,
                    "source": f"{ORIGIN}/{specimen}/{seg}",
                    "sha256": digests,
                },
                indent=2,
            )
            + "\n"
        )
        dest.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("specimen", choices=PROFILES)
    parser.add_argument("y", type=int)
    parser.add_argument("x", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--side", type=int, default=384)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    args = parser.parse_args()
    prepare(
        args.specimen, args.y, args.x, args.side, args.output, args.cache, args.workers
    )
