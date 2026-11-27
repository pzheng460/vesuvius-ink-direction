"""Recheck each recorded source hash and independently sample the v2 volumetric labels."""

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path
from urllib.error import HTTPError

import numpy as np
from numcodecs import get_codec
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "depth_windows"))
from prepare import KINDS, PROFILES, fetch, mask_paths, metadata


def check(row, root, cache):
    k = row["specimen"]
    name = f"{k}_{row['y']}_{row['x']}"
    folder = root / "inputs" / name
    provenance = json.loads((folder / "sources.json").read_text())
    for key, digest in provenance["sha256"].items():
        path = fetch(k, key, cache)
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(key)
    with Image.open(folder / "reference.png") as image:
        ref = np.array(image)
    # Pick a mixed block if possible, otherwise the one with most scored pixels.
    blocks = []
    for r in range(2, 10):
        for c in range(2, 10):
            a = ref[32 * r : 32 * r + 32, 32 * c : 32 * c + 32]
            n0 = int((a == 0).sum())
            n1 = int((a == 255).sum())
            blocks.append((min(n0, n1), n0 + n1, r, c))
    _, _, r, c = max(blocks)
    r += row["y"] // 32
    c += row["x"] // 32
    meta = metadata(k, cache)
    fill = []
    for kind, path in zip(KINDS, mask_paths(k, cache), strict=True):
        prefix = f"{PROFILES[k][1]}_{kind}_v2.zarr/0/"
        m = json.loads(fetch(k, prefix + ".zarray", cache).read_bytes())
        assert m["shape"] == meta["shape"] and m["chunks"] == [65, 128, 128]
        coord = m.get("dimension_separator", ".").join(map(str, (0, r, c)))
        try:
            raw = fetch(k, prefix + coord, cache).read_bytes()
            slab = np.frombuffer(
                get_codec(m["compressor"]).decode(raw), np.uint8
            ).reshape(m["chunks"])
            got = slab[32, 2::4, 2::4] > 0
        except HTTPError as e:
            if e.code != 404 or m["fill_value"] != 0:
                raise
            got = np.zeros((32, 32), bool)
            fill.append(kind)
        with Image.open(path) as im:
            expected = (
                np.asarray(im.crop((128 * c, 128 * r, 128 * c + 128, 128 * r + 128)))[
                    2::4, 2::4
                ]
                > 0
            )
        np.testing.assert_array_equal(got, expected)
    return {
        "region": name,
        "files_verified": len(provenance["sha256"]),
        "probe_chunk_yx": [r, c],
        "matched": list(KINDS),
        "sparse_fill": fill,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    a = p.parse_args()
    print(
        json.dumps(
            [
                check(row, a.root, a.cache)
                for row in json.loads((ROOT / "review/regions.json").read_text())
            ],
            indent=2,
        )
    )
