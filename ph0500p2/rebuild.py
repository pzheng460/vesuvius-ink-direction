"""Reconstruct the 0500P2 -1 crop from its public Level 0 surface render."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import shutil
from pathlib import Path
import time
from urllib.request import urlopen
from urllib.error import HTTPError

import numpy as np
from PIL import Image
import zarr
from numcodecs import get_codec

BASE = "https://huggingface.co/buckets/scrollprize/datasets/resolve/ink/0500p2/-1"
Y, X, SIDE = 19456, 4096, 2048
KINDS = ("inklabels", "supervision_mask", "validation_mask")
CACHE = Path(".cache/0500p2/-1")


def fetch(key):
    path = CACHE / key
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(5):
            try:
                with urlopen(f"{BASE}/{key}", timeout=30) as response:
                    data = response.read()
                tmp = path.with_name(path.name + ".partial")
                tmp.write_bytes(data)
                tmp.replace(path)
                break
            except HTTPError as exc:
                if exc.code == 404 or attempt == 4:
                    raise
                time.sleep(2**attempt)
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(2**attempt)
    return path


def read_surface(key):
    path = fetch(key)
    data = path.read_bytes()
    chunk = np.frombuffer(data, np.uint8).reshape(65, 128, 128)
    # XY centers are at 1.5 + 4k. The Z stencil is centered at 4k.
    # Bin [-2,+2] with half weight on the two end samples, replicating
    # the physical boundary at z=0 and 64 where the stencil crosses it.
    xy = chunk.reshape(65, 32, 4, 32, 4).mean(axis=(2, 4))
    centers = np.arange(0, 65, 4)
    pooled = sum(
        w * xy[np.clip(centers + d, 0, 64)]
        for d, w in [(-2, 0.125), (-1, 0.25), (0, 0.25), (1, 0.25), (2, 0.125)]
    )
    return np.rint(pooled).astype(np.uint8), sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--keep-fine",
        action="store_true",
        help="Also stage the full-resolution source crop for other pooling tools",
    )
    args = parser.parse_args()
    out = args.out
    if out.exists() and any(out.iterdir()):
        parser.error("Choose a new or empty output directory for the reconstruction")
    out.mkdir(exist_ok=True, parents=True)
    attrs = json.loads(fetch("-1.zarr/.zattrs").read_bytes())
    meta = json.loads(fetch("-1.zarr/0/.zarray").read_bytes())
    assert meta["shape"] == [65, 24659, 13696] and meta["chunks"] == [65, 128, 128]
    assert (
        meta["compressor"] is None and meta["dtype"] == "|u1" and meta["order"] == "C"
    )
    assert (
        attrs["slice_step"] == 1
        and attrs["source_group"] == 0
        and "2.215um" in attrs["source_zarr"]
    )
    volume = np.empty((17, 512, 512), np.uint8)
    keys = [
        f"-1.zarr/0/0.{r}.{c}"
        for r in range(Y // 128, (Y + SIDE) // 128)
        for c in range(X // 128, (X + SIDE) // 128)
    ]
    hashes = {}
    with ThreadPoolExecutor(max_workers=16) as pool:
        for i, (data, digest) in enumerate(pool.map(read_surface, keys)):
            r, c = divmod(i, 16)
            volume[:, r * 32 : (r + 1) * 32, c * 32 : (c + 1) * 32] = data
            hashes[keys[i]] = digest
    if args.keep_fine:
        fine = out / "fine.zarr"
        (fine / "0").mkdir(parents=True)
        (fine / ".zgroup").write_text(json.dumps({"zarr_format": 2}))
        cropped_meta = dict(meta, shape=[65, SIDE, SIDE])
        (fine / "0" / ".zarray").write_text(json.dumps(cropped_meta))
        for i, key in enumerate(keys):
            row, col = divmod(i, SIDE // 128)
            shutil.copyfile(CACHE / key, fine / "0" / f"0.{row}.{col}")
    print("Level 0 reconstruction complete", flush=True)
    group = zarr.open_group(str(out / "surface.zarr"), mode="w", zarr_format=2)
    group.create_array("0", data=volume, chunks=(17, 128, 128))
    axes = [dict(name=k, type="space", unit="micrometer") for k in ("z", "y", "x")]
    group.attrs["multiscales"] = [
        dict(
            version="0.4",
            axes=axes,
            datasets=[
                dict(
                    path="0",
                    coordinateTransformations=[
                        dict(type="scale", scale=[8.86] * 3),
                        dict(
                            type="translation",
                            translation=[
                                -32 * 2.215,
                                (Y + 1.5) * 2.215,
                                (X + 1.5) * 2.215,
                            ],
                        ),
                    ],
                )
            ],
        )
    ]
    Image.MAX_IMAGE_PIXELS = 350_000_000
    refs = {}
    for kind in KINDS:
        name = f"-1_{kind}_v2.tif"
        p = fetch(name)
        with Image.open(p) as image:
            assert image.size == (meta["shape"][2], meta["shape"][1])
            ref = np.asarray(image.crop((X, Y, X + SIDE, Y + SIDE))).copy()
        hashes[name] = sha256(p.read_bytes()).hexdigest()
        refs[kind] = ref[2::4, 2::4] > 0
        Image.fromarray(np.uint8(refs[kind]) * 255).save(out / (kind + ".png"))
    valid = refs["supervision_mask"] & refs["validation_mask"]
    valid[:64] = valid[-64:] = False
    valid[:, :64] = valid[:, -64:] = False
    reference = np.where(valid, refs["inklabels"] * 255, 128).astype(np.uint8)
    Image.fromarray(reference).save(out / "reference.png")
    # Verify official volumetric label encoding against full-resolution TIFFs
    # at four interior positions, with independent Zarr chunk reads.
    probes = []
    # Prefer mixed ink/background blocks spread across labelled rows.
    blocks = [
        (r, c)
        for r in range(16)
        for c in range(16)
        if 0
        < refs["inklabels"][32 * r : 32 * r + 32, 32 * c : 32 * c + 32].sum()
        < 1024
    ]
    assert len(blocks) >= 4
    for index in np.linspace(0, len(blocks) - 1, 4, dtype=int):
        dy, dx = blocks[index]
        row, col = Y // 128 + dy, X // 128 + dx
        for kind in KINDS:
            root = f"-1_{kind}_v2.zarr/0"
            m = json.loads(fetch(root + "/.zarray").read_bytes())
            assert m["shape"] == meta["shape"] and m["chunks"] == meta["chunks"]
            key = (
                root
                + "/"
                + m.get("dimension_separator", ".").join(map(str, [0, row, col]))
            )
            try:
                raw = fetch(key).read_bytes()
                label = np.frombuffer(
                    get_codec(m["compressor"]).decode(raw), np.uint8
                ).reshape(65, 128, 128)
                hashes[key] = sha256(raw).hexdigest()
            except HTTPError as exc:
                if exc.code != 404 or m["fill_value"] != 0:
                    raise
                label = np.zeros((65, 128, 128), np.uint8)
            given = refs[kind][dy * 32 : (dy + 1) * 32, dx * 32 : (dx + 1) * 32]
            plane_matches = np.array_equal(label[32, 2::4, 2::4] > 0, given)
            probes.append(
                dict(
                    kind=kind,
                    row=row,
                    col=col,
                    occupied_planes=np.where(label.any((1, 2)))[0].tolist(),
                    matches_center=plane_matches,
                )
            )
            assert plane_matches, probes[-1]
    (out / "provenance.json").write_text(
        json.dumps(
            dict(
                source=BASE,
                source_render=attrs["source_zarr"],
                crop_level0_zyx=[[0, 65], [Y, Y + SIDE], [X, X + SIDE]],
                pixel_spacing_source_um=2.215,
                label_probes=probes,
                input_sha256=hashes,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
