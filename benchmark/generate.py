"""Download public labeled crops and reproduce paired model outputs. Run from repo root."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
from urllib.request import urlopen

import numpy as np
from numcodecs import get_codec
from PIL import Image
from predict import predict

DATA = "https://huggingface.co/buckets/scrollprize/datasets/resolve/ink"
CACHE = Path(".cache")
SIZE = 512
SOURCES = [
    ("0500p2", "-1", "_v2"), ("man5", "MAN5_outer_3", ""),
]
Image.MAX_IMAGE_PIXELS = 750_000_000


def fetch(scroll, segment, name):
    path = CACHE / scroll / segment / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(4):
            try:
                with urlopen(f"{DATA}/{scroll}/{segment}/{name}", timeout=45) as response:
                    body = response.read()
                path.with_name(path.name + ".partial").write_bytes(body)
                path.with_name(path.name + ".partial").replace(path)
                break
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
    return path


def masks(scroll, segment, suffix):
    kinds = ["inklabels", "supervision_mask"]
    if suffix:
        kinds.append("validation_mask")
    refs = []
    for kind in kinds:
        with Image.open(fetch(scroll, segment, segment + "_" + kind + suffix + ".tif")) as im:
            refs.append(np.asarray(im.resize(((im.width+3)//4, (im.height+3)//4),
                                             Image.Resampling.NEAREST)) > 0)
    return refs[0], np.logical_and.reduce(refs[1:])


def regions(labels, valid):
    # Select by annotation coverage only, before viewing either direction's output.
    scored = []
    for y in range(0, labels.shape[0] - SIZE + 1, 256):
        for x in range(0, labels.shape[1] - SIZE + 1, 256):
            s = np.s_[y+64:y+SIZE-64, x+64:x+SIZE-64]
            positives = np.count_nonzero(labels[s] & valid[s])
            negatives = np.count_nonzero(~labels[s] & valid[s])
            if min(positives, negatives):
                scored.append((min(positives, negatives), y, x))
    selected = []
    for _, y, x in sorted(scored, reverse=True):
        if all(max(abs(y-a), abs(x-b)) >= SIZE for a,b in selected):
            selected.append((y, x))
        if len(selected) == 2:
            break
    return selected


def volume(scroll, segment, y, x):
    prefix = segment + ".zarr/1"
    meta = json.loads(fetch(scroll, segment, prefix + "/.zarray").read_text())
    codec = get_codec(meta["compressor"]) if meta["compressor"] else None
    depth = meta["shape"][0]
    assert depth == 33 and meta["chunks"][1:] == [128, 128] and meta["dtype"] == "|u1"
    def get(key):
        raw = fetch(scroll, segment, prefix + "/" + key).read_bytes()
        return np.frombuffer(codec.decode(raw) if codec else raw, np.uint8).reshape(meta["chunks"])[:depth]
    rows = range(2*y//128, 2*(y+SIZE)//128)
    cols = range(2*x//128, 2*(x+SIZE)//128)
    out = np.empty((depth, 2*SIZE, 2*SIZE), np.uint8)
    with ThreadPoolExecutor(max_workers=10) as pool:
        for i, block in enumerate(pool.map(get, [f"0.{r}.{c}" for r in rows for c in cols])):
            r,c = divmod(i,len(cols))
            out[:,r*128:(r+1)*128,c*128:(c+1)*128] = block
    xy = out.reshape(depth,SIZE,2,SIZE,2).mean(axis=(2,4))
    return np.rint(np.concatenate([xy,xy[-1:]]).reshape(17,2,SIZE,SIZE).mean(axis=1)).astype(np.uint8)


if __name__ == "__main__":
    for scroll, segment, suffix in SOURCES:
        labels, valid = masks(scroll, segment, suffix)
        for y, x in regions(labels, valid):
            sample = Path("benchmark/pairs") / f"{scroll}_{y}_{x}"
            sample.mkdir(parents=True, exist_ok=True)
            print(sample, flush=True)
            data = volume(scroll, segment, y, x)
            for direction, planes in [("forward", data), ("reverse", data[::-1])]:
                raw = np.rint(predict(planes) * 255).astype(np.uint8)
                Image.fromarray(raw).save(sample / f"{direction}.tif", compression="tiff_lzw")
            roi = np.s_[y:y+SIZE,x:x+SIZE]
            keep = valid[roi].copy()
            keep[:64] = keep[-64:] = False
            keep[:,:64] = keep[:,-64:] = False
            Image.fromarray(np.where(keep, labels[roi]*255, 128).astype(np.uint8)).save(sample / "reference.png")
