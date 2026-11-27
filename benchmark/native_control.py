"""Native-render sanity control on w035, a model-training segment."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
import time

import numpy as np
from numcodecs import Blosc
from PIL import Image
from predict import predict

SOURCE = ("https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0139/segments/"
          "20260317000000-w035_2026031718/surface-volumes/9.362um-1.2m-113keV-volume-20250728140407.zarr/0")
LABELS = ("https://huggingface.co/buckets/scrollprize/datasets/resolve/"
          "ink_9um/labels/native9-scrollprizeorg-21slices/w035")


def chunk(key):
    r, c = key
    def read(url):
        for attempt in range(4):
            try:
                with urlopen(url, timeout=30) as res:
                    return res.read()
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
    data = np.frombuffer(read(f"{SOURCE}/0/{r}/{c}"), np.uint8).reshape(28,128,128)
    masks = []
    for kind in ("inklabels", "supervision_mask"):
        body = read(f"{LABELS}/w035_{kind}.zarr/0/0.{r}.{c}")
        masks.append(np.frombuffer(Blosc().decode(body),np.uint8).reshape(28,128,128)[14] > 0)
    return data, *masks


if __name__ == "__main__":
    keys = [(r,c) for r in range(18,24) for c in range(16,22)]
    data = np.empty((28,768,768),np.uint8)
    ref = np.empty((768,768),np.uint8)
    with ThreadPoolExecutor(12) as pool:
        for (r,c),(volume,label,mask) in zip(keys,pool.map(chunk,keys),strict=True):
            area = np.s_[(r-18)*128:(r-17)*128,(c-16)*128:(c-15)*128]
            data[(slice(None), *area)] = volume
            ref[area] = np.where(mask,label*255,128)
    ref[:64] = ref[-64:] = 128
    ref[:,:64] = ref[:,-64:] = 128
    folder = Path("benchmark/pairs/control-w035_2304_2048")
    folder.mkdir(parents=True,exist_ok=True)
    planes = data[6:23]
    for direction, src in (("forward",planes),("reverse",planes[::-1])):
        Image.fromarray(np.rint(predict(src)*255).astype(np.uint8)).save(folder/(direction+".tif"),compression="tiff_lzw")
    Image.fromarray(ref).save(folder/"reference.png")
