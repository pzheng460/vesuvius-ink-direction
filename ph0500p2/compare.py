"""Score matched predictions on the Level 0 crop, keeping the reference fixed."""

import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import zarr

from score import counts

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "benchmark"))
from generate import volume
from predict import predict


def main():
    data = HERE / "data"
    reference = np.asarray(Image.open(data / "reference.png"))
    old = volume("0500p2", "-1", 4864, 1024)
    corrected = zarr.open_group(str(data / "surface.zarr"), mode="r")["0"][:]
    archive = HERE.parent / "benchmark/pairs/0500p2_4864_1024"
    legacy_ref = np.asarray(Image.open(archive / "reference.png"))
    result = {
        "mask_difference_pixels": int((reference != legacy_ref).sum()),
        "scored_pixels": int((reference != 128).sum()),
        "threshold_uint8": 128,
        "arms": {},
    }
    for name, stack in (("original", old), ("level0", corrected)):
        for direction, planes in (("forward", stack), ("reverse", stack[::-1])):
            pred = np.rint(predict(planes) * 255).astype(np.uint8)
            if name == "original":
                np.testing.assert_array_equal(
                    pred, np.asarray(Image.open(archive / (direction + ".tif")))
                )
            Image.fromarray(pred).save(
                data / (name + "-" + direction + ".tif"), compression="tiff_lzw"
            )
            result["arms"][name + "-" + direction] = counts(pred, reference)
    (data / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
