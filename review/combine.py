"""Average the two checkpoints' raw 8-bit maximum-window TIFFs, tile by tile."""

import argparse
import os
import tempfile
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import tifffile
import zarr
from operating_points import blend


def combine(first, second, out):
    if out.exists():
        raise FileExistsError(out)
    with ExitStack() as stack:
        arrays = []
        for p in (first, second):
            tif = stack.enter_context(tifffile.TiffFile(p))
            if (
                len(tif.pages) != 1
                or tif.pages[0].ndim != 2
                or tif.pages[0].dtype != np.uint8
            ):
                raise ValueError(f"Expected a single uint8 grayscale plane in {p}")
            arrays.append(
                zarr.open_array(stack.enter_context(tif.pages[0].aszarr()), mode="r")
            )
        if arrays[0].shape != arrays[1].shape:
            raise ValueError("Input grids have different shapes")
        h, w = arrays[0].shape

        def tiles():
            for y in range(0, h, 128):
                for x in range(0, w, 128):
                    area = np.s_[y : y + 128, x : x + 128]
                    yield blend(arrays[0][area], arrays[1][area])

        # Link the finished temporary file into place, atomically refusing a concurrent writer.
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            f = Path(tmp) / "mean.tif"
            tifffile.imwrite(
                f,
                tiles(),
                shape=(h, w),
                dtype="u1",
                tile=(128, 128),
                compression="lzw",
                bigtiff=True,
                metadata=None,
            )
            os.link(f, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("first", type=Path)
    p.add_argument("second", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    combine(a.first, a.second, a.output)
