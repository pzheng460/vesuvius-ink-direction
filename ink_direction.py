"""Choose which raw ink-probability TIFF to review first after Villa inference."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import tifffile
import zarr


def contrast(image):
    values = image[image > 0]
    if values.size < 64:
        return 0.0
    median, upper = np.percentile(values, (50, 98))
    return float((upper - median) / 255)


def recommend(forward, reverse):
    if forward.shape != reverse.shape or forward.ndim != 2:
        raise ValueError("Both input maps must have the same two-dimensional shape")
    if forward.dtype != np.uint8 or reverse.dtype != np.uint8:
        raise ValueError("Expected raw uint8 probability maps")
    # Score corresponding tiles. Require agreement over multiple informative tiles.
    deltas = []
    height, width = forward.shape
    def starts(size):
        count = (size + 255) // 256
        return 256 * np.linspace(0, count - 1, min(count, 16), dtype=int)

    for y in starts(height):
        for x in starts(width):
            area = np.s_[y:y+256, x:x+256]
            f, r = forward[area], reverse[area]
            support = (f > 0) & (r > 0)
            if support.sum() < 256:
                continue
            a, b = contrast(f[support]), contrast(r[support])
            if max(a, b) >= 0.12:
                deltas.append(a - b)
    result = "review"
    gap = float(np.median(deltas)) if deltas else 0.0
    agreement = float(np.mean(np.sign(deltas) == np.sign(gap))) if deltas else 0.0
    if len(deltas) >= 3 and abs(gap) >= 0.025 and agreement >= 2/3:
        result = "forward" if gap > 0 else "reverse"
    return dict(direction=result, informative_tiles=len(deltas),
                median_contrast_difference=gap, tile_agreement=agreement)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("forward", type=Path)
    parser.add_argument("reverse", type=Path)
    parser.add_argument("--output", type=Path, help="Create a new copy of the recommended TIFF")
    args = parser.parse_args()
    with ExitStack() as stack:
        maps = []
        for path in (args.forward, args.reverse):
            tif = stack.enter_context(tifffile.TiffFile(path))
            if len(tif.pages) != 1 or tif.pages[0].ndim != 2 or tif.pages[0].dtype != np.uint8:
                parser.error(f"Expected one 8-bit grayscale TIFF plane in {path}")
            store = stack.enter_context(tif.pages[0].aszarr())
            maps.append(zarr.open_array(store, mode="r"))
        result = recommend(*maps)
    direction = result["direction"]
    chosen = {"forward": args.forward, "reverse": args.reverse}.get(direction)
    if chosen and args.output:
        with chosen.open("rb") as source, args.output.open("xb") as output:
            try:
                shutil.copyfileobj(source, output)
            except BaseException:
                args.output.unlink(missing_ok=True)
                raise
    print(json.dumps({**result, "selected_path": str(chosen) if chosen else None}))
    return 0 if chosen else 2


if __name__ == "__main__":
    sys.exit(main())
