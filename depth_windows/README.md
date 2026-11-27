# Recovering ink across neighboring depth windows

A flattened render places the nominal writing surface on its middle plane. Small local offsets can move a stroke away from the window where Villa detects it most clearly. This tool runs Villa on three windows, one plane apart, and keeps the largest probability at each XY pixel. It preserves the ordinary TIFF format, stores each constituent prediction for inspection and requires no retraining. Give it a local, uint8, 17-plane ZYX Zarr array or group with the array at level 0. It can also use Villa’s own XY mirror averaging in each window.

## Run on your own crop

Use a working BF16-capable CUDA installation of the [pinned Villa ink detector](https://github.com/ScrollPrize/villa/blob/960d76ac7f32557c2ecf323323288d8f23bb71f1/vesuvius/src/vesuvius/ink_detection/inference/infer.py), Zarr 3 with v2 writing support, NumPy and Pillow. Both XY dimensions must be at least 128. Run from this repository's root. Choose a new output directory. The optional `--mirror` flag applies four spatial variants per depth window. The checkpoint and setup used in the examples are documented in the [first sample](../ph0500p2/README.md).

```bash
python depth_windows/predict.py surface.zarr step-075000.pth results --direction reverse
```

Open `results/max-reverse.tif` to inspect the combined map. The `single`, `minus` and `plus` TIFFs show the individual predictions. For a segment with unknown depth direction, use `--direction both` and inspect both sets. The tool copies end planes at the two depth boundaries and processes XY tiles when building the padded input and merging the three output TIFFs. The merger uses tifffile and imagecodecs for tiled LZW TIFFs. The maximum can expose false positives, particularly when a reader uses a fixed cutoff.

## What happened on seven fresh crops?

The primary endpoint was reverse-direction Dice at a fixed threshold (8-bit intensity ≥128). Each reported score averages the crops within each of three specimens, then gives each specimen equal weight. The protocol and crop manifest were public before inference. Seed43 and the mirror control were specified separately. Both checkpoints are public, dated revisions of the same ink detector. [Initial protocol](https://github.com/pzheng460/vesuvius-ink-direction/tree/b588b5647d6ca6fcb48505a158ba143214ec7a61/depth_windows) · [Second-seed protocol](SECOND_SEED.md) · [Mirror control](MIRROR_CONTROL.md)

| Reverse input and inference | Patch evaluations per location | Seed42 Dice | Seed43 Dice | Seed42 AP | Seed43 AP |
|---|---:|---:|---:|---:|---:|
| Published block mean, one window | 1 | 0.683 | 0.675 | 0.819 | 0.815 |
| Centered sampling, one window | 1 | 0.689 | 0.687 | 0.819 | 0.820 |
| Published block mean, three windows | 3 | 0.744 | 0.728 | 0.827 | 0.820 |
| Centered sampling, three windows | 3 | **0.749** | **0.737** | 0.832 | 0.813 |
| Centered sampling, Villa mirror, one window | 4 | 0.714 | 0.705 | 0.862 | 0.839 |
| Centered sampling, Villa mirror, three windows | 12 | **0.758** | **0.734** | 0.865 | 0.845 |

* On the same centered input with no mirrors, three windows improved fixed-threshold Dice on all seven crops for both seeds. Seed42 macro recall rose from 61.0% to 71.7%, while precision fell from 83.1% to 81.7%. Seed43 recall rose from 60.0% to 70.3%, while precision fell from 83.4% to 79.7%. The additional cost is two network evaluations per patch and direction.
* Against the published single-window repair, the three-window centered result improved on five of seven crops with seed42 and all seven with seed43. Using the same three-window fusion on the published repair captured most of the gain. For equal compute the centered input won four of seven comparisons with seed42 and five with seed43. The earlier single-crop improvement from centered sampling alone did not repeat uniformly across specimens.
* Lowering the single-window cutoff from 128 to the previously chosen 119 reached 0.710/0.695 on the block mean, and 0.714/0.712 on the centered input (seed42/43). Three unmirrored centered windows at cutoff 128 scored higher on macro Dice for both. Ranking quality was mixed. Unmirrored three-window AP rose on seed42 and fell on seed43 relative to centered single-window AP. AP uses all distinct 8-bit thresholds and treats ties as a group.
* With official mirrors already enabled, adding two depth windows improved fixed-threshold Dice on all seven crops for both seeds. Comparing the two three-window rows, mirrors increased precision to 87.9% and 84.3% on seed42 and seed43 and decreased recall to 68.5% and 66.9%. This used 12 evaluations per patch instead of 3 and produced a slightly lower Dice on seed43.

![Reverse Dice for the seven crop pairs, shown for both checkpoints](crop-dice.png)

The seven crops cover one surface per specimen and contain 431,603 scored pixels. No crop overlaps the previously evaluated rectangles on the same surface. Labels were used to select areas containing both ink and labeled background. The two seeds share the same images and labels. Annotations measure pixel agreement. Independent reading time, character legibility, and deployment on complete surfaces remain unevaluated.

## Download and check the evidence

Each [crop ZIP](samples) contains both ready-to-run OME-Zarr inputs, the scored reference PNG, original source hashes, and 40 raw TIFFs spanning the two checkpoints and the mirror control. The seven downloads total about 53 MB. Python's standard library is sufficient to download them. CPU scoring also needs NumPy and Pillow. From a repository checkout:

```bash
python depth_windows/download.py examples
python -m pip install numpy Pillow
python depth_windows/score.py examples/seed42 > scored42.json
python depth_windows/score.py examples/seed43 > scored43.json
python depth_windows/mirror_control.py examples/inputs examples/mirror42
python depth_windows/mirror_control.py examples/inputs examples/mirror43
```

Compare those outputs with [seed42](seed42.json), [seed43](seed43.json), [mirror42](mirror42.json) and [mirror43](mirror43.json). The two ordinary results also report forward-direction scores, both cutoffs and per-crop counts. For a single example, unpack any ZIP, then use its `inputs/<specimen>_<y>_<x>/centered.zarr` as the detector input. To rerun the whole experiment on a GPU, use the public checkpoint with the matching SHA-256 below and a new output directory.

```bash
python depth_windows/run_study.py examples/inputs step-075000.pth fresh
python depth_windows/score.py fresh
python depth_windows/mirror_control.py examples/inputs fresh-mirror --checkpoint step-075000.pth
```

| Seed | Public step-075000 weights | SHA-256 |
|---|---|---|
| 42 | [Download](https://huggingface.co/scrollprize/ink_9um/resolve/7109667e2607db1b90c37c8b09cb876ea7fe7bb1/hybrid_3d2d-seed42/step-075000.pth) | `e635558ae6a1a807a7e5ec1e83adfd45bc3c0ac53883ea43f1d4e085d62a9cab` |
| 43 | [Download](https://huggingface.co/scrollprize/ink_9um/resolve/7109667e2607db1b90c37c8b09cb876ea7fe7bb1/hybrid_3d2d-seed43/step-075000.pth) | `2aeaa85a35ef28d7bc7bf3e848c4a6a91385e9132710927fdba41133c4ecb28f` |

## Rebuild from public Level 0 data

`prepare.py` accepts output-grid coordinates and an optional side length (default 384), all multiples of 32. It downloads the required Level 0 chunks and the three v2 label/mask TIFFs, checks the source metadata, and writes the block-mean and centered volumes. See [crops.json](crops.json) for coordinates. To regenerate its first entry:

```bash
python depth_windows/prepare.py 0500p2 2944 1024 fresh-crop
```

The source pixel sizes are 2.215 µm for 500P2, 2.403 µm for 841, and 2.401 µm for 9B. The output XY scale is four times the source spacing. Both methods take a 4 × 4 XY mean. The published depth rule averages groups of four valid planes, with a one-plane last slab. The centered depth rule uses the symmetric weights (1, 2, 2, 2, 1)/8 at source centers 0, 4, …, 64, repeating endpoints as needed. All arms share the same crop, mask, model and overlap-add settings. The unmirrored primary arm preserves precisely the original single-window predictions on the checked seed42 inputs: 28 of 28 TIFF arrays matched Villa on the unpadded Zarr, one for each crop, pooling rule and direction.

The block-mean arrays matched the original published implementation over all 1,008 source CT chunks. One mixed block per crop was also compared across the three v2 volumetric label arrays and the independent TIFF encodings on source plane 32. All 21 checks matched. The script `verify_inputs.py` takes the input root and a local copy of the [pinned upstream pooling script](https://raw.githubusercontent.com/EhimenNathan/vesuvius-ink-generalization/6527244107510ff367f42e8b9dea3a9df8099dff/pyramid-repair/tools/pool_surface.py). [Check records](input_checks.json) · [Upstream depth-pyramid report](https://github.com/ScrollPrize/villa/issues/2107)

The CT, annotations and derived images are credited to the Vesuvius Challenge and contributors under CC BY-NC 4.0. The software in this repository uses the MIT license. [Public source bucket](https://huggingface.co/buckets/scrollprize/datasets/tree/ink) · [Data license](https://creativecommons.org/licenses/by-nc/4.0/) · [Official mirror inference implementation](https://github.com/ScrollPrize/villa/blob/960d76ac7f32557c2ecf323323288d8f23bb71f1/vesuvius/src/vesuvius/ink_detection/inference/infer.py)
