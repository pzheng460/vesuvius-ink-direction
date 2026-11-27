# Ink inference on Vesuvius surface renders

Run the official Villa ink model on three adjacent depth windows, inspect the output for each direction, and reproduce comparisons on public scroll labels. The repository also includes ready-to-run OME-Zarr examples and a tool for choosing which depth direction to inspect first.

## False positives and blinded stroke tracing

Ten additional regions include sparse writing and three zero-ink-label controls. The seed43 review filter removed 3,065 false positives at a cost of 40 true positives. The same rule failed its retention target on seed42. Download the score maps, compare the two-seed and official mirror alternatives, or give independent readers the complementary offline stroke-tracing forms. [Results, examples and reader forms](review/README.md)

## Three-window inference on new labeled regions

A runnable Villa wrapper now predicts ink at three neighboring depth windows and preserves each raw TIFF for inspection. On seven previously untested regions across PHerc. 500P2, 841 and 9B, it improved reverse Dice at the fixed threshold on every crop for both published checkpoints relative to the same centered input with one window. More ink was detected, with more false positives. See the equal-compute comparison, official mirror control, per-crop results, and downloadable examples. [Run three-window inference and reproduce the results](depth_windows/README.md)

## Full-depth PHerc. 500P2 sample

The earlier 0500P2 benchmark below used a Level 1 surface render with shortened depth. We rebuilt one crop from all 65 Level 0 planes and packaged the inference-ready OME-Zarr, registered v2 labels, before/after TIFFs, and scoring script. On this crop, the official Villa CLI's reverse Dice increased from 0.666 to 0.722 on the same mask. The previously published Level 0 repair scored 0.712 on the same crop. The historical table below preserves the original inputs and scores. [Download and reproduce the full-depth example](ph0500p2/README.md) · [Upstream depth-pyramid report](https://github.com/ScrollPrize/villa/issues/2107)

## Try a real example

Given Villa's forward and reverse probability TIFFs for one surface, `ink_direction.py` recommends which image to read first. When the signal is weak or spatially inconsistent, it asks for human review. Use this after running Villa with `--direction both`. Both inference passes still run. [Official ink detection tutorial](https://scrollprize.org/open_problems/ink_detection)

With Python 3.12 in a virtual environment, install the dependencies and run the command from the repository root.

```bash
python -m pip install -r requirements.txt
python ink_direction.py benchmark/pairs/0500p2_4864_1024/forward.tif benchmark/pairs/0500p2_4864_1024/reverse.tif
```

For Villa's single-segment command, a requested output of `ink.tif` produces `ink.tif` and `ink_reverse.tif`. Supply these raw 8-bit grayscale probability maps before any visualization stretch. Both maps must refer to the same registered surface, crop and model. Use `--output first-read.tif` to copy the recommendation in the original TIFF format. The destination must be new. Exit code 0 means a recommendation was issued. Exit code 2 with a JSON direction of `review` means inspect both images. Invalid input also returns an error, so automation should check the JSON.

## How the recommendation works

The tool reads corresponding 256×256 tiles on a uniform grid, up to 16 tiles per axis. Within common nonzero support it measures the distance between the median and the 98th percentile of each probability map. It keeps tiles with at least 256 shared pixels and at least 0.12 contrast on one side. It recommends a side when at least three tiles are informative, the median signed contrast gap reaches 0.025, and at least two-thirds of tiles agree. The comparison uses unannotated prediction maps. The decision rule and thresholds were fixed before scoring the four evaluation crops.

A surface artifact can have high contrast. On weakly inked areas, even the better direction can produce a poor prediction. A recommendation selects an image to inspect and provides no evidence that a particular character is legible.

## Evaluation

We used the ScrollPrize seed42 step-075000 ink model to produce paired outputs on four labeled 512×512 crops, two per specimen. Within each specimen we selected spatially disjoint grid locations with high annotated foreground and background coverage before inspecting model results. The selector saw the probability TIFFs only. We evaluated the two maps at the same threshold (uint8 ≥128) inside the reference mask after removing 64 pixels of border. [Model and training materials](https://huggingface.co/scrollprize/ink_9um) · [Source data](https://huggingface.co/buckets/scrollprize/datasets/tree/ink)

| Specimen and crop origin (Y, X) | Recommendation | Forward Dice | Reverse Dice |
|---|---|---:|---:|
| 0500P2 (4864, 1024) | Reverse | 0.000 | 0.668 |
| 0500P2 (4864, 1536) | Reverse | 0.0003 | 0.739 |
| MAN5 (1792, 3072) | Review both | 0.023 | 0.263 |
| MAN5 (3072, 2816) | Reverse | 0.010 | 0.042 |

The tool made three recommendations on four crops. All three picked the higher-Dice map. Always choosing reverse would also have picked the higher-Dice map on all four. The three recommendations represent opportunities to prioritize one view. Actual time saved and expert reading accuracy have yet to be measured. These crops are enriched for annotated writing and cover two specimens.

As a separate sanity control, we ran a native 9.362 µm render of PHerc. 0139 w035. The tool selected **forward**, with Dice 0.968 versus 0.156 for reverse. The model was trained on w035, so this control is reported separately from the four evaluation crops.

### Reproduce the comparison

```bash
python -m pip install Pillow
python benchmark/score.py
```

Each crop includes the two raw TIFFs and a reference PNG. White marks ink, black marks annotated background and gray marks excluded pixels. The full outputs are in [results.json](benchmark/results.json). Optional regeneration instructions are in [benchmark/README.md](benchmark/README.md).

The MIT license applies to the code. The source CT data and derived benchmark imagery retain the Vesuvius Challenge attribution and noncommercial terms. [Data license](https://creativecommons.org/licenses/by-nc/4.0/)
