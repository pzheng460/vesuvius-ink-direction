# Reducing false detections and measuring stroke visibility

This release adds two CPU tools for existing Villa probability TIFFs and a blinded, timed reader exercise. We tested on ten previously unused regions of PHerc. 500P2, 841 and 9B. Each region has a 384 × 384 input and a central 256 × 256 scoring field intersected with its v2 validation and supervision masks. We included sparse areas and three regions with zero annotated ink. The cutoffs and test locations were public before test inference. [Locked protocol, coordinates and cutoffs](https://github.com/pzheng460/vesuvius-ink-direction/tree/bff0b4641f0b105e2f5ec6160a17f2eeed84fdf7/review)

## Use the probability maps

* **One checkpoint.** The support filter flags a maximum-window detection if it has no two-window agreement within 12 pixels. With the seed43 maps it removed 3,065 false positives and lost 40 true positives. With seed42 it lost 3,397 true positives and failed the retention criterion. Use the three-state image to review flagged pixels. Background is 0, flagged detections are 128 and retained detections are 255. Use equality to 255 for the reported binary mask. The filter requires three registered uint8 TIFFs in minus, central and plus order, and sufficient RAM to hold the maps and masks.
* **Two checkpoints.** `combine.py` averages the two three-window maxima, rounding half up in uint8. Use the same crop, depth direction, pooling and XY grid for both. The fixed probability cutoff from the development set is 129. The resulting probability TIFF preserves the grayscale ranking for downstream readers. The combination needs three neural-network evaluations per checkpoint, six per patch in total. The merger reads and writes tiled TIFFs.
* **Official single-window mirror.** Villa’s existing `--tta-mirror` on the centered input costs four patch evaluations. On these ten areas, the development-calibrated seed42 cutoff of 108 produced the fewest false positives in the overall table. Its total true-positive count was 95.7% of the seed42 three-window baseline. [Official implementation](https://github.com/ScrollPrize/villa/blob/960d76ac7f32557c2ecf323323288d8f23bb71f1/vesuvius/src/vesuvius/ink_detection/inference/infer.py)

From a repository checkout, with NumPy, SciPy, Pillow, tifffile, imagecodecs and Zarr 3 installed, use the outputs of the [three-window inference command](../depth_windows/README.md).

```bash
python review/support.py seed43/minus-reverse.tif seed43/single-reverse.tif seed43/plus-reverse.tif review-states.tif
python review/combine.py seed42/max-reverse.tif seed43/max-reverse.tif mean.tif
```

## What happened on the ten new regions?

Counts are pooled over 72,183 annotated ink pixels and 366,419 annotated background pixels. Blank-control FP counts come from the three zero-ink-label regions alone. These regions and this aggregation differ from the earlier seven-crop experiment. [Per-region, per-specimen and stratum results](results.json)

| Reverse prediction | Patch evaluations | True positives | False positives | Blank-control FP | Dice |
|---|---:|---:|---:|---:|---:|
| Seed42 maximum, cutoff 128 | 3 | 28,891 | 55,169 | 9,978 | 0.370 |
| Seed42 maximum, cutoff 130 | 3 | 28,240 | 53,269 | 9,501 | 0.368 |
| Seed42 support filter | 3 | 25,494 | 49,791 | 7,918 | 0.346 |
| Seed43 maximum, cutoff 128 | 3 | 32,533 | 52,810 | 12,880 | 0.413 |
| Seed43 maximum, cutoff 130 | 3 | 31,860 | 50,637 | 12,072 | 0.412 |
| Seed43 support filter | 3 | **32,493** | **49,745** | 11,187 | **0.421** |
| Two-seed average, cutoff 129 | 6 | 28,371 | 43,075 | **2,980** | 0.395 |
| Seed42 official mirror, cutoff 108 | 4 | 27,646 | **38,107** | 3,075 | 0.401 |

The primary support-filter test required fewer false positives than the raised scalar cutoff and at least 98% of the ordinary maximum’s true positives on each seed. Only seed43 passed. Its 40 lost true positives all came from one PHerc. 841 region. The 3,397 missed by the seed42 filter also came from that region. We have kept the original pipeline’s default unchanged.

Across the ten regions, averaging both seeds gave 21.9% fewer false positives than the seed42 maximum. The drop on the blank controls was 70.1% in aggregate. Individually, false positives fell on the 500P2 and 9B blank controls and rose on the 841 blank control. The average yielded 98.2% of the baseline true-positive **count**. It shared 25,655 true-positive locations with the baseline, lost 3,236, and gained 2,716. It also produced 10,194 fewer false positives and 131 more true positives than raising seed42's cutoff to 130. The single seed43 maximum still detected more labeled ink and had a higher overall Dice than the two-seed average.

The rank-based check gave pooled average precision of 0.321 for the seed42 maximum, 0.373 for the two-seed mean, and 0.395 for seed42 single-window mirror. At a retrospectively matched true-positive count, a global cutoff on the seed42 maximum yielded at least 54,206 false positives for the two-seed comparison (43,075 using the mean). This diagnostic uses test labels. Only the development cutoffs were used for the reported operating points. None of the three-window or two-seed approaches detected the 375 labeled ink pixels on the new sparse 9B region. The single-window mirror detected 39. These findings apply to these three surfaces and to pixel labels.

## Independent reader exercise

Assign one reader [form A (ZIP)](downloads/reader-A.zip) and a different reader [form B (ZIP)](downloads/reader-B.zip). Give each reader only their assigned ZIP. Each reader extracts and opens `stroke-review.html` in a modern desktop or touch browser. The file is self-contained and offers English and Chinese. The reader traces visible stroke centers or marks a region as containing no confident stroke. Finish all ten regions in the same tab and save the JSON at the end. The exercise has no server, sign-in or automatic upload. Responses contain an anonymous session ID, active viewing time, pauses and stroke coordinates. Share a response file with the coordinator to have it scored.

Both readers get the same ten regions in the same randomized order. Each sees five single-window and five three-window seed42 predictions, always using the raw grayscale mapping. Their assignments are reversed on each region. Names of methods, reference masks and the scoring key are absent from the reader interface. Avoid inspecting the key or results in advance. The trial examines the original single-window versus three-window comparison. It leaves the seed-averaging and support-filter comparisons to the pixel benchmark.

After receiving two genuine exports, the coordinator can run:

```bash
python review/score_readers.py evidence reader-a-response.json reader-b-response.json
```

The output gives active seconds, labeled ink and labeled background touched by the traces, traced ink pixels per minute, and explicit no-stroke decisions. Pixels outside supervision are reported separately. Time stops when the reader pauses or the window loses focus. Traces are centerlines with a 3-pixel scoring width. These endpoints measure stroke visibility on small images. More pairs would be needed to assess reader-to-reader variation. No human reader outcomes accompany this release.

## Reproduce

1. Download [the CPU evidence ZIP](downloads/evidence.zip) and unzip it into a new directory named `evidence`. It includes 90 prediction TIFFs, the reference masks, and upstream hashes. Run `python review/evaluate.py evidence > fresh.json` and compare with [results.json](results.json). ZIP SHA-256 values are listed in [downloads.json](downloads.json).
2. For GPU reproduction, also unzip the [500P2 inputs](downloads/inputs-0500p2.zip), [841 inputs](downloads/inputs-841.zip) and [9B inputs](downloads/inputs-0009b.zip) into a **new** working directory. They provide the ten centered level-0 reconstructions. Using the pinned [Villa environment and model checksums](../depth_windows/README.md), run `python review/run_regions.py seed42 work --checkpoint /path/to/seed42.pth`, then repeat with `seed43` and its checkpoint. Run `python review/run_regions.py mirror42 work --checkpoint /path/to/seed42.pth` for the official control. Copy the reference PNG and sources.json for each region from the CPU evidence directory to its corresponding input directory to score regenerated predictions. Alternatively `python review/run_regions.py inputs new-work` reconstructs the inputs and labels from upstream before running inference.
3. To repeat calibration, download the previous seven development examples as described in [the earlier benchmark](../depth_windows/README.md). Run `python review/calibrate.py examples` and `python review/operating_points.py examples`. To regenerate the reader forms from the CPU evidence, run `python review/make_forms.py evidence forms`.
4. `python review/verify_sources.py evidence` checks all 1,470 recorded source file hashes across the regions, including repeated masks. It independently reads one source block in all three volumetric v2 label layers per region at depth 32 and compares each with the corresponding label TIFF. All 30 comparisons matched. [Validation records](source_checks.json)

Data, labels and derived imagery are credited to the Vesuvius Challenge and contributors under CC BY-NC 4.0. Changes include cropping, resampling, probability inference and aggregation. Repository code uses MIT. [Source data](https://huggingface.co/buckets/scrollprize/datasets/tree/ink) · [Data license](https://creativecommons.org/licenses/by-nc/4.0/) · [Published depth-pyramid repair](https://github.com/ScrollPrize/villa/issues/2107)
