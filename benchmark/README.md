# Regenerating the paired TIFFs

For the CPU-only comparison, use the bundled maps and `benchmark/score.py`. For GPU regeneration use Villa commit `659e2fadb836d44063ed831d85517154ec852f11` and the official ink_9um checkpoint at revision `7109667e2607db1b90c37c8b09cb876ea7fe7bb1`. Download `hybrid_3d2d-seed42/step-075000.pth` into the root of this project as `step-075000.pth`. Its SHA-256 is `e635558ae6a1a807a7e5ec1e83adfd45bc3c0ac53883ea43f1d4e085d62a9cab`. [Villa source](https://github.com/ScrollPrize/villa/tree/659e2fadb836d44063ed831d85517154ec852f11) · [Checkpoint](https://huggingface.co/scrollprize/ink_9um/tree/7109667e2607db1b90c37c8b09cb876ea7fe7bb1/hybrid_3d2d-seed42)

Use a CUDA GPU supporting BF16 with Villa's model dependencies, Numcodecs, NumPy and Pillow installed. Put the pinned checkout's `vesuvius/src` on PYTHONPATH. Run from the root of this project.

```bash
python benchmark/generate.py
python benchmark/score.py
```

The generator reads public surface volumes for `ink/0500p2/-1` and `ink/man5/MAN5_outer_3`. It resamples XY by averaging 2×2 tiles from pyramid level 1, then averages adjacent depth planes with edge replication to produce 17 input layers. The 0500P2 labels use its v2 ink, supervision and validation files. MAN5 uses its published ink and supervision files. The crop selector maximizes the smaller of the labeled foreground and background counts on a 256-pixel grid, and picks two non-overlapping areas per specimen. Outputs are produced with Villa model construction and weights, local patch normalization and 50% Hann blending on the crop. The CPU review command also accepts single-plane LZW TIFFs from Villa's official two-direction CLI.

Data and derived images are credited to the Vesuvius Challenge and contributors, under CC BY-NC 4.0. [Source dataset](https://huggingface.co/buckets/scrollprize/datasets/tree/ink) · [Data license](https://creativecommons.org/licenses/by-nc/4.0/)

The separate native w035 control can be regenerated with `python benchmark/native_control.py`. It uses layers 6–22 from the official 28-plane render, at (Y=2304, X=2048), and the center plane of the official 3D ink and supervision masks. The model training list includes w035. [Native 9 µm labels](https://huggingface.co/buckets/scrollprize/datasets/tree/ink_9um/labels/native9-scrollprizeorg-21slices/w035)
