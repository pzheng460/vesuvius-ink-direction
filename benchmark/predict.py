"""Generate an ink-probability image using Villa's model on public w035 data."""

import numpy as np
import torch

from vesuvius.ink_detection.config import InkConfig
from vesuvius.ink_detection.models.checkpoint import (
    load_model_state,
    select_inference_weights,
)
from vesuvius.ink_detection.models.input_padding import center_pad_input_depth
from vesuvius.ink_detection.models.model import make_model


@torch.inference_mode()
def predict(volume):
    torch.manual_seed(42)
    checkpoint = torch.load("step-075000.pth", map_location="cpu", weights_only=True)
    config = InkConfig.from_mapping(checkpoint["config"])
    name, weights = select_inference_weights(checkpoint)
    model = make_model(config)
    load_model_state(model, weights)
    device = torch.device("cuda")
    model = model.eval().to(device)

    depth, height, width = config.model.crop_size
    normalization = config.data.normalization
    if normalization.mode != "robust_mad":
        raise ValueError(f"Unexpected checkpoint normalization: {normalization}")
    print(f"Weights: {name}, model patch {(depth, height, width)}", flush=True)
    start = volume.shape[0] // 2 - depth // 2
    volume = volume[start : start + depth]
    y_starts = tile_starts(volume.shape[1], height)
    x_starts = tile_starts(volume.shape[2], width)
    window = np.outer(np.hanning(height), np.hanning(width))
    window = np.maximum(window / window.max(), 0.001).astype(np.float32)
    probability_sum = np.zeros(volume.shape[1:], np.float32)
    weight_sum = np.zeros_like(probability_sum)
    tiles = [(y, x) for y in y_starts for x in x_starts]
    for offset in range(0, len(tiles), 4):
        batch = tiles[offset : offset + 4]
        patches = np.stack([volume[:, y : y + height, x : x + width] for y, x in batch])
        normalized = np.stack([normalize_patch(patch, normalization) for patch in patches])
        inputs = torch.from_numpy(normalized[:, None]).to(device)
        inputs = center_pad_input_depth(inputs, config.model.input_pad_depth_to)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(inputs)["ink"]
        if isinstance(logits, (list, tuple)):
            logits = logits[0]
        probabilities = logits.float().sigmoid().cpu().numpy()[:, 0]
        for (y, x), probability in zip(batch, probabilities, strict=True):
            region = np.s_[y : y + height, x : x + width]
            if volume[:, y : y + height, x : x + width].any():
                probability_sum[region] += probability * window
                weight_sum[region] += window
    return np.divide(probability_sum, weight_sum, out=probability_sum, where=weight_sum > 0)


def normalize_patch(patch, config):
    """Match VC Reader's clipped median/MAD scaling with NumPy."""
    raw = patch.astype(np.float64)
    low, high = np.percentile(raw, [config.percentile_lower, config.percentile_upper])
    clipped = raw.clip(low, high)
    median = np.median(clipped)
    scale = 1.4826 * np.median(np.abs(clipped - median))
    if scale < 1e-6:
        scale = next(value for value in (raw.std(), (high - low) / 2, 1.0) if value >= 1e-6)
    return ((clipped - median) / scale).astype(np.float32)


def tile_starts(size, patch):
    starts = list(range(0, size - patch + 1, patch // 2))
    if starts[-1] != size - patch:
        starts.append(size - patch)
    return starts
