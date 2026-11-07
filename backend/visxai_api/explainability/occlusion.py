"""Occlusion sensitivity: how much does hiding a region of the input lower the score of a class?"""
from typing import Any, Dict

import torch


def occlusion_sensitivity(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    class_idx: int,
    patch: int = 4,
    stride: int = 2,
    fill: float = 0.0,
    batch_size: int = 64,
) -> Dict[str, Any]:
    """Slide a `patch`x`patch` square (set to `fill`) over a [1, C, H, W] input.

    For every position the drop is `p(class) on the original - p(class) with the square hidden`. The per-pixel map is the
    mean drop over all squares covering that pixel. Positive = hiding this region hurts the class; negative = hiding it
    helps. The model's own softmax is used; nothing is learned or fitted.
    """
    _, _, height, width = input_tensor.shape
    rows = list(range(0, max(height - patch, 0) + 1, stride))
    cols = list(range(0, max(width - patch, 0) + 1, stride))
    if rows[-1] + patch < height:
        rows.append(height - patch)
    if cols[-1] + patch < width:
        cols.append(width - patch)
    positions = [(r, c) for r in rows for c in cols]

    with torch.no_grad():
        baseline = float(torch.softmax(model(input_tensor), dim=1)[0, class_idx])
        drops_sum = torch.zeros(height, width)
        counts = torch.zeros(height, width)
        for start in range(0, len(positions), batch_size):
            chunk = positions[start:start + batch_size]
            batch = input_tensor.repeat(len(chunk), 1, 1, 1)
            for i, (r, c) in enumerate(chunk):
                batch[i, :, r:r + patch, c:c + patch] = fill
            probs = torch.softmax(model(batch), dim=1)[:, class_idx].cpu()
            for (r, c), p in zip(chunk, probs):
                drops_sum[r:r + patch, c:c + patch] += baseline - float(p)
                counts[r:r + patch, c:c + patch] += 1

    sensitivity = drops_sum / counts.clamp(min=1)
    return {
        "baseline_probability": baseline,
        "patch": patch,
        "stride": stride,
        "positions": len(positions),
        "map": sensitivity,
    }
