from typing import Dict

import torch


def compute_activation_stats(tensor: torch.Tensor) -> Dict[str, float]:
    """Summary statistics over every value of an activation tensor (any shape).

    `sparsity` is the fraction of exactly-zero values; it is only meaningful for post-ReLU activations
    (which is what VGG16 conv/FC captures contain, see MODEL_LIFECYCLE.md).
    """
    values = tensor.detach().to(torch.float32)
    return {
        "mean": float(values.mean()),
        "std": float(values.std(unbiased=False)),
        "min": float(values.min()),
        "max": float(values.max()),
        "sparsity": float((values == 0).to(torch.float32).mean()),
    }


def compute_channel_stats(channel: torch.Tensor) -> Dict[str, float]:
    """min/max/mean of one channel (cheap; computed on demand per request)."""
    values = channel.detach().to(torch.float32)
    return {
        "min": float(values.min()),
        "max": float(values.max()),
        "mean": float(values.mean()),
    }
