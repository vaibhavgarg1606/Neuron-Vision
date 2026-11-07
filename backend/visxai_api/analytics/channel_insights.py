"""Per-channel activation statistics, active-channel analysis and layer progression.

Definitions (all relative to the layer's own largest absolute activation, `layer_abs_max`, so they do not depend on
the numeric scale of a model):

- **zero fraction**: share of values exactly equal to 0 (meaningful after a ReLU).
- **near-zero fraction**: share of values with |x| <= NEAR_ZERO_REL * layer_abs_max.
- **active channel**: max |x| >= ACTIVE_REL_MAX * layer_abs_max AND at least ACTIVE_MIN_FRACTION of its values are
  not near zero. Everything else is "inactive for this input" (not "dead": another input may activate it).
"""
from typing import Any, Dict, List

import torch

NEAR_ZERO_REL = 0.01
ACTIVE_REL_MAX = 0.10
ACTIVE_MIN_FRACTION = 0.01

THRESHOLDS = {
    "near_zero_rel": NEAR_ZERO_REL,
    "active_rel_max": ACTIVE_REL_MAX,
    "active_min_fraction": ACTIVE_MIN_FRACTION,
}


def _as_channels(tensor: torch.Tensor) -> torch.Tensor:
    """[C, H, W] -> [C, H*W]; a 1-D vector (FC layer) is a single channel [1, N]."""
    flat = tensor.detach().to(torch.float32)
    return flat.reshape(flat.shape[0], -1) if flat.dim() == 3 else flat.reshape(1, -1)


def _reduce(tensor: torch.Tensor) -> Dict[str, torch.Tensor]:
    x = _as_channels(tensor)
    scale = x.abs().max()
    abs_x = x.abs()
    near_zero = (abs_x <= NEAR_ZERO_REL * scale).to(torch.float32).mean(dim=1)
    max_abs = abs_x.max(dim=1).values
    active = (max_abs >= ACTIVE_REL_MAX * scale) & ((1.0 - near_zero) >= ACTIVE_MIN_FRACTION) & (scale > 0)
    return {
        "scale": scale,
        "mean": x.mean(dim=1),
        "std": x.std(dim=1, unbiased=False),
        "min": x.min(dim=1).values,
        "max": x.max(dim=1).values,
        "zero": (x == 0).to(torch.float32).mean(dim=1),
        "near_zero": near_zero,
        "active": active,
    }


def channel_statistics(tensor: torch.Tensor) -> Dict[str, Any]:
    """Statistics for every channel of one layer plus rankings (descending by mean and by max)."""
    r = _reduce(tensor)
    count = int(r["mean"].shape[0])
    channels: List[Dict[str, Any]] = [
        {
            "channel": c,
            "mean": float(r["mean"][c]),
            "std": float(r["std"][c]),
            "min": float(r["min"][c]),
            "max": float(r["max"][c]),
            "zero_fraction": float(r["zero"][c]),
            "near_zero_fraction": float(r["near_zero"][c]),
            "active": bool(r["active"][c]),
        }
        for c in range(count)
    ]
    active_count = int(r["active"].sum())
    return {
        "layer_abs_max": float(r["scale"]),
        "channel_count": count,
        "active_count": active_count,
        "active_fraction": active_count / count if count else 0.0,
        "thresholds": dict(THRESHOLDS),
        "channels": channels,
        "ranking": {
            "by_mean": [int(i) for i in torch.argsort(r["mean"], descending=True)],
            "by_max": [int(i) for i in torch.argsort(r["max"], descending=True)],
        },
    }


def progression_row(tensor: torch.Tensor) -> Dict[str, float]:
    """Layer-level summary used for the layer-by-layer progression."""
    r = _reduce(tensor)
    count = int(r["mean"].shape[0])
    return {
        "channel_count": count,
        "active_count": int(r["active"].sum()),
        "active_fraction": float(r["active"].to(torch.float32).mean()) if count else 0.0,
        "mean": float(r["mean"].mean()),
        "zero_fraction": float(r["zero"].mean()),
        "near_zero_fraction": float(r["near_zero"].mean()),
        "layer_abs_max": float(r["scale"]),
    }
