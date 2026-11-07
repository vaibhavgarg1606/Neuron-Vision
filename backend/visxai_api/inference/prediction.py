from typing import Dict, List, Sequence

import torch


def run_inference(model: torch.nn.Module, input_tensor: torch.Tensor) -> torch.Tensor:
    """Gradient-free forward pass returning raw logits."""
    with torch.no_grad():
        return model(input_tensor)


def class_probabilities(logits: torch.Tensor) -> List[float]:
    """Softmax over a single-sample [1, N] logits tensor."""
    return torch.softmax(logits, dim=1).squeeze().tolist()


def top_k_predictions(logits: torch.Tensor, labels: Sequence[str], k: int = 5, include_index: bool = False) -> List[Dict[str, object]]:
    """Top-k `{label, score}` entries for a single-sample [1, N] logits tensor."""
    probabilities = torch.nn.functional.softmax(logits[0], dim=0)
    top_prob, top_idx = torch.topk(probabilities, k)
    entries = [
        {'label': labels[top_idx[i].item()], 'score': float(top_prob[i].item())}
        for i in range(k)
    ]
    if include_index:  # analysis API only; the legacy predict response must keep its exact shape
        for i, entry in enumerate(entries):
            entry['class_idx'] = int(top_idx[i].item())
    return entries
