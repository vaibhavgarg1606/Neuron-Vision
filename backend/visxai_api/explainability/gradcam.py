"""Grad-CAM computation and heatmap rendering."""
import base64
import io
import logging
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

logger = logging.getLogger(__name__)


def compute_gradcam(
    model: torch.nn.Module,
    target_layer: torch.nn.Module,
    input_tensor: torch.Tensor,
    class_idx: Optional[int],
) -> Tuple[np.ndarray, int]:
    """Grad-CAM for `target_layer`, normalised to [0, 1] at 224x224.

    Uses `class_idx`, or the top-scoring class when None. Returns `(cam, class_idx)`.
    The caller must hold exclusive use of `model` (a hook is attached to a shared module).
    """
    activations = {}
    gradients = {}

    def forward_hook(module, inp, out):
        # Store activation and register backward hook on it
        activations['value'] = out
        # Register hook on the output tensor to capture gradients
        out.register_hook(lambda grad: gradients.update({'value': grad}))

    handle = target_layer.register_forward_hook(forward_hook)

    try:
        # Ensure model is in eval mode but allows gradients
        model.eval()
        for param in model.parameters():
            param.requires_grad = False  # Don't update model weights

        x = input_tensor
        x.requires_grad_(True)

        output = model(x)

        if class_idx is None:
            score, idx = output.max(1)
            class_idx = int(idx.item())
        else:
            score = output[0, class_idx]

        if 'value' not in activations:
            raise ValueError("Forward hook did not capture activations")

        A = activations['value']  # [1, C, H, W]

        model.zero_grad()
        score.backward(retain_graph=False)

        if 'value' not in gradients:
            raise ValueError(f"Gradient hook failed. Input grad exists: {x.grad is not None}, Activations shape: {A.shape}")

        G = gradients['value']    # [1, C, H, W]

        if G.shape != A.shape:
            logger.warning("Gradient shape %s != Activation shape %s, attempting to match...", G.shape, A.shape)
            if len(G.shape) == len(A.shape):
                if G.shape[2:] != A.shape[2:]:
                    G = F.interpolate(G, size=A.shape[2:], mode='bilinear', align_corners=False)
            else:
                raise ValueError(f"Cannot match gradient shape {G.shape} to activation shape {A.shape}")

        # Global average pooling of gradients, then weighted combination of activations
        alpha = G.mean(dim=(2, 3), keepdim=True)  # [1, C, 1, 1]
        cam = (alpha * A).sum(dim=1, keepdim=True)  # [1, 1, H, W]
        cam = F.relu(cam)

        cam = F.interpolate(cam, size=(224, 224), mode='bilinear', align_corners=False)
        cam = cam.squeeze().detach().cpu().numpy()

        cam_min = cam.min()
        cam_max = cam.max()
        if cam_max - cam_min < 1e-8:
            # If all values are the same, create a uniform heatmap
            cam = np.ones_like(cam) * 0.5
        else:
            cam = (cam - cam_min) / (cam_max - cam_min)

        return cam, class_idx
    finally:
        # Tensor hooks are released when the tensor is garbage collected.
        handle.remove()


def apply_jet_colormap(data: np.ndarray) -> np.ndarray:
    """Jet-like colormap without matplotlib: blue -> cyan -> green -> yellow -> red. Returns uint8 [H, W, 3]."""
    data = np.clip(data, 0, 1)
    h, w = data.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)

    # Blue to cyan (0 -> 0.25)
    mask1 = data < 0.25
    rgb[mask1, 0] = 0
    rgb[mask1, 1] = (data[mask1] * 4 * 255).astype(np.uint8)
    rgb[mask1, 2] = 255

    # Cyan to green (0.25 -> 0.5)
    mask2 = (data >= 0.25) & (data < 0.5)
    rgb[mask2, 0] = 0
    rgb[mask2, 1] = 255
    rgb[mask2, 2] = ((1 - (data[mask2] - 0.25) * 4) * 255).astype(np.uint8)

    # Green to yellow (0.5 -> 0.75)
    mask3 = (data >= 0.5) & (data < 0.75)
    rgb[mask3, 0] = ((data[mask3] - 0.5) * 4 * 255).astype(np.uint8)
    rgb[mask3, 1] = 255
    rgb[mask3, 2] = 0

    # Yellow to red (0.75 -> 1.0)
    mask4 = data >= 0.75
    rgb[mask4, 0] = 255
    rgb[mask4, 1] = ((1 - (data[mask4] - 0.75) * 4) * 255).astype(np.uint8)
    rgb[mask4, 2] = 0

    return rgb


def heatmap_data_url(cam: np.ndarray) -> str:
    """Normalised CAM -> jet-coloured PNG data URL."""
    heatmap_img = Image.fromarray(apply_jet_colormap(cam), 'RGB')
    buffer = io.BytesIO()
    heatmap_img.save(buffer, format='PNG')
    return f"data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode()}"
