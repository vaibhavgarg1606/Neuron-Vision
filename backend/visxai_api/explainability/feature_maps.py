"""Rendering of activation tensors as PNG data URLs.

The two renderers intentionally differ (normalisation epsilon, resizing, 1-D handling): each reproduces
the exact pixels its model's responses have always contained.
"""
import base64
import io

import numpy as np
import torch
from PIL import Image


def _png_data_url(img: Image.Image) -> str:
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode('utf-8')


def feature_map_thumbnail_data_url(tensor: torch.Tensor, size: int = 64) -> str:
    """2-D CPU tensor -> min-max normalised grayscale PNG, nearest-neighbour resized to size x size."""
    tensor = tensor - tensor.min()
    tensor = tensor / (tensor.max() + 1e-5)
    tensor = (tensor * 255).byte()

    img = Image.fromarray(tensor.numpy(), mode='L')
    img = img.resize((size, size), Image.NEAREST)
    return _png_data_url(img)


def feature_map_png_bytes(tensor: torch.Tensor) -> bytes:
    """2-D map (or 1-D vector, padded to a square) -> min-max normalised grayscale PNG bytes at native size."""
    array = tensor.cpu().numpy()

    if len(array.shape) == 1:
        size = int(np.ceil(np.sqrt(array.shape[0])))
        padded = np.zeros(size * size)
        padded[:array.shape[0]] = array
        array = padded.reshape(size, size)

    array = (array - array.min()) / (array.max() - array.min() + 1e-8)
    array = (array * 255).astype(np.uint8)

    img = Image.fromarray(array, mode='L')
    buffer = io.BytesIO()
    img.save(buffer, format='PNG')
    return buffer.getvalue()


def feature_map_data_url(tensor: torch.Tensor) -> str:
    """Same image as `feature_map_png_bytes`, as a Base64 data URL (legacy JSON responses)."""
    img_str = base64.b64encode(feature_map_png_bytes(tensor)).decode()
    return f"data:image/png;base64,{img_str}"
