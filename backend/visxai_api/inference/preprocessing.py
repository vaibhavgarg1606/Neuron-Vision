import base64
import io
from typing import TYPE_CHECKING, Sequence

import numpy as np
import torch
from PIL import Image

if TYPE_CHECKING:
    import torchvision.transforms as transforms


def build_imagenet_transform() -> 'transforms.Compose':
    import torchvision.transforms as transforms
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def strip_data_url_prefix(image_data: str) -> str:
    """`data:image/png;base64,XXXX` -> `XXXX` (unchanged when there is no prefix)."""
    if ',' in image_data:
        image_data = image_data.split(',')[1]
    return image_data


def decode_base64_image(base64_data: str) -> Image.Image:
    """Decode raw base64 image bytes into an RGB image."""
    image_bytes = base64.b64decode(base64_data)
    return Image.open(io.BytesIO(image_bytes)).convert('RGB')


def decode_image_payload(image_data: str) -> Image.Image:
    """Decode a base64 string (optionally a data URL) into an RGB image."""
    return decode_base64_image(strip_data_url_prefix(image_data))


def image_to_imagenet_tensor(image: Image.Image, transform: 'transforms.Compose', device: torch.device) -> torch.Tensor:
    """Returns a [1, 3, 224, 224] tensor."""
    return transform(image).unsqueeze(0).to(device)


def mnist_pixels_to_tensor(pixels: Sequence[float], device: torch.device) -> torch.Tensor:
    """784 values in [0, 1] -> [1, 1, 28, 28] tensor normalised to [-1, 1]."""
    arr = np.array(pixels, dtype=np.float32).reshape(28, 28)
    arr = (arr - 0.5) / 0.5
    return torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(device)
