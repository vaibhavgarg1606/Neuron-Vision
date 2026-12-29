"""Construction of torch models and loading of their weights/labels."""
import json
import logging
import os
from typing import List

import torch

from ..ml_models import SmallMNISTCNN
from .config import imagenet_labels_path, mnist_weights_path

logger = logging.getLogger(__name__)


def load_mnist_model(device: torch.device) -> SmallMNISTCNN:
    """Build SmallMNISTCNN and load trained weights when present (otherwise random weights, as before)."""
    model = SmallMNISTCNN().to(device)
    model_path = mnist_weights_path()
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
    else:
        logger.warning("MNIST model not found at %s. Please run 'python manage.py train_mnist'.", model_path)
    return model


def load_pretrained_imagenet_model(architecture: str, device: torch.device) -> torch.nn.Module:
    """Build a pretrained torchvision classifier (downloads weights on first use)."""
    import torchvision.models as models
    # `pretrained=True` is deprecated but kept: it selects the same weights and keeps behaviour unchanged.
    if architecture == 'vgg16':
        model = models.vgg16(pretrained=True)
    elif architecture == 'resnet50':
        model = models.resnet50(pretrained=True)
    else:
        raise ValueError(f"Unsupported architecture: {architecture}")
    model.to(device)
    model.eval()
    return model


def build_untrained_model(architecture: str) -> torch.nn.Module:
    """Weightless torchvision model on the meta device: real module structure, no memory, no download."""
    import torchvision.models as models
    builders = {'vgg16': models.vgg16, 'resnet50': models.resnet50}
    with torch.device('meta'):
        return builders[architecture](weights=None)


def load_imagenet_labels() -> List[str]:
    """First synonym of each of the 1000 ImageNet classes; falls back to `class_<i>` on failure."""
    try:
        with open(imagenet_labels_path(), 'r') as f:
            class_dict = json.load(f)
            return [class_dict[str(i)][0] for i in range(1000)]
    except Exception as e:
        logger.warning("Could not load ImageNet labels: %s", e)
        return [f"class_{i}" for i in range(1000)]
