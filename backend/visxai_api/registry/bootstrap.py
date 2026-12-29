from django.conf import settings

from ..adapters.mnist import MNISTAdapter
from ..adapters.mock_cnn import MockCNNAdapter
from ..adapters.placeholder import PlaceholderAdapter
from .registry import ModelRegistry

PLACEHOLDER_MODELS = [
    "patchflow", "latentmorph", "attentiocore", "chronocoil",
    "transflow", "hypersector", "fractallogic", "simplefit",
    "graphweaver", "gridwalker",
]


def register_default_models(registry: ModelRegistry) -> None:
    """Register every model the API serves. Adapters are cheap to construct; weights load on first use."""
    registry.register("mnist", MNISTAdapter())
    if settings.DEPLOYMENT_MODE == "lite":
        return

    from ..adapters.imagenet import ImageNetAdapter
    registry.register("voxelstack", MockCNNAdapter("vgg16"))
    registry.register("vgg16", ImageNetAdapter("vgg16"))
    registry.register("resnet50", ImageNetAdapter("resnet50"))

    for name in PLACEHOLDER_MODELS:
        registry.register(name, PlaceholderAdapter(name))
