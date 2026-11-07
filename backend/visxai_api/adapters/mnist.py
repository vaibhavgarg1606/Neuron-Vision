from typing import Any, Dict, List, Optional

import numpy as np
import torch

from ..analytics import insight_kinds as kinds
from ..explainability.architecture import describe_architecture, group_by_pool
from ..explainability.feature_maps import feature_map_thumbnail_data_url
from ..explainability.occlusion import occlusion_sensitivity
from ..explainability.layers import LayerInfo
from ..infrastructure.model_loading import load_mnist_model
from ..ml_models import SmallMNISTCNN
from ..inference.prediction import class_probabilities
from ..inference.preprocessing import mnist_pixels_to_tensor
from .base import AnalysisResult, InvalidAnalysisInput
from .torch_base import TorchAdapter

# Public layer ids (response keys, consumed by the frontend) -> internal layer ids.
_RESPONSE_LAYER_KEYS = {"0": "conv1", "1": "pool1", "2": "conv2", "3": "pool2"}

_LAYERS = [
    LayerInfo("conv1", "block1.0"),  # pre-ReLU conv output
    LayerInfo("pool1", "pool1"),
    LayerInfo("conv2", "block2.0"),  # pre-ReLU conv output
    LayerInfo("pool2", "pool2"),
]


# Analysis layers capture what the next layer receives: conv outputs after their ReLU.
_ANALYSIS_LAYERS = [
    LayerInfo("conv1", "block1.1", kind="conv", display_name="Conv1"),
    LayerInfo("pool1", "pool1", kind="pool", display_name="Pool1"),
    LayerInfo("conv2", "block2.1", kind="conv", display_name="Conv2"),
    LayerInfo("pool2", "pool2", kind="pool", display_name="Pool2"),
]


class MNISTAdapter(TorchAdapter):
    """MNIST digit classification with SmallMNISTCNN."""

    supports_training = True
    supports_analysis = True
    analysis_input = "pixels"
    supported_insights = frozenset({kinds.ACTIVATIONS, kinds.PROGRESSION, kinds.OCCLUSION})

    def __init__(self) -> None:
        super().__init__()
        self._architecture: Optional[Dict[str, Any]] = None

    def _build_model(self) -> torch.nn.Module:
        return load_mnist_model(self.device)

    def get_layer_metadata(self) -> List[LayerInfo]:
        return list(_LAYERS)

    def get_analysis_layers(self) -> List[LayerInfo]:
        return list(_ANALYSIS_LAYERS)

    def describe_architecture(self) -> Dict[str, Any]:
        if self._architecture is None:
            with torch.device('meta'):
                model = SmallMNISTCNN()
            self._architecture = describe_architecture(
                model, 'mnist', (1, 28, 28), _ANALYSIS_LAYERS, group_by_pool('Stage')
            )
        return self._architecture

    def analyze(self, payload: Any) -> AnalysisResult:
        """payload: 784 numbers in [0, 1] (row-major 28x28)."""
        try:
            values = np.asarray(payload, dtype=np.float32)
        except (TypeError, ValueError):
            raise InvalidAnalysisInput("'pixels' must be a list of numbers.")
        if values.shape != (784,) or not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
            raise InvalidAnalysisInput("'pixels' must contain 784 numbers between 0 and 1.")

        tensor = self.preprocess(values)
        logits, activations = self.get_activations(tensor, to_cpu=True, layers=_ANALYSIS_LAYERS)
        probs = class_probabilities(logits)
        ranked = sorted(range(10), key=lambda i: probs[i], reverse=True)
        probabilities = [{"label": str(i), "score": probs[i], "class_idx": i} for i in ranked]
        return AnalysisResult(
            prediction={"top_class": str(ranked[0]), "confidence": probs[ranked[0]], "probabilities": probabilities},
            activations={k: v[0].detach() for k, v in activations.items()},
            input_tensor=tensor.detach().cpu(),
        )

    def compute_occlusion(self, input_tensor: torch.Tensor, class_idx: int) -> Dict[str, Any]:
        with self._lock:
            model = self.model
            model.eval()
            # Background in normalised input space is -1 (black), matching `mnist_pixels_to_tensor`.
            return occlusion_sensitivity(model, input_tensor.to(self.device), class_idx, patch=4, stride=2, fill=-1.0)

    def preprocess(self, raw_input: Any) -> torch.Tensor:
        """`raw_input`: 784 floats in [0, 1] (or a 28x28 array)."""
        return mnist_pixels_to_tensor(raw_input, self.device)

    def predict(self, data: Any) -> Dict[str, Any]:
        """data['pixels']: list of 784 floats (0-1) or 2D array."""
        pixels = data.get('pixels')
        if not pixels:
            return {"error": "No pixels provided"}

        try:
            tensor = self.preprocess(pixels)
        except Exception as e:
            return {"error": f"Invalid pixel data: {str(e)}"}

        logits, activations = self.get_activations(tensor, to_cpu=True)
        probs = class_probabilities(logits)

        prob_list = [{"label": str(i), "score": p} for i, p in enumerate(probs)]
        top_class = str(np.argmax(probs))

        feature_data = {}
        for layer_id, internal_name in _RESPONSE_LAYER_KEYS.items():
            if internal_name in activations:
                fmap = activations[internal_name][0]  # [C, H, W]
                feature_data[layer_id] = [feature_map_thumbnail_data_url(fmap[i]) for i in range(fmap.shape[0])]

        return {
            "probabilities": prob_list,
            "top_class": top_class,
            "feature_maps": feature_data
        }

    def train_step(self, data: Any) -> Dict[str, Any]:
        """Mock training step; behaviour preserved from the original handler."""
        return {
            "status": "success",
            "loss": 0.123,  # Mock loss
            "message": "Training step completed"
        }

    def get_features(self, data: Any, layer_id: Optional[str] = None) -> Dict[str, Any]:
        return {"message": "Use predict for live features"}
