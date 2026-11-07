import random
from typing import Any, Dict, Optional

from .base import ModelAdapter


class MockCNNAdapter(ModelAdapter):
    """Mock "VoxelStack" CNN returning hardcoded results; no model is loaded. Behaviour preserved as-is."""

    def __init__(self, architecture: str):
        self.architecture = architecture

    def predict(self, data: Any) -> Dict[str, Any]:
        return {
            "probabilities": [
                {"label": "Giant Panda", "score": 0.998},
                {"label": "Indri", "score": 0.001},
                {"label": "Lesser Panda", "score": 0.0005}
            ],
            "top_class": "Giant Panda"
        }

    def get_features(self, data: Any, layer_id: Optional[str] = None) -> Dict[str, Any]:
        return {
            "layer_id": layer_id,
            "feature_maps": [f"/api/images/mock_feature_{i}.png" for i in range(4)],
            "activation_mean": random.random()
        }

    def generate_adversarial(self, data: Any, epsilon: float = 0.01) -> Dict[str, Any]:
        return {
            "original_class": "Giant Panda",
            "adversarial_class": "Gibbon",
            "confidence": 0.98,
            "epsilon": epsilon
        }

    def get_gradcam(self, data: Any) -> Dict[str, Any]:
        return {
            "heatmap_url": "/api/images/mock_gradcam.png"
        }
