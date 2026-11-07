from typing import Any, Dict, Optional

from ..adapters.base import ModelAdapter
from ..registry.registry import ModelRegistry
from .errors import ModelNotFoundError, TrainingNotSupportedError


class ModelService:
    """Use cases exposed by the API. Resolves the adapter and delegates; holds no model logic or state."""

    def __init__(self, registry: ModelRegistry) -> None:
        self._registry = registry

    def get_adapter(self, model_name: str) -> ModelAdapter:
        adapter = self._registry.get(model_name)
        if adapter is None:
            raise ModelNotFoundError(model_name)
        return adapter

    def predict(self, model_name: str, data: Any) -> Dict[str, Any]:
        return self.get_adapter(model_name).predict(data)

    def get_features(self, model_name: str, data: Any, layer_id: Optional[str] = None) -> Dict[str, Any]:
        return self.get_adapter(model_name).get_features(data, layer_id)

    def generate_adversarial(self, model_name: str, data: Any, epsilon: float) -> Dict[str, Any]:
        return self.get_adapter(model_name).generate_adversarial(data, epsilon)

    def get_gradcam(self, model_name: str, data: Any) -> Dict[str, Any]:
        return self.get_adapter(model_name).get_gradcam(data)

    def train(self, model_name: str, data: Any) -> Dict[str, Any]:
        adapter = self.get_adapter(model_name)
        if not adapter.supports_training:
            raise TrainingNotSupportedError()
        return adapter.train_step(data)
