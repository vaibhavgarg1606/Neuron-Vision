from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch

from ..explainability.layers import LayerInfo


@dataclass
class AnalysisResult:
    """Outcome of `ModelAdapter.analyze`: what the analysis store keeps and the API summarises.

    `activations` are detached CPU tensors keyed by layer id with the batch dimension removed
    ([C, H, W] for conv layers, [N] for FC layers). They belong to the caller.
    """
    prediction: Dict[str, Any]
    activations: Dict[str, torch.Tensor]
    # Preprocessed model input (CPU, batch of 1). Kept so input-dependent insights (Grad-CAM, occlusion) can re-run the model.
    input_tensor: Optional[torch.Tensor] = None


class InvalidAnalysisInput(ValueError):
    """The payload given to `analyze` is not valid for the model (e.g. wrong pixel count)."""


class ModelAdapter(ABC):
    """Contract every model exposes to the service layer.

    Methods return the exact JSON-serialisable payloads the HTTP API has always returned, so the API
    layer can pass them through unchanged. Optional capabilities default to the previous "not supported"
    responses.
    """

    # Whether the `train` action is available; `train_step` must be implemented when True.
    supports_training: bool = False

    # Whether the lazy analysis API (`analyze`) is available for this model.
    supports_analysis: bool = False

    # What `analyze` consumes: "image" (decoded PIL image, sent as multipart) or "pixels" (JSON list of numbers).
    analysis_input: str = "image"

    # Insight ids (analytics/insight_kinds.py) this model can produce. Endpoints refuse anything not listed.
    supported_insights: frozenset = frozenset()

    def load_model(self) -> None:
        """Load model weights/resources. Must be idempotent; adapters without weights need no override."""

    def get_layer_metadata(self) -> List[LayerInfo]:
        """Layers whose activations the adapter can capture."""
        return []

    def get_analysis_layers(self) -> List[LayerInfo]:
        """Layers exposed by the analysis API (defaults to `get_layer_metadata`)."""
        return self.get_layer_metadata()

    def analyze(self, payload: Any) -> AnalysisResult:
        """Run inference on the model's analysis input and return the prediction plus per-layer activations."""
        raise NotImplementedError("Analysis not supported for this model.")

    def describe_architecture(self) -> Dict[str, Any]:
        """Layer sequence derived from the real PyTorch modules (see explainability/architecture.py)."""
        raise NotImplementedError("Architecture description not supported for this model.")

    def compute_occlusion(self, input_tensor: torch.Tensor, class_idx: int) -> Dict[str, Any]:
        raise NotImplementedError("Occlusion sensitivity not supported for this model.")

    def compute_gradcam_map(self, input_tensor: torch.Tensor, layer_id: str, class_idx: int) -> Dict[str, Any]:
        raise NotImplementedError("Grad-CAM insight not supported for this model.")

    @abstractmethod
    def predict(self, data: Any) -> Dict[str, Any]:
        """Run prediction on the request payload."""

    @abstractmethod
    def get_features(self, data: Any, layer_id: Optional[str] = None) -> Dict[str, Any]:
        """Retrieve feature maps or internal representations."""

    def generate_adversarial(self, data: Any, epsilon: float = 0.01) -> Dict[str, Any]:
        return {"error": "Adversarial generation not supported for this model."}

    def get_gradcam(self, data: Any) -> Dict[str, Any]:
        return {"error": "Grad-CAM not supported for this model."}

    def train_step(self, data: Any) -> Dict[str, Any]:
        raise NotImplementedError("Training not supported for this model.")
