import threading
from abc import abstractmethod
from typing import Any, Dict, List, Optional, Tuple

import torch

from ..explainability.activations import ActivationRecorder
from ..explainability.layers import LayerInfo
from ..infrastructure.device import get_device
from ..inference.prediction import run_inference
from .base import ModelAdapter


class TorchAdapter(ModelAdapter):
    """Base for PyTorch-backed adapters.

    - The network is built on first use (`load_model`), never at construction or application startup.
    - One re-entrant lock per adapter serialises forward passes: hooks are attached to a shared module, so
      concurrent requests on the same model must not interleave.
    """

    def __init__(self) -> None:
        self.device = get_device()
        self._model: Optional[torch.nn.Module] = None
        self._lock = threading.RLock()

    @abstractmethod
    def _build_model(self) -> torch.nn.Module:
        """Construct the network and load its weights."""

    @abstractmethod
    def preprocess(self, raw_input: Any) -> torch.Tensor:
        """Convert an already-extracted request input into a model input tensor on `self.device`."""

    def load_model(self) -> None:
        with self._lock:
            if self._model is None:
                self._model = self._build_model()

    @property
    def model(self) -> torch.nn.Module:
        self.load_model()
        assert self._model is not None
        return self._model

    def get_activations(
        self, input_tensor: torch.Tensor, to_cpu: bool = False, layers: Optional[List[LayerInfo]] = None
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Gradient-free forward pass returning `(logits, {layer_id: activation})` for all metadata layers.

        Hooks exist only for the duration of the call and the returned dict belongs to the caller.
        """
        with self._lock:
            model = self.model
            model.eval()
            with ActivationRecorder(model, layers if layers is not None else self.get_layer_metadata(), to_cpu=to_cpu) as recorder:
                logits = run_inference(model, input_tensor)
            return logits, recorder.activations
