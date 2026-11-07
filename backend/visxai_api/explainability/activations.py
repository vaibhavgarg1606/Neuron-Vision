from typing import Dict, Iterable, List, Optional

import torch
from torch.utils.hooks import RemovableHandle

from .layers import LayerInfo


class ActivationRecorder:
    """Context manager capturing forward-hook outputs of the given layers.

    Hooks are registered on entry and always removed on exit, and captured tensors live on this
    instance only, so no state leaks between requests. Callers must serialise use of one model
    (hooks are attached to the shared module); `TorchAdapter` does this with a lock.

    Captured tensors are `output.detach()` without a copy. That is intentional: for torchvision VGG the
    in-place ReLU that follows a conv layer mutates the captured tensor, and existing responses
    depend on that.
    """

    def __init__(self, model: torch.nn.Module, layers: Iterable[LayerInfo], to_cpu: bool = False):
        self._model = model
        self._layers = list(layers)
        self._to_cpu = to_cpu
        self._handles: List[RemovableHandle] = []
        self.activations: Dict[str, torch.Tensor] = {}

    def _make_hook(self, layer_id: str):
        def hook(module, inputs, output):
            captured = output.detach()
            self.activations[layer_id] = captured.cpu() if self._to_cpu else captured
        return hook

    def __enter__(self) -> "ActivationRecorder":
        try:
            for layer in self._layers:
                module = self._model.get_submodule(layer.module_path)
                self._handles.append(module.register_forward_hook(self._make_hook(layer.layer_id)))
        except Exception:
            self.close()
            raise
        return self

    def __exit__(self, exc_type, exc, tb) -> Optional[bool]:
        self.close()
        return None

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []
