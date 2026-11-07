from dataclasses import dataclass


@dataclass(frozen=True)
class LayerInfo:
    """A layer an adapter exposes for activation capture (and optionally Grad-CAM).

    `module_path` is the dotted path accepted by `nn.Module.get_submodule`, e.g. ``features.0``.
    `kind` is a coarse category (conv, fc, block, pool); `display_name` falls back to `layer_id`.
    """
    layer_id: str
    module_path: str
    gradcam_eligible: bool = False
    kind: str = "layer"
    display_name: str = ""

    @property
    def label(self) -> str:
        return self.display_name or self.layer_id
