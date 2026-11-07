import logging
import traceback
from typing import Any, Dict, List, Optional

import torch
from PIL import Image

from ..analytics import insight_kinds as kinds
from ..explainability.activations import ActivationRecorder
from ..explainability.architecture import describe_architecture, group_by_pool
from ..explainability.feature_maps import feature_map_data_url
from ..explainability.gradcam import compute_gradcam, heatmap_data_url
from ..explainability.layers import LayerInfo
from ..infrastructure.model_loading import build_untrained_model, load_imagenet_labels, load_pretrained_imagenet_model
from ..inference.prediction import top_k_predictions
from ..inference.preprocessing import (
    build_imagenet_transform,
    decode_base64_image,
    decode_image_payload,
    image_to_imagenet_tensor,
    strip_data_url_prefix,
)
from .base import AnalysisResult
from .torch_base import TorchAdapter

logger = logging.getLogger(__name__)

# torchvision VGG16 `features` indices of the 13 conv layers, and `classifier` indices of the 3 FC layers.
_VGG16_CONV_INDICES = [0, 2, 5, 7, 10, 12, 14, 17, 19, 21, 24, 26, 28]
_VGG16_FC_INDICES = [0, 3, 6]
_VGG16_CONVS_PER_BLOCK = [2, 2, 3, 3, 3]

_MAX_CHANNELS_PER_LAYER = 16


def _vgg16_layers() -> List[LayerInfo]:
    names = [
        f'Conv{block}_{i}'
        for block, count in enumerate(_VGG16_CONVS_PER_BLOCK, start=1)
        for i in range(1, count + 1)
    ]
    convs = [LayerInfo(f'conv_{i + 1}', f'features.{idx}', gradcam_eligible=True, kind='conv', display_name=names[i])
             for i, idx in enumerate(_VGG16_CONV_INDICES)]
    fcs = [LayerInfo(f'fc_{i + 1}', f'classifier.{idx}', kind='fc', display_name=f'FC{i + 1}')
           for i, idx in enumerate(_VGG16_FC_INDICES)]
    return convs + fcs


def _resnet50_layers() -> List[LayerInfo]:
    return [LayerInfo(f'layer{i}', f'layer{i}', gradcam_eligible=True, kind='block', display_name=f'Layer{i}')
            for i in range(1, 5)]


def _as_image(value: Any) -> Image.Image:
    """A decoded PIL image (multipart upload) or a Base64 string / data URL (legacy JSON)."""
    if isinstance(value, Image.Image):
        return value
    return decode_image_payload(value)


class ImageNetAdapter(TorchAdapter):
    """Pretrained torchvision ImageNet classifier (VGG16 or ResNet50)."""

    supports_analysis = True
    supported_insights = frozenset({kinds.ACTIVATIONS, kinds.PROGRESSION, kinds.GRADCAM})

    def __init__(self, architecture: str):
        super().__init__()
        self.architecture = architecture.lower()
        if self.architecture not in ('vgg16', 'resnet50'):
            raise ValueError(f"Unsupported architecture: {architecture}")
        self._transform = build_imagenet_transform()
        self._class_labels: List[str] = []
        # Last forward pass (predict or Grad-CAM) per the legacy `features` action. Shared across requests by
        # design (existing behaviour); only ever replaced wholesale, never mutated in place.
        self._legacy_features: Dict[str, torch.Tensor] = {}
        self._architecture: Optional[Dict[str, Any]] = None

    # -- loading -----------------------------------------------------------------------------------------

    def _build_model(self) -> torch.nn.Module:
        return load_pretrained_imagenet_model(self.architecture, self.device)

    def load_model(self) -> None:
        with self._lock:
            if self._model is None:
                self._class_labels = load_imagenet_labels()
            super().load_model()

    @property
    def class_labels(self) -> List[str]:
        self.load_model()
        return self._class_labels

    # -- metadata ----------------------------------------------------------------------------------------

    def get_layer_metadata(self) -> List[LayerInfo]:
        return _vgg16_layers() if self.architecture == 'vgg16' else _resnet50_layers()

    def _predict_response_layer_ids(self) -> List[str]:
        # Existing behaviour: only VGG16 layer ids were ever listed, so ResNet50 predict returns no feature maps.
        if self.architecture == 'vgg16':
            return [layer.layer_id for layer in _vgg16_layers()]
        return []

    # -- inference ---------------------------------------------------------------------------------------

    def preprocess(self, raw_input: Any) -> torch.Tensor:
        """`raw_input`: a PIL image -> [1, 3, 224, 224] tensor."""
        return image_to_imagenet_tensor(raw_input, self._transform, self.device)

    def predict(self, data: Any) -> Dict[str, Any]:
        """data: dict with an 'image' key holding a base64 image / data URL, or a decoded PIL image."""
        self._legacy_features = {}

        if isinstance(data, dict) and 'image' in data:
            image = _as_image(data['image'])
        else:
            raise ValueError("Invalid input data format")

        input_tensor = self.preprocess(image)
        logits, activations = self.get_activations(input_tensor)
        self._legacy_features = activations

        predictions = top_k_predictions(logits, self.class_labels, 5)

        # Limit to the first 16 channels per layer for performance.
        feature_data = {}
        for layer_id in self._predict_response_layer_ids():
            if layer_id not in activations:
                continue

            fmap = activations[layer_id][0]  # first image of the batch

            channels = []
            total_channels = 0

            if len(fmap.shape) == 3:  # Conv layer (C, H, W)
                total_channels = fmap.shape[0]
                for i in range(min(_MAX_CHANNELS_PER_LAYER, total_channels)):
                    channels.append(feature_map_data_url(fmap[i]))
            elif len(fmap.shape) == 1:  # FC layer (N): the whole vector is one "map"
                total_channels = 1
                channels.append(feature_map_data_url(fmap))

            feature_data[layer_id] = {
                'maps': channels,
                'total': total_channels
            }

        return {
            'top_class': predictions[0]['label'],
            'probabilities': predictions,
            'feature_maps': feature_data
        }

    def get_features(self, data: Any, layer_id: Optional[str] = None) -> Dict[str, Any]:
        """Legacy: raw activations of the most recent forward pass."""
        snapshot = self._legacy_features
        if layer_id and layer_id in snapshot:
            return {
                'layer_id': layer_id,
                'feature_maps': snapshot[layer_id]
            }
        return {'feature_maps': snapshot}

    def generate_adversarial(self, data: Any, epsilon: float = 0.01) -> Dict[str, Any]:
        """Placeholder, as before."""
        return {
            'message': 'Adversarial generation not yet implemented'
        }

    def analyze(self, image: Image.Image) -> AnalysisResult:
        """Inference for the lazy analysis API. Uses only request-local state (no `_legacy_features`)."""
        input_tensor = self.preprocess(image.convert('RGB'))
        # Captured on the model's device and moved to CPU only after the forward pass: VGG's in-place ReLU rewrites
        # conv outputs during the forward, and the legacy responses show the rewritten (post-ReLU) values.
        logits, activations = self.get_activations(input_tensor)
        predictions = top_k_predictions(logits, self.class_labels, 5, include_index=True)
        cpu_activations = {layer_id: tensor[0].detach().to('cpu') for layer_id, tensor in activations.items()}
        return AnalysisResult(
            prediction={
                'top_class': predictions[0]['label'],
                'confidence': predictions[0]['score'],
                'probabilities': predictions,
            },
            activations=cpu_activations,
            input_tensor=input_tensor.detach().cpu(),
        )

    def describe_architecture(self) -> Dict[str, Any]:
        if self._architecture is None:
            model = build_untrained_model(self.architecture)
            layers = self.get_layer_metadata()
            if self.architecture == 'vgg16':
                self._architecture = describe_architecture(model, 'vgg16', (3, 224, 224), layers, group_by_pool('Block'))
            else:
                paths = ['conv1', 'maxpool', 'layer1', 'layer2', 'layer3', 'layer4', 'avgpool', 'fc']
                stage = lambda path, module, index: 'Stem' if path in ('conv1', 'maxpool') else 'Stages' if path.startswith('layer') else 'Head'
                self._architecture = describe_architecture(model, 'resnet50', (3, 224, 224), layers, stage, node_paths=paths)
        return self._architecture

    def compute_gradcam_map(self, input_tensor: torch.Tensor, layer_id: str, class_idx: int) -> Dict[str, Any]:
        target = next((l for l in self.get_layer_metadata() if l.layer_id == layer_id and l.gradcam_eligible), None)
        if target is None:
            raise ValueError(f"Layer '{layer_id}' does not support Grad-CAM.")
        with self._lock:
            model = self.model
            cam, used_class = compute_gradcam(
                model, model.get_submodule(target.module_path), input_tensor.to(self.device).clone(), class_idx
            )
        return {"cam": cam, "class_idx": used_class, "class_label": self.class_labels[used_class]}

    # -- explainability ----------------------------------------------------------------------------------

    def get_gradcam(self, data: Any) -> Dict[str, Any]:
        """
        data: dict with 'image' (base64), 'layer_index' (int) and optional 'class_idx' (int).
        Returns heatmap, class info, layer info and raw heatmap data.
        """
        try:
            layer_index = data.get('layer_index', 0)
            if isinstance(layer_index, str):
                layer_index = int(layer_index)
            class_idx = data.get('class_idx', None)
            if class_idx is not None and isinstance(class_idx, str):
                class_idx = int(class_idx)

            if isinstance(data, dict) and 'image' in data:
                if isinstance(data['image'], Image.Image):
                    img = data['image']
                else:
                    image_data = strip_data_url_prefix(data['image'])
                    try:
                        img = decode_base64_image(image_data)
                    except Exception as e:
                        raise ValueError(f"Failed to decode image: {str(e)}")
            else:
                raise ValueError("Invalid input data format: 'image' field is required")

            eligible = [layer for layer in self.get_layer_metadata() if layer.gradcam_eligible]
            if layer_index < 0 or layer_index >= len(eligible):
                raise ValueError(f"Layer index {layer_index} out of range. Available: 0-{len(eligible) - 1}")
            target = eligible[layer_index]
            available_layers = [layer.layer_id for layer in eligible]

            x = self.preprocess(img)

            with self._lock:
                model = self.model
                target_layer = model.get_submodule(target.module_path)
                # Capture all layer outputs too, so the legacy `features` action sees this pass as it always did.
                with ActivationRecorder(model, self.get_layer_metadata()) as recorder:
                    try:
                        cam, class_idx = compute_gradcam(model, target_layer, x, class_idx)
                    finally:
                        self._legacy_features = {**self._legacy_features, **recorder.activations}

            return {
                'heatmap': heatmap_data_url(cam),
                'class_idx': class_idx,
                'class_label': self.class_labels[class_idx],
                'layer_name': target.layer_id,
                'layer_index': layer_index,
                'available_layers': available_layers,
                'heatmap_data': cam.tolist()  # Raw heatmap data for 3D visualization
            }

        except Exception as e:
            error_msg = f"Grad-CAM error: {str(e)}\n{traceback.format_exc()}"
            logger.error(error_msg)
            raise ValueError(error_msg)
