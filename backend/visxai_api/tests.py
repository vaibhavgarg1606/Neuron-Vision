import base64
import io
import os
import threading
import unittest
from typing import Any, Dict, Optional

import torch
from django.test import SimpleTestCase
from PIL import Image

from .adapters.base import ModelAdapter
from .adapters.imagenet import ImageNetAdapter
from .adapters.mnist import MNISTAdapter
from .adapters.torch_base import TorchAdapter
from .explainability.activations import ActivationRecorder
from .explainability.feature_maps import feature_map_data_url
from .explainability.layers import LayerInfo
from .infrastructure.config import mnist_weights_path
from .registry import ModelRegistry
from .registry.bootstrap import PLACEHOLDER_MODELS, register_default_models
from .services.errors import ModelNotFoundError, TrainingNotSupportedError
from .services.model_service import ModelService


class _EchoAdapter(ModelAdapter):
    supports_training = True

    def __init__(self) -> None:
        self.calls = []

    def predict(self, data: Any) -> Dict[str, Any]:
        self.calls.append(('predict', data))
        return {"ok": True}

    def get_features(self, data: Any, layer_id: Optional[str] = None) -> Dict[str, Any]:
        self.calls.append(('features', layer_id))
        return {"layer": layer_id}

    def train_step(self, data: Any) -> Dict[str, Any]:
        return {"trained": True}


class _InferOnlyAdapter(_EchoAdapter):
    supports_training = False


class _TinyAdapter(TorchAdapter):
    """Two-layer network, used to test the shared torch behaviour without any real weights."""

    def __init__(self) -> None:
        super().__init__()
        self.build_count = 0

    def _build_model(self) -> torch.nn.Module:
        self.build_count += 1
        return torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.ReLU(), torch.nn.Linear(3, 2))

    def get_layer_metadata(self):
        return [LayerInfo('first', '0'), LayerInfo('last', '2')]

    def preprocess(self, raw_input):
        return torch.as_tensor(raw_input, dtype=torch.float32).to(self.device)

    def predict(self, data):
        return {}

    def get_features(self, data, layer_id=None):
        return {}


def _png_data_url(width: int = 20, height: int = 10) -> str:
    buffer = io.BytesIO()
    Image.new('RGB', (width, height), (180, 40, 40)).save(buffer, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode()


class ModelRegistryTests(SimpleTestCase):
    def test_lookup_is_case_insensitive_and_unknown_is_none(self):
        registry = ModelRegistry()
        adapter = _EchoAdapter()
        registry.register('MyModel', adapter)
        self.assertIs(registry.get('mymodel'), adapter)
        self.assertIs(registry.get('MYMODEL'), adapter)
        self.assertIsNone(registry.get('other'))
        self.assertEqual(registry.list_models(), ['mymodel'])

    def test_instances_do_not_share_state(self):
        a, b = ModelRegistry(), ModelRegistry()
        a.register('x', _EchoAdapter())
        self.assertIsNone(b.get('x'))

    def test_default_registration_covers_every_served_model(self):
        registry = ModelRegistry()
        register_default_models(registry)
        expected = {'voxelstack', 'mnist', 'vgg16', 'resnet50', *PLACEHOLDER_MODELS}
        self.assertEqual(set(registry.list_models()), expected)

    def test_default_registration_loads_no_model_weights(self):
        registry = ModelRegistry()
        register_default_models(registry)
        for name in ('mnist', 'vgg16', 'resnet50'):
            adapter = registry.get(name)
            self.assertIsInstance(adapter, TorchAdapter)
            self.assertIsNone(adapter._model, f"{name} should not be loaded at registration")


class ModelServiceTests(SimpleTestCase):
    def setUp(self):
        self.registry = ModelRegistry()
        self.adapter = _EchoAdapter()
        self.registry.register('echo', self.adapter)
        self.registry.register('infer_only', _InferOnlyAdapter())
        self.service = ModelService(self.registry)

    def test_unknown_model_raises(self):
        with self.assertRaises(ModelNotFoundError):
            self.service.predict('missing', {})

    def test_delegates_to_adapter(self):
        self.assertEqual(self.service.predict('echo', {'a': 1}), {"ok": True})
        self.assertEqual(self.service.get_features('echo', {}, 'conv_1'), {"layer": 'conv_1'})
        self.assertEqual(self.adapter.calls, [('predict', {'a': 1}), ('features', 'conv_1')])

    def test_optional_capabilities_default_to_not_supported(self):
        self.assertEqual(self.service.get_gradcam('echo', {}), {"error": "Grad-CAM not supported for this model."})
        self.assertEqual(
            self.service.generate_adversarial('echo', {}, 0.1),
            {"error": "Adversarial generation not supported for this model."},
        )

    def test_training_gated_by_capability(self):
        self.assertEqual(self.service.train('echo', {}), {"trained": True})
        with self.assertRaises(TrainingNotSupportedError):
            self.service.train('infer_only', {})


class ActivationRecorderTests(SimpleTestCase):
    def setUp(self):
        self.model = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.ReLU(), torch.nn.Linear(3, 2))
        self.layers = [LayerInfo('first', '0'), LayerInfo('last', '2')]

    def _hook_count(self) -> int:
        return sum(len(m._forward_hooks) for m in self.model.modules())

    def test_captures_layer_outputs_and_removes_hooks(self):
        with ActivationRecorder(self.model, self.layers) as recorder:
            self.assertEqual(self._hook_count(), 2)
            self.model(torch.zeros(1, 4))
        self.assertEqual(self._hook_count(), 0)
        self.assertEqual(set(recorder.activations), {'first', 'last'})
        self.assertEqual(tuple(recorder.activations['first'].shape), (1, 3))

    def test_hooks_removed_when_forward_fails(self):
        with self.assertRaises(RuntimeError):
            with ActivationRecorder(self.model, self.layers):
                self.model(torch.zeros(1, 7))  # wrong feature size
        self.assertEqual(self._hook_count(), 0)

    def test_bad_layer_path_leaves_no_hooks(self):
        with self.assertRaises(AttributeError):
            with ActivationRecorder(self.model, [LayerInfo('ok', '0'), LayerInfo('bad', '9')]):
                pass
        self.assertEqual(self._hook_count(), 0)

    def test_recorders_do_not_share_activations(self):
        with ActivationRecorder(self.model, self.layers) as first:
            self.model(torch.zeros(1, 4))
        with ActivationRecorder(self.model, self.layers) as second:
            self.model(torch.ones(1, 4))
        self.assertIsNot(first.activations, second.activations)
        self.assertFalse(torch.equal(first.activations['first'], second.activations['first']))


class TorchAdapterTests(SimpleTestCase):
    def test_model_is_built_lazily_and_once(self):
        adapter = _TinyAdapter()
        self.assertEqual(adapter.build_count, 0)
        adapter.get_activations(torch.zeros(1, 4))
        adapter.get_activations(torch.zeros(1, 4))
        self.assertEqual(adapter.build_count, 1)

    def test_concurrent_loading_builds_once(self):
        adapter = _TinyAdapter()
        threads = [threading.Thread(target=adapter.load_model) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(adapter.build_count, 1)

    def test_get_activations_leaves_no_hooks(self):
        adapter = _TinyAdapter()
        adapter.get_activations(torch.zeros(1, 4))
        self.assertEqual(sum(len(m._forward_hooks) for m in adapter.model.modules()), 0)

    def test_concurrent_requests_get_their_own_activations(self):
        adapter = _TinyAdapter()
        adapter.load_model()
        # Expected outputs are computed before any thread starts; an unlocked forward pass during the run
        # would itself trigger other threads' hooks.
        expected = {i: adapter.model(torch.full((1, 4), float(i))).detach() for i in range(4)}
        results = {}

        def run(key: int) -> None:
            for _ in range(20):
                _, acts = adapter.get_activations(torch.full((1, 4), float(key)))
                if not torch.allclose(acts['last'], expected[key]):
                    results[key] = False
                    return
            results[key] = True

        threads = [threading.Thread(target=run, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(results, {i: True for i in range(4)})


class FeatureMapRenderingTests(SimpleTestCase):
    def test_vector_is_padded_to_a_square_png(self):
        url = feature_map_data_url(torch.arange(10, dtype=torch.float32))
        self.assertTrue(url.startswith('data:image/png;base64,'))
        image = Image.open(io.BytesIO(base64.b64decode(url.split(',')[1])))
        self.assertEqual(image.size, (4, 4))  # ceil(sqrt(10)) = 4


class ApiContractTests(SimpleTestCase):
    """Routing, status codes and error bodies of /api/models/<model>/<action>/."""

    def post(self, path: str, payload=None):
        import json
        return self.client.post(path, data=json.dumps(payload or {}), content_type='application/json')

    def test_unknown_model_is_404(self):
        response = self.post('/api/models/nope/predict/')
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json(), {"error": "Model 'nope' not found."})

    def test_unknown_action_is_400(self):
        response = self.post('/api/models/mnist/bogus/')
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json(), {"error": "Action 'bogus' not supported."})

    def test_unknown_model_wins_over_unknown_action(self):
        self.assertEqual(self.post('/api/models/nope/bogus/').status_code, 404)

    def test_train_unsupported_is_400(self):
        response = self.post('/api/models/voxelstack/train/')
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json(), {"error": "Training not supported for this model."})

    def test_mnist_train_is_the_mock(self):
        response = self.post('/api/models/mnist/train/')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "success", "loss": 0.123, "message": "Training step completed"})

    def test_mnist_predict_without_pixels_is_200_with_error_body(self):
        response = self.post('/api/models/mnist/predict/')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"error": "No pixels provided"})

    def test_bad_epsilon_is_500_with_traceback_key(self):
        response = self.post('/api/models/mnist/adversarial/', {"epsilon": "abc"})
        self.assertEqual(response.status_code, 500)
        body = response.json()
        self.assertIn('could not convert string to float', body['error'])
        self.assertIn('traceback', body)

    def test_get_only_supports_features(self):
        self.assertEqual(self.client.get('/api/models/mnist/predict/').status_code, 405)
        self.assertEqual(self.client.get('/api/models/nope/features/').status_code, 404)
        response = self.client.get('/api/models/mnist/features/')
        self.assertEqual(response.json(), {"message": "Use predict for live features"})

    def test_placeholder_models_respond_not_implemented(self):
        response = self.post('/api/models/patchflow/predict/')
        self.assertEqual(response.json(), {"message": "Prediction for patchflow not implemented yet."})

    def test_voxelstack_is_still_the_mock(self):
        body = self.post('/api/models/voxelstack/predict/').json()
        self.assertEqual(body['top_class'], 'Giant Panda')
        self.assertEqual(self.post('/api/models/voxelstack/gradcam/').json(), {"heatmap_url": "/api/images/mock_gradcam.png"})

    def test_vgg16_predict_without_image_is_500(self):
        # Rejected before any weights are needed.
        response = self.post('/api/models/vgg16/predict/')
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json()['error'], 'Invalid input data format')

    def test_gradcam_validates_image_before_loading_weights(self):
        response = self.post('/api/models/vgg16/gradcam/', {"layer_index": 0})
        self.assertEqual(response.status_code, 500)
        self.assertIn("Invalid input data format: 'image' field is required", response.json()['error'])


@unittest.skipUnless(os.path.exists(mnist_weights_path()), 'MNIST weights not available')
class ResponseShapeTests(SimpleTestCase):
    """Adapter responses with the real MNIST weights."""

    def test_mnist_predict_response_shape(self):
        pixels = [0.0] * 784
        for r in range(4, 24):
            pixels[r * 28 + 13] = 1.0
        result = MNISTAdapter().predict({'pixels': pixels})
        self.assertEqual(set(result), {'probabilities', 'top_class', 'feature_maps'})
        self.assertEqual(len(result['probabilities']), 10)
        self.assertAlmostEqual(sum(p['score'] for p in result['probabilities']), 1.0, places=4)
        self.assertEqual({k: len(v) for k, v in result['feature_maps'].items()}, {'0': 16, '1': 16, '2': 32, '3': 32})
        self.assertTrue(result['feature_maps']['0'][0].startswith('data:image/png;base64,'))

    def test_mnist_predict_rejects_bad_pixel_count(self):
        result = MNISTAdapter().predict({'pixels': [0.1] * 5})
        self.assertTrue(result['error'].startswith('Invalid pixel data:'))


class ImageNetAdapterContractTests(SimpleTestCase):
    """Behaviour that needs no pretrained weights."""

    def test_unsupported_architecture(self):
        with self.assertRaises(ValueError):
            ImageNetAdapter('alexnet')

    def test_layer_metadata(self):
        vgg = ImageNetAdapter('vgg16').get_layer_metadata()
        self.assertEqual([l.layer_id for l in vgg][:2], ['conv_1', 'conv_2'])
        self.assertEqual(len(vgg), 16)
        self.assertEqual(sum(l.gradcam_eligible for l in vgg), 13)
        resnet = ImageNetAdapter('resnet50').get_layer_metadata()
        self.assertEqual([l.layer_id for l in resnet], ['layer1', 'layer2', 'layer3', 'layer4'])
        self.assertTrue(all(l.gradcam_eligible for l in resnet))

    def test_features_before_any_forward_pass_is_empty(self):
        self.assertEqual(ImageNetAdapter('vgg16').get_features({}, 'conv_1'), {'feature_maps': {}})

    def test_gradcam_layer_index_out_of_range_message(self):
        adapter = ImageNetAdapter('vgg16')  # the range check runs before any weights are loaded
        with self.assertRaises(ValueError) as ctx:
            adapter.get_gradcam({'image': _png_data_url(), 'layer_index': 99})
        self.assertIn('Layer index 99 out of range. Available: 0-12', str(ctx.exception))
        self.assertIsNone(adapter._model)
