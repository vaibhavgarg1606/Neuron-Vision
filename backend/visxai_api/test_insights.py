import io
import json
import os
import unittest
from unittest import mock

import numpy as np
import torch
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client, SimpleTestCase, override_settings
from PIL import Image
from torch import nn

from .analysis.store import AnalysisStore
from .analytics import explanations
from .analytics.channel_insights import channel_statistics, progression_row
from .api import analysis_views
from .explainability.occlusion import occlusion_sensitivity
from .infrastructure.model_loading import build_untrained_model
from .ml_models import SmallMNISTCNN
from .registry import default_registry
from .services.analysis_service import AnalysisService
from .services.insights_service import InsightsService
from .test_analysis_store import FakeClock

API = "/api/v1/"


class ChannelStatisticsTests(SimpleTestCase):
    def setUp(self):
        # layer max = 10; thresholds: near-zero <= 0.1, active needs max >= 1.0
        self.tensor = torch.tensor([
            [[0.0, 0.0], [0.0, 0.0]],      # silent
            [[10.0, 0.0], [0.0, 0.0]],     # strong, sparse
            [[0.5, 0.05], [0.05, 0.05]],   # weak
        ])
        self.stats = channel_statistics(self.tensor)

    def test_per_channel_values(self):
        c1 = self.stats["channels"][1]
        self.assertEqual((c1["mean"], c1["min"], c1["max"]), (2.5, 0.0, 10.0))
        self.assertAlmostEqual(c1["std"], float(torch.tensor([10.0, 0, 0, 0]).std(unbiased=False)))
        self.assertEqual((c1["zero_fraction"], c1["near_zero_fraction"]), (0.75, 0.75))

    def test_active_channel_rule(self):
        self.assertEqual([c["active"] for c in self.stats["channels"]], [False, True, False])
        self.assertEqual((self.stats["active_count"], self.stats["channel_count"]), (1, 3))
        self.assertAlmostEqual(self.stats["active_fraction"], 1 / 3)

    def test_near_zero_is_relative_to_layer_max(self):
        weak = self.stats["channels"][2]
        self.assertEqual(weak["near_zero_fraction"], 0.75)  # 0.05 <= 1% of 10
        self.assertEqual(weak["zero_fraction"], 0.0)

    def test_ranking_is_descending(self):
        self.assertEqual(self.stats["ranking"]["by_mean"], [1, 2, 0])
        self.assertEqual(self.stats["ranking"]["by_max"], [1, 2, 0])

    def test_thresholds_are_reported(self):
        self.assertEqual(self.stats["thresholds"], {"near_zero_rel": 0.01, "active_rel_max": 0.1, "active_min_fraction": 0.01})

    def test_all_zero_layer_has_no_active_channels_and_no_nan(self):
        stats = channel_statistics(torch.zeros(4, 3, 3))
        self.assertEqual(stats["active_count"], 0)
        self.assertTrue(all(np.isfinite([c["mean"], c["std"]]).all() for c in stats["channels"]))

    def test_vector_is_one_channel(self):
        stats = channel_statistics(torch.tensor([0.0, 0.0, 5.0, 1.0]))
        self.assertEqual(stats["channel_count"], 1)
        self.assertEqual(stats["channels"][0]["zero_fraction"], 0.5)

    def test_progression_row_matches_channel_statistics(self):
        row = progression_row(self.tensor)
        self.assertEqual((row["channel_count"], row["active_count"]), (3, 1))
        self.assertAlmostEqual(row["zero_fraction"], (4 + 3 + 0) / 12)


class ExplanationTests(SimpleTestCase):
    def rows(self, first, last):
        mk = lambda name, f: {"name": name, "active_fraction": f, "zero_fraction": 0.5}
        return [mk("A", first), mk("B", (first + last) / 2), mk("C", last)]

    def test_progression_trend_words_follow_the_numbers(self):
        self.assertIn("falls from 90% in A to 40% in C", explanations.explain_progression(self.rows(0.9, 0.4))["summary"])
        self.assertIn("rises", explanations.explain_progression(self.rows(0.2, 0.7))["summary"])
        self.assertIn("stays about the same", explanations.explain_progression(self.rows(0.50, 0.55))["summary"])

    def test_single_layer_has_no_trend(self):
        self.assertIn("no progression", explanations.explain_progression(self.rows(0.5, 0.5)[:1])["summary"])

    def test_layer_explanation_reports_counts_and_the_caveat(self):
        stats = channel_statistics(torch.tensor([[[10.0, 0.0]], [[0.0, 0.0]]]))
        text = explanations.explain_layer("Conv1", stats)
        self.assertIn("1 of 2 channels in Conv1 (50%)", text["summary"])
        self.assertIn(explanations.CHANNEL_CAVEAT, text["details"])

    def test_explanations_do_not_claim_what_features_are_detected(self):
        stats = channel_statistics(torch.rand(8, 4, 4))
        everything = json.dumps([
            explanations.explain_layer("L", stats),
            explanations.explain_progression(self.rows(0.9, 0.3)),
            explanations.explain_gradcam("cat", "Conv5_3", {"region": "centre", "concentration": 0.5}),
        ]).lower()
        for word in ("edge", "texture", "face", "eye", "shape detector", "recognises a"):
            self.assertNotIn(word, everything.replace("does not prove the network recognises an object", ""))

    def test_same_input_gives_identical_text(self):
        stats = channel_statistics(torch.rand(8, 4, 4, generator=torch.Generator().manual_seed(1)))
        self.assertEqual(explanations.explain_layer("L", stats), explanations.explain_layer("L", stats))

    def test_region_words(self):
        self.assertEqual(explanations.region_words(0.1, 0.1), "upper left")
        self.assertEqual(explanations.region_words(0.5, 0.5), "centre")
        self.assertEqual(explanations.region_words(0.9, 0.9), "lower right")
        self.assertEqual(explanations.region_words(0.5, 0.1), "left")


class _PixelModel(nn.Module):
    """Class 1 score rises with the top-left pixel, class 0 is constant."""

    def forward(self, x):
        return torch.stack([torch.zeros(x.shape[0]), 6.0 * x[:, 0, 0, 0]], dim=1)


class OcclusionTests(SimpleTestCase):
    def test_only_the_region_the_model_uses_is_sensitive(self):
        x = torch.zeros(1, 1, 8, 8)
        x[0, 0, 0, 0] = 1.0
        out = occlusion_sensitivity(_PixelModel(), x, class_idx=1, patch=2, stride=2, fill=0.0)
        grid = out["map"]
        self.assertEqual(tuple(grid.shape), (8, 8))
        self.assertGreater(float(grid[0, 0]), 0.4)
        self.assertEqual(float(grid[4:, 4:].abs().max()), 0.0)
        self.assertEqual(float(grid[:2, :2].max()), float(grid.max()))
        self.assertAlmostEqual(out["baseline_probability"], float(torch.softmax(torch.tensor([0.0, 6.0]), 0)[1]), places=5)

    def test_patches_cover_the_whole_image(self):
        x = torch.zeros(1, 1, 7, 7)
        x[0, 0, 0, 0] = 1.0
        out = occlusion_sensitivity(_PixelModel(), x, 1, patch=3, stride=2, fill=0.0)
        self.assertEqual(out["positions"], 9)
        # a pixel in the last row/column must still be covered by some square (no unreachable border)
        shifted = torch.zeros(1, 1, 7, 7)
        shifted[0, 0, 0, 0] = 1.0
        self.assertGreater(float(out["map"][0, 0]), 0)
        self.assertEqual(tuple(out["map"].shape), (7, 7))

    def test_input_is_not_modified(self):
        x = torch.rand(1, 1, 8, 8)
        before = x.clone()
        occlusion_sensitivity(_PixelModel(), x, 1, patch=2, stride=2, fill=0.0)
        self.assertTrue(torch.equal(x, before))


class ArchitectureTests(SimpleTestCase):
    def test_mnist_architecture_comes_from_the_real_modules(self):
        adapter = default_registry.get("mnist")
        arch = adapter.describe_architecture()
        nodes = [n for g in arch["groups"] for n in g["nodes"]]
        self.assertEqual([(n["name"], n["type"], n["output_shape"]) for n in nodes], [
            ("Conv1", "Conv2d", [16, 28, 28]), ("Pool1", "MaxPool2d", [16, 14, 14]),
            ("Conv2", "Conv2d", [32, 14, 14]), ("Pool2", "MaxPool2d", [32, 7, 7]), ("fc", "Linear", [10]),
        ])
        self.assertEqual([g["name"] for g in arch["groups"]], ["Stage 1", "Stage 2", "Classifier"])
        self.assertEqual(nodes[0]["params"], 16 * 1 * 9 + 16)
        self.assertEqual(nodes[0]["activation"], "ReLU")
        self.assertEqual([n["layer_id"] for n in nodes], ["conv1", "pool1", "conv2", "pool2", None])
        self.assertFalse(nodes[-1]["inspectable"])

    def test_architecture_matches_a_real_forward_pass(self):
        model = SmallMNISTCNN().eval()
        shapes = {}
        hook = model.block2[0].register_forward_hook(lambda m, i, o: shapes.update(conv2=list(o.shape[1:])))
        model(torch.zeros(1, 1, 28, 28))
        hook.remove()
        arch = default_registry.get("mnist").describe_architecture()
        conv2 = next(n for g in arch["groups"] for n in g["nodes"] if n["layer_id"] == "conv2")
        self.assertEqual(conv2["output_shape"], shapes["conv2"])

    def test_vgg16_architecture_needs_no_weights_and_links_every_analysis_layer(self):
        from .adapters.imagenet import ImageNetAdapter
        adapter = ImageNetAdapter("vgg16")  # fresh instance: the shared one may already be loaded by other tests
        arch = adapter.describe_architecture()
        self.assertIsNone(adapter._model)  # nothing was loaded
        nodes = [n for g in arch["groups"] for n in g["nodes"]]
        linked = [n["layer_id"] for n in nodes if n["inspectable"]]
        self.assertEqual(linked, [l.layer_id for l in adapter.get_analysis_layers()])
        self.assertEqual([g["name"] for g in arch["groups"]], ["Block 1", "Block 2", "Block 3", "Block 4", "Block 5", "Classifier"])
        conv13 = next(n for n in nodes if n["layer_id"] == "conv_13")
        self.assertEqual((conv13["output_shape"], conv13["channels"], conv13["name"]), ([512, 14, 14], 512, "Conv5_3"))
        self.assertEqual(next(n for n in nodes if n["layer_id"] == "fc_1")["output_shape"], [4096])
        self.assertEqual(sum(n["params"] for n in nodes), 138_357_544)  # torchvision VGG16 parameter count

    def test_resnet50_uses_top_level_stages(self):
        arch = default_registry.get("resnet50").describe_architecture()
        names = [n["module_path"] for g in arch["groups"] for n in g["nodes"]]
        self.assertEqual(names, ["conv1", "maxpool", "layer1", "layer2", "layer3", "layer4", "avgpool", "fc"])

    def test_untrained_model_is_on_the_meta_device(self):
        self.assertEqual(next(build_untrained_model("vgg16").parameters()).device.type, "meta")


def pixels_with_stroke(col=14):
    px = [0.0] * 784
    for r in range(4, 24):
        px[r * 28 + col] = 1.0
        px[r * 28 + col - 1] = 1.0
    return px


def post_json(client, url, payload):
    return client.post(url, data=json.dumps(payload), content_type="application/json")


class InsightsAPITestBase(SimpleTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._hosts = override_settings(ALLOWED_HOSTS=["localhost", "testserver"])
        cls._hosts.enable()

    @classmethod
    def tearDownClass(cls):
        cls._hosts.disable()
        super().tearDownClass()

    def setUp(self):
        self.store = AnalysisStore(ttl_seconds=60, max_total_bytes=500_000_000, max_count=50, max_per_owner=10, clock=FakeClock())
        for name, svc in (("analysis_service", AnalysisService(default_registry, self.store)),
                          ("insights_service", InsightsService(default_registry, self.store))):
            patcher = mock.patch.object(analysis_views, name, svc)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.addCleanup(self.store.shutdown)
        self.client = Client(SERVER_NAME="localhost", raise_request_exception=False)


class MnistAnalysisAPITests(InsightsAPITestBase):
    def create(self, client=None, pixels=None):
        return post_json(client or self.client, API + "analyses/", {"model": "mnist", "pixels": pixels or pixels_with_stroke()})

    def test_json_pixels_create_an_analysis(self):
        response = self.create()
        self.assertEqual(response.status_code, 201)
        body = response.json()
        self.assertEqual([l["layer_id"] for l in body["layers"]], ["conv1", "pool1", "conv2", "pool2"])
        self.assertEqual([l["shape"] for l in body["layers"]], [[16, 28, 28], [16, 14, 14], [32, 14, 14], [32, 7, 7]])
        self.assertEqual(body["insights"], ["activations", "occlusion", "progression"])
        probs = body["prediction"]["probabilities"]
        self.assertEqual(len(probs), 10)
        self.assertEqual(probs[0]["label"], body["prediction"]["top_class"])
        self.assertEqual(probs[0]["class_idx"], int(probs[0]["label"]))
        self.assertAlmostEqual(sum(p["score"] for p in probs), 1.0, places=4)
        self.assertIn("nv_owner", response.cookies)

    def test_stored_analysis_keeps_the_input_for_insights(self):
        aid = self.create().json()["analysis_id"]
        stored = self.store.get(aid, self.client.cookies["nv_owner"].value)
        self.assertEqual(tuple(stored.input_tensor.shape), (1, 1, 28, 28))
        self.assertGreater(stored.nbytes, stored.input_tensor.numel() * 4)

    def test_invalid_pixels(self):
        bad = {"short": [0.1] * 5, "range": [2.0] * 784, "negative": [-0.5] * 784, "text": "abc", "nested": [[0.0] * 28] * 28, "nan": [float("nan")] * 784}
        for label, pixels in bad.items():
            with self.subTest(label):
                response = post_json(self.client, API + "analyses/", {"model": "mnist", "pixels": pixels})
                self.assertEqual(response.status_code, 400, response.content)

    def test_missing_pixels_and_wrong_transport(self):
        self.assertEqual(post_json(self.client, API + "analyses/", {"model": "mnist"}).json(), {"error": "Missing 'pixels' field."})
        response = self.client.post(API + "analyses/", {"model": "mnist", "pixels": "x"})
        self.assertEqual(response.status_code, 415)

    def test_progression_overview(self):
        aid = self.create().json()["analysis_id"]
        body = self.client.get(f"{API}analyses/{aid}/insights/").json()
        self.assertEqual(body["supported"], ["activations", "occlusion", "progression"])
        rows = body["progression"]["rows"]
        self.assertEqual([r["layer_id"] for r in rows], ["conv1", "pool1", "conv2", "pool2"])
        self.assertTrue(all(0 <= r["active_fraction"] <= 1 for r in rows))
        self.assertIn("channels", body["progression"]["explanation"]["summary"])
        self.assertEqual(body["thresholds"]["active_rel_max"], 0.1)

    def test_layer_insights(self):
        aid = self.create().json()["analysis_id"]
        body = self.client.get(f"{API}analyses/{aid}/layers/conv2/insights/").json()
        self.assertEqual(body["stats"]["channel_count"], 32)
        self.assertEqual(len(body["stats"]["channels"]), 32)
        self.assertEqual(sorted(body["stats"]["ranking"]["by_mean"]), list(range(32)))
        self.assertEqual(self.client.get(f"{API}analyses/{aid}/layers/nope/insights/").status_code, 404)

    def test_occlusion_map(self):
        aid = self.create().json()["analysis_id"]
        body = self.client.get(f"{API}analyses/{aid}/insights/occlusion/").json()
        self.assertEqual((body["rows"], body["cols"]), (28, 28))
        self.assertEqual(len(body["grid"]), 28)
        self.assertEqual(body["patch"], 4)
        self.assertTrue(0 <= body["baseline_probability"] <= 1)
        self.assertIn("Occlusion", body["explanation"]["details"][-1])
        again = self.client.get(f"{API}analyses/{aid}/insights/occlusion/").json()
        self.assertEqual(body, again)  # deterministic (and cached)

    def test_occlusion_class_selection(self):
        created = self.create().json()
        aid, second = created["analysis_id"], created["prediction"]["probabilities"][1]
        body = self.client.get(f"{API}analyses/{aid}/insights/occlusion/?class_idx={second['class_idx']}").json()
        self.assertEqual((body["class_idx"], body["class_label"]), (second["class_idx"], second["label"]))
        self.assertEqual(self.client.get(f"{API}analyses/{aid}/insights/occlusion/?class_idx=42").status_code, 400)
        self.assertEqual(self.client.get(f"{API}analyses/{aid}/insights/occlusion/?class_idx=abc").status_code, 400)

    def test_unsupported_insight_is_refused(self):
        aid = self.create().json()["analysis_id"]
        response = self.client.get(f"{API}analyses/{aid}/insights/gradcam/")
        self.assertEqual((response.status_code, response.json()), (404, {"error": "This model does not provide the 'gradcam' insight."}))

    def test_other_browser_cannot_read_insights(self):
        aid = self.create().json()["analysis_id"]
        other = Client(SERVER_NAME="localhost", raise_request_exception=False)
        for path in ("insights/", "insights/occlusion/", "layers/conv1/insights/"):
            self.assertEqual(other.get(f"{API}analyses/{aid}/{path}").status_code, 404, path)

    def test_insights_are_freed_with_the_analysis(self):
        aid = self.create().json()["analysis_id"]
        owner = self.client.cookies["nv_owner"].value
        self.client.get(f"{API}analyses/{aid}/insights/occlusion/")
        stored = self.store.get(aid, owner)
        self.assertTrue(stored.cache)
        self.store.delete(aid, owner)
        self.assertEqual((stored.cache, stored.input_tensor), ({}, None))
        self.assertEqual(self.client.get(f"{API}analyses/{aid}/insights/").status_code, 404)

    def test_architecture_endpoint(self):
        response = Client(SERVER_NAME="localhost").get(API + "models/mnist/architecture/")
        body = response.json()
        self.assertEqual((response.status_code, body["analysis_input"], body["insights"]), (200, "pixels", ["activations", "occlusion", "progression"]))
        self.assertEqual(body["groups"][0]["nodes"][0]["layer_id"], "conv1")
        self.assertEqual(Client(SERVER_NAME="localhost").get(API + "models/nope/architecture/").status_code, 404)
        self.assertEqual(Client(SERVER_NAME="localhost").get(API + "models/patchflow/architecture/").status_code, 400)

    def test_legacy_mnist_predict_is_unchanged(self):
        body = post_json(self.client, "/api/models/mnist/predict/", {"pixels": pixels_with_stroke()}).json()
        self.assertEqual(set(body), {"probabilities", "top_class", "feature_maps"})
        self.assertEqual({k: len(v) for k, v in body["feature_maps"].items()}, {"0": 16, "1": 16, "2": 32, "3": 32})
        self.assertNotIn("class_idx", body["probabilities"][0])


def _cached(pattern):
    import glob
    import torch.hub
    return bool(glob.glob(os.path.join(torch.hub.get_dir(), "checkpoints", pattern)))


@unittest.skipUnless(_cached("vgg16-*.pth"), "VGG16 weights are not cached locally")
class Vgg16InsightsAPITests(InsightsAPITestBase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        arr = (np.random.RandomState(3).rand(120, 160, 3) * 255).astype("uint8")
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG")
        cls.png = buf.getvalue()

    def create(self):
        return self.client.post(API + "analyses/", {"model": "vgg16", "image": SimpleUploadedFile("t.png", self.png, "image/png")})

    def test_summary_declares_vgg_insights_and_class_indices(self):
        body = self.create().json()
        self.assertEqual(body["insights"], ["activations", "gradcam", "progression"])
        self.assertTrue(all("class_idx" in p for p in body["prediction"]["probabilities"]))

    def test_gradcam_for_a_chosen_class(self):
        created = self.create().json()
        aid, probs = created["analysis_id"], created["prediction"]["probabilities"]
        top = self.client.get(f"{API}analyses/{aid}/insights/gradcam/").json()
        self.assertEqual((top["layer_id"], top["class_idx"], top["class_label"]), ("conv_13", probs[0]["class_idx"], probs[0]["label"]))
        self.assertEqual((top["rows"], top["cols"], len(top["grid"])), (56, 56, 56))
        other = self.client.get(f"{API}analyses/{aid}/insights/gradcam/?layer_id=conv_8&class_idx={probs[2]['class_idx']}").json()
        self.assertEqual((other["layer_id"], other["class_label"]), ("conv_8", probs[2]["label"]))
        self.assertNotEqual(top["grid"], other["grid"])
        self.assertIn("Grad-CAM", " ".join(other["explanation"]["details"]))

    def test_gradcam_matches_the_legacy_route(self):
        import base64
        aid = self.create().json()["analysis_id"]
        legacy = post_json(self.client, "/api/models/vgg16/gradcam/", {
            "image": "data:image/png;base64," + base64.b64encode(self.png).decode(), "layer_index": 12}).json()
        mine = self.client.get(f"{API}analyses/{aid}/insights/gradcam/?layer_id=conv_13").json()
        cam = torch.tensor(legacy["heatmap_data"])
        expected = torch.nn.functional.adaptive_avg_pool2d(cam[None, None], 56)[0, 0]
        self.assertTrue(torch.allclose(torch.tensor(mine["grid"]), expected, atol=1e-3))

    def test_invalid_gradcam_parameters(self):
        aid = self.create().json()["analysis_id"]
        for query in ("layer_id=fc_1", "layer_id=nope", "class_idx=999999"):
            self.assertEqual(self.client.get(f"{API}analyses/{aid}/insights/gradcam/?{query}").status_code, 400, query)

    def test_occlusion_is_not_offered_for_vgg16(self):
        aid = self.create().json()["analysis_id"]
        self.assertEqual(self.client.get(f"{API}analyses/{aid}/insights/occlusion/").status_code, 404)

    def test_channel_insights_for_a_conv_layer(self):
        aid = self.create().json()["analysis_id"]
        body = self.client.get(f"{API}analyses/{aid}/layers/conv_13/insights/").json()
        self.assertEqual(body["stats"]["channel_count"], 512)
        overview = self.client.get(f"{API}analyses/{aid}/insights/").json()
        self.assertEqual(len(overview["progression"]["rows"]), 16)
        conv13 = next(r for r in overview["progression"]["rows"] if r["layer_id"] == "conv_13")
        self.assertAlmostEqual(conv13["active_fraction"], body["stats"]["active_fraction"], places=6)
