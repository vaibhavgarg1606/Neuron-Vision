import io
import json
import os
import threading
import time
from typing import Any, Dict
from unittest import mock

import torch
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client, SimpleTestCase, override_settings
from PIL import Image

from .adapters.base import AnalysisResult, ModelAdapter
from .analysis.store import AnalysisStore
from .api import analysis_views, views as legacy_views
from .explainability.layers import LayerInfo
from .registry.registry import ModelRegistry
from .services.analysis_service import AnalysisService
from .services.model_service import ModelService
from .test_analysis_store import FakeClock

# Django's test runner narrows ALLOWED_HOSTS to 'testserver'; these tests address the API as localhost.
_ALLOWED_HOSTS = override_settings(ALLOWED_HOSTS=["localhost", "testserver"])


def setUpModule():
    _ALLOWED_HOSTS.enable()


def tearDownModule():
    _ALLOWED_HOSTS.disable()


class FakeAnalysisAdapter(ModelAdapter):
    """Activations are a deterministic function of the image's red channel, so each analysis is identifiable."""

    supports_analysis = True

    def __init__(self, delay: float = 0.0, fail: bool = False) -> None:
        self.delay = delay
        self.fail = fail

    def get_layer_metadata(self):
        return [
            LayerInfo("conv_a", "a", gradcam_eligible=True, kind="conv", display_name="Conv A"),
            LayerInfo("fc_a", "b", kind="fc", display_name="FC A"),
        ]

    def analyze(self, image: Image.Image) -> AnalysisResult:
        if self.fail:
            raise RuntimeError("boom at C:\\secret\\path\\model.pth")
        if self.delay:
            time.sleep(self.delay)
        red = float(image.getpixel((0, 0))[0])
        conv = torch.stack([torch.full((8, 8), red) + torch.arange(64, dtype=torch.float32).reshape(8, 8) * (c + 1) for c in range(4)])
        fc = torch.full((10,), red) + torch.arange(10, dtype=torch.float32)
        return AnalysisResult(
            prediction={"top_class": f"red-{int(red)}", "confidence": 0.5, "probabilities": [{"label": f"red-{int(red)}", "score": 0.5}]},
            activations={"conv_a": conv, "fc_a": fc},
        )

    def predict(self, data: Any) -> Dict[str, Any]:
        image = data["image"]
        return {"image_type": type(image).__name__, "size": list(image.size) if hasattr(image, "size") else None,
                "fields": sorted(k for k in data if k != "image")}

    def get_features(self, data, layer_id=None):
        return {}


class PlainAdapter(ModelAdapter):
    def predict(self, data):
        return {}

    def get_features(self, data, layer_id=None):
        return {}


def png_bytes(color=(10, 20, 30), size=(16, 12), fmt="PNG") -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format=fmt)
    return buffer.getvalue()


def upload(color=(10, 20, 30), name="t.png", content_type="image/png", **kw) -> SimpleUploadedFile:
    return SimpleUploadedFile(name, png_bytes(color, **kw), content_type)


URL = "/api/v1/analyses/"


class AnalysisAPITestBase(SimpleTestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.registry = ModelRegistry()
        self.adapter = FakeAnalysisAdapter()
        self.registry.register("fake", self.adapter)
        self.registry.register("plain", PlainAdapter())
        self.store = AnalysisStore(ttl_seconds=60, max_total_bytes=50_000_000, max_count=100, max_per_owner=10, clock=self.clock)
        self.service = AnalysisService(self.registry, self.store)
        patcher = mock.patch.object(analysis_views, "analysis_service", self.service)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.store.shutdown)
        self.client = Client(SERVER_NAME="localhost", raise_request_exception=False)

    def create(self, client=None, color=(10, 20, 30), model="fake"):
        return (client or self.client).post(URL, {"model": model, "image": upload(color)})


class CreateAnalysisTests(AnalysisAPITestBase):
    def test_multipart_upload_creates_analysis(self):
        response = self.create(color=(77, 0, 0))
        self.assertEqual(response.status_code, 201)
        body = response.json()
        self.assertEqual(set(body), {"analysis_id", "model", "created_at", "expires_in_seconds", "prediction", "layers", "insights"})
        self.assertEqual(body["model"], "fake")
        self.assertEqual(body["prediction"]["top_class"], "red-77")
        self.assertEqual(body["expires_in_seconds"], 60)
        self.assertEqual(response["Location"], f"{URL}{body['analysis_id']}/")

    def test_no_feature_map_images_in_create_response(self):
        text = self.create().content.decode()
        self.assertNotIn("data:image", text)
        self.assertNotIn("base64", text)

    def test_layer_metadata_and_statistics(self):
        layers = self.create().json()["layers"]
        conv, fc = layers
        self.assertEqual((conv["layer_id"], conv["index"], conv["name"], conv["kind"]), ("conv_a", 0, "Conv A", "conv"))
        self.assertEqual((conv["shape"], conv["channels"], conv["gradcam_eligible"]), ([4, 8, 8], 4, True))
        self.assertEqual((fc["shape"], fc["channels"], fc["index"]), ([10], 1, 1))
        self.assertEqual(set(conv["stats"]), {"mean", "std", "min", "max", "sparsity"})
        self.assertAlmostEqual(conv["stats"]["min"], 10.0)  # red channel 10 + 0 offset
        self.assertEqual(conv["stats"]["sparsity"], 0.0)

    def test_owner_cookie_is_httponly_lax_and_scoped(self):
        cookie = self.create().cookies["nv_owner"]
        self.assertTrue(cookie["httponly"])
        self.assertEqual(cookie["samesite"], "Lax")
        self.assertEqual(cookie["path"], "/")
        self.assertGreaterEqual(len(cookie.value), 32)

    def test_cookie_not_reissued_for_returning_owner(self):
        self.create()
        self.assertNotIn("nv_owner", self.create().cookies)

    def test_missing_image(self):
        response = self.client.post(URL, {"model": "fake"})
        self.assertEqual((response.status_code, response.json()), (400, {"error": "Missing 'image' file field."}))

    def test_missing_model(self):
        response = self.client.post(URL, {"image": upload()})
        self.assertEqual((response.status_code, response.json()), (400, {"error": "Missing 'model' field."}))

    def test_unknown_model_is_404_and_unsupported_is_400(self):
        self.assertEqual(self.create(model="nope").status_code, 404)
        response = self.create(model="plain")
        self.assertEqual(response.status_code, 400)
        self.assertIn("does not support analyses", response.json()["error"])

    def test_json_body_is_rejected(self):
        response = self.client.post(URL, data=json.dumps({"model": "fake"}), content_type="application/json")
        self.assertEqual(response.status_code, 415)

    def test_invalid_file_type(self):
        for name, content_type, data in (
            ("t.txt", "text/plain", b"hello"),
            ("t.pdf", "application/pdf", b"%PDF-1.4"),
        ):
            with self.subTest(content_type=content_type):
                response = self.client.post(URL, {"model": "fake", "image": SimpleUploadedFile(name, data, content_type)})
                self.assertEqual(response.status_code, 415)

    def test_content_type_claim_is_not_trusted(self):
        response = self.client.post(URL, {"model": "fake", "image": SimpleUploadedFile("t.png", b"not an image", "image/png")})
        self.assertEqual((response.status_code, response.json()), (400, {"error": "Could not decode image."}))

    def test_unsupported_image_format(self):
        buffer = io.BytesIO()
        Image.new("RGB", (8, 8)).save(buffer, format="TIFF")
        response = self.client.post(URL, {"model": "fake", "image": SimpleUploadedFile("t.png", buffer.getvalue(), "image/png")})
        self.assertEqual(response.status_code, 415)

    def test_truncated_image(self):
        data = png_bytes(size=(64, 64))[:80]
        response = self.client.post(URL, {"model": "fake", "image": SimpleUploadedFile("t.png", data, "image/png")})
        self.assertEqual(response.status_code, 400)

    @override_settings(NV_UPLOAD_MAX_BYTES=1000)
    def test_oversized_file(self):
        big = SimpleUploadedFile("t.png", png_bytes(size=(256, 256)) + b"\0" * 2000, "image/png")
        response = self.client.post(URL, {"model": "fake", "image": big})
        self.assertEqual(response.status_code, 413)

    @override_settings(NV_UPLOAD_MAX_BYTES=1000)
    def test_oversized_declared_body_is_rejected_before_parsing(self):
        with mock.patch.object(analysis_views, "read_uploaded_image", wraps=analysis_views.read_uploaded_image):
            response = self.client.post(URL, {"model": "fake", "image": SimpleUploadedFile("t.png", b"x" * 200_000, "image/png")})
        self.assertEqual(response.status_code, 413)

    @override_settings(NV_UPLOAD_MAX_PIXELS=100)
    def test_pixel_limit(self):
        response = self.client.post(URL, {"model": "fake", "image": upload(size=(64, 64))})
        self.assertEqual((response.status_code, response.json()), (413, {"error": "Image dimensions too large."}))

    def test_other_formats_are_accepted(self):
        for fmt, ctype in (("JPEG", "image/jpeg"), ("WEBP", "image/webp"), ("BMP", "image/bmp"), ("GIF", "image/gif")):
            with self.subTest(fmt=fmt):
                response = self.client.post(URL, {"model": "fake", "image": SimpleUploadedFile("t", png_bytes(fmt=fmt), ctype)})
                self.assertEqual(response.status_code, 201, response.content)

    def test_rgba_and_palette_images_are_converted(self):
        buffer = io.BytesIO()
        Image.new("RGBA", (8, 8), (5, 6, 7, 128)).save(buffer, format="PNG")
        response = self.client.post(URL, {"model": "fake", "image": SimpleUploadedFile("t.png", buffer.getvalue(), "image/png")})
        self.assertEqual(response.status_code, 201)

    def test_analysis_too_large_for_budget_is_503(self):
        self.store._max_bytes = 10
        self.assertEqual(self.create().status_code, 503)


class ReadAnalysisTests(AnalysisAPITestBase):
    def setUp(self):
        super().setUp()
        self.aid = self.create(color=(40, 0, 0)).json()["analysis_id"]

    def test_get_summary_and_layers(self):
        summary = self.client.get(f"{URL}{self.aid}/").json()
        self.assertEqual(summary["analysis_id"], self.aid)
        layers = self.client.get(f"{URL}{self.aid}/layers/").json()
        self.assertEqual([l["layer_id"] for l in layers["layers"]], ["conv_a", "fc_a"])

    def test_feature_map_page(self):
        page = self.client.get(f"{URL}{self.aid}/layers/conv_a/feature-maps/?offset=1&limit=2").json()
        self.assertEqual((page["channels"], page["offset"], page["limit"], page["next_offset"]), (4, 1, 2, 3))
        self.assertEqual([m["channel"] for m in page["feature_maps"]], [1, 2])
        self.assertEqual(page["feature_maps"][0]["image_url"], f"{URL}{self.aid}/layers/conv_a/channels/1/image/")
        self.assertEqual(set(page["feature_maps"][0]["stats"]), {"min", "max", "mean"})

    def test_feature_map_last_page_has_no_next(self):
        page = self.client.get(f"{URL}{self.aid}/layers/conv_a/feature-maps/?offset=2&limit=16").json()
        self.assertEqual((len(page["feature_maps"]), page["next_offset"]), (2, None))

    def test_feature_map_defaults(self):
        page = self.client.get(f"{URL}{self.aid}/layers/conv_a/feature-maps/").json()
        self.assertEqual((page["offset"], page["limit"]), (0, 16))

    def test_invalid_pagination(self):
        for query in ("offset=-1", "offset=abc", "limit=0", "limit=65", "limit=1.5"):
            with self.subTest(query=query):
                self.assertEqual(self.client.get(f"{URL}{self.aid}/layers/conv_a/feature-maps/?{query}").status_code, 400)

    def test_binary_png_response(self):
        response = self.client.get(f"{URL}{self.aid}/layers/conv_a/channels/2/image/")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response["Content-Type"], "image/png")
        self.assertEqual(response["Cache-Control"], "private, max-age=300")
        self.assertIn("Cookie", response["Vary"])
        self.assertTrue(response.content.startswith(b"\x89PNG\r\n\x1a\n"))
        image = Image.open(io.BytesIO(response.content))
        self.assertEqual((image.format, image.mode, image.size), ("PNG", "L", (8, 8)))

    def test_vector_layer_png_is_padded_to_a_square(self):
        response = self.client.get(f"{URL}{self.aid}/layers/fc_a/channels/0/image/")
        self.assertEqual(Image.open(io.BytesIO(response.content)).size, (4, 4))

    def test_response_is_not_base64_or_json(self):
        response = self.client.get(f"{URL}{self.aid}/layers/conv_a/channels/0/image/")
        self.assertNotIn(b"base64", response.content[:64])
        with self.assertRaises(ValueError):
            json.loads(response.content)

    def test_invalid_ids(self):
        cases = {
            "analysis": f"{URL}nope/layers/",
            "analysis image": f"{URL}nope/layers/conv_a/channels/0/image/",
            "layer": f"{URL}{self.aid}/layers/nope/feature-maps/",
            "layer image": f"{URL}{self.aid}/layers/nope/channels/0/image/",
            "channel": f"{URL}{self.aid}/layers/conv_a/channels/4/image/",
            "vector channel": f"{URL}{self.aid}/layers/fc_a/channels/1/image/",
            "negative channel": f"{URL}{self.aid}/layers/conv_a/channels/-1/image/",
        }
        for label, url in cases.items():
            with self.subTest(label):
                self.assertEqual(self.client.get(url).status_code, 404)

    def test_error_bodies_are_uniform_json(self):
        self.assertEqual(self.client.get(f"{URL}nope/layers/").json(), {"error": "Analysis not found or expired."})
        self.assertEqual(self.client.get(f"{URL}{self.aid}/layers/x/feature-maps/").json(), {"error": "Layer not found in this analysis."})

    def test_delete_releases_and_then_404s(self):
        self.assertEqual(self.client.delete(f"{URL}{self.aid}/").status_code, 204)
        self.assertEqual(len(self.store), 0)
        self.assertEqual(self.client.get(f"{URL}{self.aid}/layers/").status_code, 404)
        self.assertEqual(self.client.delete(f"{URL}{self.aid}/").status_code, 404)

    def test_expired_analysis_is_gone_and_memory_released(self):
        self.clock.advance(61)
        self.assertEqual(self.client.get(f"{URL}{self.aid}/layers/").status_code, 404)
        self.assertEqual((len(self.store), self.store.total_bytes), (0, 0))

    def test_activity_keeps_analysis_alive(self):
        self.clock.advance(50)
        self.assertEqual(self.client.get(f"{URL}{self.aid}/layers/").status_code, 200)
        self.clock.advance(50)
        self.assertEqual(self.client.get(f"{URL}{self.aid}/layers/").status_code, 200)

    def test_wrong_http_methods(self):
        self.assertEqual(self.client.get(URL).status_code, 405)
        self.assertEqual(self.client.post(f"{URL}{self.aid}/layers/").status_code, 405)
        self.assertEqual(self.client.put(f"{URL}{self.aid}/").status_code, 405)


class IsolationTests(AnalysisAPITestBase):
    def test_other_browser_cannot_read_or_delete(self):
        aid = self.create(color=(40, 0, 0)).json()["analysis_id"]
        other = Client(SERVER_NAME="localhost", raise_request_exception=False)
        self.create(client=other, color=(200, 0, 0))  # other has a cookie and its own analysis
        for method, url in (
            ("get", f"{URL}{aid}/"),
            ("get", f"{URL}{aid}/layers/"),
            ("get", f"{URL}{aid}/layers/conv_a/feature-maps/"),
            ("get", f"{URL}{aid}/layers/conv_a/channels/0/image/"),
            ("delete", f"{URL}{aid}/"),
        ):
            with self.subTest(url=url, method=method):
                self.assertEqual(getattr(other, method)(url).status_code, 404)
        self.assertEqual(self.client.get(f"{URL}{aid}/layers/").status_code, 200)  # still there

    def test_cookieless_request_and_forged_cookie_cannot_read(self):
        aid = self.create().json()["analysis_id"]
        self.assertEqual(Client(SERVER_NAME="localhost").get(f"{URL}{aid}/layers/").status_code, 404)
        forged = Client(SERVER_NAME="localhost")
        forged.cookies["nv_owner"] = "A" * 43
        self.assertEqual(forged.get(f"{URL}{aid}/layers/").status_code, 404)
        malformed = Client(SERVER_NAME="localhost")
        malformed.cookies["nv_owner"] = "short"
        self.assertEqual(malformed.get(f"{URL}{aid}/layers/").status_code, 404)

    def test_separate_analyses_hold_separate_activations(self):
        a = self.create(color=(50, 0, 0)).json()["analysis_id"]
        b = self.create(color=(150, 0, 0)).json()["analysis_id"]
        self.assertNotEqual(a, b)
        tensors = {x: self.store.get(x, self.client.cookies["nv_owner"].value) for x in (a, b)}
        self.assertEqual(float(tensors[a].activations["conv_a"].min()), 50.0)
        self.assertEqual(float(tensors[b].activations["conv_a"].min()), 150.0)
        pa = self.client.get(f"{URL}{a}/layers/conv_a/channels/0/image/").content
        pb = self.client.get(f"{URL}{b}/layers/conv_a/channels/0/image/").content
        self.assertEqual(pa, pb)  # min-max normalised identically: same shape of data, different offsets
        self.assertNotEqual(self.client.get(f"{URL}{a}/layers/").json()["layers"][0]["stats"]["min"],
                            self.client.get(f"{URL}{b}/layers/").json()["layers"][0]["stats"]["min"])


class ConcurrencyTests(AnalysisAPITestBase):
    def test_simultaneous_requests_do_not_overwrite_each_other(self):
        self.adapter.delay = 0.02  # widen the window in which requests interleave
        results, errors = {}, []

        def worker(red: int) -> None:
            try:
                client = Client(SERVER_NAME="localhost", raise_request_exception=False)
                body = client.post(URL, {"model": "fake", "image": upload((red, 0, 0))}).json()
                aid = body["analysis_id"]
                layers = client.get(f"{URL}{aid}/layers/").json()["layers"]
                png = client.get(f"{URL}{aid}/layers/conv_a/channels/1/image/").content
                results[red] = (body["prediction"]["top_class"], layers[0]["stats"]["min"], len(png))
            except Exception as e:  # pragma: no cover - reported below
                errors.append(repr(e))

        reds = list(range(10, 90, 10))
        threads = [threading.Thread(target=worker, args=(r,)) for r in reds]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        self.assertEqual({r: (f"red-{r}", float(r)) for r in reds}, {r: v[:2] for r, v in results.items()})
        self.assertEqual(len(self.store), len(reds))


class ErrorHandlingTests(AnalysisAPITestBase):
    def test_internal_errors_do_not_leak_details(self):
        self.adapter.fail = True
        with self.assertLogs("visxai_api.api.analysis_views", level="ERROR"):
            response = self.create()
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json(), {"error": "Internal server error."})
        self.assertNotIn(b"secret", response.content)
        self.assertNotIn(b"Traceback", response.content)

    def test_failed_analysis_leaves_nothing_in_the_store(self):
        self.adapter.fail = True
        with self.assertLogs("visxai_api.api.analysis_views", level="ERROR"):
            self.create()
        self.assertEqual((len(self.store), self.store.total_bytes), (0, 0))


class LegacyRouteMultipartTests(SimpleTestCase):
    """The legacy /api/models/... routes keep JSON behaviour and additionally accept validated multipart images."""

    def setUp(self):
        registry = ModelRegistry()
        registry.register("fake", FakeAnalysisAdapter())
        patcher = mock.patch.object(legacy_views, "service", ModelService(registry))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.client = Client(SERVER_NAME="localhost", raise_request_exception=False)

    def test_multipart_image_is_decoded_for_the_adapter(self):
        response = self.client.post("/api/models/fake/predict/", {"image": upload(size=(20, 10)), "layer_index": "3"})
        self.assertEqual(response.json(), {"image_type": "Image", "size": [20, 10], "fields": ["layer_index"]})

    def test_json_base64_still_reaches_the_adapter_as_a_string(self):
        response = self.client.post("/api/models/fake/predict/", data=json.dumps({"image": "data:image/png;base64,AAAA"}),
                                    content_type="application/json")
        self.assertEqual(response.json()["image_type"], "str")

    def test_multipart_validation_errors_use_the_legacy_error_shape(self):
        response = self.client.post("/api/models/fake/predict/", {"image": SimpleUploadedFile("t.txt", b"hi", "text/plain")})
        self.assertEqual((response.status_code, response.json()), (415, {"error": "Unsupported file type: expected an image."}))

    def test_multipart_without_image_field_passes_other_fields(self):
        class Echo(FakeAnalysisAdapter):
            def predict(self, data):
                return {"fields": sorted(data)}
        registry = ModelRegistry()
        registry.register("echo", Echo())
        with mock.patch.object(legacy_views, "service", ModelService(registry)):
            response = self.client.post("/api/models/echo/predict/", {"a": "1"})
        self.assertEqual(response.json(), {"fields": ["a"]})


class JsonMnistFlowTests(SimpleTestCase):
    """MNIST keeps the numeric JSON transport (784 floats), unchanged."""

    def test_mnist_predict_json(self):
        from .infrastructure.config import mnist_weights_path
        if not os.path.exists(mnist_weights_path()):
            self.skipTest("MNIST weights not available")
        pixels = [0.0] * 784
        for r in range(4, 24):
            pixels[r * 28 + 13] = 1.0
        response = Client(SERVER_NAME="localhost").post(
            "/api/models/mnist/predict/", data=json.dumps({"pixels": pixels}), content_type="application/json")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(set(body), {"probabilities", "top_class", "feature_maps"})
        self.assertEqual({k: len(v) for k, v in body["feature_maps"].items()}, {"0": 16, "1": 16, "2": 32, "3": 32})

    def test_mnist_analysis_rejects_image_uploads(self):
        response = Client(SERVER_NAME="localhost").post(URL, {"model": "mnist", "image": upload()})
        self.assertEqual(response.status_code, 415)


def _cached_weights(pattern: str) -> bool:
    import glob
    import torch.hub
    return bool(glob.glob(os.path.join(torch.hub.get_dir(), "checkpoints", pattern)))


@__import__("unittest").skipUnless(_cached_weights("vgg16-*.pth"), "VGG16 weights are not cached locally")
class RealVGG16EquivalenceTests(SimpleTestCase):
    """The binary PNGs must be pixel-identical to the legacy Base64 feature maps for the same input."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        rs = __import__("numpy").random.RandomState(0)
        arr = (rs.rand(120, 160, 3) * 255).astype("uint8")
        buffer = io.BytesIO()
        Image.fromarray(arr).save(buffer, format="PNG")
        cls.png = buffer.getvalue()

    def test_png_endpoint_matches_legacy_base64_maps(self):
        import base64
        client = Client(SERVER_NAME="localhost", raise_request_exception=False)
        legacy = client.post("/api/models/vgg16/predict/", data=json.dumps(
            {"image": "data:image/png;base64," + base64.b64encode(self.png).decode()}), content_type="application/json").json()
        created = client.post(URL, {"model": "vgg16", "image": SimpleUploadedFile("t.png", self.png, "image/png")}).json()
        aid = created["analysis_id"]
        self.assertEqual(created["prediction"]["top_class"], legacy["top_class"])
        self.assertAlmostEqual(created["prediction"]["confidence"], legacy["probabilities"][0]["score"], places=6)
        self.assertEqual([l["layer_id"] for l in created["layers"]], list(legacy["feature_maps"]))
        for layer_id in ("conv_1", "conv_8", "conv_13", "fc_1", "fc_3"):
            legacy_maps = legacy["feature_maps"][layer_id]["maps"]
            for channel in range(min(3, len(legacy_maps))):
                served = client.get(f"{URL}{aid}/layers/{layer_id}/channels/{channel}/image/").content
                expected = base64.b64decode(legacy_maps[channel].split(",", 1)[1])
                self.assertEqual(served, expected, f"{layer_id}[{channel}] differs from the legacy rendering")
        total = {l["layer_id"]: l["channels"] for l in created["layers"]}
        self.assertEqual(total["conv_1"], legacy["feature_maps"]["conv_1"]["total"])

    def test_gradcam_multipart_matches_json(self):
        import base64
        client = Client(SERVER_NAME="localhost", raise_request_exception=False)
        via_json = client.post("/api/models/vgg16/gradcam/", data=json.dumps(
            {"image": "data:image/png;base64," + base64.b64encode(self.png).decode(), "layer_index": 2}), content_type="application/json").json()
        via_form = client.post("/api/models/vgg16/gradcam/", {"image": SimpleUploadedFile("t.png", self.png, "image/png"), "layer_index": "2"}).json()
        self.assertEqual(via_json["heatmap"], via_form["heatmap"])
        self.assertEqual(via_json["class_label"], via_form["class_label"])


@__import__("unittest").skipUnless(_cached_weights("resnet50-*.pth"), "ResNet50 weights are not cached locally")
class RealResNet50AnalysisTests(SimpleTestCase):
    def test_resnet50_analysis_exposes_its_four_blocks(self):
        client = Client(SERVER_NAME="localhost", raise_request_exception=False)
        body = client.post(URL, {"model": "resnet50", "image": upload(size=(64, 64))}).json()
        self.assertEqual([l["layer_id"] for l in body["layers"]], ["layer1", "layer2", "layer3", "layer4"])
        self.assertEqual([l["channels"] for l in body["layers"]], [256, 512, 1024, 2048])
        png = client.get(f"{URL}{body['analysis_id']}/layers/layer4/channels/2047/image/")
        self.assertEqual((png.status_code, png["Content-Type"]), (200, "image/png"))
