"""Fast API smoke tests (MNIST only, one real inference). Run: python manage.py test visxai_api.test_smoke"""
from .test_insights import API, InsightsAPITestBase, pixels_with_stroke, post_json


class ApiSmokeTests(InsightsAPITestBase):
    def test_architecture_endpoint_shape(self):
        response = self.client.get(API + "models/mnist/architecture/")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        for key in ("model", "input_shape", "groups", "insights"):
            self.assertIn(key, body)
        self.assertEqual(body["model"], "mnist")
        self.assertTrue(body["groups"] and all(g["nodes"] for g in body["groups"]))

    def test_invalid_requests_are_rejected(self):
        self.assertEqual(self.client.get(API + "models/nope/architecture/").status_code, 404)
        self.assertEqual(post_json(self.client, API + "analyses/", {"model": "mnist"}).status_code, 400)
        self.assertEqual(post_json(self.client, API + "analyses/", {"model": "mnist", "pixels": [0.0] * 3}).status_code, 400)
        self.assertEqual(self.client.get(API + "analyses/does-not-exist/layers/").status_code, 404)

    def test_analysis_lifecycle(self):
        created = post_json(self.client, API + "analyses/", {"model": "mnist", "pixels": pixels_with_stroke()})
        self.assertEqual(created.status_code, 201)
        body = created.json()
        aid = body["analysis_id"]
        self.assertEqual(len(body["prediction"]["probabilities"]), 10)

        page = self.client.get(f"{API}analyses/{aid}/layers/conv1/feature-maps/?limit=2")
        self.assertEqual(page.status_code, 200)
        data = page.json()
        self.assertEqual((data["channels"], len(data["feature_maps"])), (16, 2))

        image = self.client.get(data["feature_maps"][0]["image_url"])
        self.assertEqual((image.status_code, image["Content-Type"]), (200, "image/png"))
        self.assertTrue(image.content.startswith(b"\x89PNG"))

        self.assertEqual(self.client.delete(f"{API}analyses/{aid}/").status_code, 204)
        self.assertEqual(self.client.get(f"{API}analyses/{aid}/layers/").status_code, 404)
