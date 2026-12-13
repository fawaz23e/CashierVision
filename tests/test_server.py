"""Tests for the web API, using a fake predictor so no model is needed."""

import io
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "app"))

from fastapi.testclient import TestClient  # noqa: E402

import server  # noqa: E402
from cashiervision.catalog import load_catalog  # noqa: E402
from cashiervision.plu import load_plu_mapping  # noqa: E402
from cashiervision.predictor import PredictionResult, Suggestion  # noqa: E402


class FakePredictor:
    def __init__(self):
        self.catalog = load_catalog()
        self.labels = [e.label for e in self.catalog]
        self.plu = load_plu_mapping(PROJECT_ROOT / "data" / "plu_mapping.csv")
        self.bundle = SimpleNamespace(architecture="fake", pretrained="none", metrics={})
        self.encoder = SimpleNamespace(device="cpu")
        self.calls = []

    def predict(self, image, top_k=5, mode="full"):
        self.calls.append((image.size, mode))
        entry = next(e for e in self.catalog if e.label == "banana")
        top = Suggestion(entry.label, entry.display_name, entry.category, 0.91, self.plu["banana"])
        rest = [Suggestion(e.label, e.display_name, e.category, 0.02, []) for e in self.catalog[:4]]
        return PredictionResult([top, *rest], "high", "ok", 0.9, True, 11, 12.0)


def jpeg_bytes(size=(320, 240)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, (230, 200, 40)).save(buffer, format="JPEG")
    return buffer.getvalue()


class ServerTest(unittest.TestCase):
    def setUp(self):
        self.fake = FakePredictor()
        self.original = server.load_predictor
        server.load_predictor = lambda: self.fake
        self.client = TestClient(server.app).__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        server.load_predictor = self.original

    def test_index_and_static_files_are_served(self):
        self.assertIn("CashierVision", self.client.get("/").text)
        self.assertEqual(self.client.get("/static/app.js").status_code, 200)
        self.assertEqual(self.client.get("/static/styles.css").status_code, 200)

    def test_health_and_catalog(self):
        self.assertEqual(self.client.get("/api/health").json()["classes"], len(self.fake.labels))
        catalog = self.client.get("/api/catalog").json()
        banana = next(item for item in catalog if item["label"] == "banana")
        self.assertIn("4011", [r["plu_code"] for r in banana["plu_codes"]])

    def test_predict_returns_suggestions_with_plu(self):
        response = self.client.post("/api/predict", content=jpeg_bytes())
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["suggestions"][0]["label"], "banana")
        self.assertEqual(body["suggestions"][0]["plu_codes"][0]["plu_code"], "4011")
        self.assertEqual(body["image_size"], [320, 240])
        self.assertNotIn("preview", body)

    def test_crop_is_applied_before_prediction(self):
        self.client.post("/api/predict?crop=0.25,0.25,0.5,0.5", content=jpeg_bytes((400, 200)))
        self.assertEqual(self.fake.calls[-1][0], (200, 100))

    def test_out_of_range_crop_is_clamped(self):
        response = self.client.post("/api/predict?crop=0.9,0.9,5,5", content=jpeg_bytes((400, 200)))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.fake.calls[-1][0], (40, 20))

    def test_preview_is_returned_on_request(self):
        body = self.client.post("/api/predict?preview=true", content=jpeg_bytes()).json()
        self.assertTrue(body["preview"].startswith("data:image/jpeg;base64,"))

    def test_bad_uploads_are_rejected_cleanly(self):
        self.assertEqual(self.client.post("/api/predict", content=b"").status_code, 400)
        self.assertEqual(self.client.post("/api/predict", content=b"not an image").status_code, 415)
        self.assertEqual(self.client.post("/api/predict?crop=a,b", content=jpeg_bytes()).status_code, 400)
        self.assertEqual(self.client.post("/api/predict?mode=slow", content=jpeg_bytes()).status_code, 422)

    def test_sample_paths_cannot_escape_the_dataset(self):
        self.assertEqual(self.client.get("/api/samples/../../../README.md").status_code, 404)
        self.assertEqual(self.client.get("/api/samples/..%2F..%2Ftrain.txt").status_code, 404)


if __name__ == "__main__":
    unittest.main()
