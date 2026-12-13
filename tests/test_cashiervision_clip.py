"""Tests for the CLIP-based classifier: catalog, augmentation, head, predictor helpers.

None of these tests download or run CLIP; they use small fake tensors.
"""

import random
import sys
import tempfile
import unittest
from pathlib import Path

import numpy
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

from cashiervision.augment import BackgroundBank, TrainAugment, composite_studio_image, studio_mask  # noqa: E402
from cashiervision.catalog import load_catalog  # noqa: E402
from cashiervision.clip_model import ModelBundle, ProduceHead  # noqa: E402
from cashiervision.plu import load_plu_mapping  # noqa: E402
from cashiervision.predictor import build_views, combine_views, confidence_level  # noqa: E402
from scripts.train_cashiervision import sample_weights  # noqa: E402


def studio_photo() -> Image.Image:
    """A red disc on a white background, like a Fruits-360 image."""
    image = Image.new("RGB", (100, 100), (255, 255, 255))
    for x in range(100):
        for y in range(100):
            if (x - 50) ** 2 + (y - 50) ** 2 < 30**2:
                image.putpixel((x, y), (200, 30, 30))
    return image


class CatalogTest(unittest.TestCase):
    def test_catalog_loads_and_is_consistent(self):
        catalog = load_catalog()
        self.assertGreaterEqual(len(catalog), 50)
        self.assertEqual(len({e.label for e in catalog}), len(catalog))

    def test_every_plu_row_belongs_to_a_catalog_label(self):
        labels = {e.label for e in load_catalog()}
        mapping = load_plu_mapping(PROJECT_ROOT / "data" / "plu_mapping.csv")
        self.assertFalse(set(mapping) - labels, "PLU rows for labels the model does not know")

    def test_duplicate_label_is_rejected(self):
        source = (PROJECT_ROOT / "configs" / "produce_catalog.csv").read_text().splitlines()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "catalog.csv"
            path.write_text("\n".join(source + [source[1].replace("Golden-Delicious", "Other")]))
            with self.assertRaises(ValueError):
                load_catalog(path)


class AugmentTest(unittest.TestCase):
    def test_studio_mask_separates_item_from_white_background(self):
        mask = studio_mask(studio_photo())
        self.assertGreater(mask.getpixel((50, 50)), 200)
        self.assertLess(mask.getpixel((3, 3)), 20)

    def test_composite_removes_the_white_background(self):
        rng = random.Random(0)
        out = composite_studio_image(studio_photo(), BackgroundBank(size=200), rng)
        self.assertEqual(out.size, (200, 200))
        white = (numpy.asarray(out).min(axis=2) > 245).mean()
        self.assertLess(white, 0.5)

    def test_train_augment_returns_square_rgb(self):
        augment = TrainAugment(BackgroundBank(size=160), size=128, seed=1)
        for source in ("fruits360", "grocery"):
            out = augment(studio_photo(), source)
            self.assertEqual(out.size, (128, 128))
            self.assertEqual(out.mode, "RGB")


class HeadTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.zero_shot = torch.nn.functional.normalize(torch.randn(4, 8), dim=1)

    def test_head_starts_as_zero_shot_classifier(self):
        head = ProduceHead(self.zero_shot, blend=0.0)
        features = self.zero_shot[[2, 0]]
        self.assertEqual(head(features).argmax(1).tolist(), [2, 0])

    def test_temperature_changes_confidence_not_ranking(self):
        head = ProduceHead(self.zero_shot, blend=0.3)
        features = torch.nn.functional.normalize(torch.randn(5, 8), dim=1)
        before = head(features)
        head.temperature.fill_(2.0)
        after = head(features)
        self.assertTrue(torch.equal(before.argmax(1), after.argmax(1)))
        self.assertTrue((after.softmax(1).max(1).values <= before.softmax(1).max(1).values + 1e-6).all())

    def test_bundle_round_trip(self):
        head = ProduceHead(self.zero_shot, blend=0.2)
        head.temperature.fill_(1.7)
        bundle = ModelBundle("arch", "tag", ["a", "b", "c", "d"], head.state_dict(), torch.zeros(3, 8))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            bundle.save(path)
            restored = ModelBundle.load(path).build_head()
        features = torch.randn(3, 8)
        self.assertTrue(torch.allclose(head(features), restored(features)))


class SampleWeightTest(unittest.TestCase):
    def test_each_class_gets_equal_total_weight(self):
        labels = torch.tensor([0, 0, 0, 0, 1, 1])
        sources = ["grocery", "grocery", "fruits360", "fruits360", "fruits360", "fruits360"]
        weights = sample_weights(labels, sources, 2, real_share=0.75)
        self.assertAlmostEqual(weights[labels == 0].sum().item(), weights[labels == 1].sum().item(), places=5)
        self.assertAlmostEqual((weights[:2].sum() / weights[:4].sum()).item(), 0.75, places=5)


class PredictorHelperTest(unittest.TestCase):
    def test_views_cover_whole_photo_and_zooms(self):
        views = build_views(Image.new("RGB", (400, 300)), "full")
        self.assertGreater(len(views), 5)
        self.assertEqual(len(build_views(Image.new("RGB", (400, 300)), "fast")), 1)

    def test_tiny_images_still_give_non_empty_views(self):
        for size in [(1, 1), (3, 500), (40, 30)]:
            views = build_views(Image.new("RGB", size), "full")
            self.assertTrue(all(min(v.size) >= 1 for v in views))

    def test_confident_views_dominate(self):
        probs = torch.tensor([[0.34, 0.33, 0.33], [0.05, 0.9, 0.05]])
        combined = combine_views(probs, torch.ones(2))
        self.assertEqual(combined.argmax().item(), 1)
        self.assertAlmostEqual(combined.sum().item(), 1.0, places=5)

    def test_non_produce_views_count_less(self):
        probs = torch.tensor([[0.9, 0.1], [0.1, 0.9]])
        combined = combine_views(probs, torch.tensor([0.01, 0.99]))
        self.assertEqual(combined.argmax().item(), 1)

    def test_confidence_levels(self):
        self.assertEqual(confidence_level(0.95)[0], "high")
        self.assertEqual(confidence_level(0.6)[0], "medium")
        self.assertEqual(confidence_level(0.2)[0], "low")


if __name__ == "__main__":
    unittest.main()
