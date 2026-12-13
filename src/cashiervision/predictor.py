"""Turn a photo into ranked produce suggestions with PLU codes.

Real checkout photos rarely look like training photos: the item may be small,
off-centre, partly covered by a hand, or photographed from above or the side.
So instead of looking at one centre crop, the predictor looks at several views
of the same photo (the whole frame, zoomed-in crops, a mirrored copy) and
combines them, trusting confident views more than unsure ones.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
from PIL import Image, ImageOps

from .catalog import DEFAULT_CATALOG_PATH, PROJECT_ROOT, load_catalog
from .clip_model import ClipEncoder, ModelBundle, pick_device
from .plu import PLURecord, load_plu_mapping

DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "cashiervision_clip" / "model.pt"
DEFAULT_PLU_PATH = PROJECT_ROOT / "data" / "plu_mapping.csv"

HIGH_CONFIDENCE = 0.80
MEDIUM_CONFIDENCE = 0.50
PRODUCE_THRESHOLD = 0.25


@dataclass
class Suggestion:
    label: str
    display_name: str
    category: str
    confidence: float
    plu_codes: list[PLURecord]


@dataclass
class PredictionResult:
    suggestions: list[Suggestion]
    confidence_level: str  # high | medium | low
    message: str
    produce_score: float
    is_produce: bool
    views_used: int
    elapsed_ms: float
    extras: dict = field(default_factory=dict)


def confidence_level(confidence: float) -> tuple[str, str]:
    if confidence >= HIGH_CONFIDENCE:
        return "high", "High confidence. Confirm the PLU (size, variety, organic) before ringing up."
    if confidence >= MEDIUM_CONFIDENCE:
        return "medium", "Medium confidence. Check the top suggestions."
    return "low", "Low confidence. Verify the item manually."


def square_pad(image: Image.Image, fill=(124, 116, 104)) -> Image.Image:
    side = max(image.size)
    canvas = Image.new("RGB", (side, side), fill)
    canvas.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
    return canvas


def center_zoom(image: Image.Image, fraction: float) -> Image.Image:
    side = min(image.size) * fraction
    left, top = (image.width - side) / 2, (image.height - side) / 2
    return image.crop((round(left), round(top), round(left + side), round(top + side)))


def build_views(image: Image.Image, mode: str = "full") -> list[Image.Image]:
    """The set of looks at one photo. 'fast' is a single centre view."""
    image.thumbnail((1024, 1024))
    if min(image.size) < 96:  # tiny photos or focus boxes: enlarge so every crop has pixels
        scale = 96 / min(image.size)
        image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.BICUBIC)
    if mode == "fast":
        return [image]
    views = [image, square_pad(image), ImageOps.mirror(image)]
    views += [center_zoom(image, f) for f in (0.7, 0.5, 0.35)]
    # Off-centre zooms catch an item that is not in the middle of the frame.
    side = min(image.size) * 0.55
    for fx, fy in ((0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)):
        cx, cy = image.width * fx, image.height * fy
        left = min(max(cx - side / 2, 0), image.width - side)
        top = min(max(cy - side / 2, 0), image.height - side)
        views.append(image.crop((round(left), round(top), round(left + side), round(top + side))))
    return views


def combine_views(probabilities: torch.Tensor, produce: torch.Tensor, power: float = 1.0) -> torch.Tensor:
    """Average views, weighting each by how confident it is and how much it looks like produce."""
    confidence = probabilities.max(dim=1).values
    weights = (confidence ** power) * produce.clamp_min(1e-3)
    weights = weights / weights.sum()
    return (weights[:, None] * probabilities).sum(0)


class Predictor:
    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        plu_path: Path = DEFAULT_PLU_PATH,
        catalog_path: Path = DEFAULT_CATALOG_PATH,
        device: str | None = None,
    ) -> None:
        self.bundle = ModelBundle.load(Path(model_path))
        self.encoder = ClipEncoder(self.bundle.architecture, self.bundle.pretrained, pick_device(device))
        self.head = self.bundle.build_head()
        catalog = {entry.label: entry for entry in load_catalog(catalog_path)}
        missing = set(self.bundle.labels) - set(catalog)
        if missing:
            raise ValueError(f"Model labels missing from the catalog: {sorted(missing)}")
        self.catalog = [catalog[label] for label in self.bundle.labels]
        self.plu = load_plu_mapping(plu_path)

    @property
    def labels(self) -> list[str]:
        return self.bundle.labels

    @torch.no_grad()
    def view_probabilities(self, views: list[Image.Image]) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.encoder.encode_images(views)
        probabilities = self.head(features).softmax(dim=1)
        produce = (100 * features @ self.bundle.produce_check.T).softmax(dim=1)[:, 0]
        return probabilities, produce

    def predict(self, image: Image.Image, top_k: int = 5, mode: str = "full") -> PredictionResult:
        started = time.perf_counter()
        views = build_views(image.convert("RGB"), mode)
        probabilities, produce = self.view_probabilities(views)
        combined = combine_views(probabilities, produce) if len(views) > 1 else probabilities[0]
        produce_score = float(produce.max())

        values, indices = combined.topk(min(top_k, len(self.labels)))
        suggestions = []
        for value, index in zip(values.tolist(), indices.tolist()):
            entry = self.catalog[index]
            suggestions.append(
                Suggestion(
                    label=entry.label,
                    display_name=entry.display_name,
                    category=entry.category,
                    confidence=value,
                    plu_codes=self.plu.get(entry.label, []),
                )
            )

        level, message = confidence_level(suggestions[0].confidence)
        is_produce = produce_score >= PRODUCE_THRESHOLD
        if not is_produce:
            level = "low"
            message = "This doesn't look like loose fruit or vegetables. If it is, check the list below or retake the photo closer."
        return PredictionResult(
            suggestions=suggestions,
            confidence_level=level,
            message=message,
            produce_score=produce_score,
            is_produce=is_produce,
            views_used=len(views),
            elapsed_ms=(time.perf_counter() - started) * 1000,
        )
