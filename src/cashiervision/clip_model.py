"""CLIP image encoder plus a small trained classifier head.

How the classifier works, in plain terms:

1. A large pretrained CLIP model turns any photo into a list of numbers
   (a "feature vector") that captures what is in the photo. CLIP learned this
   from billions of internet photos, so it already copes with odd angles,
   hands, bags, shelves and bad lighting. We never change CLIP itself.
2. CLIP can also turn text such as "a photo of a lime" into a vector in the
   same space. Comparing the two gives a "zero-shot" guess with no training.
3. We train a small linear head on our own labelled produce photos.
4. The final score blends the trained head with the zero-shot guess, which
   keeps CLIP's robustness while learning our exact classes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch
from PIL import Image
from torch import nn

from .catalog import CatalogEntry

PROMPT_TEMPLATES = (
    "a photo of a {}, a type of produce.",
    "a photo of {} in a grocery store.",
    "a close-up photo of a {}.",
    "a photo of a hand holding a {}.",
    "a photo of {} on a checkout counter.",
)

# Used to warn when a photo does not seem to show fruit or vegetables at all.
PRODUCE_PROMPTS = (
    "a photo of fresh fruit.",
    "a photo of fresh vegetables.",
    "a photo of produce in a grocery store.",
    "a photo of a piece of fruit held in a hand.",
)
NOT_PRODUCE_PROMPTS = (
    "a photo of a person.",
    "a photo of a face.",
    "a photo of an animal.",
    "a photo of a carton of milk or juice.",
    "a photo of a packaged grocery product.",
    "a photo of a bottle.",
    "a photo of a room.",
    "a photo of a street.",
    "a screenshot of text.",
    "a photo of a car.",
    "a photo of a computer.",
    "a photo of an empty table.",
)


def pick_device(preferred: str | None = None) -> torch.device:
    if preferred:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class ClipEncoder:
    """Frozen OpenCLIP model: images and text in, unit-length feature vectors out."""

    def __init__(self, architecture: str, pretrained: str, device: torch.device | None = None) -> None:
        import open_clip

        self.architecture = architecture
        self.pretrained = pretrained
        self.device = device or pick_device()
        model, _, preprocess = open_clip.create_model_and_transforms(architecture, pretrained=pretrained)
        # Half precision is ~3x faster on Apple/NVIDIA GPUs with identical features (cosine > 0.9999).
        self.dtype = torch.float16 if self.device.type in {"mps", "cuda"} else torch.float32
        self.model = model.to(self.device, self.dtype).eval().requires_grad_(False)
        self.preprocess = preprocess
        self.tokenizer = open_clip.get_tokenizer(architecture)
        self.image_size = preprocess.transforms[0].size
        if isinstance(self.image_size, (tuple, list)):
            self.image_size = self.image_size[0]

    @torch.no_grad()
    def encode_tensors(self, batch: torch.Tensor) -> torch.Tensor:
        features = self.model.encode_image(batch.to(self.device, self.dtype)).float()
        return nn.functional.normalize(features, dim=-1).cpu()

    def encode_images(self, images: list[Image.Image], batch_size: int = 64) -> torch.Tensor:
        chunks = []
        for start in range(0, len(images), batch_size):
            batch = torch.stack([self.preprocess(image) for image in images[start : start + batch_size]])
            chunks.append(self.encode_tensors(batch))
        return torch.cat(chunks)

    @torch.no_grad()
    def encode_prompts(self, prompts: list[str]) -> torch.Tensor:
        """Average several prompts into one unit vector."""
        tokens = self.tokenizer(prompts).to(self.device)
        features = nn.functional.normalize(self.model.encode_text(tokens).float(), dim=-1).mean(0)
        return nn.functional.normalize(features, dim=0).cpu()

    def zero_shot_weights(self, catalog: list[CatalogEntry]) -> torch.Tensor:
        return torch.stack(
            [
                self.encode_prompts([t.format(name) for name in entry.prompt_names for t in PROMPT_TEMPLATES])
                for entry in catalog
            ]
        )

    def produce_check_weights(self) -> torch.Tensor:
        """Row 0 is 'produce'; the other rows are common non-produce subjects."""
        rows = [self.encode_prompts(list(PRODUCE_PROMPTS))]
        rows += [self.encode_prompts([prompt]) for prompt in NOT_PRODUCE_PROMPTS]
        return torch.stack(rows)


class ProduceHead(nn.Module):
    """Linear classifier on CLIP features, blended with CLIP's zero-shot scores."""

    def __init__(self, zero_shot: torch.Tensor, blend: float = 0.5, logit_scale: float = 30.0) -> None:
        super().__init__()
        num_classes, dim = zero_shot.shape
        self.linear = nn.Linear(dim, num_classes)
        with torch.no_grad():  # start from the zero-shot answer instead of random
            self.linear.weight.copy_(zero_shot * logit_scale)
            self.linear.bias.zero_()
        self.register_buffer("zero_shot", zero_shot.clone())
        self.register_buffer("blend", torch.tensor(float(blend)))
        self.register_buffer("zs_scale", torch.tensor(100.0))
        self.register_buffer("temperature", torch.tensor(1.0))

    def head_logits(self, features: torch.Tensor) -> torch.Tensor:
        return self.linear(features)

    def zero_shot_logits(self, features: torch.Tensor) -> torch.Tensor:
        return self.zs_scale * features @ self.zero_shot.T

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Calibrated logits; softmax of these gives the confidence shown to cashiers."""
        mixed = (1 - self.blend) * self.head_logits(features) + self.blend * self.zero_shot_logits(features)
        return mixed / self.temperature


@dataclass
class ModelBundle:
    """Everything needed to run the classifier, saved as one file."""

    architecture: str
    pretrained: str
    labels: list[str]
    head_state: dict
    produce_check: torch.Tensor
    config: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.__dict__, path)

    @classmethod
    def load(cls, path: Path) -> "ModelBundle":
        return cls(**torch.load(path, map_location="cpu", weights_only=False))

    def build_head(self) -> ProduceHead:
        zero_shot = self.head_state["zero_shot"]
        head = ProduceHead(zero_shot)
        head.load_state_dict(self.head_state)
        return head.eval()
