"""Image augmentation that makes training photos look like real checkout photos.

Two problems this solves:

1. Studio photos (Fruits-360) show one item on a pure white background. A model
   trained on them learns "white background" as part of the class. We cut the
   item out and paste it onto a random scene (store shelves, solid colours,
   gradients, noise) at a random size, position and rotation.
2. Real photos come from any angle, distance and lighting. We randomly crop,
   zoom, rotate, flip, tilt, blur and re-light every training image.

Hue is only nudged slightly: colour is the main clue that separates a red
pepper from a green one, or a lime from a lemon.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps
from torchvision import transforms

PHOTOMETRIC = transforms.Compose(
    [
        transforms.RandomApply([transforms.ColorJitter(0.35, 0.35, 0.25, 0.02)], p=0.85),
        transforms.RandomApply([transforms.GaussianBlur(9, sigma=(0.1, 2.0))], p=0.25),
        transforms.RandomGrayscale(p=0.02),
    ]
)


def load_rgb(path: str | Path) -> Image.Image:
    """Open any image the app accepts (JPEG, PNG, WebP, HEIC) upright and in RGB."""
    try:  # iPhone photos are HEIC; this registers the decoder once if installed.
        import pillow_heif

        pillow_heif.register_heif_opener()
    except ImportError:
        pass
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def studio_mask(image: Image.Image, threshold: int = 232) -> Image.Image:
    """Return a soft alpha mask that is 255 on the item and 0 on the white background."""
    pixels = np.asarray(image.convert("RGB"), dtype=np.int16)
    foreground = (pixels.min(axis=2) < threshold).astype(np.uint8) * 255
    mask = Image.fromarray(foreground, mode="L")
    # Close small holes (shiny highlights) and soften the cut-out edge.
    mask = mask.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3))
    return mask.filter(ImageFilter.GaussianBlur(1.2))


def synthetic_background(size: int, rng: random.Random) -> Image.Image:
    kind = rng.random()
    if kind < 0.35:  # flat counter / belt / tray colour
        colour = tuple(rng.randint(20, 235) for _ in range(3))
        return Image.new("RGB", (size, size), colour)
    if kind < 0.7:  # lighting gradient
        a = np.array([rng.randint(0, 255) for _ in range(3)], dtype=np.float32)
        b = np.array([rng.randint(0, 255) for _ in range(3)], dtype=np.float32)
        t = np.linspace(0, 1, size, dtype=np.float32)[:, None, None]
        grid = (a * (1 - t) + b * t).repeat(size, axis=1)
        image = Image.fromarray(grid.astype(np.uint8))
        return image.rotate(rng.uniform(0, 360), resample=Image.BILINEAR, expand=False, fillcolor=tuple(a.astype(int)))
    # textured noise (fabric, wood, plastic bag)
    base = np.random.default_rng(rng.randint(0, 2**31)).integers(0, 255, (size // 8, size // 8, 3), dtype=np.uint8)
    image = Image.fromarray(base).resize((size, size), Image.BICUBIC)
    return image.filter(ImageFilter.GaussianBlur(rng.uniform(0, 3)))


class BackgroundBank:
    """Random backgrounds: real store scenes when available, otherwise synthetic ones."""

    def __init__(self, paths: list[Path] | None = None, size: int = 320) -> None:
        self.paths = list(paths or [])
        self.size = size
        self._cache: dict[Path, Image.Image] = {}

    def sample(self, rng: random.Random) -> Image.Image:
        if self.paths and rng.random() < 0.6:
            path = rng.choice(self.paths)
            if path not in self._cache:
                image = load_rgb(path)
                image.thumbnail((640, 640))
                self._cache[path] = image
            image = self._cache[path]
            crop = rng.uniform(0.4, 1.0) * min(image.size)
            left = rng.uniform(0, image.width - crop)
            top = rng.uniform(0, image.height - crop)
            return image.crop((left, top, left + crop, top + crop)).resize((self.size, self.size), Image.BILINEAR)
        return synthetic_background(self.size, rng)


def composite_studio_image(image: Image.Image, bank: BackgroundBank, rng: random.Random) -> Image.Image:
    """Cut the item out of a white-background photo and place it into a random scene."""
    canvas = bank.sample(rng)
    mask = studio_mask(image)
    bbox = mask.getbbox()
    if bbox is None:
        return canvas
    item, mask = image.crop(bbox), mask.crop(bbox)

    angle = rng.uniform(0, 360)
    item = item.rotate(angle, resample=Image.BICUBIC, expand=True)
    mask = mask.rotate(angle, resample=Image.BICUBIC, expand=True)

    # Items fill anywhere from a fifth to nearly all of the frame.
    target = rng.uniform(0.22, 0.95) * canvas.width
    scale = target / max(item.size)
    new_size = (max(8, round(item.width * scale)), max(8, round(item.height * scale)))
    item, mask = item.resize(new_size, Image.BICUBIC), mask.resize(new_size, Image.BICUBIC)

    max_x, max_y = canvas.width - item.width, canvas.height - item.height
    x = rng.randint(min(0, max_x), max(0, max_x))
    y = rng.randint(min(0, max_y), max(0, max_y))

    if rng.random() < 0.5:  # soft contact shadow
        shadow = Image.new("RGB", item.size, (0, 0, 0))
        shadow_mask = mask.filter(ImageFilter.GaussianBlur(6)).point(lambda v: int(v * 0.45))
        canvas.paste(shadow, (x + rng.randint(2, 10), y + rng.randint(2, 10)), shadow_mask)
    canvas.paste(item, (x, y), mask)
    return canvas


class TrainAugment:
    """Turn one training image into a new random view, ready for the CLIP preprocessor."""

    def __init__(self, bank: BackgroundBank, size: int = 224, seed: int = 0) -> None:
        self.bank = bank
        self.size = size
        self.rng = random.Random(seed)
        self.geometry = transforms.Compose(
            [
                transforms.RandomResizedCrop(size, scale=(0.3, 1.0), ratio=(0.75, 1.333)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(p=0.2),
                transforms.RandomApply([transforms.RandomRotation(35)], p=0.5),
                transforms.RandomPerspective(distortion_scale=0.25, p=0.3),
            ]
        )

    def __call__(self, image: Image.Image, source: str) -> Image.Image:
        if source == "fruits360":
            image = composite_studio_image(image, self.bank, self.rng)
        image = self.geometry(image)
        return PHOTOMETRIC(image)
