"""Turn manifest images into cached CLIP feature vectors.

CLIP is frozen, so each (image, augmentation) pair only needs to go through it
once. View 0 of every image is the plain un-augmented photo; views 1..K are
random augmentations. Features are cached on disk as float16.
Augmentations draw from shared random generators across threads, so reruns
produce similar but not bit-identical augmented views.
"""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset

from .augment import BackgroundBank, TrainAugment, load_rgb


@dataclass(frozen=True)
class Sample:
    filepath: Path
    label: str
    split: str
    source: str


def read_samples(manifest: Path, project_root: Path) -> list[Sample]:
    with manifest.open(newline="", encoding="utf-8") as file:
        return [
            Sample(project_root / row["filepath"], row["label"], row["split"], row["source"])
            for row in csv.DictReader(file)
        ]


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ViewDataset(Dataset):
    """Yields (preprocessed tensor, index) for one augmentation view of every sample."""

    def __init__(self, samples, preprocess, view: int, background_paths, seed: int) -> None:
        self.samples = samples
        self.preprocess = preprocess
        self.view = view
        self.background_paths = background_paths
        self.seed = seed
        self._augment = None

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        image = load_rgb(sample.filepath)
        if self.view > 0:
            if self._augment is None:  # built on first use
                self._augment = TrainAugment(BackgroundBank(self.background_paths), seed=self.seed * 1000 + self.view * 37)
            image = self._augment(image, sample.source)
        return self.preprocess(image), index


def encode_view(encoder, samples, view: int, background_paths, seed: int, workers: int) -> torch.Tensor:
    """Encode one view of every sample. Images are loaded/augmented in a thread pool
    (PIL releases the GIL), which avoids multiprocessing start-up problems on macOS."""
    from concurrent.futures import ThreadPoolExecutor

    datasets = [ViewDataset(samples, encoder.preprocess, view, background_paths, seed + 7 * w) for w in range(workers)]
    out = torch.empty(len(samples), encoder.model.visual.output_dim, dtype=torch.float16)

    def load(index: int):
        return datasets[index % workers][index]

    batch_size = 64
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(samples), batch_size):
            items = list(pool.map(load, range(start, min(start + batch_size, len(samples)))))
            batch = torch.stack([tensor for tensor, _ in items])
            indices = torch.tensor([index for _, index in items])
            out[indices] = encoder.encode_tensors(batch).half()
    return out


def cached_features(
    encoder,
    samples: list[Sample],
    views: int,
    cache_dir: Path,
    tag: str,
    background_paths: list[Path],
    seed: int = 0,
    workers: int = 6,
) -> torch.Tensor:
    """Return a (views, num_samples, dim) tensor, computing and caching missing views."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256("\n".join(str(s.filepath) for s in samples).encode()).hexdigest()[:12]
    result = []
    for view in range(views):
        path = cache_dir / f"{tag}_{key}_seed{seed}_view{view}.pt"
        if path.exists():
            result.append(torch.load(path))
            continue
        print(f"  encoding {tag} view {view} ({len(samples)} images)", flush=True)
        features = encode_view(encoder, samples, view, background_paths, seed, workers)
        torch.save(features, path)
        result.append(features)
    return torch.stack(result)
