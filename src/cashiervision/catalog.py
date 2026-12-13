"""The produce catalog: every class the model knows, and where its images come from.

`configs/produce_catalog.csv` is the single source of truth. Each row says:

- label:           the internal class name the model predicts (snake_case)
- display_name:    what a cashier sees in the app
- category:        fruit or vegetable
- grocery_classes: Grocery Store Dataset fine classes that become this label
- fruits360_dir:   folder under data/raw/ (Fruits-360 studio photos), if any
- prompt_names:    plain-English names used to build CLIP text prompts
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CATALOG_PATH = PROJECT_ROOT / "configs" / "produce_catalog.csv"


@dataclass(frozen=True)
class CatalogEntry:
    label: str
    display_name: str
    category: str
    grocery_classes: tuple[str, ...]
    fruits360_dir: str | None
    prompt_names: tuple[str, ...]


def _split(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in value.split(";") if part.strip())


def load_catalog(path: Path = DEFAULT_CATALOG_PATH) -> list[CatalogEntry]:
    """Read the catalog and check it is internally consistent."""
    with Path(path).open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    entries = [
        CatalogEntry(
            label=row["label"].strip(),
            display_name=row["display_name"].strip(),
            category=row["category"].strip(),
            grocery_classes=_split(row["grocery_classes"]),
            fruits360_dir=row["fruits360_dir"].strip() or None,
            prompt_names=_split(row["prompt_names"]),
        )
        for row in rows
    ]

    labels = [entry.label for entry in entries]
    if len(labels) != len(set(labels)):
        raise ValueError("Catalog contains duplicate labels")
    grocery = [name for entry in entries for name in entry.grocery_classes]
    if len(grocery) != len(set(grocery)):
        raise ValueError("A Grocery Store class is mapped to more than one label")
    for entry in entries:
        if entry.category not in {"fruit", "vegetable"}:
            raise ValueError(f"{entry.label}: unknown category {entry.category!r}")
        if not entry.prompt_names:
            raise ValueError(f"{entry.label}: needs at least one prompt name")
        if not entry.grocery_classes and not entry.fruits360_dir:
            raise ValueError(f"{entry.label}: has no image source")
    return entries
