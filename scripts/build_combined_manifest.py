"""Build one manifest that combines real store photos and studio photos.

Sources:

- Grocery Store Dataset (real, hand-held phone photos taken in stores, many
  angles, hands, shelves, bags). We keep its official train/val/test split.
  Its test split is our headline "real-world" benchmark and is never trained on.
- Fruits-360 (studio photos, white background, 100x100). These go to train and
  val only (split from the existing manifest). Studio test scores say nothing
  about checkout photos, so studio images never enter the test split.

Output columns: filepath,label,split,source
"""

from __future__ import annotations

import argparse
import collections
import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cashiervision.catalog import load_catalog  # noqa: E402

GROCERY_ROOT = Path("data/GroceryStoreDataset-master/dataset")
FRUITS360_MANIFEST = Path("data/processed/manifest.csv")


def grocery_rows(catalog) -> list[dict]:
    root = PROJECT_ROOT / GROCERY_ROOT
    with (root / "classes.csv").open(newline="", encoding="utf-8") as file:
        id_to_name = {
            int(row["Class ID (int)"]): row["Class Name (str)"].strip()
            for row in csv.DictReader(file)
        }
    name_to_label = {name: entry.label for entry in catalog for name in entry.grocery_classes}
    unknown = set(name_to_label) - set(id_to_name.values())
    if unknown:
        raise SystemExit(f"Catalog names not found in classes.csv: {sorted(unknown)}")

    rows = []
    for split in ("train", "val", "test"):
        for line in (root / f"{split}.txt").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            relative_path, fine_id, _coarse_id = (part.strip() for part in line.split(","))
            label = name_to_label.get(id_to_name[int(fine_id)])
            if label is None:
                continue  # packaged goods and unmapped classes
            image_path = GROCERY_ROOT / relative_path.lstrip("/")
            if not (PROJECT_ROOT / image_path).is_file():
                raise SystemExit(f"Missing image listed in {split}.txt: {image_path}")
            rows.append({"filepath": image_path.as_posix(), "label": label, "split": split, "source": "grocery"})
    return rows


def fruits360_rows(catalog) -> list[dict]:
    dir_to_label = {entry.fruits360_dir: entry.label for entry in catalog if entry.fruits360_dir}
    rows = []
    with (PROJECT_ROOT / FRUITS360_MANIFEST).open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            label = dir_to_label.get(row["label"])
            if label is None:
                continue
            split = "val" if row["split"] == "val" else "train"  # studio "test" joins train
            rows.append({"filepath": row["filepath"], "label": label, "split": split, "source": "fruits360"})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "data/processed/combined_manifest.csv")
    args = parser.parse_args()

    catalog = load_catalog()
    rows = grocery_rows(catalog) + fruits360_rows(catalog)
    labels = {entry.label for entry in catalog}
    missing = labels - {row["label"] for row in rows if row["split"] == "train"}
    if missing:
        raise SystemExit(f"Labels with no training images: {sorted(missing)}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["filepath", "label", "split", "source"])
        writer.writeheader()
        writer.writerows(rows)

    counts = collections.Counter((row["source"], row["split"]) for row in rows)
    print(f"Wrote {len(rows)} rows for {len(labels)} labels to {args.output}")
    for (source, split), count in sorted(counts.items()):
        print(f"  {source:10s} {split:5s} {count}")


if __name__ == "__main__":
    main()
