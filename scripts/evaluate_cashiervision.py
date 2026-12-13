"""Evaluate the trained CashierVision model on photos it has never seen.

Reports, for the chosen split (default: the Grocery Store test split, real
in-store photos taken separately from the training photos):

1. Top-1 / top-3 accuracy, single view vs. multi-view (the app's default).
2. "Type-level" accuracy: a Gala apple called a Pink Lady apple still counts as
   an apple. Useful because cashiers then only pick the variety.
3. Stress tests that mimic awkward checkout photos: rotated, upside down,
   zoomed out so the item is small and off-centre in a cluttered scene, tilted
   perspective, dim lighting, motion blur.
4. Phone photos in data/external/ (user's own photos).
5. Produce check: how often packaged goods are flagged as "not produce" and
   how often real produce is wrongly flagged.

Example:
    python3 scripts/evaluate_cashiervision.py               # test split, full report
    python3 scripts/evaluate_cashiervision.py --split val   # tune on validation
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import sys
import time
from pathlib import Path

import torch
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cashiervision.augment import BackgroundBank, load_rgb  # noqa: E402
from cashiervision.features import read_samples  # noqa: E402
from cashiervision.predictor import PRODUCE_THRESHOLD, Predictor, build_views, combine_views  # noqa: E402

PACKAGES = PROJECT_ROOT / "data/GroceryStoreDataset-master/dataset"


def coarse(label: str) -> str:
    """apple_gala -> apple, pepper_red -> pepper; other labels stay as they are."""
    prefix = label.split("_")[0]
    return prefix if prefix in {"apple", "pear", "pepper", "potato", "tomato", "onion", "melon"} else label


# ---------------------------------------------------------------- stress conditions
def zoomed_out(image: Image.Image, rng: random.Random, bank: BackgroundBank) -> Image.Image:
    """Shrink the photo to ~35-55% of the frame and drop it off-centre into a store scene."""
    canvas = bank.sample(rng).resize((900, 900))
    item = image.copy()
    item.thumbnail((round(900 * rng.uniform(0.35, 0.55)),) * 2)
    x = rng.randint(0, 900 - item.width)
    y = rng.randint(0, 900 - item.height)
    canvas.paste(item, (x, y))
    return canvas


def perspective(image: Image.Image, rng: random.Random) -> Image.Image:
    w, h = image.size
    d = 0.22
    src = [(0, 0), (w, 0), (w, h), (0, h)]
    dst = [(rng.uniform(0, d) * w, rng.uniform(0, d) * h), (w - rng.uniform(0, d) * w, rng.uniform(0, d) * h),
           (w - rng.uniform(0, d) * w, h - rng.uniform(0, d) * h), (rng.uniform(0, d) * w, h - rng.uniform(0, d) * h)]
    from torchvision.transforms.functional import perspective as tv_perspective

    return tv_perspective(image, dst, src, fill=[90, 90, 90])


CONDITIONS = {
    "rotated_90": lambda im, rng, bank: im.rotate(90, expand=True),
    "upside_down": lambda im, rng, bank: im.rotate(180),
    "zoomed_out_off_centre": zoomed_out,
    "tilted_perspective": lambda im, rng, bank: perspective(im, rng),
    "dim_light": lambda im, rng, bank: ImageEnhance.Brightness(im).enhance(0.35),
    "motion_blur": lambda im, rng, bank: im.filter(ImageFilter.BoxBlur(4)),
}


# ---------------------------------------------------------------- scoring helpers
def view_probs(predictor: Predictor, image: Image.Image, mode: str):
    views = build_views(image, mode)
    return predictor.view_probabilities(views)


def score(predictions: list[torch.Tensor], truths: list[int], labels: list[str]) -> dict:
    stacked = torch.stack(predictions)
    top = stacked.topk(3, dim=1).indices
    truth = torch.tensor(truths)
    hit = top.eq(truth[:, None])
    coarse_hit = [coarse(labels[p]) == coarse(labels[t]) for p, t in zip(top[:, 0].tolist(), truths)]
    return {
        "images": len(truths),
        "top1": round(hit[:, 0].float().mean().item(), 4),
        "top3": round(hit.any(1).float().mean().item(), 4),
        "type_top1": round(sum(coarse_hit) / len(coarse_hit), 4),
    }


AGGREGATORS = {
    "mean": lambda p, q: p.mean(0),
    "produce_weighted_mean": lambda p, q: combine_views(p, q, power=0.0),
    "conf_power_1": lambda p, q: combine_views(p, q, power=1.0),
    "conf_power_4": lambda p, q: combine_views(p, q, power=4.0),
    "conf_power_8": lambda p, q: combine_views(p, q, power=8.0),
    "most_confident_view": lambda p, q: p[p.max(1).values.argmax()],
}


APP_AGGREGATOR = "conf_power_1"  # must match predictor.combine_views defaults


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "data/processed/combined_manifest.csv")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--stress-stride", type=int, default=3, help="use every Nth image for stress tests")
    parser.add_argument("--skip-stress", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--save-to-model", action="store_true", help="store the summary inside the model bundle")
    args = parser.parse_args()
    output = args.output or PROJECT_ROOT / f"reports/cashiervision_eval_{args.split}.json"

    started = time.time()
    predictor = Predictor()
    labels = predictor.labels
    index = {label: i for i, label in enumerate(labels)}
    samples = [s for s in read_samples(args.manifest, PROJECT_ROOT) if s.source == "grocery" and s.split == args.split]
    print(f"Evaluating {len(samples)} real store photos ({args.split} split)")

    report: dict = {"split": args.split, "model": f"{predictor.bundle.architecture}/{predictor.bundle.pretrained}"}

    # 1-2. clean accuracy, single view vs multi-view (several ways to combine views)
    single, multi = [], {name: [] for name in AGGREGATORS}
    truths, produce_scores = [], []
    for n, sample in enumerate(samples, 1):
        image = load_rgb(sample.filepath)
        probs, produce = view_probs(predictor, image, "full")
        single.append(probs[0])
        for name, aggregate in AGGREGATORS.items():
            multi[name].append(aggregate(probs, produce))
        truths.append(index[sample.label])
        produce_scores.append(float(produce.max()))
        if n % 200 == 0:
            print(f"  {n}/{len(samples)}", flush=True)
    report["single_view"] = score(single, truths, labels)
    report["multi_view"] = {name: score(preds, truths, labels) for name, preds in multi.items()}
    report["app_default"] = report["multi_view"][APP_AGGREGATOR]
    print(f"Single view: {report['single_view']}")
    for name, result in report["multi_view"].items():
        print(f"Multi-view [{name}]: {result}")

    # per-class accuracy and most common confusions (app default)
    chosen = torch.stack(multi[APP_AGGREGATOR]).argmax(1).tolist()
    per_class = collections.defaultdict(lambda: [0, 0])
    confusions = collections.Counter()
    for predicted, truth in zip(chosen, truths):
        per_class[labels[truth]][1] += 1
        per_class[labels[truth]][0] += predicted == truth
        if predicted != truth:
            confusions[(labels[truth], labels[predicted])] += 1
    report["per_class_top1"] = {k: round(c / t, 3) for k, (c, t) in sorted(per_class.items())}
    report["top_confusions"] = [{"true": a, "predicted": b, "count": c} for (a, b), c in confusions.most_common(15)]
    save_confusion_figure(chosen, truths, labels, PROJECT_ROOT / f"reports/figures/confusion_matrix_{args.split}.png")

    # 3. stress tests
    if not args.skip_stress:
        rng = random.Random(0)
        bank = BackgroundBank(sorted((PACKAGES / "test/Packages").glob("**/*.jpg")), size=900)
        subset = samples[:: args.stress_stride]
        report["stress"] = {}
        for name, transform in CONDITIONS.items():
            preds_single, preds_multi, t = [], {agg: [] for agg in AGGREGATORS}, []
            for sample in subset:
                image = transform(load_rgb(sample.filepath), rng, bank)
                probs, produce = view_probs(predictor, image, "full")
                preds_single.append(probs[0])
                for agg, aggregate in AGGREGATORS.items():
                    preds_multi[agg].append(aggregate(probs, produce))
                t.append(index[sample.label])
            multi_scores = {agg: score(preds, t, labels) for agg, preds in preds_multi.items()}
            report["stress"][name] = {"single_view": score(preds_single, t, labels), "multi_view": multi_scores[APP_AGGREGATOR], "all_aggregators": multi_scores}
            print(f"Stress [{name}]: single {report['stress'][name]['single_view']['top1']:.3f} | "
                  + " ".join(f"{agg} {r['top1']:.3f}" for agg, r in multi_scores.items()), flush=True)

    # 4. user's phone photos
    phone = []
    for path in sorted((PROJECT_ROOT / "data/external").glob("*.jpg")):
        result = predictor.predict(load_rgb(path))
        phone.append({"file": path.name, "top": [(s.label, round(s.confidence, 3)) for s in result.suggestions[:3]]})
        print(f"Phone photo {path.name}: {phone[-1]['top']}")
    report["phone_photos"] = phone

    # 5. produce check
    packages = sorted((PACKAGES / args.split / "Packages").glob("**/*.jpg"))[::4]
    flagged = 0
    for path in packages:
        _, produce = view_probs(predictor, load_rgb(path), "full")
        flagged += float(produce.max()) < PRODUCE_THRESHOLD
    report["produce_check"] = {
        "packaged_goods_flagged": round(flagged / max(1, len(packages)), 3),
        "packaged_images": len(packages),
        "real_produce_wrongly_flagged": round(sum(s < PRODUCE_THRESHOLD for s in produce_scores) / len(produce_scores), 4),
    }
    print(f"Produce check: {report['produce_check']}")

    report["seconds"] = round(time.time() - started)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2))
    print(f"Saved {output}")

    if args.save_to_model and args.split == "test":
        bundle = predictor.bundle
        bundle.metrics["test_summary"] = {
            "real_photo_top1": report["app_default"]["top1"],
            "real_photo_top3": report["app_default"]["top3"],
            "type_top1": report["app_default"]["type_top1"],
            "test_images": report["app_default"]["images"],
        }
        from cashiervision.predictor import DEFAULT_MODEL_PATH

        bundle.save(DEFAULT_MODEL_PATH)
        print("Stored test summary in the model bundle")


def save_confusion_figure(predicted, truths, labels, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(labels)
    matrix = torch.zeros(n, n)
    for p, t in zip(predicted, truths):
        matrix[t, p] += 1
    matrix = matrix / matrix.sum(1, keepdim=True).clamp_min(1)
    fig, ax = plt.subplots(figsize=(15, 13))
    ax.imshow(matrix, cmap="Greens", vmin=0, vmax=1)
    ax.set_xticks(range(n), labels, rotation=90, fontsize=7)
    ax.set_yticks(range(n), labels, fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("CashierVision on real store photos (row-normalised)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
