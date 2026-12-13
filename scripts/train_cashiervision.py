"""Train the CashierVision produce classifier (frozen CLIP + trained linear head).

Steps:
1. Encode every image with CLIP: one plain view plus several augmented views
   (random angle, zoom, crop, lighting; studio photos pasted into real scenes).
2. Pick settings (weight decay, training length, zero-shot blend) on the
   validation split's REAL store photos.
3. Fit a temperature so displayed confidence matches how often the model is right.
4. Retrain on train + validation with the chosen settings and save one bundle.

The Grocery Store test split is never used here; see scripts/evaluate_cashiervision.py.

Example:
    python3 scripts/train_cashiervision.py
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
import time
from pathlib import Path

import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cashiervision.catalog import load_catalog  # noqa: E402
from cashiervision.clip_model import ClipEncoder, ModelBundle, ProduceHead, pick_device  # noqa: E402
from cashiervision.features import cached_features, file_sha256, read_samples  # noqa: E402

PACKAGES_GLOB = "data/GroceryStoreDataset-master/dataset/train/Packages/**/*.jpg"


def relative(path: Path) -> str:
    """Project-relative path, so saved files don't contain the local home folder."""
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def sample_weights(labels: torch.Tensor, sources: list[str], num_classes: int, real_share: float) -> torch.Tensor:
    """Give every class equal total weight; inside a class, real photos get `real_share` of it."""
    weights = torch.zeros(len(labels))
    is_real = torch.tensor([source == "grocery" for source in sources])
    for c in range(num_classes):
        in_class = labels == c
        real, studio = in_class & is_real, in_class & ~is_real
        n_real, n_studio = int(real.sum()), int(studio.sum())
        if n_real and n_studio:
            weights[real] = real_share / n_real
            weights[studio] = (1 - real_share) / n_studio
        elif n_real:
            weights[real] = 1 / n_real
        elif n_studio:
            weights[studio] = 1 / n_studio
    return weights / weights.mean()


def train_head(features, labels, weights, zero_shot, *, blend, weight_decay, steps, lr=1e-3, seed=0, batch=512):
    torch.manual_seed(seed)
    head = ProduceHead(zero_shot, blend=blend)
    optimizer = torch.optim.AdamW(head.linear.parameters(), lr=lr, weight_decay=weight_decay)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=steps, pct_start=0.1)
    loss_fn = nn.CrossEntropyLoss(reduction="none", label_smoothing=0.1)
    sampler = torch.multinomial(weights, steps * batch, replacement=True).view(steps, batch)
    head.train()
    for step in range(steps):
        idx = sampler[step]
        loss = loss_fn(head.head_logits(features[idx]), labels[idx]).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
    return head.eval()


def fit_temperature(head: ProduceHead, features: torch.Tensor, labels: torch.Tensor) -> float:
    """Find T so softmax(logits / T) is calibrated on held-out data."""
    with torch.no_grad():
        head.temperature.fill_(1.0)
        logits = head(features)
    log_t = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_t.detach().exp())


def accuracy(head, features, labels) -> dict:
    with torch.no_grad():
        logits = head(features)
    top = logits.topk(3, dim=1).indices
    hit = top.eq(labels[:, None])
    return {"top1": hit[:, 0].float().mean().item(), "top3": hit.any(1).float().mean().item()}


def flatten(view_features: torch.Tensor, labels: torch.Tensor, sources: list[str]):
    views = view_features.shape[0]
    return (
        view_features.reshape(-1, view_features.shape[-1]).float(),
        labels.repeat(views),
        sources * views,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "data/processed/combined_manifest.csv")
    parser.add_argument("--architecture", default="ViT-L-14-quickgelu")
    parser.add_argument("--pretrained", default="dfn2b")
    parser.add_argument("--real-views", type=int, default=16, help="views per real photo (1 plain + augmented)")
    parser.add_argument("--studio-views", type=int, default=4, help="views per studio photo (1 plain + augmented)")
    parser.add_argument("--studio-stride", type=int, default=2, help="use every Nth studio photo (they are near-duplicates)")
    parser.add_argument("--real-share", type=float, default=0.75)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "models/cashiervision_clip/model.pt")
    parser.add_argument("--cache-dir", type=Path, default=PROJECT_ROOT / "models/feature_cache")
    parser.add_argument("--device", default=None)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    started = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    catalog = load_catalog()
    labels_list = [entry.label for entry in catalog]
    label_index = {label: i for i, label in enumerate(labels_list)}

    samples = read_samples(args.manifest, PROJECT_ROOT)
    unknown = {s.label for s in samples} - set(label_index)
    if unknown:
        raise SystemExit(f"Manifest labels missing from catalog: {sorted(unknown)}")
    studio_train = [s for s in samples if s.source == "fruits360" and s.split == "train"][:: args.studio_stride]
    groups = {
        "real_train": [s for s in samples if s.source == "grocery" and s.split == "train"],
        "real_val": [s for s in samples if s.source == "grocery" and s.split == "val"],
        "studio_train": studio_train,
        "studio_val": [s for s in samples if s.source == "fruits360" and s.split == "val"][:: args.studio_stride],
    }
    backgrounds = sorted(PROJECT_ROOT.glob(PACKAGES_GLOB))
    print(f"Images: { {k: len(v) for k, v in groups.items()} }; backgrounds: {len(backgrounds)}")

    device = pick_device(args.device)
    encoder = ClipEncoder(args.architecture, args.pretrained, device)
    cache = args.cache_dir / f"{args.architecture}_{args.pretrained}"
    views = {"real_train": args.real_views, "real_val": 1, "studio_train": args.studio_views, "studio_val": args.studio_views}
    feats = {
        name: cached_features(encoder, group, views[name], cache, name, backgrounds, args.seed, args.workers)
        for name, group in groups.items()
    }
    targets = {name: torch.tensor([label_index[s.label] for s in group]) for name, group in groups.items()}
    sources = {name: [s.source for s in group] for name, group in groups.items()}
    zero_shot = encoder.zero_shot_weights(catalog)
    print(f"Features ready after {time.time() - started:.0f}s")

    # ---- model selection on real validation photos --------------------------------------
    train_x, train_y, train_src = [], [], []
    for name in ("real_train", "studio_train"):
        x, y, src = flatten(feats[name], targets[name], sources[name])
        train_x.append(x)
        train_y.append(y)
        train_src += src
    train_x, train_y = torch.cat(train_x), torch.cat(train_y)
    train_w = sample_weights(train_y, train_src, len(labels_list), args.real_share)
    val_x, val_y = feats["real_val"][0].float(), targets["real_val"]

    zs_head = ProduceHead(zero_shot, blend=1.0)
    print(f"Zero-shot (no training) on real val: {accuracy(zs_head, val_x, val_y)}")

    search = []
    for blend, wd, steps in itertools.product((0.0, 0.2, 0.4), (1e-4, 1e-2, 1e-1), (1500, 4000)):
        scores = []
        for seed in (0, 1):
            head = train_head(train_x, train_y, train_w, zero_shot, blend=blend, weight_decay=wd, steps=steps, seed=seed)
            scores.append(accuracy(head, val_x, val_y))
        top1 = sum(s["top1"] for s in scores) / len(scores)
        top3 = sum(s["top3"] for s in scores) / len(scores)
        search.append({"blend": blend, "weight_decay": wd, "steps": steps, "val_top1": top1, "val_top3": top3})
        print(f"  blend={blend:.1f} wd={wd:g} steps={steps}: val top1={top1:.3f} top3={top3:.3f}", flush=True)
    best = max(search, key=lambda r: (round(r["val_top1"], 3), r["val_top3"], r["blend"]))
    print(f"Chosen: {best}")

    head = train_head(train_x, train_y, train_w, zero_shot, blend=best["blend"],
                      weight_decay=best["weight_decay"], steps=best["steps"], seed=args.seed)
    temperature = fit_temperature(head, val_x, val_y)
    print(f"Calibrated temperature: {temperature:.3f}")

    # ---- final model: train + validation -------------------------------------------------
    all_x, all_y, all_src = [train_x], [train_y], list(train_src)
    for name in ("real_val", "studio_val"):
        x, y, src = flatten(feats[name], targets[name], sources[name])
        all_x.append(x)
        all_y.append(y)
        all_src += src
    all_x, all_y = torch.cat(all_x), torch.cat(all_y)
    all_w = sample_weights(all_y, all_src, len(labels_list), args.real_share)
    final = train_head(all_x, all_y, all_w, zero_shot, blend=best["blend"],
                       weight_decay=best["weight_decay"], steps=best["steps"], seed=args.seed)
    final.temperature.fill_(temperature)

    bundle = ModelBundle(
        architecture=args.architecture,
        pretrained=args.pretrained,
        labels=labels_list,
        head_state={k: v.clone() for k, v in final.state_dict().items()},
        produce_check=encoder.produce_check_weights(),
        config={
            **{k: (relative(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
            "chosen": best,
            "temperature": temperature,
            "manifest_sha256": file_sha256(args.manifest),
            "torch_version": torch.__version__,
            "image_counts": {k: len(v) for k, v in groups.items()},
        },
        metrics={"selection_search": search, "zero_shot_val": accuracy(zs_head, val_x, val_y)},
    )
    bundle.save(args.output)
    summary = {"output": relative(args.output), "chosen": best, "temperature": temperature, "seconds": round(time.time() - started)}
    (args.output.parent / "training_summary.json").write_text(json.dumps(summary | {"search": search}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
