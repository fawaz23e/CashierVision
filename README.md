# CashierVision

Point a camera at a piece of produce and CashierVision tells you what it is and which PLU code to ring up.

It was inspired by cashier work: looking up produce PLU codes is slow and stressful because many items look alike and there are hundreds of codes. CashierVision gives a cashier a ranked short-list with codes in about a second, and says plainly when it's unsure.

![CashierVision web app](reports/figures/app_screenshot.png)

## Results

Measured on **1,704 real in-store photos the model never saw during training** (the official test split of the [Grocery Store Dataset](https://github.com/marcusklasson/GroceryStoreDataset)). The photos are hand-held phone shots in a supermarket, taken from all sorts of angles, with hands, bags, shelves and price tags in frame.

<!-- RESULTS:START -->
- **96.9% top-1**, **100.0% top-3** across 54 classes (1704 photos).
- **98.5%** when only the type has to be right (apple vs. pear, not Gala vs. Pink Lady).
- The user's own iPhone photos of a mandarin on a counter: 3/3 correct at 99.7–100% confidence. The old model got 2/3, at 24–53%.
- "Not produce" warning: 98.5% of packaged goods flagged; 0.1% of real produce wrongly flagged.

Stress tests apply each change to every third test photo (568 photos):

| Condition | Single view top-1 | **App (multi-view) top-1** | App top-3 |
|---|---|---|---|
| Clean photos | 95.4% | **96.9%** | 100.0% |
| Rotated 90° | 96.0% | **96.8%** | 100.0% |
| Upside down | 94.4% | **96.5%** | 99.8% |
| Item small & off-centre in a cluttered scene | 63.9% | **88.2%** | 98.6% |
| Tilted camera angle | 96.3% | **96.5%** | 99.7% |
| Dim lighting | 95.4% | **96.0%** | 99.8% |
| Motion blur | 90.3% | **90.7%** | 99.7% |

Most common mistakes (all lookalikes):

| True | Predicted | Count |
|---|---|---|
| grapefruit_red | orange | 16 |
| apple_golden_delicious | apple_granny_smith | 7 |
| apple_gala | apple_pink_lady | 7 |
| melon_galia | cantaloupe | 5 |
| potato_floury | potato_yellow | 4 |
| mandarin | orange | 3 |

Full report: `reports/cashiervision_eval_test.json` · confusion matrix: `reports/figures/confusion_matrix_test.png`
<!-- RESULTS:END -->

For comparison, the original ResNet18 baseline (trained only on white-background studio photos) got **31.6%** top-1 on these same kinds of store photos, across just 14 classes.

## How it works

1. **A strong pretrained vision model.** CashierVision uses [OpenCLIP](https://github.com/mlfoundations/open_clip) ViT-L/14 (DFN-2B weights). It learned what things look like from billions of internet photos, so it already copes with odd angles, clutter and bad lighting. Its weights stay frozen.
2. **A small trained head.** A linear classifier on top of CLIP's image features, trained on:
   - real store photos (Grocery Store Dataset, official train split), and
   - studio photos (Fruits-360), with each item **cut out of its white background and pasted into random scenes** at random sizes, positions and rotations, so "white background" can't become a shortcut.
   Every training photo is seen many times with random crops, zooms, rotations, flips, tilts, blur and lighting changes (16 versions of each real photo).
3. **Blended with CLIP's zero-shot guess.** The final score mixes the trained head (80%) with CLIP's text-based guess ("a photo of a lime") (20%), which keeps CLIP's robustness.
4. **Multi-view prediction.** The app looks at 10 views of each photo (the whole frame, a padded copy, a mirrored copy, three zoom levels and four off-centre zooms), then combines them, trusting confident views that look like produce. This is what makes a small fruit in a big, cluttered photo work.
5. **Calibrated confidence.** A temperature fitted on held-out photos makes "90%" mean the model is right about 90% of the time. The app turns that into high / medium / low guidance.
6. **"Is this even produce?"** CLIP compares the photo against "fresh fruit / vegetables" and a list of other subjects (people, packaged goods, screens…). It warns when the photo doesn't look like produce.

Settings (head training length, regularisation and blend) were chosen on the validation split only. The test split was used once, for the final numbers.

## The app

```bash
python3 app/server.py
```

Then open <http://127.0.0.1:8000>.

- **Upload, drag-and-drop, paste (⌘V) or use the camera.** iPhone HEIC photos work too.
- **Top match with PLU codes.** Tap a code to add it to the ticket. Size, small/large and organic (leading 9) variants are listed with notes.
- **Other possibilities** with confidence bars. Tap one to add it.
- **Focus on item.** Drag a box around the item to analyse just that area.
- **Manual search** by name or PLU when the model isn't sure.
- **Ticket** with quantities, kept across page reloads.
- **Try real store photos.** Load held-out test photos to see how the model does.
- Keyboard: `U` upload · `C` camera · `F` focus · `1`–`5` add suggestion · `/` search · `S` samples · `Esc` clear.

The first start downloads the CLIP weights (about 1.7 GB, once) and takes 20–40 seconds. After that, a prediction takes about 0.3–0.6 s on an Apple-silicon Mac.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The trained head (`models/cashiervision_clip/model.pt`, under 1 MB) is in the repo, so the app runs right after install.

## Reproduce training and evaluation

Data is not committed. Download it first:

- Grocery Store Dataset: clone <https://github.com/marcusklasson/GroceryStoreDataset> into `data/GroceryStoreDataset-master/`.
- Fruits-360: put the selected class folders in `data/raw/` and build `data/processed/manifest.csv` with `scripts/make_dataset_manifest.py` (see `data/README.md`).

```bash
python3 scripts/build_combined_manifest.py                   # one manifest, 54 classes, official splits
python3 scripts/train_cashiervision.py                       # about 30 min on an M-series Mac (cached after)
python3 scripts/evaluate_cashiervision.py --split val        # tuning numbers
python3 scripts/evaluate_cashiervision.py --split test --save-to-model   # final numbers, run once
python3 -m unittest discover -s tests                        # tests (no model download needed)
```

The class list lives in `configs/produce_catalog.csv` (names, data sources and prompt wording). PLU codes are in `data/plu_mapping.csv`.

## Project structure

```text
app/
  server.py                  FastAPI backend: serves the UI and the model
  static/                    the web interface (HTML, CSS, JS; no build step)
configs/produce_catalog.csv  the 54 classes: display names, data sources, CLIP prompts
data/plu_mapping.csv         PLU codes with size/organic notes
models/cashiervision_clip/   trained head + training summary
reports/                     evaluation results and confusion matrix
scripts/                     build manifest, train, evaluate (plus the original ResNet scripts)
src/cashiervision/
  catalog.py                 loads and checks the class catalog
  augment.py                 cut-out-and-paste and real-world augmentations
  clip_model.py              CLIP encoder, trained head, saved model bundle
  features.py                cached CLIP features for training
  predictor.py               multi-view prediction + PLU lookup used by the app
  dataset.py, model.py,
  training.py                the original ResNet18 baseline pipeline
tests/                       unit and API tests
```

## Honest limitations

- **PLU codes are examples.** They are common IFPS codes, but retailers differ, and size, variety and organic status change the code. Always confirm.
- **Lookalike varieties are the hardest part.** Most mistakes are between closely related items: apple varieties, pear varieties, nectarine vs. peach, mandarin vs. orange. "Type-level" accuracy (right fruit, maybe wrong variety) is reported separately.
- **Some classes only have studio photos** (cauliflower, red onion, white onion, red potato). They rely on CLIP plus the paste-into-scenes augmentation. They work well on phone photos in spot checks, but there's no real-photo test set for them.
- **One item per photo.** With several different items in frame, use *Focus on item*.
- **Public data only.** The store photos come from Swedish supermarkets. Packaging, varieties and lighting differ elsewhere.
- This is a cashier-**assist** tool, not automated checkout.
