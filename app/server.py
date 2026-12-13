"""CashierVision web app: a FastAPI backend that serves the UI and the model.

Run from the project root:

    python3 app/server.py            # then open http://127.0.0.1:8000

Endpoints
    GET  /                      the web interface
    GET  /api/health            model and device info
    GET  /api/catalog           every class with its PLU codes (for manual search)
    POST /api/predict           raw image bytes in the body -> ranked suggestions
                                 optional query: crop=x,y,w,h (fractions 0..1), mode=full|fast
    GET  /api/samples           a few held-out real store photos to try
    GET  /api/samples/{name}    one of those photos
"""

from __future__ import annotations

import base64
import io
import json
import random
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fastapi import FastAPI, HTTPException, Query, Request  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from PIL import Image, ImageOps, UnidentifiedImageError  # noqa: E402

from cashiervision.predictor import DEFAULT_MODEL_PATH, Predictor  # noqa: E402

STATIC_DIR = Path(__file__).resolve().parent / "static"
SAMPLE_ROOT = PROJECT_ROOT / "data" / "GroceryStoreDataset-master" / "dataset" / "test"
MAX_UPLOAD_BYTES = 25 * 1024 * 1024

try:  # iPhone HEIC photos
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:
    pass

state: dict = {}
predict_lock = threading.Lock()  # one model, one request at a time


def load_predictor() -> Predictor:
    if not DEFAULT_MODEL_PATH.exists():
        raise SystemExit(
            f"No trained model at {DEFAULT_MODEL_PATH}.\nTrain one first: python3 scripts/train_cashiervision.py"
        )
    predictor = Predictor()
    # Warm up so the first real request is fast.
    predictor.predict(Image.new("RGB", (256, 256), (200, 160, 60)))
    return predictor


@asynccontextmanager
async def lifespan(_: FastAPI):
    state["predictor"] = load_predictor()
    yield
    state.clear()


app = FastAPI(title="CashierVision", lifespan=lifespan)


@app.middleware("http")
async def revalidate_ui_files(request: Request, call_next):
    """Make browsers re-check the UI files so an updated app is never served stale."""
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


def decode_image(data: bytes) -> Image.Image:
    if not data:
        raise HTTPException(400, "Empty upload")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image is larger than 25 MB")
    try:
        with Image.open(io.BytesIO(data)) as image:
            return ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError) as error:
        raise HTTPException(415, "That file isn't an image this app can read (JPEG, PNG, WebP or HEIC).") from error


def parse_crop(value: str | None, image: Image.Image) -> Image.Image:
    if not value:
        return image
    try:
        x, y, w, h = (float(part) for part in value.split(","))
    except ValueError as error:
        raise HTTPException(400, "crop must be x,y,w,h fractions") from error
    x, y = min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)
    w, h = min(max(w, 0.0), 1.0 - x), min(max(h, 0.0), 1.0 - y)
    if w < 0.02 or h < 0.02:
        return image
    box = (round(x * image.width), round(y * image.height), round((x + w) * image.width), round((y + h) * image.height))
    return image.crop(box)


def preview_data_url(image: Image.Image) -> str:
    copy = image.copy()
    copy.thumbnail((1400, 1400))
    buffer = io.BytesIO()
    copy.save(buffer, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


@app.get("/api/health")
def health():
    predictor: Predictor = state["predictor"]
    bundle = predictor.bundle
    return {
        "status": "ok",
        "model": f"{bundle.architecture} ({bundle.pretrained}) + trained head",
        "classes": len(predictor.labels),
        "device": str(predictor.encoder.device),
        "metrics": bundle.metrics.get("test_summary", {}),
    }


@app.get("/api/catalog")
def catalog():
    predictor: Predictor = state["predictor"]
    return [
        {
            "label": entry.label,
            "display_name": entry.display_name,
            "category": entry.category,
            "plu_codes": [record.__dict__ for record in predictor.plu.get(entry.label, [])],
        }
        for entry in predictor.catalog
    ]


@app.post("/api/predict")
async def predict(
    request: Request,
    crop: str | None = Query(None),
    mode: str = Query("full", pattern="^(full|fast)$"),
    preview: bool = Query(False),
):
    image = decode_image(await request.body())
    region = parse_crop(crop, image)
    predictor: Predictor = state["predictor"]
    with predict_lock:
        result = predictor.predict(region, top_k=5, mode=mode)
    payload = {
        "suggestions": [
            {
                "label": s.label,
                "display_name": s.display_name,
                "category": s.category,
                "confidence": s.confidence,
                "plu_codes": [record.__dict__ for record in s.plu_codes],
            }
            for s in result.suggestions
        ],
        "confidence_level": result.confidence_level,
        "message": result.message,
        "is_produce": result.is_produce,
        "produce_score": result.produce_score,
        "views_used": result.views_used,
        "elapsed_ms": round(result.elapsed_ms),
        "image_size": list(image.size),
    }
    if preview:  # lets the browser show HEIC photos it can't decode itself
        payload["preview"] = preview_data_url(image)
    return JSONResponse(payload)


def sample_files() -> list[Path]:
    if "samples" not in state:
        files = sorted(p for p in SAMPLE_ROOT.glob("**/*.jpg") if "Packages" not in p.parts)
        state["samples"] = files
    return state["samples"]


@app.get("/api/samples")
def samples(count: int = Query(8, ge=1, le=24)):
    files = sample_files()
    if not files:
        return []
    chosen = random.sample(files, min(count, len(files)))
    return [{"name": str(p.relative_to(SAMPLE_ROOT)), "truth": p.parent.name} for p in chosen]


@app.get("/api/samples/{name:path}")
def sample(name: str):
    path = (SAMPLE_ROOT / name).resolve()
    if SAMPLE_ROOT.resolve() not in path.parents or not path.is_file() or path.suffix.lower() != ".jpg":
        raise HTTPException(404, "No such sample")
    return FileResponse(path, media_type="image/jpeg")


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


if __name__ == "__main__":
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(description="Run the CashierVision web app")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    print(f"CashierVision is starting... open http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
