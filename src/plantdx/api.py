"""FastAPI service: upload a leaf photo, get the disease and a Grad-CAM heatmap.

Run:  uvicorn plantdx.api:app --host 0.0.0.0 --port 8000
Env:  MODEL_PATH (default models/best.pt), MAX_UPLOAD_MB (default 5)
"""

from __future__ import annotations

import base64
import io
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from . import __version__
from .predict import Predictor

log = logging.getLogger("plantdx.api")
STATIC = Path(__file__).parent / "static"
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}


class PredictionOut(BaseModel):
    label: str
    plant: str
    condition: str
    confidence: float


class PredictResponse(BaseModel):
    predictions: list[PredictionOut]
    uncertain: bool
    message: str
    latency_ms: float
    gradcam_png_base64: str | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = os.getenv("MODEL_PATH", "models/best.pt")
    try:
        app.state.predictor = Predictor(path)
        log.info("Loaded model %s (%d classes)", path, len(app.state.predictor.classes))
    except Exception:  # keep the service up so /health can report the problem
        log.exception("Could not load model from %s", path)
        app.state.predictor = None
    yield


app = FastAPI(title="Plant Disease Detector", version=__version__, lifespan=lifespan)


def get_predictor(request: Request) -> Predictor:
    pred = getattr(request.app.state, "predictor", None)
    if pred is None:
        raise HTTPException(503, "Model is not loaded. Check MODEL_PATH and the server logs.")
    return pred


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index() -> str:
    return (STATIC / "index.html").read_text()


@app.get("/health")
def health(request: Request) -> dict:
    pred = getattr(request.app.state, "predictor", None)
    return {
        "status": "ok" if pred else "model_not_loaded",
        "version": __version__,
        "num_classes": len(pred.classes) if pred else 0,
    }


@app.get("/classes")
def classes(request: Request) -> list[str]:
    return get_predictor(request).classes


@app.post("/predict", response_model=PredictResponse)
async def predict(
    request: Request,
    file: UploadFile = File(..., description="Leaf photo (JPEG/PNG/WebP/BMP)"),
    top_k: int = Query(3, ge=1, le=10),
    explain: bool = Query(False, description="Also return a Grad-CAM heatmap"),
) -> PredictResponse:
    predictor = get_predictor(request)
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(415, f"Unsupported file type '{file.content_type}'. Use JPEG, PNG, WebP or BMP.")
    max_bytes = int(float(os.getenv("MAX_UPLOAD_MB", "5")) * 1024 * 1024)
    data = await file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(413, f"File too large (limit {max_bytes // (1024 * 1024)} MB)")
    if not data:
        raise HTTPException(400, "Empty file")
    try:
        image = Predictor.load_image(data)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e

    t0 = time.perf_counter()
    preds = predictor.predict(image, top_k)
    heatmap = None
    if explain:
        buf = io.BytesIO()
        predictor.explain(image, predictor.classes.index(preds[0].label)).save(buf, format="PNG")
        heatmap = base64.b64encode(buf.getvalue()).decode()
    latency = round((time.perf_counter() - t0) * 1000, 1)

    top = preds[0]
    uncertain = top.confidence < predictor.uncertain_below
    if uncertain:
        message = (
            "Low confidence. The photo may not be a single leaf of a supported plant, "
            "or the disease is not in the training set. Try a clearer close-up."
        )
    elif top.condition == "healthy":
        message = f"This {top.plant} leaf looks healthy."
    else:
        message = f"Likely {top.condition} on {top.plant}."
    return PredictResponse(
        predictions=[p.to_dict() for p in preds],
        uncertain=uncertain,
        message=message,
        latency_ms=latency,
        gradcam_png_base64=heatmap,
    )
