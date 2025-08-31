from __future__ import annotations

from fastapi import FastAPI, UploadFile, File
import io
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi.middleware.cors import CORSMiddleware

from src.models.simple_cnn import SimpleCNN

app = FastAPI(title="Shape Recognition API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


def _load_server_model() -> tuple[torch.nn.Module, float]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path("checkpoints/best.pt")
    ckpt = torch.load(str(ckpt_path), map_location=device)
    state = ckpt.get("model", ckpt)
    best_thresholds = ckpt.get("best_thresholds", {"global": 0.5})
    thr = float(best_thresholds.get("global", 0.5))
    model = SimpleCNN(num_classes=4, channels=[32, 64, 128, 256]).to(device)
    model.load_state_dict(state)
    model.eval()
    return model, thr


_MODEL_CACHE: tuple[torch.nn.Module, float] | None = None


def _get_model_cached() -> tuple[torch.nn.Module, float]:
    global _MODEL_CACHE
    if _MODEL_CACHE is None:
        _MODEL_CACHE = _load_server_model()
    return _MODEL_CACHE


@app.post("/predict")
async def predict_endpoint(file: UploadFile = File(...)) -> dict:
    model, thr = _get_model_cached()
    device = next(model.parameters()).device
    data = await file.read()
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return {"error": "Invalid image"}
    img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
    x = img.astype(np.float32) / 255.0
    x = (x - 0.5) / 0.5
    x = np.expand_dims(x, axis=0)
    x = np.expand_dims(x, axis=0)
    xt = torch.from_numpy(x).to(device)
    with torch.no_grad():
        logits = model(xt)
        probs = torch.sigmoid(logits)[0].cpu().numpy().tolist()
    classes = ["square", "circle", "triangle", "star"]
    tags = {classes[i]: bool(float(probs[i]) >= thr) for i in range(4)}
    return {"probs": {classes[i]: float(probs[i]) for i in range(4)}, "tags": tags, "threshold": thr}


