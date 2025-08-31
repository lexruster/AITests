from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List

import cv2
import numpy as np
import torch

from src.models.simple_cnn import SimpleCNN


CLASS_NAMES = ["square", "circle", "triangle", "star"]


def build_model_candidates(num_classes: int = 4) -> List[SimpleCNN]:
    candidates = [
        SimpleCNN(num_classes=num_classes, channels=[32, 64, 128, 256]),
        SimpleCNN(num_classes=num_classes, channels=[16, 32, 64, 128]),
    ]
    return candidates


def load_model(checkpoint_path: str, device: torch.device) -> tuple[torch.nn.Module, float]:
    ckpt = torch.load(checkpoint_path, map_location=device)
    state = ckpt.get("model", ckpt)
    best_thresholds = ckpt.get("best_thresholds", None)
    global_threshold = 0.5
    if isinstance(best_thresholds, dict) and "global" in best_thresholds:
        try:
            global_threshold = float(best_thresholds["global"])
        except Exception:
            global_threshold = 0.5

    for model in build_model_candidates(num_classes=len(CLASS_NAMES)):
        model = model.to(device)
        try:
            model.load_state_dict(state)
            model.eval()
            return model, global_threshold
        except Exception:
            continue
    raise RuntimeError("Unable to load checkpoint with known architecture candidates.")


def preprocess_image(path: Path, image_size: int) -> torch.Tensor:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    img = cv2.resize(img, (image_size, image_size), interpolation=cv2.INTER_AREA)
    x = img.astype(np.float32) / 255.0
    x = (x - 0.5) / 0.5
    x = np.expand_dims(x, axis=0)  # (1,H,W)
    x = np.expand_dims(x, axis=0)  # (B=1,1,H,W)
    return torch.from_numpy(x)


def iter_image_paths(root: Path) -> Iterable[Path]:
    if root.is_file():
        yield root
        return
    # Common image extensions
    exts = {".png", ".jpg", ".jpeg", ".bmp"}
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() in exts:
            yield p


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict shapes from images")
    parser.add_argument("--input", type=str, required=True, help="Image file or directory")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.pt", help="Model checkpoint path")
    parser.add_argument("--image-size", type=int, default=256, help="Resize for inference")
    parser.add_argument("--threshold", type=float, default=None, help="Override global threshold")
    parser.add_argument("--device", type=str, default="cuda", help="cuda or cpu")
    args = parser.parse_args()

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    model, best_thr = load_model(args.checkpoint, device)
    threshold = float(args.threshold) if args.threshold is not None else float(best_thr)

    root = Path(args.input)
    results: Dict[str, Dict] = {}
    with torch.no_grad():
        for img_path in iter_image_paths(root):
            x = preprocess_image(img_path, args.image_size).to(device)
            logits = model(x)
            probs = torch.sigmoid(logits)[0].cpu().numpy().tolist()
            decisions = [float(p) >= threshold for p in probs]
            results[str(img_path)] = {
                "probs": {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))},
                "tags": {CLASS_NAMES[i]: bool(decisions[i]) for i in range(len(CLASS_NAMES))},
                "threshold": threshold,
            }

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()


