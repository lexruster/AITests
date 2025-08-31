from __future__ import annotations

import argparse
import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset

try:
    from torch.utils.tensorboard import SummaryWriter  # type: ignore
except Exception:  # pragma: no cover - optional
    SummaryWriter = None  # type: ignore

try:
    import yaml  # type: ignore
except Exception as e:  # pragma: no cover - handled at runtime
    yaml = None  # type: ignore

try:
    import albumentations as A  # type: ignore
except Exception as e:  # pragma: no cover - raise later with hint
    A = None  # type: ignore

from src.models.simple_cnn import SimpleCNN


SHAPE_ORDER = ["square", "circle", "triangle", "star"]


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def load_config(path: str) -> Dict:
    if yaml is None:
        raise RuntimeError("PyYAML is required. Install with: pip install pyyaml")
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    return cfg


def build_transforms(image_size: int, is_train: bool) -> "A.Compose":
    if A is None:
        raise RuntimeError("Albumentations is required. Install with: pip install albumentations")
    if is_train:
        return A.Compose(
            [
                A.Resize(image_size, image_size),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.Affine(translate_percent=0.08, scale=(0.9, 1.1), rotate=(-30, 30), p=0.5),
                A.RandomBrightnessContrast(p=0.4),
                A.GaussNoise(p=0.1),
            ]
        )
    return A.Compose([A.Resize(image_size, image_size)])


class ShapesDataset(Dataset):
    def __init__(self, root: str, split: str, image_size: int, is_train: bool) -> None:
        self.root = Path(root)
        self.split = split
        self.images_dir = self.root / split / "images"
        self.labels_dir = self.root / split / "labels"
        self.items = sorted([p for p in self.labels_dir.glob("*.json")])
        if not self.labels_dir.exists() or len(self.items) == 0:
            raise ValueError(
                f"No labels found for split '{split}' at '{self.labels_dir}'. "
                f"Please generate data, e.g.: python src\\data_gen\\generate_shapes.py --config configs\\data.yaml"
            )
        self.transforms = build_transforms(image_size, is_train)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        label_path = self.items[idx]
        with open(label_path, "r", encoding="utf-8") as f:
            label_json = json.load(f)

        image_path = self.images_dir / (label_path.stem + ".png")
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(f"Image not found: {image_path}")

        augmented = self.transforms(image=image)
        img = augmented["image"].astype(np.float32) / 255.0
        img = (img - 0.5) / 0.5
        img = np.expand_dims(img, axis=0)  # (1, H, W)

        labels = np.array([1.0 if bool(label_json.get(name, False)) else 0.0 for name in SHAPE_ORDER], dtype=np.float32)

        return torch.from_numpy(img), torch.from_numpy(labels)


@dataclass
class TrainConfig:
    data_root: str
    image_size: int
    batch_size: int
    num_workers: int
    epochs: int
    lr: float
    weight_decay: float
    warmup_epochs: int
    mixed_precision: bool
    early_stop_patience: int
    channels: List[int]
    num_classes: int
    log_dir: str
    checkpoint_dir: str
    tensorboard: bool
    seed: int
    device: str


def parse_train_config(cfg_path: str) -> TrainConfig:
    cfg = load_config(cfg_path)
    data = cfg.get("data", {})
    train = cfg.get("train", {})
    model = cfg.get("model", {})
    logging = cfg.get("logging", {})

    return TrainConfig(
        data_root=str(data.get("root", "data/raw")),
        image_size=int(data.get("image_size", 256)),
        batch_size=int(data.get("batch_size", 128)),
        num_workers=int(data.get("num_workers", 4)),
        epochs=int(train.get("epochs", 20)),
        lr=float(train.get("lr", 3e-4)),
        weight_decay=float(train.get("weight_decay", 1e-2)),
        warmup_epochs=int(train.get("warmup_epochs", 1)),
        mixed_precision=bool(train.get("mixed_precision", True)),
        early_stop_patience=int(train.get("early_stop_patience", 5)),
        channels=list(model.get("channels", [16, 32, 64, 128])),
        num_classes=int(model.get("num_classes", 4)),
        log_dir=str(logging.get("log_dir", "logs")),
        checkpoint_dir=str(logging.get("checkpoint_dir", "checkpoints")),
        tensorboard=bool(logging.get("tensorboard", True)),
        seed=int(cfg.get("seed", 42)),
        device=str(cfg.get("device", "cuda")),
    )


def compute_metrics(pred_logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> Dict[str, float]:
    probs = torch.sigmoid(pred_logits)
    preds = (probs >= threshold).to(targets.dtype)

    tp = (preds * targets).sum(dim=0)
    fp = (preds * (1 - targets)).sum(dim=0)
    fn = ((1 - preds) * targets).sum(dim=0)

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)

    macro_f1 = f1.mean().item()

    metrics = {"macro_f1": macro_f1}
    for i, name in enumerate(SHAPE_ORDER):
        metrics[f"f1_{name}"] = f1[i].item()
        metrics[f"precision_{name}"] = precision[i].item()
        metrics[f"recall_{name}"] = recall[i].item()
    return metrics


def metrics_with_threshold_sweep(pred_logits: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
    thresholds = torch.linspace(0.1, 0.9, steps=17)
    best_macro = -1.0
    best_t = 0.5
    for t in thresholds:
        m = compute_metrics(pred_logits, targets, threshold=float(t.item()))
        if m["macro_f1"] > best_macro:
            best_macro = m["macro_f1"]
            best_t = float(t.item())
    out = compute_metrics(pred_logits, targets, threshold=0.5)
    out["macro_f1@best"] = best_macro
    out["best_threshold"] = best_t
    return out


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    device: torch.device,
    pos_weight: torch.Tensor | None,
) -> float:
    model.train()
    total_loss = 0.0
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        if scaler is not None:
            with torch.amp.autocast("cuda"):
                logits = model(images)
                loss = criterion(logits, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

        total_loss += float(loss.item()) * images.size(0)

    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    all_logits: List[torch.Tensor] = []
    all_targets: List[torch.Tensor] = []

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        all_logits.append(logits.cpu())
        all_targets.append(targets)

    logits_cat = torch.cat(all_logits, dim=0)
    targets_cat = torch.cat(all_targets, dim=0)
    return metrics_with_threshold_sweep(logits_cat, targets_cat)


def compute_pos_weight_from_train(data_root: str) -> torch.Tensor:
    labels_dir = Path(data_root) / "train" / "labels"
    items = list(labels_dir.glob("*.json"))
    pos_counts = np.zeros(len(SHAPE_ORDER), dtype=np.int64)
    total = len(items)
    for p in items:
        with open(p, "r", encoding="utf-8") as f:
            j = json.load(f)
        for i, name in enumerate(SHAPE_ORDER):
            if bool(j.get(name, False)):
                pos_counts[i] += 1
    pos_counts = np.maximum(pos_counts, 1)
    neg_counts = total - pos_counts
    neg_counts = np.maximum(neg_counts, 1)
    pos_weight = neg_counts / pos_counts
    return torch.tensor(pos_weight, dtype=torch.float32)


def fit(cfg: TrainConfig) -> None:
    set_seeds(cfg.seed)

    device = torch.device(cfg.device if torch.cuda.is_available() and cfg.device == "cuda" else "cpu")

    train_ds = ShapesDataset(cfg.data_root, "train", cfg.image_size, is_train=True)
    val_ds = ShapesDataset(cfg.data_root, "val", cfg.image_size, is_train=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
        persistent_workers=cfg.num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
        persistent_workers=cfg.num_workers > 0,
    )

    model = SimpleCNN(num_classes=cfg.num_classes, channels=cfg.channels).to(device)
    optimizer = AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, cfg.epochs - cfg.warmup_epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=(cfg.mixed_precision and device.type == "cuda"))

    pos_weight = compute_pos_weight_from_train(cfg.data_root).to(device)

    best_macro_f1 = -1.0
    epochs_no_improve = 0

    ckpt_dir = Path(cfg.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    writer = None
    if cfg.tensorboard and SummaryWriter is not None:
        Path(cfg.log_dir).mkdir(parents=True, exist_ok=True)
        writer = SummaryWriter(log_dir=cfg.log_dir)

    global_step = 0
    best_thresholds: Dict[str, float] | None = None
    for epoch in range(1, cfg.epochs + 1):
        # Warmup
        if epoch <= cfg.warmup_epochs:
            warmup_lr = cfg.lr * epoch / max(1, cfg.warmup_epochs)
            for pg in optimizer.param_groups:
                pg["lr"] = warmup_lr
        else:
            scheduler.step()

        train_loss = train_one_epoch(model, train_loader, optimizer, scaler, device, pos_weight)
        metrics = evaluate(model, val_loader, device)
        # Capture best global threshold for now; extend to per-class
        best_thresholds = {"global": float(metrics["best_threshold"]) }

        if writer is not None:
            writer.add_scalar("loss/train", train_loss, global_step)
            writer.add_scalar("metric/macro_f1", metrics["macro_f1"], global_step)
            for name in SHAPE_ORDER:
                writer.add_scalar(f"metric/f1_{name}", metrics[f"f1_{name}"], global_step)

        global_step += 1

        print(
            f"Epoch {epoch:02d}/{cfg.epochs} - train_loss={train_loss:.4f} macro_f1={metrics['macro_f1']:.4f} best@{metrics['best_threshold']:.2f}={metrics['macro_f1@best']:.4f}"
        )

        # Checkpointing
        torch.save({"epoch": epoch, "model": model.state_dict()}, ckpt_dir / "last.pt")
        if metrics["macro_f1@best"] > best_macro_f1:
            best_macro_f1 = metrics["macro_f1@best"]
            epochs_no_improve = 0
            torch.save({"epoch": epoch, "model": model.state_dict(), "best_thresholds": best_thresholds}, ckpt_dir / "best.pt")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= cfg.early_stop_patience:
                print("Early stopping: no improvement.")
                break

    if writer is not None:
        writer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train simple multi-label classifier")
    parser.add_argument("--config", type=str, default="configs/train_classifier.yaml", help="Training config path")
    args = parser.parse_args()

    cfg = parse_train_config(args.config)
    fit(cfg)


if __name__ == "__main__":
    main()


