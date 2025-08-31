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
from tqdm import tqdm


DEFAULT_CONFIG = {
    "image_size": 256,
    "num_images_train": 10000,
    "num_images_val": 1000,
    "num_images_test": 1000,
    "shapes": ["square", "circle", "triangle", "star"],
    "max_shapes_per_image": 6,
    "min_shape_size": 16,
    "max_shape_size": 96,
    "allow_overlap": True,
    "background": "white",
    "noise": {"gaussian_std": 0.0, "salt_pepper_prob": 0.0},
    "output_dir": "data/raw",
    "seed": 42,
    "balance_presence": False,
    "presence_prob": {"square": 0.5, "circle": 0.5, "triangle": 0.5, "star": 0.5},
}


def try_load_yaml(path: str) -> Dict:
    try:
        import yaml  # type: ignore

        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return data
    except ImportError:
        print("[generate_shapes] PyYAML not installed, using default config and CLI args.")
        return {}
    except FileNotFoundError:
        print(f"[generate_shapes] Config not found at {path}, using defaults.")
        return {}


def to_bool(value: bool | str | int) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value != 0
    return str(value).lower() in {"1", "true", "yes", "y"}


def merge_config(defaults: Dict, overrides: Dict) -> Dict:
    merged = defaults.copy()
    for key, value in overrides.items():
        if isinstance(value, dict) and key in merged and isinstance(merged[key], dict):
            merged[key] = merge_config(merged[key], value)
        else:
            merged[key] = value
    return merged


@dataclass
class ShapeSpec:
    class_name: str
    center_x: int
    center_y: int
    size: int
    angle_deg: float


def sample_shapes(rng: random.Random, cfg: Dict) -> List[ShapeSpec]:
    image_size = int(cfg["image_size"])
    max_shapes = int(cfg["max_shapes_per_image"])
    min_shapes = int(cfg.get("min_shapes_per_image", 0))
    min_size = int(cfg["min_shape_size"])
    max_size = int(cfg["max_shape_size"])
    class_names: List[str] = list(cfg["shapes"])  # type: ignore
    allow_overlap = to_bool(cfg.get("allow_overlap", True))

    balance_presence = to_bool(cfg.get("balance_presence", False))
    num_shapes = rng.randint(min_shapes, max_shapes)
    sampled: List[ShapeSpec] = []
    occupancy_mask = np.zeros((image_size, image_size), dtype=np.uint8)

    if balance_presence:
        presence_prob: Dict[str, float] = cfg.get("presence_prob", {})
        present_classes: List[str] = []
        for cls in class_names:
            p = float(presence_prob.get(cls, 0.5))
            if rng.random() < p:
                present_classes.append(cls)
        if len(present_classes) == 0:
            present_classes.append(rng.choice(class_names))
        # Sample shapes mostly from present classes
        class_pool = present_classes
    else:
        class_pool = class_names

    for _ in range(num_shapes):
        class_name = rng.choice(class_pool)
        size = rng.randint(min_size, max_size)
        angle = rng.uniform(0.0, 360.0)

        attempt = 0
        placed = False
        while attempt < 50 and not placed:
            attempt += 1
            margin = size  # conservative margin to keep shape fully inside
            cx = rng.randint(margin, image_size - margin)
            cy = rng.randint(margin, image_size - margin)

            if not allow_overlap:
                # Quick overlap test by rendering to a tiny temp mask
                temp = np.full((image_size, image_size), 255, dtype=np.uint8)
                draw_shape(temp, class_name, cx, cy, size, angle)
                temp_shape_mask = (temp < 255).astype(np.uint8)
                if (temp_shape_mask & occupancy_mask).any():
                    continue
                occupancy_mask |= temp_shape_mask

            sampled.append(ShapeSpec(class_name, cx, cy, size, angle))
            placed = True

    return sampled


def draw_shape(canvas: np.ndarray, class_name: str, cx: int, cy: int, size: int, angle_deg: float) -> None:
    if class_name == "circle":
        radius = max(2, size // 2)
        cv2.circle(canvas, (cx, cy), radius, color=0, thickness=-1)
        return

    if class_name == "square":
        half = max(2, size // 2)
        points = np.array(
            [
                (-half, -half),
                (half, -half),
                (half, half),
                (-half, half),
            ],
            dtype=np.float32,
        )
        poly(canvas, points, cx, cy, angle_deg)
        return

    if class_name == "triangle":
        # Equilateral triangle of circumscribed radius ~ size/2
        r = max(2, size // 2)
        points = np.array(
            [
                (0, -r),
                (int(0.866 * r), int(0.5 * r)),
                (int(-0.866 * r), int(0.5 * r)),
            ],
            dtype=np.float32,
        )
        poly(canvas, points, cx, cy, angle_deg)
        return

    if class_name == "star":
        # 5-point star
        outer = max(4, size // 2)
        inner = max(2, int(outer * 0.5))
        pts: List[Tuple[float, float]] = []
        for i in range(10):
            r = outer if i % 2 == 0 else inner
            theta = (i * 36.0 - 90.0) * math.pi / 180.0
            pts.append((r * math.cos(theta), r * math.sin(theta)))
        points = np.array(pts, dtype=np.float32)
        poly(canvas, points, cx, cy, angle_deg)
        return

    raise ValueError(f"Unknown class name: {class_name}")


def poly(canvas: np.ndarray, points: np.ndarray, cx: int, cy: int, angle_deg: float) -> None:
    angle_rad = math.radians(angle_deg)
    sin_a, cos_a = math.sin(angle_rad), math.cos(angle_rad)
    rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float32)
    rot_points = (points @ rot.T) + np.array([[cx, cy]], dtype=np.float32)
    cv2.fillConvexPoly(canvas, rot_points.astype(np.int32), color=0)


def add_noise(canvas: np.ndarray, gaussian_std: float, salt_pepper_prob: float, rng: np.random.Generator) -> np.ndarray:
    out = canvas.astype(np.float32)
    if gaussian_std and gaussian_std > 0:
        noise = rng.normal(0.0, gaussian_std, size=out.shape).astype(np.float32)
        out = out + noise
    if salt_pepper_prob and salt_pepper_prob > 0:
        probs = rng.random(out.shape)
        out[probs < (salt_pepper_prob / 2.0)] = 0.0
        out[probs > (1.0 - salt_pepper_prob / 2.0)] = 255.0
    out = np.clip(out, 0.0, 255.0).astype(np.uint8)
    return out


def generate_split(split_name: str, num_images: int, cfg: Dict) -> None:
    image_size = int(cfg["image_size"])
    background_white = str(cfg.get("background", "white")).lower() == "white"
    gaussian_std = float(cfg.get("noise", {}).get("gaussian_std", 0.0))
    salt_pepper_prob = float(cfg.get("noise", {}).get("salt_pepper_prob", 0.0))
    output_dir = Path(cfg["output_dir"]) / split_name
    images_dir = output_dir / "images"
    labels_dir = output_dir / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    py_rng = random.Random(int(cfg.get("seed", 42)) + hash(split_name) % 1000)
    np_rng = np.random.default_rng(int(cfg.get("seed", 42)) + (len(split_name) * 11))

    for idx in tqdm(range(num_images), desc=f"{split_name}"):
        background_value = 255 if background_white else 0
        canvas = np.full((image_size, image_size), background_value, dtype=np.uint8)

        shapes = sample_shapes(py_rng, cfg)
        counts: Dict[str, int] = {"square": 0, "circle": 0, "triangle": 0, "star": 0}

        # Draw
        for s in shapes:
            draw_shape(canvas, s.class_name, s.center_x, s.center_y, s.size, s.angle_deg)
            counts[s.class_name] += 1

        # Noise
        canvas = add_noise(canvas, gaussian_std, salt_pepper_prob, np_rng)

        # Save
        image_name = f"img_{idx:06d}.png"
        label_name = f"img_{idx:06d}.json"
        cv2.imwrite(str(images_dir / image_name), canvas)

        label = {
            "square": counts["square"] > 0,
            "circle": counts["circle"] > 0,
            "triangle": counts["triangle"] > 0,
            "star": counts["star"] > 0,
            "counts": counts,
        }
        with open(labels_dir / label_name, "w", encoding="utf-8") as f:
            json.dump(label, f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic shape image generator")
    parser.add_argument("--config", type=str, default="configs/data.yaml", help="Path to data generation config")
    parser.add_argument("--output", type=str, default=None, help="Override output directory for images and labels")
    parser.add_argument("--seed", type=int, default=None, help="Override seed")
    parser.add_argument("--train", type=int, default=None, help="Override number of train images")
    parser.add_argument("--val", type=int, default=None, help="Override number of val images")
    parser.add_argument("--test", type=int, default=None, help="Override number of test images")
    args = parser.parse_args()

    user_cfg = try_load_yaml(args.config)
    cfg = merge_config(DEFAULT_CONFIG, user_cfg)
    if args.output is not None:
        cfg["output_dir"] = args.output
    if args.seed is not None:
        cfg["seed"] = int(args.seed)

    # Override split counts if provided
    if args.train is not None:
        cfg["num_images_train"] = int(args.train)
    if args.val is not None:
        cfg["num_images_val"] = int(args.val)
    if args.test is not None:
        cfg["num_images_test"] = int(args.test)

    # Ensure output root
    Path(cfg["output_dir"]).mkdir(parents=True, exist_ok=True)

    # Global seeding for python's random
    random.seed(int(cfg.get("seed", 42)))
    np.random.seed(int(cfg.get("seed", 42)))

    # Splits
    generate_split("train", int(cfg["num_images_train"]), cfg)
    generate_split("val", int(cfg["num_images_val"]), cfg)
    generate_split("test", int(cfg["num_images_test"]), cfg)

    print(f"[generate_shapes] Done. Output: {cfg['output_dir']}")


if __name__ == "__main__":
    main()


