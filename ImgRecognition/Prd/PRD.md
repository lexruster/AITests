## PRD — Synthetic Shape Recognition Mini‑Project

### 1) Objective
Build a small, fast model that recognizes basic shapes — square, circle, triangle, star — in simple black‑and‑white images generated synthetically. Start with multi‑label presence classification (which shapes are present). Optionally extend to detection (bounding boxes) after the baseline.

### 2) Success Criteria
- Macro F1 ≥ 0.98 on a held‑out synthetic test set (presence classification)
- Inference latency ≤ 2 ms per 256×256 image on RTX 4080 (FP16)
- Training completes in ≤ 15 minutes on RTX 4080 for the baseline

### 3) Non‑Goals (for v1)
- Photorealistic images or real‑world generalization beyond synthetic domain
- Instance segmentation or polygon masks
- Heavy models; keep parameters small and throughput high

### 4) Scope and Phases
- Phase 0 — Repo scaffolding and configs
  - Create directories, config files, and simple CLI wrappers.

- Phase 1 — Synthetic data generation (classification labels)
  - Generate 256×256 grayscale images with randomized shapes (count, position, size, rotation, optional overlap, optional noise).
  - Output: PNG images + JSON labels with multi‑label presence and per‑class counts.
  - Splits: train 10k, val 1k, test 1k (adjustable via config).

- Phase 2 — Baseline model: multi‑label classifier (PyTorch)
  - Small custom CNN (3–4 conv blocks, global average pooling, sigmoid head of size 4).
  - Loss: BCEWithLogitsLoss; Optimizer: AdamW; Scheduler: cosine; AMP enabled.
  - Augmentations: random rotations, scale, translation, brightness/contrast, light Gaussian noise.

- Phase 3 — Evaluation and robustness
  - Metrics: per‑class Precision/Recall/F1, macro F1, ROC‑AUC, Hamming loss.
  - Stress tests: large/small shapes, heavy rotation, multiple overlapping shapes, added noise.

- Phase 4 (optional) — Detection
  - Labels: add per‑instance bounding boxes during generation.
  - Approach A: tiny detector (e.g., YOLOv5n/YOLOv8n fine‑tune).
  - Approach B: classical CV heuristic detector as a baseline (contours/Hough + shape tests).

- Phase 5 — Inference interfaces
  - CLI: single image or folder prediction -> JSON/text.
  - Local API: FastAPI endpoint for image upload and prediction.
  - Optional web UI (Vite + Vue + Tailwind) for drag‑and‑drop.

### 5) Data Specification
- Image
  - Size: default 256×256 (configurable), grayscale (1‑channel), background white or black.
  - Shapes: square, circle, triangle, star; filled by default; optional outline mode.
  - Randomization: number of shapes [0..6], per‑class probability; size range (min/max pixels), rotation [0..360°], translation anywhere in frame; allow overlaps with configurable probability; noise (Gaussian, salt‑pepper) optional.

- Labels (classification v1)
  - JSON per image: { "square": bool, "circle": bool, "triangle": bool, "star": bool, "counts": { class->int } }

- Labels (detection optional)
  - JSON per image: list of objects { class, bbox: [cx, cy, w, h] normalized, angle_deg }.

### 6) Model Specification (v1 classification)
- Architecture
  - 3–4 Conv blocks (Conv → BatchNorm → ReLU), channel progression ≈ [16, 32, 64, 128].
  - Striding and/or pooling to reduce resolution; GlobalAveragePooling; Linear(128→4) + sigmoid.
  - Parameters ≈ 0.3–1.0M for speed and simplicity.

- Training
  - Loss: BCEWithLogitsLoss; class weights if imbalance observed.
  - Optimizer: AdamW (lr=3e‑4), weight_decay=1e‑2, cosine schedule, warmup.
  - Batch size: 128 (tune by VRAM), epochs: 20–30, early stop on val macro F1.
  - Mixed precision (torch.cuda.amp) and cudnn.benchmark=True.

- Augmentations
  - Albumentations: RandomRotate90 / ShiftScaleRotate, GaussianNoise, RandomBrightnessContrast, Horizontal/VerticalFlip.

### 7) Metrics and Reporting
- Per‑class Precision/Recall/F1; Macro F1 target ≥ 0.98.
- ROC‑AUC per class; Hamming loss.
- Confusion breakdown on synthesized stress subsets.
- Throughput (images/sec) and latency (ms) on RTX 4080.

### 8) Deliverables
- Data generation
  - src/data_gen/generate_shapes.py — produce images and labels.
  - configs/data.yaml — ranges and probabilities for synthesis.

- Training
  - src/train/train_classifier.py — train loop with logging and checkpoints.
  - src/models/simple_cnn.py — small CNN architecture.
  - configs/train_classifier.yaml — hyperparameters and paths.

- Evaluation
  - src/train/eval_classifier.py — compute metrics, plots, and reports.

- Inference
  - src/infer/predict.py — CLI for single/folder inference.
  - src/server/app.py — FastAPI app exposing /predict.

- Optional UI
  - web/ (Vite + Vue + Tailwind) — drag‑and‑drop image, show predicted tags.

### 9) Project Structure
```
.
├─ Prd/
│  └─ PRD.md
├─ configs/
│  ├─ data.yaml
│  └─ train_classifier.yaml
├─ data/
│  ├─ raw/           # synthetic images and labels
│  ├─ processed/     # any cached datasets
│  └─ samples/       # small sample set for smoke tests
├─ checkpoints/
├─ logs/
├─ src/
│  ├─ data_gen/
│  │  └─ generate_shapes.py
│  ├─ models/
│  │  └─ simple_cnn.py
│  ├─ train/
│  │  ├─ train_classifier.py
│  │  └─ eval_classifier.py
│  ├─ infer/
│  │  └─ predict.py
│  └─ server/
│     └─ app.py
└─ web/              # optional UI (Vite + Vue + Tailwind)
```

### 10) Environment and Tooling
- Python 3.10 (64‑bit)
- PyTorch (CUDA 12.x build), Torchvision, Torchaudio
- OpenCV‑Python (headless), NumPy, SciPy, scikit‑image
- Albumentations, TQDM, Matplotlib, Rich
- FastAPI, Uvicorn, Pydantic
- Optional: Hydra for configs; TensorBoard for logs

### 11) Risks and Mitigations
- Synthetic bias: may not generalize to real images → keep scope synthetic; add stress variants.
- Overlaps causing ambiguous labels → maintain counts and optional detection labels; ensure class balance.
- Windows CUDA setup pitfalls → install matching PyTorch CUDA wheels; verify with a GPU check script.

### 12) Timeline (indicative)
- Day 1: Data generation + baseline model scaffolding
- Day 2: Training + evaluation + stress tests
- Day 3: Inference CLI + FastAPI; optional UI

### 13) Acceptance Tests
- Run full evaluation on test split → Macro F1 ≥ 0.98
- Predict on a folder of 20 mixed images → Correct tags for ≥ 19/20
- Inference latency ≤ 2 ms/image on RTX 4080 with FP16 batch inference

### 14) Next Steps
1) Set up Python + GPU dependencies on Windows.
2) Implement data generator and produce initial dataset (small sample first).
3) Implement baseline CNN and train.
4) Evaluate; iterate augmentations/hyperparameters to hit target.
5) Ship inference CLI + API; consider optional UI.


