# Surface Defect Detection System

Production-oriented computer vision stack for **manufacturing surface inspection**. An image goes in; the system returns **PASS (good)** or **REJECT (defective)** with a confidence score.

| Component | Stack | Role |
|-----------|-------|------|
| **Pre-processing** | OpenCV | Thresholding, morphology, resize, augmentation |
| **Classification** | PyTorch | CNN: `good` vs `defective` |
| **API** | FastAPI | HTTP endpoint for cameras / PLCs / sorting lines |

---

## First step — every time you open a terminal

```bash
cd ~/Projects/surface-defect-detection
source .venv/bin/activate
export PYTHONPATH=$(pwd)
```

You should see `(.venv)` in your prompt. Run this before any other command below.

---

## One-time setup (new machine only)

```bash
cd ~/Projects/surface-defect-detection
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=$(pwd)
```

Optional — visual demo window (recommended on desktop):

```bash
pip install matplotlib
```

---

## Run from start to end (full demo)

```bash
# 0. Activate (every session)
cd ~/Projects/surface-defect-detection
source .venv/bin/activate
export PYTHONPATH=$(pwd)

# 1. Generate synthetic demo images (20 good + 20 defective)
python scripts/create_sample_data.py

# 2. Train model → saves models/checkpoints/best.pt
python scripts/train_model.py

# 3. Visual demo report (terminal + image grid)
python scripts/demo_report.py

# 4. Start API (keep this terminal open)
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

In a **second terminal** (activate venv there too):

```bash
curl -s http://localhost:8000/health | python3 -m json.tool

curl -s -X POST "http://localhost:8000/v1/predict" \
  -F "file=@data/raw/defective/sample_005.png" | python3 -m json.tool
```

**API docs in browser:** http://localhost:8000/docs

---

## Project structure

```
surface-defect-detection/
├── api/                      # FastAPI microservice
├── config/settings.yaml      # All tunables
├── data/raw/
│   ├── good/                 # OK surfaces
│   └── defective/            # Defective surfaces
├── dl_service/               # PyTorch model, training, inference
├── pipeline/                 # OpenCV orchestration
├── scripts/
│   ├── create_sample_data.py # Synthetic demo dataset
│   ├── train_model.py        # Train → best.pt
│   ├── demo_report.py        # Presentation demo (table + visuals)
│   ├── predict_image.py      # Test any single image
│   ├── run_augmentation.py   # OpenCV data augmentation
│   └── benchmark_inference.py
├── models/checkpoints/best.pt
├── outputs/                  # Demo reports, predictions, visuals
└── requirements.txt
```

---

## Scripts reference

| Script | Purpose |
|--------|---------|
| `create_sample_data.py` | Create 20 good + 20 synthetic images for testing |
| `train_model.py` | Train CNN; saves `models/checkpoints/best.pt` |
| `demo_report.py` | Run 6 test images; saves report + visual grid |
| `predict_image.py` | Test **your own** image file |
| `run_augmentation.py` | Expand dataset with OpenCV transforms |
| `benchmark_inference.py` | Measure inference latency (ms) |

### Demo report (best for presentations)

```bash
python scripts/demo_report.py
```

**Outputs:**

| File | Use |
|------|-----|
| `outputs/demo_report.txt` | Text table — screenshot for slides |
| `outputs/demo_report.json` | Machine-readable results |
| `outputs/demo_visual.png` | Image grid — input + PASS/REJECT labels |

```bash
xdg-open outputs/demo_visual.png
```

Skip popup window:

```bash
python scripts/demo_report.py --no-show
```

### Predict on any image

```bash
python scripts/predict_image.py --image /path/to/photo.jpg --show
```

**Important:** Put a **space** before `--show`:

```bash
# ✓ Correct
python scripts/predict_image.py --image ~/Downloads/photo.jpeg --show

# ✗ Wrong (file not found)
python scripts/predict_image.py --image ~/Downloads/photo.jpeg--show
```

Annotated result: `outputs/predictions/photo_result.png`

**Note:** The model learns **surface good vs defective**, not “good/bad photo of anything.” Results on humans, animals, or unrelated photos are **not meaningful** unless you retrain with your own labels.

---

## Using your own data

1. Copy images into:

```
data/raw/good/        ← clean surfaces you accept
data/raw/defective/   ← surfaces with scratches, pits, stains, etc.
```

Supported: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.tif`, `.tiff`

2. Retrain:

```bash
python scripts/train_model.py
```

3. Test:

```bash
python scripts/predict_image.py --image /path/to/test.jpg --show
python scripts/demo_report.py
```

**Recommended:** 100+ images per class for production; 20+ minimum for experiments.

Optional augmentation:

```bash
python scripts/run_augmentation.py \
  --input data/raw/defective \
  --output data/processed/defective \
  --variants 5
```

---

## API

### Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Service status; `model_loaded: true/false` |
| `POST` | `/v1/predict` | Upload image → JSON result |
| `POST` | `/v1/predict/raw` | Same + full timing metadata |

### Example request

```bash
curl -X POST "http://localhost:8000/v1/predict" \
  -F "file=@data/raw/defective/sample_005.png"
```

### Example response

```json
{
  "defect_detected": true,
  "confidence": 0.8417,
  "predicted_class": "defective",
  "probabilities": {
    "good": 0.1583,
    "defective": 0.8417
  },
  "pipeline": {
    "preprocessing_applied": true,
    "architecture": "micro_flaw_net",
    "inference_ms": 18.12
  }
}
```

| Field | Sorting line meaning |
|-------|----------------------|
| `defect_detected: false` | **PASS** — accept part |
| `defect_detected: true` | **REJECT** — divert / solenoid |
| `confidence` | Use with threshold (e.g. reject if ≥ 0.85) |

### Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `SDD_CONFIG` | `config/settings.yaml` | Config path |
| `SDD_CHECKPOINT` | `models/checkpoints/best.pt` | Model weights |

---

## Configuration

Edit `config/settings.yaml`:

| Key | Description |
|-----|-------------|
| `model.architecture` | `micro_flaw_net` or `resnet18` |
| `inference.confidence_threshold` | PASS/REJECT cutoff (default 0.5) |
| `training.target_accuracy` | Stop when val accuracy reached (default 0.94) |
| `training.force_cpu` | `true` = skip GPU (useful with driver mismatches) |

---

## Training output — how to read it

```text
Epoch 013 | val_acc=1.0000 val_bal_acc=1.0000 | recall(good)=1.00 recall(defective)=1.00
val_confusion [rows=true, cols=pred]:
[[5 0]
 [0 5]]
```

| Metric | Meaning |
|--------|---------|
| `val_acc` | Fraction correct on validation set |
| `val_bal_acc` | Average recall across both classes |
| `recall(good)` / `recall(defective)` | Per-class detection rate |
| Confusion matrix | Rows = true label, cols = prediction; diagonal = correct |

Checkpoint: `models/checkpoints/best.pt`

---

## Deep learning

### Models

- **MicroFlawNet** (default) — lightweight CNN for micro-scratches and pits
- **ResNet18** — stronger baseline; set in `config/settings.yaml`

### Reaching ~94% validation accuracy

1. Use **real line-capture** images, not only synthetic data
2. Keep **balanced** good/defective folders (augment rare defects)
3. Train and infer with the **same** OpenCV preprocessing (`preprocess=true`)
4. Ensure defects are **≥ ~50 pixels** wide in the crop
5. Tune `inference.confidence_threshold` on a hold-out set
6. Switch to `resnet18` if MicroFlawNet plateaus

---

## OpenCV pipeline (why these steps)

| Step | Purpose |
|------|---------|
| **Otsu threshold** | Stable lighting; separates scratches from background |
| **Adaptive threshold** | Uneven illumination on curved/reflective parts |
| **Morphology open/close** | Remove dust specks; connect broken scratch lines |
| **Rotation / scale / perspective** | Simulate belt misalignment and camera variation (training only) |

---

## Troubleshooting

### CUDA warning: NVIDIA driver too old

Training uses **CPU** when `training.force_cpu: true` in config. Safe to ignore for demo. To use GPU: update drivers or install matching PyTorch from [pytorch.org](https://pytorch.org).

### Demo window does not open

OpenCV is installed headless (no GUI). Options:

```bash
pip install matplotlib
python scripts/demo_report.py
```

Or open the saved image:

```bash
xdg-open outputs/demo_visual.png
```

### `SKIP (not found)` on predict

Missing space before flags, or wrong path:

```bash
python scripts/predict_image.py --image /full/path/to/file.jpg --show
```

### API returns `model_loaded: false`

Train first:

```bash
python scripts/train_model.py
```

### Poor accuracy on random photos

Expected — model is trained for **surface defects**, not general images. Add your labeled data and retrain.

---

## Tests

```bash
pytest tests/ -q
```

---

## Quick command cheat sheet

```bash
# Every session
cd ~/Projects/surface-defect-detection && source .venv/bin/activate && export PYTHONPATH=$(pwd)

# Full pipeline
python scripts/create_sample_data.py
python scripts/train_model.py
python scripts/demo_report.py

# Any image
python scripts/predict_image.py --image PATH --show

# API
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

---

## License

MIT — use and adapt for manufacturing / portfolio / line integration.
