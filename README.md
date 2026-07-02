# image-classifier-api

**A transfer-learning image classifier (ResNet18 / EfficientNet) with a FastAPI inference API.**

---

## What it does

This project takes an ImageNet-prepared backbone from torchvision, swaps its
classification head for one sized to **your** classes, fine-tunes it on an
ImageFolder-style dataset, and serves the resulting model behind a small
FastAPI app that returns the top-k predicted classes with confidence scores for
any uploaded image.

It is split so that the non-PyTorch logic (config, label-index mapping, dataset
discovery, request validation, prediction post-processing) lives in dependency-
free modules and is fully unit-tested **without** torch installed. The heavy
stack (torch, torchvision, fastapi) is only required to actually train or serve.

## Features

- **Transfer learning** on ResNet18 (default), ResNet50, EfficientNet-B0 or -B3.
- **`train` CLI** — replaces the head, fine-tunes, logs train/val loss + accuracy
  per epoch, and writes a self-describing checkpoint plus a `labels.json`.
- **`--freeze-backbone`** flag for head-only (linear-probe) training.
- **`serve` API** — `POST /predict` (validated image upload → top-k JSON) and
  `GET /health` liveness/readiness probe.
- **Auto device selection** — CUDA, Apple Silicon MPS, or CPU.
- **Robust upload validation** — MIME + size + magic-byte signature checks.
- **Green test suite by default** — torch-dependent tests `importorskip` cleanly;
  the pure-Python tests pass with only pytest installed.
- **Tiny bundled dataset** under `data/sample/` so the data pipeline is concrete
  and smoke-testable end to end.

## Architecture

```
 TRAIN                                     SERVE
 ─────                                     ─────
 data/                OneCycleLR           client
  ├─ class_a/    ──▶  ┌─────────────────┐   │
  └─ class_b/        │  fine-tune head  │   │ POST /predict
       │             │  (backbone frozen │   │  multipart/image
       ▼             │   optionally)    │   ▼
 ImageFolder         └────────┬────────┘ ┌────────────────────┐
 + augment.                   │          │  FastAPI (uvicorn) │
                              ▼          │  ┌──────────────┐  │
                      ┌───────────────┐  │  │  Predictor   │  │
                      │  model.pt     │  │  │   model.pt   │  │
                      │  + labels.json│─▶│  │   labels.json│  │
                      └───────────────┘  │  └──────┬───────┘  │
                                         │         │ logits   │
                                         │   softmax + top-k   │
                                         │         ▼          │
                                         │  {class: conf} JSON│
                                         └────────────────────┘
```

## Tech stack

| Layer            | Choice                                              |
| ---------------- | --------------------------------------------------- |
| Deep learning    | PyTorch, torchvision                                |
| Serving          | FastAPI, Uvicorn                                    |
| Image I/O        | Pillow                                              |
| Scheduling       | `OneCycleLR`, AdamW, label-smoothing CrossEntropy   |
| Testing          | pytest                                              |
| Packaging        | hatchling (src layout), PEP 621 metadata            |
| Python           | 3.11+ (3.11 / 3.12 recommended — see Notes)         |

## Quickstart

```bash
# 1. Clone and enter
git clone https://github.com/Ankurbarman1/image-classifier-api.git
cd image-classifier-api

# 2. Isolated env
python -m venv .venv && source .venv/bin/activate

# 3. Install dev deps only (lightweight, no torch) and verify the suite is green
pip install -e ".[dev]"
pytest

# 4. Install the full stack to actually train + serve (downloads ~2 GB)
pip install -e ".[all]"

# 5. Train on the bundled toy dataset (CPU works; GPU/MPS auto-detected)
train --data-dir data/sample --backbone resnet18 --epochs 10 --output models/model.pt

# 6. Serve
serve --host 0.0.0.0 --port 8000

# 7. Call it (in another terminal)
curl -s http://localhost:8000/health
curl -s -X POST http://localhost:8000/predict -F "file=@data/sample/circles/circles_000.png" | python -m json.tool
```

> `train` and `serve` are installed console scripts. If you prefer, use
> `python -m classifier.train ...` and `uvicorn classifier.serve:app` directly.

## Training (`train`)

```
train --data-dir <folder> --backbone resnet18 --epochs 10 --output models/model.pt
```

| Flag                | Default        | Description                                                        |
| ------------------- | -------------- | ------------------------------------------------------------------ |
| `--data-dir`        | _(required)_   | ImageFolder root (flat, or with `train/`+`val/` subdirs).          |
| `--backbone`        | `resnet18`     | One of `resnet18`, `resnet50`, `efficientnet_b0`, `efficientnet_b3`. |
| `--epochs`          | `10`           | Training epochs.                                                   |
| `--batch-size`      | `32`           | Mini-batch size.                                                   |
| `--lr`              | `3e-4`         | Peak LR for `OneCycleLR`.                                          |
| `--num-workers`     | `2`            | DataLoader workers.                                                |
| `--val-split`       | `0.2`          | Held-out fraction when no `train/`+`val/` split exists.            |
| `--freeze-backbone` | off            | Train only the new head (linear probe).                            |
| `--no-pretrained`   | off            | Skip ImageNet weights (train from scratch).                        |
| `--output`          | `models/model.pt` | Checkpoint path; `labels.json` is written next to it.           |
| `--seed`            | `42`           | RNG seed for reproducible splits.                                  |

Each epoch logs `train_loss`, `train_acc`, `val_loss`, `val_acc`, the current
LR, and wall-time. The checkpoint stores backbone, class list, state dict, and
the full training history so the serving layer is fully self-describing.

**Metrics:** TODO: add your metrics. Train on a real dataset and paste your
loss/accuracy curves and final validation accuracy here.

## Inference API (`serve`)

| Endpoint      | Method | Description                                                        |
| ------------- | ------ | ------------------------------------------------------------------ |
| `/`           | GET    | Service name, version, list of endpoints.                          |
| `/health`     | GET    | Liveness + model readiness (`model_loaded`, `backbone`, `num_classes`). |
| `/predict`    | POST   | `multipart/form-data` field `file` → top-k `{class, confidence}`.  |

`/predict` validates the declared `Content-Type`, the upload size (against
`MAX_IMAGE_MB`), and the file's magic bytes, returning `422` for any invalid
upload and `503` if the model is not loaded.

Example response:

```json
{
  "filename": "circles_000.png",
  "content_type": "image/png",
  "predictions": [
    {"class": "circles", "confidence": 0.812},
    {"class": "checkerboards", "confidence": 0.121},
    {"class": "stripes", "confidence": 0.067}
  ]
}
```

## Configuration

Read from environment variables (see `.env.example`) via
`classifier.config.load_settings()`. CLI flags take precedence where they overlap.

| Variable       | Default             | Description                                                            |
| -------------- | ------------------- | --------------------------------------------------------------------- |
| `MODEL_PATH`   | `models/model.pt`   | Trained checkpoint path.                                               |
| `LABELS_PATH`  | `models/labels.json`| Label-index JSON path.                                                |
| `BACKBONE`     | `resnet18`          | Informational at serve time (the checkpoint's stored backbone wins).   |
| `TOP_K`        | `3`                 | Predictions returned per `/predict` call.                              |
| `MAX_IMAGE_MB` | `10`                | Maximum accepted upload size in megabytes.                            |

## Testing

```bash
pip install -e ".[dev]"   # pytest (+ httpx for the API tests)
pytest -v
```

The torch/torchvision/fastapi-dependent tests (`tests/test_model.py`,
`tests/test_api.py`, and the training smoke test in `tests/test_train.py`) use
`pytest.importorskip(...)` and are **skipped automatically** when the heavy
stack is absent, so the suite is green on a fresh checkout with only pytest
installed. The pure-Python tests cover config parsing, label-index mapping,
dataset discovery, upload validation, and prediction ranking.

## Project structure

```
image-classifier-api/
├── README.md
├── LICENSE                         # MIT
├── pyproject.toml                  # packaging + optional extras ([train]/[serve]/[all]/[dev])
├── Dockerfile                      # CPU inference server image
├── .env.example
├── .gitignore
├── data/
│   └── sample/                     # bundled synthetic dataset (3 classes, 12 imgs each)
│       ├── checkerboards/
│       ├── circles/
│       └── stripes/
├── models/                         # git-ignored except this README's placeholder
│   └── .gitkeep
├── src/
│   └── classifier/
│       ├── __init__.py
│       ├── config.py               # env-driven settings (stdlib only)
│       ├── labels.py               # class-index mapping (stdlib only)
│       ├── dataset.py              # ImageFolder discovery (stdlib only)
│       ├── validation.py           # upload MIME/size/magic-byte checks (stdlib only)
│       ├── predictions.py          # softmax + top-k ranking (stdlib only)
│       ├── model.py                # backbone build, checkpoint I/O (torch lazy)
│       ├── transforms.py           # canonical torchvision transforms (torch lazy)
│       ├── train.py                # `train` CLI + training loop (torch lazy)
│       ├── serve.py                # `serve` CLI + FastAPI app (fastapi/torch lazy)
│       └── generate_samples.py     # regenerates data/sample/ (Pillow)
└── tests/
    ├── conftest.py
    ├── test_config.py             # torch-free
    ├── test_labels.py             # torch-free
    ├── test_dataset.py            # torch-free
    ├── test_validation.py         # torch-free
    ├── test_predictions.py        # torch-free
    ├── test_sample_dataset.py     # torch-free (bundled data smoke test)
    ├── test_model.py              # importorskip torch
    ├── test_api.py                # importorskip torch/fastapi
    └── test_train.py              # parser: torch-free; smoke: importorskip torch
```

## Dataset format

Standard torchvision `ImageFolder` layout — one subdirectory per class:

```
data/sample/
├── checkerboards/   # *.png / *.jpg / ...
├── circles/
└── stripes/
```

Point `--data-dir` at either:

- **Flat layout** — class folders directly under the root. `train` holds out
  `--val-split` (default 20%) of each list, stratified by random split.
- **Split layout** — `root/train/` and `root/val/` mirroring the same class
  folders. Detected and used automatically when both subdirs exist.

Class names are sorted alphabetically to assign integer labels (matching
`ImageFolder` semantics), so the same directory always yields the same mapping.

## Notes & limitations

- **The bundled dataset is synthetic.** `data/sample/` exists only to make the
  repo self-contained and the data pipeline concrete. Accuracy on it is
  meaningless — train on real data for real results.
- **PyTorch is heavy.** Core package install (`pip install -e .`) pulls nothing;
  `pip install -e ".[all]"` downloads ~2 GB of torch/torchvision wheels.
- **Python wheel availability.** torch wheels lag CPython releases — 3.11 and
  3.12 are the safest choices. Python 3.13/3.14 may lack prebuilt wheels.
- **Pretrained weights** are downloaded by torchvision on first run and cached
  locally thereafter (requires internet on first use).
- **Not production-hardened.** No auth, rate limiting, or horizontal-scale
  state management. Front it with an API gateway / auth proxy before exposing it.
- **Single-image `/predict`.** Batch inference is not exposed; batch the client
  side or extend the endpoint if you need it.

## License

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 Ankur Barman.
