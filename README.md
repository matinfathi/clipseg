# CLIPSeg Detection API

Zero-shot object **segmentation and bounding-box detection** served as a REST API, powered by the [CLIPSeg (CIDAS/clipseg-rd64-refined)](https://huggingface.co/CIDAS/clipseg-rd64-refined) vision-language model.

Send any image and a list of natural-language labels (`"bed"`, `"chair"`, `"window"`, …) — no training or fine-tuning required.

---

## Table of Contents

- [Features](#features)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
  - [1 — Local (uv)](#1--local-uv)
  - [2 — Docker (x86 / GPU)](#2--docker-x86--gpu)
  - [3 — Docker (NVIDIA Jetson)](#3--docker-nvidia-jetson)
- [API Reference](#api-reference)
  - [POST /detect](#post-detect)
  - [POST /segment](#post-segment)
- [Configuration](#configuration)
- [Scripts](#scripts)
- [Model](#model)
- [License](#license)

---

## Features

| Capability | Details |
|---|---|
| **Zero-shot detection** | Describe objects in plain English — no labelled training data needed |
| **Two detection modes** | `polygon` (tight 4-point hull) or `rectangle` (axis-aligned bounding box) |
| **Tile-based segmentation** | `/segment` endpoint returns a boolean tile mask for occupancy / free-space analysis |
| **GPU & Jetson ready** | Ships two Dockerfiles — one for standard CUDA, one for NVIDIA Jetson (JetPack 6) |
| **FastAPI + uvicorn** | Production-grade async HTTP server with auto-generated OpenAPI docs |

---

## Architecture

```
┌─────────────────────────────────────────────────────┐
│                  REST Client                        │
│           (image + text labels)                     │
└──────────────────┬──────────────────────────────────┘
                   │  HTTP POST
         ┌─────────▼──────────┐
         │   FastAPI Server   │
         │  main.py  │  clipseg_tile.py │
         └─────────┬──────────┘
                   │
         ┌─────────▼──────────┐
         │   ObjectDetector   │   ← detection.py
         │  (CLIPSeg model)   │
         └─────────┬──────────┘
                   │
         ┌─────────▼──────────┐
         │  HuggingFace       │
         │  CLIPSeg rd64      │   ← models/clipseg/
         └────────────────────┘
```

**Key modules:**

| File | Role |
|---|---|
| `main.py` | FastAPI app — `/detect` endpoint (polygon & rectangle modes) |
| `detection.py` | `ObjectDetector` class: CLIPSeg inference, mask post-processing, polygon approximation |
| `clipseg_tile.py` | FastAPI app — `/segment` endpoint returning a boolean tile mask |

---

## Project Structure

```
clipseg/
├── main.py                  # FastAPI entry point — /detect endpoint
├── detection.py             # Core detection logic (ObjectDetector class)
├── clipseg_tile.py          # Alternative FastAPI app — /segment tile endpoint
│
├── scripts/
│   ├── test_api.py          # Quick latency test against the /detect endpoint
│   └── test_detection.py    # Standalone CLI script for local detection testing
│
├── data/
│   ├── new/                 # Sample images (current dataset)
│   └── old/                 # Sample images (legacy dataset)
│
├── models/
│   └── clipseg/             # CLIPSeg rd64-refined weights (git-lfs / local)
│
├── docker/
│   ├── Dockerfile           # Standard x86 + CUDA image
│   └── Dockerfile.jetson    # NVIDIA Jetson (JetPack 6 / L4T r36) image
│
├── test.ipynb               # Exploratory notebook
├── pyproject.toml           # Project metadata & dependencies (uv)
├── requirements.txt         # Pinned deps for Docker / pip installs
├── uv.lock                  # Reproducible lock file (uv)
├── .env.example             # Environment variable template
├── .gitignore
└── README.md
```

> **Note:** `data/` and `models/` are excluded from Git (see `.gitignore`).  
> Download or symlink them before running.

---

## Quick Start

### Prerequisites

- Python ≥ 3.12  
- [uv](https://github.com/astral-sh/uv) (recommended) **or** pip  
- CUDA-capable GPU recommended (falls back to CPU automatically)

---

### 1 — Local (uv)

```bash
# Clone the repository
git clone <your-repo-url>
cd clipseg

# Install dependencies
uv sync

# Copy and review environment variables
cp .env.example .env

# Download the model weights from HuggingFace Hub
git clone https://huggingface.co/CIDAS/clipseg-rd64-refined models/clipseg

# Start the API server
uv run uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

The interactive API docs will be available at **http://localhost:8000/docs**.

---

### 2 — Docker (x86 / GPU)

```bash
docker build -f Dockerfile -t clipseg-api .

# CPU only
docker run -p 8000:8000 clipseg-api

# With GPU
docker run --gpus all -p 8000:8000 clipseg-api
```

---

### 3 — Docker (NVIDIA Jetson)

```bash
docker build -f Dockerfile.jetson -t clipseg-api-jetson .
docker run --runtime nvidia -p 8000:8000 clipseg-api-jetson
```

---

## API Reference

### `POST /detect`

Detect objects in an image and return bounding-box coordinates.

**Request** — `multipart/form-data`

| Field | Type | Required | Default | Description |
|---|---|---|---|---|
| `file` | image file | ✅ | — | Input image (JPEG, PNG, …) |
| `texts` | `string[]` | ✅ | `["bed"]` | Object labels to search for |
| `mode` | `string` | ❌ | `polygon` | `polygon` or `rectangle` |

**Response** — `application/json`

```json
{
  "bounding_boxes": [[[x1,y1],[x2,y2],[x3,y3],[x4,y4]]],
  "labels": ["bed"],
  "processed_image": "<base64-encoded JPEG>"
}
```

**Example (curl)**

```bash
curl -X POST http://localhost:8000/detect \
  -F "file=@data/old/hospital_room.jpg" \
  -F "texts=bed" \
  -F "texts=chair" \
  -F "mode=polygon"
```

---

### `POST /segment`

Run tile-based segmentation and return a boolean occupancy mask.

**Request** — `multipart/form-data`

| Field | Type | Default | Description |
|---|---|---|---|
| `file` | image file | — | Input image |
| `objects_to_detect` | `string` | — | Comma-separated labels, e.g. `"bed,chair"` |
| `threshold` | `float` | `0.5` | Sigmoid threshold |
| `min_area` | `int` | `100` | Minimum contour area (px²) |
| `square_size` | `int` | `12` | Tile size in pixels |

**Response** — `application/json`

```json
{
  "tile_mask_shape": [H, W],
  "tile_mask": [[0, 1, 1, ...], ...]
}
```

**Example (curl)**

```bash
curl -X POST http://localhost:8000/segment \
  -F "file=@data/new/image.png" \
  -F "objects_to_detect=bed,person" \
  -F "threshold=0.4" \
  -F "square_size=16"
```

---

## Configuration

Copy `.env.example` to `.env` and adjust the values:

| Variable | Default | Description |
|---|---|---|
| `MODEL_PATH` | `models/clipseg` | Local path or HuggingFace Hub model ID |
| `DEVICE` | `cuda` | `cuda` or `cpu` |
| `DETECTION_THRESHOLD` | `0.5` | Sigmoid threshold (0–1) |
| `MIN_AREA` | `1000` | Minimum contour area to keep (px²) |
| `HOST` | `0.0.0.0` | Server bind address |
| `PORT` | `8000` | Server port |
| `HF_TOKEN` | *(unset)* | HuggingFace token (only for private/gated models) |

---

## Scripts

Located in `scripts/` — intended for development and testing.

### `scripts/test_api.py`

Benchmarks the `/detect` endpoint with 5 sequential requests and prints per-request latency.

```bash
# Edit the `url` and `image_path` variables first, then:
python scripts/test_api.py
```

### `scripts/test_detection.py`

Runs detection locally (no server) and displays the annotated image via matplotlib.

```bash
python scripts/test_detection.py
```

---

## Model

This project uses **[CIDAS/clipseg-rd64-refined](https://huggingface.co/CIDAS/clipseg-rd64-refined)**, a compact vision-language segmentation model based on CLIP.

> Lüddecke, T. & Ecker, A. (2022). *Image Segmentation Using Text and Image Prompts*.  
> CVPR 2022. [arXiv:2112.10003](https://arxiv.org/abs/2112.10003)

The model weights are not included in this repository. Download them with:

```bash
# via git-lfs
git clone https://huggingface.co/CIDAS/clipseg-rd64-refined models/clipseg

# or via the HuggingFace Hub Python library
python -c "from transformers import CLIPSegForImageSegmentation; CLIPSegForImageSegmentation.from_pretrained('CIDAS/clipseg-rd64-refined')"
```

---

## License

This project is licensed under the **MIT License**.  
The CLIPSeg model is subject to its own [license](https://huggingface.co/CIDAS/clipseg-rd64-refined).
