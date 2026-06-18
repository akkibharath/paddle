# PaddleOCR-VL on OVHcloud AI Deploy

This guide walks through packaging [PaddleOCR-VL](https://huggingface.co/PaddlePaddle/PaddleOCR-VL) in a custom Docker image, pushing it to the OVHcloud Managed Private Registry, and deploying it on **OVHcloud AI Deploy** as a GPU-backed HTTP inference service.

## Introduction

**PaddleOCR-VL** is a compact vision-language model (VLM) from the [PaddlePaddle](https://www.paddlepaddle.org.cn/) ecosystem, designed for **document parsing** and **OCR**. It combines:

- **PP-DocLayoutV2** — layout detection and reading-order analysis
- **PaddleOCR-VL-0.9B** — a 0.9B-parameter VLM (NaViT-style visual encoder + ERNIE-4.5-0.3B language model)

The model supports **109 languages** and can extract text, tables, formulas, and charts from complex documents (scanned PDFs, multi-column layouts, handwritten notes, etc.), returning structured JSON output.

This demo wraps the model in a **FastAPI** service (`app.py`) so clients can send an image URL or base64 payload and receive parsed results over HTTP.

## Objective

Deploy PaddleOCR-VL on OVHcloud AI Deploy with:

1. A custom **Dockerfile** that pre-downloads model weights and installs GPU dependencies
2. A **Python inference app** exposing `/health` and `/predict`
3. Image **build → tag → push** to the OVHcloud container registry
4. Deployment via the **`ovhai` CLI** on a GPU flavor

## Requirements

- An OVHcloud account with a **Public Cloud** project
- An **AI Deploy** project and AI Deploy user credentials
- The [OVHcloud AI CLI (`ovhai`)](https://help.ovhcloud.com/csm/en-gb-public-cloud-ai-cli) installed locally
- **Docker** installed locally (or on an OVHcloud Public Cloud instance with Docker)
- A machine with **NVIDIA GPU + CUDA 12.6** support for building/testing the GPU image (recommended)
- Access to the OVHcloud **Managed Private Registry** (create one in the control panel if needed)

## Project structure

```
PaddlePaddle/
├── app.py              # FastAPI inference service
├── Dockerfile          # GPU image with model + dependencies
├── run-paddle.sh       # Deploy app on AI Deploy
├── delete-paddle.sh    # Remove the deployed app
├── test_paddleocr.py   # Client script to test the live deployment
└── README.md
```

---

## Step 1 — Understand the PaddleOCR-VL model

### What it does

PaddleOCR-VL runs a two-stage pipeline:

| Stage | Component | Role |
|-------|-----------|------|
| Layout | `PP-DocLayoutV2` | Detects document regions (text blocks, tables, figures) and reading order |
| Recognition | `PaddleOCR-VL-0.9B` | Parses each region into structured content (text, LaTeX, tables, etc.) |

### Model files used in this demo

The Dockerfile clones the official Hugging Face repository into `/workspace/model_repo`:

- `model.safetensors` — VLM weights
- `PP-DocLayoutV2/` — layout detection model directory

These paths are referenced in `app.py` via the `MODEL_ROOT` environment variable (default: `/workspace/model_repo`).

### Why bake the model into the image?

Unlike workflows that mount Object Storage volumes at runtime, this demo **pre-downloads** the model during `docker build` using `git lfs`. That keeps deployment simple (no extra volume mount) at the cost of a larger image. For production, see [Optional — Mount model weights from Object Storage](#optional--mount-model-weights-from-object-storage) below.

---

## Step 2 — Create the Python inference app

The service lives in `app.py`. It uses **FastAPI** and lazy-loads the PaddleOCR pipeline on the first `/predict` call so the container can start quickly and `/health` stays responsive.

### Key design choices

1. **Lazy loading** — `get_pipeline()` is cached with `@lru_cache`; the heavy model loads only when inference is requested.
2. **Environment variables** — `MODEL_ROOT` and `PIPELINE_VERSION` configure model paths without code changes.
3. **Two input modes** — clients send either a public `image_url` or an `image_base64` string.
4. **JSON output** — results are serialized via PaddleOCR's `save_to_json` helper.

### API endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Returns `{"status": "ok", "model_root": "..."}` |
| `POST` | `/predict` | Runs OCR/VL inference on an image |

### Request body (`POST /predict`)

```json
{
  "image_url": "https://example.com/document.png"
}
```

or

```json
{
  "image_base64": "<base64-encoded image bytes>"
}
```

### Minimal app skeleton

If you are building from scratch, the core structure looks like this:

```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from functools import lru_cache
import os

app = FastAPI(title="PaddleOCR-VL inference service")

class PredictRequest(BaseModel):
    image_url: str | None = None
    image_base64: str | None = None

@lru_cache(maxsize=1)
def get_pipeline():
    from paddleocr import PaddleOCRVL
    return PaddleOCRVL(
        pipeline_version=os.getenv("PIPELINE_VERSION", "v1"),
        layout_detection_model_dir=os.path.join(os.getenv("MODEL_ROOT"), "PP-DocLayoutV2"),
        vl_rec_model_dir=os.getenv("MODEL_ROOT"),
    )

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(req: PredictRequest):
    pipeline = get_pipeline()
    # load image from URL or base64, then:
    # outputs = pipeline.predict(...)
    # return {"results": [...]}
```

See the full implementation in [`app.py`](app.py), including error handling and JSON serialization.

### Local dependencies (installed in Docker, not on host)

```
paddlepaddle-gpu==3.2.1        # CUDA 12.6 wheel
paddleocr[doc-parser]>=3.4.0
fastapi==0.111.0
uvicorn[standard]==0.30.1
requests, pillow, numpy
```

---

## Step 3 — Create the Dockerfile

The [`Dockerfile`](Dockerfile) builds a CUDA 12.6 runtime image aligned with the `paddlepaddle-gpu` cu126 wheel.

### Dockerfile breakdown

| Step | Purpose |
|------|---------|
| `FROM nvidia/cuda:12.6.0-cudnn-runtime-ubuntu22.04` | GPU runtime base matching PaddlePaddle CUDA 12.6 |
| System packages | Python, git, git-lfs, OpenCV/OpenGL libs |
| `pip install paddlepaddle-gpu` | GPU-enabled PaddlePaddle from the official cu126 index |
| `pip install paddleocr[doc-parser]` | PaddleOCR with document parser extras + FastAPI stack |
| `ENV HOME=/workspace` | Required by OVHcloud AI Deploy runtime |
| `git clone` + `git lfs pull` | Pre-download PaddleOCR-VL weights into `/workspace/model_repo` |
| `COPY app.py` | Copy the inference service |
| `chown -R 42420:42420 /workspace` | Grant access to the OVHcloud runtime user (UID **42420**) |
| `EXPOSE 8080` | HTTP port (must match `--default-http-port` at deploy time) |
| `CMD uvicorn ...` | Start the FastAPI server |

> **Important:** OVHcloud AI Deploy runs containers as UID `42420`. Always `chown` writable directories and set `HOME=/workspace`.

---

## Step 4 — Build the Docker image

From the `PaddlePaddle/` directory:

```bash
cd demo12-ai-deploy/PaddlePaddle

docker build -t paddleocr-vl:latest .
```

The build can take a while: it downloads several GB of model weights via Git LFS and installs GPU Python packages.

Verify the image locally (requires an NVIDIA GPU):

```bash
docker run --gpus all -p 8080:8080 paddleocr-vl:latest
```

Then test:

```bash
curl http://localhost:8080/health
```

---

## Step 5 — Tag and push to the OVHcloud registry

### 5.1 Find your registry address

```bash
ovhai registry list
```

Example output address:

```
5q65rxxx.c1.gra9.container-registry.ovh.net
```

### 5.2 Log in to the registry

Use the credentials shown in the OVHcloud control panel (Managed Private Registry → Users):

```bash
docker login -u <registry-user> -p <registry-password> \
  5q65rxxx.c1.gra9.container-registry.ovh.net
```

### 5.3 Tag the image

Replace `<registry>`, `<project>`, and `<image>` with your values:

```bash
export REGISTRY=5q65rxxx.c1.gra9.container-registry.ovh.net
export IMAGE=${REGISTRY}/paddle-ai/paddleocr-vl:latest

docker tag paddleocr-vl:latest ${IMAGE}
```

Naming convention: `<registry-address>/<namespace>/<image-name>:<tag>`

### 5.4 Push the image

```bash
docker push ${IMAGE}
```

Confirm the image appears in the OVHcloud control panel under **Managed Private Registry → Images**.

---

## Step 6 — Deploy on OVHcloud AI Deploy

### Option A — Use the provided script

Edit [`run-paddle.sh`](run-paddle.sh) if your registry path differs, then:

```bash
chmod +x run-paddle.sh
./run-paddle.sh
```

### Option B — Run `ovhai` directly

```bash
ovhai app run \
  --name paddle-ai \
  --flavor ai1-le-1-gpu \
  --gpu 1 \
  --replicas 1 \
  --default-http-port 8080 \
  --unsecure-http \
  --env UVICORN_LOG_LEVEL=debug \
  5q65rxxx.c1.gra9.container-registry.ovh.net/paddle-ai/paddleocr-vl:latest
```

### Deploy flags explained

| Flag | Meaning |
|------|---------|
| `--name paddle-ai` | Application name in AI Deploy |
| `--flavor ai1-le-1-gpu` | GPU instance flavor |
| `--gpu 1` | Number of GPUs |
| `--default-http-port 8080` | Must match `EXPOSE` / uvicorn port in the Dockerfile |
| `--unsecure-http` | Expose HTTP without authentication (demo only) |
| `--env ...` | Optional runtime environment overrides |

Wait until the app status is **RUNNING**, then copy the public URL from:

```bash
ovhai app get paddle-ai
```

---

## Step 7 — Test the deployment

Use the included test client:

```bash
python3 test_paddleocr.py \
  --base-url https://<your-app-id>.app.gra.ai.cloud.ovh.net
```

Options:

```bash
# Connectivity check only (via /openapi.json)
python3 test_paddleocr.py --base-url https://<app-url> --connectivity-only

# Predict from a public image URL
python3 test_paddleocr.py --base-url https://<app-url> \
  --image-url https://paddle-model-ecology.bj.bcebos.com/paddlex/imgs/demo_image/general_ocr_002.png

# Predict from a local file (base64 payload)
python3 test_paddleocr.py --base-url https://<app-url> --image-file ./my-scan.png
```

### Manual curl examples

```bash
# Health (inside the pod; public URL may return HTTP 204 on /health — use /openapi.json instead)
curl https://<app-url>/openapi.json

# Predict
curl -X POST https://<app-url>/predict \
  -H "Content-Type: application/json" \
  -d '{"image_url": "https://paddle-model-ecology.bj.bcebos.com/paddlex/imgs/demo_image/general_ocr_002.png"}'
```

> The **first** `/predict` request can take several minutes while the model loads into GPU memory.

---

## Step 8 — Delete the app

```bash
./delete-paddle.sh
# or
ovhai app delete paddle-ai
```

---

## Optional — Mount model weights from Object Storage

For production workloads, storing model weights in **OVHcloud Object Storage** and mounting them at deploy time is often preferable to baking them into the Docker image.

| Approach | Pros | Cons |
|----------|------|------|
| **Baked into image** (default demo) | Simple deploy, no volume setup | Large image, slow rebuilds to update weights |
| **Object Storage mount** | Smaller image, swap/update weights without rebuild, share weights across apps | Extra bucket setup; mount region must match deployment |

`app.py` already reads weights from `MODEL_ROOT` (default `/workspace/model_repo`). No code changes are required — only the Dockerfile, upload step, and `ovhai app run` flags differ.

### Required layout in the bucket

The mounted path must contain the same files as the Hugging Face repo root:

```
model_repo/
├── model.safetensors
├── PP-DocLayoutV2/
│   └── ...layout model files...
└── ...other PaddleOCR-VL repo files...
```

### 1. Create an Object Storage container

**Control panel:** Public Cloud → Object Storage → Create an object container.

**CLI:**

```bash
# List available datastores (use the alias closest to your AI Deploy region)
ovhai datastore list

# Create a bucket (example: GRA region, bucket name paddleocr-vl-model)
ovhai bucket create GRA paddleocr-vl-model
```

Use the same **datastore alias** as your AI Deploy deployment region (e.g. `GRA` for Gravelines) to reduce latency.

### 2. Upload model weights to the bucket

#### Option A — Download with an AI Training job (recommended)

Run a one-off job that clones the Hugging Face repo into your bucket:

```bash
ovhai job run ovhcom/ai-training-pytorch \
  --cpu 5 \
  --volume paddleocr-vl-model@GRA/:/workspace/model_repo:RW \
  -- bash -c \
    'apt-get update && apt-get install -y git git-lfs && \
     git lfs install && \
     git clone https://huggingface.co/PaddlePaddle/PaddleOCR-VL /workspace/model_repo && \
     cd /workspace/model_repo && git lfs pull'
```

Save this as `download-paddle-model.sh` if you want to re-run it when the model is updated.

#### Option B — Upload from your local machine

Clone and pull LFS files locally, then upload with the OVHcloud CLI, `s3cmd`, or `rclone` (S3-compatible API). Ensure the bucket root matches the layout above — `model.safetensors` and `PP-DocLayoutV2/` at the top level of the mount.

### 3. Slim down the Dockerfile

Remove the in-image model download (Dockerfile step 5) and keep an empty mount point:

```dockerfile
# Replace the git clone block with:
RUN mkdir -p /workspace/model_repo

COPY app.py /workspace/app.py
RUN chown -R 42420:42420 /workspace
```

You can also remove `git` and `git-lfs` from the `apt-get install` line if they are no longer needed, which further reduces image size.

Rebuild and push the slimmer image:

```bash
docker build -t paddleocr-vl:slim .
docker tag paddleocr-vl:slim ${REGISTRY}/paddle-ai/paddleocr-vl:slim
docker push ${REGISTRY}/paddle-ai/paddleocr-vl:slim
```

### 4. Deploy with a read-only volume mount

Mount the bucket at `/workspace/model_repo` so it aligns with the default `MODEL_ROOT`:

```bash
ovhai app run \
  --name paddle-ai \
  --flavor ai1-le-1-gpu \
  --gpu 1 \
  --replicas 1 \
  --default-http-port 8080 \
  --unsecure-http \
  --volume paddleocr-vl-model@GRA/:/workspace/model_repo:RO \
  --env MODEL_ROOT=/workspace/model_repo \
  --env UVICORN_LOG_LEVEL=debug \
  5q65rxxx.c1.gra9.container-registry.ovh.net/paddle-ai/paddleocr-vl:slim
```

| Flag | Meaning |
|------|---------|
| `--volume paddleocr-vl-model@GRA/:/workspace/model_repo:RO` | Mount bucket read-only at the path `app.py` expects |
| `--env MODEL_ROOT=/workspace/model_repo` | Explicit model path (optional; this is already the default) |

> **Region alignment:** Deploy the app in the same region as the bucket datastore. A `GRA` bucket mounted on a `gra9` deployment works when aliases refer to the same physical storage; when in doubt, list datastores with `ovhai datastore list` and pick the matching alias.

### 5. Verify the mount

Once the app is **RUNNING**, confirm weights are visible:

```bash
python3 test_paddleocr.py --base-url https://<app-url> --connectivity-only
curl https://<app-url>/openapi.json
python3 test_paddleocr.py --base-url https://<app-url>
```

If you get `503 Model not ready` with `Layout model not found` or `VLM weights not found`, the bucket layout or mount path is wrong — check that `model.safetensors` and `PP-DocLayoutV2/` exist directly under `/workspace/model_repo` inside the container.

### Object Storage workflow summary

```mermaid
flowchart LR
  A[Create bucket] --> B[Upload model weights]
  B --> C[Build slim Docker image]
  C --> D[Push to registry]
  D --> E["ovhai app run --volume ...:RO"]
  E --> F[POST /predict]
```

---

## End-to-end workflow summary

```mermaid
flowchart LR
  A[Write app.py] --> B[Write Dockerfile]
  B --> C[docker build]
  C --> D[docker tag]
  D --> E[docker push to OVH registry]
  E --> F[ovhai app run]
  F --> G[POST /predict]
```

1. Implement the FastAPI service (`app.py`)
2. Define the GPU Dockerfile with pre-downloaded model weights
3. `docker build` → `docker tag` → `docker push`
4. `ovhai app run` with GPU flavor and port `8080`
5. Call `/predict` with an image URL or base64 payload

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---------|--------------|-----|
| `503 Model not ready` | Model files missing or wrong path | Check `MODEL_ROOT`, verify `model.safetensors` and `PP-DocLayoutV2/` exist in the image **or** on the mounted bucket |
| `503` with Object Storage mount | Wrong bucket layout or mount path | Ensure bucket root contains `model.safetensors` and `PP-DocLayoutV2/`; mount at `/workspace/model_repo:RO` |
| Container exits immediately | Port mismatch | Ensure `--default-http-port 8080` matches Dockerfile `EXPOSE` and uvicorn `--port` |
| Permission errors on `/workspace` | Missing `chown 42420` | Add `RUN chown -R 42420:42420 /workspace` in the Dockerfile |
| Slow first request | Lazy model load | Expected; subsequent requests are faster |
| Public `/health` returns 204 | OVH ingress probe behavior | Use `/openapi.json` or `/predict` for functional tests (see `test_paddleocr.py`) |
| CUDA errors at runtime | Wrong GPU flavor or CUDA mismatch | Use a GPU flavor; keep CUDA 12.6 base + cu126 PaddlePaddle wheel in sync |

---

## References

- [PaddleOCR-VL on Hugging Face](https://huggingface.co/PaddlePaddle/PaddleOCR-VL)
- [PaddleOCR-VL documentation](https://www.paddleocr.ai/latest/en/version3.x/algorithm/PaddleOCR-VL/PaddleOCR-VL.html)
- [OVHcloud AI Deploy — Deploy an app from a Docker image](https://help.ovhcloud.com/csm/en-gb-public-cloud-ai-deploy-serve-custom-image)
- [OVHcloud Managed Private Registry](https://help.ovhcloud.com/csm/en-gb-public-cloud-containers-registries)
