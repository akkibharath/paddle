import json
import os
import tempfile
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

BASE_MODEL_DIR = os.getenv("MODEL_ROOT", "/workspace/model_repo")
LAYOUT_MODEL_DIR = os.path.join(BASE_MODEL_DIR, "PP-DocLayoutV2")
PIPELINE_VERSION = os.getenv("PIPELINE_VERSION", "v1")

app = FastAPI(title="PaddleOCR-VL inference service")


class PredictRequest(BaseModel):
    image_url: str | None = None
    image_base64: str | None = None


@lru_cache(maxsize=1)
def get_pipeline():
    """Lazy-load PaddleOCR-VL so uvicorn can start and /health stays available."""
    from paddleocr import PaddleOCRVL

    if not os.path.isdir(LAYOUT_MODEL_DIR):
        raise FileNotFoundError(f"Layout model not found: {LAYOUT_MODEL_DIR}")
    if not os.path.isfile(os.path.join(BASE_MODEL_DIR, "model.safetensors")):
        raise FileNotFoundError(
            f"VLM weights not found under {BASE_MODEL_DIR} (expected model.safetensors)"
        )

    return PaddleOCRVL(
        pipeline_version=PIPELINE_VERSION,
        layout_detection_model_dir=LAYOUT_MODEL_DIR,
        vl_rec_model_dir=BASE_MODEL_DIR,
    )


def _result_to_dict(res) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        res.save_to_json(save_path=tmp)
        for name in os.listdir(tmp):
            if name.endswith(".json"):
                with open(os.path.join(tmp, name), encoding="utf-8") as f:
                    return json.load(f)
    return {}


@app.get("/health")
def health():
    return {"status": "ok", "model_root": BASE_MODEL_DIR}


@app.post("/predict")
def predict(req: PredictRequest):
    import base64
    from io import BytesIO

    import numpy as np
    import requests
    from PIL import Image

    if not req.image_url and not req.image_base64:
        raise HTTPException(status_code=400, detail="Provide image_url or image_base64")

    try:
        pipeline = get_pipeline()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Model not ready: {exc}") from exc

    try:
        if req.image_url:
            outputs = pipeline.predict(req.image_url)
        else:
            img = Image.open(BytesIO(base64.b64decode(req.image_base64))).convert("RGB")
            outputs = pipeline.predict(np.array(img))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc

    return {"results": [_result_to_dict(res) for res in outputs]}
