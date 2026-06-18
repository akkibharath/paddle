# -------------------------------------------------
# 1️⃣  CUDA 12.6 runtime (matches paddlepaddle-gpu cu126 wheel)
# -------------------------------------------------
FROM nvidia/cuda:12.6.0-cudnn-runtime-ubuntu22.04

# -------------------------------------------------
# 2️⃣  System-level dependencies
# -------------------------------------------------
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3-pip python3-dev git curl ca-certificates \
        libglib2.0-0 libsm6 libxext6 libxrender-dev \
        libgl1 \
        libgomp1 \
        git-lfs \
    && git lfs install \
    && rm -rf /var/lib/apt/lists/*

# -------------------------------------------------
# 3️⃣  PaddlePaddle GPU + PaddleOCR-VL + API stack
# -------------------------------------------------
RUN python3 -m pip install --upgrade pip setuptools wheel
RUN python3 -m pip install --no-cache-dir \
    paddlepaddle-gpu==3.2.1 \
    -i https://www.paddlepaddle.org.cn/packages/stable/cu126/
RUN python3 -m pip install --no-cache-dir \
    "paddleocr[doc-parser]>=3.4.0" \
    "fastapi==0.111.0" \
    "uvicorn[standard]==0.30.1" \
    "requests==2.32.3" \
    "pillow>=10.0.0" \
    "numpy>=1.24.0"

# -------------------------------------------------
# 4️⃣  OVHcloud AI Deploy: HOME + app tree owned by runtime UID 42420
# -------------------------------------------------
RUN mkdir -p /workspace
WORKDIR /workspace
ENV HOME=/workspace
ENV MODEL_ROOT=/workspace/model_repo
ENV PIPELINE_VERSION=v1
ENV OMP_NUM_THREADS=1

# -------------------------------------------------
# 5️⃣  Pre-download PaddleOCR-VL model files
# -------------------------------------------------
RUN git clone https://huggingface.co/PaddlePaddle/PaddleOCR-VL /workspace/model_repo && \
    cd /workspace/model_repo && git lfs pull

# -------------------------------------------------
# 6️⃣  Copy the FastAPI inference script
# -------------------------------------------------
COPY app.py /workspace/app.py

# -------------------------------------------------
# 7️⃣  Grant OVHcloud runtime user (42420) access to /workspace
# -------------------------------------------------
RUN chown -R 42420:42420 /workspace

# -------------------------------------------------
# 8️⃣  HTTP port (match ovhai --default-http-port 8080)
# -------------------------------------------------
EXPOSE 8080
ENV UVICORN_LOG_LEVEL=debug

# -------------------------------------------------
# 9️⃣  Entry point
# -------------------------------------------------
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1", "--app-dir", "/workspace", "--log-level", "debug"]
