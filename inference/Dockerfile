# drone-map inference service
#
# Build:
#   docker build -t dronemap-inference -f inference/Dockerfile .
#
# Run (CPU):
#   docker run --rm -p 8000:8000 \
#     -v $(pwd)/runs/dronemap/<run>/weights:/models \
#     -e DRONEMAP_WEIGHTS=/models/best.onnx \
#     dronemap-inference
#
# Run (GPU):
#   docker run --gpus all --rm -p 8000:8000 \
#     -v $(pwd)/runs/dronemap/<run>/weights:/models \
#     -e DRONEMAP_WEIGHTS=/models/best.onnx \
#     dronemap-inference

FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       libgl1 libglib2.0-0 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-inference.txt /app/requirements-inference.txt
RUN pip install -r requirements-inference.txt

COPY inference/ /app/inference/

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
    CMD python -c "import urllib.request,sys; \
sys.exit(0 if urllib.request.urlopen('http://localhost:8000/v1/health').status==200 else 1)"

CMD ["uvicorn", "inference.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
