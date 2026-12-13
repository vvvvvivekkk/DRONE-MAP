# drone-map common commands
#
# Run `make help` for the list.

PYTHON ?= python3
BLENDER ?= blender
COUNT ?= 100
OUT ?= data/synthetic
CONFIG ?= config/scene_config.yaml

.PHONY: help install install-dev install-train install-inference install-sdk \
        validate generate stats train export eval serve docker-build docker-up \
        docker-down lint typecheck test clean

help:
	@echo "drone-map — common commands"
	@echo ""
	@echo "Setup"
	@echo "  install            Core deps"
	@echo "  install-dev        Dev deps (lint, test, types)"
	@echo "  install-train      Training deps (ultralytics, wandb, ...)"
	@echo "  install-inference  Inference deps (fastapi, onnxruntime, ...)"
	@echo "  install-sdk        SDK deps (httpx, ...)"
	@echo ""
	@echo "Data"
	@echo "  validate           Validate scene config"
	@echo "  generate           Render COUNT=$(COUNT) images to OUT=$(OUT)"
	@echo "  stats              Summarize a dataset directory"
	@echo ""
	@echo "Train & export"
	@echo "  train              Train YOLO on synthetic data"
	@echo "  export             Export trained .pt to ONNX"
	@echo "  eval               Evaluate on synthetic + real benchmark"
	@echo ""
	@echo "Serve"
	@echo "  serve              Run inference API locally (uvicorn)"
	@echo "  docker-build       Build inference container"
	@echo "  docker-up          Bring up dev stack"
	@echo "  docker-down        Tear down dev stack"
	@echo ""
	@echo "Dev ergonomics"
	@echo "  lint               ruff check + format"
	@echo "  typecheck          mypy"
	@echo "  test               pytest"
	@echo "  clean              Remove build artifacts"

install:
	$(PYTHON) -m pip install -e .

install-dev:
	$(PYTHON) -m pip install -e ".[dev]"

install-train:
	$(PYTHON) -m pip install -e ".[train]"

install-inference:
	$(PYTHON) -m pip install -e ".[inference]"

install-sdk:
	$(PYTHON) -m pip install -e ".[sdk]"

validate:
	$(PYTHON) scripts/generate_dataset.py validate --config $(CONFIG)

generate:
	$(PYTHON) scripts/generate_dataset.py generate \
		--count $(COUNT) --out $(OUT) --config $(CONFIG) --blender-bin $(BLENDER)

stats:
	$(PYTHON) scripts/generate_dataset.py stats --dir $(OUT)

train:
	$(PYTHON) training/train.py --data training/dataset.yaml --epochs 100

export:
	@echo "Set WEIGHTS=..., then: python training/export_onnx.py --weights $$WEIGHTS"

eval:
	@echo "Set WEIGHTS=..., REAL=benchmarks/real_v1/dataset.yaml, then:"
	@echo "python training/evaluate.py --weights $$WEIGHTS --real $$REAL"

serve:
	DRONEMAP_WEIGHTS=$${DRONEMAP_WEIGHTS:-runs/dronemap/dronemap_run/weights/best.onnx} \
	uvicorn inference.api:app --host 0.0.0.0 --port 8000 --reload

docker-build:
	docker build -t dronemap-inference -f inference/Dockerfile .

docker-up:
	docker compose -f deployment/docker-compose.yml up --build

docker-down:
	docker compose -f deployment/docker-compose.yml down

lint:
	ruff check .
	ruff format --check .

typecheck:
	mypy inference sdk scripts training

test:
	pytest

clean:
	rm -rf build dist *.egg-info .pytest_cache .mypy_cache .ruff_cache
	find . -type d -name __pycache__ -exec rm -rf {} +
