# ─────────────────────────────────────────────────────────────────────────────
#  Makefile — Jetson YOLOv8-TRT developer shortcuts
# ─────────────────────────────────────────────────────────────────────────────
.PHONY: help build build-dev shell run validate export-onnx build-engine infer-image infer-onnx infer-pt benchmark benchmark-compare clean

DOCKER_IMAGE   := jetson-yolov8-trt:latest
DOCKER_DEV     := jetson-yolov8-trt:dev
COMPOSE        := docker compose
CONFIG         := configs/pipeline.yaml
PRECISION      ?= fp16
ENGINE         ?= models/yolov8n_$(PRECISION).engine
BACKEND        ?= trt
CALIB_DATA     ?= /dataset/VLM/gqa/images

help:           ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	  awk 'BEGIN{FS=":.*?## "}; {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'

# ── Docker ────────────────────────────────────────────────────────────────────
build:          ## Build the production Docker image
	$(COMPOSE) build pipeline

build-dev:      ## Build the development Docker image
	$(COMPOSE) build dev

shell:          ## Open an interactive shell inside the dev container
	$(COMPOSE) run --rm dev bash

# ── Pipeline ──────────────────────────────────────────────────────────────────
run:            ## Run pipeline (BACKEND=trt|onnx|pt, PRECISION=fp16|int8|int4)
	ENGINE=$(ENGINE) BACKEND=$(BACKEND) $(COMPOSE) run --rm pipeline

validate:       ## Run the install validator inside the container
	$(COMPOSE) run --rm dev python scripts/validate_install.py

# ── Model conversion ──────────────────────────────────────────────────────────
download-model: ## Download YOLOv8n weights (runs on host, needs pip install ultralytics)
	python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')" && mv yolov8n.pt models/

export-onnx:    ## Export PT → ONNX inside the container
	$(COMPOSE) run --rm dev python scripts/export_onnx.py \
	  --weights models/yolov8n.pt \
	  --imgsz 640 \
	  --output models/yolov8n.onnx

build-engine:   ## Convert ONNX → TRT engine (PRECISION=fp16|int8|int4, CALIB_DATA=path)
	$(COMPOSE) run --rm \
	  -v /home/nvidia/Dataset:/dataset:ro \
	  dev python scripts/build_engine.py \
	  --onnx models/yolov8n.onnx \
	  --output $(ENGINE) \
	  --precision $(PRECISION) \
	  --calib-data $(CALIB_DATA)

infer-image:    ## TRT inference on single image (BACKEND=trt|onnx|pt, IMAGE=path)
	$(COMPOSE) run --rm \
	  -v /home/nvidia/Dataset:/dataset:ro \
	  dev python scripts/infer_image.py \
	  --backend $(or $(BACKEND),trt) \
	  --engine  $(ENGINE) \
	  --image   $(IMAGE) \
	  --output  output/result_$(or $(BACKEND),trt).jpg

benchmark-compare: ## Compare PT / ONNX / TRT engines on a single image (IMAGE=path)
	$(COMPOSE) run --rm \
	  -v /home/nvidia/Dataset:/dataset:ro \
	  dev python scripts/benchmark_compare.py \
	  --image $(IMAGE) \
	  --runs  $(or $(RUNS),100)

benchmark:      ## Run FPS benchmark on the TRT engine
	$(COMPOSE) run --rm dev python scripts/benchmark.py \
	  --engine models/yolov8n.engine \
	  --runs 500

# ── Housekeeping ──────────────────────────────────────────────────────────────
clean:          ## Remove build artifacts and cached models
	find . -name '__pycache__' -exec rm -rf {} + 2>/dev/null; true
	find . -name '*.pyc' -delete 2>/dev/null; true
	rm -f models/*.onnx models/*.engine

clean-docker:   ## Remove all project Docker images
	docker rmi $(DOCKER_IMAGE) $(DOCKER_DEV) 2>/dev/null; true
