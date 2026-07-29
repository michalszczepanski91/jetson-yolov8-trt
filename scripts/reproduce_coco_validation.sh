#!/usr/bin/env bash
# Reproduce the YOLOv8 COCO val2017 accuracy validation end-to-end, from a
# clean checkout, on a machine with /opt/datasets/coco already staged
# (see docs/shared-storage.md in the embedded-ai-chain parent repo — this
# script does not fetch the dataset itself).
#
# Every step is idempotent: it's safe to re-run this after the first success,
# it'll just skip whatever's already built. Run from the repo root (or from
# anywhere — it cd's to the repo root itself).
set -euo pipefail

cd "$(dirname "$0")/.."

MODELS=/opt/models/jetson-yolov8-trt

echo "== 1. Build the dev image (skips if already built) =="
make build-dev

echo "== 2. Download YOLOv8n weights =="
if [ ! -f "$MODELS/yolov8n.pt" ]; then
  make download-model
else
  echo "  $MODELS/yolov8n.pt already present, skipping"
fi

echo "== 3. Export PT -> ONNX =="
if [ ! -f "$MODELS/yolov8n.onnx" ]; then
  make export-onnx
else
  echo "  $MODELS/yolov8n.onnx already present, skipping"
fi

echo "== 4. Build TensorRT fp16 engine (~5 min on Jetson Orin) =="
if [ ! -f "$MODELS/yolov8n_fp16.engine" ]; then
  make build-engine PRECISION=fp16
else
  echo "  $MODELS/yolov8n_fp16.engine already present, skipping"
fi

echo "== 5. COCO val2017 accuracy per backend =="
# First backend validated also (re)generates labels/val2017/*.txt from the
# COCO JSON annotations under /opt/datasets/coco — see ensure_yolo_labels()
# in scripts/validate_coco.py. Idempotent, skipped on later runs.
make validate-coco WEIGHTS=models/yolov8n.pt
make validate-coco WEIGHTS=models/yolov8n.onnx
make validate-coco WEIGHTS=models/yolov8n_fp16.engine

echo "== Results (output/coco_results.json) =="
cat output/coco_results.json

# ─────────────────────────────────────────────────────────────────────────────
# Other commands you'll likely want (not run by this script):
#
#   make build-engine PRECISION=int8 CALIB_DATA=/dataset/VLM/gqa/images
#                                     # INT8 engine + calibration (~6 min)
#   make validate-coco WEIGHTS=models/yolov8n_int8.engine
#                                     # accuracy delta for INT8
#   make benchmark-compare IMAGE=/dataset/VLM/gqa/images/2334442.jpg
#                                     # latency across all backends, one table
#   make shell                       # interactive dev container shell
#   make validate                    # sanity-check CUDA/TensorRT/PyCUDA/Ultralytics
#   make clean                       # remove __pycache__, .pyc (does NOT touch
#                                     # /opt/models or /opt/datasets — those are
#                                     # shared storage, outside this repo)
# ─────────────────────────────────────────────────────────────────────────────
