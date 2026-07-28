# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

YOLOv8 TensorRT inference pipeline optimized for NVIDIA Jetson Orin devices. Converts YOLOv8 models through PT → ONNX → TensorRT and runs real-time object detection via a containerized pipeline.

## Common Commands

All workflows are container-based. Run these from the repo root:

```bash
# Build images
make build              # Production image (nvcr.io/nvidia/l4t-pytorch:r36.4.0-pth2.3-py3)
make build-dev          # Dev image with Jupyter Lab, pytest, black, flake8
make shell              # Interactive dev shell

# Model conversion workflow (must run in order)
make download-model     # Download yolov8n.pt (runs inside dev container, saved to /opt/models/jetson-yolov8-trt)
make export-onnx        # PT → ONNX (runs in container)
make build-engine       # ONNX → TensorRT engine (runs in container)

# Run & validate
make run                # Live detection pipeline
make benchmark          # FPS/latency benchmark
make validate           # Verify environment with scripts/validate_install.py

# Cleanup
make clean              # Remove __pycache__, .pyc, models
make clean-docker       # Remove Docker images
```

## Architecture

**Data flow:**
```
Camera (V4L2/CSI/RTSP) → Preprocess (640×640, normalize) → TensorRT Engine → Postprocess (NMS, box decode) → Output (display/RTSP/file)
```

**Module responsibilities** (all in `src/`, currently placeholders):
- `camera.py` — Camera abstraction (USB V4L2, CSI, RTSP sources)
- `detector.py` — TensorRT inference wrapper
- `pipeline.py` — Main detection loop, entry point
- `postprocess.py` — NMS, bounding box decoding, label overlay
- `streamer.py` — Output handlers (display window, RTSP server, file write)

**Configuration:** `configs/pipeline.yaml` controls all runtime behavior — camera source, model paths, precision (fp16), confidence/IoU thresholds, output mode, and TensorRT workspace size. `configs/classes.yaml` contains the 80 COCO class labels.

**Container setup:**
- Production: `Dockerfile` at repo root (or `docker/Dockerfile`)
- Development: `docker/Dockerfile.dev` — adds Jupyter (port 8888), pytest, black, isort, flake8
- `docker-compose.yml` defines two services: `pipeline` (production) and `dev` (volume-mounted for live editing)

## Current State

Most `src/` modules and `scripts/export_onnx.py`, `scripts/build_engine.py`, `scripts/benchmark.py` are empty placeholder files. Only `scripts/validate_install.py` is fully implemented — run it to verify CUDA, PyTorch, TensorRT, PyCUDA, and Ultralytics are correctly installed.

## Key Dependencies

- **Base image:** L4T PyTorch r36.4.0 (JetPack 6.x, CUDA 12.2, TensorRT 10, PyTorch 2.3)
- **Inference:** tensorrt, pycuda 2024.1, onnxruntime
- **Vision:** OpenCV, Ultralytics 8.4.40, supervision
- **Streaming:** GStreamer, FFmpeg, V4L2

## Hardware Notes

- Designed for Jetson Orin (ARM64). TensorRT engines are device-specific — an engine built on one Jetson variant will not run on another.
- GPU access in containers requires `--runtime nvidia` (set in docker-compose.yml).
- USB camera is mapped as `/dev/video0`; CSI cameras use GStreamer pipelines.
