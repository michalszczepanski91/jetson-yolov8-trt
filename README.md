# jetson-yolov8-trt

YOLOv8 TensorRT inference pipeline optimized for NVIDIA Jetson Orin. Converts YOLOv8 models through PT → ONNX → TensorRT and runs real-time object detection in a containerized pipeline with support for fp16, INT8, and INT4 quantization.

---

## Project Structure

```
jetson-yolov8-trt/
│
├── docker/
│   ├── Dockerfile.dev              # Dev image (conversion + tools)
│   └── .dockerignore
│
├── models/                          # bind-mounted from /opt/models/jetson-yolov8-trt (shared,
│   │                                # not stored in the repo or per-clone — see docs/shared-storage.md
│   │                                # in the embedded-ai-chain parent repo)
│   ├── yolov8n.pt                  # Original PyTorch weights
│   ├── yolov8n.onnx                # Exported ONNX model
│   ├── yolov8n_fp16.engine         # TensorRT fp16 engine
│   ├── yolov8n_int8.engine         # TensorRT INT8 engine
│   └── calibration.cache           # INT8 calibration cache
│
├── src/
│   ├── camera.py                   # Camera abstraction (USB / CSI / RTSP)
│   ├── detector.py                 # TensorRT inference wrapper
│   ├── detector_onnx.py            # ONNX Runtime inference wrapper
│   ├── detector_pt.py              # PyTorch / Ultralytics inference wrapper
│   ├── pipeline.py                 # Main detection loop (all backends)
│   ├── postprocess.py              # NMS, box decoding, label drawing
│   └── streamer.py                 # Output: web MJPEG / display / file
│
├── scripts/
│   ├── export_onnx.py              # PT → ONNX
│   ├── build_engine.py             # ONNX → TensorRT .engine (fp16/int8/int4)
│   ├── infer_image.py              # Single-image inference (pt/onnx/trt)
│   ├── benchmark_compare.py        # Compare all backends in one table
│   ├── benchmark.py                # TRT FPS / latency benchmark
│   └── validate_install.py         # Env sanity check
│
├── configs/
│   ├── pipeline.yaml               # Runtime config (camera, FPS, thresholds)
│   └── classes.yaml                # COCO 80-class labels
│
├── Dockerfile                      # Production image
├── docker-compose.yml              # Container orchestration
└── Makefile                        # Dev shortcuts
```

---

## Inference Pipeline

```
┌─────────────────────────────────────────────────────┐
│                  Docker Container                   │
│                                                     │
│  ┌──────────┐    ┌───────────┐    ┌──────────────┐  │
│  │  Camera  │───▶│ Preprocess│───▶│  Backend     │  │
│  │  (V4L2 / │    │ (resize,  │    │  PT / ONNX / │  │
│  │   CSI)   │    │  normalize│    │  TRT engine  │  │
│  └──────────┘    └───────────┘    └──────┬───────┘  │
│                                          │          │
│  ┌───────────────────────────────────────▼───────┐  │
│  │         Postprocess (NMS + Label Draw)        │  │
│  └──────────────────────┬────────────────────────┘  │
│                         │                           │
│         ┌───────────────┼──────────────────┐        │
│         ▼               ▼                  ▼        │
│   ┌──────────┐    ┌──────────┐      ┌──────────┐    │
│   │   Web    │    │  Display │      │  File    │    │
│   │  MJPEG   │    │ (OpenCV) │      │  Output  │    │
│   └──────────┘    └──────────┘      └──────────┘    │
│                                                     │
│         CUDA / TensorRT / cuDNN / L4T Base          │
└─────────────────────────────────────────────────────┘
                       │
                 ┌─────▼──────┐
                 │ Jetson Orin│  (JetPack 6.x, ARM64)
                 └────────────┘
```

---

## Docker Images

Both images use the same base (`nvcr.io/nvidia/pytorch:26.03-py3`, confirmed working on R36.4.7 / driver 540.4.0):

| Image | Dockerfile | Purpose |
|---|---|---|
| `jetson-yolov8-trt:dev` | `docker/Dockerfile.dev` | Model conversion, benchmarking, dev tools |
| `jetson-yolov8-trt:latest` | `Dockerfile` | Live inference (lean image) |

**Dev image extras:** Jupyter Lab, pytest, black, isort, flake8, ultralytics, pycuda
**Production image extras:** Flask (web stream), GStreamer, V4L2, FFmpeg

---

## Workflow

### 1. Build the dev image
```bash
make build-dev
```

### 2. Download model weights (runs inside the dev container)
```bash
make download-model
```
Saves to `/opt/models/jetson-yolov8-trt/yolov8n.pt` (shared storage, bind-mounted into
the container as `models/yolov8n.pt`) rather than into the repo — checkpoints are large,
device-specific (TensorRT engines especially) and reused across clones/users on this
machine. See `docs/shared-storage.md` in the `embedded-ai-chain` parent repo.

### 3. Export PT → ONNX (runs inside dev container)
```bash
make export-onnx
```

### 4. Build TensorRT engines (~6 min each on Jetson)
```bash
make build-engine                        # fp16 (default) → models/yolov8n_fp16.engine
make build-engine PRECISION=int8         # INT8 with calibration → models/yolov8n_int8.engine
make build-engine PRECISION=int4         # INT4 → models/yolov8n_int4.engine
```

INT8/INT4 require a calibration dataset (images from your dataset):
```bash
make build-engine PRECISION=int8 CALIB_DATA=/path/to/images
```
Calibration result is cached at `models/calibration.cache` — subsequent builds are instant.

> TensorRT engines are device-specific — an engine built on one Jetson variant will not run on another.

### 5. Build the production image
```bash
make build
```

### 6. Run live inference
```bash
make run                             # TRT fp16 (default)
make run PRECISION=int8              # TRT INT8
make run BACKEND=onnx                # ONNX Runtime
make run BACKEND=pt                  # PyTorch
make run BACKEND=trt PRECISION=int8  # explicit backend + precision
```

The active backend name and FPS are shown as an overlay on the stream.

---

## Viewing the Live Stream

The pipeline serves an MJPEG stream over HTTP on port **8080**.

### Direct access (same network)
```
http://10.8.33.68:8080
```

### Access via SSH tunnel (Windows → server → Jetson)
Run in PowerShell on your Windows machine:
```
ssh -L 8080:10.8.33.68:8080 <user>@<server>
```
Then open `http://localhost:8080` in your browser.

---

## Benchmarking & Comparison

`/dataset` inside the container is `/opt/datasets` on the host (shared dataset storage,
see `docs/shared-storage.md` in the `embedded-ai-chain` parent repo) — bind-mounted
read-only by the `infer-image`, `benchmark-compare`, and `build-engine` Makefile targets.

### Single-image inference (all backends)
```bash
make infer-image IMAGE=/dataset/VLM/gqa/images/2334442.jpg           # TRT (default)
make infer-image IMAGE=/dataset/... BACKEND=onnx                     # ONNX
make infer-image IMAGE=/dataset/... BACKEND=pt                       # PyTorch
```
Result saved to `output/result_<backend>.jpg`.

### Compare all backends in one table
```bash
make benchmark-compare IMAGE=/dataset/VLM/gqa/images/2334442.jpg
```

Example output:
```
Backend              Latency(ms)      FPS   Size(MB)  Detections
──────────────────────────────────────────────────────────────────
PT (PyTorch)              45.2       22.1       12.3           3
ONNX Runtime              28.7       34.8       12.1           3
TRT fp16                   8.3      120.5        8.5           3
TRT int8                   5.1      196.1        4.2           3

Speedup vs PT baseline:
  ONNX Runtime          1.6x faster
  TRT fp16              5.4x faster
  TRT int8              8.9x faster
```

---

## Accuracy Validation (COCO val2017)

Measures mAP@0.5 / mAP@0.5:0.95 per backend/precision via Ultralytics' built-in
`model.val()` — the standard, published-benchmark-comparable metric. This validates
the exported model itself, not this repo's own `src/detector_*.py` +
`src/postprocess.py` pipeline code.

Dataset: `/opt/datasets/coco` (val2017 images + `instances_val2017.json`), staged and
documented in the `embedded-ai-chain` parent repo's `docs/shared-storage.md` and
`docs/TODO.md` (§2f). Mounted read-write on first run so Ultralytics can cache
YOLO-format labels derived from the COCO JSON annotations.

```bash
make validate-coco                                    # defaults to models/yolov8n.pt
make validate-coco WEIGHTS=models/yolov8n.onnx
make validate-coco WEIGHTS=models/yolov8n_fp16.engine
make validate-coco WEIGHTS=models/yolov8n_int8.engine
```

Each run appends a row to `output/coco_results.json`; the accumulated results are
copied into `docs/benchmarks.md` in the `embedded-ai-chain` repo (accuracy numbers
don't depend on `nvpmodel`/`jetson_clocks`, unlike latency benchmarks).

---

## Other Commands

```bash
make shell                         # Interactive bash shell inside dev container
make validate                      # Verify CUDA, PyTorch, TensorRT, PyCUDA are installed
make benchmark                     # TRT-only FPS benchmark
make clean                         # Remove __pycache__, .pyc, model artifacts
make clean-docker                  # Remove Docker images
```

---

## Hardware

- **Device:** NVIDIA Jetson Orin (ARM64), L4T R36.4.7
- **JetPack:** 6.x (CUDA 12.2, TensorRT 10, PyTorch 2.3)
- **Camera:** USB `/dev/video0` or CSI via GStreamer pipeline
- **GPU access:** requires `--runtime nvidia` (set in `docker-compose.yml`)

---

## Configuration

All runtime behavior is controlled via `configs/pipeline.yaml`:
- Camera source (`usb` / `csi` / `rtsp` / `file`)
- Model engine path and precision
- Confidence and IoU thresholds
- Output mode (`web` / `display` / `file` / `none`)
- Web stream port (default: `8080`)
- TensorRT workspace size
