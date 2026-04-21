# jetson-yolov8-trt

YOLOv8 TensorRT inference pipeline optimized for NVIDIA Jetson Orin. Converts YOLOv8 models through PT → ONNX → TensorRT and runs real-time object detection in a containerized pipeline.

---

## Project Structure

```
jetson-yolov8-trt/
│
├── docker/
│   ├── Dockerfile.dev              # Dev image (conversion + tools)
│   └── .dockerignore
│
├── models/
│   ├── yolov8n.pt                  # Original PyTorch weights
│   ├── yolov8n.onnx                # Exported ONNX model
│   └── yolov8n.engine              # TensorRT engine (built on device)
│
├── src/
│   ├── camera.py                   # Camera abstraction (USB / CSI / RTSP)
│   ├── detector.py                 # TensorRT inference wrapper
│   ├── pipeline.py                 # Main detection loop
│   ├── postprocess.py              # NMS, box decoding, label drawing
│   └── streamer.py                 # Output: display / RTSP / file
│
├── scripts/
│   ├── export_onnx.py              # PT → ONNX
│   ├── build_engine.py             # ONNX → TensorRT .engine
│   ├── benchmark.py                # FPS / latency benchmarking
│   └── validate_install.py        # Env sanity check
│
├── configs/
│   ├── pipeline.yaml               # Runtime config (camera, FPS, thresholds)
│   └── classes.yaml                # COCO class labels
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
│  │  Camera  │───▶│ Preprocess│───▶│  TensorRT    │  │
│  │  (V4L2 / │    │ (resize,  │    │  Engine      │  │
│  │   CSI)   │    │  normalize│    │  (YOLOv8n)   │  │
│  └──────────┘    └───────────┘    └──────┬───────┘  │
│                                          │          │
│  ┌───────────────────────────────────────▼───────┐  │
│  │         Postprocess (NMS + Label Draw)        │  │
│  └──────────────────────┬────────────────────────┘  │
│                         │                           │
│         ┌───────────────┼──────────────────┐        │
│         ▼               ▼                  ▼        │
│   ┌──────────┐    ┌──────────┐      ┌──────────┐    │
│   │  Display │    │   RTSP   │      │  File    │    │
│   │ (OpenCV) │    │  Stream  │      │  Output  │    │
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

There are two Docker images in this project. Both are built from the same base (`nvcr.io/nvidia/pytorch:26.03-py3`) but serve different purposes:

| Image | Dockerfile | Purpose |
|---|---|---|
| `jetson-yolov8-trt:dev` | `docker/Dockerfile.dev` | Model conversion, dev tools, Jupyter |
| `jetson-yolov8-trt:latest` | `Dockerfile` | Live inference only (lean image) |

### Dev image extras
- Jupyter Lab (port 8888)
- pytest, black, isort, flake8
- ultralytics (for ONNX export)
- Full repo volume-mounted — edit files on host, changes reflect instantly inside container

### Production image extras
- GStreamer (CSI camera support)
- V4L2 (USB camera support)
- FFmpeg / RTSP streaming
- Source code copied in at build time (no volume mount)

---

## Workflow

### 1. Build the dev image
```bash
make build-dev
```

### 2. Download model weights (runs on host — requires `pip install ultralytics`)
```bash
make download-model
```

### 3. Export PT → ONNX (runs inside dev container)
```bash
make export-onnx
```

### 4. Build TensorRT engines (runs inside dev container, ~6 min each)
```bash
make build-engine                        # fp16 (default) → models/yolov8n_fp16.engine
make build-engine PRECISION=int8         # INT8            → models/yolov8n_int8.engine
make build-engine PRECISION=int4         # INT4            → models/yolov8n_int4.engine
```
> TensorRT engines are device-specific — an engine built on one Jetson variant will not run on another.

### 5. Build the production image
```bash
make build
```

### 6. Run live inference
```bash
make run                                          # default (fp16)
make run PRECISION=int8                           # INT8 engine
make run ENGINE=models/yolov8n_int8.engine        # explicit engine path
```

---

## Viewing the Live Stream

The pipeline serves an MJPEG stream over HTTP on port 8080.

### Direct access (same network)
Open `http://<jetson-ip>:8080` in a browser. Jetson IP: `10.8.33.68`

### Access via SSH tunnel (Windows → server → Jetson)
Run in PowerShell on your Windows machine:
```
ssh -L 8080:10.8.33.68:8080 ms245755@156025
```
Then open `http://localhost:8080` in your browser.

---

## Other Commands

```bash
make shell                         # Interactive bash shell inside dev container
make infer-image IMAGE=path/to/img # Single-image inference test → output/result.jpg
make validate                      # Verify CUDA, PyTorch, TensorRT, PyCUDA are installed
make benchmark                     # FPS / latency benchmark on the TRT engine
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
- Camera source (USB / CSI / RTSP / file)
- Model engine path and precision
- Confidence and IoU thresholds
- Output mode (`web` / `display` / `file` / `none`)
- Web stream port (default: 8080)
- TensorRT workspace size
