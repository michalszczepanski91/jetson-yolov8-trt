jetson-yolov8-trt/
│
├── docker/
│   ├── Dockerfile                  # Main container image
│   ├── Dockerfile.dev              # Dev variant with extra tools
│   └── .dockerignore
│
├── models/
│   ├── yolov8n.pt                  # Original PyTorch weights
│   ├── yolov8n.onnx                # Exported ONNX model
│   └── yolov8n.engine              # TensorRT engine (built on device)
│
├── src/
│   ├── __init__.py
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
│   ├── pipeline.yaml               # Runtime config (resolution, FPS, etc.)
│   └── classes.yaml                # COCO or custom class labels
│
├── docker-compose.yml              # Easy container launch
├── Makefile                        # Dev shortcuts
└── README.md


┌─────────────────────────────────────────────────────┐
│                  Docker Container                    │
│                                                     │
│  ┌──────────┐    ┌───────────┐    ┌──────────────┐  │
│  │  Camera  │───▶│ Preprocess│───▶│  TensorRT    │  │
│  │  (V4L2 / │    │ (resize,  │    │  Engine      │  │
│  │   CSI)   │    │  normalize│    │  (YOLOv8n)   │  │
│  └──────────┘    └───────────┘    └──────┬───────┘  │
│                                          │           │
│  ┌──────────────────────────────────────▼───────┐   │
│  │         Postprocess (NMS + Label Draw)        │   │
│  └──────────────────────────┬────────────────────┘   │
│                             │                        │
│         ┌───────────────────┼──────────────────┐     │
│         ▼                   ▼                  ▼     │
│   ┌──────────┐       ┌──────────┐       ┌──────────┐ │
│   │  Display │       │   RTSP   │       │  File    │ │
│   │ (OpenCV) │       │  Stream  │       │  Output  │ │
│   └──────────┘       └──────────┘       └──────────┘ │
│                                                     │
│         CUDA / TensorRT / cuDNN / L4T Base          │
└─────────────────────────────────────────────────────┘
         │
   ┌─────▼──────┐
   │ Jetson Orin│  (JetPack 5.x / 6.x, ARM64)
   │  Hardware  │
   └────────────┘


   