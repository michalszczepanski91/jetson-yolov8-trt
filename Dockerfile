# ─────────────────────────────────────────────────────────────────────────────
#  Dockerfile — Jetson YOLOv8-TRT (Production)
#
#  Base : nvcr.io/nvidia/l4t-pytorch:r36.4.0-pth2.3-py3
#  Arch : linux/arm64 (Jetson Orin)
#  Stack: CUDA 12.2 · cuDNN 8 · TensorRT 10 · PyTorch 2.3
# ─────────────────────────────────────────────────────────────────────────────

# NVIDIA's official L4T PyTorch image — certified for JetPack 6.x / R36
# Contains: CUDA 12.2, cuDNN 8, TensorRT 10, PyTorch 2.3 (Jetson wheel)
FROM nvcr.io/nvidia/l4t-pytorch:r35.2.1-pth2.0-py3

# ── Labels ────────────────────────────────────────────────────────────────────
LABEL maintainer="jetson-yolov8-trt"
LABEL description="YOLOv8 TensorRT inference pipeline for Jetson Orin"
LABEL version="0.1.0"

# ── Environment ───────────────────────────────────────────────────────────────
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV WORKSPACE=/workspace

# GPU capability flags — required for TensorRT and CUDA inside container
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=all

# TensorRT and CUDA paths (already present in base image, made explicit here)
ENV LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu/tegra:/usr/local/cuda/lib64:${LD_LIBRARY_PATH}
ENV PATH=/usr/local/cuda/bin:${PATH}

# ── System dependencies ───────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    # Python & build tools
    python3-pip \
    python3-dev \
    python3-setuptools \
    build-essential \
    cmake \
    pkg-config \
    # OpenCV system libs (L4T already includes OpenCV, just need these)
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgomp1 \
    # GStreamer for CSI cameras
    gstreamer1.0-tools \
    gstreamer1.0-plugins-base \
    gstreamer1.0-plugins-good \
    gstreamer1.0-plugins-bad \
    gstreamer1.0-plugins-ugly \
    gstreamer1.0-libav \
    libgstreamer1.0-dev \
    libgstreamer-plugins-base1.0-dev \
    # V4L2 for USB cameras
    v4l-utils \
    # Networking / RTSP streaming
    curl \
    wget \
    ffmpeg \
    # Utilities
    git \
    nano \
    htop \
    && rm -rf /var/lib/apt/lists/*

# ── Python dependencies ───────────────────────────────────────────────────────
# Upgrade pip first
RUN pip3 install --no-cache-dir --upgrade pip setuptools && \
    pip3 install --no-cache-dir --ignore-installed wheel

# Core numerical / vision stack
RUN pip3 install --no-cache-dir \
    "numpy<2.0" \
    Pillow \
    "scipy<1.11" \
    PyYAML \
    tqdm \
    "matplotlib<3.8" \
    "seaborn<0.13"

# ONNX toolchain
RUN pip3 install --no-cache-dir \
    onnx==1.16.1 \
    onnxruntime==1.19.2

# PyCUDA — needed for manual TensorRT bindings
# Must be built against the system CUDA (included in base image)
RUN CXXFLAGS="-Wno-deprecated-declarations" pip3 install --no-cache-dir pycuda

# Ultralytics YOLOv8
# Pin version for reproducibility; bump as needed
RUN pip3 install --no-cache-dir \
    ultralytics==8.4.40 \
    supervision==0.21.0

# Additional utils
RUN pip3 install --no-cache-dir \
    psutil==5.9.8 \
    rich==13.7.1

# ── Workspace setup ───────────────────────────────────────────────────────────
WORKDIR ${WORKSPACE}

# Copy project source into the image
# (models/ is excluded via .dockerignore — they are volume-mounted at runtime)
COPY src/       ${WORKSPACE}/src/
COPY scripts/   ${WORKSPACE}/scripts/
COPY configs/   ${WORKSPACE}/configs/

# Make scripts executable
RUN chmod +x ${WORKSPACE}/scripts/*.py

# ── Healthcheck ───────────────────────────────────────────────────────────────
# Verifies that Python, torch, CUDA, and TensorRT are importable
HEALTHCHECK --interval=60s --timeout=15s --retries=3 \
    CMD python3 -c "import torch, tensorrt; assert torch.cuda.is_available()" \
    || exit 1

# ── Default entrypoint ────────────────────────────────────────────────────────
# Overridden by docker-compose command or `docker run ... python ...`
CMD ["python3", "src/pipeline.py", "--config", "configs/pipeline.yaml"]
