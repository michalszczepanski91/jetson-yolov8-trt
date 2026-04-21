# ─────────────────────────────────────────────────────────────────────────────
#  Dockerfile — Jetson YOLOv8-TRT (Production)
#  Same base as dev image — confirmed working on R36.4.7 / driver 540.4.0
# ─────────────────────────────────────────────────────────────────────────────

FROM nvcr.io/nvidia/pytorch:26.03-py3

LABEL maintainer="jetson-yolov8-trt"
LABEL description="YOLOv8 TensorRT inference pipeline for Jetson Orin"
LABEL version="0.1.0"

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV WORKSPACE=/workspace
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=all

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgomp1 \
    gstreamer1.0-tools \
    gstreamer1.0-plugins-base \
    gstreamer1.0-plugins-good \
    gstreamer1.0-plugins-bad \
    gstreamer1.0-plugins-ugly \
    gstreamer1.0-libav \
    libgstreamer1.0-dev \
    libgstreamer-plugins-base1.0-dev \
    v4l-utils \
    curl \
    wget \
    ffmpeg \
    git \
    nano \
    htop \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir \
    ultralytics==8.4.40 \
    onnx==1.16.1 \
    onnxruntime==1.20.1 \
    pycuda \
    PyYAML \
    flask \
    supervision==0.21.0 \
    psutil==5.9.8 \
    rich==13.7.1

WORKDIR ${WORKSPACE}

COPY src/       ${WORKSPACE}/src/
COPY scripts/   ${WORKSPACE}/scripts/
COPY configs/   ${WORKSPACE}/configs/

RUN chmod +x ${WORKSPACE}/scripts/*.py

CMD ["python3", "src/pipeline.py", "--config", "configs/pipeline.yaml"]
