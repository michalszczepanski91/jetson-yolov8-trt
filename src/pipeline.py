#!/usr/bin/env python3
"""Main YOLOv8 detection pipeline — supports TRT, ONNX, and PT backends."""

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/pipeline.yaml")
    return p.parse_args()


def preprocess(frame: np.ndarray, size: int) -> np.ndarray:
    h, w = frame.shape[:2]
    scale = min(size / h, size / w)
    new_h, new_w = int(h * scale), int(w * scale)
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    pad_y = (size - new_h) // 2
    pad_x = (size - new_w) // 2
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return rgb.transpose(2, 0, 1)[np.newaxis]


def overlay_info(frame: np.ndarray, fps: float, backend_label: str):
    text = f"  {backend_label}   FPS: {fps:.1f}  "
    font, scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    # dark background bar
    cv2.rectangle(frame, (0, 0), (tw + 10, th + baseline + 10), (0, 0, 0), -1)
    cv2.putText(frame, text, (5, th + 5), font, scale, (0, 255, 0), thickness, cv2.LINE_AA)


def load_detector(backend: str, engine_path: str, onnx_path: str, pt_path: str, warmup: int):
    if backend == "onnx":
        from src.detector_onnx import ONNXDetector
        print(f"Backend: ONNX  |  {onnx_path}")
        return ONNXDetector(onnx_path, warmup_runs=warmup), f"ONNX  {Path(onnx_path).name}"

    elif backend == "pt":
        from src.detector_pt import PTDetector
        print(f"Backend: PT  |  {pt_path}")
        return PTDetector(pt_path, warmup_runs=warmup), f"PT  {Path(pt_path).name}"

    else:  # trt (default)
        from src.detector import TRTDetector
        print(f"Backend: TRT  |  {engine_path}")
        return TRTDetector(engine_path, warmup_runs=warmup), f"TRT  {Path(engine_path).name}"


def main():
    args = parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    with open(Path(args.config).parent / "classes.yaml") as f:
        class_names = yaml.safe_load(f)["names"]

    sys.path.insert(0, str(Path(__file__).parent.parent))
    from src.camera import Camera
    from src.postprocess import decode, draw
    from src.streamer import Streamer

    model_cfg = cfg["model"]
    inf_cfg = cfg["inference"]
    out_cfg = cfg["output"]
    perf_cfg = cfg["performance"]

    input_size = model_cfg["input_size"][0]

    # Backend and engine from env vars (set by make run BACKEND=... ENGINE=...)
    backend = os.environ.get("BACKEND", "trt").lower()
    engine_path = os.environ.get("ENGINE", model_cfg["engine"])
    onnx_path = model_cfg.get("onnx", "models/yolov8n.onnx")
    pt_path = model_cfg.get("weights", "models/yolov8n.pt")

    detector, backend_label = load_detector(
        backend, engine_path, onnx_path, pt_path, perf_cfg["warmup_runs"]
    )

    frame_times = []

    with Camera(cfg["camera"]) as cam, Streamer(out_cfg) as streamer:
        print("Pipeline running — press Q to quit")
        while True:
            ok, frame = cam.read()
            if not ok:
                print("Camera read failed, exiting.")
                break

            t0 = time.perf_counter()
            tensor = preprocess(frame, input_size)
            outputs = detector.infer(tensor)
            elapsed = time.perf_counter() - t0

            frame_times.append(elapsed)
            if len(frame_times) > 30:
                frame_times.pop(0)
            fps = 1.0 / (sum(frame_times) / len(frame_times))

            detections = decode(
                outputs[0],
                orig_shape=frame.shape[:2],
                input_size=input_size,
                conf_threshold=inf_cfg["conf_threshold"],
                iou_threshold=inf_cfg["iou_threshold"],
                class_names=class_names,
            )

            draw(frame, detections)
            overlay_info(frame, fps, backend_label)

            if not streamer.write(frame):
                break

    detector.destroy()
    print("Pipeline stopped.")


if __name__ == "__main__":
    main()
