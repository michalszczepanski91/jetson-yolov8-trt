#!/usr/bin/env python3
"""Main YOLOv8 TensorRT detection pipeline."""

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml


def parse_args():
    p = argparse.ArgumentParser(description="YOLOv8 TRT live detection pipeline")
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


def overlay_fps(frame: np.ndarray, fps: float):
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA)


def main():
    args = parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    classes_path = Path(args.config).parent / "classes.yaml"
    with open(classes_path) as f:
        class_names = yaml.safe_load(f)["names"]

    sys.path.insert(0, str(Path(__file__).parent.parent))
    from src.camera import Camera
    from src.detector import TRTDetector
    from src.postprocess import decode, draw
    from src.streamer import Streamer

    model_cfg = cfg["model"]
    inf_cfg = cfg["inference"]
    out_cfg = cfg["output"]
    perf_cfg = cfg["performance"]

    input_size = model_cfg["input_size"][0]

    # ENGINE env var overrides config (set by make run ENGINE=...)
    engine_path = os.environ.get("ENGINE", model_cfg["engine"])
    print(f"Loading TensorRT engine: {engine_path}")
    detector = TRTDetector(engine_path, warmup_runs=perf_cfg["warmup_runs"])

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
            if out_cfg.get("show_fps", True):
                overlay_fps(frame, fps)

            if not streamer.write(frame):
                break

    detector.destroy()
    print("Pipeline stopped.")


if __name__ == "__main__":
    main()
