#!/usr/bin/env python3
"""Smoke-test: run TRT inference on a single image and save annotated result.

Usage (inside the dev container):
    python scripts/infer_image.py \
        --engine models/yolov8n.engine \
        --image  path/to/image.jpg \
        --output output/result.jpg
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml


def parse_args():
    p = argparse.ArgumentParser(description="Single-image TensorRT inference")
    p.add_argument("--engine", required=True, help="Path to .engine file")
    p.add_argument("--image", required=True, help="Input image path")
    p.add_argument("--output", default="output/result.jpg", help="Output image path")
    p.add_argument("--classes", default="configs/classes.yaml", help="COCO classes yaml")
    p.add_argument("--conf", type=float, default=0.45, help="Confidence threshold")
    p.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    p.add_argument("--imgsz", type=int, default=640, help="Model input size")
    return p.parse_args()


def preprocess(image_bgr: np.ndarray, size: int) -> np.ndarray:
    """Letterbox → normalise → NCHW float32."""
    h, w = image_bgr.shape[:2]
    scale = min(size / h, size / w)
    new_h, new_w = int(h * scale), int(w * scale)
    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    pad_y = (size - new_h) // 2
    pad_x = (size - new_w) // 2
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized

    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return rgb.transpose(2, 0, 1)[np.newaxis]  # [1, 3, H, W]


def main():
    args = parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        print(f"ERROR: image not found: {image_path}", file=sys.stderr)
        sys.exit(1)

    with open(args.classes) as f:
        class_names = yaml.safe_load(f)["names"]

    # Import here so CUDA init happens after arg validation
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from src.detector import TRTDetector
    from src.postprocess import decode, draw

    print(f"Loading engine: {args.engine}")
    detector = TRTDetector(args.engine, warmup_runs=5)

    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        print(f"ERROR: could not read image: {image_path}", file=sys.stderr)
        sys.exit(1)

    orig_shape = image_bgr.shape[:2]  # (h, w)
    input_tensor = preprocess(image_bgr, args.imgsz)

    t0 = time.perf_counter()
    outputs = detector.infer(input_tensor)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    detections = decode(
        outputs[0],
        orig_shape=orig_shape,
        input_size=args.imgsz,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        class_names=class_names,
    )

    print(f"Inference: {elapsed_ms:.1f} ms  |  Detections: {len(detections)}")
    for det in detections:
        print(f"  {det.label:20s}  conf={det.score:.3f}  box={det.box}")

    annotated = draw(image_bgr.copy(), detections)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), annotated)
    print(f"Saved: {output_path}")

    detector.destroy()


if __name__ == "__main__":
    main()
