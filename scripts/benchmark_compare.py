#!/usr/bin/env python3
"""Compare inference speed across PT, ONNX, and all TRT engines.

Usage (inside dev container):
    python scripts/benchmark_compare.py --image output/test.jpg --runs 100
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True)
    p.add_argument("--runs", type=int, default=100)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--conf", type=float, default=0.45)
    p.add_argument("--iou", type=float, default=0.45)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--classes", default="configs/classes.yaml")
    # subprocess-only args
    p.add_argument("--_backend", default=None)
    p.add_argument("--_model", default=None)
    p.add_argument("--_label", default=None)
    return p.parse_args()


def preprocess(image_bgr, size):
    h, w = image_bgr.shape[:2]
    scale = min(size / h, size / w)
    nh, nw = int(h * scale), int(w * scale)
    resized = cv2.resize(image_bgr, (nw, nh))
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    py, px = (size - nh) // 2, (size - nw) // 2
    canvas[py:py + nh, px:px + nw] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return rgb.transpose(2, 0, 1)[np.newaxis]


def file_size_mb(path):
    p = Path(path)
    return p.stat().st_size / (1024 ** 2) if p.exists() else None


def run_benchmark(detector, tensor, runs, warmup):
    for _ in range(warmup):
        detector.infer(tensor)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        detector.infer(tensor)
        times.append(time.perf_counter() - t0)
    times.sort()
    times = times[:int(len(times) * 0.95)]
    return (sum(times) / len(times)) * 1000


def run_in_subprocess(base_args, backend, model_path, label):
    cmd = [
        sys.executable, __file__,
        "--image", base_args.image,
        "--runs", str(base_args.runs),
        "--warmup", str(base_args.warmup),
        "--conf", str(base_args.conf),
        "--iou", str(base_args.iou),
        "--imgsz", str(base_args.imgsz),
        "--classes", base_args.classes,
        "--_backend", backend,
        "--_model", model_path,
        "--_label", label,
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if result.returncode == 0:
            for line in reversed(result.stdout.strip().splitlines()):
                try:
                    return json.loads(line)
                except json.JSONDecodeError:
                    continue
        else:
            stderr = result.stderr.strip().splitlines()
            print(f"  failed: {stderr[-1] if stderr else 'unknown error'}")
        return None
    except subprocess.TimeoutExpired:
        print("  timed out")
        return None


def subprocess_mode(args):
    """Single-backend benchmark — called from subprocess."""
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from src.postprocess import decode

    with open(args.classes) as f:
        class_names = yaml.safe_load(f)["names"]

    image_bgr = cv2.imread(args.image)
    tensor = preprocess(image_bgr, args.imgsz)
    orig_shape = image_bgr.shape[:2]

    if args._backend == "pt":
        from src.detector_pt import PTDetector
        det = PTDetector(args._model, warmup_runs=0)
    elif args._backend == "onnx":
        from src.detector_onnx import ONNXDetector
        det = ONNXDetector(args._model, warmup_runs=0)
    else:
        from src.detector import TRTDetector
        det = TRTDetector(args._model, warmup_runs=0)

    avg_ms = run_benchmark(det, tensor, args.runs, args.warmup)
    outputs = det.infer(tensor)
    dets = decode(outputs[0], orig_shape, args.imgsz, args.conf, args.iou, class_names)
    det.destroy()

    print(json.dumps({
        "label": args._label,
        "ms": avg_ms,
        "size_mb": file_size_mb(args._model),
        "detections": len(dets),
    }))


def main():
    args = parse_args()

    if args._backend is not None:
        subprocess_mode(args)
        return

    results = []

    candidates = [
        ("pt",   "models/yolov8n.pt",   "PT (PyTorch)"),
        ("onnx", "models/yolov8n.onnx", "ONNX Runtime"),
    ] + [
        ("trt", str(p), f"TRT {p.stem.replace('yolov8n_', '')}")
        for p in sorted(Path("models").glob("*.engine"))
    ]

    for backend, model_path, label in candidates:
        if not Path(model_path).exists():
            continue
        print(f"Benchmarking {label}...")
        r = run_in_subprocess(args, backend, model_path, label)
        if r:
            results.append(r)

    if not results:
        print("No backends produced results.")
        return

    print()
    print(f"{'Backend':<20} {'Latency(ms)':>12} {'FPS':>8} {'Size(MB)':>10} {'Detections':>12}")
    print("-" * 66)
    for r in results:
        fps = 1000.0 / r["ms"]
        size_str = f"{r['size_mb']:.1f}" if r["size_mb"] else "N/A"
        print(f"{r['label']:<20} {r['ms']:>12.1f} {fps:>8.1f} {size_str:>10} {r['detections']:>12}")

    if len(results) > 1 and results[0]["label"].startswith("PT"):
        baseline = results[0]["ms"]
        print()
        print("Speedup vs PT baseline:")
        for r in results[1:]:
            print(f"  {r['label']:<20} {baseline / r['ms']:.1f}x faster")


if __name__ == "__main__":
    main()
