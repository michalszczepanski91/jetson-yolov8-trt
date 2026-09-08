#!/usr/bin/env python3
"""Convert an ONNX model to a TensorRT engine.

TensorRT 10 API is used (builder.build_serialized_network).
Engine files are device-specific — rebuild if moving between Jetson variants.

INT8 requires a calibration dataset (--calib-data path/to/images/).
"""

import argparse
import sys
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description="Build TensorRT engine from ONNX")
    p.add_argument("--onnx", required=True, help="Path to input .onnx file")
    p.add_argument("--output", required=True, help="Output .engine path")
    p.add_argument("--precision", choices=["fp32", "fp16", "int8", "int4"], default="fp16",
                   help="Inference precision (default: fp16)")
    p.add_argument("--workspace-gb", type=int, default=4,
                   help="TensorRT builder workspace in GB (default: 4)")
    p.add_argument("--calib-data", default=None,
                   help="Directory of images for INT8 calibration (required for int8/int4)")
    p.add_argument("--calib-cache", default="models/calibration.cache",
                   help="Path to save/load calibration cache")
    p.add_argument("--calib-batches", type=int, default=100,
                   help="Number of batches to use for calibration (default: 100)")
    p.add_argument("--imgsz", type=int, default=640, help="Model input size")
    return p.parse_args()


def build_calibrator(calib_data: str, cache_path: str, batches: int, imgsz: int):
    import glob
    import numpy as np
    import cv2
    import tensorrt as trt

    image_files = sorted(
        glob.glob(str(Path(calib_data) / "**/*.jpg"), recursive=True) +
        glob.glob(str(Path(calib_data) / "**/*.png"), recursive=True) +
        glob.glob(str(Path(calib_data) / "*.jpg")) +
        glob.glob(str(Path(calib_data) / "*.png"))
    )
    if not image_files:
        print(f"ERROR: no images found in {calib_data}", file=sys.stderr)
        sys.exit(1)

    max_images = batches  # batch_size=1
    image_files = image_files[:max_images]
    print(f"Calibration: using {len(image_files)} images from {calib_data}")

    def preprocess(path):
        img = cv2.imread(path)
        if img is None:
            return None
        h, w = img.shape[:2]
        scale = min(imgsz / h, imgsz / w)
        nh, nw = int(h * scale), int(w * scale)
        resized = cv2.resize(img, (nw, nh))
        canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
        py, px = (imgsz - nh) // 2, (imgsz - nw) // 2
        canvas[py:py + nh, px:px + nw] = resized
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return rgb.transpose(2, 0, 1)[np.newaxis]  # [1,3,H,W]

    class Calibrator(trt.IInt8EntropyCalibrator2):
        def __init__(self):
            super().__init__()
            self._index = 0
            self._cache = Path(cache_path)
            import pycuda.driver as cuda
            import pycuda.autoinit  # noqa
            self._buf = cuda.mem_alloc(1 * 3 * imgsz * imgsz * 4)  # float32

        def get_batch_size(self):
            return 1

        def get_batch(self, names):
            if self._index >= len(image_files):
                return None
            tensor = preprocess(image_files[self._index])
            self._index += 1
            if tensor is None:
                return self.get_batch(names)
            import pycuda.driver as cuda
            cuda.memcpy_htod(self._buf, np.ascontiguousarray(tensor))
            print(f"  Calibrating {self._index}/{len(image_files)}...", end="\r")
            return [int(self._buf)]

        def read_calibration_cache(self):
            if self._cache.exists():
                print(f"Loading calibration cache: {self._cache}")
                return self._cache.read_bytes()
            return None

        def write_calibration_cache(self, cache):
            self._cache.parent.mkdir(parents=True, exist_ok=True)
            self._cache.write_bytes(cache)
            print(f"\nCalibration cache saved: {self._cache}")

    return Calibrator()


def main():
    args = parse_args()

    onnx_path = Path(args.onnx)
    engine_path = Path(args.output)

    if not onnx_path.exists():
        print(f"ERROR: ONNX file not found: {onnx_path}", file=sys.stderr)
        sys.exit(1)

    if args.precision in ("int8", "int4") and args.calib_data is None:
        # Check if calibration cache exists before requiring calib_data
        if not Path(args.calib_cache).exists():
            print(
                f"ERROR: --calib-data required for {args.precision} when no cache exists.\n"
                f"  Example: --calib-data /dataset/VLM/gqa/images",
                file=sys.stderr,
            )
            sys.exit(1)

    engine_path.parent.mkdir(parents=True, exist_ok=True)

    if args.precision in ("int8", "int4"):
        # Must establish pycuda's CUDA context before TensorRT's Builder creates its
        # own — otherwise the calibrator's later `import pycuda.autoinit` (inside
        # build_calibrator()) creates a second, conflicting context after the fact,
        # which manifests as "Could not find any implementation for node ..." during
        # convolution tactic search (TensorRT logs a warning about this exact case:
        # "If using pycuda, try import pycuda.autoinit before importing tensorrt").
        import pycuda.autoinit  # noqa: F401

    import tensorrt as trt

    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)

    network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(network_flags)
    parser = trt.OnnxParser(network, logger)

    print(f"Parsing ONNX: {onnx_path}")
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print(f"  Parse error {i}: {parser.get_error(i)}", file=sys.stderr)
            sys.exit(1)

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, args.workspace_gb * (1 << 30))

    if args.precision == "fp16":
        if not builder.platform_has_fast_fp16:
            print("WARNING: platform does not report fast fp16 — falling back to fp32")
        else:
            config.set_flag(trt.BuilderFlag.FP16)
            print("Precision: fp16")

    elif args.precision == "int8":
        config.set_flag(trt.BuilderFlag.FP16)
        config.set_flag(trt.BuilderFlag.INT8)
        calibrator = build_calibrator(
            args.calib_data or args.calib_cache,
            args.calib_cache,
            args.calib_batches,
            args.imgsz,
        )
        config.int8_calibrator = calibrator
        print("Precision: int8 (fp16 fallback for unsupported layers)")

    elif args.precision == "int4":
        if hasattr(trt.BuilderFlag, "FP4"):
            config.set_flag(trt.BuilderFlag.FP16)
            config.set_flag(trt.BuilderFlag.FP4)
            print("Precision: int4/fp4")
        else:
            print("WARNING: INT4/FP4 not available in this TensorRT version — falling back to int8")
            config.set_flag(trt.BuilderFlag.FP16)
            config.set_flag(trt.BuilderFlag.INT8)
            calibrator = build_calibrator(
                args.calib_data or args.calib_cache,
                args.calib_cache,
                args.calib_batches,
                args.imgsz,
            )
            config.int8_calibrator = calibrator

    else:
        print("Precision: fp32")

    print("Building engine (this takes several minutes on Jetson)...")
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        print("ERROR: engine build failed", file=sys.stderr)
        sys.exit(1)

    with open(engine_path, "wb") as f:
        f.write(serialized)

    size_mb = engine_path.stat().st_size / (1024 ** 2)
    print(f"Saved: {engine_path} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
