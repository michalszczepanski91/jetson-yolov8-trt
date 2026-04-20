#!/usr/bin/env python3
"""Convert an ONNX model to a TensorRT engine.

TensorRT 10 API is used (builder.build_serialized_network).
Engine files are device-specific — rebuild if moving between Jetson variants.
"""

import argparse
import sys
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description="Build TensorRT engine from ONNX")
    p.add_argument("--onnx", required=True, help="Path to input .onnx file")
    p.add_argument("--output", required=True, help="Output .engine path")
    p.add_argument("--precision", choices=["fp32", "fp16"], default="fp16",
                   help="Inference precision (default: fp16)")
    p.add_argument("--workspace-gb", type=int, default=4,
                   help="TensorRT builder workspace in GB (default: 4)")
    return p.parse_args()


def main():
    args = parse_args()

    onnx_path = Path(args.onnx)
    engine_path = Path(args.output)

    if not onnx_path.exists():
        print(f"ERROR: ONNX file not found: {onnx_path}", file=sys.stderr)
        sys.exit(1)

    engine_path.parent.mkdir(parents=True, exist_ok=True)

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
    workspace_bytes = args.workspace_gb * (1 << 30)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_bytes)

    if args.precision == "fp16":
        if not builder.platform_has_fast_fp16:
            print("WARNING: platform does not report fast fp16 — falling back to fp32")
        else:
            config.set_flag(trt.BuilderFlag.FP16)
            print("Precision: fp16")
    else:
        print("Precision: fp32")

    print(f"Building engine (this takes several minutes on Jetson)...")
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
