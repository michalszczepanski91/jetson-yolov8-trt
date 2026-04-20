#!/usr/bin/env python3
"""Export a YOLOv8 .pt model to ONNX format."""

import argparse
import sys
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description="Export YOLOv8 PT → ONNX")
    p.add_argument("--weights", required=True, help="Path to .pt weights file")
    p.add_argument("--imgsz", type=int, default=640, help="Input image size (square)")
    p.add_argument("--output", required=True, help="Output .onnx path")
    p.add_argument("--simplify", action="store_true", default=True,
                   help="Run onnx-simplifier after export (default: True)")
    p.add_argument("--opset", type=int, default=17, help="ONNX opset version")
    return p.parse_args()


def main():
    args = parse_args()

    weights = Path(args.weights)
    output = Path(args.output)

    if not weights.exists():
        print(f"ERROR: weights file not found: {weights}", file=sys.stderr)
        sys.exit(1)

    output.parent.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO

    print(f"Loading model: {weights}")
    model = YOLO(str(weights))

    print(f"Exporting to ONNX (imgsz={args.imgsz}, opset={args.opset}, simplify={args.simplify})")
    exported = model.export(
        format="onnx",
        imgsz=args.imgsz,
        opset=args.opset,
        simplify=args.simplify,
        dynamic=False,
    )

    exported_path = Path(exported)
    if exported_path != output:
        exported_path.rename(output)

    print(f"Saved: {output}")

    # Print output tensor shape so build_engine.py can be verified against it
    import onnx
    m = onnx.load(str(output))
    for out in m.graph.output:
        shape = [d.dim_value for d in out.type.tensor_type.shape.dim]
        print(f"  Output '{out.name}': {shape}")


if __name__ == "__main__":
    main()
