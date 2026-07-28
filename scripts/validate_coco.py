#!/usr/bin/env python3
"""YOLOv8 accuracy validation on COCO val2017.

Uses Ultralytics' built-in `model.val()` — its own AutoBackend loads pt/onnx/
engine weights uniformly and its own pycocotools-based COCOeval produces the
standard mAP@0.5 / mAP@0.5:0.95 numbers. This measures the exported model's
accuracy, not this repo's own src/detector_*.py + src/postprocess.py pipeline
code (a separate concern if that custom pre/postprocess path ever needs its
own regression test).

Usage (inside dev container, via `make validate-coco WEIGHTS=...`):
    python scripts/validate_coco.py --weights models/yolov8n.pt
    python scripts/validate_coco.py --weights models/yolov8n_fp16.engine
"""

import argparse
import json
import shutil
from pathlib import Path

import yaml
from ultralytics import YOLO


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True, help="Path to .pt / .onnx / .engine weights")
    p.add_argument("--data", default="configs/coco-val.yaml")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.001)  # ultralytics val default: full PR curve
    p.add_argument("--iou", type=float, default=0.7)     # ultralytics val default
    p.add_argument("--device", default="0")
    p.add_argument("--results-json", default=None, help="Append a JSON result row to this file")
    return p.parse_args()


def ensure_yolo_labels(data_root: Path, split: str) -> None:
    """model.val()'s internal P/R/mAP computation matches predictions against
    YOLO-format labels/<split>/*.txt, not the raw COCO JSON — generate them once
    from annotations/instances_<split>.json if missing.

    convert_coco() always writes into a *fresh* directory (it calls
    increment_path() on save_dir, bumping to a sibling dir like coco2/ if the
    target already exists) rather than merging into one, so we point it at a
    scratch dir and move just the labels/<split> folder into place.
    """
    labels_dir = data_root / "labels" / split
    if labels_dir.exists() and any(labels_dir.iterdir()):
        return

    from ultralytics.data.converter import convert_coco

    tmp_ann_dir = data_root / f".tmp_ann_{split}"
    tmp_out_dir = data_root / f".tmp_out_{split}"
    for d in (tmp_ann_dir, tmp_out_dir):
        if d.exists():
            shutil.rmtree(d)
    tmp_ann_dir.mkdir()
    src_json = data_root / "annotations" / f"instances_{split}.json"
    (tmp_ann_dir / src_json.name).symlink_to(src_json)

    convert_coco(
        labels_dir=str(tmp_ann_dir),
        save_dir=str(tmp_out_dir),
        use_segments=False,
        use_keypoints=False,
        cls91to80=True,
    )

    labels_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(tmp_out_dir / "labels" / split), str(labels_dir))
    shutil.rmtree(tmp_ann_dir)
    shutil.rmtree(tmp_out_dir)


def main():
    args = parse_args()

    with open(args.data) as f:
        data_cfg = yaml.safe_load(f)
    split = Path(data_cfg["val"]).name  # e.g. "images/val2017" -> "val2017"
    ensure_yolo_labels(Path(data_cfg["path"]), split)

    model = YOLO(args.weights)
    metrics = model.val(
        data=args.data,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        split="val",
        save_json=True,
        plots=False,
    )

    weights_path = Path(args.weights)
    row = {
        "weights": args.weights,
        "size_mb": weights_path.stat().st_size / (1024**2) if weights_path.exists() else None,
        "map50": metrics.box.map50,
        "map50_95": metrics.box.map,
        "precision": metrics.box.mp,
        "recall": metrics.box.mr,
    }
    print(json.dumps(row, indent=2))

    if args.results_json:
        out = Path(args.results_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        rows = json.loads(out.read_text()) if out.exists() else []
        rows.append(row)
        out.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
