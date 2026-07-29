#!/usr/bin/env python3
"""Pure TensorRT inference latency/FPS for a single .engine file - designed to
be run unchanged both on the host (embedded-ai-chain's .venv) and inside this
repo's own Docker container, to compare the two environments.

Deliberately measures only detector.infer(tensor) - not camera read, not
preprocess, not decode - so the number isolates GPU dispatch + TensorRT
execution overhead specifically, the part containerization could plausibly
affect (vs. e.g. camera driver access, which differs for unrelated reasons).

Caveat this can't remove: the host and container engines are built by
different TensorRT versions (10.3.0 vs 10.16 - see docs/environment.md in the
parent embedded-ai-chain repo for why two engines exist at all), so any delta
here reflects containerization *and* engine-version differences together, not
containerization alone.

Per this project's own convention: every latency number must record the
nvpmodel power mode and jetson_clocks state, and report percentiles, never a
mean. Cold-start (engine load, first-inference JIT-like warmup) is excluded
via a separate warmup phase before the measured runs.

Usage:
    python scripts/benchmark_engine.py --engine /path/to.engine --image /path/to.jpg
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from detector import TRTDetector  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--engine", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--runs", type=int, default=300)
    p.add_argument("--label", default=None, help="e.g. 'host' or 'docker' - included in the JSON output")
    p.add_argument("--results-json", default=None)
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


def percentiles(sorted_values, ps):
    n = len(sorted_values)
    return {f"p{int(p * 100)}": sorted_values[min(int(n * p), n - 1)] for p in ps}


def nvpmodel_mode():
    try:
        out = subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True, timeout=5)
        for line in out.stdout.splitlines():
            if "NV Power Mode" in line:
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return "unknown (nvpmodel not queryable from this environment)"


def jetson_clocks_locked_heuristic():
    """Best-effort, no-sudo check: current CPU0/GPU freq at their max means
    jetson_clocks is very likely locked. Not queryable via `jetson_clocks
    --show` without sudo from inside a container, so this sysfs check is the
    only thing that works the same in both environments."""
    try:
        cpu_cur = int(Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq").read_text())
        cpu_max = int(Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq").read_text())
        return cpu_cur == cpu_max
    except Exception:
        return None


def main():
    args = parse_args()

    detector = TRTDetector(args.engine)
    image = cv2.imread(args.image)
    if image is None:
        raise SystemExit(f"Could not read image: {args.image}")
    tensor = preprocess(image, args.imgsz)

    for _ in range(args.warmup):
        detector.infer(tensor)

    times_ms = []
    for _ in range(args.runs):
        t0 = time.perf_counter()
        detector.infer(tensor)
        times_ms.append((time.perf_counter() - t0) * 1000)
    times_ms.sort()

    pct = percentiles(times_ms, [0.50, 0.95, 0.99])
    row = {
        "label": args.label,
        "engine": args.engine,
        "engine_size_mb": Path(args.engine).stat().st_size / (1024 ** 2) if Path(args.engine).exists() else None,
        "n_runs": args.runs,
        "n_warmup": args.warmup,
        "latency_ms": pct,
        "fps_from_p50": 1000.0 / pct["p50"],
        "nvpmodel_mode": nvpmodel_mode(),
        "jetson_clocks_locked_heuristic": jetson_clocks_locked_heuristic(),
    }
    print(json.dumps(row, indent=2))

    detector.destroy()

    if args.results_json:
        out = Path(args.results_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        rows = json.loads(out.read_text()) if out.exists() else []
        rows.append(row)
        out.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
