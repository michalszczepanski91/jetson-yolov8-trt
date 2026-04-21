"""ONNX Runtime inference wrapper for YOLOv8."""

from pathlib import Path

import numpy as np
import onnxruntime as ort


class ONNXDetector:
    def __init__(self, onnx_path: str | Path, warmup_runs: int = 3):
        onnx_path = Path(onnx_path)
        if not onnx_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {onnx_path}")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1

        available = ort.get_available_providers()
        providers = ["CUDAExecutionProvider"] if "CUDAExecutionProvider" in available else ["CPUExecutionProvider"]
        self._session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)
        print(f"  ONNX provider: {self._session.get_providers()[0]}")
        self._input_name = self._session.get_inputs()[0].name
        self._input_shape = tuple(self._session.get_inputs()[0].shape)

        for _ in range(warmup_runs):
            dummy = np.zeros(self._input_shape, dtype=np.float32)
            self.infer(dummy)

    def infer(self, image: np.ndarray) -> list[np.ndarray]:
        return self._session.run(None, {self._input_name: image})

    def destroy(self):
        pass
