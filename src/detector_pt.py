"""PyTorch / Ultralytics inference wrapper for YOLOv8."""

import os
import numpy as np
from pathlib import Path

# Prevent ultralytics from trying to write config to /root/.config
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics")


class PTDetector:
    """YOLOv8 inference via Ultralytics raw model forward pass.
    Returns output in [1, 84, 8400] format — same as TRT and ONNX detectors."""

    def __init__(self, pt_path: str | Path, warmup_runs: int = 3):
        import torch
        from ultralytics import YOLO

        pt_path = Path(pt_path)
        if not pt_path.exists():
            raise FileNotFoundError(f"PT model not found: {pt_path}")

        yolo = YOLO(str(pt_path))
        self._model = yolo.model.eval()
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model.to(self._device)

        for _ in range(warmup_runs):
            dummy = np.zeros((1, 3, 640, 640), dtype=np.float32)
            self.infer(dummy)

    def infer(self, image: np.ndarray) -> list[np.ndarray]:
        import torch
        tensor = torch.from_numpy(image).to(self._device)
        with torch.no_grad():
            result = self._model(tensor)
        out = result[0] if isinstance(result, (tuple, list)) else result
        return [out.cpu().numpy()]

    def destroy(self):
        pass
