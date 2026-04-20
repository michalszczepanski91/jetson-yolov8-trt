"""TensorRT inference wrapper for YOLOv8."""

from pathlib import Path

import numpy as np
import pycuda.autoinit  # noqa: F401 — initialises CUDA context on import
import pycuda.driver as cuda
import tensorrt as trt


class TRTDetector:
    """Load a serialized TensorRT engine and run inference.

    Usage:
        detector = TRTDetector("models/yolov8n.engine")
        raw = detector.infer(image_640x640_rgb_float32)   # shape [1,3,640,640]
        detector.destroy()
    """

    def __init__(self, engine_path: str | Path, warmup_runs: int = 5):
        self._logger = trt.Logger(trt.Logger.WARNING)
        self._runtime = trt.Runtime(self._logger)

        engine_path = Path(engine_path)
        if not engine_path.exists():
            raise FileNotFoundError(f"Engine not found: {engine_path}")

        with open(engine_path, "rb") as f:
            self._engine = self._runtime.deserialize_cuda_engine(f.read())

        self._context = self._engine.create_execution_context()
        self._allocate_buffers()

        for _ in range(warmup_runs):
            dummy = np.zeros(self._input_shape, dtype=np.float32)
            self.infer(dummy)

    def _allocate_buffers(self):
        self._inputs = []
        self._outputs = []
        self._bindings = []

        for i in range(self._engine.num_io_tensors):
            name = self._engine.get_tensor_name(i)
            shape = tuple(self._engine.get_tensor_shape(name))
            dtype = trt.nptype(self._engine.get_tensor_dtype(name))
            size = int(np.prod(shape))

            host_mem = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)
            self._bindings.append(int(device_mem))

            if self._engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self._inputs.append({"host": host_mem, "device": device_mem, "shape": shape})
                self._input_shape = shape
            else:
                self._outputs.append({"host": host_mem, "device": device_mem,
                                      "shape": shape, "name": name})

        self._stream = cuda.Stream()

    def infer(self, image: np.ndarray) -> list[np.ndarray]:
        """Run inference on a preprocessed image tensor.

        Args:
            image: float32 array of shape [1, 3, H, W], values in [0, 1].

        Returns:
            List of output arrays, one per output tensor.
        """
        np.copyto(self._inputs[0]["host"], image.ravel())

        cuda.memcpy_htod_async(self._inputs[0]["device"], self._inputs[0]["host"], self._stream)

        for i, name in enumerate(
            self._engine.get_tensor_name(j) for j in range(self._engine.num_io_tensors)
        ):
            self._context.set_tensor_address(name, self._bindings[i])

        self._context.execute_async_v3(stream_handle=self._stream.handle)

        for out in self._outputs:
            cuda.memcpy_dtoh_async(out["host"], out["device"], self._stream)

        self._stream.synchronize()

        return [out["host"].reshape(out["shape"]) for out in self._outputs]

    def destroy(self):
        del self._context
        del self._engine
        del self._runtime
