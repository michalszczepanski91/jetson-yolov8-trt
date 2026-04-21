"""Camera abstraction for USB V4L2, CSI, RTSP, and file sources."""

import cv2


class Camera:
    def __init__(self, cfg: dict):
        source = cfg.get("source", "usb")
        w = cfg.get("width", 1280)
        h = cfg.get("height", 720)
        fps = cfg.get("fps", 30)

        if source == "usb":
            pipeline = cfg.get("device", "/dev/video0")
            self._cap = cv2.VideoCapture(pipeline, cv2.CAP_V4L2)
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            self._cap.set(cv2.CAP_PROP_FPS, fps)

        elif source == "csi":
            sid = cfg.get("csi_sensor_id", 0)
            gst = (
                f"nvarguscamerasrc sensor-id={sid} ! "
                f"video/x-raw(memory:NVMM), width={w}, height={h}, framerate={fps}/1 ! "
                f"nvvidconv ! video/x-raw, format=BGRx ! videoconvert ! "
                f"video/x-raw, format=BGR ! appsink drop=1"
            )
            self._cap = cv2.VideoCapture(gst, cv2.CAP_GSTREAMER)

        elif source == "rtsp":
            url = cfg.get("rtsp_url", "")
            gst = (
                f"rtspsrc location={url} latency=0 ! rtph264depay ! h264parse ! "
                f"nvv4l2decoder ! nvvidconv ! video/x-raw, format=BGRx ! "
                f"videoconvert ! video/x-raw, format=BGR ! appsink drop=1"
            )
            self._cap = cv2.VideoCapture(gst, cv2.CAP_GSTREAMER)

        elif source == "file":
            self._cap = cv2.VideoCapture(cfg.get("file_path", ""))

        else:
            raise ValueError(f"Unknown camera source: {source}")

        if not self._cap.isOpened():
            raise RuntimeError(f"Failed to open camera source: {source}")

    def read(self):
        """Return (ok, bgr_frame)."""
        return self._cap.read()

    def release(self):
        self._cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.release()
