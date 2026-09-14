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
            # FOURCC must be set BEFORE width/height - V4L2 renegotiates the
            # frame size against the pixel format, so setting it after can
            # silently drop back to a size the old format supported.
            #
            # Why this line exists (measured 2026-09-14, embedded-ai-chain's
            # Phase 9 co-residency run): without it OpenCV takes the driver's
            # default pixel format, which on this camera is YUYV. YUYV is
            # uncompressed, so 1280x720 needs ~1.8MB per frame and USB
            # bandwidth caps it at **10fps** - the device advertises exactly
            # 10/7.5/5 fps at that size and nothing faster. The same camera
            # offers MJPG at 1280x720x30fps. `fps: 30` in pipeline.yaml was
            # therefore requested and silently not honoured for as long as this
            # file has existed, and the parent project's "30fps perception
            # loop" was really 10fps. The trade is real but favourable here:
            # MJPG costs a JPEG decode per frame on CPU, YUYV costs 3x the USB
            # bandwidth and two thirds of the frame rate.
            fourcc = cfg.get("fourcc", "MJPG")
            if fourcc:
                self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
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

        self._requested = {"width": w, "height": h, "fps": fps, "source": source}

        if not self._cap.isOpened():
            raise RuntimeError(f"Failed to open camera source: {source}")

    def negotiated(self) -> dict:
        """What the driver actually gave us, read back off the open device.

        Exists because the failure this class had was *silent*: `pipeline.yaml`
        asked for 30fps, V4L2 gave 10, and nothing anywhere compared the two.
        A request is not a setting until the driver agrees to it, so callers
        should log this rather than trusting the config they passed in."""
        raw = int(self._cap.get(cv2.CAP_PROP_FOURCC))
        fourcc = "".join(chr((raw >> (8 * i)) & 0xFF) for i in range(4)) if raw else ""
        return {
            "width": int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": self._cap.get(cv2.CAP_PROP_FPS),
            "fourcc": fourcc,
        }

    def warn_if_not_honoured(self) -> list[str]:
        """Return a list of human-readable mismatches between what was asked
        for and what the driver agreed to. Empty list means the request held."""
        got = self.negotiated()
        out = []
        for key in ("width", "height", "fps"):
            want, have = self._requested[key], got[key]
            if want and have and abs(float(want) - float(have)) > 0.5:
                out.append(f"{key}: requested {want}, driver gave {have}")
        return out

    def read(self):
        """Return (ok, bgr_frame)."""
        return self._cap.read()

    def release(self):
        self._cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.release()
