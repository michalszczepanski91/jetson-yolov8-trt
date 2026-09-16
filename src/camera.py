"""Camera abstraction for USB V4L2, CSI, RTSP, and file sources."""

import time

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

        # Pacing for sources that do not self-throttle.
        #
        # A live source is rate-limited by physics: the USB/CSI driver hands
        # over a frame every 1/fps second and read() blocks until it does.
        # A *file* source has no such clock - VideoCapture.read() returns as
        # fast as the decoder can run, several hundred fps on this device.
        # That is usually what you want for offline batch processing, and it
        # is exactly wrong for a perception pipeline being measured: the loop
        # would run at a frame rate the real system never sees, and no
        # latency or energy number taken that way would be comparable to one
        # taken from the camera.
        #
        # Added for embedded-ai-chain's Test 02 / P2 (2026-09-15), which
        # replays fixed clips so its scene conditions are byte-identical run
        # to run, and therefore needs the file source to behave like a 30fps
        # camera rather than like a decoder benchmark.
        #
        # Deliberately opt-in via `target_fps` rather than defaulting to
        # `fps` for every source: on a live source this would be a second
        # throttle stacked on top of the driver's own, and if it were ever
        # set slightly fast it would silently do nothing while looking like
        # it worked - the same class of failure as the missing FOURCC above.
        # Off unless asked for.
        target_fps = cfg.get("target_fps")
        self._frame_interval = 1.0 / float(target_fps) if target_fps else None
        self._next_frame_at: float | None = None

        # Looping and position, for file sources being used as a stand-in
        # for a continuously-running camera.
        #
        # A camera never ends. A file does, and at EOF read() returns
        # (False, None), which ends the consumer's loop - so a file source
        # can only stand in for a camera for as long as the file lasts. A
        # measurement run has to outlive its clip: the pipeline it drives
        # takes minutes to become ready (embedded-ai-chain starts a vLLM
        # container and waits up to 300s for it), and a clip that had
        # already run out, or already played its first conditions, before
        # the consumer was ready would be useless.
        #
        # `frame_index` is the position within the CURRENT pass, reset on
        # each wrap. A consumer that records it per frame can work out which
        # part of the clip a given frame came from without needing to know
        # when playback started - which is what makes a looping clip
        # analysable at all.
        self._loop = bool(cfg.get("loop", False))
        self.frame_index = -1
        self.loop_count = 0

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
        """Return (ok, bgr_frame).

        When `target_fps` is configured, paces the caller to that rate (see
        __init__). The sleep happens BEFORE the decode, so the time a
        caller's own timer attributes to "waiting for a frame" covers the
        same thing it does on a live source, where the block is also in
        read(). embedded-ai-chain's yolo_producer starts its frame timer
        before this call for exactly that reason.

        Paces against a monotonic schedule rather than sleeping a fixed
        interval per frame, so a slow frame is not compounded by the next
        one also starting late - the loop holds the average rate instead of
        drifting steadily behind it."""
        if self._frame_interval is not None:
            now = time.monotonic()
            if self._next_frame_at is None:
                self._next_frame_at = now
            elif now < self._next_frame_at:
                time.sleep(self._next_frame_at - now)
            # If we are already behind schedule, do not try to catch up by
            # running fast - just restart the schedule from now. Catching up
            # would produce a burst at the decoder's full rate, which is the
            # behaviour this pacing exists to prevent.
            self._next_frame_at = max(time.monotonic(), self._next_frame_at) + self._frame_interval
        ok, frame = self._cap.read()
        if not ok and self._loop:
            # EOF: rewind and take the first frame of the next pass. Guarded
            # against a source that rewinds but still will not decode (a
            # truncated or non-seekable file), which would otherwise spin
            # here forever instead of ending the consumer's loop.
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self._cap.read()
            if ok:
                self.loop_count += 1
                self.frame_index = -1
        if ok:
            self.frame_index += 1
        return ok, frame

    def release(self):
        self._cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.release()
