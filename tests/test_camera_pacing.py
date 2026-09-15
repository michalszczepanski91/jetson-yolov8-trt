"""Tests for Camera's opt-in `target_fps` pacing.

A file source does not self-throttle - VideoCapture.read() returns as fast
as the decoder runs (measured on this device: ~2600 fps on a 640x480 mp4,
against a real camera's 30). embedded-ai-chain's Test 02 / P2 replays fixed
clips so its scene conditions repeat byte-for-byte, which only produces
comparable latency/energy numbers if the loop is paced like a camera.

Uses a fake capture rather than a real file: this asserts the pacing policy,
not OpenCV's decoder, and must run without codecs or hardware.
"""

import sys
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def _camera(cfg):
    """Build a Camera over a fake VideoCapture that always yields a frame."""
    from camera import Camera

    cap = MagicMock()
    cap.isOpened.return_value = True
    cap.read.return_value = (True, "frame")
    with patch("camera.cv2.VideoCapture", return_value=cap):
        return Camera(cfg)


def test_file_source_is_unpaced_by_default():
    """Default behaviour is unchanged - no sleeping, no new config needed."""
    cam = _camera({"source": "file", "file_path": "x.mp4"})
    assert cam._frame_interval is None

    t0 = time.monotonic()
    for _ in range(50):
        cam.read()
    assert time.monotonic() - t0 < 0.1


def test_target_fps_paces_reads():
    cam = _camera({"source": "file", "file_path": "x.mp4", "target_fps": 50})

    t0 = time.monotonic()
    for _ in range(10):
        cam.read()
    elapsed = time.monotonic() - t0

    # 10 frames at 50fps = 0.18s of sleeping (the first read starts the
    # schedule rather than waiting). Generous upper bound - this asserts
    # that pacing happens at roughly the right rate, not the scheduler's
    # precision.
    assert 0.15 < elapsed < 0.40, elapsed


def test_pacing_does_not_burst_to_catch_up_after_a_slow_frame():
    """A loop that fell behind must not then run at the decoder's full rate.

    Bursting would hand the pipeline a batch of frames back-to-back, which
    is precisely the un-camera-like behaviour the pacing exists to prevent -
    and it would show up in the measurement as a latency spike followed by
    an impossible frame rate."""
    cam = _camera({"source": "file", "file_path": "x.mp4", "target_fps": 100})

    cam.read()
    # Simulate a frame that took far longer than the 10ms budget.
    time.sleep(0.15)

    t0 = time.monotonic()
    for _ in range(5):
        cam.read()
    elapsed = time.monotonic() - t0

    # If it tried to catch up, these 5 reads would return near-instantly.
    # Paced, they take ~5 x 10ms.
    assert elapsed > 0.035, f"bursted after falling behind: {elapsed}"


def test_usb_source_is_not_paced_unless_explicitly_asked():
    """The driver already blocks at the negotiated rate; a second throttle
    stacked on top would either do nothing or silently cap the camera."""
    cam = _camera({"source": "usb", "device": "/dev/video0"})
    assert cam._frame_interval is None
