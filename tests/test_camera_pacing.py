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


# ── looping + position (embedded-ai-chain Test 02 / P2) ─────────────────────
# A camera never ends; a file does, and at EOF read() returns (False, None),
# which ends the consumer's loop. A measurement run has to outlive its clip:
# the pipeline it drives takes minutes to come up (a vLLM container, up to
# 300s), so a clip that had already ended - or already played its first
# conditions - before the consumer was ready would be useless.


def _looping_camera(n_frames, **cfg):
    """Fake capture that yields n_frames then EOF, and rewinds on seek."""
    from camera import Camera

    state = {"pos": 0}

    def _read():
        if state["pos"] >= n_frames:
            return (False, None)
        state["pos"] += 1
        return (True, f"frame{state['pos'] - 1}")

    def _set(prop, value):
        # Only POS_FRAMES matters here; treat a seek to 0 as a rewind.
        if value == 0:
            state["pos"] = 0
        return True

    cap = MagicMock()
    cap.isOpened.return_value = True
    cap.read.side_effect = _read
    cap.set.side_effect = _set
    with patch("camera.cv2.VideoCapture", return_value=cap):
        return Camera({"source": "file", "file_path": "x.mp4", **cfg})


def test_file_source_stops_at_eof_by_default():
    """Unchanged default: no loop unless asked for."""
    cam = _looping_camera(5)
    got = 0
    while True:
        ok, _ = cam.read()
        if not ok:
            break
        got += 1
    assert got == 5


def test_loop_rewinds_at_eof_and_keeps_delivering():
    cam = _looping_camera(5, loop=True)
    for _ in range(12):
        ok, _ = cam.read()
        assert ok, "looping source returned EOF"
    assert cam.loop_count == 2


def test_frame_index_resets_each_pass_and_is_monotonic_within_one():
    """The condition a frame belongs to is a property of the FRAME, not of
    the wall clock - so a consumer must be able to ask where in the clip it
    is, without knowing when playback started."""
    cam = _looping_camera(4, loop=True)
    seen = []
    for _ in range(10):
        cam.read()
        seen.append((cam.loop_count, cam.frame_index))

    assert seen[:4] == [(0, 0), (0, 1), (0, 2), (0, 3)]
    assert seen[4] == (1, 0)      # wrapped, index reset
    assert seen[8] == (2, 0)      # wrapped again
    for (la, ia), (lb, ib) in zip(seen, seen[1:]):
        assert (lb, ib) == (la, ia + 1) if lb == la else ib == 0


def test_a_source_that_rewinds_but_cannot_decode_does_not_spin_forever():
    """Guard against a truncated or non-seekable file: the loop must give up
    and end the consumer's loop rather than hanging the producer thread."""
    from camera import Camera

    cap = MagicMock()
    cap.isOpened.return_value = True
    cap.read.return_value = (False, None)   # never decodes, even after seek
    cap.set.return_value = True
    with patch("camera.cv2.VideoCapture", return_value=cap):
        cam = Camera({"source": "file", "file_path": "broken.mp4", "loop": True})

    ok, _ = cam.read()
    assert ok is False
    assert cam.loop_count == 0
