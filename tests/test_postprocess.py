"""decode(): NMS must see real boxes.

cv2.dnn.NMSBoxes takes [x, y, w, h]. Passing [x1, y1, x2, y2] makes every
box look larger than it is, so NMS suppressed neighbours that do not overlap
at all (found in the embedded-ai-chain P7 test: a second chair beside the
first was dropped on COCO 000000000139).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from postprocess import decode  # noqa: E402


def _output(boxes_cxcywh, scores, class_ids):
    """A [1, 84, 8400] tensor with the given anchors set, all others zero."""
    out = np.zeros((1, 84, 8400), dtype=np.float32)
    for i, (box, s, c) in enumerate(zip(boxes_cxcywh, scores, class_ids)):
        out[0, :4, i] = box
        out[0, 4 + c, i] = s
    return out


def test_adjacent_non_overlapping_boxes_are_both_kept():
    # Two same-class boxes side by side on the 640 canvas, 10 px apart: IoU 0.
    out = _output([(350, 320, 60, 90), (420, 320, 60, 90)], [0.85, 0.53], [56, 56])
    dets = decode(out, orig_shape=(640, 640), conf_threshold=0.45, iou_threshold=0.45)
    assert len(dets) == 2


def test_far_apart_boxes_are_both_kept():
    out = _output([(100, 100, 50, 50), (500, 500, 50, 50)], [0.9, 0.8], [0, 0])
    dets = decode(out, orig_shape=(640, 640), conf_threshold=0.45, iou_threshold=0.45)
    assert len(dets) == 2


def test_heavily_overlapping_boxes_are_suppressed_to_one():
    # Same box shifted by 4 px: IoU ~0.87, above the 0.45 threshold.
    out = _output([(320, 320, 60, 60), (324, 320, 60, 60)], [0.9, 0.7], [0, 0])
    dets = decode(out, orig_shape=(640, 640), conf_threshold=0.45, iou_threshold=0.45)
    assert len(dets) == 1
    assert abs(dets[0].score - 0.9) < 1e-6


def test_boxes_are_returned_in_xyxy_image_coordinates():
    out = _output([(320, 320, 60, 40)], [0.9], [0])
    (det,) = decode(out, orig_shape=(640, 640), conf_threshold=0.45, iou_threshold=0.45)
    assert det.box == (290, 300, 350, 340)
