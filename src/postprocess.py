"""Postprocessing for YOLOv8 TensorRT output.

YOLOv8 ONNX export produces a single output tensor of shape [1, 84, 8400]:
  - 84 = 4 box coords (cx, cy, w, h) + 80 class scores
  - 8400 = number of anchor predictions

This module decodes that tensor and applies NMS.
"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Detection:
    box: tuple[int, int, int, int]  # x1, y1, x2, y2 in original image coords
    score: float
    class_id: int
    label: str


def decode(
    output: np.ndarray,
    orig_shape: tuple[int, int],
    input_size: int = 640,
    conf_threshold: float = 0.45,
    iou_threshold: float = 0.45,
    class_names: dict[int, str] | None = None,
) -> list[Detection]:
    """Decode raw TensorRT output into Detection objects.

    Args:
        output:         Raw model output, shape [1, 84, 8400] or [84, 8400].
        orig_shape:     (height, width) of the original image before resizing.
        input_size:     Square input size used during inference (default 640).
        conf_threshold: Minimum confidence to keep a detection.
        iou_threshold:  NMS IoU threshold.
        class_names:    Dict mapping class_id → label string.

    Returns:
        List of Detection objects in original image coordinates.
    """
    pred = output.squeeze()  # [84, 8400]
    if pred.ndim != 2 or pred.shape[0] != 84:
        raise ValueError(f"Unexpected output shape: {pred.shape}, expected [84, 8400]")

    boxes_cxcywh = pred[:4].T      # [8400, 4]
    class_scores = pred[4:].T      # [8400, 80]

    scores = class_scores.max(axis=1)
    class_ids = class_scores.argmax(axis=1)

    mask = scores >= conf_threshold
    boxes_cxcywh = boxes_cxcywh[mask]
    scores = scores[mask]
    class_ids = class_ids[mask]

    if len(scores) == 0:
        return []

    # cx,cy,w,h → x1,y1,x2,y2
    x1 = boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] / 2
    y1 = boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] / 2
    x2 = boxes_cxcywh[:, 0] + boxes_cxcywh[:, 2] / 2
    y2 = boxes_cxcywh[:, 1] + boxes_cxcywh[:, 3] / 2
    boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)

    # NMS, class-agnostic. cv2.dnn.NMSBoxes takes [x, y, w, h]: handing it
    # xyxy makes every box look bigger than it is and suppresses neighbours
    # that do not overlap at all.
    boxes_xywh = np.stack([x1, y1, boxes_cxcywh[:, 2], boxes_cxcywh[:, 3]], axis=1)
    keep_indices = cv2.dnn.NMSBoxes(
        boxes_xywh.tolist(), scores.tolist(), conf_threshold, iou_threshold
    )
    if len(keep_indices) == 0:
        return []
    keep_indices = keep_indices.flatten()

    # Scale from input_size back to original image dimensions
    orig_h, orig_w = orig_shape
    scale = min(input_size / orig_h, input_size / orig_w)
    pad_x = (input_size - orig_w * scale) / 2
    pad_y = (input_size - orig_h * scale) / 2

    detections = []
    for idx in keep_indices:
        bx1 = int((boxes_xyxy[idx, 0] - pad_x) / scale)
        by1 = int((boxes_xyxy[idx, 1] - pad_y) / scale)
        bx2 = int((boxes_xyxy[idx, 2] - pad_x) / scale)
        by2 = int((boxes_xyxy[idx, 3] - pad_y) / scale)

        bx1 = max(0, min(bx1, orig_w))
        by1 = max(0, min(by1, orig_h))
        bx2 = max(0, min(bx2, orig_w))
        by2 = max(0, min(by2, orig_h))

        cid = int(class_ids[idx])
        label = class_names.get(cid, str(cid)) if class_names else str(cid)
        detections.append(Detection(
            box=(bx1, by1, bx2, by2),
            score=float(scores[idx]),
            class_id=cid,
            label=label,
        ))

    return detections


def draw(image: np.ndarray, detections: list[Detection],
         thickness: int = 2, font_scale: float = 0.6) -> np.ndarray:
    """Draw bounding boxes and labels onto a BGR image (in-place)."""
    for det in detections:
        x1, y1, x2, y2 = det.box
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), thickness)
        text = f"{det.label} {det.score:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        cv2.rectangle(image, (x1, y1 - th - 4), (x1 + tw, y1), (0, 255, 0), -1)
        cv2.putText(image, text, (x1, y1 - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 1, cv2.LINE_AA)
    return image
