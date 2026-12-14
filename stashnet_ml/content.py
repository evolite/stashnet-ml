"""Content labels: NudeNet's YOLOv8 detector, with the scaling, padding and post-processing of NudeNet's own code
(nudenet 3.4, MIT on PyPI, AGPL-3.0 on GitHub), so the boxes match it."""

import cv2
import numpy as np

LABELS = (
    "FEMALE_GENITALIA_COVERED",
    "FACE_FEMALE",
    "BUTTOCKS_EXPOSED",
    "FEMALE_BREAST_EXPOSED",
    "FEMALE_GENITALIA_EXPOSED",
    "MALE_BREAST_EXPOSED",
    "ANUS_EXPOSED",
    "FEET_EXPOSED",
    "BELLY_COVERED",
    "FEET_COVERED",
    "ARMPITS_COVERED",
    "ARMPITS_EXPOSED",
    "FACE_MALE",
    "BELLY_EXPOSED",
    "MALE_GENITALIA_EXPOSED",
    "ANUS_COVERED",
    "FEMALE_BREAST_COVERED",
    "BUTTOCKS_COVERED",
)
NMS_IOU = 0.45


def to_input(rgb, size):
    """The picture padded bottom-right to a square, scaled to size x size, as BGR float32 in [0, 1] (NudeNet reads
    pictures with OpenCV, so its model takes BGR)."""
    height, width = rgb.shape[:2]
    side = max(height, width)
    padded = cv2.copyMakeBorder(rgb, 0, side - height, 0, side - width, cv2.BORDER_CONSTANT)
    return cv2.dnn.blobFromImage(padded, 1 / 255.0, (size, size), (0, 0, 0), swapRB=True, crop=False)


def decode(output, width, height, size, min_score):
    """One picture's detector output (1 x (4 + classes) x candidates) to labels, scores and x, y, w, h
    boxes in the picture's pixels, kept inside it."""
    rows = output[0].T
    class_scores = rows[:, 4:]
    scores = class_scores.max(axis=1)
    chosen = scores >= min_score
    rows, scores, labels = rows[chosen], scores[chosen], class_scores[chosen].argmax(axis=1)
    scale = max(width, height) / size
    x = rows[:, 0] - rows[:, 2] / 2
    y = rows[:, 1] - rows[:, 3] / 2
    x = np.clip(x * scale, 0, width)
    y = np.clip(y * scale, 0, height)
    w = np.minimum(rows[:, 2] * scale, width - x)
    h = np.minimum(rows[:, 3] * scale, height - y)
    return labels, scores, np.stack([x, y, w, h], axis=1)


def detect(session, rgb, size, min_score):
    """Labelled boxes in an RGB uint8 picture, best first: (label, score, (x1, y1, x2, y2))."""
    height, width = rgb.shape[:2]
    output = session.run(to_input(rgb, size))[0]
    labels, scores, boxes = decode(output, width, height, size, min_score)
    keep = np.asarray(cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), min_score, NMS_IOU), dtype=np.intp)
    return [
        (LABELS[labels[i]], scores[i], (boxes[i, 0], boxes[i, 1], boxes[i, 0] + boxes[i, 2], boxes[i, 1] + boxes[i, 3]))
        for i in keep.reshape(-1)
    ]
