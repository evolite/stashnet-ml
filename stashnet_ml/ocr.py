"""PP-OCRv5 mobile text detection (DB) and recognition (SVTR + CTC).

Based on RapidOCR (Apache-2.0): the DB post-processing (rapidocr/ch_ppocr_det/utils.py), the line crop
(rapidocr/utils/process_img.py) and the CTC decoding (rapidocr/ch_ppocr_rec/utils.py), changed as
THIRD_PARTY_NOTICES.md lists. The picture scaling, line order and input widths are set so the results match
Immich ML's (docs/parity.md).
"""

import math

import cv2
import numpy as np
from PIL import Image

MIN_SIDE = 32
BINARY_THRESHOLD = 0.3
MAX_CANDIDATES = 1000
UNCLIP_RATIO = 1.6
MIN_BOX_SIDE = 3
LINE_GAP = 10
REC_HEIGHT = 48
MIN_INPUT_WIDTH, MAX_INPUT_WIDTH = 224, 2048
SCALE = np.float32(2 / 255)
DILATE = np.ones((2, 2), dtype=np.uint8)


def no_boxes():
    return np.empty((0, 4, 2), dtype=np.float32), np.empty(0, dtype=np.float32)


def to_input(rgb):
    """RGB uint8 HxWx3 to the BGR float32 3xHxW in [-1, 1] that PaddleOCR models take."""
    return np.ascontiguousarray(rgb[:, :, ::-1].transpose(2, 0, 1) * SCALE - np.float32(1))


def multiple_of_32(value):
    return max(MIN_SIDE, int(round(value / 32)) * 32)


def detection_size(width, height, max_resolution):
    """Size to run detection at: the short side at most max_resolution, both sides multiples of 32."""
    shrink = min(1.0, max_resolution / min(width, height))
    return multiple_of_32(width * shrink), multiple_of_32(height * shrink)


def clockwise(points):
    """Four points ordered top-left, top-right, bottom-right, bottom-left."""
    by_x = points[np.argsort(points[:, 0], kind="stable")]
    top_left, bottom_left = by_x[:2][np.argsort(by_x[:2, 1], kind="stable")]
    top_right, bottom_right = by_x[2:][np.argsort(by_x[2:, 1], kind="stable")]
    return np.array([top_left, top_right, bottom_right, bottom_left], dtype=np.float32)


def mean_inside(probs, points):
    """Mean probability inside a quadrilateral."""
    h, w = probs.shape
    x0, y0 = np.clip(np.floor(points.min(0)), 0, [w - 1, h - 1]).astype(int)
    x1, y1 = np.clip(np.ceil(points.max(0)), 0, [w - 1, h - 1]).astype(int)
    mask = np.zeros((y1 - y0 + 1, x1 - x0 + 1), dtype=np.uint8)
    cv2.fillPoly(mask, [(points - [x0, y0]).astype(np.int32)], 1)
    return cv2.mean(probs[y0 : y1 + 1, x0 : x1 + 1], mask)[0]


def grown(rect):
    """The rectangle offset outwards by area * UNCLIP_RATIO / perimeter on every side, and its shorter side."""
    center, (w, h), angle = rect
    grow = 2 * (w * h * UNCLIP_RATIO / (2 * (w + h)))
    return cv2.boxPoints((center, (w + grow, h + grow), angle)), min(w, h) + grow


def text_boxes(probs, width, height, min_score):
    """DB post-processing: probability map to text quadrilaterals in picture pixels, and their scores."""
    mask = cv2.dilate((probs > BINARY_THRESHOLD).astype(np.uint8), DILATE)
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    to_picture = (width / probs.shape[1], height / probs.shape[0])
    boxes, scores = [], []
    for contour in contours[:MAX_CANDIDATES]:
        rect = cv2.minAreaRect(contour)
        if min(rect[1]) < MIN_BOX_SIDE:
            continue
        score = mean_inside(probs, cv2.boxPoints(rect))
        if score < min_score:
            continue
        points, short_side = grown(rect)
        if short_side < MIN_BOX_SIDE + 2:
            continue
        points = np.clip(np.round((points * to_picture).astype(np.float32)), 0, [width, height])
        box = np.clip(clockwise(points), 0, [width - 1, height - 1]).astype(np.float32)
        if min(np.linalg.norm(box[1] - box[0]), np.linalg.norm(box[3] - box[0])) < 4:
            continue
        boxes.append(box)
        scores.append(score)
    if not boxes:
        return no_boxes()
    return np.stack(boxes), np.array(scores, dtype=np.float32)


def reading_order(boxes):
    """Box indices line by line from the top, left to right in a line. A box starts a new line when its top-left
    corner is LINE_GAP or more pixels below the previous box's."""
    lines, previous_y = [], None
    for i in sorted(range(len(boxes)), key=lambda i: boxes[i, 0, 1]):
        y = boxes[i, 0, 1]
        if previous_y is None or y - previous_y >= LINE_GAP:
            lines.append([])
        lines[-1].append(i)
        previous_y = y
    return [i for line in lines for i in sorted(line, key=lambda i: boxes[i, 0, 0])]


def detect(session, image, max_resolution, min_score):
    """Text quadrilaterals (Nx4x2, pixels, clockwise from top-left) in reading order, and their scores."""
    if min(image.size) < MIN_SIDE:
        return no_boxes()
    resized = image.resize(detection_size(*image.size, max_resolution), resample=Image.Resampling.LANCZOS)
    probs = np.asarray(session.run(to_input(np.asarray(resized))[None])[0], dtype=np.float32)
    boxes, scores = text_boxes(probs.reshape(probs.shape[-2:]), image.width, image.height, min_score)
    order = reading_order(boxes)
    return boxes[order], scores[order]


def line_crop(image, box):
    """The text line inside a quadrilateral, straightened, and turned upright when it is 1.5x taller than wide."""
    width = int(max(np.linalg.norm(box[0] - box[1]), np.linalg.norm(box[2] - box[3])))
    height = int(max(np.linalg.norm(box[0] - box[3]), np.linalg.norm(box[1] - box[2])))
    corners = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float32)
    to_box = cv2.getPerspectiveTransform(corners, box.astype(np.float32))  # PIL maps output pixels to input pixels
    coeffs = (to_box.reshape(-1)[:8] / to_box[2, 2]).tolist()
    crop = np.asarray(image.transform((width, height), Image.Transform.PERSPECTIVE, coeffs, Image.Resampling.BICUBIC))
    return np.rot90(crop) if height >= 1.5 * width else crop


def line_input(crop):
    """A line crop scaled to REC_HEIGHT, as model input 1x3xHxW, with zeros on the right for some room past the text."""
    aspect = crop.shape[1] / crop.shape[0]
    room = min(MAX_INPUT_WIDTH, max(MIN_INPUT_WIDTH, math.ceil(int(REC_HEIGHT * aspect) * 1.25)))
    text_width = max(1, min(room, math.ceil(REC_HEIGHT * aspect)))
    out = np.zeros((1, 3, REC_HEIGHT, room), dtype=np.float32)
    out[0, :, :, :text_width] = to_input(cv2.resize(np.ascontiguousarray(crop), (text_width, REC_HEIGHT)))
    return out


class CtcDecoder:
    """Greedy CTC over PP-OCR's classes: blank, the model's characters, then a space."""

    def __init__(self, characters):
        self.classes = ["", *characters, " "]

    def __call__(self, probs):
        """Text and mean confidence of each row of an NxTxC probability array."""
        texts, scores = [], np.zeros(len(probs), dtype=np.float32)
        for row, (best, confidence) in enumerate(zip(probs.argmax(axis=2), probs.max(axis=2), strict=True)):
            new = np.ones(len(best), dtype=bool)
            new[1:] = best[1:] != best[:-1]
            read = new & (best != 0)
            texts.append("".join(self.classes[c] for c in best[read]))
            if read.any():
                scores[row] = confidence[read].sum(dtype=np.float32) / np.float32(read.sum())
        return texts, scores


def recognize(session, decoder, image, boxes):
    """Text and confidence for each box, one line per model call."""
    texts, scores = [], np.zeros(len(boxes), dtype=np.float32)
    for i, box in enumerate(boxes):
        (text,), (scores[i],) = decoder(np.asarray(session.run(line_input(line_crop(image, box)))[0], np.float32))
        texts.append(text)
    return texts, scores
