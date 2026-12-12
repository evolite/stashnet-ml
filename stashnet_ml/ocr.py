"""PP-OCRv5 mobile text detection (DB) and recognition (SVTR + CTC), as Immich ML runs them with onnxruntime.

The steps follow Immich ML's immich_ml/models/ocr in the same order and precision, so boxes and texts match it on
the CPU. The DB post-processing is adapted from RapidOCR (Apache-2.0, rapidocr/ch_ppocr_det/utils.py @ v3.4);
see THIRD_PARTY_NOTICES.md for the changes.
"""

import math

import cv2
import numpy as np
from PIL import Image

MIN_SIDE = 32
REC_HEIGHT = 48
REC_WIDTHS = (224, 2048)
SCALE = np.float32(1.0 / 127.5)
LINE_GAP = 10


def round32(value):
    return int(round(value / 32) * 32)


def blob(rgb):
    """RGB uint8 HxWx3 to BGR float32 1x3xHxW in [-1, 1], in the same float32 steps as Immich."""
    out = np.empty((1, 3, *rgb.shape[:2]), dtype=np.float32)
    for channel in range(3):
        plane = out[0, 2 - channel]
        np.multiply(rgb[:, :, channel], SCALE, out=plane)
        plane -= 1.0
    return out


def order_points_clockwise(points):
    """Order each group of four points as top-left, top-right, bottom-right, bottom-left."""
    by_x = np.take_along_axis(points, np.argsort(points[..., 0], axis=-1)[..., None], axis=-2)
    pairs = by_x.reshape(*points.shape[:-2], 2, 2, 2)
    first, second = pairs[..., 0, :], pairs[..., 1, :]
    swap = (first[..., 1] > second[..., 1])[..., None]
    top, bottom = np.where(swap, second, first), np.where(swap, first, second)
    return np.concatenate([top, bottom[..., ::-1, :]], axis=-2)


def _span(values, limit):
    lo, hi = math.floor(values.min()), math.ceil(values.max())
    return min(max(lo, 0), limit - 1), min(max(hi, 0), limit - 1)


class DBPostProcess:
    """Differentiable Binarization: probability map to text quadrilaterals and their mean probability."""

    def __init__(self, thresh=0.3, max_candidates=1000, unclip_ratio=1.6, use_dilation=True):
        self.thresh = thresh
        self.max_candidates = max_candidates
        self.unclip_ratio = unclip_ratio
        self.min_size = 3
        self.dilation_kernel = np.ones((2, 2), dtype=np.uint8) if use_dilation else None

    def __call__(self, probs, height, width, box_thresh):
        mask = (probs > self.thresh).view(np.uint8)
        if self.dilation_kernel is not None:
            cv2.dilate(mask, self.dilation_kernel, dst=mask)
        boxes, scores = self.boxes_from_bitmap(probs, mask, width, height, box_thresh)
        return self.filter(boxes, scores, height, width)

    def boxes_from_bitmap(self, probs, bitmap, dest_width, dest_height, box_thresh):
        height, width = bitmap.shape
        contours, _ = cv2.findContours(bitmap, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        boxes, scores = [], []
        for contour in contours[: self.max_candidates]:
            rect = cv2.minAreaRect(contour)
            if min(rect[1]) < self.min_size:
                continue
            score = box_score(probs, cv2.boxPoints(rect))
            if box_thresh > score:
                continue
            box, short_side = self.unclip(rect)
            if short_side < self.min_size + 2:
                continue
            boxes.append(box)
            scores.append(score)
        if not boxes:
            return np.empty((0, 4, 2), dtype=np.float32), np.empty(0, dtype=np.float32)
        scaled = np.stack(boxes)
        scaled *= [dest_width / width, dest_height / height]
        np.clip(np.round(scaled, out=scaled), 0, [dest_width, dest_height], out=scaled)
        return scaled, np.array(scores, dtype=np.float32)

    def unclip(self, rect):
        width, height = rect[1]
        grow = width * height * self.unclip_ratio / (width + height)
        points = cv2.boxPoints((rect[0], (width + grow, height + grow), rect[2])).astype(np.float32, copy=False)
        return points, min(width, height) + grow

    @staticmethod
    def filter(boxes, scores, height, width):
        if len(boxes) == 0:
            return boxes, scores
        boxes = order_points_clockwise(boxes)
        np.clip(boxes, 0, [width - 1, height - 1], out=boxes)
        sides = boxes[:, 1:4:2] - boxes[:, :1]
        np.square(sides, out=sides)
        keep = sides.sum(2).min(1) >= 16
        return boxes[keep], scores[keep]


def box_score(probs, poly):
    """Mean probability inside the polygon."""
    h, w = probs.shape[:2]
    xs, ys = poly.reshape(-1, 2).T
    xmin, xmax = _span(xs, w)
    ymin, ymax = _span(ys, h)
    mask = np.zeros((ymax - ymin + 1, xmax - xmin + 1), dtype=np.uint8)
    cv2.fillPoly(mask, poly.reshape(1, -1, 2).astype(np.int32), 1, offset=(-xmin, -ymin))
    return cv2.mean(probs[ymin : ymax + 1, xmin : xmax + 1], mask)[0]


POSTPROCESS = DBPostProcess()


def reading_order(boxes):
    """Indices of `boxes` top to bottom, then left to right within a line."""
    y_order = np.argsort(boxes[:, 0, 1], kind="stable")
    lines = np.zeros(len(boxes), dtype=np.int32)
    np.cumsum(np.diff(boxes[y_order, 0, 1]) >= LINE_GAP, out=lines[1:])
    return y_order[np.argsort(lines * 1e6 + boxes[y_order, 0, 0], kind="stable")]


def detect(session, image, max_resolution, min_score):
    """Text quadrilaterals (Nx4x2, pixels, clockwise from top-left) in reading order, and their scores."""
    width, height = image.size
    if width < MIN_SIDE or height < MIN_SIDE:
        return np.empty((0, 4, 2), dtype=np.float32), np.empty(0, dtype=np.float32)
    ratio = min(max_resolution / min(height, width), 1.0)
    content_h = max(round32(height * ratio), MIN_SIDE)
    content_w = max(round32(width * ratio), MIN_SIDE)
    resized = np.asarray(image.resize((content_w, content_h), resample=Image.Resampling.LANCZOS))
    probs = np.asarray(session.run(blob(resized))[0][0], dtype=np.float32)
    if probs.ndim == 3:
        probs = probs[0]
    boxes, scores = POSTPROCESS(probs, height, width, min_score)
    if len(boxes) == 0:
        return boxes, scores
    order = reading_order(boxes)
    return boxes[order], scores[order]


def perspective_coeffs(src, dst):
    """For each box, the 8 coefficients that map src points onto dst (PIL's PERSPECTIVE data), as one batched solve."""
    x, y = src[:, :, 0], src[:, :, 1]
    u, v = dst[:, :, 0], dst[:, :, 1]
    a = np.zeros((len(src), 8, 8), dtype=np.float32)
    b = np.empty((len(src), 8, 1), dtype=np.float32)
    a[:, ::2, 0], a[:, ::2, 1], a[:, ::2, 2] = x, y, 1
    a[:, ::2, 6], a[:, ::2, 7] = -u * x, -u * y
    b[:, ::2, 0] = u
    a[:, 1::2, 3], a[:, 1::2, 4], a[:, 1::2, 5] = x, y, 1
    a[:, 1::2, 6], a[:, 1::2, 7] = -v * x, -v * y
    b[:, 1::2, 0] = v
    return np.linalg.solve(a, b)[:, :, 0]


def crop_geometry(boxes):
    """Upright crop width and height for each box, and the coefficients that map the box onto it."""
    widths = np.maximum(
        np.linalg.norm(boxes[:, 1] - boxes[:, 0], axis=1), np.linalg.norm(boxes[:, 2] - boxes[:, 3], axis=1)
    ).astype(np.int32)
    heights = np.maximum(
        np.linalg.norm(boxes[:, 0] - boxes[:, 3], axis=1), np.linalg.norm(boxes[:, 1] - boxes[:, 2], axis=1)
    ).astype(np.int32)
    upright = np.zeros((len(boxes), 4, 2), dtype=np.float32)
    upright[:, 1:3, 0] = widths[:, None]
    upright[:, 2:4, 1] = heights[:, None]
    return widths, heights, perspective_coeffs(upright, boxes)


def input_width(width):
    """The recognizer's input width for a line `width` pixels wide at 48 high: some room past the text."""
    return min(REC_WIDTHS[1], max(REC_WIDTHS[0], math.ceil(width * 1.25)))


def line_blob(image, coeffs, width, height, ratio, stand_up):
    """One text line cut out of the picture, 48 high, BGR in [-1, 1], zero-padded on the right: 1x3x48xW."""
    crop = image.transform(
        size=(int(width), int(height)),
        method=Image.Transform.PERSPECTIVE,
        data=coeffs.tolist(),
        resample=Image.Resampling.BICUBIC,
    )
    crop = np.asarray(crop.rotate(90, expand=True) if stand_up else crop)
    padded = input_width(int(REC_HEIGHT * ratio))
    resized_w = max(1, min(padded, math.ceil(REC_HEIGHT * ratio)))
    out = np.zeros((1, 3, REC_HEIGHT, padded), dtype=np.float32)
    view = out[0, :, :, :resized_w]
    np.multiply(cv2.resize(crop, (resized_w, REC_HEIGHT)).transpose(2, 0, 1)[::-1], SCALE, out=view)
    view -= 1.0
    return out


class CtcDecoder:
    """Greedy CTC over PP-OCR's classes: blank first, then the model's characters, then a space."""

    def __init__(self, characters):
        self.charset = ["", *characters, " "]

    def __call__(self, probs):
        """Text and mean confidence of each row of a NxTxC probability array."""
        indices = probs.argmax(axis=2)
        confidence = np.take_along_axis(probs, indices[:, :, None], axis=2)[:, :, 0].astype(np.float32)
        keep = np.empty(indices.shape, dtype=bool)
        keep[:, 0] = True
        np.not_equal(indices[:, 1:], indices[:, :-1], out=keep[:, 1:])
        keep &= indices != 0
        scores = np.where(keep, confidence, 0).sum(1, dtype=np.float32)
        scores /= np.maximum(keep.sum(1), 1)
        texts = ["".join(map(self.charset.__getitem__, row[k])) for row, k in zip(indices, keep, strict=True)]
        return texts, scores


def recognize(session, decoder, image, boxes):
    """Text and confidence for each box, one line per call (as Immich ML runs it on onnxruntime)."""
    widths, heights, coeffs = crop_geometry(boxes)
    stand_up = heights * 2 >= widths * 3  # PP-OCR stands a crop up when it is 1.5x taller than it is wide
    ratios = np.where(stand_up, heights / widths, widths / heights)
    texts, scores = [], np.zeros(len(boxes), dtype=np.float32)
    for i in range(len(boxes)):
        line = line_blob(image, coeffs[i], widths[i], heights[i], ratios[i], stand_up[i])
        text, score = decoder(np.asarray(session.run(line)[0], dtype=np.float32))
        texts.append(text[0])
        scores[i] = score[0]
    return texts, scores
