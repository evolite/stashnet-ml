"""buffalo_l faces: SCRFD detection (det_10g), ArcFace recognition (w600k_r50) and age and gender (genderage), as
insightface runs them.

The steps follow insightface's SCRFD and face_align code (MIT); they are kept in the same order and precision as
Immich ML so the vectors match it.
"""

from functools import lru_cache

import cv2
import numpy as np

DET_SIZE = 640
STRIDES = (8, 16, 32)
ANCHORS_PER_CELL = 2
NMS_IOU = 0.4
ALIGNED_SIZE = 112
ATTRIBUTE_SIZE = 96
GENDERS = ("female", "male")
ARCFACE_TEMPLATE = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]],
    dtype=np.float32,
)


def normalize(array, mean, std):
    array *= 1.0 / std
    array -= mean / std
    return array


def letterbox(rgb):
    """The picture scaled into the top-left of a black DET_SIZE square; returns (canvas, scale)."""
    height, width = rgb.shape[:2]
    if height > width:
        new_height, new_width = DET_SIZE, int(DET_SIZE * width / height)
    else:
        new_width, new_height = DET_SIZE, int(DET_SIZE * height / width)
    canvas = np.zeros((DET_SIZE, DET_SIZE, 3), dtype=np.uint8)
    canvas[:new_height, :new_width] = cv2.resize(rgb, (new_width, new_height))
    return canvas, new_height / height


@lru_cache(maxsize=len(STRIDES))
def anchor_centers(stride):
    cells = DET_SIZE // stride
    ys, xs = np.mgrid[:cells, :cells]
    centers = np.stack([xs, ys], axis=-1).astype(np.float32).reshape(-1, 2) * stride
    return np.repeat(centers, ANCHORS_PER_CELL, axis=0)


def decode(heads):
    """SCRFD outputs (scores, box distances, keypoint offsets per stride) to scores, xyxy boxes and 5 keypoints."""
    levels = len(STRIDES)
    scores, boxes, kps = [], [], []
    for level, stride in enumerate(STRIDES):
        centers = anchor_centers(stride)
        distance = heads[level + levels].reshape(-1, 4) * stride
        offsets = heads[level + 2 * levels].reshape(-1, 10) * stride
        scores.append(heads[level].reshape(-1))
        boxes.append(np.concatenate([centers - distance[:, :2], centers + distance[:, 2:]], axis=1))
        kps.append(np.tile(centers, 5) + offsets)
    return np.concatenate(scores), np.concatenate(boxes), np.concatenate(kps)


def nms(boxes, scores):
    xywh = np.column_stack([boxes[:, 0], boxes[:, 1], boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]])
    keep = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), 0.0, NMS_IOU)
    return np.asarray(keep, dtype=np.intp).reshape(-1)


def detect(session, rgb, min_score):
    """Faces in an RGB uint8 picture, best first: (boxes xyxy, scores, landmarks 5x2). Immich ML answers the boxes
    rounded; age and gender take them as they are."""
    canvas, scale = letterbox(rgb)
    blob = normalize(canvas.astype(np.float32), 127.5, 128).transpose(2, 0, 1)[None]
    heads = [np.asarray(h, dtype=np.float32) for h in session.run(blob)]
    scores, boxes, kps = decode(heads)
    chosen = scores >= min_score
    scores, boxes, kps = scores[chosen], boxes[chosen] / scale, kps[chosen] / scale
    keep = nms(boxes, scores)
    return boxes[keep], scores[keep], kps[keep].reshape(-1, 5, 2)


def similarity(src, dst):
    """The 2x3 similarity transform (rotation, uniform scale, shift) that best maps src points onto dst (Umeyama)."""
    src_mean, dst_mean = src.mean(0), dst.mean(0)
    src_c, dst_c = src - src_mean, dst - dst_mean
    u, s, vt = np.linalg.svd(dst_c.T @ src_c / len(src))
    reflect = np.diag([1.0, np.sign(np.linalg.det(u @ vt))])
    rotation = u @ reflect @ vt
    scale = np.trace(np.diag(s) @ reflect) / (src_c**2).sum() * len(src)
    shift = dst_mean - scale * rotation @ src_mean
    return np.hstack([scale * rotation, shift[:, None]], dtype=np.float32)


def align(rgb, landmarks):
    crops = np.empty((len(landmarks), ALIGNED_SIZE, ALIGNED_SIZE, 3), dtype=np.uint8)
    for crop, kps in zip(crops, landmarks, strict=True):
        cv2.warpAffine(rgb, similarity(kps, ARCFACE_TEMPLATE), (ALIGNED_SIZE, ALIGNED_SIZE), dst=crop)
    return crops


def attribute_crops(rgb, boxes):
    """Each face box's centre, scaled so 1.5x its longer side fills ATTRIBUTE_SIZE (insightface's Attribute.get)."""
    crops = np.empty((len(boxes), ATTRIBUTE_SIZE, ATTRIBUTE_SIZE, 3), dtype=np.uint8)
    for crop, (x1, y1, x2, y2) in zip(crops, boxes, strict=True):
        scale = ATTRIBUTE_SIZE / (max(x2 - x1, y2 - y1) * 1.5)
        shift_x = ATTRIBUTE_SIZE / 2 - (x1 + x2) / 2 * scale
        shift_y = ATTRIBUTE_SIZE / 2 - (y1 + y2) / 2 * scale
        matrix = np.array([[scale, 0, shift_x], [0, scale, shift_y]], dtype=np.float64)
        cv2.warpAffine(rgb, matrix, (ATTRIBUTE_SIZE, ATTRIBUTE_SIZE), dst=crop, borderValue=0.0)
    return crops


def attributes(session, rgb, boxes):
    """(age in years, "female" or "male") per face box, from insightface's genderage model."""
    blob = attribute_crops(rgb, boxes).transpose(0, 3, 1, 2).astype(np.float32)
    return [(int(np.round(age * 100)), GENDERS[int(np.argmax(gender))]) for *gender, age in session.run(blob)[0]]


def embed(session, rgb, landmarks):
    """One 512-d ArcFace vector (not normalised) per face."""
    crops = align(rgb, landmarks)
    blob = normalize(crops.transpose(0, 3, 1, 2).astype(np.float32, order="C"), 127.5, 127.5)
    return session.run(blob)[0]
