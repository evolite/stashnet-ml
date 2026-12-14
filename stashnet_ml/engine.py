"""What StashNet asks for: faces with embeddings, picture and text vectors, and the text in a picture. Plus extras
Immich ML doesn't have: age and gender per face, and content labels."""

import threading

import numpy as np

from . import content, faces, ocr
from .clip import Textual, Visual
from .models import AGE_MODEL, CLIP_MODEL, FACE_MODEL, MODELS, OCR_MODEL


class Engine:
    def __init__(self, sessions):
        self.sessions = sessions
        self.files = sessions.files
        self._lock = threading.Lock()
        self._visual = None
        self._textual = None
        self._decoder = None

    def faces(self, image, min_score, attributes=False):
        """(box rounded, score, embedding) per face, best first; with attributes, also (age, gender)."""
        rgb = np.asarray(image, dtype=np.uint8)
        boxes, scores, landmarks = faces.detect(self.sessions.get(FACE_MODEL, "detection"), rgb, min_score)
        if not len(boxes):
            return []
        embeddings = faces.embed(self.sessions.get(FACE_MODEL, "recognition"), rgb, landmarks)
        found = list(zip(boxes.round(), scores, embeddings, strict=True))
        if attributes:
            extra = faces.attributes(self.sessions.get(AGE_MODEL, "attributes"), rgb, boxes)
            found = [face + attrs for face, attrs in zip(found, extra, strict=True)]
        return found

    def content(self, image, model, min_score):
        """Labelled boxes: (label, score, (x1, y1, x2, y2)), best first."""
        rgb = np.asarray(image, dtype=np.uint8)
        return content.detect(self.sessions.get(model, "detection"), rgb, MODELS[model]["size"], min_score)

    def image_vector(self, image):
        with self._lock:
            if self._visual is None:
                self._visual = Visual(self.files.path(CLIP_MODEL, "visual/preprocess_cfg.json"))
        return self.sessions.get(CLIP_MODEL, "visual").run(self._visual.blob(image))[0][0]

    def text_vector(self, text):
        with self._lock:
            if self._textual is None:
                self._textual = Textual(
                    self.files.path(CLIP_MODEL, "config.json"),
                    self.files.path(CLIP_MODEL, "textual/tokenizer.json"),
                    self.files.path(CLIP_MODEL, "textual/tokenizer_config.json"),
                )
        return self.sessions.get(CLIP_MODEL, "textual").run(self._textual.tokens(text))[0][0]

    def text_lines(self, image, max_resolution, box_min_score, text_min_score):
        """Lines of text in reading order: (text, box as 4x2 fractions of width and height, box score, text score)."""
        boxes, box_scores = ocr.detect(self.sessions.get(OCR_MODEL, "detection"), image, max_resolution, box_min_score)
        if not len(boxes):
            return []
        session = self.sessions.get(OCR_MODEL, "recognition")
        with self._lock:
            if self._decoder is None:
                self._decoder = ocr.CtcDecoder(session.metadata["character"].splitlines())
        texts, text_scores = ocr.recognize(session, self._decoder, image, boxes)
        boxes = boxes / np.array([image.width, image.height], dtype=np.float32)
        return [line for line in zip(texts, boxes, box_scores, text_scores, strict=True) if line[3] > text_min_score]
