"""The three things StashNet asks for: faces with embeddings, a picture vector and a text vector."""

import threading

import numpy as np

from . import faces
from .clip import Textual, Visual
from .models import CLIP_MODEL, FACE_MODEL


class Engine:
    def __init__(self, sessions):
        self.sessions = sessions
        self.files = sessions.files
        self._lock = threading.Lock()
        self._visual = None
        self._textual = None

    def faces(self, image, min_score):
        rgb = np.asarray(image, dtype=np.uint8)
        boxes, scores, landmarks = faces.detect(self.sessions.get(FACE_MODEL, "detection"), rgb, min_score)
        if not len(boxes):
            return []
        embeddings = faces.embed(self.sessions.get(FACE_MODEL, "recognition"), rgb, landmarks)
        return list(zip(boxes, scores, embeddings, strict=True))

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
