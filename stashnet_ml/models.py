"""Model files: downloaded once from Hugging Face (the same files Immich ML uses), loaded on first use."""

import logging
import os
import sys
import threading
import urllib.request
from pathlib import Path

from .providers import session_options

log = logging.getLogger("stashnet_ml")

FACE_MODEL = "buffalo_l"
CLIP_MODEL = "ViT-B-16-SigLIP-384__webli"

MODELS = {
    FACE_MODEL: {
        "task": "facial-recognition",
        "revision": "d09715916a0778919a770c343533641e250b8699",
        "files": ["detection/model.onnx", "recognition/model.onnx"],
    },
    CLIP_MODEL: {
        "task": "clip",
        "revision": "77dda0dfc7afd494b918ec174cddca24854a73d1",
        "files": [
            "config.json",
            "visual/preprocess_cfg.json",
            "visual/model.onnx",
            "textual/tokenizer.json",
            "textual/tokenizer_config.json",
            "textual/model.onnx",
        ],
    },
}


def default_models_dir():
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return base / "stashnet-ml" / "models"


class ModelFiles:
    """Where each model's files are. An Immich ML cache folder works too (<dir>/<task>/<model>/...)."""

    def __init__(self, root):
        self.root = Path(root)
        self._lock = threading.Lock()

    def folder(self, model):
        immich = self.root / MODELS[model]["task"] / model
        return immich if immich.is_dir() and not (self.root / model).is_dir() else self.root / model

    def missing(self, model):
        folder = self.folder(model)
        return [f for f in MODELS[model]["files"] if not (folder / f).is_file()]

    def path(self, model, file):
        self.ensure(model)
        return self.folder(model) / file

    def ensure(self, model):
        with self._lock:
            for file in self.missing(model):
                self._download(model, file)

    def ensure_all(self):
        for model in MODELS:
            self.ensure(model)

    def _download(self, model, file):
        url = f"https://huggingface.co/immich-app/{model}/resolve/{MODELS[model]['revision']}/{file}"
        target = self.root / model / file
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(target.name + ".part")
        log.info("Downloading %s/%s", model, file)
        with urllib.request.urlopen(url, timeout=60) as resp, open(part, "wb") as out:
            total = int(resp.headers.get("Content-Length") or 0)
            done, shown = 0, 0
            while chunk := resp.read(1 << 20):
                out.write(chunk)
                done += len(chunk)
                if total and done * 10 // total > shown:
                    shown = done * 10 // total
                    log.info("  %s/%s: %d%% of %d MB", model, file, shown * 10, total >> 20)
        part.replace(target)


class Session:
    """One onnxruntime session; runs one call at a time (DirectML sessions can't run concurrently)."""

    def __init__(self, path, providers):
        import onnxruntime as ort

        self._session = ort.InferenceSession(str(path), sess_options=session_options(providers), providers=providers)
        self.input_name = self._session.get_inputs()[0].name
        self._lock = threading.Lock()
        log.info("Loaded %s on %s", path.relative_to(path.parents[2]), self._session.get_providers()[0])

    def run(self, inputs):
        if not isinstance(inputs, dict):
            inputs = {self.input_name: inputs}
        with self._lock:
            return self._session.run(None, inputs)


class Sessions:
    """Loads each model part on first use."""

    def __init__(self, files, providers):
        self.files = files
        self.providers = providers
        self._sessions = {}
        self._lock = threading.Lock()

    def get(self, model, part):
        key = (model, part)
        with self._lock:
            if key not in self._sessions:
                self._sessions[key] = Session(self.files.path(model, f"{part}/model.onnx"), self.providers)
            return self._sessions[key]
