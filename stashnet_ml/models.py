"""Model files: downloaded once from Hugging Face (the same files Immich ML uses), loaded on first use."""

import contextlib
import gc
import hashlib
import logging
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

from .providers import MIGRAPHX, padded_size, provider_config, session_options

log = logging.getLogger("stashnet_ml")

FACE_MODEL = "buffalo_l"
CLIP_MODEL = "ViT-B-16-SigLIP-384__webli"

MODELS = {
    FACE_MODEL: {
        "task": "facial-recognition",
        "revision": "d09715916a0778919a770c343533641e250b8699",
        "files": {
            "detection/model.onnx": "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91",
            "recognition/model.onnx": "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43",
        },
    },
    CLIP_MODEL: {
        "task": "clip",
        "revision": "77dda0dfc7afd494b918ec174cddca24854a73d1",
        "files": {
            "config.json": "0285a9e0d61be4d829c08c95a4f83dbe387d410eb163af028333baeab23093a1",
            "visual/preprocess_cfg.json": "0360b111c638e1f8ec609ac94cbf91a4f7814db5ed7ded2a66a5b32f05d97bd2",
            "visual/model.onnx": "c2a7778f7529bbf8812d74627b7a2b280e95c4537cbe6c039152a6788d0ddc63",
            "textual/tokenizer.json": "ec6fe74c37f2a65be3857ef5e8fbca7662ebb15fcfa569a845a59958db969f76",
            "textual/tokenizer_config.json": "0c58fcd8b4706112d9fa3c330ba4c29597d71bfc228612ba36de48e39820acda",
            "textual/model.onnx": "717583e5ad624da502b0aa7948e2f4961d01586b4c3c5626ced0849c1482266e",
        },
    },
}


class ChecksumError(RuntimeError):
    pass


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

    def verify(self):
        """Files whose SHA-256 isn't the pinned one, as 'model/file' (missing files count too)."""
        bad = []
        for model, spec in MODELS.items():
            for file, expected in spec["files"].items():
                path = self.folder(model) / file
                if not path.is_file() or sha256_file(path) != expected:
                    bad.append(f"{model}/{file}")
        return bad

    def _download(self, model, file):
        url = f"https://huggingface.co/immich-app/{model}/resolve/{MODELS[model]['revision']}/{file}"
        target = self.root / model / file
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(target.name + ".part")
        log.info("Downloading %s/%s", model, file)
        digest = hashlib.sha256()
        with urllib.request.urlopen(url, timeout=60) as resp, open(part, "wb") as out:
            total = int(resp.headers.get("Content-Length") or 0)
            done, shown = 0, 0
            while chunk := resp.read(1 << 20):
                out.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                if total and done * 10 // total > shown:
                    shown = done * 10 // total
                    log.info("  %s/%s: %d%% of %d MB", model, file, shown * 10, total >> 20)
        if digest.hexdigest() != MODELS[model]["files"][file]:
            part.unlink()
            raise ChecksumError(f"{model}/{file} doesn't match its pinned SHA-256; not using it")
        part.replace(target)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


class Session:
    """One onnxruntime session. Calls run in parallel, except on DirectML, whose sessions take one call at a time."""

    def __init__(self, path, providers, cache_dir=None):
        import onnxruntime as ort

        config = provider_config(providers, cache_dir or path.parent / "migraphx")
        self._session = ort.InferenceSession(str(path), sess_options=session_options(providers), providers=config)
        self.input_name = self._session.get_inputs()[0].name
        self._lock = threading.Lock() if "DmlExecutionProvider" in providers else contextlib.nullcontext()
        self._pad = MIGRAPHX in providers
        log.info("Loaded %s on %s", path.relative_to(path.parents[2]), self._session.get_providers()[0])

    def run(self, inputs):
        if not isinstance(inputs, dict):
            return self._run_batch(inputs)
        with self._lock:
            return self._session.run(None, inputs)

    def _run_batch(self, batch):
        if not self._pad:
            with self._lock:
                return self._session.run(None, {self.input_name: batch})
        parts = []
        step = padded_size(len(batch))
        for start in range(0, len(batch), step):
            chunk = batch[start : start + step]
            n, size = len(chunk), padded_size(len(chunk))
            if n < size:
                chunk = np.concatenate([chunk, np.zeros((size - n, *chunk.shape[1:]), chunk.dtype)])
            with self._lock:
                outs = self._session.run(None, {self.input_name: chunk})
            # only outputs with a batch axis lose the padding (face detection's have none: it runs one picture)
            parts.append([out[:n] if n < size and out.ndim and out.shape[0] == size else out for out in outs])
        if len(parts) == 1:
            return parts[0]
        return [np.concatenate(outs) for outs in zip(*parts, strict=True)]


class Sessions:
    """Loads each model part on first use, and unloads it after `ttl` seconds without a call (0: never), as Immich ML's
    MACHINE_LEARNING_MODEL_TTL does."""

    def __init__(self, files, providers, ttl=0, clock=time.monotonic):
        self.files = files
        self.providers = providers
        self.ttl = ttl
        self._clock = clock
        self._sessions = {}
        self._used = {}
        self._lock = threading.Lock()
        if ttl > 0:
            threading.Thread(target=self._unload_loop, name="unload", daemon=True).start()

    def get(self, model, part):
        key = (model, part)
        with self._lock:
            if key not in self._sessions:
                path = self.files.path(model, f"{part}/model.onnx")
                self._sessions[key] = Session(path, self.providers, self.files.root / "migraphx" / model / part)
            self._used[key] = self._clock()
            return self._sessions[key]

    def unload_idle(self):
        """Drops the sessions unused for `ttl` seconds; a call still running keeps its session until it ends."""
        now = self._clock()
        with self._lock:
            idle = [key for key, used in self._used.items() if now - used >= self.ttl]
            for key in idle:
                del self._sessions[key], self._used[key]
        if idle:
            gc.collect()
            log.info("Unloaded %s after %d idle seconds", ", ".join("/".join(k) for k in idle), self.ttl)
        return idle

    def _unload_loop(self):
        while True:
            time.sleep(max(1, min(60, self.ttl / 4)))
            self.unload_idle()
