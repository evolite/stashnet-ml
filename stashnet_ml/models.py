"""Model files: downloaded once from Hugging Face (the same files Immich ML uses), loaded on first use."""

import contextlib
import ctypes
import gc
import hashlib
import locale
import logging
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path

from .providers import session_options

log = logging.getLogger("stashnet_ml")

FACE_MODEL = "buffalo_l"
CLIP_MODEL = "ViT-B-16-SigLIP-384__webli"
OCR_MODEL = "PP-OCRv5_mobile"
RAPIDOCR = "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5"
OCR_COPY = "https://github.com/evolite/stashnet-ml/releases/download/models-PP-OCRv5_mobile"
DETECTION = "detection/model.onnx"
RECOGNITION = "recognition/model.onnx"

MODELS = {
    FACE_MODEL: {
        "task": "facial-recognition",
        "revision": "d09715916a0778919a770c343533641e250b8699",
        "files": {
            DETECTION: "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91",
            RECOGNITION: "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43",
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
    # RapidOCR's ONNX exports, the files Immich ML downloads by default; a copy on our release if ModelScope fails
    OCR_MODEL: {
        "task": "ocr",
        "files": {
            DETECTION: "4d97c44a20d30a81aad087d6a396b08f786c4635742afc391f6621f5c6ae78ae",
            RECOGNITION: "5825fc7ebf84ae7a412be049820b4d86d77620f204a041697b0494669b1742c5",
        },
        "urls": {
            DETECTION: [
                f"{RAPIDOCR}/det/ch_PP-OCRv5_det_mobile.onnx",
                f"{OCR_COPY}/ch_PP-OCRv5_det_mobile.onnx",
            ],
            RECOGNITION: [
                f"{RAPIDOCR}/rec/ch_PP-OCRv5_rec_mobile.onnx",
                f"{OCR_COPY}/ch_PP-OCRv5_rec_mobile.onnx",
            ],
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
        spec = MODELS[model]
        urls = spec.get("urls", {}).get(file) or [
            f"https://huggingface.co/immich-app/{model}/resolve/{spec['revision']}/{file}"
        ]
        target = self.root / model / file
        target.parent.mkdir(parents=True, exist_ok=True)
        for n, url in enumerate(urls, 1):
            try:
                self._fetch(url, target, f"{model}/{file}", spec["files"][file])
                return
            except (OSError, ChecksumError) as e:
                if n == len(urls):
                    raise
                log.warning("Couldn't download %s/%s from %s (%s); trying the next copy", model, file, url, e)

    @staticmethod
    def _fetch(url, target, name, expected):
        part = target.with_name(target.name + ".part")
        log.info("Downloading %s", name)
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
                    log.info("  %s: %d%% of %d MB", name, shown * 10, total >> 20)
        if digest.hexdigest() != expected:
            part.unlink()
            raise ChecksumError(f"{name} doesn't match its pinned SHA-256; not using it")
        part.replace(target)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


# DirectML: one thing at a time across all sessions: a call, loading a model or unloading one. Integrated GPUs'
# drivers crash (access violation) when two sessions work at once (stashnet#31).
DML_LOCK = threading.Lock()

# GPU providers that failed to start, so their warning shows once and not for every model
_FELL_BACK = set()


class Session:
    """One onnxruntime session. Calls run in parallel, except on DirectML, where all sessions share one lock."""

    def __init__(self, path, providers):
        import onnxruntime as ort

        dml = "DmlExecutionProvider" in providers
        self._lock = DML_LOCK if dml else contextlib.nullcontext()
        options = session_options(providers)
        with self._lock:  # loading puts the model on the GPU
            self._session = ort.InferenceSession(str(path), sess_options=options, providers=providers)
        self.input_name = self._session.get_inputs()[0].name
        self.metadata = self._session.get_modelmeta().custom_metadata_map
        # buffalo_l recognition declares an output for one face, and DirectML fails on more in one call
        self.one_at_a_time = dml
        loaded = self._session.get_providers()[0]
        log.info("Loaded %s on %s", path.relative_to(path.parents[2]), loaded)
        if loaded != providers[0] and providers[0] not in _FELL_BACK:
            # onnxruntime falls back to the CPU without raising when a GPU provider can't start (no usable GPU, old
            # driver); the user would only notice that it's slow
            _FELL_BACK.add(providers[0])
            log.warning(
                "%s couldn't start, so the models run on the CPU, which is much slower. Updating the graphics driver "
                "may help. --device cpu runs on the CPU without this warning.",
                providers[0],
            )

    def run(self, inputs):
        if not isinstance(inputs, dict):
            inputs = {self.input_name: inputs}
        with self._lock:
            try:
                return self._session.run(None, inputs)
            except UnicodeDecodeError as e:
                raise RuntimeError(f"onnxruntime failed: {system_message(e.object)}") from None


def system_message(raw):
    """An onnxruntime error message that Windows wrote in its own code page (e.g. German "ungültig" in cp1252), which
    onnxruntime then fails to read as UTF-8."""
    return raw.decode(locale.getencoding(), errors="replace").strip()


def release_memory():
    """Gives freed memory back to the system. glibc (Linux) keeps much of what an unloaded model used in its own heaps;
    other systems' allocators have no malloc_trim."""
    gc.collect()
    if sys.platform == "linux":
        with contextlib.suppress(AttributeError, OSError):  # musl has none
            ctypes.CDLL(None).malloc_trim(0)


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
                self._sessions[key] = Session(self.files.path(model, f"{part}/model.onnx"), self.providers)
            self._used[key] = self._clock()
            return self._sessions[key]

    def unload_idle(self):
        """Drops the sessions unused for `ttl` seconds; a call still running keeps its session until it ends."""
        now = self._clock()
        with self._lock:
            idle = [key for key, used in self._used.items() if now - used >= self.ttl]
            dml = "DmlExecutionProvider" in self.providers
            with DML_LOCK if dml else contextlib.nullcontext():  # dropping a session frees it on the GPU
                for key in idle:
                    del self._sessions[key], self._used[key]
        if idle:
            release_memory()
            log.info("Unloaded %s after %d idle seconds", ", ".join("/".join(k) for k in idle), self.ttl)
        return idle

    def _unload_loop(self):
        while True:
            time.sleep(max(1, min(60, self.ttl / 4)))
            self.unload_idle()
