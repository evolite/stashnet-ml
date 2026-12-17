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

import numpy as np

from .providers import BATCH_SIZES, MIGRAPHX, padded_size, provider_config, providers_for, session_options

log = logging.getLogger("stashnet_ml")

FACE_MODEL = "buffalo_l"
CLIP_MODEL = "ViT-B-16-SigLIP-384__webli"
OCR_MODEL = "PP-OCRv5_mobile"
AGE_MODEL = "genderage"
CONTENT_MODELS = ("nudenet-320n", "nudenet-640m")
RAPIDOCR = "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5"
OCR_COPY = "https://github.com/evolite/stashnet-ml/releases/download/models-PP-OCRv5_mobile"
DETECTION = "detection/model.onnx"
RECOGNITION = "recognition/model.onnx"
ATTRIBUTES = "attributes/model.onnx"
HF = "https://huggingface.co"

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
    # Extras Immich ML doesn't have, downloaded on first use (or with --download).
    # genderage.onnx from insightface's buffalo_l.zip (v0.7), the same bytes as this Hugging Face copy
    AGE_MODEL: {
        "task": "facial-recognition",
        "optional": True,
        "files": {ATTRIBUTES: "4fde69b1c810857b88c64a335084f1c3fe8f01246c9a191b48c7bb756d6652fb"},
        "urls": {
            ATTRIBUTES: [
                f"{HF}/public-data/insightface/resolve/33c1063c49c785b7652d3fd529f86fa4f149392b/models/buffalo_l/genderage.onnx"
            ]
        },
    },
    # NudeNet v3.4's 320n.onnx and 640m.onnx; their GitHub release needs a login, these copies have the same bytes
    "nudenet-320n": {
        "task": "content",
        "optional": True,
        "size": 320,
        "files": {DETECTION: "c15d8273adad2d0a92f014cc69ab2d6c311a06777a55545f2c4eb46f51911f0f"},
        "urls": {
            DETECTION: [
                f"{HF}/deepghs/nudenet_onnx/resolve/44956a0587943016350c7815f9e0dec089d45cae/320n.onnx",
                f"{HF}/SimonJoz/nudenet/resolve/2b20805bd4ab2a9edbbb99fa862f68411c00286a/320n.onnx",
            ]
        },
    },
    "nudenet-640m": {
        "task": "content",
        "optional": True,
        "size": 640,
        "files": {DETECTION: "04fe3d77980780c1f8297dc6d7f942fd5b3abe6942a188f742a85241e4f634eb"},
        "urls": {
            DETECTION: [
                f"{HF}/SimonJoz/nudenet/resolve/2b20805bd4ab2a9edbbb99fa862f68411c00286a/640m.onnx",
                f"{HF}/Kalashnikov/NudeNet/resolve/9f7923d6c0c434c445d5d9df62a8dcecd44b7292/640m.onnx",
            ]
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

    def ensure_all(self, optional=False):
        """Every model's files; the optional ones only when asked."""
        for model, spec in MODELS.items():
            if optional or not spec.get("optional"):
                self.ensure(model)

    def downloaded(self, model):
        return len(self.missing(model)) < len(MODELS[model]["files"])

    def verify(self):
        """Files whose SHA-256 isn't the pinned one, as 'model/file' (missing files count too, except for optional
        models not downloaded)."""
        bad = []
        for model, spec in MODELS.items():
            if spec.get("optional") and not self.downloaded(model):
                continue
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


# DirectML: one call at a time across all sessions. Integrated GPUs' drivers crash (access violation) when two
# sessions run at once (stashnet#31).
DML_LOCK = threading.Lock()

# GPU providers that failed to start, so their warning shows once and not for every model
_FELL_BACK = set()


class Session:
    """One onnxruntime session. Calls run in parallel, except on DirectML, where all sessions share one lock. On
    MIGraphX, which compiles the model for each input shape, batched models (faces) run padded to BATCH_SIZES."""

    def __init__(self, path, providers, cache_dir=None, batched=False):
        import onnxruntime as ort

        config = provider_config(providers, cache_dir or path.parent / "migraphx")
        self._session = ort.InferenceSession(str(path), sess_options=session_options(providers), providers=config)
        self.input_name = self._session.get_inputs()[0].name
        self.metadata = self._session.get_modelmeta().custom_metadata_map
        self._lock = DML_LOCK if "DmlExecutionProvider" in providers else contextlib.nullcontext()
        self._pad = MIGRAPHX in providers and batched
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
            return self._run_batch(inputs)
        return self._run(inputs)

    def _run(self, inputs):
        with self._lock:
            try:
                return self._session.run(None, inputs)
            except UnicodeDecodeError as e:
                raise RuntimeError(f"onnxruntime failed: {system_message(e.object)}") from None

    def _run_batch(self, batch):
        if not self._pad:
            return self._run({self.input_name: batch})
        parts = []
        step = padded_size(len(batch))
        for start in range(0, len(batch), step):
            chunk = batch[start : start + step]
            n, size = len(chunk), padded_size(len(chunk))
            if n < size:
                chunk = np.concatenate([chunk, np.zeros((size - n, *chunk.shape[1:]), chunk.dtype)])
            outs = self._run({self.input_name: chunk})
            # only outputs with a batch axis lose the padding (face detection's have none: it runs one picture)
            parts.append([out[:n] if n < size and out.ndim and out.shape[0] == size else out for out in outs])
        if len(parts) == 1:
            return parts[0]
        # outputs with a batch axis are joined; any others are the same for every chunk
        return [np.concatenate(outs) if np.ndim(outs[0]) else outs[0] for outs in zip(*parts, strict=True)]


def system_message(raw):
    """An onnxruntime error message that Windows wrote in its own code page (e.g. German "ungültig" in cp1252), which
    onnxruntime then fails to read as UTF-8."""
    return raw.decode(locale.getencoding(), errors="replace").strip()


def warm_up_inputs():
    """(model, part): (input shape without the batch axis, dtype, takes batches) for the models a GPU runs."""
    inputs = {
        (FACE_MODEL, "detection"): ((3, 640, 640), np.float32, False),
        (FACE_MODEL, "recognition"): ((3, 112, 112), np.float32, True),
        (AGE_MODEL, "attributes"): ((3, 96, 96), np.float32, True),
        (CLIP_MODEL, "visual"): ((3, 384, 384), np.float32, False),
        (CLIP_MODEL, "textual"): ((64,), np.int32, False),
    }
    for model in CONTENT_MODELS:
        size = MODELS[model]["size"]
        inputs[(model, "detection")] = ((3, size, size), np.float32, False)
    return inputs


def release_memory():
    """Gives freed memory back to the system. glibc (Linux) keeps much of what an unloaded model used in its own heaps,
    about 3 GB for all GPU models on MIGraphX; other systems' allocators have no malloc_trim."""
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
        self._loading = {}
        self._lock = threading.Lock()
        if ttl > 0:
            threading.Thread(target=self._unload_loop, name="unload", daemon=True).start()

    def get(self, model, part):
        key = (model, part)
        with self._lock:
            loading = self._loading.setdefault(key, threading.Lock())
        with loading:  # one load per model part; others load meanwhile
            with self._lock:
                session = self._sessions.get(key)
            if session is None:
                session = self._load(key)
            with self._lock:
                self._sessions[key] = session
                self._used[key] = self._clock()
            return session

    def _load(self, key):
        model, part = key
        path = self.files.path(model, f"{part}/model.onnx")
        providers = providers_for(MODELS.get(model, {}).get("task"), self.providers)
        shape, dtype, batched = warm_up_inputs().get(key, (None, None, False))
        session = Session(path, providers, self.files.root / "migraphx" / model / part, batched)
        if MIGRAPHX in providers and shape:
            # MIGraphX compiles, or loads from its cache, on the first run at each shape. Done here, before any request
            # has the session: first runs side by side on a new session gave one request too few face vectors.
            for size in BATCH_SIZES if batched else (1,):
                session.run(np.zeros((size, *shape), dtype=dtype))
        return session

    def warm_up(self):
        """Loads each GPU model, so MIGraphX compiles them (minutes each, the first time; then from its cache) before a
        request has to wait. Optional models only once downloaded."""
        for model, part in warm_up_inputs():
            if providers_for(MODELS[model]["task"], self.providers)[0] == "CPUExecutionProvider":
                continue
            if MODELS[model].get("optional") and not self.files.downloaded(model):
                continue
            start = time.monotonic()
            self.get(model, part)
            log.info("Ready on the GPU: %s/%s (%.0f s)", model, part, time.monotonic() - start)

    def unload_idle(self):
        """Drops the sessions unused for `ttl` seconds; a call still running keeps its session until it ends."""
        now = self._clock()
        with self._lock:
            idle = [key for key, used in self._used.items() if now - used >= self.ttl]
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
