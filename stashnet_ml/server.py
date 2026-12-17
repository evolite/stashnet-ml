"""The part of the Immich ML HTTP API that StashNet uses: GET /ping and POST /predict. Plus extras Immich ML doesn't
have: age and gender per face (`attributes`) and content labels (`content`)."""

import io
import json
import logging
import math
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from PIL import Image

from . import __version__
from .models import AGE_MODEL, CLIP_MODEL, CONTENT_MODELS, FACE_MODEL, OCR_MODEL

log = logging.getLogger("stashnet_ml")

DEFAULT_MIN_SCORE = 0.7
OCR_MAX_RESOLUTION = 736
OCR_BOX_MIN_SCORE = 0.5
OCR_TEXT_MIN_SCORE = 0.9
CONTENT_MIN_SCORE = 0.25
MAX_BODY = 64 << 20


class HTTPError(Exception):
    def __init__(self, status, detail):
        super().__init__(detail)
        self.status = status
        self.detail = detail


def parse_multipart(body, content_type):
    """Form fields of a multipart/form-data body, as bytes by field name."""
    match = re.search(r'boundary="?([^";]+)"?', content_type or "")
    if not match:
        raise HTTPError(400, "expected multipart/form-data")
    fields = {}
    for part in body.split(b"--" + match.group(1).encode())[1:-1]:
        head, _, data = part.partition(b"\r\n\r\n")
        name = re.search(rb'name="([^"]*)"', head)
        if name:
            fields[name.group(1).decode()] = data[:-2] if data.endswith(b"\r\n") else data
    return fields


def decode_image(data):
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except OSError as e:
        raise HTTPError(400, f"can't read the picture: {e}") from e
    if image.width == 0 or image.height == 0:
        raise HTTPError(400, "Image has zero width or height")
    return image if image.mode == "RGB" else image.convert("RGB")


def vector_json(vector):
    return json.dumps(vector.tolist())


def wanted_model(entry, *names):
    """The entry's modelName, when it is one of names."""
    if not isinstance(entry, dict) or entry.get("modelName") not in names:
        got = entry.get("modelName") if isinstance(entry, dict) else entry
        raise HTTPError(422, f"stashnet-ml only runs {' or '.join(names)}, not {got!r}")
    return entry["modelName"]


def read_entries(fields):
    try:
        entries = json.loads(fields["entries"])
    except (KeyError, ValueError) as e:
        raise HTTPError(422, "entries must be a JSON object") from e
    if not isinstance(entries, dict) or not entries:
        raise HTTPError(422, "entries must be a JSON object")
    unknown = set(entries) - {"facial-recognition", "clip", "ocr", "content"}
    if unknown:
        raise HTTPError(422, f"unsupported task {min(unknown)!r}")
    return entries


FACE_PARTS = {"detection", "recognition"}


def bounding_box(box):
    x1, y1, x2, y2 = box
    return {"x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2)}


def face_task(engine, task, image):
    if not isinstance(task, dict) or not FACE_PARTS <= set(task) <= FACE_PARTS | {"attributes"}:
        raise HTTPError(422, "facial-recognition needs detection and recognition (attributes is optional)")
    wanted_model(task["detection"], FACE_MODEL)
    wanted_model(task["recognition"], FACE_MODEL)
    if "attributes" in task:
        wanted_model(task["attributes"], AGE_MODEL)
    if image is None:
        raise HTTPError(400, "facial-recognition needs an image")
    min_score = float((task["detection"].get("options") or {}).get("minScore", DEFAULT_MIN_SCORE))
    answer = []
    for box, score, embedding, *attributes in engine.faces(image, min_score, "attributes" in task):
        face = {"boundingBox": bounding_box(box), "embedding": vector_json(embedding), "score": float(score)}
        if attributes:
            face["age"], face["gender"] = attributes
        answer.append(face)
    return answer


def clip_task(engine, task, image, text):
    if not isinstance(task, dict) or len(task) != 1 or next(iter(task)) not in ("visual", "textual"):
        raise HTTPError(422, "clip needs one of visual or textual")
    kind, entry = next(iter(task.items()))
    wanted_model(entry, CLIP_MODEL)
    if kind == "visual":
        if image is None:
            raise HTTPError(400, "clip visual needs an image")
        return vector_json(engine.image_vector(image))
    if text is None:
        raise HTTPError(400, "clip textual needs a text")
    return vector_json(engine.text_vector(text))


def option(entry, name, default, kind):
    value = (entry.get("options") or {}).get(name, default)
    try:
        value = kind(value)
    except (TypeError, ValueError) as e:
        raise HTTPError(422, f"{name} must be a number") from e
    if not math.isfinite(value) or value < 0:
        raise HTTPError(422, f"{name} must be a number 0 or above")
    return value


def ocr_task(engine, task, image):
    if not isinstance(task, dict) or set(task) != {"detection", "recognition"}:
        raise HTTPError(422, "ocr needs detection and recognition")
    wanted_model(task["detection"], OCR_MODEL)
    wanted_model(task["recognition"], OCR_MODEL)
    if image is None:
        raise HTTPError(400, "ocr needs an image")
    max_resolution = option(task["detection"], "maxResolution", OCR_MAX_RESOLUTION, int)
    if max_resolution < 32:
        raise HTTPError(422, "maxResolution must be 32 or above")
    lines = engine.text_lines(
        image,
        max_resolution,
        option(task["detection"], "minScore", OCR_BOX_MIN_SCORE, float),
        option(task["recognition"], "minScore", OCR_TEXT_MIN_SCORE, float),
    )
    return {
        "text": [text for text, *_ in lines],
        "box": [float(v) for _, box, *_ in lines for v in box.reshape(-1)],
        "boxScore": [float(score) for _, _, score, _ in lines],
        "textScore": [float(score) for *_, score in lines],
    }


def content_task(engine, task, image):
    model = wanted_model(task, *CONTENT_MODELS)
    if image is None:
        raise HTTPError(400, "content needs an image")
    min_score = option(task, "minScore", CONTENT_MIN_SCORE, float)
    return [
        {"label": label, "score": float(score), "boundingBox": bounding_box(box)}
        for label, score, box in engine.content(image, model, min_score)
    ]


def predict(engine, fields):
    entries = read_entries(fields)
    image = decode_image(fields["image"]) if "image" in fields else None
    text = fields["text"].decode("utf-8") if "text" in fields else None
    if image is None and text is None:
        raise HTTPError(400, "Either image or text must be provided")
    response = {}
    if "facial-recognition" in entries:
        response["facial-recognition"] = face_task(engine, entries["facial-recognition"], image)
    if "clip" in entries:
        response["clip"] = clip_task(engine, entries["clip"], image, text)
    if "ocr" in entries:
        response["ocr"] = ocr_task(engine, entries["ocr"], image)
    if "content" in entries:
        response["content"] = content_task(engine, entries["content"], image)
    if image is not None:
        response["imageHeight"], response["imageWidth"] = image.height, image.width
    return response


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    # headers and body go out in two writes; with Nagle on, a kept-alive connection waits for the client's delayed
    # ACK (40 ms on Linux) before the body
    disable_nagle_algorithm = True
    server_version = f"stashnet-ml/{__version__}"

    def send(self, status, body, content_type="application/json"):
        data = body.encode() if isinstance(body, str) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/ping":
            self.send(200, "pong", "text/plain; charset=utf-8")
        elif self.path == "/":
            self.send(200, {"message": "stashnet-ml", "version": __version__})
        else:
            self.send(404, {"detail": "Not Found"})

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if not 0 <= length <= MAX_BODY:
            self.close_connection = True
            self.send(413 if length > MAX_BODY else 400, {"detail": f"body must be 0 to {MAX_BODY >> 20} MB"})
            return
        body = self.rfile.read(length)
        if self.path != "/predict":
            self.send(404, {"detail": "Not Found"})
            return
        try:
            start = time.perf_counter()
            response = predict(self.server.engine, parse_multipart(body, self.headers.get("Content-Type")))
            log.debug(
                "predict %s, %sx%s, %d faces, %.0f ms",
                "+".join(k for k in response if not k.startswith("image")),
                response.get("imageWidth"),
                response.get("imageHeight"),
                len(response.get("facial-recognition") or []),
                (time.perf_counter() - start) * 1000,
            )
        except HTTPError as e:
            self.send(e.status, {"detail": e.detail})
            return
        except Exception as e:
            log.exception("predict failed")
            self.send(500, {"detail": str(e)})
            return
        self.send(200, response)

    def handle_one_request(self):
        try:
            super().handle_one_request()
        except ConnectionError:  # the client hung up before the answer was sent, e.g. a cancelled task
            log.info("%s closed the connection before the answer was sent", self.address_string())
            self.close_connection = True

    def log_message(self, format, *args):
        log.debug("%s %s", self.address_string(), format % args)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    # connections waiting to be accepted; with Python's default of 5, a busy server drops some of 16 or more at once
    request_queue_size = 128

    def __init__(self, address, engine):
        super().__init__(address, Handler)
        self.engine = engine
