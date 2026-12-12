"""The part of the Immich ML HTTP API that StashNet uses: GET /ping and POST /predict."""

import io
import json
import logging
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from PIL import Image

from . import __version__
from .models import CLIP_MODEL, FACE_MODEL

log = logging.getLogger("stashnet_ml")

DEFAULT_MIN_SCORE = 0.7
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


def wanted_model(entry, name):
    if not isinstance(entry, dict) or entry.get("modelName") != name:
        got = entry.get("modelName") if isinstance(entry, dict) else entry
        raise HTTPError(422, f"stashnet-ml only runs {name}, not {got!r}")


def read_entries(fields):
    try:
        entries = json.loads(fields["entries"])
    except (KeyError, ValueError) as e:
        raise HTTPError(422, "entries must be a JSON object") from e
    if not isinstance(entries, dict) or not entries:
        raise HTTPError(422, "entries must be a JSON object")
    unknown = set(entries) - {"facial-recognition", "clip"}
    if unknown:
        raise HTTPError(422, f"unsupported task {min(unknown)!r}")
    return entries


def face_task(engine, task, image):
    if not isinstance(task, dict) or set(task) != {"detection", "recognition"}:
        raise HTTPError(422, "facial-recognition needs detection and recognition")
    wanted_model(task["detection"], FACE_MODEL)
    wanted_model(task["recognition"], FACE_MODEL)
    if image is None:
        raise HTTPError(400, "facial-recognition needs an image")
    min_score = float((task["detection"].get("options") or {}).get("minScore", DEFAULT_MIN_SCORE))
    return [
        {
            "boundingBox": {"x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2)},
            "embedding": vector_json(embedding),
            "score": float(score),
        }
        for (x1, y1, x2, y2), score, embedding in engine.faces(image, min_score)
    ]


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
    if image is not None:
        response["imageHeight"], response["imageWidth"] = image.height, image.width
    return response


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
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
            self.send(200, predict(self.server.engine, parse_multipart(body, self.headers.get("Content-Type"))))
        except HTTPError as e:
            self.send(e.status, {"detail": e.detail})
        except Exception as e:
            log.exception("predict failed")
            self.send(500, {"detail": str(e)})

    def log_message(self, format, *args):
        log.debug("%s %s", self.address_string(), format % args)


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, engine):
        super().__init__(address, Handler)
        self.engine = engine
