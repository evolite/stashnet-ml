"""Smoke test for a running server: /ping, faces, picture and text vectors of the right size, and OCR.

python tools/smoke.py http://127.0.0.1:3003
"""

import io
import json
import sys
import time
import urllib.request
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from parity import CLIP_MODEL, FACE_MODEL, OCR_ENTRIES, predict  # noqa: E402


def main():
    url = sys.argv[1].rstrip("/")
    for _ in range(120):
        try:
            with urllib.request.urlopen(f"{url}/ping", timeout=5) as resp:
                if resp.read() == b"pong":
                    break
        except OSError:
            time.sleep(1)
    else:
        sys.exit("no pong")
    out = io.BytesIO()
    Image.radial_gradient("L").convert("RGB").resize((640, 480)).save(out, "JPEG")
    picture = out.getvalue()
    faces = predict(
        url,
        {
            "facial-recognition": {
                "detection": {"modelName": FACE_MODEL, "options": {"minScore": 0.5}},
                "recognition": {"modelName": FACE_MODEL},
            }
        },
        image=picture,
    )
    assert isinstance(faces["facial-recognition"], list) and faces["imageWidth"] == 640, faces
    image = json.loads(predict(url, {"clip": {"visual": {"modelName": CLIP_MODEL}}}, image=picture)["clip"])
    text = json.loads(predict(url, {"clip": {"textual": {"modelName": CLIP_MODEL}}}, text="a red dress")["clip"])
    assert len(image) == 768 and len(text) == 768
    lines = predict(url, OCR_ENTRIES, image=picture)["ocr"]
    assert lines["text"] == [] and lines["box"] == [], lines
    print("smoke ok")


if __name__ == "__main__":
    main()
