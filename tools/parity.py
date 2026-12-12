"""Compare two Immich-ML-API servers on the same pictures and texts: faces, face vectors and CLIP vectors, and with
--ocr the text read in each picture.

    uv run python tools/parity.py http://localhost:3003 http://localhost:3013 PICTURES... [--sample N] [--ocr]

PICTURES are files or folders (searched recursively). Prints per-check worst cases and a summary.
"""

import argparse
import json
import random
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import numpy as np

FACE_MODEL = "buffalo_l"
CLIP_MODEL = "ViT-B-16-SigLIP-384__webli"
OCR_MODEL = "PP-OCRv5_mobile"
OCR_ENTRIES = {
    "ocr": {
        "detection": {"modelName": OCR_MODEL, "options": {"maxResolution": 736, "minScore": 0.5}},
        "recognition": {"modelName": OCR_MODEL, "options": {"minScore": 0.9}},
    }
}
TEXTS = [
    "a woman in a red dress",
    "two people on a beach at sunset",
    "close-up of a face, smiling",
    "black and white photo",
    "Outdoor pool, summer!",
    "office desk with a laptop",
    "lingerie",
    "a cat",
]


def predict(url, entries, image=None, text=None):
    boundary = uuid.uuid4().hex
    part = f"--{boundary}\r\nContent-Disposition: form-data; name="
    body = f'{part}"entries"\r\n\r\n{json.dumps(entries)}\r\n'.encode()
    if image is not None:
        body += (
            f'{part}"image"; filename="frame.jpg"\r\nContent-Type: application/octet-stream\r\n\r\n'.encode()
            + image
            + b"\r\n"
        )
    if text is not None:
        body += f'{part}"text"\r\n\r\n'.encode() + text.encode() + b"\r\n"
    body += f"--{boundary}--\r\n".encode()
    req = urllib.request.Request(
        f"{url}/predict", data=body, headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.load(resp)


def vector(value):
    v = np.asarray(json.loads(value) if isinstance(value, str) else value, np.float32)
    return v / np.linalg.norm(v)


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 1.0


def faces_of(response):
    return [
        ([f["boundingBox"][k] for k in ("x1", "y1", "x2", "y2")], vector(f["embedding"]), f["score"])
        for f in response.get("facial-recognition") or []
    ]


def lines_of(response):
    """(text, 4x2 corners in pixels, box score, text score) per line of an OCR answer."""
    ocr = response["ocr"]
    corners = np.asarray(ocr["box"], np.float64).reshape(-1, 4, 2) * [response["imageWidth"], response["imageHeight"]]
    return list(zip(ocr["text"], corners, ocr["boxScore"], ocr["textScore"], strict=True))


def bounds(corners):
    return [*corners.min(0), *corners.max(0)]


def pictures(paths):
    files = []
    for p in map(Path, paths):
        files += [f for f in p.rglob("*") if f.is_file()] if p.is_dir() else [p]
    return files


def stats(name, values):
    if not values:
        print(f"{name:24} no values")
        return
    a = np.array(values)
    print(
        f"{name:24} n={len(a):5}  min={a.min():.6f}  p1={np.percentile(a, 1):.6f}  "
        f"median={np.median(a):.6f}  max={a.max():.6f}"
    )


def best_match(box, faces):
    return max(faces, key=lambda f, box=box: iou(box, f[0]))


class Comparison:
    def __init__(self, a, b, min_score):
        self.a, self.b = a, b
        self.face_entries = {
            "facial-recognition": {
                "detection": {"modelName": FACE_MODEL, "options": {"minScore": min_score}},
                "recognition": {"modelName": FACE_MODEL},
            }
        }
        self.clip_entries = {"clip": {"visual": {"modelName": CLIP_MODEL}}}
        self.box_iou, self.face_cos, self.score_diff, self.clip_cos, self.text_cos = [], [], [], [], []
        self.count_mismatch, self.skipped, self.seconds = [], 0, {a: 0.0, b: 0.0}
        self.ocr_same, self.ocr_differs, self.ocr_corner, self.ocr_box_score, self.ocr_text_score = 0, [], [], [], []

    def ask(self, url, data):
        start = time.perf_counter()
        answer = (
            faces_of(predict(url, self.face_entries, image=data)),
            vector(predict(url, self.clip_entries, image=data)["clip"]),
        )
        self.seconds[url] += time.perf_counter() - start
        return answer

    def picture(self, path):
        data = path.read_bytes()
        try:
            faces_a, clip_a = self.ask(self.a, data)
            faces_b, clip_b = self.ask(self.b, data)
        except urllib.error.HTTPError as e:
            self.skipped += 1
            print(f"skip {path.name}: {e.code} from {e.url}", file=sys.stderr)
            return
        self.clip_cos.append(float(clip_a @ clip_b))
        if len(faces_a) != len(faces_b):
            scores_a = [round(s, 3) for *_, s in faces_a]
            scores_b = [round(s, 3) for *_, s in faces_b]
            self.count_mismatch.append((path.name, len(faces_a), len(faces_b), scores_a, scores_b))
        if not faces_b:
            return
        for box, emb, score in faces_a:
            best = best_match(box, faces_b)
            self.box_iou.append(iou(box, best[0]))
            self.face_cos.append(float(emb @ best[1]))
            self.score_diff.append(abs(score - best[2]))

    def read(self, path):
        data = path.read_bytes()
        try:
            a, b = (lines_of(predict(url, OCR_ENTRIES, image=data)) for url in (self.a, self.b))
        except urllib.error.HTTPError as e:
            print(f"skip {path.name}: {e.code} from {e.url}", file=sys.stderr)
            return
        if [line[0] for line in a] != [line[0] for line in b]:
            self.ocr_differs.append((path.name, [line[0] for line in a], [line[0] for line in b]))
        else:
            self.ocr_same += 1
        for text, corners, box_score, text_score in a:
            best = max(b, key=lambda line, c=corners: iou(bounds(c), bounds(line[1])), default=None)
            if best is None or best[0] != text:
                continue
            self.ocr_corner.append(float(np.abs(corners - best[1]).max()))
            self.ocr_box_score.append(abs(box_score - best[2]))
            self.ocr_text_score.append(abs(text_score - best[3]))

    def report_ocr(self):
        total = self.ocr_same + len(self.ocr_differs)
        print(f"ocr: same text on {self.ocr_same}/{total} pictures")
        stats("ocr corner |diff| px", self.ocr_corner)
        stats("ocr box score |diff|", self.ocr_box_score)
        stats("ocr text score |diff|", self.ocr_text_score)
        for name, a, b in self.ocr_differs[:10]:
            print(f"  {name}: A {a}  B {b}")

    def text(self, text):
        entries = {"clip": {"textual": {"modelName": CLIP_MODEL}}}
        a = vector(predict(self.a, entries, text=text)["clip"])
        b = vector(predict(self.b, entries, text=text)["clip"])
        self.text_cos.append(float(a @ b))

    def report(self, total):
        print(f"A = {self.a}\nB = {self.b}\npictures: {total - self.skipped} compared, {self.skipped} skipped")
        for url, s in self.seconds.items():
            print(f"time {url}: {s:.1f}s")
        stats("face box IoU", self.box_iou)
        stats("face embedding cosine", self.face_cos)
        stats("face score |diff|", self.score_diff)
        stats("clip image cosine", self.clip_cos)
        stats("clip text cosine", self.text_cos)
        print(f"face count differs on {len(self.count_mismatch)} pictures")
        for name, na, nb, sa, sb in self.count_mismatch[:10]:
            print(f"  {name}: A {na} {sa}  B {nb} {sb}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("a")
    parser.add_argument("b")
    parser.add_argument("pictures", nargs="+")
    parser.add_argument("--sample", type=int, default=0, help="random sample of this many pictures")
    parser.add_argument("--min-score", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--ocr", action="store_true", help="compare only the text read in each picture")
    args = parser.parse_args()

    files = pictures(args.pictures)
    if args.sample and len(files) > args.sample:
        files = random.Random(args.seed).sample(files, args.sample)
    comparison = Comparison(args.a, args.b, args.min_score)
    if args.ocr:
        for n, path in enumerate(files, 1):
            comparison.read(path)
            if n % 25 == 0:
                print(f"... {n}/{len(files)}", file=sys.stderr)
        comparison.report_ocr()
        return
    for n, path in enumerate(files, 1):
        comparison.picture(path)
        if n % 25 == 0:
            print(f"... {n}/{len(files)}", file=sys.stderr)
    for text in TEXTS:
        comparison.text(text)
    comparison.report(len(files))


if __name__ == "__main__":
    main()
