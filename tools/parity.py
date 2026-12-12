"""Compare two Immich-ML-API servers on the same pictures and texts: faces, face vectors and CLIP vectors.

    uv run python tools/parity.py http://localhost:3003 http://localhost:3013 PICTURES... [--sample N]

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


def pictures(paths):
    files = []
    for p in map(Path, paths):
        files += [f for f in p.rglob("*") if f.is_file()] if p.is_dir() else [p]
    return files


def stats(name, values, worst_first="low"):
    if not values:
        print(f"{name:24} no values")
        return
    a = np.array(values)
    print(
        f"{name:24} n={len(a):5}  min={a.min():.6f}  p1={np.percentile(a, 1):.6f}  "
        f"median={np.median(a):.6f}  max={a.max():.6f}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("a")
    parser.add_argument("b")
    parser.add_argument("pictures", nargs="+")
    parser.add_argument("--sample", type=int, default=0, help="random sample of this many pictures")
    parser.add_argument("--min-score", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    files = pictures(args.pictures)
    if args.sample and len(files) > args.sample:
        files = random.Random(args.seed).sample(files, args.sample)
    face_entries = {
        "facial-recognition": {
            "detection": {"modelName": FACE_MODEL, "options": {"minScore": args.min_score}},
            "recognition": {"modelName": FACE_MODEL},
        }
    }
    clip_entries = {"clip": {"visual": {"modelName": CLIP_MODEL}}}

    box_iou, face_cos, score_diff, clip_cos, text_cos = [], [], [], [], []
    count_mismatch, skipped, seconds = [], 0, {args.a: 0.0, args.b: 0.0}
    for n, path in enumerate(files, 1):
        data = path.read_bytes()
        answers = {}
        try:
            for url in (args.a, args.b):
                start = time.perf_counter()
                answers[url] = (
                    faces_of(predict(url, face_entries, image=data)),
                    vector(predict(url, clip_entries, image=data)["clip"]),
                )
                seconds[url] += time.perf_counter() - start
        except urllib.error.HTTPError as e:
            skipped += 1
            print(f"skip {path.name}: {e.code} from {url}", file=sys.stderr)
            continue
        (faces_a, clip_a), (faces_b, clip_b) = answers[args.a], answers[args.b]
        clip_cos.append(float(clip_a @ clip_b))
        if len(faces_a) != len(faces_b):
            count_mismatch.append(
                (
                    path.name,
                    len(faces_a),
                    len(faces_b),
                    [round(s, 3) for *_, s in faces_a],
                    [round(s, 3) for *_, s in faces_b],
                )
            )
        for box, emb, score in faces_a:
            if not faces_b:
                break
            best = max(faces_b, key=lambda f: iou(box, f[0]))
            box_iou.append(iou(box, best[0]))
            face_cos.append(float(emb @ best[1]))
            score_diff.append(abs(score - best[2]))
        if n % 25 == 0:
            print(f"... {n}/{len(files)}", file=sys.stderr)

    for text in TEXTS:
        entries = {"clip": {"textual": {"modelName": CLIP_MODEL}}}
        text_cos.append(
            float(
                vector(predict(args.a, entries, text=text)["clip"])
                @ vector(predict(args.b, entries, text=text)["clip"])
            )
        )

    print(f"A = {args.a}\nB = {args.b}\npictures: {len(files) - skipped} compared, {skipped} skipped")
    for url, s in seconds.items():
        print(f"time {url}: {s:.1f}s")
    stats("face box IoU", box_iou)
    stats("face embedding cosine", face_cos)
    stats("face score |diff|", score_diff)
    stats("clip image cosine", clip_cos)
    stats("clip text cosine", text_cos)
    print(f"face count differs on {len(count_mismatch)} pictures")
    for name, na, nb, sa, sb in count_mismatch[:10]:
        print(f"  {name}: A {na} {sa}  B {nb} {sb}")


if __name__ == "__main__":
    main()
