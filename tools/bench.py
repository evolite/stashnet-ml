"""Time Immich-ML-API servers on the same pictures: faces, picture vectors, text vectors and OCR.

    uv run python tools/bench.py URL [URL...] --pictures PICTURES... [--sample 40] [--clients 1 4]

Each server gets a warm-up call per task first (loads the models). Then every picture is sent once per task, by
1 client and then by N clients at a time. Prints the median and p90 time per call and the calls per second.
"""

import argparse
import random
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from parity import CLIP_MODEL, FACE_MODEL, OCR_ENTRIES, TEXTS, pictures, predict  # noqa: E402

TASKS = {
    "faces": {
        "facial-recognition": {
            "detection": {"modelName": FACE_MODEL, "options": {"minScore": 0.7}},
            "recognition": {"modelName": FACE_MODEL},
        }
    },
    "picture": {"clip": {"visual": {"modelName": CLIP_MODEL}}},
    "text": {"clip": {"textual": {"modelName": CLIP_MODEL}}},
    "ocr": OCR_ENTRIES,
}


def call(url, task, payload):
    start = time.perf_counter()
    if task == "text":
        predict(url, TASKS[task], text=payload)
    else:
        predict(url, TASKS[task], image=payload)
    return time.perf_counter() - start


def run(url, task, payloads, clients):
    start = time.perf_counter()
    with ThreadPoolExecutor(clients) as pool:
        times = list(pool.map(lambda p: call(url, task, p), payloads))
    wall = time.perf_counter() - start
    times.sort()
    return statistics.median(times), times[int(len(times) * 0.9) - 1], len(times) / wall


def is_picture(data):
    return data[:3] == b"\xff\xd8\xff" or data[:4] == b"\x89PNG" or data[8:12] == b"WEBP"


def bench_server(url, tasks, images, texts, client_counts):
    for task in tasks:
        call(url, task, texts[0] if task == "text" else images[0])
    for task in tasks:
        payloads = texts if task == "text" else images
        for clients in client_counts:
            median, p90, rate = run(url, task, payloads, clients)
            print(f"{url:28} {task:8} {clients:>7} {median * 1000:>10.0f} {p90 * 1000:>8.0f} {rate:>8.1f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("urls", nargs="+")
    parser.add_argument("--pictures", nargs="+", required=True)
    parser.add_argument("--sample", type=int, default=40)
    parser.add_argument("--clients", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--tasks", nargs="+", choices=list(TASKS), default=list(TASKS))
    args = parser.parse_args()

    files = pictures(args.pictures)
    files = random.Random(args.seed).sample(files, min(args.sample, len(files)))
    images = [data for data in (f.read_bytes() for f in files) if is_picture(data)]
    texts = (TEXTS * (len(images) // len(TEXTS) + 1))[: len(images)]
    print(f"{len(images)} pictures, {len(texts)} texts\n")
    print(f"{'server':28} {'task':8} {'clients':>7} {'median ms':>10} {'p90 ms':>8} {'calls/s':>8}")
    for url in args.urls:
        bench_server(url, args.tasks, images, texts, args.clients)


if __name__ == "__main__":
    main()
