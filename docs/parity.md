# Same results as Immich ML

stashnet-ml uses the same ONNX files as Immich ML (pinned by SHA-256) and follows its preprocessing step by step: detection, face alignment, picture resizing, text tokenising, and for OCR the picture scaling, line order, line crops and input widths. Vectors stored from Immich ML stay valid, and a client can switch between the two.

## Measured

Against Immich ML v3.4.2 (185 pictures, 210 faces, 8 texts):

| | vs Immich ML CPU | vs Immich ML ROCm |
|---|---|---|
| Face boxes (IoU) | 1.0 | 1.0 |
| Face scores | identical | identical |
| Face vectors (min cosine) | 0.999997 | 0.999993 |
| Picture vectors (min cosine) | 1.0 | 1.0 |
| Text vectors (min cosine) | 1.0 | 1.0 |

Immich ML's own CPU and ROCm builds differ by the same amount (0.999993).

OCR, against Immich ML v3.4.2 on the CPU (751 frames, 312 lines of text):

| | vs Immich ML CPU |
|---|---|
| Text | identical on every frame |
| Box corners | within 0.00002 px |
| Box scores | identical |
| Text scores | within 0.0007 |

Immich ML's ROCm build pads pictures to fixed sizes before detection, so its OCR boxes can differ slightly from its own CPU build; it is not compared here.

Like Immich ML's default (`MACHINE_LEARNING_MODEL_REVISION` unset, so `main`), stashnet-ml uses the `main` exports of `buffalo_l` and SigLIP and RapidOCR's PP-OCRv5 files. An Immich ML set to the `v2` revision runs other exports, and these numbers don't apply to it.

OpenCV is kept below 5: OpenCV 5 aligns faces slightly differently (min cosine 0.9996).

## Extras

The extras Immich ML doesn't have are measured against their original code instead, on the same 751 pictures:

| | Compared with | Result |
|---|---|---|
| Content labels (`nudenet-320n`, `nudenet-640m`) | `nudenet` 3.4.2 | same labels and scores on every picture; boxes within 1 px (NudeNet rounds down to whole pixels) |
| Age and gender (`genderage`) | `insightface` 2.1 `FaceAnalysis` | 199 faces: same gender on all, same age on all but one (1 year apart) |

Age takes the face box before rounding, as insightface does; with the rounded boxes Immich ML answers, ages can move by a few years.

## Check it yourself

`tools/parity.py` sends the same pictures and texts to two servers and compares the answers (`--ocr` for the text read in each picture):

```
uv run python tools/parity.py http://localhost:3003 http://localhost:3013 PICTURES... --sample 200
uv run python tools/parity.py http://localhost:3003 http://localhost:3013 PICTURES... --ocr
```

## Speed

`tools/bench.py` times each task on the same 37 pictures (and 37 texts), after a warm-up call. Calls per second, on a Ryzen 7 3700X (8 cores) and an RX 9070:

| Task | Clients | stashnet-ml CPU | Immich ML CPU | Immich ML ROCm (GPU) |
|---|---|---|---|---|
| Faces | 1 | 5.7 | 2.9 | 14.2 |
| Faces | 4 | 9.7 | 7.7 | 32.3 |
| Faces | 8 | 12.6 | 8.8 | |
| Picture vector | 1 | 2.6 | 1.4 | 15.4 |
| Picture vector | 4 | 4.3 | 3.2 | 36.3 |
| Picture vector | 8 | 3.8 | 3.8 | |
| Text vector | 1 | 20.7 | 21.9 | 142.6 |
| Text vector | 4 | 40.3 | 38.2 | 189.3 |
| Text vector | 8 | 42.0 | 42.6 | |
| OCR | 1 | 12.9 | 14.5 | |
| OCR | 4 | 20.6 | 24.4 | |
| OCR | 8 | 20.0 | 22.8 | |

On the same CPU stashnet-ml is about twice as fast for faces and picture vectors one call at a time, and as fast or faster with several; OCR is about 10-15% slower than Immich ML's (measured on the 40 frames, with Immich ML's pre-packed weights). A GPU is 4-10x faster than either. stashnet-ml has no ROCm build, so on Linux with an AMD GPU use Immich ML's ROCm image; on Windows stashnet-ml uses AMD GPUs through DirectML (not measured here).

```
uv run python tools/bench.py http://localhost:3003 http://localhost:3013 --pictures PICTURES... --sample 40 --clients 1 4 8
```
