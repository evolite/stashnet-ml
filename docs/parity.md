# Same results as Immich ML

stashnet-ml uses the ONNX files Immich publishes on Hugging Face, at pinned revisions, and follows Immich ML's preprocessing step by step: detection, face alignment, picture resizing and text tokenising. Vectors stored from Immich ML stay valid, and a client can switch between the two.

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

OpenCV is kept below 5: OpenCV 5 aligns faces slightly differently (min cosine 0.9996).

## Check it yourself

`tools/parity.py` sends the same pictures and texts to two servers and compares the answers:

```
uv run python tools/parity.py http://localhost:3003 http://localhost:3013 PICTURES... --sample 200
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

On the same CPU stashnet-ml is about twice as fast for one call at a time, and as fast or faster with several. A GPU is 4-10x faster than either. stashnet-ml has no ROCm build, so on Linux with an AMD GPU use Immich ML's ROCm image; on Windows stashnet-ml uses AMD GPUs through DirectML (not measured here).

```
uv run python tools/bench.py http://localhost:3003 http://localhost:3013 --pictures PICTURES... --sample 40 --clients 1 4 8
```
