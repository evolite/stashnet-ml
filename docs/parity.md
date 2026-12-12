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
