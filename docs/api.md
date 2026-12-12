# API

The [Immich ML](https://github.com/immich-app/immich/tree/main/machine-learning) API, unchanged. A client written for Immich ML only needs a different URL.

## Models

| Task | Model | Entry |
|---|---|---|
| Face detection and recognition | `buffalo_l` (SCRFD + ArcFace, 512-d) | `facial-recognition` |
| Picture and text vectors | `ViT-B-16-SigLIP-384__webli` (SigLIP, 768-d) | `clip` (`visual`, `textual`) |

Other Immich ML models and tasks (other CLIP models, OCR, ...) answer 422.

## `GET /ping`

Answers `pong`.

## `POST /predict`

`multipart/form-data` with `entries` (JSON) and either `image` (file) or `text`.

**Faces**, with an image:

```json
{"facial-recognition": {
  "detection": {"modelName": "buffalo_l", "options": {"minScore": 0.7}},
  "recognition": {"modelName": "buffalo_l"}}}
```

```json
{"facial-recognition": [{"boundingBox": {"x1": 0, "y1": 0, "x2": 0, "y2": 0}, "embedding": "[...]", "score": 0.0}],
 "imageHeight": 0, "imageWidth": 0}
```

**Picture vector**, with an image:

```json
{"clip": {"visual": {"modelName": "ViT-B-16-SigLIP-384__webli"}}}
```

**Text vector**, with `text`:

```json
{"clip": {"textual": {"modelName": "ViT-B-16-SigLIP-384__webli"}}}
```

Both answer `{"clip": "[...]"}`.

Example:

```
curl -F 'entries={"clip":{"textual":{"modelName":"ViT-B-16-SigLIP-384__webli"}}}' -F 'text=red dress' http://localhost:3003/predict
```

## Errors

As in Immich ML:

| Code | When |
|---|---|
| 400 | Missing or unreadable input |
| 422 | A model or task it doesn't run |
| 500 | Inference failed |

Requests over 64 MB answer 413.
