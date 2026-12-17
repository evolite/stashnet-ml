# API

The [Immich ML](https://github.com/immich-app/immich/tree/main/machine-learning) API, unchanged. A client written for Immich ML only needs a different URL.

## Models

| Task | Model | Entry |
|---|---|---|
| Face detection and recognition | `buffalo_l` (SCRFD + ArcFace, 512-d) | `facial-recognition` |
| Picture and text vectors | `ViT-B-16-SigLIP-384__webli` (SigLIP, 768-d) | `clip` (`visual`, `textual`) |
| Text in pictures | `PP-OCRv5_mobile` (PP-OCRv5 detection + recognition) | `ocr` (`detection`, `recognition`) |

Other Immich ML models and tasks (other CLIP or OCR models, ...) answer 422.

## `GET /`

Answers the server's name and version: `{"message": "stashnet-ml", "version": "..."}`.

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

**Text**, with an image (options and their defaults as in Immich ML):

```json
{"ocr": {
  "detection": {"modelName": "PP-OCRv5_mobile", "options": {"maxResolution": 736, "minScore": 0.5}},
  "recognition": {"modelName": "PP-OCRv5_mobile", "options": {"minScore": 0.9}}}}
```

```json
{"ocr": {"text": ["www.example.com"], "box": [0.04, 0.12, 0.54, 0.11, 0.54, 0.19, 0.04, 0.19],
         "boxScore": [0.78], "textScore": [0.99]},
 "imageHeight": 0, "imageWidth": 0}
```

Lines come in reading order. `box` has 8 numbers per line: the corners clockwise from top-left, as fractions of the width and height. `maxResolution` caps the picture's short side for detection; `minScore` drops boxes (detection) and texts (recognition) below it.

Example:

```
curl -F 'entries={"clip":{"textual":{"modelName":"ViT-B-16-SigLIP-384__webli"}}}' -F 'text=red dress' http://localhost:3003/predict
```

## Errors

400, 422 and 500 are as in Immich ML.

| Code | When |
|---|---|
| 400 | Missing or unreadable input |
| 404 | An address other than the ones above |
| 413 | The request is over 64 MB |
| 422 | A model or task it doesn't run |
| 500 | Inference failed |
