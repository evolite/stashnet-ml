# API

The [Immich ML](https://github.com/immich-app/immich/tree/main/machine-learning) API, unchanged. A client written for Immich ML only needs a different URL. Two [extras](#extras) that Immich ML doesn't have: age and gender per face, and content labels.

## Models

| Task | Model | Entry |
|---|---|---|
| Face detection and recognition | `buffalo_l` (SCRFD + ArcFace, 512-d) | `facial-recognition` |
| Picture and text vectors | `ViT-B-16-SigLIP-384__webli` (SigLIP, 768-d) | `clip` (`visual`, `textual`) |
| Text in pictures | `PP-OCRv5_mobile` (PP-OCRv5 detection + recognition) | `ocr` (`detection`, `recognition`) |
| Age and gender per face (extra) | `genderage` (insightface) | `facial-recognition` (`attributes`) |
| Content labels (extra) | `nudenet-320n` or `nudenet-640m` (NudeNet, YOLOv8) | `content` |

Other Immich ML models and tasks (other CLIP or OCR models, ...) answer 422. The extras' models are downloaded on first use (about 1 MB, 12 MB and 104 MB), or with `--download`.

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

## Extras

Immich ML answers these with 422, so a client that uses them needs stashnet-ml.

**Age and gender**: add `attributes` to a faces request:

```json
{"facial-recognition": {
  "detection": {"modelName": "buffalo_l", "options": {"minScore": 0.7}},
  "recognition": {"modelName": "buffalo_l"},
  "attributes": {"modelName": "genderage"}}}
```

Each face then also has `age` (whole years, an estimate) and `gender` (`"female"` or `"male"`):

```json
{"facial-recognition": [{"boundingBox": {...}, "embedding": "[...]", "score": 0.0, "age": 0, "gender": "female"}]}
```

**Content labels**, with an image:

```json
{"content": {"modelName": "nudenet-640m", "options": {"minScore": 0.25}}}
```

```json
{"content": [{"label": "FACE_FEMALE", "score": 0.84, "boundingBox": {"x1": 0, "y1": 0, "x2": 0, "y2": 0}}],
 "imageHeight": 0, "imageWidth": 0}
```

Best first, in pixels. `label` is one of NudeNet's 18 classes (body parts, covered or exposed, and faces; `stashnet_ml/content.py` lists them). `nudenet-320n` is smaller and faster, `nudenet-640m` finds more. `minScore` (default 0.25, as NudeNet) drops weaker boxes.

Both give the same results as the original code ([measured](parity.md#extras)).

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
