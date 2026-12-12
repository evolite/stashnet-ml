# Third-party notices

stashnet-ml's own code is [MIT](LICENSE). It downloads model files and contains code adapted from the projects below.

## Code

### RapidOCR (Apache-2.0)

`stashnet_ml/ocr.py`: the text box post-processing (`DBPostProcess`, `order_points_clockwise`, `box_score`) is adapted from [RapidOCR](https://github.com/RapidAI/RapidOCR) `rapidocr/ch_ppocr_det/utils.py` (v3.4), in the form Immich ML vendors it. Changes: it takes one H×W probability map instead of a batch, grows the minimum-area rectangle directly instead of offsetting a polygon with pyclipper, and scores boxes only in the "fast" mode.

Copyright (c) 2021 RapidOCR Authors. Licensed under the Apache License 2.0: [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt).

### Immich ML (AGPL-3.0)

`stashnet_ml/ocr.py` follows [Immich ML](https://github.com/immich-app/immich/tree/main/machine-learning)'s `immich_ml/models/ocr` step by step (picture scaling, reading order, line crops, CTC decoding), so its results match Immich ML's. `stashnet_ml/faces.py` and `stashnet_ml/clip.py` follow Immich ML's preprocessing in the same way. Immich is licensed under the [GNU Affero General Public License v3.0](https://github.com/immich-app/immich/blob/main/LICENSE).

### insightface (MIT)

`stashnet_ml/faces.py`: SCRFD decoding and face alignment follow [insightface](https://github.com/deepinsight/insightface)'s code.

## Model files

Downloaded on first start, not part of this repository:

| Model | Source | Licence |
|---|---|---|
| `buffalo_l` | [insightface](https://github.com/deepinsight/insightface), ONNX export by Immich on Hugging Face | **non-commercial use only** |
| `ViT-B-16-SigLIP-384__webli` | SigLIP via [open_clip](https://github.com/mlfoundations/open_clip), ONNX export by Immich on Hugging Face | Apache-2.0 |
| `PP-OCRv5_mobile` | [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) PP-OCRv5, ONNX export by [RapidOCR](https://github.com/RapidAI/RapidOCR) (v3.10.0, ModelScope) | Apache-2.0 |

The PP-OCRv5 files are also redistributed, unchanged, on this project's [`models-PP-OCRv5_mobile`](https://github.com/evolite/stashnet-ml/releases/tag/models-PP-OCRv5_mobile) release, with a copy of the Apache License 2.0.
