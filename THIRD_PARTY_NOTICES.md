# Third-party notices

stashnet-ml's own code is [MIT](LICENSE). It downloads model files and contains code adapted from the projects below.

## Code

### RapidOCR (Apache-2.0)

`stashnet_ml/ocr.py` is based on [RapidOCR](https://github.com/RapidAI/RapidOCR) (v3.4):

- the DB post-processing (`rapidocr/ch_ppocr_det/utils.py`, `DBPostProcess`),
- the line crop (`rapidocr/utils/process_img.py`, `get_rotate_crop_image`),
- the CTC decoding (`rapidocr/ch_ppocr_rec/utils.py`, `CTCLabelDecode`).

Changes: rewritten as functions; one H×W probability map instead of a batch; boxes are scored only in the "fast" mode; a box is grown by offsetting its minimum-area rectangle instead of offsetting a polygon with pyclipper; the line crop is sampled with Pillow (bicubic) instead of OpenCV; the picture scaling, the line order and the recognizer's input widths are chosen to give Immich ML's results.

Copyright (c) 2021 RapidOCR Authors. Licensed under the Apache License 2.0: [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt).

### Immich ML

stashnet-ml implements the [Immich ML](https://github.com/immich-app/immich/tree/main/machine-learning) HTTP API and is measured against Immich ML's results ([docs/parity.md](docs/parity.md)). The OCR code is written from RapidOCR, not from Immich ML. Immich is licensed under the [GNU Affero General Public License v3.0](https://github.com/immich-app/immich/blob/main/LICENSE).

### insightface (MIT)

`stashnet_ml/faces.py`: SCRFD decoding, face alignment and the age and gender crop (`Attribute.get`) follow [insightface](https://github.com/deepinsight/insightface)'s code.

### NudeNet

`stashnet_ml/content.py`: the picture padding and scaling, the class list and the box post-processing follow [NudeNet](https://github.com/notAI-tech/NudeNet) 3.4's `nudenet.py`, rewritten with NumPy. NudeNet's package on PyPI is MIT; its GitHub repository is [AGPL-3.0](https://github.com/notAI-tech/NudeNet/blob/v3/LICENSE).

## Model files

Downloaded on first start, not part of this repository:

| Model | Source | Licence |
|---|---|---|
| `buffalo_l` | [insightface](https://github.com/deepinsight/insightface), ONNX export by Immich on Hugging Face | **non-commercial use only** |
| `ViT-B-16-SigLIP-384__webli` | SigLIP via [open_clip](https://github.com/mlfoundations/open_clip), ONNX export by Immich on Hugging Face | Apache-2.0 |
| `genderage` (optional) | `genderage.onnx` from [insightface](https://github.com/deepinsight/insightface)'s `buffalo_l` pack (v0.7), via a Hugging Face copy with the same SHA-256 | **non-commercial use only** |
| `nudenet-320n`, `nudenet-640m` (optional) | [NudeNet](https://github.com/notAI-tech/NudeNet) v3.4 `320n.onnx` and `640m.onnx` (YOLOv8), via Hugging Face copies with the same SHA-256 | [AGPL-3.0](https://github.com/notAI-tech/NudeNet/blob/v3/LICENSE) |
| `PP-OCRv5_mobile` | [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) PP-OCRv5, ONNX export by [RapidOCR](https://github.com/RapidAI/RapidOCR) (v3.10.0, ModelScope) | Apache-2.0 |

The PP-OCRv5 files are also redistributed, unchanged, on this project's [`models-PP-OCRv5_mobile`](https://github.com/evolite/stashnet-ml/releases/tag/models-PP-OCRv5_mobile) release, with a copy of the Apache License 2.0.
