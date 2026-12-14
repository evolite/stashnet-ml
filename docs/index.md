# stashnet-ml

An ML server with the [Immich ML](https://github.com/immich-app/immich/tree/main/machine-learning) API, for Stash plugins. A plain program on Windows, macOS and Linux; no Docker. [StashNet](https://evolite.github.io/stashnet/) is its first client. Not affiliated with the Immich project.

## Models

| Task | Model | Entry |
|---|---|---|
| Faces: detection and 512-d vectors | `buffalo_l` (SCRFD + ArcFace) | `facial-recognition` |
| Picture and text vectors, 768-d | `ViT-B-16-SigLIP-384__webli` | `clip` |
| Text in pictures | `PP-OCRv5_mobile` | `ocr` |

Other Immich ML models and tasks answer `422`. Model files: about 1 GB, plus 21 MB for OCR.

## Runs on

| System | Provider |
|---|---|
| Windows | DirectML: AMD, Intel and NVIDIA GPUs |
| macOS | CoreML (Apple silicon) |
| Linux | CPU; NVIDIA with `onnxruntime-gpu`; AMD with the ROCm container (MIGraphX, [Install](install.md#containers)) |

Without a usable GPU it runs on the CPU. Tested hardware: [Install](install.md#tested-on).

## Compared with Immich ML

- **API:** `GET /ping` and `POST /predict`, unchanged. A client only needs a different address. [API](api.md)
- **Results:** the same ONNX files (pinned SHA-256) and the same preprocessing. Stored vectors stay valid, and a client can switch servers. [Same results as Immich ML](parity.md)
- **CPU speed:** about 2x Immich ML for one call at a time; as fast or faster with several. OCR about the same. [Speed](parity.md#speed)
- **Memory:** a model unloads after 300 idle seconds (`--model-ttl`), as Immich ML's `MACHINE_LEARNING_MODEL_TTL`.
- **Network:** listens on `127.0.0.1` unless started with `--host`. No login. Connects only to download the models, the first time. No telemetry. [Security](https://github.com/evolite/stashnet-ml/blob/master/SECURITY.md)
- **Releases:** the Windows `.exe` comes with checksums, a CycloneDX SBOM and a build attestation.

## Licence

Code: MIT. `buffalo_l` weights (insightface): non-commercial use only. SigLIP and PP-OCRv5 weights: Apache-2.0. Details: [THIRD_PARTY_NOTICES.md](https://github.com/evolite/stashnet-ml/blob/master/THIRD_PARTY_NOTICES.md).
