<p align="center"><img src="docs/images/icon.svg" alt="" width="96"></p>

<h1 align="center">stashnet-ml</h1>

<p align="center">A machine-learning server for <a href="https://stashapp.cc">Stash</a> plugins. Faces and picture search on your own GPU, without Docker.</p>

<p align="center">
<a href="https://github.com/evolite/stashnet-ml/actions/workflows/security.yml"><img src="https://github.com/evolite/stashnet-ml/actions/workflows/security.yml/badge.svg" alt="security"></a>
<a href="https://scorecard.dev/viewer/?uri=github.com/evolite/stashnet-ml"><img src="https://api.scorecard.dev/projects/github.com/evolite/stashnet-ml/badge" alt="OpenSSF Scorecard"></a>
<a href="https://sonar.slashdir.net/dashboard?id=stashnet-ml"><img src="https://sonar.slashdir.net/api/project_badges/measure?project=stashnet-ml&amp;metric=alert_status&amp;token=sqb_af7550595de50ef10e3ca6359b630f2ce3e65485" alt="Quality gate"></a>
<a href="https://sonar.slashdir.net/dashboard?id=stashnet-ml"><img src="https://sonar.slashdir.net/api/project_badges/measure?project=stashnet-ml&amp;metric=security_rating&amp;token=sqb_af7550595de50ef10e3ca6359b630f2ce3e65485" alt="Security rating"></a>
</p>

<img src="docs/images/overview.svg" alt="Stash plugins send pictures and text to stashnet-ml, which runs pinned, verified models on your GPU or CPU" width="100%">

## What it does

- **Faces:** finds the faces in a picture and gives each a vector to compare (`buffalo_l`).
- **Picture and text search:** turns pictures and words into vectors in one space (SigLIP).
- **Text in pictures:** reads watermarks, site addresses and handles in a frame (PP-OCRv5).
- **Stable API:** the [Immich ML](https://github.com/immich-app/immich/tree/main/machine-learning) API. A plugin written for Immich ML works unchanged.
- **Same results as Immich ML:** [measured](docs/parity.md), so stored vectors stay valid.
- **Any GPU:** DirectML on Windows (AMD, Intel, NVIDIA), CoreML on macOS, CUDA on Linux, or the CPU.
- **Pinned models:** every file is checked against a SHA-256. Local only, no telemetry.

[StashNet](https://github.com/evolite/stashnet) is its first client. It covers these three models only (other Immich ML tasks answer 422) and isn't affiliated with the Immich project.

## Quick start

**Windows:** download `stashnet-ml.exe` from the [latest release](https://github.com/evolite/stashnet-ml/releases/latest) and run it.

**macOS and Linux:**

```
uv tool install git+https://github.com/evolite/stashnet-ml
stashnet-ml
```

Then point your plugin at `http://localhost:3003`. The first start downloads the models (about 1 GB).

## Documentation

**<https://evolite.github.io/stashnet-ml/>**

- [Install](https://evolite.github.io/stashnet-ml/install/): all platforms, options, start with the computer, troubleshooting
- [API](https://evolite.github.io/stashnet-ml/api/): endpoints, requests, answers, errors
- [Same results as Immich ML](https://evolite.github.io/stashnet-ml/parity/): the numbers and how to check them
- [Security](SECURITY.md): what it does on your computer, verifying a download
- [StashNet: installation without Docker](https://evolite.github.io/stashnet/getting-started/installation-no-docker/): setting it up with StashNet

## Licence

The code is [GPL-3.0](LICENSE). The `buffalo_l` weights are from [insightface](https://github.com/deepinsight/insightface) and are for **non-commercial use only**. The SigLIP and PP-OCRv5 ([PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)) weights are Apache-2.0. The face and search model files are the ONNX exports the Immich project publishes on Hugging Face; the OCR files are [RapidOCR](https://github.com/RapidAI/RapidOCR)'s ONNX exports, the ones Immich ML uses, with a copy on this project's releases. The OCR code is based on RapidOCR (Apache-2.0). Details and credits: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
