# stashnet-ml

A native machine-learning server that speaks the **[Immich ML](https://github.com/immich-app/immich/tree/main/machine-learning) API** and gives **the same results**, without Docker. One `.exe` on Windows, one `uv tool install` on macOS and Linux, and it uses the GPU where Immich ML in Docker can't: AMD and Intel on Windows through DirectML, Apple silicon through CoreML.

- **Same API:** `GET /ping` and `POST /predict` with the same multipart request and the same JSON answer, so a client only needs a different URL.
- **Same models:** the ONNX files Immich publishes on Hugging Face, at pinned revisions.
- **Same preprocessing:** detection, face alignment, picture resizing and text tokenising follow Immich ML step by step, so the vectors match. Embeddings stored from Immich ML stay valid, and you can switch back and forth.

It covers two models, the ones [StashNet](https://github.com/evolite/stashnet) uses (its main client):

| Task | Model | Immich ML entry |
|---|---|---|
| Face detection + recognition | `buffalo_l` (SCRFD + ArcFace, 512-d) | `facial-recognition` |
| Picture and text search | `ViT-B-16-SigLIP-384__webli` (SigLIP, 768-d) | `clip` (`visual`, `textual`) |

Other Immich ML models and tasks (other CLIP models, OCR, ...) aren't included and answer 422. stashnet-ml isn't affiliated with the Immich project.

[![tests](https://github.com/evolite/stashnet-ml/actions/workflows/tests.yml/badge.svg)](https://github.com/evolite/stashnet-ml/actions/workflows/tests.yml)
[![security](https://github.com/evolite/stashnet-ml/actions/workflows/security.yml/badge.svg)](https://github.com/evolite/stashnet-ml/actions/workflows/security.yml)

## Can I trust it?

- **Small and readable:** about 650 lines of Python, no web framework. Dependencies: onnxruntime, numpy, OpenCV, Pillow, tokenizers.
- **Local only:** listens on `127.0.0.1` by default; no telemetry. Its only outbound connection downloads the model files from Hugging Face, each checked against a pinned SHA-256 (`stashnet-ml --verify` re-checks them).
- **Scanned on every change and weekly:** Trivy (dependencies, secrets, config) and CodeQL; fixable HIGH/CRITICAL findings block the build and the release.
- **Verifiable downloads:** each release has build provenance (`gh attestation verify stashnet-ml.exe --repo evolite/stashnet-ml`), checksums and an SBOM.

Details in [SECURITY.md](SECURITY.md).

## GPU

| System | Runs on |
|---|---|
| Windows | DirectML: AMD, Intel and NVIDIA GPUs |
| macOS | CoreML (Apple Silicon) |
| Linux | CPU; NVIDIA with `onnxruntime-gpu` (below) |

AMD GPUs on Linux: use Immich ML's `-rocm` image instead.

## Install

**Windows:** download `stashnet-ml.exe` from the [latest release](https://github.com/evolite/stashnet-ml/releases/latest) and run it. Nothing else to install.

**macOS and Linux** (or Windows without the exe): needs Python 3.11 or newer and [uv](https://docs.astral.sh/uv/) (or pipx).

```
uv tool install git+https://github.com/evolite/stashnet-ml
stashnet-ml
```

The first start downloads the models (about 1 GB) from Hugging Face into:

- Windows: `%LOCALAPPDATA%\stashnet-ml\models`
- macOS: `~/Library/Application Support/stashnet-ml/models`
- Linux: `~/.local/share/stashnet-ml/models`

NVIDIA on Linux: `uv tool install git+https://github.com/evolite/stashnet-ml --with onnxruntime-gpu`, after which `onnxruntime-gpu` provides CUDA (uninstall the plain `onnxruntime` from the tool's environment if both end up installed).

## Connect a client

Point the client at `http://localhost:3003` instead of its Immich ML address. Clients in Docker or on another machine: start stashnet-ml with `--host 0.0.0.0` and use `http://<this machine's address>:3003`. Like Immich ML it has no login, so keep the port off the internet.

**StashNet:** in Stash, **Settings → Plugins → StashNet → Immich ML address**. See [Installation without Docker](https://evolite.github.io/stashnet/getting-started/installation-no-docker/).

## Start with the computer

- **Windows:** Task Scheduler → Create Basic Task → "When I log on" → Start a program → `stashnet-ml.exe`. Or put a shortcut to it in `shell:startup`.
- **macOS:** save as `~/Library/LaunchAgents/stashnet-ml.plist`, then `launchctl load ~/Library/LaunchAgents/stashnet-ml.plist`:

  ```xml
  <?xml version="1.0" encoding="UTF-8"?>
  <!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
  <plist version="1.0"><dict>
    <key>Label</key><string>stashnet-ml</string>
    <key>ProgramArguments</key><array><string>/Users/YOU/.local/bin/stashnet-ml</string></array>
    <key>RunAtLoad</key><true/>
    <key>KeepAlive</key><true/>
  </dict></plist>
  ```

- **Linux:** save as `~/.config/systemd/user/stashnet-ml.service`, then `systemctl --user enable --now stashnet-ml`:

  ```ini
  [Unit]
  Description=stashnet-ml

  [Service]
  ExecStart=%h/.local/bin/stashnet-ml
  Restart=on-failure

  [Install]
  WantedBy=default.target
  ```

## Options

```
stashnet-ml [--host 127.0.0.1] [--port 3003] [--models-dir DIR] [--device auto|gpu|cpu] [--download] [--verify] [--verbose]
```

- `--models-dir` can point at an existing Immich ML cache folder; nothing is downloaded again.
- `--download` only downloads the models, then exits. `--verify` checks the model files against their pinned SHA-256.
- `--device cpu` (or `STASHNET_ML_DEVICE=cpu`) ignores the GPU.

## API

As in Immich ML:

- `GET /ping` → `pong`
- `POST /predict`, `multipart/form-data` with `entries` (JSON) and either `image` (file) or `text`:
  - `{"facial-recognition": {"detection": {"modelName": "buffalo_l", "options": {"minScore": 0.7}}, "recognition": {"modelName": "buffalo_l"}}}` → `{"facial-recognition": [{"boundingBox": {"x1", "y1", "x2", "y2"}, "embedding": "[...]", "score"}], "imageHeight", "imageWidth"}`
  - `{"clip": {"visual": {"modelName": "ViT-B-16-SigLIP-384__webli"}}}` with an image, or `"textual"` with a text → `{"clip": "[...]"}`

Errors as in Immich ML: 400 for a missing or unreadable input, 422 for a model or task it doesn't run, 500 if inference fails.

## Same results as Immich ML

`tools/parity.py` sends the same pictures and texts to two servers and compares the answers:

```
uv run python tools/parity.py http://localhost:3003 http://localhost:3013 PICTURES... --sample 200
```

Against Immich ML v3.4.2 (185 pictures, 210 faces, 8 texts):

| | vs Immich ML CPU | vs Immich ML ROCm |
|---|---|---|
| face boxes (IoU) | 1.0 | 1.0 |
| face scores | identical | identical |
| face vectors (min cosine) | 0.999997 | 0.999993 |
| picture vectors (min cosine) | 1.0 | 1.0 |
| text vectors (min cosine) | 1.0 | 1.0 |

Immich ML's own CPU and ROCm builds differ by the same amount (0.999993). OpenCV stays below 5: OpenCV 5 aligns faces slightly differently (min cosine 0.9996).

## Licence

The code is MIT. The `buffalo_l` model weights are from [insightface](https://github.com/deepinsight/insightface) and are for **non-commercial use only**. The SigLIP weights are Apache-2.0. The model files are the ONNX exports published by the Immich project on Hugging Face (`immich-app/buffalo_l`, `immich-app/ViT-B-16-SigLIP-384__webli`).
