# Install

With StashNet: [StashNet's installation without Docker](https://evolite.github.io/stashnet/getting-started/installation-no-docker/) also connects StashNet to it.

## Windows

Download `stashnet-ml.exe` from the [latest release](https://github.com/evolite/stashnet-ml/releases/latest) and run it. Nothing else to install. To check the download first, see [SECURITY.md](https://github.com/evolite/stashnet-ml/blob/master/SECURITY.md#verify-a-download).

## macOS and Linux

Needs Python 3.11 or newer and [uv](https://docs.astral.sh/uv/) (or pipx). This also works on Windows without the exe.

```
uv tool install git+https://github.com/evolite/stashnet-ml
stashnet-ml
```

**NVIDIA on Linux:** install with `--with onnxruntime-gpu` to use CUDA. If both `onnxruntime` and `onnxruntime-gpu` end up in the tool's environment, uninstall the plain one.

AMD GPUs on Linux: use the [ROCm container](#containers).

## GPU

| System | Runs on |
|---|---|
| Windows | DirectML: AMD, Intel and NVIDIA GPUs |
| macOS | CoreML (Apple silicon) |
| Linux | CPU; NVIDIA with `onnxruntime-gpu`; AMD with the ROCm container (MIGraphX) |

Without a GPU it runs on the CPU. The log says where each model runs (`Loaded ... on DmlExecutionProvider`). If the GPU can't start, for example with an old graphics driver, it runs on the CPU and logs a warning: `DmlExecutionProvider couldn't start, so the models run on the CPU`.

On DirectML, models take turns, one call at a time: integrated GPUs crashed with two at once (before 0.3.3).

### Tested on

| GPU | System | Result |
|---|---|---|
| Integrated GPU | Windows, DirectML | Works from 0.3.3 on ([stashnet#31](https://github.com/evolite/stashnet/issues/31)) |
| AMD Radeon | Windows, DirectML | Not tested yet |
| None (GitHub's Windows runners) | Windows | Every release: the `.exe` starts, falls back to the CPU with the warning, and answers faces, search and text |

**Have an AMD card on Windows?** Start `stashnet-ml.exe`, run a search in StashNet, and [open an issue](https://github.com/evolite/stashnet/issues) with your card, its driver version, the stashnet-ml version and the `Loaded ... on ...` lines from the log. It helps whether it works or not.

## Containers

Built from this repository; not published.

| File | Runs on |
|---|---|
| `packaging/Containerfile` | CPU |
| `packaging/Containerfile.rocm` | AMD GPUs with ROCm (MIGraphX); OCR on the CPU |

```
podman build -f packaging/Containerfile.rocm -t stashnet-ml:rocm .
podman run -d --name stashnet-ml --device /dev/kfd --device /dev/dri --group-add keep-groups \
  -p 127.0.0.1:3003:3003 -v stashnet-ml-models:/models stashnet-ml:rocm
```

The ROCm image is built on Immich ML's ROCm image (pinned by digest) for its onnxruntime with MIGraphX. MIGraphX compiles each model for each input shape (up to a few minutes and several GB of memory each) and keeps the result in `/models/migraphx`. At start, the container compiles every GPU model in the background, so requests don't wait; the first start takes 10-20 minutes, later ones seconds. Faces run in batches of 8 (padded), so each model has one compiled shape. OCR's input size changes with every picture, so OCR runs on the CPU. Optional models compile once downloaded: `--download` fetches them.

## Models

The first start downloads the models (about 1 GB) from Hugging Face, and the OCR model (21 MB) from ModelScope (or, if that fails, from this project's releases), into:

- Windows: `%LOCALAPPDATA%\stashnet-ml\models`
- macOS: `~/Library/Application Support/stashnet-ml/models`
- Linux: `~/.local/share/stashnet-ml/models`

Each file is checked against a pinned SHA-256.

## Options

```
stashnet-ml [--host 127.0.0.1] [--port 3003] [--models-dir DIR] [--device auto|gpu|cpu] [--model-ttl 300] [--download] [--verify] [--verbose]
```

- `--host 0.0.0.0` lets clients in Docker or on other machines connect. There is no login, so keep the port off the internet.
- `--models-dir` can point at an existing Immich ML cache folder; nothing is downloaded again.
- `--download` only downloads the models, then exits. `--verify` checks the model files against their pinned SHA-256.
- `--device cpu` (or `STASHNET_ML_DEVICE=cpu`) ignores the GPU. `--device gpu` stops with an error if this build has no GPU provider; a GPU that fails to start still falls back to the CPU, with the warning above.
- `--model-ttl` (or `STASHNET_ML_MODEL_TTL`; Immich ML's `MACHINE_LEARNING_MODEL_TTL` works too) unloads a model after that many seconds without a call, to give its memory back. The default is 300, as in Immich ML. The next call loads it again, which takes a few seconds. `0` keeps the models loaded.

## Start with the computer

**Windows:** Task Scheduler → Create Basic Task → "When I log on" → Start a program → `stashnet-ml.exe`. Or put a shortcut to it in `shell:startup`.

**macOS:** save as `~/Library/LaunchAgents/stashnet-ml.plist`, then `launchctl load ~/Library/LaunchAgents/stashnet-ml.plist`:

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

**Linux:** save as `~/.config/systemd/user/stashnet-ml.service`, then `systemctl --user enable --now stashnet-ml`:

```ini
[Unit]
Description=stashnet-ml

[Service]
ExecStart=%h/.local/bin/stashnet-ml
Restart=on-failure

[Install]
WantedBy=default.target
```

## Connect a client

Point the client at `http://localhost:3003` where it asks for an Immich ML address. From Docker or another machine, use `http://<this machine's address>:3003` and start stashnet-ml with `--host 0.0.0.0`.

**StashNet:** Stash → **Settings → Tools → StashNet → General → ML server address**.

## Troubleshooting

**Port 3003 is in use** (for example by Immich ML): `stashnet-ml --port 3103`, and use `http://localhost:3103`.

**It runs on the CPU although there's a GPU.** The log shows `... couldn't start, so the models run on the CPU`. On Windows, update the graphics driver.

**It exits without a message on Windows** (seen with integrated GPUs under many requests). Update to 0.3.3 or later. If it still exits, start it with `--device cpu` and [open an issue](https://github.com/evolite/stashnet/issues) with the GPU and the "Application Error" entry from Windows Event Viewer.

**Immich ML's models are already on disk:** `--models-dir <Immich ML cache folder>` uses them.
