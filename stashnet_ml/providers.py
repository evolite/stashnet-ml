"""Which onnxruntime execution providers to use: a GPU one when this build has it, else the CPU."""

import os
from pathlib import Path

GPU_PROVIDERS = (
    "CUDAExecutionProvider",
    "MIGraphXExecutionProvider",
    "DmlExecutionProvider",
    "CoreMLExecutionProvider",
)
MIGRAPHX = "MIGraphXExecutionProvider"


def pick_providers(device=None):
    import onnxruntime as ort

    device = (device or os.environ.get("STASHNET_ML_DEVICE") or "auto").lower()
    if device == "cpu":
        return ["CPUExecutionProvider"]
    available = ort.get_available_providers()
    gpu = [p for p in GPU_PROVIDERS if p in available]
    if device == "gpu" and not gpu:
        raise SystemExit(f"No GPU provider in this onnxruntime build (it has {', '.join(available)})")
    return gpu[:1] + ["CPUExecutionProvider"]


def session_options(providers):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.log_severity_level = 3
    if "DmlExecutionProvider" in providers:
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return options


def provider_config(providers, cache_dir):
    """The providers with their options: MIGraphX keeps compiled models in cache_dir, so it compiles each only once."""
    if MIGRAPHX not in providers:
        return providers
    Path(cache_dir).mkdir(
        parents=True, exist_ok=True
    )  # MIGraphX doesn't make it, and fails the call when it can't save
    return [(p, {"migraphx_model_cache_dir": str(cache_dir)}) if p == MIGRAPHX else p for p in providers]


# Batch sizes MIGraphX runs at. One: onnxruntime keeps one compiled program per session, and a change of size swaps
# it from the disk cache (about 1 s). Padding 1 face to 8 costs a few ms; more than 8 run in steps of 8.
BATCH_SIZES = (8,)


def padded_size(n):
    """The batch size to run n inputs at: the smallest of BATCH_SIZES that holds them, or the largest (in steps)."""
    return next((size for size in BATCH_SIZES if size >= n), BATCH_SIZES[-1])


def providers_for(task, providers):
    """OCR runs on the CPU next to MIGraphX: its input sizes change with every picture, and MIGraphX would compile the
    model again for each (minutes). On the CPU its results also match Immich ML's CPU build exactly."""
    if task == "ocr" and MIGRAPHX in providers:
        return ["CPUExecutionProvider"]
    return providers
