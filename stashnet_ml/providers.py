"""Which onnxruntime execution providers to use: a GPU one when this build has it, else the CPU."""

import os

GPU_PROVIDERS = ("CUDAExecutionProvider", "DmlExecutionProvider", "CoreMLExecutionProvider")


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
