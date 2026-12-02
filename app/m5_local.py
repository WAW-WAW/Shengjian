"""Local PCM decoding and compatibility with the installed Windows M5 runtime."""
from collections import OrderedDict
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import re
import sys
import types
import wave

import numpy as np


MAX_REFERENCE_BYTES = 20 * 1024 * 1024
REFERENCE_CACHE = 8
CONTROL = re.compile(r"<\|[^>\n]*\|>")


def decode_reference(raw):
    if len(raw) > MAX_REFERENCE_BYTES:
        raise ValueError("Reference exceeds the input limit")
    with wave.open(BytesIO(raw), "rb") as source:
        rate = source.getframerate()
        width = source.getsampwidth()
        channels = source.getnchannels()
        frames = source.getnframes()
        if not 8000 <= rate <= 192000 or not rate // 2 <= frames <= 30 * rate:
            raise ValueError("Unsupported reference length or sample rate")
        if width not in (1, 2, 3, 4) or channels not in (1, 2):
            raise ValueError("Unsupported reference PCM format")
        data = source.readframes(frames)
    if len(data) != frames * channels * width:
        raise ValueError("Incomplete reference PCM")
    if width == 1:
        pcm = np.frombuffer(data, dtype="u1").astype(np.float32) - 128
    elif width == 3:
        byte = np.frombuffer(data, dtype="u1").reshape(-1, 3).astype(np.int32)
        value = byte[:, 0] | byte[:, 1] << 8 | byte[:, 2] << 16
        pcm = ((value ^ 0x800000) - 0x800000).astype(np.float32)
    else:
        pcm = np.frombuffer(data, dtype=f"<i{width}").astype(np.float32)
    pcm /= float(1 << (8 * width - 1))
    if not pcm.any():
        raise ValueError("Reference is silent")
    return (pcm if channels == 1 else pcm.reshape(-1, channels)), rate


def text_only(text, **_kwargs):
    if not isinstance(text, str) or not text.strip() or CONTROL.search(text):
        raise ValueError("Invalid target transcript")
    return text.strip()


def local_only(*_args, **_kwargs):
    raise RuntimeError("Only the installed offline model is supported")


def pcm_from_array(source, dtype="float32"):
    # The upstream reader resamples and normalizes in place. A copy keeps the
    # same decoded reference usable across segments and keeps the cache stable.
    pcm, rate = source
    return pcm.astype(dtype, copy=True), rate


def install_shim(name, **attributes):
    shim = types.ModuleType(name)
    shim.__dict__.update(attributes)
    sys.modules[name] = shim


def load_model(config):
    runtime = Path(config["m5_runtime"]).resolve(strict=True)
    tokenizer = Path(config["tokenizers_root"]).resolve(strict=True)
    if not (runtime / "infer_onnx.py").is_file() or not (runtime / "model").is_dir():
        raise ValueError("The installed M5 runtime is missing")
    threads = config.get("threads", 4)
    if type(threads) is not int or not 1 <= threads <= 8:
        raise ValueError("Invalid CPU thread count")
    os.environ.update(
        CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false",
        OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS=str(threads),
    )
    sys.path[:0] = [str(tokenizer), str(runtime)]
    install_shim("soundfile", read=pcm_from_array)
    install_shim("huggingface_hub", snapshot_download=local_only)
    install_shim("text_normalization", normalize_text=text_only)

    import onnxruntime as ort
    from infer_onnx import M5Onnx

    ort.disable_telemetry_events()
    model = M5Onnx(str(runtime / "model"), device="cpu", threads=threads,
                  codec_mode="cached", local_files_only=True)
    if len(model.session_providers) != 4 or any(
        providers != ["CPUExecutionProvider"] for providers in model.session_providers.values()
    ):
        raise RuntimeError("M5 must use the native CPU provider")
    if model.sample_rate != 24000:
        raise RuntimeError("Expected a 24 kHz model")
    add_encoder_cache(model)
    return model


def add_encoder_cache(model):
    original = model.encode_reference
    cached = OrderedDict()

    def encode(audio):
        key = sha256(audio).digest()
        if key in cached:
            cached.move_to_end(key)
        else:
            cached[key] = original(audio)
            if len(cached) > REFERENCE_CACHE:
                cached.popitem(last=False)
        return cached[key]

    model.encode_reference = encode
