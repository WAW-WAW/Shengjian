"""Decode bounded, user-supplied PCM for the speech model and reference transcription."""
from io import BytesIO
import re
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
