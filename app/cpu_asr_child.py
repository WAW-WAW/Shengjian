"""Run offline reference transcription in a private process attached by pipes."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cpu_reference import ReferenceTranscriber


def run(config):
    import torch

    # Whisper checks CUDA even for an explicitly CPU model, solely to warn
    # that the model could run on a GPU. This worker owns no GPU device.
    torch.cuda.is_available = lambda: False
    source = sys.stdin.buffer
    wire = sys.stdout.buffer
    # Keep dependency progress/error output away from the response protocol.
    sys.stdout = sys.stderr
    transcriber = ReferenceTranscriber(json.loads(config.read_bytes()))
    while header := source.readline(1024):
        request = json.loads(header)
        channels, rate, frames = (request[key] for key in ("channels", "rate", "frames"))
        if (channels not in (1, 2) or not 8000 <= rate <= 192000
                or not 0 < frames <= 30 * rate):
            raise ValueError("Invalid attached reference audio")
        length = frames * channels * 4
        payload = source.read(length)
        if len(payload) != length:
            raise EOFError("Truncated attached reference audio")
        samples = np.frombuffer(payload, dtype="<f4")
        if channels != 1:
            samples = samples.reshape((-1, channels))
        try:
            response = {"transcript": transcriber.transcribe_audio(samples, rate)}
        except Exception as exc:
            print("Reference transcription unavailable:", type(exc).__name__, file=sys.stderr, flush=True)
            response = {"error": "transcription_failed"}
        wire.write((json.dumps(response, ensure_ascii=False) + "\n").encode("utf8"))
        wire.flush()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    run(parser.parse_args().config)
