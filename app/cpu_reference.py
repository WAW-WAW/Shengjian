"""Offline reference transcription for the native Windows speech worker."""
from math import gcd
from pathlib import Path
import re
import sys
from threading import Lock
import types


FEATURE_RATE = 16000
MAX_REFERENCE_SECONDS = 30

class ReferenceTranscriptionError(ValueError):
    """The user can supply a transcript, or use a clearer reference."""


class LocalEncoding:
    """Use the compatible local tokenizers JSON in OpenAI Whisper's tokenizer."""

    _timestamps = {f"<|{i * 0.02:.2f}|>": 50364 + i for i in range(1501)}
    _timestamps["<|nospeech|>"] = 50362  # named <|nocaptions|> in this JSON

    def __init__(self, filename):
        from tokenizers import Tokenizer

        self.model = Tokenizer.from_file(str(filename))
        self.special_tokens_set = {
            token.content for token in self.model.get_added_tokens_decoder().values()
            if token.special and token.content != "<|nocaptions|>"
        } | set(self._timestamps)
        self.eot_token = self.encode_single_token("<|endoftext|>")
        expected = {"<|endoftext|>": 50257, "<|startoftranscript|>": 50258, "<|zh|>": 50260,
                    "<|translate|>": 50358, "<|transcribe|>": 50359, "<|0.00|>": 50364}
        if any(self.encode_single_token(name) != token for name, token in expected.items()):
            raise ValueError("本机离线语音识别分词表版本不匹配。")

    def encode_single_token(self, text):
        return self._timestamps.get(text, self.model.token_to_id(text))

    def encode(self, text, **kwargs):
        return self.model.encode(text, add_special_tokens=False).ids

    def decode(self, ids, **kwargs):
        parts = []
        ordinary = []
        for token in ids:
            if token < 50364:
                ordinary.append(token)
            else:
                parts.append(self.model.decode(ordinary, skip_special_tokens=False))
                parts.append(f"<|{(token - 50364) * 0.02:.2f}|>")
                ordinary.clear()
        parts.append(self.model.decode(ordinary, skip_special_tokens=False))
        return "".join(parts)


def simplified_chinese(text):
    """Convert recognition spelling with the installed system locale."""
    if sys.platform != "win32":
        return text
    import ctypes

    mapping = ctypes.windll.kernel32.LCMapStringEx
    mapping.argtypes = (ctypes.c_wchar_p, ctypes.c_uint, ctypes.c_wchar_p, ctypes.c_int,
                        ctypes.c_wchar_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ssize_t)
    mapping.restype = ctypes.c_int
    flag = 0x02000000  # LCMAP_SIMPLIFIED_CHINESE
    required = mapping("zh-CN", flag, text, -1, None, 0, None, None, 0)
    if not required:
        return text
    destination = ctypes.create_unicode_buffer(required)
    count = mapping("zh-CN", flag, text, -1, destination, required, None, None, 0)
    return destination.value.replace("麽", "么") if count else text


class ReferenceTranscriber:
    def __init__(self, config):
        self.model_path = Path(config["whisper_model"])
        self.support_path = Path(config["whisper_support"])
        self.tokenizer_path = Path(config["whisper_tokenizer"])
        self.threads = config.get("whisper_threads", 3)
        if type(self.threads) is not int or not 1 <= self.threads <= 4:
            raise ValueError("离线语音识别线程数应为 1–4。")
        self._loaded = None
        self._lock = Lock()

    def _load(self):
        if self._loaded is not None:
            return self._loaded
        if not self.model_path.is_file() or not self.tokenizer_path.is_file():
            raise ReferenceTranscriptionError("离线转写模型当前不可用。可填写参考录音转写后重试。")
        if not (self.support_path / "whisper/__init__.py").is_file():
            raise ReferenceTranscriptionError("离线转写组件当前不可用。可填写参考录音转写后重试。")
        sys.path.append(str(self.support_path))
        # Native packages on this PC include Torch and tokenizers. OpenAI
        # Whisper imports these optional modules even when word alignment is off.
        stubs = {
            "numba": {"jit": lambda **options: lambda function: function},
            "tiktoken": {"Encoding": object},
        }
        for name, attributes in stubs.items():
            if name not in sys.modules:
                module = types.ModuleType(name)
                module.__dict__.update(attributes)
                sys.modules[name] = module
        import torch
        import whisper
        from whisper import tokenizer

        torch.set_num_threads(self.threads)
        encoding = LocalEncoding(self.tokenizer_path)
        tokenizer.get_encoding = lambda name, num_languages: encoding
        model = whisper.load_model(str(self.model_path), device="cpu")
        self._loaded = torch.inference_mode, model
        return self._loaded

    def transcribe(self, path):
        import wave
        from audio_reference import MAX_REFERENCE_BYTES, decode_reference

        try:
            with Path(path).open("rb") as source:
                audio, rate = decode_reference(source.read(MAX_REFERENCE_BYTES + 1))
        except (OSError, ValueError, EOFError, wave.Error) as exc:
            raise ReferenceTranscriptionError("无法读取参考 WAV。请重新导入。") from exc
        return self.transcribe_audio(audio, rate)

    def transcribe_audio(self, samples, rate):
        import numpy as np
        from scipy.signal import resample_poly

        samples = np.asarray(samples, dtype=np.float32)
        if samples.ndim == 2 and samples.shape[1] in (1, 2):
            samples = samples.mean(axis=1)
        if (samples.ndim != 1 or not 8000 <= rate <= 192000
                or not rate / 2 <= len(samples) <= MAX_REFERENCE_SECONDS * rate
                or not np.isfinite(samples).all()):
            raise ReferenceTranscriptionError("参考录音不适合离线转写。请换一段普通话人声。")
        if np.max(np.abs(samples)) < 1 / 32768:
            raise ReferenceTranscriptionError("未检测到参考声音。请换一段含人声的录音。")
        if rate != FEATURE_RATE:
            divider = gcd(FEATURE_RATE, rate)
            samples = resample_poly(samples, FEATURE_RATE // divider, rate // divider)
        with self._lock:
            inference_mode, model = self._load()
            with inference_mode():
                output = model.transcribe(samples, language="zh", task="transcribe", fp16=False,
                                          temperature=0.0, beam_size=3, condition_on_previous_text=False)
        text = simplified_chinese(re.sub(r"\s+", "", output["text"])).strip("，。！？")
        if not re.search(r"[\u3400-\u9fff]", text):
            raise ReferenceTranscriptionError("没有可靠识别到普通话。请填写参考录音的原话，或换一段清晰人声。")
        return text + "。"
