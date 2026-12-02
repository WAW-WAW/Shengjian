"""Windows reference frontend for the native, single-user CosyVoice3 experiment."""
import json
import math
import os
from pathlib import Path
import wave

import numpy as np
from tokenizers import Regex, Tokenizer, models, normalizers, pre_tokenizers
import torch
from torch.nn import functional as F


PREFIX = "You are a helpful assistant.<|endofprompt|>"
QWEN_SPLIT = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"


def text_tokenizer(model_dir):
    base = Path(model_dir) / "CosyVoice-BlankEN"
    model = models.BPE.from_file(str(base / "vocab.json"), str(base / "merges.txt"))
    tokenizer = Tokenizer(model)
    tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(QWEN_SPLIT), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    specials = json.loads(Path(__file__).with_name("cosy_special_tokens.json").read_bytes())
    tokenizer.add_special_tokens(["<|endoftext|>"] + specials)
    if tokenizer.token_to_id("<|endofprompt|>") != 151646:
        raise ValueError("CosyVoice3 text tokenizer/token map mismatch")
    return tokenizer


def pcm16(path):
    with wave.open(str(path), "rb") as wav:
        channels, width, rate, frames = wav.getparams()[:4]
        if width != 2 or channels not in (1, 2) or not 0 < frames <= 30 * rate:
            raise ValueError("The pilot accepts PCM16 mono/stereo WAV up to 30 seconds")
        if rate not in (8000, 16000, 22050, 24000, 32000, 44100, 48000, 96000):
            raise ValueError("Convert to standard-rate PCM16 WAV before conditioning")
        raw = wav.readframes(frames)
    if len(raw) != 2 * frames * channels:
        raise ValueError("Incomplete reference WAV")
    samples = np.frombuffer(raw, "<i2").astype(np.float32).reshape(-1, channels)
    return torch.from_numpy(samples.mean(axis=1, dtype=np.float32) / 32768.0), rate


def resample(waveform, rate, dest):
    """Default torchaudio Hann-windowed six-crossing sinc interpolation."""
    if rate == dest:
        return waveform
    gcd = math.gcd(rate, dest)
    down, up = rate // gcd, dest // gcd
    cutoff = min(up, down) * 0.99
    width = math.ceil(6 * down / cutoff)
    base = torch.arange(-width, width + down, dtype=waveform.dtype)[None, None] / down
    offset = torch.arange(0, -up, -1, dtype=waveform.dtype)[:, None, None] / up
    t = ((base + offset) * cutoff).clamp(-6, 6)
    window = torch.cos(t * math.pi / 6 / 2).square()
    angle = t * math.pi
    kernel = torch.where(angle == 0, 1.0, torch.sin(angle) / angle) * (window * (cutoff / down))
    y = F.conv1d(F.pad(waveform[None,None], (width, width + down)), kernel, stride=down)
    return y.transpose(1, 2).reshape(-1)[:math.ceil(len(waveform) * up / down)]


def slaney_filter(rate, size, bands):
    """Area-normalized triangular Mel filters, using Slaney's frequency scale."""
    log_step = math.log(6.4) / 27.0
    top = 15.0 + math.log((rate / 2) / 1000.0) / log_step
    mel_edges = np.linspace(0, top, bands + 2)
    edges = mel_edges * (200 / 3)
    log_region = mel_edges >= 15.0
    edges[log_region] = 1000 * np.exp(log_step * (mel_edges[log_region] - 15))
    widths = np.diff(edges)
    ramps = edges[:, None] - np.fft.rfftfreq(size, 1 / rate)[None, :]
    weights = np.maximum(0, np.minimum(-ramps[:-2] / widths[:-1, None], ramps[2:] / widths[1:, None])).astype(np.float32)
    weights *= (2 / (edges[2:] - edges[:-2]))[:, None]
    return torch.from_numpy(weights)


def whisper_features(audio):
    spectrum = torch.stft(audio, 400, hop_length=160, window=torch.hann_window(400), return_complex=True)
    mel = slaney_filter(16000, 400, 128) @ spectrum[..., :-1].abs().square()
    logmel = mel.clamp_min(1e-10).log10()
    return ((torch.maximum(logmel, logmel.max()-8.0) + 4.0) / 4.0).unsqueeze(0)


def prompt_mel(audio):
    padded = F.pad(audio.reshape(1, 1, -1), (720,720), mode="reflect").reshape(1, -1)
    spec = torch.stft(padded, 1920, hop_length=480, window=torch.hann_window(1920),
                      center=False, return_complex=True)
    mag = (torch.view_as_real(spec).square().sum(-1) + 1e-9).sqrt()
    mel = (slaney_filter(24000, 1920, 80) @ mag).clamp_min(1e-5).log()
    return mel.transpose(1, 2).contiguous()


def speaker_fbank(audio):
    """Kaldi 25 ms/10 ms Povey-window fbank used by CAMPPlus."""
    frames = audio.unfold(0, 400, 160)
    centered = frames - frames.mean(1, keepdim=True)
    previous = F.pad(centered.unsqueeze(0), (1,0), mode="replicate").squeeze(0)[:, :-1]
    frames = (centered - 0.97 * previous) * torch.hann_window(400, periodic=False).pow(.85)
    power = torch.fft.rfft(F.pad(frames, (0,112))).abs().square()
    low = 1127.0 * math.log(1 + 20.0/700.0)
    high = 1127.0 * math.log(1 + 8000.0/700.0)
    step = (high-low)/81
    index = torch.arange(80).unsqueeze(1)
    left, center, right = [low+(index+offset)*step for offset in (0,1,2)]
    bins = 1127.0*(1.0+torch.arange(256)*(16000.0/512)/700.0).log()
    weight = torch.minimum((bins-left)/(center-left), (right-bins)/(right-center)).clamp_min(0)
    mel = (power @ F.pad(weight,(0,1)).T).clamp_min(torch.finfo(torch.float32).eps).log()
    return (mel-mel.mean(dim=0, keepdim=True)).unsqueeze(0)


class NativeFront:
    def __init__(self, model_dir, provider="cpu"):
        folder = Path(model_dir)
        import onnxruntime as ort
        if provider not in ("cpu","cuda"):
            raise ValueError("Use cpu or cuda as the speech-tokenizer execution provider")
        if provider == "cuda" and os.name == "nt":
            # Use the DLL set packaged with this Windows interpreter, not a global CUDA install.
            torch_lib = Path(torch.__file__).resolve().parent / "lib"
            self._dll_directory = os.add_dll_directory(str(torch_lib))
            ort.preload_dlls(cuda=True, cudnn=True, msvc=False, directory=str(torch_lib))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        # The baseline CAMPPlus session is deliberately on CPU.
        self.speaker = ort.InferenceSession(str(folder/"campplus.onnx"), options, providers=["CPUExecutionProvider"])
        providers = (["CPUExecutionProvider"] if provider=="cpu" else
                     [("CUDAExecutionProvider", {"cudnn_conv_algo_search":"HEURISTIC"}), "CPUExecutionProvider"])
        self.speech = ort.InferenceSession(str(folder/"speech_tokenizer_v3.onnx"), options, providers=providers)
        if provider == "cuda" and self.speech.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError("CUDA execution provider did not initialize for the speech tokenizer")

    @torch.inference_mode()
    def reference(self, samples, rate):
        wav = torch.as_tensor(samples, dtype=torch.float32)
        if wav.ndim == 2:
            wav = wav.mean(dim=1)
        # The UI accepts PCM reference rates up to 192 kHz. Bound the sinc
        # kernel size for unusual rates while preserving standard-rate parity.
        if rate not in (8000,16000,22050,24000,32000,44100,48000,96000,192000):
            from scipy.signal import resample_poly
            divisor = math.gcd(rate,24000)
            wav = torch.from_numpy(resample_poly(wav.numpy(),24000//divisor,rate//divisor))
            rate = 24000
        audio16 = resample(wav,rate,16000)
        features = whisper_features(audio16).numpy()
        names = [meta.name for meta in self.speech.get_inputs()]
        encoded = self.speech.run(None, {names[0]:features, names[1]:np.array([features.shape[2]], np.int32)})[0]
        tokens = torch.from_numpy(encoded.astype(np.int32)).reshape(1,-1)
        mel = prompt_mel(resample(wav,rate,24000))
        spk = self.speaker.run(None,{self.speaker.get_inputs()[0].name:speaker_fbank(audio16).numpy()})[0]
        usable = min(tokens.shape[1],mel.shape[1]//2)
        if not usable or spk.size!=192 or not np.isfinite(spk).all() or not torch.isfinite(mel).all():
            raise ValueError("Invalid reference conditioning")
        return {"llm_prompt_speech_token":tokens,
                "flow_prompt_speech_token":tokens[:,:usable].contiguous(),
                "flow_prompt_speech_feat":mel[:,:2*usable].contiguous(),
                "flow_embedding":torch.from_numpy(spk).reshape(1,192)}
