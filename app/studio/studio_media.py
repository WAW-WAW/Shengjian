"""Bounded, local reference decoding and final audio export with Windows FFmpeg."""
from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import threading
import wave

from .studio_input import decode_reference_base64, validate_reference_wav


PCM_RATE = 24000
MAX_CLIP_START = 3600
MAX_CLIP_SECONDS = 30
MAX_EXPORT_SECONDS = 600
MAX_OUTPUT_BYTES = 64 * 1024 * 1024
DECODE_LIMIT_BYTES = 2 * 1024 * 1024

DEMUXERS = {
    "wav": "wav", "mp3": "mp3", "flac": "flac",
    "m4a": "mov", "m4b": "mov", "aac": "aac",
    "ogg": "ogg", "oga": "ogg", "opus": "ogg",
    "aif": "aiff", "aiff": "aiff", "wma": "asf",
}

# Label, media type, encoder options, forced output container.
EXPORTS = {
    "wav": ("WAV", "audio/wav", (), "wav"),
    "flac": ("FLAC", "audio/flac", ("-c:a", "flac"), "flac"),
    "mp3": ("MP3", "audio/mpeg", ("-c:a", "libmp3lame", "-q:a", "2"), "mp3"),
    "m4a": ("M4A / AAC", "audio/mp4", ("-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart"), "ipod"),
    "ogg": ("OGG / Vorbis", "audio/ogg", ("-c:a", "libvorbis", "-q:a", "5"), "ogg"),
    "opus": ("Opus", "audio/ogg", ("-c:a", "libopus", "-b:a", "80k"), "opus"),
    "aiff": ("AIFF", "audio/aiff", ("-c:a", "pcm_s16be"), "aiff"),
    "wma": ("WMA", "audio/x-ms-wma", ("-c:a", "wmav2", "-b:a", "96k"), "asf"),
}


class MediaBusy(RuntimeError):
    """A second conversion would exceed the local background work budget."""


class ExportError(ValueError):
    """A known export failed to produce a complete output."""


def audio_formats(media):
    selected = EXPORTS if media else {"wav": EXPORTS["wav"]}
    return {"imports": list(DEMUXERS) if media else ["wav"],
            "exports": [{"id": key, "label": info[0]} for key, info in selected.items()]}


def clip_spec(payload):
    keys = ("clip_start_seconds", "clip_duration_seconds")
    if not any(key in payload for key in keys):
        return None
    start, duration = (payload.get(key) for key in keys)
    if not (all(type(value) in (int, float) for value in (start, duration))
            and 0 <= start <= MAX_CLIP_START and 0.5 <= duration <= MAX_CLIP_SECONDS):
        raise ValueError("截取时请填写 0–3600 秒的开始位置和 0.5–30 秒的片段长度。")
    return start, duration


def filename_extension(filename):
    return Path(filename.replace(chr(92), "/").rsplit("/", 1)[-1]).suffix.casefold().lstrip(".")


class StudioMedia:
    def __init__(self, ffmpeg, scratch):
        self.ffmpeg = Path(ffmpeg).resolve(strict=True)
        self.scratch = Path(scratch).resolve(strict=True)
        if not self.ffmpeg.is_file() or not self.scratch.is_dir():
            raise ValueError("本机音频转换组件不可用。")
        self.slot = threading.BoundedSemaphore(1)

    @contextmanager
    def _conversion(self):
        if not self.slot.acquire(blocking=False):
            raise MediaBusy("本机正在转换音频，请稍后再试。")
        try:
            yield
        finally:
            self.slot.release()

    def _ffmpeg(self, arguments, cwd, timeout):
        try:
            result = subprocess.run(
                [str(self.ffmpeg), "-hide_banner", "-loglevel", "error",
                 "-nostdin", "-n", "-max_alloc", str(128 * 1024 * 1024),
                 "-filter_threads", "1", *arguments],
                cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                env=dict(os.environ, TMP=str(cwd), TEMP=str(cwd), TMPDIR=str(cwd)),
                timeout=timeout, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            return result.returncode == 0
        except subprocess.TimeoutExpired:
            return False

    def read_reference(self, encoded, extension, clip=None):
        format_name = DEMUXERS.get(extension)
        if format_name is None:
            raise ValueError("请选择 WAV、MP3、FLAC、M4A、AAC、OGG、Opus、AIFF 或 WMA 音频。")
        raw = decode_reference_base64(encoded, description="参考音频")
        if format_name == "wav" and clip is None:
            return validate_reference_wav(raw)
        with self._conversion(), TemporaryDirectory(prefix="studio-media-", dir=self.scratch) as folder:
            temporary = Path(folder)
            source = temporary / "source"
            decoded = temporary / "reference.wav"
            source.write_bytes(raw)
            seek = ("-ss", f"{clip[0]:.9f}") if clip else ()
            # MOV data references can point to additional local files.
            options = ("-enable_drefs", "0", "-use_absolute_path", "0") if format_name == "mov" else ()
            # A short guard band lets the existing WAV validator reject long
            # references instead of silently cutting the first thirty seconds.
            duration = clip[1] if clip else MAX_CLIP_SECONDS + 0.125
            command = [
                "-protocol_whitelist", "file,pipe", "-f", format_name, *options, *seek, "-threads", "1",
                "-i", str(source), "-t", f"{duration:.9f}", "-map", "0:a:0",
                "-vn", "-sn", "-dn", "-map_metadata", "-1", "-map_chapters", "-1",
                "-ac", "1", "-ar", str(PCM_RATE), "-c:a", "pcm_s16le",
                "-fs", str(DECODE_LIMIT_BYTES), "-f", "wav", str(decoded),
            ]
            if not self._ffmpeg(command, temporary, 35):
                raise ValueError("录音解码失败。请确认文件格式与扩展名一致，且能正常播放。")
            if not decoded.is_file() or decoded.stat().st_size >= DECODE_LIMIT_BYTES:
                raise ValueError("无法读出有效的录音片段。请核对开始位置和片段长度。")
            checked = validate_reference_wav(decoded.read_bytes())
            channels, width, rate, frames, *_ = checked[1]
            if (channels, width, rate) != (1, 2, PCM_RATE):
                raise ValueError("录音转换后的采样格式无效。")
            if clip and frames < (clip[1] - 0.03) * rate:
                raise ValueError("录音在所选片段结束前已播放完。请缩短片段或提前开始位置。")
            return checked

    @contextmanager
    def export(self, source, extension):
        _, media_type, encoder, container = EXPORTS[extension]
        with TemporaryDirectory(prefix="studio-media-", dir=self.scratch) as folder:
            temporary = Path(folder)
            source_path = temporary / "speech.wav"
            target_path = temporary / ("speech." + extension)
            with self._conversion():
                size = source.seek(0, 2)
                source.seek(0)
                if not 0 < size < MAX_OUTPUT_BYTES:
                    raise ExportError("成品音频超出转换大小限制。")
                try:
                    with wave.open(source, "rb") as audio:
                        channels, width, rate, frames, *_ = audio.getparams()
                        if not (channels == 1 and width == 2 and rate == PCM_RATE
                                and 0 < frames <= MAX_EXPORT_SECONDS * rate
                                and frames * channels * width <= size - 44):
                            raise ExportError("成品音频的采样格式或时长不受支持。")
                except (wave.Error, EOFError) as exc:
                    raise ExportError("成品 WAV 无法读取。") from exc
                source.seek(0)
                with source_path.open("xb") as output:
                    shutil.copyfileobj(source, output, length=65536)
                command = [
                    "-protocol_whitelist", "file,pipe", "-f", "wav", "-threads", "1",
                    "-i", str(source_path), "-map", "0:a:0", "-vn", "-sn", "-dn",
                    "-map_metadata", "-1", "-map_chapters", "-1", *encoder,
                    "-fs", str(MAX_OUTPUT_BYTES), "-f", container, str(target_path),
                ]
                if not self._ffmpeg(command, temporary, 70):
                    raise ExportError("转换成品失败。请重试，或直接保存 WAV。")
                if not target_path.is_file() or not 0 < target_path.stat().st_size < MAX_OUTPUT_BYTES:
                    raise ExportError("转换结果无效。请重试，或直接保存 WAV。")
            yield target_path, media_type
