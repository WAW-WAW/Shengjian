"""Reference audio and Mandarin input policy for the local workbench."""
import base64
import io
from math import log10
import re
from struct import Struct
import wave

from .mandarin_reading import INPUT_SYMBOLS, reading_units


MAX_WAV = 20 * 1024 * 1024
MAX_REFERENCE_SECONDS = 30
_CHUNK_HEADER = Struct("<4sI")
_PCM_FORMAT = Struct("<HHIIHH")
_EXTENSION = Struct("<HHI16s")
_PCM_SUBTYPE = bytes.fromhex("0100000000001000800000aa00389b71")
_FORMAT_MESSAGE = "请使用 1 或 2 声道、8–192 kHz、8/16/24/32 位的未压缩 PCM WAV。"


class ReferenceTooLarge(ValueError):
    """The incoming reference exceeds the byte limit."""


SPOKEN = re.compile(r"[A-Za-z0-9\u3007\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0002a6df\U0002a700-\U0002b73f\U0002b740-\U0002b81f\U0002b820-\U0002ceaf\U0002ceb0-\U0002ebef\U0002ebf0-\U0002ee5f\U0002f800-\U0002fa1f\U00030000-\U0003134f\U00031350-\U000323af]")
PUNCTUATION = " ，、,.;；：:。！？!?“”‘’「」『』（）()《》〈〉【】[]—…·-'\u0022\u3000"
ENDING = re.compile(r"[。！？!?.]+[”’」』）)》〉】\]\u0022']*$")
DECIMAL_POINT = re.compile(r"(?<=[0-9])\.(?=[0-9])")
SENTENCE_BREAK = re.compile(r"[。！？!?.]")
ASCII_TOKEN = re.compile(r"[A-Za-z0-9]+(?:[.,][0-9]+)*")
CLAUSE_BREAK = " ，、,；;：:\u3000"
TRAILING_SENTENCE_MARKS = "。！？!?. ”’」』）)》〉】]\"'\u3000"
MAX_TEXT_COUNT = 1000
MAX_TEXT_CHARS = 4096
MAX_SEGMENT_COUNT = 128
MAX_SEGMENT_CHARS = 256
SEGMENT_LIMIT = 40
GPU_SEGMENT_LIMIT = 100
GPU_SEGMENT_CHARS = 512
TEXT_POLICY = dict(spoken=re.sub(r"\\U([\da-fA-F]{8})", lambda m: "\\u{" + m[1] + "}", SPOKEN.pattern),
                   punctuation=PUNCTUATION + INPUT_SYMBOLS, ending=ENDING.pattern, decimal_point=DECIMAL_POINT.pattern,
                   sentence_break=SENTENCE_BREAK.pattern, limit=MAX_TEXT_COUNT, segment_limit=SEGMENT_LIMIT,
                   max_chars=MAX_TEXT_CHARS, segment_count_limit=MAX_SEGMENT_COUNT)


def validate_text(text):
    """Validate one original short request without changing the engine's input."""
    if not isinstance(text, str) or any(c in text for c in "\r\n\u0085\u2028\u2029"):
        raise ValueError("请输入一行普通话单句，换行处请分次合成。")
    text = text.strip(" \u3000")
    if any(not SPOKEN.fullmatch(c) and c not in PUNCTUATION for c in text):
        raise ValueError("请使用汉字、英文字母、数字和常用标点。")
    count = len(SPOKEN.findall(text))
    if not 1 <= count <= SEGMENT_LIMIT:
        raise ValueError(f"普通话单句限 1–{SEGMENT_LIMIT} 个文字、字母或数字；当前 {count} 个。")
    if SENTENCE_BREAK.search(DECIMAL_POINT.sub("", ENDING.sub("", text))):
        raise ValueError("每次可合成一句。请在句号、问号或感叹号处分次提交。")
    return text


def sentence_pieces(text):
    """Retain sentence punctuation and closing quotes on the sentence they end."""
    decimal_points = {match.start() for match in DECIMAL_POINT.finditer(text)}
    start = 0
    ending = False
    for position, character in enumerate(text):
        if character == "\n":
            yield text[start:position]
            start = position + 1
            ending = False
        elif ending and character not in TRAILING_SENTENCE_MARKS:
            yield text[start:position]
            start = position
            ending = False
        if SENTENCE_BREAK.fullmatch(character) and position not in decimal_points:
            ending = True
    yield text[start:]


def engine_segments(sentence, segment_limit=SEGMENT_LIMIT, *, source_segments=None):
    original = sentence.strip(" \u3000")
    replacements = [] if source_segments is not None else None
    sentence, units = reading_units(original, replacements=replacements)
    def source_boundary(offset):
        # Cuts never bisect a normalized quantity. Offsets after it use its
        # cumulative length difference to recover the user's original spelling.
        return offset + next((delta for end, delta in reversed(replacements) if end <= offset), 0)
    units.extend(match.span() for match in ASCII_TOKEN.finditer(sentence))
    start = 0
    while start < len(sentence):
        spoken = list(SPOKEN.finditer(sentence, start))
        if len(spoken) <= segment_limit:
            if source_segments is not None:
                source_segments.append(original[source_boundary(start):].strip(" \u3000"))
            yield sentence[start:].strip(" \u3000")
            return
        split = spoken[segment_limit].start()
        for left, right in units:
            if left < split < right:
                split = left
                break
        if split <= spoken[0].start():
            raise ValueError(f"一处数字或连续字母的读法超过 {segment_limit} 字，请分开写出希望朗读的内容。")
        preferred = [index + 1 for index in range(spoken[0].start() + 1, split)
                     if sentence[index] in CLAUSE_BREAK
                     and not any(left <= index < right for left, right in units)]
        if preferred:
            split = preferred[-1]
        if source_segments is not None:
            source_segments.append(original[source_boundary(start):source_boundary(split)].strip(" \u3000"))
        yield sentence[start:split].strip(" \u3000")
        start = split


def plan_text(value, *, segment_limit=SEGMENT_LIMIT, max_segment_chars=MAX_SEGMENT_CHARS, source_segments=None):
    """Return the saved manuscript and ordered, bounded model requests."""
    if not isinstance(value, str) or len(value) > MAX_TEXT_CHARS:
        raise ValueError(f"请输入文字。原稿含标点及换行最多 {MAX_TEXT_CHARS} 个字符。")
    text = value.replace("\r\n", "\n").replace("\r", "\n").strip(" \u3000\n")
    if any(not SPOKEN.fullmatch(character) and character not in PUNCTUATION + INPUT_SYMBOLS + "\n" for character in text):
        raise ValueError("请使用汉字、英文字母、数字、常用标点和换行。")
    count = len(SPOKEN.findall(text))
    if not 1 <= count <= MAX_TEXT_COUNT:
        raise ValueError(f"原稿限 1–{MAX_TEXT_COUNT} 个汉字、字母或数字；当前 {count} 个。")
    sentences = []
    leading = ""
    for piece in sentence_pieces(text):
        piece = piece.strip(" \u3000")
        if SPOKEN.search(piece):
            sentences.append(leading + piece)
            leading = ""
        elif sentences:
            sentences[-1] += piece
        else:
            leading += piece
    segments = tuple(segment for sentence in sentences
                     for segment in engine_segments(sentence, segment_limit, source_segments=source_segments))
    if len(segments) > MAX_SEGMENT_COUNT:
        raise ValueError(f"原稿拆成了超过 {MAX_SEGMENT_COUNT} 段。请合并过短的句子，或分为几篇稿件。")
    if any(len(segment) > max_segment_chars for segment in segments):
        raise ValueError("某段文字的空格或标点过多，请整理后再生成。")
    return text, segments


def _parse_pcm_format(raw, offset, size):
    if size < _PCM_FORMAT.size:
        raise ValueError("WAV 格式信息不完整。请重新导出录音。")
    tag, channels, rate, byte_rate, block_align, bits = _PCM_FORMAT.unpack_from(raw, offset)
    if tag == 0xFFFE:
        if size < _PCM_FORMAT.size + _EXTENSION.size:
            raise ValueError("WAV 扩展格式信息不完整。请重新导出录音。")
        extension_size, valid_bits, _, subtype = _EXTENSION.unpack_from(raw, offset + _PCM_FORMAT.size)
        if extension_size < 22 or extension_size > size - 18 or not 1 <= valid_bits <= bits:
            raise ValueError("WAV 扩展格式信息不一致。请重新导出录音。")
        if subtype != _PCM_SUBTYPE:
            raise ValueError(_FORMAT_MESSAGE)
    elif tag != 1:
        raise ValueError(_FORMAT_MESSAGE)
    if channels not in (1, 2) or not 8000 <= rate <= 192000 or bits not in (8, 16, 24, 32):
        raise ValueError(_FORMAT_MESSAGE)
    width = bits // 8
    if block_align != channels * width or byte_rate != rate * block_align:
        raise ValueError("WAV 采样参数不一致。请重新导出录音。")
    return channels, width, rate


def decode_reference_base64(encoded, *, description="参考 WAV"):
    if not isinstance(encoded, str) or not encoded:
        raise ValueError(f"请选择{description}。")
    if len(encoded) > 4 * ((MAX_WAV + 2) // 3):
        raise ReferenceTooLarge(f"{description}超过 20 MiB。")
    try:
        raw = base64.b64decode(encoded, validate=True)
    except ValueError as exc:
        raise ValueError(f"无法读取上传内容。请重新选择{description}。") from exc
    if len(raw) > MAX_WAV:
        raise ReferenceTooLarge(f"{description}超过 20 MiB。")
    return raw


def read_reference_wav(encoded):
    """Validate the complete bounded RIFF/PCM file before writing any reference."""
    return validate_reference_wav(decode_reference_base64(encoded))


def validate_reference_wav(raw):
    """Apply the same bounded PCM format policy to uploaded and saved WAVs."""
    size = len(raw)
    if size > MAX_WAV:
        raise ReferenceTooLarge("参考 WAV 超过 20 MiB。")
    if size < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError("无法读取参考音。" + _FORMAT_MESSAGE)
    if _CHUNK_HEADER.unpack_from(raw)[1] + 8 != size:
        raise ValueError("WAV 大小不符，文件可能没有完整保存。请重新导出。")

    pcm_format = data = None
    offset = 12
    while offset < size:
        if size - offset < _CHUNK_HEADER.size:
            raise ValueError("WAV 数据块头不完整。请重新导出录音。")
        kind, chunk_size = _CHUNK_HEADER.unpack_from(raw, offset)
        start = offset + _CHUNK_HEADER.size
        end = start + chunk_size
        if end > size:
            raise ValueError("WAV 数据块不完整。请重新导出录音。")
        if kind == b"fmt ":
            if pcm_format is not None:
                raise ValueError("WAV 有多个格式数据块。请重新导出录音。")
            pcm_format = _parse_pcm_format(raw, start, chunk_size)
        elif kind == b"data":
            if pcm_format is None or data is not None:
                raise ValueError("WAV 格式与音频数据块次序异常。请重新导出录音。")
            data = start, end
        # Some recorders, including Python's wave writer, omit padding for a
        # final odd-length data chunk. Preserve those complete recordings.
        offset = end + (chunk_size % 2 if end < size else 0)

    if pcm_format is None or data is None:
        raise ValueError("WAV 缺少格式或音频数据。请重新导出录音。")
    channels, width, rate = pcm_format
    start, end = data
    frames, remainder = divmod(end - start, width * channels)
    if remainder:
        raise ValueError("WAV 末尾的采样不完整。请重新导出录音。")
    if frames * 2 < rate:
        raise ValueError("参考录音短于半秒。请提供一段 3–10 秒的单人讲话。")
    if frames > MAX_REFERENCE_SECONDS * rate:
        raise ValueError("参考录音超过 30 秒。请截取一段 3–10 秒的清晰单人讲话。")
    return raw, (channels, width, rate, frames, "NONE", "not compressed"), raw[start:end]


def select_reference(raw, params, pcm, mode, trim, reported_interference):
    channels, width, rate, frames, _, _ = params
    zero_byte = b"\x80" if width == 1 else b"\0"
    frame_bytes = width * channels
    nonzero_bytes = len(pcm.rstrip(zero_byte))
    if not nonzero_bytes:
        raise ValueError("参考录音全为数字静音。请选择含有人声的 WAV。")
    end = (nonzero_bytes + frame_bytes - 1) // frame_bytes
    retained = frames
    if mode == "quality" and trim and frames - end >= 2 * rate:
        retained = min(frames, max(3 * rate, end + (rate + 3) // 4))
        if retained < frames:
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wav:
                wav.setparams(params)
                wav.writeframes(pcm[:retained * frame_bytes])
            raw = buf.getvalue()

    # Limit warning-only measurements to 48k frames, with every channel represented.
    stride = max(1, (retained + 47999) // 48000)
    level = 1 << (8 * width - 1)
    count = peak = clipped = energy = 0
    for frame in range(0, retained, stride):
        for ch in range(channels):
            pos = (frame * channels + ch) * width
            sample = int.from_bytes(pcm[pos:pos + width], "little", signed=width != 1)
            if width == 1:
                sample -= 128
            peak = max(peak, abs(sample))
            energy += sample * sample
            clipped += sample in (-level, level - 1)
            count += 1
    notes = []
    if retained < 3 * rate or retained > 10 * rate:
        notes.append("建议选 3–10 秒连贯的单人讲话。")
    if peak < .03 * level:
        notes.append("录音电平较低。轻声或耳语可保留，请试听确认能听清。")
    if clipped >= max(3, .001 * count):
        notes.append("采样中有较多波峰达到量程，可能削波。若听到失真，请换段录音。")
    broadband = False
    if rate >= 8000 and retained >= rate and peak >= .03 * level:
        # Compare contiguous samples across short windows. Persistent sign changes
        # and stable level flag constant broadband noise, without altering the WAV.
        window = min(rate // 50, 2048)
        mean_levels = []
        noisy = 0
        for start in range(0, retained - window + 1, max(window, retained // 32)):
            previous = 0
            changes = magnitude = 0
            for frame in range(start, start + window):
                pos = frame * frame_bytes
                sample = int.from_bytes(pcm[pos:pos + width], "little", signed=width != 1)
                if width == 1:
                    sample -= 128
                changes += (previous < 0) != (sample < 0)
                magnitude += abs(sample)
                previous = sample
            mean_levels.append(magnitude / window)
            noisy += changes >= .39 * window
        average = sum(mean_levels) / len(mean_levels)
        broadband = (noisy >= .9 * len(mean_levels)
                     and min(mean_levels) >= .65 * average and average >= .045 * level)
        if broadband:
            notes.append("测到可能的持续宽带噪声。请试听确认人声是否清楚。")
    if reported_interference:
        notes.append("已标记录音中有伴奏或其他人声。可先试听，再选主要说话人单独讲话的一段。")
    return raw, dict(mode=mode, original_seconds=frames/rate, used_seconds=retained/rate,
                     trailing_zero_frames_removed=frames-retained, sample_rate=rate,
                     reported_interference=reported_interference, notes=notes,
                     signal=dict(peak_dbfs=round(20 * log10(peak / level), 1) if peak else None,
                                 rms_dbfs=round(10 * log10(energy / (count * level * level)), 1) if energy else None,
                                 full_scale_fraction=clipped / count,
                                 clipping_warning=clipped >= max(3, .001 * count),
                                 broadband_noise_hint=broadband,
                                 digital_tail_seconds=round((frames - end) / rate, 3)))
