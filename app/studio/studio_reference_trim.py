"""Conservative head/tail quiet trimming for opt-in PCM16 voice imports."""
from array import array
from io import BytesIO
from sys import byteorder
import wave


def trim_quiet_edges(raw, params, pcm):
    channels, width, rate, frames, _, _ = params
    result = {"leading_frames": 0, "trailing_frames": 0, "sample_rate": rate}
    if width != 2:
        return raw, dict(result, status="unsupported_pcm_width")

    samples = array("h")
    samples.frombytes(pcm)
    if byteorder != "little":
        samples.byteswap()
    first, last = frames, -1
    active_samples = 0
    # About -66 dBFS. A crossing on either channel protects that frame.
    for index, sample in enumerate(samples):
        if abs(sample) > 16:
            frame = index // channels
            first = min(first, frame)
            last = frame
            active_samples += 1
    if last - first + 1 < rate * 3 // 5 or active_samples < rate // 10:
        return raw, dict(result, status="insufficient_activity")

    pad = rate * 150 // 1000
    minimum_cut = rate // 4
    leading = max(0, first - pad)
    trailing = max(0, frames - last - 1 - pad)
    leading = leading if leading >= minimum_cut else 0
    trailing = trailing if trailing >= minimum_cut else 0
    if not (leading or trailing):
        return raw, dict(result, status="no_long_quiet_edges")

    frame_bytes = channels * width
    out = BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setparams(params)
        wav.writeframes(pcm[leading * frame_bytes:(frames - trailing) * frame_bytes])
    return out.getvalue(), dict(result, status="trimmed", leading_frames=leading,
                                trailing_frames=trailing)
