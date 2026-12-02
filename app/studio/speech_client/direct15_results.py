"""Measure delivery from the PCM actually sent to the player."""
from array import array
import math
import sys
import wave

RATE = 24000
WINDOW = RATE // 100
ONSET_DBFS = -45.0


def load_pcm(path, count):
    with wave.open(str(path), "rb") as wav:
        if wav.getparams()[:4] != (1, 2, RATE, count) or wav.getcomptype() != "NONE":
            raise ValueError(f"Unexpected WAV format or frame count: {path}")
        pcm = array("h", wav.readframes(count))
    if not count or len(pcm) != count:
        raise ValueError(f"Empty or incomplete PCM: {path}")
    if sys.byteorder != "little":
        pcm.byteswap()
    return pcm


def onset_frame(pcm):
    """Start of the first two consecutive 10 ms RMS windows at or above -45 dBFS."""
    limit = WINDOW * (32768 * 10 ** (ONSET_DBFS / 20)) ** 2
    previous = False
    for start in range(0, len(pcm) - WINDOW + 1, WINDOW):
        above = sum(x * x for x in pcm[start:start + WINDOW]) >= limit
        if previous and above:
            return start - WINDOW
        previous = above
    return None


def playback(row, onset):
    """A zero-device-latency player consumes available complete samples at exactly 24 kHz."""
    delivered = 0
    first = end = audible = None
    gap_free = 0.0
    outages = []
    last_arrival = 0.0
    for packet in row["packets"]:
        arrival, size = packet["arrival_ms"], packet["bytes"]
        if not math.isfinite(arrival) or arrival < last_arrival or not isinstance(size, int) or size <= 0:
            raise ValueError(f"Invalid packet record for {row['request_id']}")
        last_arrival = arrival
        before = delivered // 2
        delivered += size
        after = delivered // 2
        if after == before:
            continue
        if first is None:
            first = end = arrival
        if arrival > end + 1e-6:
            outages.append(arrival - end)
        start = max(arrival, end)
        gap_free = max(gap_free, arrival - 1000 * before / RATE)
        if onset is not None and before <= onset < after:
            audible = start + 1000 * (onset - before) / RATE
        end = start + 1000 * (after - before) / RATE
    eof = row["eof_ms"]
    if (first is None or delivered != 2 * row["samples"] or not math.isfinite(eof)
            or eof < last_arrival or abs(row["packets"][0]["arrival_ms"] - row["first_audio_ms"]) > 1e-5):
        raise ValueError(f"Inconsistent packet/PCM timeline for {row['request_id']}")
    return dict(first_pcm_ms=first, audible_proxy_ms=audible, onset_frame=onset,
                gap_free_start_ms=gap_free, eof_ms=eof, stalls=len(outages),
                stall_ms=sum(outages), stalls_over_10ms=sum(v > 10 for v in outages),
                stall_durations_ms=outages)
