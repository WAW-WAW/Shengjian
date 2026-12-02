"""Local streamed PCM client."""
import json
import time
from urllib.parse import quote
import wave


def speak(connection, endpoint, payload, wav_path, timeout, *, trace_packets=False, first_chunk_stamps=None, on_pcm=None, on_first_pcm=None):
    """Time dispatch through first PCM bytes, last PCM bytes and HTTP EOF."""
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    # Open each connection before dispatch. Both arms use the same cold HTTP request.
    connection.connect()
    started = time.perf_counter()
    if first_chunk_stamps is not None:
        first_chunk_stamps["client_dispatch_ns"] = time.monotonic_ns()
    connection.request("POST", endpoint, body=body, headers={"Content-Type": "application/json",
                                                             "Cache-Control": "no-cache"})
    response = connection.getresponse()
    if response.status != 200:
        raise RuntimeError(f"Speech HTTP {response.status}: {response.read(2048)!r}")
    fmt = tuple(int(response.getheader(key, 0)) for key in
                ("X-Sample-Rate", "X-Channels", "X-Bit-Depth"))
    if fmt != (24000, 1, 16) or not response.getheader("Content-Type", "").startswith("audio/pcm"):
        raise ValueError(f"Expected raw 24 kHz mono PCM16, got {fmt} and {response.getheader('Content-Type')}")
    request_id = response.getheader("X-Request-Id")
    outcome_id = response.getheader("X-SGLang-Omni-Speech-Id")
    pcm = bytearray()
    packets = []
    first = last = None
    while True:
        if time.perf_counter() - started > timeout:
            raise TimeoutError("Incomplete stream at request deadline")
        # read1 may return a partial HTTP chunk; it does not wait to fill 64 KiB.
        part = response.read1(65536)
        now = time.perf_counter()
        if not part:
            eof = now
            break
        if first is None:
            first = now
            if first_chunk_stamps is not None:
                first_chunk_stamps["client_first_bytes_ns"] = time.monotonic_ns()
        if len(pcm) < 2 <= len(pcm) + len(part):
            if first_chunk_stamps is not None:
                first_chunk_stamps["client_first_complete_sample_ns"] = time.monotonic_ns()
            if on_first_pcm is not None:
                on_first_pcm(request_id or outcome_id, 1000 * (now - started),
                             response.getheader("X-Local-First-Chunk-Worker"),
                             response.getheader("X-Local-First-Chunk-Timing"))
        last = now
        if trace_packets:
            packets.append({"arrival_ms": 1000 * (now - started), "bytes": len(part)})
        if on_pcm is not None:
            on_pcm(part, 1000 * (now - started))
        pcm.extend(part)
    if not pcm or len(pcm) % 2:
        raise ValueError(f"Incomplete PCM16 stream: {len(pcm)} bytes")
    with wave.open(str(wav_path), "wb") as wav:
        wav.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        wav.writeframes(pcm)
    finish = None
    usage = None
    if outcome_id:
        if request_id and outcome_id != request_id:
            raise ValueError("Speech response identifiers disagree")
        connection.request("GET", endpoint + "/" + quote(outcome_id, safe=""))
        status = connection.getresponse()
        data = status.read()
        if status.status != 200:
            raise RuntimeError(f"Speech outcome HTTP {status.status}: {data[:2048]!r}")
        outcome = json.loads(data)
        if outcome.get("request_id") != outcome_id:
            raise ValueError("Speech outcome belongs to a different request")
        finish = outcome.get("finish_reason")
        usage = outcome.get("usage")
    result = dict(first_audio_ms=1000*(first-started), last_audio_ms=1000*(last-started),
                eof_ms=1000*(eof-started), samples=len(pcm)//2, wav=wav_path.name,
                request_id=request_id or outcome_id, finish_reason=finish, usage=usage,
                http_cache={k: response.getheader(k) for k in ("Age", "X-Cache") if response.getheader(k)})
    if first_chunk_stamps is not None:
        http_timing = response.getheader("X-Local-First-Chunk-Timing")
        if http_timing is not None:
            first_chunk_stamps["http_server"] = json.loads(http_timing)
        result["first_chunk_probe"] = first_chunk_stamps
    if trace_packets:
        delivered = 0
        playable_ms = 0.0
        for packet in packets:
            playable_ms = max(playable_ms, packet["arrival_ms"] - 1000 * delivered / 48000)
            delivered += packet["bytes"]
        result.update(packets=packets, gap_free_start_ms=playable_ms)
    return result
