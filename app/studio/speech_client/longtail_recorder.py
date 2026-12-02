"""Bounded first-PCM diagnostics for the normal local Studio path."""

import json
import math
from pathlib import Path
import re
import threading
import time


WORKER_HEADER = "X-Local-First-Chunk-Worker"
WORKER_KEY = "_local_first_chunk_worker"
STAGE_LIMITS_MS = {
    # Warm observed maxima, followed by absolute trigger floors. These are
    # diagnostic thresholds, not statistical limits.
    "ar_queue_ms": (4.9, 30.0),
    "prefill_host_ms": (15.9, 65.0),
    "prefill_to_token1_ms": (10.4, 45.0),
    "token1_to_token18_ms": (184.1, 450.0),
}
STAGE_KEYS = {
    "ar_queue_ms": ("ar_scheduler_enqueue_ns", "ar_scheduler_prefill_selected_ns"),
    "prefill_host_ms": ("ar_prefill_host_begin_ns", "ar_prefill_host_submit_done_ns"),
    "prefill_to_token1_ms": ("ar_prefill_host_submit_done_ns", "ar_token1_ns"),
    "token1_to_token18_ms": ("ar_token1_ns", "ar_token18_ns"),
    "reference_ms": ("reference_begin_ns", "reference_end_ns"),
    "ar_ready_to_enqueue_ms": ("ar_request_ready_ns", "ar_scheduler_enqueue_ns"),
    "token18_to_vocoder_ms": ("ar_token18_ns", "vocoder_first_receive_ns"),
    "vocoder_to_pcm_ms": ("vocoder_first_receive_ns", "pcm_ready_ns"),
    "pcm_to_http_seen_ms": ("pcm_ready_ns", "http_first_audio_seen_ns"),
    "http_handler_to_pcm_packed_ms": ("http_handler_begin_ns", "http_first_pcm_packed_ns"),
}
CLOCK_KEYS = ("clock", "boot_id", "time_namespace")
MAX_HEADER_BYTES = 8192
EVENTS = {stamp for a, b in STAGE_KEYS.values() for stamp in (a, b)}
EVENTS.update(("preprocess_begin_ns", "preprocess_ready_ns", "prompt_build_begin_ns",
               "prompt_build_end_ns", "text_tokenizer_begin_ns", "text_tokenizer_end_ns",
               "ar_first_enqueue_ns", "launch_start_ns", "token_ready_ns",
               "http_json_ready_ns", "http_pipeline_submit_ns"))


def worker_snapshot(state):
    """Copy bounded metadata while the first audio packet is being constructed."""
    stamps = getattr(state, "first_chunk_stamps", None)
    chunks = state.flow_trace.chunks
    if stamps is None or not chunks:
        return None
    first = chunks[0]
    snapshot = dict(stamps)
    for timestamp in ("token_ready", "launch_start", "pcm_ready"):
        value = first.get(timestamp)
        if value is not None:
            snapshot[timestamp + "_ns"] = round(value * 1e9)
    return snapshot


def _decode(raw):
    if raw and len(raw) <= MAX_HEADER_BYTES:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    return {}


def _int(value):
    return type(value) is int and 0 <= value < 2**63


def _ms(start, end):
    if _int(start) and _int(end) and end >= start:
        return (end - start) / 1e6
    return None


def analyze_first_pcm(elapsed_ms, worker_raw, http_raw, *, studio_elapsed_ms=None):
    """Stage arithmetic within WSL and total arithmetic within the client."""
    def safe_header(raw):
        try:
            return _decode(raw)
        except (ValueError, TypeError, RecursionError):
            return {}

    worker = safe_header(worker_raw)
    http = safe_header(http_raw)
    same_clock = all(worker.get(k) and worker[k] == http.get(k) for k in CLOCK_KEYS)
    events = {k: worker[k] for k in EVENTS if k in worker and _int(worker[k])}
    # Only calculate mixed worker/HTTP edges after verifying their common clock.
    http_events = {k: http[k] for k in EVENTS if k.startswith("http_") and k in http and _int(http[k])}
    if same_clock:
        events.update(http_events)
    stages_ms = {}
    for stage, (start, end) in STAGE_KEYS.items():
        source = http_events if start.startswith("http_") and end.startswith("http_") else events
        duration = _ms(source.get(start), source.get(end))
        if duration is not None:
            stages_ms[stage] = duration

    ratios = {k: stages_ms[k] / reference for k, (reference, _) in STAGE_LIMITS_MS.items()
              if k in stages_ms}
    triggers = [k for k, (_, floor) in STAGE_LIMITS_MS.items()
                if stages_ms.get(k, 0.0) >= floor and ratios.get(k, 0.0) >= 2.5]
    if math.isfinite(elapsed_ms) and elapsed_ms > 1000.0:
        triggers.insert(0, "first_pcm")
    if studio_elapsed_ms is not None and math.isfinite(studio_elapsed_ms) and studio_elapsed_ms > 1000.0:
        triggers.insert(0, "studio_submit_to_first_pcm")
    if not triggers:
        return None

    raw_times = worker.get("ar_first18_token_ns", [])
    tokens = []
    if isinstance(raw_times, list) and len(raw_times) <= 18 and all(map(_int, raw_times)):
        if all(a <= b for a, b in zip(raw_times, raw_times[1:])):
            tokens = raw_times
    ref = worker.get("reference_breakdown")
    outcome = ref.get("cache_outcome") if isinstance(ref, dict) else None
    if outcome not in ("hit", "miss", "uncacheable", "merged", "unknown"):
        outcome = None
    ref_phases = ref.get("host_durations_ns") if isinstance(ref, dict) else None
    reference_ms = {name: ref_phases[name] / 1e6
                    for name in ("load_16k", "load_24k", "campplus", "speech_tokenizer", "prompt_mel")
                    if isinstance(ref_phases, dict) and _int(ref_phases.get(name))}
    return {
        "schema": 1, "triggers": triggers, "client_dispatch_to_first_pcm_ms": elapsed_ms,
        "studio_submit_to_first_pcm_ms": studio_elapsed_ms,
        "stage_ms": stages_ms, "stage_ratio_to_warm_observed_max": ratios,
        "worker_event_ns": {k: v for k, v in events.items() if not k.startswith("http_")},
        "http_event_ns": http_events,
        "worker_http_clock_verified": same_clock, "ar_first_emittable_token_ns": tokens,
        "reference_cache_outcome": outcome, "reference_substage_ms": reference_ms,
        "server_threads": {k: worker[k] for k in ("preprocess_thread_id", "ar_thread_id", "vocoder_thread_id")
                           if k in worker and _int(worker[k])},
        "prefill_graph": worker.get("ar_prefill_cuda_graph")
            if type(worker.get("ar_prefill_cuda_graph")) is bool else None,
    }


class FirstPcmCapture:
    """One pending timing snapshot. Only abnormal requests reach the rolling files."""

    def __init__(self, directory, job_id, *, warm, submitted_at=None):
        self.directory = Path(directory)
        self.job_id = job_id
        self.warm = warm
        self.submitted_at = submitted_at
        self.started_ns = time.monotonic_ns() if warm else None
        self.seen_first = False
        self.pending = None

    def observe(self, request_id, elapsed_ms, worker_raw, http_raw):
        self.seen_first = True
        if not self.warm:
            return
        studio_elapsed_ms = None
        if self.submitted_at is not None:
            studio_elapsed_ms = 1000 * (time.perf_counter() - self.submitted_at)
        self.pending = analyze_first_pcm(elapsed_ms, worker_raw, http_raw,
                                         studio_elapsed_ms=studio_elapsed_ms)
        if self.pending is not None:
            self.pending.update(
                recorded_unix_ns=time.time_ns(), job_id=self.job_id,
                model_request_id=request_id if isinstance(request_id, str) and
                    re.fullmatch(r"speech-[0-9a-f-]{36}", request_id) else None,
                studio_threads=[{"native_id": thread.native_id, "name": thread.name[:48]}
                                for thread in threading.enumerate()[:32]],
            )

    def failure(self, error):
        if not self.warm or self.seen_first:
            return
        elapsed_ms = (time.monotonic_ns() - self.started_ns) / 1e6
        if elapsed_ms > 1000:
            self.pending = dict(
                schema=1, triggers=["no_first_pcm"], recorded_unix_ns=time.time_ns(),
                job_id=self.job_id, client_model_call_to_failure_ms=elapsed_ms,
                error_type=type(error).__name__,
            )

    def persist(self):
        row, self.pending = self.pending, None
        if row is None:
            return
        self.directory.mkdir(exist_ok=True)
        slots = [self.directory / f"first-pcm-{i:02}.json" for i in range(32)]
        available = next((slot for slot in slots if not slot.exists()), None)
        target = available or min(slots, key=lambda slot: slot.stat().st_mtime_ns)
        temp = target.with_suffix(".tmp")
        temp.write_text(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        temp.replace(target)
