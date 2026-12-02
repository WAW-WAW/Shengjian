"""Authenticated local HTTP worker for the existing Windows CPU speech model."""
from argparse import ArgumentParser
from collections import OrderedDict
from contextlib import contextmanager
import ctypes
from ctypes import wintypes
from hashlib import sha256
from hmac import compare_digest
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
from queue import Empty, Queue
import re
import subprocess
import sys
from threading import Thread
from time import perf_counter
from uuid import uuid4
import wave

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from m5_local import CONTROL, MAX_REFERENCE_BYTES, REFERENCE_CACHE, decode_reference, load_model


ENDPOINT = "/v1/audio/speech"
MAX_BODY = 48 * 1024
MAX_OUTCOMES = 64
MAX_REFERENCE_TEXT = 5000
ID_PATH = re.compile(r"/v1/audio/speech/([0-9a-f]{32})\Z")


class SpeechError(ValueError):
    """An input failure whose short public message can be returned to the app."""


class ReferenceProcess:
    """Keep the Torch ASR runtime separate from the native ORT speech runtime."""

    def __init__(self, config):
        self.config = config
        self.process = None

    def transcribe_audio(self, audio, rate):
        if self.process is None or self.process.poll() is not None:
            self.close()
            self.process = subprocess.Popen(
                [sys.executable, "-B", "-X", "utf8", "-u",
                 str(Path(__file__).with_name("cpu_asr_child.py")), str(self.config)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
        process = self.process
        result = Queue(maxsize=1)

        def ask():
            try:
                array = np.ascontiguousarray(audio, dtype="<f4")
                header = dict(channels=1 if array.ndim == 1 else array.shape[1],
                              rate=rate, frames=len(array))
                process.stdin.write((json.dumps(header) + "\n").encode("ascii"))
                process.stdin.write(memoryview(array).cast("B"))
                process.stdin.flush()
                result.put(json.loads(process.stdout.readline(32768)))
            except (OSError, ValueError) as exc:
                result.put(exc)

        thread = Thread(target=ask, name="native-reference-transcription", daemon=True)
        thread.start()
        try:
            response = result.get(timeout=145)
        except Empty as exc:
            self.close()
            raise TimeoutError("Local reference transcription timed out") from exc
        if isinstance(response, Exception):
            self.close()
            raise ValueError("Local reference transcription exited") from response
        if not isinstance(response, dict) or not isinstance(response.get("transcript"), str):
            raise ValueError("No reference transcript returned")
        return response["transcript"]

    def close(self):
        process = self.process
        self.process = None
        if process is None:
            return
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=8)
        process.stdin.close()
        process.stdout.close()


def read_reference(root, value):
    if not isinstance(value, str) or not Path(value).is_absolute():
        raise SpeechError("参考录音位置无效。请重新选择音色。")
    try:
        path = Path(value).resolve(strict=True)
        if not path.is_relative_to(root) or path.suffix.casefold() != ".wav":
            raise ValueError("Reference outside the local voice library")
        with path.open("rb") as source:
            raw = source.read(MAX_REFERENCE_BYTES + 1)
    except (OSError, ValueError) as exc:
        raise SpeechError("参考录音不可读。请重新导入该音色。") from exc
    if len(raw) > MAX_REFERENCE_BYTES:
        raise SpeechError("参考录音超过 20 MiB。")
    return raw


class LocalSpeech:
    """All model calls share one worker. Each connection serves one operation."""

    def __init__(self, config, config_path):
        voice_root = Path(config["voices_root"])
        if not voice_root.is_absolute():
            raise ValueError("The managed voice library needs an absolute path")
        self.voices_root = voice_root.resolve()
        self.model = load_model(config)
        self.asr = ReferenceProcess(config_path)
        self.references = OrderedDict()
        self.outcomes = OrderedDict()

    def reference(self, payload):
        raw = read_reference(self.voices_root, payload.get("ref_audio"))
        return self.reference_from_bytes(raw, payload)

    def reference_from_bytes(self, raw, payload):
        supplied = payload.get("ref_text", "")
        if not isinstance(supplied, str) or len(supplied) > MAX_REFERENCE_TEXT or CONTROL.search(supplied):
            raise SpeechError("参考录音的转写不符合要求。请核对后再试。")
        supplied = supplied.strip()
        reference_hash = sha256(raw).digest()
        key = (reference_hash, supplied)
        if key in self.references:
            self.references.move_to_end(key)
            return self.references[key]
        try:
            audio, rate = decode_reference(raw)
        except (ValueError, EOFError, wave.Error) as exc:
            raise SpeechError("参考录音格式不正确。请重新导入清晰的 PCM WAV。") from exc
        if supplied:
            transcript = supplied
        else:
            try:
                # Prefer the decoded bytes so the reference used by ASR and
                # the codec is identical even if a local file changes later.
                transcript = self.asr.transcribe_audio(audio, rate)
            except Exception as exc:
                print("Offline reference unavailable:", type(exc).__name__, flush=True)
                raise SpeechError("离线模式未能识别参考录音。请填写实际转写或换一段清晰人声。") from exc
            if not isinstance(transcript, str) or not transcript.strip():
                raise SpeechError("离线模式未识别到参考人声。请填写实际转写或更换录音。")
        if len(transcript) > MAX_REFERENCE_TEXT or CONTROL.search(transcript):
            raise SpeechError("参考转写无法用于此音色。请核对录音和转写。")
        self.references[key] = value = ((audio, rate), transcript.strip())
        if len(self.references) > REFERENCE_CACHE:
            self.references.popitem(last=False)
        return value

    def render(self, payload):
        value = payload.get("input")
        count = sum(character.isalnum() for character in value) if isinstance(value, str) else 0
        if not 1 <= count <= 40 or len(value) > 256 or CONTROL.search(value):
            raise SpeechError("离线模式每段接受最多 40 字的普通话。")
        seed = payload.get("seed", 1234)
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise SpeechError("生成设置无效。")
        wav, transcript = self.reference(payload)
        max_frames = min(220, max(42, count * 4 + 24))
        for take in range(2):
            audio = self.model.infer(value, wav, transcript, lang="Chinese",
                                     seed=seed + take, max_frames=max_frames)
            if self.model.stats.get("eos") is True:
                break
        if not 0 < audio.size <= 24000 * 18 or not np.isfinite(audio).all():
            raise SpeechError("离线模型没有生成有效音频，请检查参考录音。")
        peak = float(np.max(np.abs(audio)))
        if peak > .89125:
            audio = audio * (.89125 / peak)
        pcm = np.rint(audio * 32768).astype("<i2").tobytes()
        return pcm, ("stop" if self.model.stats.get("eos") is True else "length")

    def remember(self, request_id, reason, samples):
        self.outcomes[request_id] = {
            "request_id": request_id, "finish_reason": reason,
            "usage": {"samples": samples, "sample_rate": 24000},
        }
        if len(self.outcomes) > MAX_OUTCOMES:
            self.outcomes.popitem(last=False)

    def close(self):
        self.asr.close()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 20

    def log_message(self, *_args):
        # The studio uses this server privately. Paths, text, and the key
        # belong neither in normal access logs nor in build evidence.
        pass

    def reply(self, status, data, content_type="application/json", extra_headers=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        for key, value in (extra_headers or {}).items():
            self.send_header(key, str(value))
        self.end_headers()
        self.wfile.write(data)

    def json_reply(self, status, data):
        self.reply(status, json.dumps(data, ensure_ascii=False).encode("utf8"))

    def authenticated(self):
        supplied = self.headers.get("X-Shengjian-Worker-Key", "").encode("utf8")
        if compare_digest(supplied, self.server.key):
            return True
        self.json_reply(403, {"error": "Worker authentication required."})
        return False

    def read_payload(self):
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError as exc:
            raise SpeechError("请求缺少有效的长度。") from exc
        if not 0 < length <= MAX_BODY or self.headers.get("Transfer-Encoding") is not None:
            raise SpeechError("请求内容超过允许范围。")
        try:
            payload = json.loads(self.rfile.read(length))
        except (ValueError, UnicodeError) as exc:
            raise SpeechError("请求内容无法读取。") from exc
        if not isinstance(payload, dict):
            raise SpeechError("请求内容无法读取。")
        return payload

    def do_GET(self):
        if not self.authenticated():
            return
        if self.path == "/health":
            self.json_reply(200, {"status": "healthy", "running": True})
            return
        request = ID_PATH.fullmatch(self.path)
        outcome = self.server.speech.outcomes.get(request[1]) if request else None
        if outcome:
            self.json_reply(200, outcome)
        else:
            self.json_reply(404, {"error": "Unknown result."})

    def do_POST(self):
        if not self.authenticated():
            return
        if self.path == "/shutdown":
            self.server.stop_requested = True
            self.json_reply(200, {"status": "stopping"})
            return
        if self.path == "/v1/reference/clear":
            self.server.speech.references.clear()
            if hasattr(self.server.speech, "pending_reference"):
                self.server.speech.pending_reference = None
            self.json_reply(200, {"cleared": True})
            return
        if self.path == "/v1/reference/prepare" and hasattr(self.server.speech, "prepare_reference"):
            try:
                result = self.server.speech.prepare_reference(self.read_payload())
            except (ValueError, RuntimeError, OSError, TimeoutError) as exc:
                print("Reference preparation deferred:", type(exc).__name__, flush=True)
                self.server.speech.pending_reference = None
                result = {"next":"deferred"}
            self.json_reply(200, result)
            return
        if self.path == "/v1/reference/transcript":
            try:
                payload = self.read_payload()
                _, transcript = self.server.speech.reference({"ref_audio": payload.get("ref_audio")})
            except SpeechError as exc:
                self.json_reply(422, {"error": str(exc)})
            else:
                self.json_reply(200, {"transcript": transcript})
            return
        if self.path != ENDPOINT:
            self.json_reply(404, {"error": "Unknown endpoint."})
            return
        request_id = uuid4().hex
        if hasattr(self.server.speech, "render_stream"):
            self.stream_speech(request_id)
            return
        try:
            pcm, reason = self.server.speech.render(self.read_payload())
        except SpeechError as exc:
            self.server.speech.remember(request_id, "error", 0)
            self.json_reply(422, {"error": str(exc)})
            return
        except Exception as exc:
            self.server.speech.remember(request_id, "error", 0)
            print("Offline speech generation failed:", type(exc).__name__, flush=True)
            self.json_reply(500, {"error": "离线模型合成失败。请重试或检查参考录音。"})
            return
        self.server.speech.remember(request_id, reason, len(pcm) // 2)
        self.reply(200, pcm, "audio/pcm", {
            "X-Sample-Rate": 24000, "X-Channels": 1, "X-Bit-Depth": 16,
            "X-SGLang-Omni-Speech-Id": request_id, "X-Request-Id": request_id,
        })

    def stream_speech(self, request_id):
        speech = self.server.speech
        sent_headers = False
        samples = 0
        reason = "error"
        iterator = None
        try:
            iterator = speech.render_stream(self.read_payload())
            for part in iterator:
                if not part or len(part) % 2:
                    raise ValueError("Invalid PCM chunk")
                if not sent_headers:
                    self.send_response(200)
                    for name, value in (("Content-Type","audio/pcm"),("Transfer-Encoding","chunked"),
                            ("Cache-Control","no-store"),("Connection","close"),("X-Sample-Rate","24000"),
                            ("X-Channels","1"),("X-Bit-Depth","16"),("X-Request-Id",request_id),
                            ("X-SGLang-Omni-Speech-Id",request_id)):
                        self.send_header(name,value)
                    self.end_headers()
                    sent_headers = True
                self.wfile.write(("%x\r\n" % len(part)).encode("ascii") + part + b"\r\n")
                self.wfile.flush()
                samples += len(part)//2
            if not samples:
                raise ValueError("Empty synthesis")
            reason = speech.last_finish_reason
            self.wfile.write(b"0\r\n\r\n")
        except (ConnectionError, BrokenPipeError):
            reason = "cancelled"
        except Exception as exc:
            print("Native synthesis failed:",type(exc).__name__,flush=True)
            if not sent_headers:
                self.json_reply(422 if isinstance(exc,SpeechError) else 500,
                                {"error": str(exc) if isinstance(exc,SpeechError) else "本机 GPU 合成失败。可重试。"})
            self.close_connection = True
        finally:
            if iterator is not None:
                iterator.close()
            speech.remember(request_id,reason,samples)


class Worker(HTTPServer):
    timeout = 1
    stop_requested = False

    def handle_error(self, *_args):
        # Closing the owned studio connection cancels delivery. A request
        # already inside model inference keeps the only model slot until it
        # returns, so no later request can overlap or receive its waveform.
        pass


@contextmanager
def watch_owners(launcher_pid, owner_pid):
    if os.name != "nt":
        raise RuntimeError("The installed offline engine is for Windows")
    pids = {launcher_pid}
    if owner_pid is not None:
        if type(owner_pid) is not int or owner_pid <= 0:
            raise ValueError("Invalid studio owner process")
        pids.add(owner_pid)
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    api.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    api.OpenProcess.restype = wintypes.HANDLE
    api.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    api.WaitForSingleObject.restype = wintypes.DWORD
    api.CloseHandle.argtypes = [wintypes.HANDLE]
    handles = []
    try:
        for process in pids:
            handle = api.OpenProcess(0x00100000, False, process)  # SYNCHRONIZE
            if not handle:
                raise RuntimeError("The studio owner is no longer available")
            handles.append(handle)
        yield lambda: all(api.WaitForSingleObject(handle, 0) == 258 for handle in handles)
    finally:
        for handle in handles:
            api.CloseHandle(handle)


def write_status(session, record):
    staging = session / "ready.tmp"
    staging.write_text(json.dumps(record, ensure_ascii=False), "utf8")
    staging.replace(session / "ready.json")


def main(session, config):
    session = session.resolve(strict=True)
    config = config.resolve(strict=True)
    if config.parent != session or not session.is_dir():
        raise ValueError("Expected a session-owned worker configuration")
    secret = os.environ.pop("SHENGJIAN_CPU_WORKER_KEY", "")
    if len(secret) < 32 or not secret.isascii():
        raise ValueError("Worker key is absent or invalid")
    started = perf_counter()
    try:
        settings = json.loads(config.read_bytes())
        launcher_pid = os.getppid()
        with watch_owners(launcher_pid, settings.get("owner_pid")) as alive:
            if settings.get("backend") == "windows-cosy":
                from gpu_speech import GpuSpeech
                speech = GpuSpeech(settings,config)
            else:
                speech = LocalSpeech(settings, config)
            try:
                if not alive():
                    return
                with Worker(("127.0.0.1", 0), Handler) as server:
                    server.speech = speech
                    server.key = secret.encode("ascii")
                    write_status(session, {"status": "ready", "port": server.server_port,
                                            "pid": os.getpid(), "launcher_pid": launcher_pid,
                                            "load_s": perf_counter() - started,
                                            "acoustic_pack": getattr(getattr(speech,"acoustic_cache",None),"status",
                                                                     "fallback" if getattr(speech,"pack_unavailable",False) else "off")})
                    print("Offline speech worker ready.", flush=True)
                    while not server.stop_requested and alive():
                        server.handle_request()
            finally:
                speech.close()
    except Exception as exc:
        print("Offline worker unavailable:", type(exc).__name__, flush=True)
        reason = "unavailable"
        if isinstance(exc,MemoryError) or type(exc).__name__=="OutOfMemoryError":
            reason = "memory"
        elif isinstance(exc,(FileNotFoundError,ModuleNotFoundError)):
            reason = "component"
        elif "支持 BF16" in str(exc):
            reason = "gpu"
        write_status(session, {"status": "error", "pid": os.getpid(),
                               "reason":reason})
        raise SystemExit(1) from None


if __name__ == "__main__":
    sys.modules.setdefault("cpu_service",sys.modules[__name__])
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    arguments = parser.parse_args()
    main(arguments.session, arguments.config)
