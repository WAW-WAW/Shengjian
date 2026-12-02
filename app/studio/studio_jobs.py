"""Private local voice library, one active synthesis, and recorded 24 kHz PCM."""
from contextlib import closing
from datetime import datetime
import errno
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
import re
import socket
import stat
import subprocess
import threading
import time
import uuid
import wave

from .studio_input import GPU_SEGMENT_CHARS, GPU_SEGMENT_LIMIT, MAX_SEGMENT_CHARS, MAX_WAV, SEGMENT_LIMIT, TEXT_POLICY, plan_text, read_reference_wav, select_reference, validate_reference_wav
from .studio_media import audio_formats, clip_spec, filename_extension
from .paragraph_audio import join_segment, quiet_edge, spoken_gain, target_pause

HERE = Path(__file__).resolve().parent

SYNTHESIS_DEFAULTS = {'response_format': 'pcm', 'stream': True, 'stream_format': 'audio', 'speed': 1.0, 'seed': 20261119, 'temperature': 0.7, 'top_p': 0.8, 'top_k': 20, 'repetition_penalty': 1.21}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


DEFAULT_TEXT = "窗外的雨停了，我们出门走走吧。"
TERMINAL = {"done", "cancelled", "interrupted", "error"}
OWNED_ID = re.compile(r"[0-9a-f]{32}")
REF_FILES = {"reference.wav", "record.json", "record.tmp"}
def native_feature_file(name):
    return name in {"native-features.npz","native-transcript.json"} or bool(re.fullmatch(r"native-features-[a-zA-Z0-9_-]+\.tmp",name))

VERSIONED_WAV = re.compile(r"reference-[0-9a-f]{32}\.wav")
JOB_FILES = {"record.json", "record.tmp", "speech.wav", "pending.wav", "prefix.pcm"}
PARAGRAPH_TIMEOUT = 900
MAX_PARAGRAPH_AUDIO_SECONDS = 600


def save_json(path, value):
    temp = path.with_suffix(".tmp")
    data = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
    try:
        if not managed(temp, stat.S_ISREG):
            raise VoiceDataError("暂存记录不是普通文件，请检查本机数据目录。")
        temp.unlink()
    except FileNotFoundError:
        pass
    # Always create a fresh file before the atomic commit. Never write through
    # a previously existing directory entry (including a regular hard link).
    out = temp.open("xb")
    try:
        with out:
            out.write(data)
        temp.replace(path)
    except OSError:
        temp.unlink(missing_ok=True)
        raise


class BusyError(Exception):
    pass


class JobCancelled(Exception):
    pass


class VoiceDataError(RuntimeError):
    pass


def managed(path, kind):
    info = path.lstat()
    flags = getattr(info, "st_file_attributes", 0)
    return kind(info.st_mode) and not flags & stat.FILE_ATTRIBUTE_REPARSE_POINT


def records(folder):
    for path in folder.glob("*/record.json"):
        try:
            if (not OWNED_ID.fullmatch(path.parent.name) or not managed(path.parent, stat.S_ISDIR)
                    or not managed(path, stat.S_ISREG)):
                continue
            record = read_json(path)
            if isinstance(record, dict) and record.get("id") == path.parent.name:
                yield record
        except (OSError, ValueError):
            continue


def owned_files(folder, *, voice):
    """Inspect every entry before removing any of the application's own files."""
    if not managed(folder.parent, stat.S_ISDIR) or not managed(folder, stat.S_ISDIR):
        raise VoiceDataError("保存目录不符合本机工作台格式，请检查后重试。")
    files = list(folder.iterdir())
    for path in files:
        known = (path.name in REF_FILES or VERSIONED_WAV.fullmatch(path.name) or native_feature_file(path.name)) if voice else path.name in JOB_FILES
        if not known or not managed(path, stat.S_ISREG):
            raise VoiceDataError("保存目录中有未识别的项目，请检查后重试。")
    return files


def reference_files(folder):
    return owned_files(folder, voice=True)


def finish_deletion(folder, *, voice=True):
    for path in owned_files(folder, voice=voice):
        path.unlink(missing_ok=True)
    folder.rmdir()


def committed_wav(folder, record):
    filename = record.get("audio_file", "reference.wav")
    if not isinstance(filename, str) or (filename != "reference.wav" and not VERSIONED_WAV.fullmatch(filename)):
        raise VoiceDataError("保存的参考录音名称无效。")
    return folder / filename


def check_selection_generation(payload, generation):
    expected = payload.get("expected_library_generation", generation)
    if type(expected) is not int:
        raise ValueError("声音库状态无效，请刷新工作台后重新选择录音。")
    if expected != generation:
        raise BusyError("声音库已变化，此次操作已取消。如需保存请重新选择文件。")


def clean_voice_revisions(folder, current):
    for path in reference_files(folder):
        if path != current and (path.name in {"reference.wav", "record.tmp"} or VERSIONED_WAV.fullmatch(path.name)):
            path.unlink()


class Job:
    def __init__(self, folder, record, active, submitted_at=None):
        self.folder = folder
        self.submitted_at = submitted_at
        self.record = record
        self.condition = threading.Condition()
        self.buffer = bytearray() if active else None
        self.cancelled = threading.Event()
        self.transport = None

    def check_cancelled(self):
        if self.cancelled.is_set():
            raise JobCancelled()

    def cancel(self):
        with self.condition:
            if self.record["status"] not in TERMINAL:
                self.cancelled.set()
                self.record.update(status="cancelling", stage="cancelling")
                self.condition.notify_all()
                sock = self.transport
                if sock is not None:
                    try:
                        sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                    if os.name == "nt":
                        # Closing the private Winsock handle also interrupts a
                        # pending read held by http.client's buffered response.
                        handle = sock.detach()
                        if handle != -1:
                            socket.close(handle)
            return dict(self.record)

    def attach(self, conn):
        connect = conn.connect

        def connect_for_job():
            self.check_cancelled()
            connect()
            with self.condition:
                self.check_cancelled()
                self.transport = conn.sock

        conn.connect = connect_for_job

    def detach(self):
        with self.condition:
            self.transport = None

    def snapshot(self):
        with self.condition:
            return dict(self.record)

    def append(self, data, arrival_ms):
        with self.condition:
            self.check_cancelled()
            self.buffer.extend(data)
            if self.record["first_pcm_ms"] is None and len(self.buffer) >= 2:
                self.record["first_pcm_ms"] = arrival_ms
                self.record["stage"] = "streaming"
                if self.submitted_at is not None:
                    self.record["submit_to_first_pcm_ms"] = 1000 * (time.perf_counter() - self.submitted_at)
            self.condition.notify_all()

    def update(self, **fields):
        with self.condition:
            self.check_cancelled()
            self.record.update(fields)
            self.condition.notify_all()

    def checkpoint(self, **fields):
        with self.condition:
            self.check_cancelled()
            record = dict(self.record, **fields)
            save_json(self.folder / "record.json", record)
            self.record = record
            self.condition.notify_all()

    def end(self, **fields):
        with self.condition:
            self.record.update(fields)
            try:
                save_json(self.folder / "record.json", self.record)
            finally:
                self.buffer = None
                self.condition.notify_all()

    def pcm_parts(self):
        with self.condition:
            buffer = self.buffer
            done = self.record["status"] == "done"
        if buffer is None:
            if done:
                with wave.open(str(self.folder / "speech.wav"), "rb") as wav:
                    while data := wav.readframes(32768):
                        yield data
            return
        offset = 0
        while True:
            with self.condition:
                self.condition.wait_for(lambda: len(buffer) > offset or self.buffer is None or self.cancelled.is_set())
                if len(buffer) == offset or self.cancelled.is_set():
                    return
                data = bytes(buffer[offset:offset + 65536])
            offset += len(data)
            yield data


IDLE_MINUTES = (0, 5, 15, 30)


class Studio:
    def __init__(self, root, engine, voice_cache=None):
        self.voice_cache = voice_cache
        self.media = None
        self._uncleared_registrar = None
        self.root = Path(root).resolve()
        self.engine = engine
        self.lock = threading.RLock()
        # A fresh, JavaScript-safe generation also invalidates open tabs after a restart.
        self.library_generation = uuid.uuid4().int >> 80
        self.closing = threading.Event()
        self.worker = None
        self.active = None
        self.reference_busy = False
        self.last_model_use = time.monotonic()
        self.completed_session = None
        self.voices = {}
        self.paths = {}
        self.jobs = {}
        self.voice_dir = self.root / "voices"
        self.jobs_dir = self.root / "takes"
        self.voice_dir.mkdir(parents=True, exist_ok=True)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        if not all(managed(path, stat.S_ISDIR) for path in (self.voice_dir, self.jobs_dir)):
            raise VoiceDataError("录音或成品目录不可用，请在普通的本机目录中保存工作台数据。")
        for parent in (self.voice_dir, self.jobs_dir):
            for folder in parent.glob(".deleted-*"):
                if OWNED_ID.fullmatch(folder.name.removeprefix(".deleted-")):
                    try:
                        finish_deletion(folder, voice=parent == self.voice_dir)
                    except (OSError, VoiceDataError):
                        logging.getLogger(__name__).warning("Could not finish removing local Studio files")
        for v in records(self.voice_dir):
            folder = self.voice_dir / v["id"]
            transcript = v.get("transcript", "")
            try:
                path = committed_wav(folder, v)
                if managed(path, stat.S_ISREG) and isinstance(v.get("name"), str) and isinstance(transcript, str):
                    self._voice(v["id"], v["name"], transcript, path, v.get("reference_info"),
                                authorized=v.get("authorized") is True)
                    clean_voice_revisions(folder, path)
            except (OSError, VoiceDataError):
                continue
        for r in records(self.jobs_dir):
            folder = self.jobs_dir / r["id"]
            if r.get("status") in ("queued", "running", "cancelling"):
                r.update(status="interrupted", stage="interrupted", wav_url=None, error="上次合成被中断，可恢复原稿后重新生成。")
                save_json(folder / "record.json", r)
            if r.get("status") in ("interrupted", "cancelled", "error"):
                pending = folder / "pending.wav"
                try:
                    if managed(pending, stat.S_ISREG):
                        pending.unlink()
                except FileNotFoundError:
                    pass
                except OSError:
                    logging.getLogger(__name__).warning("Could not clean interrupted local speech output")
            if r.get("status") in TERMINAL and (r["status"] != "done" or (folder / "speech.wav").is_file()):
                self.jobs[r["id"]] = Job(folder, r, active=False)
        self.examples, self.example_paths = [], {}

    def _voice(self, vid, name, transcript, path, info=None, *, authorized=False, sample_only=False):
        voice = dict(id=vid, name=name, transcript=transcript, authorized=authorized, sample_only=sample_only,
                     url=f"/api/voices/{vid}/wav", revision=path.name)
        if isinstance(info, dict):
            voice["reference_info"] = info
        self.voices[vid] = voice
        self.paths[vid] = path
        return dict(voice)

    def inspect_voice(self, payload):
        _, candidate = self._read_import(payload, require_authorization=False)
        return candidate["reference_info"]

    def _read_import(self, payload, *, require_authorization=True):
        if require_authorization and payload.get("authorization_confirmed") is not True:
            raise ValueError("请先确认你有权使用这段录音合成声音。")
        name, transcript = payload.get("name", ""), payload.get("transcript", "")
        filename = payload.get("filename", "")
        if not all(isinstance(v, str) for v in (name, transcript, filename)):
            raise ValueError("音色名称、文件名和参考转写应为文字。")
        if not name.strip():
            name = Path(filename.replace(chr(92), "/").rsplit("/", 1)[-1]).stem.strip()[:200] or "本地音色"
        if len(name) > 200 or len(transcript) > 5000:
            raise ValueError("音色名称或参考转写过长。")
        trim_edges = payload.get("trim_digital_tail", payload.get("trim_quiet_edges", False))
        mode = payload.get("reference_mode", "quality" if trim_edges else "auto")
        interference = payload.get("reported_interference", False)
        if type(trim_edges) is not bool or type(interference) is not bool:
            raise ValueError("参考音频裁剪选项无效。")
        if mode not in ("auto", "raw", "quality") or (trim_edges and mode != "quality"):
            raise ValueError("请在高质量模式下选择裁剪数字零尾，或保留原音。")
        audio_input = "audio_base64" in payload
        if audio_input and "wav_base64" in payload:
            raise ValueError("请一次只提交一份参考音频。")
        encoded = payload.get("audio_base64" if audio_input else "wav_base64")
        extension = filename_extension(filename) if audio_input else "wav"
        clip = clip_spec(payload)
        if extension == "wav" and clip is None:
            raw, params, pcm = read_reference_wav(encoded)
        elif not self.media:
            raise ValueError("本机音频转换组件不可用。请导入 30 秒以内的 PCM WAV。")
        else:
            raw, params, pcm = self.media.read_reference(encoded, extension, clip)
        raw, info = select_reference(raw, params, pcm, mode, trim_edges, interference)
        info["source_format"] = extension
        if clip:
            info["clip_start_seconds"] = clip[0]
        return raw, dict(name=name.strip(), transcript=transcript.strip(), reference_info=info, authorized=True)

    def import_voice(self, payload, *, generation=None):
        if generation is None:
            with self.lock:
                generation = self.library_generation
        check_selection_generation(payload, generation)
        raw, record = self._read_import(payload)
        with self.lock:
            if generation != self.library_generation:
                raise BusyError("资料已清理，此次导入已取消。如需保存请重新选择文件。")
            vid = uuid.uuid4().hex
            folder = self.voice_dir / vid
            folder.mkdir(exist_ok=False)
            path = folder / "reference.wav"
            record["id"] = vid
            try:
                with path.open("xb") as out:
                    out.write(raw)
                save_json(folder / "record.json", record)
            except (OSError, ValueError, UnicodeError):
                finish_deletion(folder)
                raise
            voice = self._voice(vid, record["name"], record["transcript"], path, record["reference_info"], authorized=True)
            self.prepare(vid)
        return voice

    def _editable_voice(self, vid):
        if vid not in self.voices:
            raise KeyError(vid)
        if not OWNED_ID.fullmatch(vid):
            raise PermissionError("示例只供试听。请先导入自己的参考录音。")
        folder = self.voice_dir / vid
        reference_files(folder)
        return folder

    def rename_voice(self, vid, name):
        if not isinstance(name, str) or not 1 <= len(name.strip()) <= 200:
            raise ValueError("请输入 1 到 200 个字符的声音名称。")
        with self.lock:
            folder = self._editable_voice(vid)
            record = read_json(folder / "record.json")
            record["name"] = name.strip()
            save_json(folder / "record.json", record)
            self.voices[vid]["name"] = record["name"]
            return dict(self.voices[vid])

    def reference_selection(self, vid, data):
        if data.get("library_generation") != self.library_generation:
            raise BusyError("声音库已变化。请重新选择录音。")
        folder = self._editable_voice(vid)
        voice = self.voices[vid]
        if (data.get("revision") != voice["revision"]
                or data.get("previous_transcript") != voice["transcript"]):
            raise BusyError("这条录音或转写已变化。请刷新后再试。")
        return folder, voice

    def save_transcript(self, vid, data):
        transcript = data.get("transcript")
        if (not isinstance(transcript, str) or len(transcript) > 5000
                or re.search(r"<\|[^>\n]*\|>", transcript)):
            raise ValueError("参考转写格式无效或超过 5000 字。")
        with self.lock:
            if self.active or self.reference_busy or self.closing.is_set():
                raise BusyError("请等待当前录音准备或合成完成。")
            folder, voice = self.reference_selection(vid, data)
            record = read_json(folder / "record.json")
            if record.get("transcript","") != transcript.strip():
                if getattr(self.engine,"native_gpu",False):
                    self.reset_reference_cache()
                (folder/"native-transcript.json").unlink(missing_ok=True)
            record["transcript"] = transcript.strip()
            save_json(folder / "record.json", record)
            voice["transcript"] = record["transcript"]
            if getattr(self.engine,"native_gpu",False):
                self.prepare(vid)
            return dict(voice)

    def preview_transcript(self, vid, data):
        from cpu_engine import WorkerSpeechError

        with self.lock:
            if not getattr(self.engine, "can_preview_transcript", False):
                raise ValueError("当前引擎不提供自动转写。可以试听后手动填写。")
            if self.active or self.reference_busy or self.closing.is_set():
                raise BusyError("请等待当前录音准备或合成完成。")
            _, voice = self.reference_selection(vid, data)
            if not voice["authorized"]:
                raise ValueError("请先重新导入并确认你有权使用这段录音。")
            path = self.paths[vid]
            self.engine.start()
            self.reference_busy = True
        try:
            deadline = time.monotonic() + 120
            while True:
                phase, message, _ = self.engine.status()
                if phase == "ready":
                    break
                if phase == "error":
                    raise ValueError(message)
                if time.monotonic() >= deadline or self.closing.wait(.2):
                    raise TimeoutError("参考转写等待超时")
            with closing(self.engine.connection()) as conn:
                conn.timeout = 165
                conn.request("POST", "/v1/reference/transcript",
                             json.dumps({"ref_audio": self.engine.voice_path(path)}),
                             {"Content-Type": "application/json"})
                with conn.getresponse() as response:
                    if response.status != 200:
                        raise ValueError("参考录音未能转写。请试听后手动输入。")
                    transcript = json.loads(response.read(32768))["transcript"]
            with self.lock:
                self.reference_selection(vid, data)
            return {"transcript": transcript}
        except WorkerSpeechError as exc:
            raise ValueError(str(exc)) from exc
        finally:
            with self.lock:
                self.reference_busy = False
                self.last_model_use = time.monotonic()

    def reset_reference_cache(self):
        """Drain the old reference worker and its registrar before any WAV is retired."""
        with self.lock:
            if self.active or self.reference_busy:
                raise BusyError("请先完成当前录音准备或合成，再更改参考录音或缓存。")
            old = self.voice_cache
            if old is None:
                if getattr(self.engine,"native_gpu",False):
                    if not (hasattr(self.engine, "clear_reference_cache") and self.engine.clear_reference_cache()):
                        self.engine.close()
                return
            try:
                # The linked cache drops its registrar handle even if close fails.
                # Retain it for a later cleanup retry in that case.
                if self._uncleared_registrar is not None:
                    self._uncleared_registrar.close()
                    self._uncleared_registrar = None
                registrar = getattr(old, "_registrar", None)
                try:
                    old.close()
                except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
                    self._uncleared_registrar = registrar
                    raise
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
                raise VoiceDataError("参考缓存尚未清理。请关闭试听并重试。") from exc
            self.voice_cache = type(old)(self.engine)
            if getattr(self.engine, "native_gpu", False) and self.engine.status()[0] == "ready":
                if not self.engine.clear_reference_cache():
                    self.engine.close()

    def replace_voice(self, vid, payload):
        raw, new_record = self._read_import(payload)
        with self.lock:
            check_selection_generation(payload, self.library_generation)
            folder = self._editable_voice(vid)
            self.reset_reference_cache()
            # Every actual input path is immutable, even on the direct-to-Core
            # fallback before a newly registered private snapshot is available.
            path = folder / ("reference-" + uuid.uuid4().hex + ".wav")
            new_record.update(id=vid, name=self.voices[vid]["name"], audio_file=path.name)
            out = path.open("xb")
            try:
                with out:
                    out.write(raw)
                # This single atomic record switch commits the WAV and transcript together.
                save_json(folder / "record.json", new_record)
            except (OSError, ValueError, UnicodeError):
                path.unlink(missing_ok=True)
                raise
            voice = self._voice(vid, new_record["name"], new_record["transcript"], path,
                                new_record["reference_info"], authorized=True)
            try:
                for entry in reference_files(folder):
                    if native_feature_file(entry.name):
                        entry.unlink()
                clean_voice_revisions(folder, path)
            except OSError as exc:
                raise VoiceDataError("新录音已保存。旧录音仍被占用，请关闭试听并重新打开工作台以完成清理。") from exc
            self.prepare(vid)
            return voice

    def prepare(self, vid):
        with self.lock:
            if vid not in self.voices:
                raise ValueError("找不到此音色。")
            if self.voices[vid]["sample_only"]:
                raise ValueError("示例录音仅供试听。请导入你有权使用的录音进行合成。")
            if not self.voices[vid]["authorized"]:
                raise ValueError("旧录音未保存授权确认。你可以在本次使用时确认，或重新导入。")
            if self.voice_cache and not self.closing.is_set():
                self.voice_cache.prepare(vid, self.paths[vid])
        return {"id": vid}

    def delete_voice(self, vid):
        with self.lock:
            if vid in self.voices and not OWNED_ID.fullmatch(vid):
                raise PermissionError("示例音色随工作台提供，无法删除。")
            if not OWNED_ID.fullmatch(vid):
                raise KeyError(vid)
            folder = self.voice_dir / vid
            deleted = folder.with_name(".deleted-" + vid)
            if vid not in self.voices:
                if not deleted.exists():
                    raise KeyError(vid)
                finish_deletion(deleted)
                return {"id": vid, "deleted": True}
            reference_files(folder)
            if self.reference_busy or self.voice_cache or getattr(self.engine,"native_gpu",False) or self.active and self.jobs[self.active].snapshot()["voice_id"] == vid:
                self.reset_reference_cache()
            try:
                folder.rename(deleted)
            except PermissionError as exc:
                raise BusyError("录音仍被占用，请关闭试听后再试。") from exc
            del self.voices[vid]
            del self.paths[vid]
            finish_deletion(deleted)
            return {"id": vid, "deleted": True}

    def delete_job(self, jid):
        with self.lock:
            if not OWNED_ID.fullmatch(jid):
                raise KeyError(jid)
            if self.active == jid:
                raise BusyError("请先完成或取消这条合成，再删除记录。")
            folder = self.jobs_dir / jid
            deleted = self.jobs_dir / (".deleted-" + jid)
            if jid in self.jobs:
                owned_files(folder, voice=False)
                try:
                    folder.rename(deleted)
                except PermissionError as exc:
                    raise BusyError("成品仍在使用。请关闭播放或下载后重试。") from exc
                del self.jobs[jid]
            elif not deleted.exists():
                raise KeyError(jid)
            try:
                finish_deletion(deleted, voice=False)
            except PermissionError as exc:
                raise BusyError("成品文件仍被占用。请关闭播放或下载，再次清空历史以完成删除。") from exc
            return {"id": jid, "deleted": True}

    def clear_jobs(self):
        with self.lock:
            if self.active:
                raise BusyError("请先完成或取消当前合成，再清空历史。")
            if not managed(self.jobs_dir, stat.S_ISDIR):
                raise VoiceDataError("成品保存位置已改变，请检查后重试。")
            ids = set(self.jobs)
            for folder in self.jobs_dir.iterdir():
                jid = folder.name.removeprefix(".deleted-")
                if not OWNED_ID.fullmatch(jid) or (folder.name == jid and jid not in self.jobs):
                    raise VoiceDataError("成品目录中有未识别的项目，已保留。请检查后重试。")
                owned_files(folder, voice=False)
                ids.add(jid)
            for jid in ids:
                self.delete_job(jid)
            return {"deleted_count": len(ids)}

    def state(self, *, workspace_in_use=False):
        with self.lock:
            if workspace_in_use:
                self.last_model_use = time.monotonic()
            phase, message, elapsed = self.engine.status()
            jobs = sorted((j.snapshot() for j in self.jobs.values()), key=lambda r: r["created"], reverse=True)
            busy = self.active and phase == "ready"
            first_synthesis_done = (phase == "ready" and self.completed_session is not None
                                    and self.completed_session == getattr(self.engine, "folder", None))
            return dict(engine="busy" if busy else phase, message=message, startup_ms=elapsed,
                        engine_name=getattr(self.engine,"engine_name",None),
                        library_generation=self.library_generation,
                        reference_busy=self.reference_busy,
                        can_preview_transcript=getattr(self.engine, "can_preview_transcript", False),
                        warm_on_open=getattr(self.engine, "warm_on_open", None),
                        acoustic_pack_enabled=(getattr(self.engine,"settings",{}).get("use_acoustic_pack") is True
                                               if getattr(self.engine,"native_gpu",False) else None),
                        acoustic_pack_status=(getattr(self.engine,"pack_status","off") if phase=="ready" else None),
                        acoustic_pack_on_disk=(getattr(self.engine,"native_gpu",False) and
                                               (self.root/"acoustic-pack").is_dir()),
                        idle_minutes=getattr(self.engine, "idle_minutes", None),
                        first_synthesis_done=first_synthesis_done, active_job=self.active,
                        can_unload=getattr(self.engine, "can_unload", True),
                        references_cached=self.voice_cache.cached_ids() if self.voice_cache else [],
                        reference_preparation=self.voice_cache.preparation_states() if self.voice_cache else {},
                        voices=list(self.voices.values()), examples=self.examples, jobs=jobs, default_text=DEFAULT_TEXT,
                        text_policy=(dict(TEXT_POLICY, segment_limit=GPU_SEGMENT_LIMIT)
                                     if getattr(self.engine, "native_gpu", False) else TEXT_POLICY),
                        audio_formats=audio_formats(self.media))

    def set_warm_on_open(self, data):
        enabled = data.get("enabled")
        if type(enabled) is not bool:
            raise ValueError("请选择开启或关闭打开时预热。")
        with self.lock:
            if data.get("library_generation") != self.library_generation:
                raise BusyError("工作台已重新打开或资料已清理。请刷新后重试。")
            if not hasattr(self.engine, "save_warm_on_open"):
                raise ValueError("请先关联本机引擎，再设置预热。")
            if enabled != self.engine.warm_on_open:
                self.engine.save_warm_on_open(enabled)
                if enabled and self.engine.status()[0] == "cold":
                    self.last_model_use = time.monotonic()
                    self.engine.start()
        return self.state()

    def set_acoustic_pack(self, data):
        with self.lock:
            if data.get("library_generation") != self.library_generation:
                raise BusyError("声音库已变化，请刷新后重试。")
            enabled = data.get("enabled")
            if type(enabled) is not bool or not getattr(self.engine,"native_gpu",False):
                raise ValueError("声学加速包适用于 Windows 原生 GPU。")
            self.engine.save_acoustic_pack(enabled)
        return self.state()

    def set_idle_minutes(self, data):
        minutes = data.get("minutes")
        if type(minutes) is not int or minutes not in IDLE_MINUTES:
            raise ValueError("请选择可用的自动释放时间。")
        with self.lock:
            if data.get("library_generation") != self.library_generation:
                raise BusyError("工作台已重新打开或资料已清理。请刷新后重试。")
            if not getattr(self.engine, "can_unload", False) or not hasattr(self.engine, "save_idle_minutes"):
                raise ValueError("仅可设置本工作台管理的模型。")
            if self.engine.idle_minutes != minutes:
                self.engine.save_idle_minutes(minutes)
            self.last_model_use = time.monotonic()
        return self.state()

    def release_idle_engine(self):
        # Never block the loopback listener behind an import, erase, or running job.
        if not self.lock.acquire(blocking=False):
            return
        try:
            minutes = getattr(self.engine, "idle_minutes", 0)
            if (not minutes or not getattr(self.engine, "can_unload", False)
                    or self.active or self.reference_busy or self.closing.is_set()
                    or time.monotonic() - self.last_model_use < minutes * 60):
                return
            if self.engine.status()[0] == "ready":
                self.engine.stop()
        finally:
            self.lock.release()

    def control(self, start):
        with self.lock:
            if not start and (self.active or self.reference_busy):
                raise BusyError("当前语音正在生成。完成保存后可释放模型。")
            self.last_model_use = time.monotonic()
            (self.engine.start if start else self.engine.stop)()
        return self.state()

    def paragraph_identity(self, vid, segments):
        path = self.paths[vid]
        if not managed(path, stat.S_ISREG):
            raise VoiceDataError("保存的参考录音已不可用。")
        with path.open("rb") as audio:
            raw = audio.read(MAX_WAV + 1)
        if len(raw) > MAX_WAV:
            raise VoiceDataError("保存的参考录音超过限制。")
        context = {
            "revision": path.name, "transcript": self.voices[vid]["transcript"],
            "backend": type(self.engine).__qualname__,
            "model_revision": getattr(self.engine, "config", {}).get("model_revision"),
            "generation": SYNTHESIS_DEFAULTS, "segments": segments,
        }
        if getattr(self.engine, "native_gpu", False):
            context["assembly_version"] = 1
        identity = sha256(json.dumps(context, sort_keys=True, default=str).encode("utf-8"))
        identity.update(raw)
        return identity.hexdigest()

    def saved_prefix(self, jid, text, vid, segments, identity):
        if not isinstance(jid, str) or not OWNED_ID.fullmatch(jid) or jid not in self.jobs:
            raise ValueError("找不到可继续的合成记录。")
        old = self.jobs[jid]
        state = old.snapshot()
        count = state.get("segments_done")
        size = state.get("prefix_bytes")
        if (state["status"] not in {"error", "cancelled", "interrupted"}
                or state.get("text") != text or state.get("voice_id") != vid
                or state.get("segments_total") != len(segments)
                or state.get("paragraph_identity") != identity
                or type(count) is not int or not 0 <= count <= len(segments)):
            raise ValueError("原稿、参考录音、转写或引擎已变化，或者没有已保存的段落。请重新生成。")
        attempt = state.get("resume_attempt", 0) if count == state.get("segments_reused") else 0
        attempt = (attempt if type(attempt) is int and 0 <= attempt < 1000000 else 0) + 1
        if count == 0:
            return b"", 0, attempt
        if type(size) is not int or not 0 < size <= 48000 * MAX_PARAGRAPH_AUDIO_SECONDS or size % 2:
            raise ValueError("已保存的段落校验失败。请重新生成。")
        path = old.folder / "prefix.pcm"
        try:
            if not managed(old.folder, stat.S_ISDIR) or not managed(path, stat.S_ISREG):
                raise ValueError("已保存的段落不可读取。请重新生成。")
            with path.open("rb") as audio:
                prefix = audio.read(size)
        except OSError as exc:
            raise ValueError("已保存的段落不可读取。请重新生成。") from exc
        if len(prefix) != size or sha256(prefix).hexdigest() != state.get("prefix_sha256"):
            raise ValueError("已保存的段落校验失败。请重新生成。")
        return prefix, count, attempt

    def completed_take(self, jid, identity, count):
        if not isinstance(jid,str) or not OWNED_ID.fullmatch(jid) or jid not in self.jobs:
            raise ValueError("找不到原来的朗读成品。")
        old = self.jobs[jid]
        state = old.snapshot()
        ends = state.get("segment_ends")
        if (state["status"] != "done" or state.get("paragraph_identity") != identity
                or not isinstance(ends,list) or len(ends) != count
                or any(type(n) is not int or n%2 or n<=p for p,n in zip([0]+ends,ends))
                or ends[-1] > 48000*MAX_PARAGRAPH_AUDIO_SECONDS):
            raise ValueError("原稿、音色或引擎已变化，或成品没有可重读的分段。")
        path = old.folder/"speech.wav"
        if not managed(old.folder,stat.S_ISDIR) or not managed(path,stat.S_ISREG):
            raise ValueError("原成品不可读取。")
        with wave.open(str(path),"rb") as wav:
            if wav.getparams()[:4] != (1,2,24000,ends[-1]//2):
                raise ValueError("原成品格式或长度已变化。")
            data = wav.readframes(ends[-1]//2)
        if sha256(data).hexdigest() != state.get("prefix_sha256"):
            raise ValueError("原成品校验失败。请选择其他成品。")
        source = memoryview(data)
        return state, [source[left:right] for left,right in zip([0]+ends,ends)]

    def plan_manuscript(self, text):
        native = getattr(self.engine, "native_gpu", False)
        sources = []
        draft, segments = plan_text(text, segment_limit=GPU_SEGMENT_LIMIT if native else SEGMENT_LIMIT,
                                    max_segment_chars=GPU_SEGMENT_CHARS if native else MAX_SEGMENT_CHARS,
                                    source_segments=sources)
        return draft, segments, sources

    def submit(self, payload):
        submitted_at = time.perf_counter()
        vid = payload.get("voice_id")
        text, segments, sources = self.plan_manuscript(payload.get("text"))
        with self.lock:
            if not isinstance(vid, str) or vid not in self.voices:
                raise ValueError("请选择已导入的音色。")
            if self.voices[vid]["sample_only"]:
                raise ValueError("示例录音仅供试听。请导入你有权使用的录音进行合成。")
            previously_authorized = self.voices[vid]["authorized"]
            if not previously_authorized and payload.get("authorization_confirmed") is not True:
                raise ValueError("这条录音还没有授权确认。请确认你有权在本次合成使用它。")
            if self.active or self.reference_busy or self.closing.is_set():
                raise BusyError("工作台正在处理请求，请稍后再试。")
            if not previously_authorized:
                try:
                    path = self.paths[vid]
                    if not managed(path, stat.S_ISREG):
                        raise ValueError("Invalid saved reference")
                    with path.open("rb") as wav:
                        validate_reference_wav(wav.read(MAX_WAV + 1))
                except (ValueError, OSError) as exc:
                    raise ValueError("旧录音不符合当前参考 WAV 要求。请重新导出为未压缩 PCM WAV，再导入。") from exc
            is_paragraph = len(segments) > 1
            identity = self.paragraph_identity(vid, segments) if is_paragraph else None
            resume_id = payload.get("resume_id")
            prefix, reused, resume_attempt = (b"", 0, 0)
            reread = payload.get("reread_id")
            selected = payload.get("reread_segment")
            parts = None
            takes = None
            native_paragraph = is_paragraph and getattr(self.engine,"native_gpu",False)
            indexed = is_paragraph and (native_paragraph or getattr(self.engine,"engine_name",None) == "本机 CPU")
            verify = payload.get("verify_content",False)
            if type(verify) is not bool or verify and not getattr(self.engine,"native_gpu",False):
                raise ValueError("逐段核对适用于 Windows 原生 GPU 的多段朗读。")
            verify = verify and native_paragraph
            if (reread is not None or selected is not None) and (
                    not indexed or resume_id is not None or not isinstance(reread,str)
                    or type(selected) is not int or not 1 <= selected <= len(segments)):
                raise ValueError("请选择需要重新朗读的一段。")
            if resume_id is not None:
                if not is_paragraph:
                    raise ValueError("这条任务没有可继续的段落。")
                prefix, reused, resume_attempt = self.saved_prefix(resume_id, text, vid, segments, identity)
                takes = self.jobs[resume_id].snapshot()
                reread, selected = takes.get("reread_from"), takes.get("reread_segment")
                verify = takes.get("verify_content",False)
            if reread is not None:
                original, parts = self.completed_take(reread, identity, len(segments))
                if takes is None:
                    takes = original
                    verify = original.get("verify_content", False)
            self.engine.start()
            jid = uuid.uuid4().hex
            record = dict(id=jid, text=text, voice_id=vid, voice_name=self.voices[vid]["name"], status="queued", stage="waiting_model",
                          first_pcm_ms=None, onset_ms=None, eof_ms=None, wav_url=None, error=None,
                          segments_total=len(segments), segments_done=0,
                          created=datetime.now().astimezone().isoformat(timespec="microseconds"))
            if is_paragraph:
                record.update(paragraph_identity=identity, segments_reused=reused, resume_attempt=resume_attempt)
            if indexed and (not reused or len((takes or {}).get("segment_ends", [])) >= reused):
                settings = takes or {}
                seeds = list(settings.get("segment_seeds", [SYNTHESIS_DEFAULTS["seed"]]*len(segments)))
                if reread and not resume_id:
                    seeds[selected-1] = (seeds[selected-1]+2) % 2**64
                checks = list(settings.get("text_checks", [None]*len(segments)))
                if reread and not resume_id:
                    checks[selected-1] = None
                record.update(segment_texts=segments,segment_sources=sources,segment_seeds=seeds,
                              segment_ends=list(settings.get("segment_ends",[]))[:reused],
                              paragraph_gain_db=settings.get("paragraph_gain_db"),reread_from=reread,reread_segment=selected,
                              verify_content=verify,text_checks=checks)
            folder = self.jobs_dir / jid
            folder.mkdir(exist_ok=False)
            save_json(folder / "record.json", record)
            job = Job(folder, record, active=True, submitted_at=submitted_at)
            self.jobs[jid] = job
            self.active = jid
            if self.voice_cache:
                self.voice_cache.claim_synthesis()
            self.worker = threading.Thread(target=self._generate, args=(job, vid, segments, prefix, parts), name="local-voice-generation")
            self.worker.start()
            return job.snapshot()

    def cancel(self, jid):
        with self.lock:
            return self.jobs[jid].cancel()

    def _generate_paragraph(self, job, segments, params, pending, speak, capture, rate, prefix, parts):
        started = time.monotonic()
        packets = []
        max_bytes = 2 * rate * MAX_PARAGRAPH_AUDIO_SECONDS
        request_id = None
        checksum = sha256()
        reused = job.record["segments_reused"]
        native = getattr(self.engine, "native_gpu", False)
        indexed = "segment_ends" in job.record
        ends = list(job.record.get("segment_ends",[]))
        seeds = list(job.record.get("segment_seeds",[]))
        checks = list(job.record.get("text_checks",[]))
        gain_db = job.record.get("paragraph_gain_db")
        previous_tail = quiet_edge(prefix,rate,tail=True) if native and prefix else 0

        def commit(file, data, number):
            if file.tell() + len(data) > max_bytes:
                raise ValueError("Paragraph audio exceeded the output bound")
            job.check_cancelled()
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
            checksum.update(data)
            extra = {}
            if indexed and number > reused:
                ends.append(file.tell())
                extra = dict(segment_ends=ends.copy(),segment_seeds=seeds.copy(),paragraph_gain_db=gain_db,text_checks=checks.copy())
            job.checkpoint(segments_done=number, prefix_bytes=file.tell(), prefix_sha256=checksum.hexdigest(), **extra)
            arrival_ms = 1000 * (time.monotonic() - started)
            job.append(data, arrival_ms)
            packets.append({"arrival_ms": arrival_ms, "bytes": len(data)})

        with (job.folder / "prefix.pcm").open("xb") as spool:
            if prefix:
                commit(spool, prefix, reused)
            for number, segment in enumerate(segments[reused:], reused + 1):
                job.check_cancelled()
                if parts is not None and number != job.record["reread_segment"]:
                    data = parts[number-1]
                    commit(spool,data,number)
                    previous_tail = quiet_edge(data,rate,tail=True)
                    continue
                remaining = PARAGRAPH_TIMEOUT - (time.monotonic() - started)
                if remaining <= 0:
                    raise TimeoutError("Paragraph generation timed out")
                elapsed_budget = min(480, remaining)
                buffered = bytearray()

                def buffer_segment(data, _arrival_ms):
                    job.check_cancelled()
                    if spool.tell() + len(buffered) + len(data) > max_bytes:
                        raise ValueError("Paragraph audio exceeded the output bound")
                    buffered.extend(data)

                payload = dict(params, input=segment)
                if indexed:
                    payload["seed"] = seeds[number-1]
                if native:
                    payload["verify_content"] = job.record.get("verify_content",False)
                if job.record["resume_attempt"] and number == reused + 1 and type(payload.get("seed")) is int:
                    payload["seed"] = (payload["seed"] + 2 * job.record["resume_attempt"]) % 2**64
                for attempt in range(2 if native and not payload.get("verify_content") else 1):
                    if attempt:
                        job.check_cancelled()
                        buffered.clear()
                        payload["seed"] = (payload["seed"]+2) % 2**64
                        elapsed_budget = min(480, PARAGRAPH_TIMEOUT-(time.monotonic()-started))
                        if elapsed_budget<=0:
                            raise TimeoutError("Paragraph generation timed out")
                    conn = self.engine.connection()
                    job.attach(conn)
                    try:
                        conn.timeout = elapsed_budget
                        row = speak(conn, "/v1/audio/speech", payload, pending, elapsed_budget,
                                    trace_packets=False, on_pcm=buffer_segment,
                                    on_first_pcm=capture.observe if not attempt and number == reused + 1 else None)
                    finally:
                        job.detach()
                        conn.close()
                    if row["finish_reason"]=="stop" and (not native or any(buffered)):
                        break
                if row["finish_reason"] != "stop":
                    raise RuntimeError("模型未确认生成完成，请重试。")
                if native and not any(buffered):
                    raise RuntimeError("这段没有生成有效声音，请重试。")
                frames = row["samples"]
                with wave.open(str(pending), "rb") as wav:
                    if frames <= 0 or wav.getparams()[:4] != (1, 2, rate, frames) or wav.readframes(frames) != buffered:
                        raise ValueError("Paragraph stream and segment waveform differ")
                if request_id is None:
                    request_id = row["request_id"]
                data = buffered
                if indexed:
                    seeds[number-1] = payload["seed"]
                if native:
                    assessment = (row.get("usage") or {}).get("text_check")
                    if job.record.get("verify_content") and assessment is None:
                        raise RuntimeError("引擎未返回逐段核对记录。")
                    if indexed:
                        checks[number-1] = assessment
                        seeds[number-1] = assessment["seed"] if assessment else payload["seed"]
                    if gain_db is None:
                        gain_db = spoken_gain(buffered,rate)
                    data = join_segment(buffered,rate,gain_db,segments[number-2] if number>1 else None,previous_tail)
                    previous_tail = quiet_edge(data,rate,tail=True)
                    if parts is not None and number < len(parts):
                        extra = max(0,target_pause(segment,rate)-previous_tail-quiet_edge(parts[number],rate))
                        data += bytes(2*extra)
                        previous_tail += extra
                commit(spool, data, number)

        total_frames = len(job.buffer) // 2
        with wave.open(str(pending), "wb") as wav:
            wav.setparams((1, 2, rate, total_frames, "NONE", "not compressed"))
            wav.writeframes(job.buffer)
        return dict(request_id=request_id, samples=total_frames, packets=packets,
                    first_audio_ms=packets[0]["arrival_ms"], eof_ms=1000 * (time.monotonic() - started))

    def _generate(self, job, vid, segments, prefix, parts=None):
        conn = capture = None
        failure_message = "本地语音模型未就绪。请查看工作台顶部的引擎状态后再试。"
        try:
            from .speech_client.local_client import speak
            from .speech_client.direct15_results import RATE, load_pcm, onset_frame, playback
            from .speech_client.longtail_recorder import FirstPcmCapture

            deadline = time.monotonic() + 1230
            while True:
                job.check_cancelled()
                phase, message, _ = self.engine.status()
                if phase == "ready":
                    break
                if phase == "error":
                    failure_message = message
                    raise RuntimeError(message)
                if self.closing.wait(.25) or time.monotonic() > deadline:
                    raise RuntimeError("模型未能就绪。")
            model_session = getattr(self.engine, "folder", None)
            job.update(stage="preparing_reference")
            failure_message = "参考声音准备未完成。请先试听该录音，再重新生成。"
            capture = FirstPcmCapture(
                job.folder.parent.parent / "longtail", job.record["id"],
                warm=model_session is not None and self.completed_session == model_session,
                submitted_at=job.submitted_at,
            )
            if self.voice_cache:
                self.voice_cache.settle_synthesis_admission()
            voice = self.voices[vid]
            path = self.paths[vid]
            source = self.voice_cache.resolve(vid, path) if self.voice_cache else self.engine.voice_path(path)
            params = dict(SYNTHESIS_DEFAULTS, ref_audio=source, speed=1.0)
            if voice["transcript"].strip():
                params["ref_text"] = voice["transcript"]
            else:
                params.pop("ref_text", None)
            job.update(status="running", stage="waiting_pcm", voice_id=vid,
                       reference_source="registered" if source != self.engine.voice_path(path) else "original")
            failure_message = "本地引擎未返回完整语音。请检查引擎状态后重试。"
            pending = job.folder / "pending.wav"
            if len(segments) == 1:
                conn = self.engine.connection()
                job.attach(conn)
                row = speak(conn, "/v1/audio/speech", dict(params, input=segments[0]), pending, 480,
                            trace_packets=True, on_pcm=job.append, on_first_pcm=capture.observe)
                if row["finish_reason"] != "stop":
                    raise RuntimeError("模型未确认生成完成，请重试。")
            else:
                row = self._generate_paragraph(job, segments, params, pending, speak, capture, RATE, prefix,parts)
            failure_message = "成品 WAV 未能校验或保存。请查看磁盘空间和数据目录权限后重试。"
            metrics = playback(row, onset_frame(load_pcm(pending, row["samples"])))
            with self.lock:
                job.check_cancelled()
                pending.replace(job.folder / "speech.wav")
                job.end(status="done", stage="done", first_pcm_ms=metrics["first_pcm_ms"], onset_ms=metrics["audible_proxy_ms"],
                        eof_ms=row["eof_ms"], duration_ms=1000*row["samples"]/RATE, stalls=metrics["stalls"],
                        segments_done=len(segments),
                        model_request_id=row["request_id"], wav_url=f"/api/jobs/{job.record['id']}/wav")
                self.completed_session = model_session
                # The finished WAV is authoritative. Keep recoverable PCM only for unfinished jobs.
                try:
                    (job.folder / "prefix.pcm").unlink(missing_ok=True)
                except OSError:
                    logging.getLogger(__name__).warning("Could not remove completed segment cache")
        except Exception as exc:
            with self.lock:
                if job.cancelled.is_set():
                    job.end(status="cancelled", stage="cancelled", error="已取消，可恢复原稿后重新生成。", wav_url=None)
                else:
                    if capture is not None:
                        capture.failure(exc)
                    if getattr(self.engine,"engine_name",None) == "本机 CPU" or getattr(self.engine,"native_gpu",False):
                        from cpu_engine import WorkerSpeechError
                        if isinstance(exc,WorkerSpeechError):
                            failure_message = str(exc)
                        elif isinstance(exc, (ConnectionError, TimeoutError)):
                            failure_message = "本机引擎连接中断。可从同一稿件重试。"
                        logging.getLogger(__name__).warning("Local synthesis failed (%s)",type(exc).__name__)
                    if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
                        failure_message = "磁盘空间不足，成品未保存。请腾出空间后重试。"
                    state = job.snapshot()
                    if len(segments) > 1 and state["status"] == "running" and state["segments_done"] < len(segments):
                        failure_message = f"第 {state['segments_done'] + 1} 段合成失败。{failure_message}"
                    job.end(status="error", stage="error", error=failure_message, wav_url=None)
        finally:
            if conn is not None:
                job.detach()
                conn.close()
            try:
                (job.folder / "pending.wav").unlink(missing_ok=True)
            except OSError:
                logging.getLogger(__name__).warning("Could not remove temporary local speech output")
            if capture is not None:
                try:
                    capture.persist()
                except (OSError, ValueError):
                    logging.getLogger(__name__).warning("Could not save local first-PCM diagnostics")
            with self.lock:
                self.active = None
                self.last_model_use = time.monotonic()
                if self.voice_cache:
                    self.voice_cache.release_synthesis(resume=not self.closing.is_set())
                    if (not self.voice_cache.tensor_preparation and not self.closing.is_set()
                            and self.voices[vid]["authorized"]):
                        self.prepare(vid)

    def close(self):
        self.closing.set()
        with self.lock:
            if self.active:
                self.cancel(self.active)
        if self.worker:
            self.worker.join()
        try:
            if self.voice_cache:
                self.voice_cache.close()
        finally:
            self.engine.close()
