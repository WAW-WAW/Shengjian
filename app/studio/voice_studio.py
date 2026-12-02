"""Start the private CosyVoice3 desktop studio on the IPv4 loopback interface."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import stat
import time

HERE = Path(__file__).resolve().parent
from .studio_input import MAX_WAV, ReferenceTooLarge
from .studio_jobs import BusyError, Studio, VoiceDataError, managed
from .studio_media import EXPORTS, ExportError, MediaBusy
from . import studio_storage

ASSETS = {"/": ("index.html", "text/html; charset=utf-8"),
          "/guide.html": ("guide.html", "text/html; charset=utf-8"),
          "/guide.css": ("guide.css", "text/css; charset=utf-8"),
          "/appearance.js": ("appearance.js", "text/javascript; charset=utf-8"),
          "/studio.css": ("studio.css", "text/css; charset=utf-8"),
          "/studio-motion.js": ("studio-motion.js", "text/javascript; charset=utf-8"),
          "/studio-review.js": ("studio-review.js", "text/javascript; charset=utf-8"),
          "/studio.js": ("studio.js", "text/javascript; charset=utf-8")}
MAX_JSON = 4 * ((MAX_WAV + 2) // 3) + 65536
MAX_CONTROL_JSON = 16 * 1024
VOICE_ID = r"([0-9a-f]{32})"


class Handler(BaseHTTPRequestHandler):
    server_version = "LocalVoice/1"
    timeout = 30

    def log_message(self, fmt, *args):
        # Polling the engine and job is normal, and synthesis texts and paths are private.
        pass

    def send_common(self, status, mime, size=None):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; connect-src 'self'; "
                         "media-src 'self' blob:; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
                         "object-src 'none'; frame-ancestors 'none'")
        if size is not None:
            self.send_header("Content-Length", str(size))

    def send_json(self, status, obj):
        body = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_common(status, "application/json; charset=utf-8", len(body))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def local_request(self):
        port = self.server.server_port
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        host = self.headers.get("Host", "").lower()
        origin = self.headers.get("Origin")
        fetch_site = self.headers.get("Sec-Fetch-Site")
        if (len(self.headers.get_all("Host", [])) != 1 or len(self.headers.get_all("Origin", [])) > 1
                or len(self.headers.get_all("Sec-Fetch-Site", [])) > 1 or host not in hosts
                or (origin is not None and origin.lower() != f"http://{host}")
                or (fetch_site is not None and fetch_site not in ("none", "same-origin"))):
            self.send_json(403, {"error": "此工作台只接受本机同源请求。"})
            return False
        return True

    def body_size(self):
        lengths = self.headers.get_all("Content-Length", [])
        if (self.headers.get("Transfer-Encoding") is not None or len(lengths) > 1
                or lengths and not re.fullmatch(r"[0-9]{1,12}", lengths[0])):
            raise ValueError("请求长度格式无效。")
        return int(lengths[0]) if lengths else 0

    def file(self, path, mime, *, wav=False, downloadable=False):
        try:
            source = path.open("rb")
        except FileNotFoundError:
            self.send_json(404, {"error": "本机找不到这个文件。"})
            return
        with source:
            disposition = f'inline; filename="shengjian-ai-{path.parent.name[:10]}.wav"' if downloadable else None
            self.stream_file(source, mime, wav=wav, disposition=disposition)

    def stream_file(self, source, mime, *, wav=False, disposition=None):
        total = source.seek(0, 2)
        start, end = 0, total - 1
        requested = self.headers.get("Range") if wav else None
        if requested:
            m = re.fullmatch(r"bytes=([0-9]{0,12})-([0-9]{0,12})", requested)
            if m and (m[1] or m[2]):
                if m[1]:
                    start = int(m[1])
                    end = min(end, int(m[2])) if m[2] else end
                else:
                    start = max(0, total - int(m[2]))
            if not m or not (m[1] or m[2]) or start > end or start >= total:
                self.send_common(416, mime, 0)
                self.send_header("Content-Range", f"bytes */{total}")
                self.end_headers()
                return
        self.send_common(206 if requested else 200, mime, end - start + 1)
        if wav:
            self.send_header("Accept-Ranges", "bytes")
        if requested:
            self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
        if disposition:
            self.send_header("Content-Disposition", disposition)
        self.end_headers()
        if self.command != "HEAD":
            source.seek(start)
            left = end - start + 1
            while left:
                part = source.read(min(65536, left))
                if not part:
                    break
                self.wfile.write(part)
                left -= len(part)

    def export_job(self, app, job_id, extension):
        if extension not in EXPORTS or extension != "wav" and not app.media:
            self.send_json(400, {"error": "此本机工作台不支持选择的导出格式。"})
            return
        with app.lock:
            job = app.jobs[job_id]
            if job.snapshot()["status"] != "done":
                self.send_json(409, {"error": "成品尚未生成。"})
                return
            folder = app.jobs_dir / job_id
            target = folder / "speech.wav"
            if (job.folder != folder or not managed(app.jobs_dir, stat.S_ISDIR)
                    or not managed(folder, stat.S_ISDIR) or not managed(target, stat.S_ISREG)):
                raise VoiceDataError("找不到这个成品文件。")
            source = target.open("rb")
        disposition = f'attachment; filename="shengjian-ai-{job_id}.{extension}"'
        with source:
            if extension == "wav":
                self.stream_file(source, "audio/wav", wav=True, disposition=disposition)
            else:
                with app.media.export(source, extension) as (path, mime), path.open("rb") as converted:
                    self.stream_file(converted, mime, disposition=disposition)

    def do_HEAD(self):
        self.do_GET()

    def do_OPTIONS(self):
        if self.local_request():
            self.send_json(405, {"error": "工作台不提供跨来源接口。"})

    def do_GET(self):
        if not self.local_request():
            return
        path = self.path.partition("?")[0]
        app = self.server.studio
        try:
            if path in ASSETS:
                name, mime = ASSETS[path]
                self.file(HERE / "studio_web" / name, mime)
            elif path == "/api/state":
                using_page = self.command == "GET" and self.headers.get("X-Shengjian-Workspace") == "active"
                self.send_json(200, app.state(workspace_in_use=using_page))
            elif path == "/api/storage":
                self.send_json(200, studio_storage.storage(app))
            elif path in app.example_paths:
                self.file(app.example_paths[path], "audio/wav", wav=True)
            elif match := re.fullmatch(rf"/api/voices/{VOICE_ID}/wav", path):
                self.file(app.paths[match[1]], "audio/wav", wav=True)
            elif match := re.fullmatch(r"/api/jobs/([0-9a-f]{32})/export/([a-z0-9]{2,8})", path):
                self.export_job(app, match[1], match[2])
            elif match := re.fullmatch(r"/api/jobs/([0-9a-f]{32})(?:/(pcm|wav))?", path):
                job = app.jobs[match[1]]
                state = job.snapshot()
                if match[2] is None:
                    self.send_json(200, state)
                elif match[2] == "wav":
                    if state["status"] == "done":
                        self.file(job.folder / "speech.wav", "audio/wav", wav=True, downloadable=True)
                    else:
                        self.send_json(409, {"error": "成品尚未生成。"})
                elif state["status"] in ("error", "cancelled", "interrupted", "cancelling"):
                    self.send_json(409, {"error": state.get("error") or "正在取消合成。"})
                else:
                    self.send_common(200, "application/octet-stream")
                    self.send_header("X-Sample-Rate", "24000")
                    self.send_header("X-Channels", "1")
                    self.send_header("X-Bit-Depth", "16")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.close_connection = True
                    if self.command != "HEAD":
                        for part in job.pcm_parts():
                            self.wfile.write(part)
                            self.wfile.flush()
            else:
                self.send_json(404, {"error": "没有这个页面。"})
        except KeyError:
            self.send_json(404, {"error": "找不到此音色或成品。"})
        except MediaBusy as exc:
            self.send_json(409, {"error": str(exc)})
        except ExportError as exc:
            self.send_json(400, {"error": str(exc)})
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError):
            pass  # Stopping the browser preview leaves synthesis and saving intact.
        except (VoiceDataError, OSError):
            self.send_json(503, {"error": "无法读取完整资料目录。请检查数据位置和文件权限后重试。"})

    def do_POST(self):
        if not self.local_request():
            return
        if self.headers.get_content_type() != "application/json":
            self.send_json(415, {"error": "请以 JSON 提交请求。"})
            return
        try:
            path = self.path.partition("?")[0]
            app = self.server.studio
            generation = None
            if path == "/api/voices":
                with app.lock:
                    generation = app.library_generation
            size = self.body_size()
            audio_input = path in ("/api/voices", "/api/voices/check") or re.fullmatch(rf"/api/voices/{VOICE_ID}/replace", path)
            transcript_input = re.fullmatch(rf"/api/voices/{VOICE_ID}/(?:transcript|transcribe)", path)
            limit = MAX_JSON if audio_input else (48 * 1024 if transcript_input else MAX_CONTROL_JSON)
            if size > limit:
                reason = "参考音频请求超过上传限制。" if audio_input else "请求正文过长。"
                self.send_json(413, {"error": reason})
                return
            if size <= 0:
                raise ValueError("请求为空。")
            raw = self.rfile.read(size)
            if len(raw) != size:
                raise ValueError("请求正文不完整。")
            try:
                data = json.loads(raw)
            except (ValueError, UnicodeError, RecursionError):
                raise ValueError("请求 JSON 格式无效。") from None
            if not isinstance(data, dict):
                raise ValueError("请求格式无效。")
            if path == "/api/text/preview":
                _, readings, sources = app.plan_manuscript(data.get("text"))
                self.send_json(200, {"segments": [{"text": s, "reading": r} for s, r in zip(sources, readings)]})
            elif path == "/api/voices/check":
                self.send_json(200, app.inspect_voice(data))
            elif path == "/api/voices":
                self.send_json(201, app.import_voice(data, generation=generation))
            elif match := re.fullmatch(rf"/api/voices/{VOICE_ID}/rename", path):
                self.send_json(200, app.rename_voice(match[1], data.get("name")))
            elif match := re.fullmatch(rf"/api/voices/{VOICE_ID}/replace", path):
                self.send_json(200, app.replace_voice(match[1], data))
            elif match := re.fullmatch(rf"/api/voices/{VOICE_ID}/prepare", path):
                self.send_json(200, app.prepare(match[1]))
            elif match := re.fullmatch(rf"/api/voices/{VOICE_ID}/transcript", path):
                self.send_json(200, app.save_transcript(match[1], data))
            elif match := re.fullmatch(rf"/api/voices/{VOICE_ID}/transcribe", path):
                self.send_json(200, app.preview_transcript(match[1], data))
            elif path == "/api/jobs":
                self.send_json(202, app.submit(data))
            elif path == "/api/jobs/clear":
                if data.get("confirmed") is not True:
                    raise ValueError("请确认清空全部生成记录和工作台保存的成品 WAV。")
                self.send_json(200, app.clear_jobs())
            elif match := re.fullmatch(r"/api/jobs/([0-9a-f]{32})/cancel", path):
                self.send_json(200, app.cancel(match[1]))
            elif path == "/api/storage/preview":
                self.send_json(200, studio_storage.preview(app, data))
            elif path == "/api/storage/confirm":
                self.send_json(200, studio_storage.confirm(app, data))
            elif path == "/api/engine/acoustic-pack":
                self.send_json(200,app.set_acoustic_pack(data))
            elif path == "/api/engine/warm-on-open":
                self.send_json(200, app.set_warm_on_open(data))
            elif path == "/api/engine/idle-minutes":
                self.send_json(200, app.set_idle_minutes(data))
            elif path in ("/api/engine/start", "/api/engine/stop"):
                self.send_json(200, app.control(path.endswith("/start")))
            else:
                self.send_json(404, {"error": "找不到这个操作。"})
        except ReferenceTooLarge as exc:
            self.send_json(413, {"error": str(exc)})
        except UnicodeError:
            self.send_json(400, {"error": "请求中的文字编码无效。"})
        except ValueError as exc:
            self.send_json(400, {"error": str(exc)[:360]})
        except (BusyError, MediaBusy) as exc:
            self.send_json(409, {"error": str(exc)})
        except PermissionError:
            self.send_json(403, {"error": "无法更改这条资料，请确认它属于你的声音库，且文件可以写入。"})
        except VoiceDataError as exc:
            self.send_json(409, {"error": str(exc)})
        except KeyError:
            self.send_json(404, {"error": "找不到此音色或生成记录，请刷新工作台。"})
        except TimeoutError:
            message = "本机转写等待超时。可以直接填写转写后保存。" if path.endswith("/transcribe") else "读取请求超时，请重试。"
            self.send_json(408, {"error": message})
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except (RuntimeError, OSError):
            if path.startswith("/api/storage/"):
                self.send_json(503, {"error": "清理尚未确认完成。请关闭使用相关文件的程序，查看资料目录后重试。"})
            elif self.server.studio.engine.status()[0] == "unconfigured":
                self.send_json(503, {"error": "请重新打开声间启动器，自动检查模型和显卡。"})
            else:
                self.send_json(503, {"error": "本机服务暂时无法完成操作，请检查模型状态或重试。"})

    def do_DELETE(self):
        if not self.local_request():
            return
        path = self.path.partition("?")[0]
        try:
            if self.body_size():
                raise ValueError("删除操作无需请求正文。")
            if match := re.fullmatch(rf"/api/voices/{VOICE_ID}", path):
                self.send_json(200, self.server.studio.delete_voice(match[1]))
            elif match := re.fullmatch(r"/api/jobs/([0-9a-f]{32})", path):
                self.send_json(200, self.server.studio.delete_job(match[1]))
            else:
                self.send_json(404, {"error": "找不到此音色或生成记录。"})
        except ValueError as exc:
            self.send_json(400, {"error": str(exc)})
        except BusyError as exc:
            self.send_json(409, {"error": str(exc)})
        except PermissionError:
            self.send_json(403, {"error": "当前无法删除这个录音。"})
        except KeyError:
            self.send_json(404, {"error": "找不到此音色或生成记录。"})
        except VoiceDataError as exc:
            self.send_json(503, {"error": str(exc)})
        except OSError:
            self.send_json(503, {"error": "无法完成删除，请关闭正在使用这个文件的程序后重试。"})


class StudioServer(ThreadingHTTPServer):
    last_idle_check = 0.0

    def service_actions(self):
        super().service_actions()
        now = time.monotonic()
        if self.studio is not None and now - self.last_idle_check >= 5:
            self.last_idle_check = now
            self.studio.release_idle_engine()


def make_server(address, studio):
    if address[0] != "127.0.0.1":
        raise ValueError("工作台仅监听 127.0.0.1。")
    server = StudioServer(address, Handler)
    server.studio = studio
    return server
