"""Local Windows workbench for the native two-step CosyVoice GPU engine."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
import signal
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import webbrowser

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
from launcher_shared import data_session, write_link
from studio.studio_media import StudioMedia
from studio.voice_studio import Studio, make_server
from studio_reopen import listen_for_reopen


class MissingModel:
    can_unload = False

    def __init__(self, message):
        self.message = message

    def status(self):
        return "unconfigured", self.message, None

    def start(self):
        raise RuntimeError(self.message)

    def stop(self):
        pass

    close = stop


def engine_for(args, data, work):
    from importlib.util import find_spec
    from gpu_engine import GpuEngine
    from gpu_voice_cache import GpuVoiceCache

    models = args.models.resolve()
    settings = data / "model-link.json"
    record = json.loads(settings.read_text("utf8")) if settings.is_file() else {}
    if not isinstance(record, dict):
        raise ValueError("本地偏好设置无法读取。")
    code = ROOT / "runtime/windows-cosy"
    folder = models / "cosy"
    required = [folder / name for name in (
        "ar.safetensors", "flow.safetensors", "hift.pt", "cosyvoice3.yaml", "campplus.onnx",
        "speech_tokenizer_v3.onnx", "CosyVoice-BlankEN/config.json", "CosyVoice-BlankEN/vocab.json",
        "CosyVoice-BlankEN/merges.txt")]
    asr = [models / "whisper/small.pt", models / "whisper/tokenizer.json"]
    if not all(file.is_file() for file in required + asr):
        return MissingModel("模型文件尚未准备好。请双击 Shengjian.exe 自动准备。"), None
    whisper = find_spec("whisper")
    if not whisper or not whisper.origin:
        return MissingModel("参考录音识别组件缺失。请重新打开 Shengjian.exe 修复依赖。"), None
    config = dict(python=sys.executable, work_root=str(work), backend="windows-cosy",
                  cosy_runtime=str(code), cosy_model=str(folder), whisper_threads=3,
                  whisper_support=str(Path(whisper.origin).parent.parent),
                  whisper_model=str(asr[0]), whisper_tokenizer=str(asr[1]))
    sources = required + asr + sorted((ROOT / "app").rglob("*.py")) + sorted(code.rglob("*.py"))
    sources += [code / "acoustic-layout.json", code / "cosy_special_tokens.json"]
    signature = [(str(f), f.stat().st_size, f.stat().st_mtime_ns) for f in sources]
    config["model_revision"] = hashlib.sha256(json.dumps(signature).encode()).hexdigest()
    engine = GpuEngine(config, data, record, lambda updated: write_link(settings, updated))
    return engine, GpuVoiceCache(engine)


def main():
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, signal.default_int_handler)
    parser = argparse.ArgumentParser(description="声间 · Windows 本地声音工作室")
    parser.add_argument("--engine", choices=("gpu",), default="gpu")
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    parser.add_argument("--data-dir", type=Path, default=Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Shengjian-Open" / "Studio")
    parser.add_argument("--port", type=int, default=17880)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    data = args.data_dir.resolve()
    data.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        owner = stack.enter_context(data_session(data, reopen_port=None if args.no_browser else args.port, backend=args.engine))
        if not owner:
            return
        server = stack.enter_context(make_server(("127.0.0.1", args.port), None))
        session = TemporaryDirectory(prefix="shengjian-worker-")
        stack.callback(lambda: session.cleanup())
        work = Path(session.name)
        engine, cache = engine_for(args, data, work)
        if isinstance(engine, MissingModel):
            raise SystemExit(engine.message)
        app = Studio(data, engine, cache)
        stack.callback(app.close)
        def reset_worker():
            nonlocal session, work
            if app.voice_cache:
                app.voice_cache.close()
            app.engine.close()
            session.cleanup()
            session = TemporaryDirectory(prefix="shengjian-worker-")
            work = Path(session.name)
            app.engine, app.voice_cache = engine_for(args, data, work)
            if ffmpeg:
                app.media = StudioMedia(Path(ffmpeg), work)
        app.forget_core = reset_worker
        app.clear_worker = reset_worker
        try:
            from imageio_ffmpeg import get_ffmpeg_exe
            ffmpeg = get_ffmpeg_exe()
        except (ImportError, RuntimeError):
            ffmpeg = shutil.which("ffmpeg")
        app.media = StudioMedia(Path(ffmpeg), work) if ffmpeg else None
        server.studio = app
        if getattr(engine, "warm_on_open", False):
            engine.start()
        url = f"http://127.0.0.1:{server.server_port}/"
        open_page = None if args.no_browser else lambda: webbrowser.open_new_tab(url)
        stack.enter_context(listen_for_reopen(data, server.server_port, open_page, args.engine))
        print(f"声间 {url}   按 Ctrl+C 结束。", flush=True)
        if open_page:
            open_page()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
