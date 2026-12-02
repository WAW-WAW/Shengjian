"""Inventory and two-step cleanup of this workbench's own local data."""
import json
from pathlib import Path
import re
import secrets
import stat
import time

from .studio_jobs import BusyError, OWNED_ID, VoiceDataError, managed, owned_files, native_feature_file


SESSION = re.compile(r"engine-[a-f0-9]{32}")
END_MARK = ".studio-cleanup.json"
CORE_AUTO_LINK_DISABLED = "model-link.disabled"
PACK_FILE = re.compile(r"(?:[a-f0-9]{32}\.)?(?:pack\.json|weights\.safetensors|excitation\.safetensors)\Z")
SESSION_FILES = {"STOP", "session.json", "server.log", "server-owner.json", "ready.json",
                 "mode", "launcher.log", "command.json", "client.lock", "ar-loader.json", END_MARK}
SLOT = re.compile(r"first-pcm-(?:[0-2][0-9]|3[01])\.(?:json|tmp)")


def has_shutdown_record(folder):
    """Positive evidence for a normal shutdown of this exact private run."""
    if not all((folder / name).is_file() for name in ("session.json", "STOP", "server.log")):
        return False
    if not all(managed(folder / name, stat.S_ISREG) for name in ("session.json", "STOP", "server.log")):
        return False
    manifest = folder / "session.json"
    if manifest.stat().st_size > 65536:
        return False
    try:
        info = json.loads(manifest.read_bytes())
        local = folder.as_posix()
        wsl = "/mnt/" + local[0].lower() + local[2:] if folder.drive else local
        if (not isinstance(info, dict) or info.get("kind") != "cosyvoice3-direct15-local-v1"
                or info.get("run") not in (local, wsl)):
            return False
        with (folder / "server.log").open("rb") as stream:
            stream.seek(max(0, stream.seek(0, 2) - 8192))
            return b"Pipeline stopped." in stream.read()
    except (ValueError, OSError):
        return False


def closed_or_own_ready_session(folder, app):
    if (getattr(app.engine, "can_unload", False) and folder == getattr(app.engine, "folder", None)
            and app.engine.status()[0] == "ready"):
        return True  # Inventory only. A rescan after close requires positive shutdown evidence.
    marker = folder / END_MARK
    if marker.exists():
        if not managed(marker, stat.S_ISREG) or marker.stat().st_size > 65536:
            return False
        try:
            return json.loads(marker.read_bytes()) == {"cleanup": 1, "folder": str(folder)}
        except ValueError:
            return False
    return has_shutdown_record(folder)


class Inventory:
    def __init__(self, app):
        self.root = app.root
        self.files = {key: [] for key in ("voices", "jobs", "cache", "settings")}
        self.counts = dict.fromkeys(self.files, 0)
        self.signature = []
        self.cache_dirs = []
        self.pack_files = []
        self.pack_dir = None
        self.unknown = []
        self.blocked = set()
        if not managed(self.root, stat.S_ISDIR):
            raise VoiceDataError("资料目录位置发生变化，请关闭工作台并检查本机目录。")
        self.library("voices", app.voice_dir, app.voices)
        self.library("jobs", app.jobs_dir, app.jobs)
        items = {p.name: p for p in self.root.iterdir()}
        for name, path in items.items():
            if name in ("voices", "takes"):
                continue
            if name == CORE_AUTO_LINK_DISABLED and managed(path, stat.S_ISREG) and not path.stat().st_size:
                continue  # Empty opt-out contains no profile data and survives a library reset.
            if name == "model-link.json" and managed(path, stat.S_ISREG):
                self.add("settings", path)
            elif name == "acoustic-pack":
                if not managed(path,stat.S_ISDIR):
                    self.unknown_item("cache",path)
                    self.blocked.add("pack")
                    continue
                self.pack_dir = path
                self.cache_dirs.append(path)
                for file in path.iterdir():
                    if PACK_FILE.fullmatch(file.name) and managed(file,stat.S_ISREG):
                        self.pack_files.append(file)
                        self.add("cache",file)
                    else:
                        self.unknown_item("cache",file)
                        self.blocked.add("pack")
            elif name == "longtail" and managed(path, stat.S_ISDIR):
                self.cache_dirs.append(path)
                for file in path.iterdir():
                    if SLOT.fullmatch(file.name) and managed(file, stat.S_ISREG):
                        self.add("cache", file)
                    else:
                        self.unknown_item("cache", file)
            elif SESSION.fullmatch(name) and managed(path, stat.S_ISDIR):
                files = list(path.iterdir())
                if (all(f.name in SESSION_FILES and managed(f, stat.S_ISREG) for f in files)
                        and closed_or_own_ready_session(path, app)):
                    self.cache_dirs.append(path)
                    for file in files:
                        self.add("cache", file, session=True)
                    log = items.get(name + ".log")
                    if log is not None and managed(log, stat.S_ISREG):
                        self.add("cache", log, session=True)
                    elif log is not None:
                        self.unknown_item("cache", log)
                else:
                    self.unknown_item("cache", path)
            elif name.endswith(".log") and SESSION.fullmatch(name[:-4]) and name[:-4] in items:
                continue  # Handled together with its associated session.
            elif name.endswith(".log") and SESSION.fullmatch(name[:-4]):
                self.unknown_item("cache", path)
            elif name in ("model-link.json", "longtail") or SESSION.fullmatch(name):
                self.unknown_item("settings" if name == "model-link.json" else "cache", path)
            else:
                self.unknown.append(str(path))

    def unknown_item(self, group, path):
        self.unknown.append(str(path))
        self.blocked.add(group)

    def library(self, group, directory, index):
        if not managed(directory, stat.S_ISDIR):
            raise VoiceDataError("声音或成品目录位置发生变化，请关闭工作台并检查本机目录。")
        for folder in directory.iterdir():
            key = folder.name.removeprefix(".deleted-")
            if not OWNED_ID.fullmatch(key) or not managed(folder, stat.S_ISDIR):
                self.unknown_item(group, folder)
                continue
            if folder.name == key and key not in index:
                self.unknown_item(group, folder)
                continue
            try:
                entries = owned_files(folder, voice=group == "voices")
            except VoiceDataError:
                self.unknown_item(group, folder)
                continue
            self.counts[group] += 1
            self.signature.append(str(folder))
            for file in entries:
                self.add("cache" if group == "voices" and native_feature_file(file.name) else group,file)

    def add(self, group, path, session=False):
        info = path.lstat()
        self.files[group].append((path, info.st_size))
        if session:
            # A running session may append log bytes up to its confirmed stop.
            self.signature.append(str(path.parent if path.parent != self.root else path))
        else:
            self.signature.append((str(path), info.st_size, info.st_mtime_ns, info.st_ino))
        if group in ("cache", "settings"):
            self.counts[group] += 1

    def stamp(self):
        return frozenset(self.signature), frozenset(self.unknown)

    def report(self):
        result = {name: {"count": self.counts[name], "bytes": sum(size for _, size in files)}
                  for name, files in self.files.items()}
        def location(label, path, detail):
            return {"label": label, "path": str(path), "detail": detail}
        root = self.root
        result.update(root=str(root), total_bytes=sum(item["bytes"] for item in result.values()),
                      unmanaged_count=len(self.unknown), attention=sorted(self.unknown)[:8], locations=[
            location("声音和转写", root / "voices", "导入的副本、声音名称、授权确认和可选转写。"),
            location("成品和历史", root / "takes", "生成的 WAV、任务目标文字及生成中暂存。"),
            location("声学启动加速包",root/"acoustic-pack","可选的模型启动缓存，可单独清理。"),
            location("运行记录", root / "longtail", "本机生成的性能记录。"),
            location("工作进程临时文件", "系统临时目录 · shengjian-worker-*", "本次进程的日志和临时文件随正常退出或清理操作移除。异常退出可能留下残留。"),
            location("引擎偏好", root / "model-link.json", "自动加载、空闲卸载及声学缓存偏好。"),
            location("参考缓存", root/"voices", "原生 GPU 的参考特征保存在对应声音目录，可清理或随声音删除。模型内的特征在卸载时释放。"),
            location("浏览器资料", "浏览器 · 本机工作台地址", "本浏览器此地址的草稿、声音选择与外观设置。其他浏览器或地址请分别清理。"),
            location("模型权重", "models 或启动时指定的模型目录", "由模型准备程序管理，可在不同声音库之间共用。"),
            location("原文件与导出", "原始录音所在目录 · 浏览器下载目录", "自行保存的副本和系统备份由你管理。"),
        ])
        return result


def storage(app):
    with app.lock:
        return Inventory(app).report()


def available(app, inv, action):
    if action not in ("cache", "erase", "pack"):
        raise ValueError("请选择清理缓存或删除个人资料。")
    if app.active or app.reference_busy or app.closing.is_set():
        raise BusyError("请先完成或取消正在进行的合成，再清理资料。")
    if inv.blocked.intersection(inv.files if action == "erase" else {action}):
        raise BusyError("有未识别、使用中或尚未确认关闭的资料。请关闭旧工作台，检查资料目录后再试。")
    phase = app.engine.status()[0]
    if phase == "loading":
        raise BusyError("模型正在启动或释放。请等待该操作完成后重新确认。")
    if phase not in ("cold", "unconfigured") and getattr(app.engine, "can_unload", True) is False:
        raise BusyError("当前模型由其他窗口管理。请先在原启动窗口关闭模型，再清理。")


def preview(app, data):
    action = data.get("action")
    with app.lock:
        inv = Inventory(app)
        available(app, inv, action)
        if action == "pack" and inv.pack_dir is None:
            raise ValueError("当前没有需要清理的声学启动包。")
        token = secrets.token_urlsafe(24)
        app.storage_confirmation = (action, token, time.monotonic() + 300, inv.stamp())
        counts = inv.counts
        if action == "pack":
            size = sum(p.stat().st_size for p in inv.pack_files)/2**20
            summary = f"将释放本工作台已加载的模型，清理 {size:.1f} MiB 声学启动包并关闭其开关。参考声音、转写和成品会保留。"
        elif action == "erase":
            summary = (f"将删除 {counts['voices']} 个声音及转写、{counts['jobs']} 条生成记录及 WAV、工作台缓存和引擎偏好，"
                       "并清除此浏览器当前地址的草稿、声音选择与外观设置。本工作台已加载的模型会关闭。原始录音、另存文件和模型权重保留。")
        else:
            summary = (f"将清理 {counts['cache']} 个本地运行文件及本工作台的参考缓存，关闭本工作台已加载的模型。"
                       "声音、成品、草稿和引擎偏好保留，下次生成时会重新准备。")
        if inv.unknown:
            summary += f" 另有 {len(inv.unknown)} 个非托管项目会保留，请自行检查。"
        return {"action": action, "token": token, "summary": summary, "storage": inv.report()}


def release(app):
    phase = app.engine.status()[0]
    app.reset_reference_cache()
    if phase not in ("cold", "unconfigured"):
        # The linked LocalEngine.close joins its own thread and process.
        getattr(app.engine, "close", app.engine.stop)()
        if app.engine.status()[0] != "cold":
            raise VoiceDataError("当前模型的释放尚未确认，请等待其关闭后重试。")
    app.completed_session = None
    if app.voice_cache and app.voice_cache.cached_ids():
        raise VoiceDataError("参考注册缓存仍有记录，请关闭工作台后重试。")
    return "unloaded" if phase not in ("cold", "unconfigured") else "not_loaded"


def clear_cache(inv):
    # Keep a recognized end marker until the last unlink, so an interrupted
    # cleanup can be continued without mistaking an incomplete run for a live one.
    for folder in inv.cache_dirs:
        if SESSION.fullmatch(folder.name):
            marker = folder / END_MARK
            if not marker.exists():
                with marker.open("x", encoding="utf8") as out:
                    json.dump({"cleanup": 1, "folder": str(folder)}, out)
    for file, _ in inv.files["cache"]:
        if file.name != END_MARK:
            if not managed(file.parent, stat.S_ISDIR) or not managed(file, stat.S_ISREG):
                raise VoiceDataError("运行记录的位置已变化，请重新检查。")
            file.unlink()
    for folder in inv.cache_dirs:
        if SESSION.fullmatch(folder.name):
            (folder / END_MARK).unlink()
        folder.rmdir()


def confirm(app, data):
    action, token = data.get("action"), data.get("token")
    with app.lock:
        current = getattr(app, "storage_confirmation", None)
        if (not current or not isinstance(token, str) or not token.isascii() or current[0] != action
                or not secrets.compare_digest(current[1], token) or time.monotonic() >= current[2]):
            raise BusyError("这次确认已失效。请重新查看清理范围。")
        app.storage_confirmation = None
        inv = Inventory(app)
        available(app, inv, action)
        if current[3] != inv.stamp():
            raise BusyError("资料已变化。请重新查看清理范围后确认。")
        if action == "erase":
            app.library_generation += 1
        model_state = release(app)
        inv = Inventory(app)  # Stopping the engine may finish log writes.
        available(app, inv, action)
        if action == "pack":
            if inv.pack_dir is not None:
                for path in inv.pack_files:
                    if not managed(inv.pack_dir,stat.S_ISDIR) or not managed(path,stat.S_ISREG):
                        raise VoiceDataError("声学包位置已变化。请重新查看清理范围。")
                    path.unlink()
                inv.pack_dir.rmdir()
        else:
            clear_cache(inv)
        if action != "erase" and getattr(app.engine,"settings",{}).get("use_acoustic_pack"):
            if hasattr(app.engine,"save_acoustic_pack"):
                app.engine.save_acoustic_pack(False)
        if action == "erase":
            app.clear_jobs()
            for folder in list(app.voice_dir.iterdir()):
                app.delete_voice(folder.name.removeprefix(".deleted-"))
            for settings, _ in inv.files["settings"]:
                settings.unlink()
            detach = getattr(app, "forget_core", None)
            if detach is not None:
                detach()
        elif action == "cache" and hasattr(app, "clear_worker"):
            app.clear_worker()
        after = Inventory(app)
        verified = (not after.counts["cache"] and not after.cache_dirs
                    and not (after.blocked if action == "erase" else after.blocked & {"cache"}))
        if action == "pack":
            verified = after.pack_dir is None and "pack" not in after.blocked
        if action == "erase":
            verified = (verified and not app.jobs and not any(OWNED_ID.fullmatch(k) for k in app.voices)
                        and not any(OWNED_ID.fullmatch(k) for k in app.paths)
                        and not any(after.counts.values()))
        if not verified:
            raise VoiceDataError("复核发现仍有资料待处理。请检查资料目录并重试。")
        message = "工作台管理的本地个人资料已清理。" if action == "erase" else "工作台缓存已清理。"
        if action == "pack":
            message = "声学启动包已清理。"
        if after.unknown:
            message += f" 保留了 {len(after.unknown)} 个非托管项目。"
        return {"message": message, "verified": True, "model_state": model_state,
                "library_generation": app.library_generation, "storage": after.report()}
