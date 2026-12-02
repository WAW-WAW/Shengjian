"""Workstation adapter for the optional, already installed native CPU voice worker."""
from contextlib import closing
from http.client import HTTPConnection
import json
import os
from pathlib import Path
from secrets import token_urlsafe
import subprocess
import threading
from time import monotonic
import uuid


class WorkerSpeechError(RuntimeError):
    """A concise user-facing reference or text error from the local worker."""


class WorkerConnection(HTTPConnection):
    def __init__(self, port, key, timeout=480):
        super().__init__("127.0.0.1", port, timeout=timeout)
        self.worker_key = key

    def request(self, method, url, body=None, headers=None, *, encode_chunked=False):
        checked = dict(headers or {})
        checked["X-Shengjian-Worker-Key"] = self.worker_key
        return super().request(method, url, body, checked, encode_chunked=encode_chunked)

    def getresponse(self):
        response = super().getresponse()
        if response.status == 422:
            body = response.read(1024)
            try:
                message = json.loads(body).get("error")
            except (ValueError, AttributeError):
                message = None
            raise WorkerSpeechError(message if isinstance(message,str) and 0<len(message)<150
                                    else "本机引擎无法使用这段参考录音。")
        return response


class CpuEngine:
    can_unload = True
    can_preview_transcript = True
    engine_name = "本机 CPU"
    session_prefix = "cpu-"
    voice_path = staticmethod(str)

    def __init__(self, config, data_root, settings, save_settings):
        self.config = dict(config, voices_root=str(Path(data_root)/"voices"))
        self.work_root = Path(self.config["work_root"])
        self.python = Path(self.config["python"])
        self.worker = Path(__file__).parent/"cpu_service.py"
        if not (self.python.is_file() and self.worker.is_file() and self.work_root.is_dir()):
            raise ValueError(f"{self.engine_name} 引擎文件不完整。请检查声间的安装位置。")
        self.warm_on_open = settings.get("warm_on_open") is True
        minutes = settings.get("idle_minutes")
        self.idle_minutes = minutes if type(minutes) is int and minutes in (0,5,15,30) else 15
        self.settings = settings
        self.save_settings = save_settings
        self.lock = threading.RLock()
        self.thread = None
        self.stop_signal = threading.Event()
        self.folder = None
        self.port = self.key = None
        self.state = ("cold", f"{self.engine_name} 待启动。点击合成会自动加载。", None)

    def status(self):
        with self.lock:
            return self.state

    def set_state(self, phase, message, elapsed=None):
        with self.lock:
            self.state = phase,message,elapsed

    def _set(self, phase, message, elapsed=None):
        self.set_state(phase,message,elapsed)

    def save_warm_on_open(self, enabled):
        updated = dict(self.settings,warm_on_open=enabled)
        self.save_settings(updated)
        self.settings.update(updated)
        self.warm_on_open = enabled

    def save_idle_minutes(self, minutes):
        updated = dict(self.settings,idle_minutes=minutes)
        self.save_settings(updated)
        self.settings.update(updated)
        self.idle_minutes = minutes

    def save_acoustic_pack(self, enabled):
        updated = dict(self.settings,use_acoustic_pack=enabled)
        self.save_settings(updated)
        self.settings.update(updated)

    def start(self):
        with self.lock:
            if self.thread and self.thread.is_alive():
                if self.stop_signal.is_set():
                    raise RuntimeError(f"{self.engine_name} 引擎正在释放，请稍后重试。")
                return
            self.folder = self.work_root/(self.session_prefix+uuid.uuid4().hex)
            self.folder.mkdir()
            self.stop_signal = threading.Event()
            self._pack_for_start = self.settings.get("use_acoustic_pack") is True
            self.key = token_urlsafe(30)
            self.port = None
            self.state = ("loading",f"正在启动{self.engine_name} 合成引擎。",None)
            self.thread = threading.Thread(target=self._run,name=self.session_prefix+"worker",daemon=False)
            self.thread.start()

    def stop(self):
        with self.lock:
            if self.thread and self.thread.is_alive():
                self.stop_signal.set()
                self.state = ("loading",f"正在释放{self.engine_name} 引擎。",None)
            else:
                self.state = ("cold",f"{self.engine_name} 已释放。",None)

    def close(self):
        self.stop()
        if self.thread:
            self.thread.join()

    def connection(self):
        with self.lock:
            if self.state[0] != "ready" or self.port is None:
                raise RuntimeError(f"{self.engine_name} 模型未就绪。")
            return WorkerConnection(self.port,self.key)

    def _run(self):
        start = monotonic()
        proc = None
        error = None
        folder = self.folder
        config_path = folder/"config.json"
        try:
            launch_config = dict(self.config,owner_pid=os.getpid())
            if getattr(self, "native_gpu", False):
                launch_config["use_acoustic_pack"] = self._pack_for_start
            config_path.write_text(json.dumps(launch_config,ensure_ascii=False),"utf8")
            env = dict(os.environ,SHENGJIAN_CPU_WORKER_KEY=self.key,
                       HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
                       PYTHONNOUSERSITE="1",PYTHONDONTWRITEBYTECODE="1",
                       TEMP=str(folder),TMP=str(folder))
            if self.config.get("backend") != "windows-cosy":
                env.update(SHENGJIAN_GPU_DISABLE="1", CUDA_VISIBLE_DEVICES="")
            if os.name == "nt":
                windows = Path(os.environ.get("SystemRoot") or os.environ["WINDIR"])
                env["PATH"] = os.pathsep.join(map(str, (self.python.parent, windows / "System32", windows)))
            with (folder/"worker.log").open("xb") as log:
                proc = subprocess.Popen([str(self.python),"-B","-u",str(self.worker),
                                         "--session",str(folder),"--config",str(config_path)],
                                        cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT,
                                        creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
                self._serve(proc,folder,start)
        except (OSError,ValueError,RuntimeError,TimeoutError) as exc:
            error = str(exc)
        finally:
            try:
                self._shutdown(proc)
                config_path.unlink(missing_ok=True)
            except (OSError, subprocess.TimeoutExpired):
                error = f"{self.engine_name} 引擎释放未完成。请关闭工作台启动窗口。"
            with self.lock:
                self.port = self.key = None
                if self.stop_signal.is_set() or error is None:
                    self.state = ("cold",f"{self.engine_name} 已释放。",None)
                else:
                    self.state = ("error",error,None)

    def _serve(self, proc, folder, started):
        while not self.stop_signal.wait(.15):
            ready = folder/"ready.json"
            if proc.poll() is not None and (self.port is not None or not ready.is_file()):
                raise RuntimeError(f"{self.engine_name} 引擎提前退出（{proc.returncode}）。可点击重试。")
            if self.port is not None:
                continue
            if monotonic()-started > 95:
                raise TimeoutError(f"{self.engine_name} 引擎启动超时。可点击重试。")
            if not ready.is_file():
                continue
            receipt = json.loads(ready.read_bytes())
            port = receipt.get("port")
            if receipt.get("status") == "error":
                reasons = {"gpu":"未检测到支持 BF16 的 NVIDIA 显卡。请检查显卡驱动或使用 CPU 入口。",
                           "memory":"可用内存或显存不足。释放其他任务后可重试。",
                           "component":"未找到所需运行组件。请检查安装目录和驱动。"}
                raise ValueError(reasons.get(receipt.get("reason"),f"{self.engine_name} 引擎未能加载。可点击重试。"))
            if (receipt.get("status") != "ready" or proc.pid not in (receipt.get("pid"), receipt.get("launcher_pid"))
                    or type(port) is not int or not 1 <= port <= 65535):
                raise ValueError(f"{self.engine_name} 引擎返回了无效的启动回执。")
            with closing(WorkerConnection(port,self.key,timeout=4)) as conn:
                conn.request("GET","/health")
                response = conn.getresponse()
                health = json.loads(response.read())
                if response.status != 200 or health.get("status") != "healthy":
                    raise ValueError(f"{self.engine_name} 引擎健康检查失败。")
            with self.lock:
                if not self.stop_signal.is_set():
                    self.port = port
                    if getattr(self,"native_gpu",False):
                        self.pack_status = receipt.get("acoustic_pack","off")
                    self.state = ("ready",f"{self.engine_name} 已就绪。可连续生成。",1000*(monotonic()-started))

    def _shutdown(self, proc):
        if proc is None or proc.poll() is not None:
            return
        if self.port is not None:
            try:
                with closing(WorkerConnection(self.port,self.key,timeout=4)) as conn:
                    conn.request("POST","/shutdown",b"")
                    conn.getresponse().read()
                proc.wait(timeout=7)
            except (OSError,subprocess.TimeoutExpired):
                pass
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=8)


class GpuEngine(CpuEngine):
    engine_name = "Windows 原生 GPU"
    session_prefix = "gpu-"
    native_gpu = True
    pack_status = "off"

    def clear_reference_cache(self):
        with self.lock:
            if self.state[0] != "ready" or self.port is None:
                return False
            port, key = self.port, self.key
        try:
            with closing(WorkerConnection(port, key, timeout=4)) as conn:
                conn.request("POST", "/v1/reference/clear", b"")
                response = conn.getresponse()
                response.read()
                return response.status == 200
        except OSError:
            return False
