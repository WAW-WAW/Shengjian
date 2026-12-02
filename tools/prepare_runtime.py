"""Prepare the embedded Windows Python and verify real GPU operations before fetching models."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import subprocess
import sys

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))
from asset_download import fetch, write_json
from prepare_models import prepare

# ONNX IR 8, opset 13. Two float32 2x2 inputs, one MatMul, one output.
CUDA_MODEL = bytes.fromhex("080812097368656e676a69616e3a5e0a110a01580a015912015a22064d61744d756c120a637564615f636865636b5a130a0158120e0a0c080112080a0208020a0208025a130a0159120e0a0c080112080a0208020a02080262130a015a120e0a0c080112080a0208020a0208024202100d")
DEVICE_UNAVAILABLE = 23


def packages():
    req = ROOT / "requirements.txt"
    spec = json.loads((TOOLS / "torch-wheel.json").read_bytes())
    wheels = json.loads((TOOLS / "windows-packages.json").read_bytes())
    desired = {w["project"].lower().replace("_", "-"): w["version"] for w in wheels}
    for line in req.read_text().splitlines():
        if line.strip():
            name, version = line.split("==")
            if desired.get(name.lower()) != version:
                raise ValueError(f"运行库清单版本不一致：{name}")
    desired["torch"] = spec["version"]
    return req, spec, wheels, desired


def installed(desired):
    for name, version in desired.items():
        try:
            if metadata.version(name) != version:
                return False
        except metadata.PackageNotFoundError:
            return False
    return True


def ensure_packages(home, desired, req, spec, wheels):
    if installed(desired):
        return
    try:
        metadata.version("pip")
    except metadata.PackageNotFoundError:
        subprocess.run([sys.executable, "-I", "-m", "ensurepip", "--upgrade"], check=True)
    wheel = home / "downloads" / spec["name"]
    print("正在准备 Windows GPU 运行依赖，首次下载可能需要较长时间…", flush=True)
    fetch(wheel, spec)
    def get_package(item):
        print(f"准备 {item['project']} {item['version']}", flush=True)
        fetch(home / "downloads" / item["name"], item)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(get_package, wheels))
    pip = [sys.executable, "-I", "-m", "pip", "--isolated", "--disable-pip-version-check"]
    subprocess.run([*pip, "install", "--no-warn-script-location", "--no-index", "--find-links", str(home / "downloads"),
                    "--cache-dir", str(home / "pip-cache"), str(wheel), "-r", str(req)], check=True)
    subprocess.run([*pip, "check"], check=True)
    if not installed(desired):
        raise RuntimeError("依赖安装不完整，请重新启动。")


def cuda_probe():
    import torch
    import numpy as np
    import onnxruntime as ort
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("所选 GPU 缺少原生 BF16 支持。")
    x = torch.ones((16, 16), device="cuda", dtype=torch.bfloat16)
    if not torch.all(torch.mm(x, x) == 16).item():
        raise RuntimeError("GPU 的 BF16 矩阵运算未通过。")
    torch.cuda.synchronize()
    lib = Path(torch.__file__).resolve().parent / "lib"
    with os.add_dll_directory(str(lib)):
        ort.preload_dlls(cuda=True, cudnn=True, msvc=False, directory=str(lib))
        options = ort.SessionOptions()
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        session = ort.InferenceSession(CUDA_MODEL, sess_options=options, providers=[
            ("CUDAExecutionProvider", {"device_id": 0})])
        if session.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError("ONNX Runtime 无法启用 CUDA。")
        sample = np.array([[1, 2], [3, 4]], dtype=np.float32)
        out, = session.run(None, {"X": sample, "Y": sample})
        if not np.array_equal(out, [[7, 10], [15, 22]]):
            raise RuntimeError("ONNX Runtime 的 GPU 计算未通过。")
    print("已通过 BF16 和 ONNX CUDA 实算检查。", flush=True)


def driver_version():
    result = ctypes.c_int()
    driver = ctypes.WinDLL("nvcuda.dll", winmode=0x800)
    if driver.cuInit(0) or driver.cuDriverGetVersion(ctypes.byref(result)):
        raise RuntimeError("无法访问显卡驱动。")
    return result.value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", required=True, type=Path)
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    home = args.home.resolve()
    req, wheel, wheels, desired = packages()
    ensure_packages(home, desired, req, wheel, wheels)
    import imageio_ffmpeg
    ffmpeg = Path(imageio_ffmpeg.get_ffmpeg_exe())
    probe_stamp = Path(sys.executable).parent / ".gpu-ready.json"
    try:
        previous = json.loads(probe_stamp.read_bytes())
    except (ValueError, OSError):
        previous = {}
    try:
        current = {"device": args.device, "driver": driver_version(), "python": sys.version,
                   "packages": desired, "probe": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   "ffmpeg": [ffmpeg.stat().st_size, ffmpeg.stat().st_mtime_ns]}
        if previous != current:
            cuda_probe()
            subprocess.run([str(ffmpeg), "-version"], stdout=subprocess.DEVNULL, check=True)
            write_json(probe_stamp, current)
    except Exception as exc:
        print(f"GPU 运行检查失败：{exc}", file=sys.stderr, flush=True)
        return DEVICE_UNAVAILABLE
    prepare(home / "models")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"准备失败：{exc}", file=sys.stderr, flush=True)
        sys.exit(1)
