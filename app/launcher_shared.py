"""Atomic per-library settings and cooperative reopening on Windows."""
from contextlib import contextmanager
import hashlib
import json
import os
from tempfile import NamedTemporaryFile
from pathlib import Path
from studio_reopen import reopen_running


def write_link(settings, record):
    with NamedTemporaryFile("w", encoding="utf-8", dir=settings.parent, delete=False) as file:
        temporary = Path(file.name)
        json.dump(record, file, ensure_ascii=False)
    try:
        os.replace(temporary, settings)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def data_session(data, *, reopen_port=None, backend="default"):
    """Only one Windows preview can recover or change this library at a time."""
    if os.name != "nt":
        yield True
        return
    import ctypes
    from ctypes import wintypes
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    api.CreateMutexW.argtypes = (ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR)
    api.CreateMutexW.restype = wintypes.HANDLE
    api.CloseHandle.argtypes = (wintypes.HANDLE,)
    api.CloseHandle.restype = wintypes.BOOL
    key = hashlib.sha256(os.path.normcase(str(data.resolve())).encode("utf8")).hexdigest()
    ctypes.set_last_error(0)
    handle = api.CreateMutexW(None, False, "Local\\Shengjian-Voice-Library-" + key)
    error = ctypes.get_last_error()
    if not handle:
        raise ctypes.WinError(error)
    try:
        if error == 183:  # ERROR_ALREADY_EXISTS
            if reopen_port and reopen_running(data, reopen_port, backend):
                yield False
                return
            raise RuntimeError("这个声音库已在另一个工作台打开。切换引擎时，请先等任务保存，退出原工作台的启动窗口，再打开所选版本。")
        yield True
    finally:
        api.CloseHandle(handle)
