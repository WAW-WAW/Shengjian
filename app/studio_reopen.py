"""Notify the Windows workbench that already owns this library to open its page."""
from contextlib import contextmanager
import ctypes
from ctypes import wintypes
import hashlib
import os
import threading


def event_name(data, port, backend="default"):
    root = os.path.normcase(str(data.resolve())).encode("utf8")
    return f"Local\\Shengjian-Open-{hashlib.sha256(root).hexdigest()}-{port}-{backend}"


def windows_events():
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    api.OpenEventW.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR)
    api.OpenEventW.restype = wintypes.HANDLE
    api.CreateEventW.argtypes = (ctypes.c_void_p, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR)
    api.CreateEventW.restype = wintypes.HANDLE
    api.SetEvent.argtypes = api.CloseHandle.argtypes = (wintypes.HANDLE,)
    api.SetEvent.restype = api.CloseHandle.restype = wintypes.BOOL
    api.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    api.WaitForSingleObject.restype = wintypes.DWORD
    return api


def reopen_running(data, port, backend="default"):
    if os.name != "nt" or not port:
        return False
    api = windows_events()
    handle = api.OpenEventW(0x0002, False, event_name(data, port, backend))  # EVENT_MODIFY_STATE
    if not handle:
        return False
    try:
        return bool(api.SetEvent(handle))
    finally:
        api.CloseHandle(handle)


@contextmanager
def listen_for_reopen(data, port, open_page, backend="default"):
    if os.name != "nt" or open_page is None:
        yield
        return
    api = windows_events()
    handle = api.CreateEventW(None, False, False, event_name(data, port, backend))
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    closing = threading.Event()

    def listen():
        while api.WaitForSingleObject(handle, 0xffffffff) == 0 and not closing.is_set():
            open_page()

    thread = threading.Thread(target=listen, name="studio-reopen", daemon=True)
    thread.start()
    try:
        yield
    finally:
        closing.set()
        api.SetEvent(handle)
        thread.join()
        api.CloseHandle(handle)
