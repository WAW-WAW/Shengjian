"""Download a pinned asset with resumable, bounded HTTP ranges and an atomic final SHA-256 check."""
import concurrent.futures
import hashlib
from http.client import IncompleteRead
import json
import os
from pathlib import Path
import re
import shutil
import time
from urllib.request import Request, urlopen


CHUNK = 4 * 1024**2
READ = 256 * 1024


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def write_json(path, data):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(data, sort_keys=True), encoding="utf8")
    os.replace(temp, path)


def open_asset(url, first=None, last=None):
    headers = {"User-Agent": "Shengjian-Windows/1", "Accept-Encoding": "identity"}
    if first is not None:
        headers["Range"] = f"bytes={first}-{last}"
    return urlopen(Request(url, headers=headers), timeout=60)


def interval(url, dst, index, size, chunk):
    start = index * chunk
    end = min(size, start + chunk) - 1
    # Keep progress made inside this chunk when a connection breaks.
    for attempt in range(4):
        try:
            with open_asset(url, start, end) as src:
                matched = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", src.headers.get("Content-Range", ""))
                if src.status != 206 or not matched or tuple(map(int, matched.groups())) != (start, end, size):
                    raise RangeUnavailable("The server did not honor the requested range")
                with dst.open("r+b") as out:
                    out.seek(start)
                    while start <= end:
                        block = src.read(min(READ, end - start + 1))
                        if not block:
                            raise OSError("Download interrupted")
                        out.write(block)
                        start += len(block)
            return index
        except RangeUnavailable:
            raise
        except (OSError, EOFError, IncompleteRead) as exc:
            if start > end:
                return index
            if attempt == 3:
                raise OSError("下载中断，重新启动会继续已完成的部分。") from exc
            time.sleep(1 + attempt)


class RangeUnavailable(Exception):
    pass


def ranged(spec, partial, record):
    size = spec["size"]
    count = (size + CHUNK - 1) // CHUNK
    try:
        saved = json.loads(record.read_bytes())
        done = set(saved["done"])
        if (saved["hash"] != spec["sha256"] or saved["chunk"] != CHUNK or
                partial.stat().st_size != size or not all(type(i) is int and 0 <= i < count for i in done)):
            raise ValueError
    except (OSError, ValueError, KeyError, TypeError):
        done = set()
        with partial.open("wb") as out:
            out.truncate(size)
        write_json(record, {"hash": spec["sha256"], "chunk": CHUNK, "done": []})
    pending = sorted(set(range(count)) - done)
    last_report = time.monotonic()
    if done:
        print(f"  继续下载 {len(done)}/{count} 块", flush=True)
    # Keep only a small window in flight. Servers without Range support switch
    # directly to a single full transfer rather than opening a request per chunk.
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        todo = iter(pending)
        futures = set()
        def queue_next():
            i = next(todo, None)
            if i is not None:
                futures.add(pool.submit(interval, spec["url"], partial, i, size, CHUNK))
        for _ in range(6):
            queue_next()
        while futures:
            ready, futures = concurrent.futures.wait(futures, return_when=concurrent.futures.FIRST_COMPLETED)
            for future in ready:
                done.add(future.result())
                write_json(record, {"hash": spec["sha256"], "chunk": CHUNK, "done": sorted(done)})
                if time.monotonic() - last_report > 4 or len(done) == count:
                    print(f"  {len(done) * 100 // count}% · {len(done)}/{count} 块", flush=True)
                    last_report = time.monotonic()
                queue_next()


def fetch(target, spec, offline=None):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and target.stat().st_size == spec["size"] and digest(target) == spec["sha256"]:
        return
    partial = target.with_name(target.name + "." + spec["sha256"][:12] + ".partial")
    record = partial.with_suffix(".chunks.json")
    if offline is not None:
        with Path(offline).open("rb") as src, partial.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=4 * 1024**2)
    else:
        use_full = spec["size"] <= CHUNK
        if not use_full:
            try:
                ranged(spec, partial, record)
            except RangeUnavailable:
                use_full = True
        if use_full:
            record.unlink(missing_ok=True)
            for attempt in range(4):
                try:
                    with open_asset(spec["url"]) as src, partial.open("wb") as dst:
                        shutil.copyfileobj(src, dst, length=READ)
                    if partial.stat().st_size != spec["size"]:
                        raise OSError("文件下载不完整。")
                    break
                except (OSError, EOFError, IncompleteRead):
                    if attempt == 3:
                        raise
                    time.sleep(attempt + 1)
    if partial.stat().st_size != spec["size"] or digest(partial) != spec["sha256"]:
        record.unlink(missing_ok=True)
        partial.unlink(missing_ok=True)
        raise ValueError(f"{target.name} 的 SHA-256 校验失败。请重新启动以重试。")
    os.replace(partial, target)
    record.unlink(missing_ok=True)
