"""Versioned reference features stored alongside the saved voice."""
from contextlib import contextmanager
import ctypes
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import tempfile
import zipfile

import numpy as np

MODEL_FILES = ("campplus.onnx", "speech_tokenizer_v3.onnx")
FIELDS = ("llm_prompt_speech_token", "flow_prompt_speech_token", "flow_prompt_speech_feat", "flow_embedding")
SCHEMA = 1


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf8")


def change_stamp(stream):
    """NTFS ChangeTime catches in-place edits even if LastWriteTime is restored."""
    s = os.fstat(stream.fileno())
    if os.name == "nt":
        import msvcrt
        from ctypes import wintypes
        class BasicInfo(ctypes.Structure):
            _fields_ = [("creation",ctypes.c_int64),("access",ctypes.c_int64),
                        ("write",ctypes.c_int64),("change",ctypes.c_int64),("attrs",wintypes.DWORD)]
        api = ctypes.WinDLL("kernel32",use_last_error=True).GetFileInformationByHandleEx
        api.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
        api.restype = wintypes.BOOL
        info = BasicInfo()
        if not api(msvcrt.get_osfhandle(stream.fileno()),0,ctypes.byref(info),ctypes.sizeof(info)):
            raise ctypes.WinError(ctypes.get_last_error())
        changed = info.change
    else:
        changed = s.st_ctime_ns
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, changed)


@contextmanager
def atomic_output(target):
    # All published records and tensor archives are replaced on the same volume.
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent,prefix="native-features-",suffix=".tmp",delete=False) as stream:
        path = Path(stream.name)
    try:
        with path.open("wb") as output:
            yield output
            output.flush()
            os.fsync(output.fileno())
        os.replace(path,target)
    finally:
        path.unlink(missing_ok=True)


def model_digest(path, index):
    with path.open("rb") as stream:
        stamp=change_stamp(stream)
        record=index/(digest(canonical([str(path.resolve()),stamp]))+".json")
        if record.is_file():
            try:
                value=json.loads(record.read_bytes())
                if len(bytes.fromhex(value))==32:
                    return value
            except (TypeError, ValueError):
                pass
        value=hashlib.file_digest(stream,"sha256").hexdigest()
        if change_stamp(stream)!=stamp:
            raise ValueError("Model file changed during fingerprinting")
    with atomic_output(record) as output:
        output.write(canonical(value))
    return value


class Cache:
    def __init__(self,directory,model_dir,provider="cuda",*,preprocessing_version="1",device_tag=None):
        self.root=Path(directory)
        self.models=Path(model_dir)
        if provider not in ("cuda","cpu"):
            raise ValueError("Expected cuda or cpu")
        if provider == "cuda" and not device_tag:
            raise ValueError("Supply the device UUID and driver version for the CUDA reference cache")
        self.provider=provider
        self.preprocessing_version=str(preprocessing_version)
        self.device_tag=device_tag

    def identity(self,blob):
        if not 0 < len(blob) <= 20*1024**2:
            raise ValueError("Invalid reference size")
        versions={name:metadata.version(name) for name in ("numpy","onnxruntime-gpu","torch")}
        return {"schema":SCHEMA,"reference_sha256":digest(blob),"preprocessing_version":self.preprocessing_version,
                "frontend_sha256":digest(Path(__file__).with_name("native_front.py").read_bytes()),
                "provider":self.provider,"device":self.device_tag if self.provider=="cuda" else "CPU",
                "runtime":versions,"model_sha256":{name:model_digest(self.models/name,self.root/"models") for name in MODEL_FILES}}

    def load(self,path,identity):
        if not path.is_file():
            return None
        try:
            with path.open("rb") as stream:
                with zipfile.ZipFile(stream) as zipf:
                    members=zipf.infolist()
                    if (len(members)!=5 or {i.filename for i in members}!={"meta.npy",*(k+".npy" for k in FIELDS)}
                            or any(i.file_size>2*1024**2 or i.compress_type!=zipfile.ZIP_STORED for i in members)):
                        return None
                stream.seek(0)
                with np.load(stream,allow_pickle=False) as archive:
                    meta=json.loads(archive["meta"].tobytes())
                    if meta["identity"]!=identity:
                        return None
                    arrays={k:archive[k] for k in FIELDS}
            validate(arrays)
            if meta["digests"]!={k:digest(v.tobytes()) for k,v in arrays.items()}:
                return None
            return arrays
        except (OSError, zipfile.BadZipFile, ValueError, EOFError, TypeError, KeyError):
            return None

    def resolve(self, path, blob, build):
        """The worker serializes requests. Atomic publication protects interrupted writes."""
        identity = self.identity(blob)
        cached = self.load(path, identity)
        if cached is not None:
            return cached, True
        raw = build()
        arrays = {key: np.ascontiguousarray(raw[key]) for key in FIELDS}
        validate(arrays)
        if self.identity(blob) != identity:
            raise ValueError("Model or preprocessor changed during reference preparation")
        meta = {"identity": identity, "digests": {k:digest(v.tobytes()) for k,v in arrays.items()}}
        with atomic_output(path) as output:
            np.savez(output, meta=np.frombuffer(canonical(meta),dtype="u1"), **arrays)
        return arrays, False


def validate(arrays):
    llm,flow,mel,emb=(arrays[k] for k in FIELDS)
    if (llm.dtype!=np.int32 or flow.dtype!=np.int32 or mel.dtype!=np.float32 or emb.dtype!=np.float32
            or llm.ndim!=2 or llm.shape[0]!=1 or not 0 < llm.shape[1] <= 2000
            or flow.ndim!=2 or flow.shape[0]!=1 or not 0 < flow.shape[1] <= llm.shape[1]
            or not np.array_equal(flow,llm[:,:flow.shape[1]]) or mel.shape!=(1,2*flow.shape[1],80)
            or emb.shape!=(1,192) or llm.min()<0 or llm.max()>=6561
            or not np.isfinite(mel).all() or not np.isfinite(emb).all()):
        raise ValueError("Invalid reference tensors")
