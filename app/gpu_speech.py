"""Serve the Windows CosyVoice runtime through the local studio worker protocol."""
from collections import OrderedDict
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sys

from speech_service import LocalSpeech, MAX_REFERENCE_TEXT, ReferenceProcess, SpeechError, read_reference
from audio_reference import CONTROL


def character_edits(target, heard):
    from studio.mandarin_reading import reading_units
    def letters(text):
        normalized, _ = reading_units(text)
        return "".join(c.lower() for c in normalized if c.isalnum())
    target, heard = letters(target), letters(heard)
    previous = list(range(len(heard)+1))
    for i, left in enumerate(target, 1):
        current = [i]
        for j, right in enumerate(heard, 1):
            current.append(min(previous[j]+1, current[-1]+1, previous[j-1]+(left != right)))
        previous = current
    return previous[-1], len(target)


class GpuSpeech(LocalSpeech):
    def __init__(self, config, config_path):
        runtime = Path(config["cosy_runtime"])
        sys.path.insert(0,str(runtime))
        from speech_model import SpeechModel
        import torch
        torch.set_num_threads(2)
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("本机未检测到支持 BF16 的 NVIDIA 显卡。")
        import ctypes
        driver = ctypes.c_int()
        cuda = ctypes.WinDLL("nvcuda.dll", winmode=0x800)  # system32
        if cuda.cuDriverGetVersion(ctypes.byref(driver)) != 0:
            raise RuntimeError("无法读取 NVIDIA 驱动版本。")
        props = torch.cuda.get_device_properties(0)
        tag = f"{props.uuid},{driver.value},{torch.version.cuda}"
        model_index = Path(config["work_root"])/"model-index"
        self.acoustic_cache = None
        self.pack_unavailable = False
        options = {}
        if config.get("use_acoustic_pack") is True:
            try:
                from native_pack import AcousticCache
            except ImportError:
                self.pack_unavailable = True
            else:
                self.acoustic_cache = AcousticCache(Path(config["voices_root"]).parent/"acoustic-pack",
                                                   model_index/"acoustic-files",tag)
                options["acoustic_factory"] = self.acoustic_cache
        self.model = SpeechModel(runtime,model_index,tag,model_dir=config["cosy_model"],**options)
        self.model.after_first_packet = True
        self.model.acoustic.flow.use_early_graphs = True
        self.voices_root = Path(config["voices_root"]).resolve()
        self.references = OrderedDict()
        self.outcomes = OrderedDict()
        self.asr = ReferenceProcess(config_path)
        self.asr_config = config
        self.asr_identity = None
        self.text_check = None
        self.pending_reference = None
        self.last_finish_reason = "error"

    def checked_take(self, text, transcript, features, seed):
        import numpy as np
        best = None
        scores = []
        for offset in (0, 2):
            take_seed = (seed+offset) % 2**64
            with closing(self.model.stream(text,transcript,features,take_seed)) as parts:
                pcm = b"".join(parts)
            reason = self.model.ar.last_result["finish_reason"]
            if reason != "stop" or not any(pcm):
                scores.append(None)
                continue
            edits = heard = None
            if len(pcm) <= 2*24000*60:
                audio = np.frombuffer(pcm,"<i2").astype(np.float32)/32768.
                try:
                    heard = self.asr.transcribe_audio(audio,24000)
                    edits, count = character_edits(text,heard)
                except (OSError,TimeoutError,ValueError,RuntimeError):
                    pass
            scores.append(edits)
            if best is None or edits is not None and (best[0] is None or edits < best[0]):
                best = edits,take_seed,pcm,heard
            if edits is None or edits == 0 or (edits == 1 and count >= 6):
                break
        if best is None:
            raise SpeechError("这段两次都未生成完整声音。已完成的段落可以保留。")
        self.text_check = {"edits":scores,"chosen_edits":best[0],"seed":best[1],"tries":len(scores)}
        if best[0] is not None:
            self.text_check["heard"] = best[3]
        self.last_finish_reason = "stop"
        return best[2]

    def remember(self, request_id, reason, samples):
        super().remember(request_id,reason,samples)
        if self.text_check is not None and reason == "stop":
            self.outcomes[request_id]["usage"]["text_check"] = self.text_check

    def saved_reference(self, folder, raw, payload):
        if payload.get("ref_text"):
            return self.reference_from_bytes(raw,payload)
        from reference_cache import atomic_output, canonical, model_digest
        if self.asr_identity is None:
            index = self.model.cache.root/"models"
            files = [Path(self.asr_config[k]) for k in ("whisper_model","whisper_tokenizer")]
            files.extend(Path(__file__).with_name(name) for name in ("cpu_reference.py","cpu_asr_child.py"))
            self.asr_identity = [model_digest(file,index) for file in files]
        key = sha256(canonical([sha256(raw).hexdigest(),self.asr_identity])).hexdigest()
        path = folder/"native-transcript.json"
        try:
            with path.open("rb") as f:
                saved = json.loads(f.read(32769))
            text = saved["text"]
            if (saved["key"]==key and isinstance(text,str) and 0<len(text)<=MAX_REFERENCE_TEXT
                    and text.strip() and not CONTROL.search(text) and saved["digest"]==sha256(text.encode()).hexdigest()):
                print("Automatic reference transcript: disk hit",flush=True)
                return self.reference_from_bytes(raw,dict(payload,ref_text=text))
        except (OSError,TypeError,KeyError,ValueError):
            pass
        audio,text = self.reference_from_bytes(raw,payload)
        entry = {"key":key,"text":text,"digest":sha256(text.encode()).hexdigest()}
        with atomic_output(path) as f:
            f.write(json.dumps(entry,ensure_ascii=False).encode("utf8"))
        print("Automatic reference transcript: built",flush=True)
        return audio,text

    def prepare_reference(self, payload):
        import numpy as np
        from audio_reference import decode_reference
        from reference_cache import FIELDS, validate
        phase = payload.get("phase")
        raw = read_reference(self.voices_root, payload.get("ref_audio"))
        path = Path(payload["ref_audio"]).resolve(strict=True)
        if path.parent.parent != self.voices_root:
            raise SpeechError("请选择已保存的声音。")
        record = json.loads((path.parent/"record.json").read_bytes())
        if (record.get("id") != path.parent.name or record.get("authorized") is not True
                or path.name != record.get("audio_file", "reference.wav")):
            raise SpeechError("参考声音已变化。")
        if phase == "transcript":
            if not record.get("transcript", "").strip():
                self.saved_reference(path.parent, raw, {})
            return {"next":"ready"}
        target = path.parent/"native-features.npz"
        cache = self.model.cache
        identity = cache.identity(raw)
        key = (path, identity)
        previous, self.pending_reference = self.pending_reference, None
        if phase == "first" and cache.load(target,identity) is not None:
            return {"next":"transcript", "cache":"hit"}
        if phase not in ("first", "confirm"):
            raise SpeechError("未知的准备阶段。")
        if phase == "confirm" and (previous is None or previous[0] != key):
            return {"next":"deferred"}
        output = self.model.extract_reference(*decode_reference(raw))
        arrays = {name:np.array(output[name], copy=True, order="C") for name in FIELDS}
        validate(arrays)
        if phase == "first":
            self.pending_reference = (key, arrays)
            return {"next":"confirm"}
        identical = all(x.shape == arrays[name].shape and x.dtype == arrays[name].dtype and
                        x.tobytes() == arrays[name].tobytes() for name,x in previous[1].items())
        if not identical or cache.identity(raw) != identity:
            return {"next":"deferred"}
        cache.resolve(target,raw,lambda:arrays)
        return {"next":"transcript","cache":"verified"}

    def render_stream(self, payload):
        self.text_check = None
        self.last_finish_reason = "error"
        text = payload.get("input")
        seed = payload.get("seed",20261119)
        if (not isinstance(text,str) or not 1 <= sum(c.isalnum() for c in text) <= 100
                or len(text)>512 or CONTROL.search(text) or type(seed) is not int or not 0 <= seed < 2**64):
            raise SpeechError("请检查这段朗读文字和生成设置。")
        raw = read_reference(self.voices_root,payload.get("ref_audio"))
        path = Path(payload["ref_audio"]).resolve(strict=True)
        if path.parent.parent != self.voices_root:
            raise SpeechError("请选择工作台里已保存的声音。")
        (audio,rate),transcript = self.saved_reference(path.parent,raw,payload)
        features = self.model.reference(path.parent/"native-features.npz",raw,audio,rate)
        print("Reference cache:", "hit" if self.model.reference_hit else "built",
              "frontend sessions created:",self.model.front_loads,flush=True)
        self.model.acoustic.flow.capture_early = True
        if payload.get("verify_content") is True:
            yield self.checked_take(text,transcript,features,seed)
            return
        with closing(self.model.stream(text,transcript,features,seed)) as parts:
            yield from parts
        self.last_finish_reason = self.model.ar.last_result["finish_reason"]
