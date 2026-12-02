"""Download pinned public inference assets. Never reads the studio library."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from asset_download import digest, fetch, write_json



@contextmanager
def staging(target):
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(prefix=target.name + ".", suffix=".partial", dir=target.parent, delete=False) as tmp:
        name = Path(tmp.name)
    try:
        yield name
        os.replace(name, target)
    finally:
        name.unlink(missing_ok=True)



def ar_weights(checkpoint, config, torch):
    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    if (config["hidden_size"], config["num_hidden_layers"], config["num_attention_heads"],
            config["num_key_value_heads"], config["intermediate_size"]) != (896, 24, 14, 2, 4864):
        raise ValueError("Unsupported AR architecture")
    def take(name):
        return state.pop(name).to(torch.bfloat16).contiguous()
    packed = {"text_embedding": take("llm.model.model.embed_tokens.weight"),
              "speech_embedding": take("speech_embedding.weight"), "decoder": take("llm_decoder.weight"),
              "final_norm": take("llm.model.model.norm.weight")}
    state.pop("llm.model.lm_head.weight")
    for i in range(config["num_hidden_layers"]):
        original = f"llm.model.model.layers.{i}."
        layer = f"layers.{i}."
        for local, upstream in (("pre_norm", "input_layernorm.weight"),
                                ("post_norm", "post_attention_layernorm.weight"),
                                ("out_weight", "self_attn.o_proj.weight"),
                                ("down_weight", "mlp.down_proj.weight")):
            packed[layer + local] = take(original + upstream)
        for suffix in ("weight", "bias"):
            packed[layer + "qkv_" + suffix] = torch.cat([take(original + f"self_attn.{part}_proj.{suffix}")
                                                         for part in ("q", "k", "v")])
        packed[layer + "gate_up_weight"] = torch.cat([take(original + f"mlp.{part}_proj.weight")
                                                      for part in ("gate", "up")])
    if state:
        raise ValueError("Unexpected unused AR weights")
    return packed


def convert_one(folder, sources, old, new):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    torch.set_num_threads(2)
    fp32 = {"input_embedding.weight", "decoder.estimator.rotary_embed.inv_freq"}
    src = folder / old
    target = folder / new
    source_hash = sources["cosy/" + old]["sha256"]
    if old == "llm.pt":
        config = json.loads((folder / "CosyVoice-BlankEN/config.json").read_bytes())
        weights = ar_weights(src, config, torch)
    else:
        state = torch.load(src, map_location="cpu", mmap=True, weights_only=True)
        weights = {k: v.to(torch.float32 if k in fp32 else torch.bfloat16).contiguous()
                   for k, v in state.items()}
    with staging(target) as tmp:
        save_file(weights, str(tmp), metadata={"model": "Fun-CosyVoice3-0.5B-2512",
                  "format": "shengjian-1", "source_sha256": source_hash})
        with safe_open(str(tmp), framework="pt", device="cpu") as packed:
            if set(packed.keys()) != set(weights) or any(not torch.equal(packed.get_tensor(k), v)
                                                        for k, v in weights.items()):
                raise ValueError(f"Conversion failed for {old}")
    del weights

def fingerprint(path):
    st = path.stat()
    return [st.st_size, st.st_mtime_ns]


@contextmanager
def model_lock(folder):
    import msvcrt
    with (folder / ".prepare.lock").open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        while True:
            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError as exc:
                if exc.errno not in (13, 36): raise
                time.sleep(.5)
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def trusted(path, entry, identity, verify):
    if not isinstance(entry, dict) or entry.get("origin") != identity or not path.is_file():
        return False
    if entry.get("file") != fingerprint(path):
        return False
    return not verify or digest(path) == entry.get("sha256")


def prepare(models, offline_source=None, verify=False):
    manifest = json.loads(Path(__file__).with_name("model-sources.json").read_bytes())
    sources = {**manifest["common"], **manifest["gpu"]}
    models.mkdir(parents=True, exist_ok=True)
    receipt = models / ".verified.json"
    changed = False
    with model_lock(models):
        try:
            state = json.loads(receipt.read_bytes())
            if not isinstance(state, dict): state = {}
        except (OSError, ValueError):
            state = {}
        for name, spec in sources.items():
            path, key = models / name, spec["sha256"]
            if trusted(path, state.get(name), key, verify): continue
            print(f"校验或下载 {name}（{spec['size']/1024**2:.1f} MiB）", flush=True)
            fetch(path, spec, offline_source / name if offline_source else None)
            state[name] = {"origin": key, "file": fingerprint(path), "sha256": key}
            write_json(receipt, state)
            changed = True
        for old, new in (("llm.pt", "ar.safetensors"), ("flow.pt", "flow.safetensors")):
            name = "cosy/" + new
            # Bump this format if the weight conversion changes.
            key = "cosy-bf16-v1:" + sources["cosy/" + old]["sha256"]
            path = models / name
            if trusted(path, state.get(name), key, verify): continue
            print(f"正在本机转换并校验 {new}…", flush=True)
            convert_one(models / "cosy", sources, old, new)
            state[name] = {"origin": key, "file": fingerprint(path), "sha256": digest(path)}
            write_json(receipt, state)
            changed = True
    print("模型准备完成。" if changed else "复用已准备的模型。", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("gpu",), default="gpu")
    parser.add_argument("--models", type=Path, default=Path(__file__).resolve().parents[1] / "models")
    parser.add_argument("--offline-source", type=Path, help="Read matching files from an existing public-model mirror")
    parser.add_argument("--verify", action="store_true", help="Re-hash all installed files")
    args = parser.parse_args()
    prepare(args.models, args.offline_source, args.verify)


if __name__ == "__main__":
    main()
