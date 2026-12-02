"""Download pinned public inference assets. Never reads the studio library."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen
import shutil


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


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


def install(target, spec, offline=None):
    expected = spec["sha256"]
    if target.is_file() and digest(target) == expected:
        return
    with staging(target) as tmp:
        if offline is None:
            source = urlopen(Request(spec["url"], headers={"User-Agent": "Shengjian-model-setup/1"}), timeout=90)
        else:
            source = offline.open("rb")
        with source, tmp.open("wb") as dest:
            shutil.copyfileobj(source, dest, length=4 * 1024**2)
        if digest(tmp) != expected:
            raise ValueError(f"SHA-256 mismatch for {target.name}")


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


def convert(folder, sources):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    torch.set_num_threads(2)
    fp32 = {"input_embedding.weight", "decoder.estimator.rotary_embed.inv_freq"}
    for old, new in (("llm.pt", "ar.safetensors"), ("flow.pt", "flow.safetensors")):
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True, choices=("cpu", "gpu"))
    parser.add_argument("--models", type=Path, default=Path(__file__).resolve().parents[1] / "models")
    parser.add_argument("--offline-source", type=Path, help="Read the matching relative files from an existing model mirror")
    args = parser.parse_args()
    manifest = json.loads(Path(__file__).with_name("model-sources.json").read_bytes())
    sources = {**manifest["common"], **manifest[args.engine]}
    for name, spec in sources.items():
        print(f"Checking {name}", flush=True)
        install(args.models / name, spec, args.offline_source / name if args.offline_source else None)
    if args.engine == "gpu":
        convert(args.models / "cosy", sources)
    print(f"Models ready. Run python app/launcher.py --engine {args.engine}", flush=True)


if __name__ == "__main__":
    main()
