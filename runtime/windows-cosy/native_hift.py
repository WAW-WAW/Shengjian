"""Load the released causal HiFT and emit its stable 24 kHz window."""
import torch
from torch.nn.utils.parametrize import is_parametrized, remove_parametrizations
import yaml


def load_vocoder(checkpoint, device):
    from cosyvoice.hifigan.f0_predictor import CausalConvRNNF0Predictor
    from cosyvoice.hifigan.generator import CausalHiFTGenerator

    # Read only the HiFT values. Other YAML sections contain constructors for the full service.
    nodes = {k.value: v for k, v in yaml.compose(checkpoint.with_name("cosyvoice3.yaml").read_text(encoding="utf-8")).value}
    config = nodes["hift"]
    if not config.tag.endswith(".CausalHiFTGenerator"):
        raise ValueError("Expected a CosyVoice3 causal HiFT checkpoint")
    for i, (key, value) in enumerate(config.value):
        if key.value == "sampling_rate" and value.value == "<sample_rate>":
            config.value[i] = (key, nodes["sample_rate"])
        if key.value == "f0_predictor" and value.tag.endswith(".CausalConvRNNF0Predictor"):
            value.tag = "tag:yaml.org,2002:map"
    config.tag = "tag:yaml.org,2002:map"
    kwargs = yaml.safe_load(yaml.serialize(config))
    kwargs["f0_predictor"] = CausalConvRNNF0Predictor(**kwargs["f0_predictor"])
    hift = CausalHiFTGenerator(**kwargs)
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    hift.load_state_dict({k.removeprefix("generator."): v for k, v in weights.items()}, strict=True)
    hift.to(device).eval()
    hift.f0_predictor.double()
    for layer in list(hift.modules()):
        if is_parametrized(layer, "weight"):
            remove_parametrizations(layer, "weight", leave_parametrized=True)
    return hift


def decode_hift_delta(hift, target_mel_history, emitted_samples, *, final, hop, hold_frames, f0_cache=None):
    """Render the unchanged SGLang single-row HiFT window with the full excitation history."""
    emitted = emitted_samples // hop
    start = max(emitted - 29, 0)  # HIFT_DECODE_CONTEXT_FRAMES in the pinned service.
    length = target_mel_history.shape[2]
    end = length if final else max(length - hold_frames, emitted)
    if f0_cache is not None and f0_cache.get("committed", 0) > 0:
        committed = f0_cache["committed"]
        ctx_start = max(0, committed - 8)
        tail_f0 = hift.f0_predictor(target_mel_history[:, :, ctx_start:].double(), finalize=True).to(target_mel_history)
        f0 = torch.cat((f0_cache["f0"][:, :committed], tail_f0[:, committed - ctx_start:]), dim=1)
    else:
        f0 = hift.f0_predictor(target_mel_history.double(), finalize=True).to(target_mel_history)
    if f0_cache is not None:
        f0_cache["f0"] = f0
        f0_cache["committed"] = max(0, length - 3)
    excitation = hift.f0_upsamp(f0[:, None])
    excitation, _, _ = hift.m_source(excitation.transpose(1, 2))
    source = excitation.transpose(1, 2)[:, :, start * hop:]
    speech = hift.decode(x=target_mel_history[:, :, start:], s=source, finalize=True)
    return speech[0, (emitted - start) * hop:(end - start) * hop].contiguous()
