"""Windows-native single-row CosyVoice3-2512 two-step Flow and streaming HiFT."""
from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path

import torch
from torch.nn import functional as F


@dataclass
class Block:
    qkv: tuple
    attention_output: tuple
    expand: tuple
    contract: tuple
    modulation: tuple


def rotate_flattened(query, cos, sin):
    # The checkpoint rotates only the first 64 dimensions of the combined heads.
    rotary = query[..., :cos.size(-1)]
    half = torch.stack((-rotary[..., 1::2], rotary[..., ::2]), dim=-1).flatten(-2)
    rotated = (rotary * cos + half * sin).to(query.dtype)
    return torch.cat((rotated, query[..., cos.size(-1):]), dim=-1)


class NativeFlow:
    @torch.inference_mode()
    def __init__(self, checkpoint, device, noise):
        self.device = device
        self.dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        self.noise = noise.to(device)
        self.early_graphs = OrderedDict()
        self.max_early_graphs = 12
        self.capture_early = False
        self.use_early_graphs = False
        from safetensors.torch import load_file
        weights = load_file(str(checkpoint),device="cpu")

        def tensor(key, shape, dtype=None):
            value = weights.pop(key)
            if tuple(value.shape) != shape:
                raise ValueError(f"{key}: expected {shape}, found {tuple(value.shape)}")
            return value.to(device=device, dtype=dtype or self.dtype)

        def pair(key, shape, dtype=None):
            return tensor(key + ".weight", shape, dtype), tensor(key + ".bias", (shape[0],), dtype)

        self.embedding = tensor("input_embedding.weight", (6561, 80), torch.float32)
        self.conv1 = pair("pre_lookahead_layer.conv1", (1024, 80, 4))
        self.conv2 = pair("pre_lookahead_layer.conv2", (80, 1024, 3))
        self.spk = pair("spk_embed_affine_layer", (80, 192))
        root = "decoder.estimator."
        self.input_proj = pair(root + "input_embed.proj", (1024, 320))
        self.position = [pair(root + f"input_embed.conv_pos_embed.conv{i}.0", (1024, 64, 31))
                         for i in (1, 2)]
        self.inv_freq = tensor(root + "rotary_embed.inv_freq", (32,), torch.float32)
        timeline = 1 - torch.cos(torch.linspace(0, 1, 11, device=device) * 0.5 * torch.pi)
        self.dt_first = timeline[5] - timeline[0]
        self.dt_last = timeline[-1] - timeline[5]
        # The packed reference computes the two used AdaLN vectors once on load.
        frequency = torch.exp(torch.arange(128, device=device) * (-math.log(10000) / 127))
        time_in = pair(root + "time_embed.time_mlp.0", (1024, 256))
        time_out = pair(root + "time_embed.time_mlp.2", (1024, 1024))
        contexts = []
        for t in timeline[[0, 5]].to(self.dtype):
            angles = (1000 * t).float() * frequency
            embedded = torch.cat((angles.sin(), angles.cos()))[None].to(self.dtype)
            contexts.append(F.silu(F.linear(F.silu(F.linear(embedded, *time_in)), *time_out)))

        def modulations(params, n):
            return tuple(F.linear(ctx, *params).reshape(1, 1, -1).chunk(n, dim=-1)
                         for ctx in contexts)

        self.blocks = []
        for index in range(22):
            prefix = root + f"transformer_blocks.{index}."
            projections = [pair(prefix + "attn.to_" + key, (1024, 1024)) for key in ("q", "k", "v")]
            qkv = tuple(torch.cat(items, dim=0) for items in zip(*projections))
            self.blocks.append(Block(
                qkv=qkv,
                attention_output=pair(prefix + "attn.to_out.0", (1024, 1024)),
                expand=pair(prefix + "ff.ff.0.0", (2048, 1024)),
                contract=pair(prefix + "ff.ff.2", (1024, 2048)),
                modulation=modulations(pair(prefix + "attn_norm.linear", (6144, 1024)), 6),
            ))
        self.final_mod = modulations(pair(root + "norm_out.linear", (2048, 1024)), 2)
        self.output_proj = pair(root + "proj_out", (80, 1024))
        if weights:
            raise ValueError(f"Unexpected weights in flow.pt: {list(weights)[:8]}")

    def field(self, noise, mu, prompt, speaker, mask, rope, stage):
        x = F.linear(torch.cat((noise, prompt, mu, speaker.expand_as(mu)), -1).to(self.dtype),
                     *self.input_proj)
        pos = x.transpose(1, 2).contiguous()
        for params in self.position:
            pos = F.mish(F.conv1d(F.pad(pos, (30, 0)), *params, groups=16))
        x = x + pos.transpose(1, 2)
        batch, length, width = x.shape
        for block in self.blocks:
            shift, scale, gate, ff_shift, ff_scale, ff_gate = block.modulation[stage]
            # CUDA autocast runs layer_norm in FP32, then rounds its modulated
            # output at the next BF16 linear. Keep that boundary explicit.
            norm = F.layer_norm(x.float(), (width,), eps=1e-6) * (1 + scale) + shift
            q, k, v = F.linear(norm.to(self.dtype), *block.qkv).chunk(3, dim=-1)
            q, k = rotate_flattened(q, *rope), rotate_flattened(k, *rope)
            q, k, v = (t.reshape(batch, length, 16, 64).transpose(1, 2) for t in (q, k, v))
            attn = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            attn = attn.transpose(1, 2).reshape(batch, length, width)
            x = x + gate * F.linear(attn, *block.attention_output)
            norm = F.layer_norm(x.float(), (width,), eps=1e-6) * (1 + ff_scale) + ff_shift
            hidden = F.gelu(F.linear(norm.to(self.dtype), *block.expand), approximate="tanh")
            x = x + ff_gate * F.linear(hidden, *block.contract)
        final_scale, final_shift = self.final_mod[stage]
        x = F.layer_norm(x.float(), (width,), eps=1e-6) * (1 + final_scale) + final_shift
        return F.linear(x.to(self.dtype), *self.output_proj)

    def prepare_reference(self, reference):
        def ref(key, dtype):
            return torch.as_tensor(reference[key], device=self.device, dtype=dtype)
        tokens = ref("flow_prompt_speech_token", torch.long)
        feat = ref("flow_prompt_speech_feat", torch.float32)
        embedding = ref("flow_embedding", torch.float32)
        if (tokens.ndim != 2 or tokens.size(0) != 1 or tokens.size(1) == 0 or
                tuple(feat.shape) != (1, 2 * tokens.size(1), 80) or tuple(embedding.shape) != (1, 192)):
            raise ValueError(f"Invalid reference shapes {tokens.shape}, {feat.shape}, {embedding.shape}")
        pad = -tokens.size(1) % 25
        if pad:
            tokens = torch.cat((tokens, tokens[:, -1:].expand(1, pad)), dim=1)
            feat = torch.cat((feat, feat[:, -1:].expand(1, 2 * pad, 80)), dim=1)
        speaker = F.linear(F.normalize(embedding, dim=1).to(self.dtype), *self.spk)
        return tokens, feat, speaker[:, None]

    @torch.inference_mode()
    def solve(self, target, ref, final):
        target = torch.tensor(target, dtype=torch.long, device=self.device)[None]
        if self.use_early_graphs and not final and target.size(1) in (18,43):
            # Exact lengths preserve the position convolution, mask and CFG math.
            # Cap the private graph pools; other shapes use ordinary inference.
            key = (ref[0].size(1), target.size(1))
            plan = self.early_graphs.get(key)
            if plan is None and self.capture_early:
                fixed = tuple(t.clone() for t in (target,*ref))
                stream = torch.cuda.Stream(device=self.device)
                current = torch.cuda.current_stream(self.device)
                stream.wait_stream(current)
                with torch.cuda.stream(stream):
                    self._solve_tensor(fixed[0],fixed[1:],False)
                stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=stream):
                    result = self._solve_tensor(fixed[0],fixed[1:],False)
                current.wait_stream(stream)
                if len(self.early_graphs) >= self.max_early_graphs:
                    self.early_graphs.popitem(last=False)
                plan = self.early_graphs[key] = (graph,fixed,result)
            if plan is not None:
                self.early_graphs.move_to_end(key)
                graph,fixed,result = plan
                for dest,src in zip(fixed,(target,*ref)):
                    dest.copy_(src)
                graph.replay()
                return result.clone()
        return self._solve_tensor(target,ref,final)

    def _solve_tensor(self,target,ref,final):
        tokens, feat, speaker = ref
        embedded = F.embedding(torch.cat((tokens, target), dim=1), self.embedding)
        body = embedded if final else embedded[:, :-3]
        source = embedded.transpose(1, 2).contiguous().to(self.dtype)
        if final:
            source = F.pad(source, (0, 3))
        hidden = F.leaky_relu(F.conv1d(source, *self.conv1))
        hidden = F.conv1d(F.pad(hidden, (2, 0)), *self.conv2)
        mu = (body + hidden.transpose(1, 2)).repeat_interleave(2, dim=1)
        prompt = torch.zeros_like(mu)
        prompt[:, :feat.size(1)] = feat
        length = mu.size(1)
        if length > self.noise.size(2):
            raise ValueError("Request exceeds released Flow noise capacity")
        initial = self.noise[:, :, :length].transpose(1, 2)
        positions = torch.arange(length, device=self.device)
        chunk = positions // 50
        visibility = None if final else (chunk[:, None] >= chunk[None, :])
        angles = (positions[:, None] * self.inv_freq).repeat_interleave(2, dim=-1)
        rope = angles.cos(), angles.sin()
        first = self.field(initial, mu, prompt, speaker, visibility, rope, 0)
        mid = initial + self.dt_first * first
        def paired(tensor):
            return torch.cat((tensor, torch.zeros_like(tensor)), dim=0)
        both = self.field(mid.expand(2, -1, -1), paired(mu), paired(prompt), paired(speaker),
                          visibility, rope, 1)
        conditioned, unconditioned = both.chunk(2, dim=0)
        guided = 1.7 * conditioned - 0.7 * unconditioned
        mel = mid + self.dt_last * guided
        return mel[:, feat.size(1):].transpose(1, 2).contiguous().float()


class NativeAcoustic:
    @torch.inference_mode()
    def __init__(self, model_dir, device="cuda"):
        from native_hift import decode_hift_delta, load_vocoder
        model_dir = Path(model_dir)
        self.device = torch.device(device)
        self.decode_delta = decode_hift_delta
        # Original CausalCFM resets the CPU generator, creates a full reference
        # noise table, then Flow initializes these outer layers before HiFT.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(0)
            noise = torch.randn(1, 80, 15000)
            torch.nn.Embedding(6561, 80)
            torch.nn.Linear(192, 80)
            self.hift = load_vocoder(model_dir / "hift.pt", self.device)
        self.flow = NativeFlow(model_dir / "flow.safetensors", self.device, noise)
        self.hop = math.prod(self.hift.upsample_rates) * self.hift.istft_params["hop_len"]
        self.hold = self.hift.f0_predictor.condnet[0].causal_padding + self.hift.conv_pre_look_right + 1
        if (self.hop, self.hold) != (480, 8):
            raise ValueError(f"Unexpected HiFT hop and right context: {self.hop}, {self.hold}")

    @torch.inference_mode()
    def prewarm(self):
        """Warm Flow and HiFT convolution kernels before the first user synthesis."""
        if self.device.type != "cuda":
            return
        dummy_target = torch.zeros((1, 18), dtype=torch.long, device=self.device)
        dummy_ref = (
            torch.zeros((1, 25), dtype=torch.long, device=self.device),
            torch.zeros((1, 50, 80), dtype=torch.float32, device=self.device),
            torch.zeros((1, 1, 80), dtype=self.flow.dtype, device=self.device),
        )
        mel = self.flow._solve_tensor(dummy_target, dummy_ref, final=False)
        self.decode_delta(self.hift, mel[:, :, :36], 0, final=False, hop=self.hop, hold_frames=self.hold)
        torch.cuda.current_stream(self.device).synchronize()

    def stream(self, token_iterator, reference):
        target = []
        ref = self.flow.prepare_reference(reference)
        accepted, emitted, hop = 0, 0, 15
        mel_history = None
        f0_cache = {}

        @torch.inference_mode()
        def render(final):
            nonlocal accepted, emitted, mel_history
            mel = self.flow.solve(target, ref, final=final)
            update = mel[:, :, 2 * accepted:]
            if update.size(-1) <= 0:
                raise RuntimeError("Flow produced no new frames")
            mel_history = update if mel_history is None else torch.cat((mel_history, update), dim=2)
            accepted = mel.size(-1) // 2
            delta = self.decode_delta(self.hift, mel_history, emitted, final=final,
                                      hop=self.hop, hold_frames=self.hold, f0_cache=f0_cache)
            expected = (mel_history.size(-1) - (0 if final else self.hold)) * self.hop - emitted
            if delta.numel() != expected or expected <= 0 or not torch.isfinite(delta).all().item():
                raise RuntimeError(f"Invalid HiFT output at token {accepted}, expected {expected} samples")
            emitted += expected
            return (delta.clamp(-1, 1) * 32767).to(torch.int16).cpu().numpy()

        for token in token_iterator:
            token = int(token)
            if not 0 <= token < 6561:
                raise ValueError(f"Invalid acoustic token {token}")
            target.append(token)
            if len(target) == accepted + hop + 3:
                packet = render(final=False)
                hop = 25 if hop == 15 else min(100, 2 * hop)
                yield packet
        if not target:
            raise ValueError("AR ended without speech tokens")
        if len(target) > accepted:
            yield render(final=True)
        if emitted != len(target) * 2 * self.hop:
            raise RuntimeError("Final HiFT sample count does not match the AR tokens")
