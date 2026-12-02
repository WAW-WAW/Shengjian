"""Single-request BF16 Qwen2 speech AR for the Fun-CosyVoice3-0.5B-2512 checkpoint.

Input text IDs must be produced separately for the reference and the target. Reference
IDs contain the canonical system prefix and its end-of-prompt sentinel (151646).
"""
from dataclasses import dataclass
import json
from pathlib import Path

import torch
from torch.nn import functional as F


CODEC_SIZE = 6561
OUTPUT_SIZE = 6761
SOS = CODEC_SIZE
TASK = CODEC_SIZE + 2
SILENT = {1, 2, 28, 29, 55, 248, 494, 2241, 2242, 2322, 2323}

def rank_noise(seed, first_position, steps, k):
    """Seeded Gumbel draws indexed by absolute position and sorted probability rank.

    Port of the local baseline's Murmur3 CPU oracle in overnight/ar/test_rank_prefix_cpu.py.
    Preparing just the retained k ranks once avoids a per-step hashing kernel.
    """
    mask = (1 << 32) - 1
    def rotate(x, n):
        return ((x << n) | (x >> (32 - n))) & mask
    h = torch.zeros((steps, 1), dtype=torch.int64)
    position = torch.arange(first_position, first_position + steps)[:, None]
    ranks = torch.arange(k)[None, :]
    for block in (seed & mask, (seed >> 32) & mask, position, ranks):
        mixed = rotate((block * 0xCC9E2D51) & mask, 15)
        h = (rotate(h ^ ((mixed * 0x1B873593) & mask), 13) * 5 + 0xE6546B64) & mask
    h ^= 16
    h = ((h ^ (h >> 16)) * 0x85EBCA6B) & mask
    h = ((h ^ (h >> 13)) * 0xC2B2AE35) & mask
    h ^= h >> 16
    log_u = (h.double() / mask).log_().clamp_(min=torch.finfo(torch.float64).min, max=-(2.0**-32))
    return -(-log_u).log()


@dataclass
class Block:
    pre_norm: torch.Tensor
    qkv_weight: torch.Tensor
    qkv_bias: torch.Tensor
    out_weight: torch.Tensor
    post_norm: torch.Tensor
    gate_up_weight: torch.Tensor
    down_weight: torch.Tensor


class NativeAR:
    def __init__(self, model_dir, device="cuda"):
        root = Path(model_dir)
        cfg = json.loads((root / "CosyVoice-BlankEN/config.json").read_bytes())
        self.device = torch.device(device)
        self.dtype = torch.bfloat16
        self.width = cfg["hidden_size"]
        self.heads = cfg["num_attention_heads"]
        self.kv_heads = cfg["num_key_value_heads"]
        self.head_dim = self.width // self.heads
        self.rms_eps = cfg["rms_norm_eps"]
        self.max_positions = cfg["max_position_embeddings"]
        self.rope_theta = cfg["rope_theta"]
        self.last_result = {}
        ff = cfg["intermediate_size"]
        kw = self.kv_heads * self.head_dim
        if (self.width,self.heads,self.kv_heads,ff,cfg["num_hidden_layers"]) != (896,14,2,4864,24):
            raise ValueError("Unsupported speech backbone architecture")
        from safetensors.torch import load_file
        state = load_file(str(root / "ar.safetensors"),device="cpu")

        def take(key, shape):
            value = state.pop(key)
            if tuple(value.shape) != shape or value.dtype != self.dtype:
                raise ValueError(f"Unexpected weight {key}: {value.shape}, {value.dtype}")
            return value.to(device=self.device)

        text_shape = (cfg["vocab_size"], self.width)
        self.text_embedding = take("text_embedding", text_shape)
        self.speech_embedding = take("speech_embedding", (OUTPUT_SIZE, self.width))
        self.decoder = take("decoder", (OUTPUT_SIZE, self.width))
        self.final_norm = take("final_norm", (self.width,))
        self.blocks = []
        for i in range(cfg["num_hidden_layers"]):
            prefix = f"layers.{i}."
            def weight(name, shape):
                return take(prefix + name, shape)

            self.blocks.append(Block(
                weight("pre_norm", (self.width,)),
                weight("qkv_weight", (self.width + 2 * kw, self.width)),
                weight("qkv_bias", (self.width + 2 * kw,)),
                weight("out_weight", (self.width, self.width)),
                weight("post_norm", (self.width,)),
                weight("gate_up_weight", (2 * ff, self.width)),
                weight("down_weight", (self.width, ff))))
        if state:
            raise ValueError(f"Unexpected checkpoint keys: {list(state)[:5]}")

    def _buffers(self, n):
        head = self.head_dim
        inverse = self.rope_theta ** (-torch.arange(0, head, 2, device=self.device, dtype=torch.float32) / head)
        angle = torch.outer(torch.arange(n, device=self.device, dtype=torch.float32), inverse)
        shape = (len(self.blocks), 2, 1, self.kv_heads, n, head)
        return torch.empty(shape, dtype=self.dtype, device=self.device), angle.cos().to(self.dtype), angle.sin().to(self.dtype)

    def _logits(self, embed, offset, buffers):
        cache, cos, sin = buffers
        n = embed.shape[0]
        end = offset + n
        cos = cos[offset:end, None, :]
        sin = sin[offset:end, None, :]
        kw = self.kv_heads * self.head_dim
        def rotate(x):
            a,b = x.chunk(2, dim=-1)
            return torch.cat((a*cos-b*sin, b*cos+a*sin), dim=-1)
        def norm(x,w):
            return F.rms_norm(x, (self.width,), w, self.rms_eps)
        x = embed
        for i, block in enumerate(self.blocks):
            q,k,v = F.linear(norm(x,block.pre_norm), block.qkv_weight,block.qkv_bias).split((self.width,kw,kw),dim=-1)
            q = rotate(q.reshape(n,self.heads,self.head_dim)).transpose(0,1).unsqueeze(0)
            k = rotate(k.reshape(n,self.kv_heads,self.head_dim)).transpose(0,1)
            v = v.reshape(n,self.kv_heads,self.head_dim).transpose(0,1)
            layer_k,layer_v = cache[i].unbind(0)
            layer_k[0,:,offset:end].copy_(k)
            layer_v[0,:,offset:end].copy_(v)
            keys, values = layer_k[:,:,:end], layer_v[:,:,:end]
            if n == 1:
                # Each KV head serves seven Q heads at the same time position.
                # Reinterpret those heads as queries so K/V need no replication.
                grouped_q = q.reshape(1,self.kv_heads,self.heads//self.kv_heads,self.head_dim)
                attn = F.scaled_dot_product_attention(grouped_q, keys, values)
                attn = attn.reshape(1,self.width)
            else:
                if offset:
                    raise ValueError("Only initial multi-token prefill and single-token decode are supported")
                attn = F.scaled_dot_product_attention(q,keys,values,is_causal=True,enable_gqa=True)
                attn = attn.squeeze(0).transpose(0,1).reshape(n,self.width)
            x = x + F.linear(attn,block.out_weight)
            gate,up = F.linear(norm(x,block.post_norm),block.gate_up_weight).chunk(2,-1)
            x = x + F.linear(F.silu(gate)*up,block.down_weight)
        h = norm(x[-1:], self.final_norm)
        if h.is_cuda:
            return torch.mm(h,self.decoder.T,out_dtype=torch.float32).squeeze(0)
        return F.linear(h,self.decoder).squeeze(0).float()

    @torch.inference_mode()
    def generate(self, target_text, reference_text, reference_speech_tokens, seed=20261119):
        """Yield stable-to-deliver codec tokens, preserving silent-run and length contracts."""
        def ids(value):
            return torch.as_tensor(value,device=self.device,dtype=torch.long).reshape(-1)
        target, prompt, ref = map(ids, (target_text,reference_text,reference_speech_tokens))
        if not len(target) or not (prompt == 151646).any().item():
            raise ValueError("Expected target text IDs and a fully tokenized reference prefix")
        if not len(ref) or (ref.min().item()<0 or ref.max().item()>=CODEC_SIZE):
            raise ValueError("Reference speech tokens are outside the codec vocabulary")
        text = torch.cat((prompt,target))
        if text.min().item() < 0 or text.max().item() >= len(self.text_embedding):
            raise ValueError("Text ID outside the backbone vocabulary")
        prefix = torch.cat((self.speech_embedding[SOS:SOS+1],self.text_embedding[text],
                            self.speech_embedding[TASK:TASK+1],self.speech_embedding[ref]))
        limit = min(2048, max(80, len(target) * 20))
        minimum = min(limit, len(target) * 2)
        if len(prefix)+limit > self.max_positions:
            raise ValueError("Request exceeds backbone context")
        buffers = self._buffers(len(prefix)+limit)
        self.last_result = dict(target_text_tokens=len(target), prefix_tokens=len(prefix),
                                raw_tokens=0, emitted_tokens=0, finish_reason=None, control_id=None)
        noise = rank_noise(seed & ((1 << 63)-1), len(prefix)-1, limit, 20).to(self.device)
        seen = torch.zeros(OUTPUT_SIZE,dtype=torch.bool,device=self.device)
        embed = prefix
        offset = 0
        silent_run = 0
        for step in range(limit):
            logits = self._logits(embed,offset,buffers)
            offset += embed.shape[0]
            penalized = torch.where(logits>=0,logits/1.21,logits*1.21)
            logits = torch.where(seen,penalized,logits)
            if step < minimum:
                logits[CODEC_SIZE:] = float("-inf")
            # Both top-k and top-p restrict the same full-vocabulary distribution.
            ordered, indices = (logits/0.7).softmax(dim=0).sort(descending=True)
            probs = ordered[:20]
            probs = probs.masked_fill(probs.cumsum(dim=0)-probs>0.8,0.)
            rank = torch.argmax(probs.double().log() + noise[step]).reshape(1)
            choice = indices[rank]
            token = choice.item()
            if token >= CODEC_SIZE:
                self.last_result.update(finish_reason="stop", control_id=token)
                return
            seen[choice] = True
            embed = self.speech_embedding[choice]
            silent_run = silent_run + 1 if token in SILENT else 0
            self.last_result["raw_tokens"] += 1
            if silent_run <= 12:
                self.last_result["emitted_tokens"] += 1
                yield token
        self.last_result["finish_reason"] = "length"
