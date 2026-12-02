"""Optional Windows CUDA Graph candidate for one active single-token CosyVoice AR decoder.

Shares the eager weights, prefill, sampling, RNG, stopping, and token-delivery code.
Graph outputs are internal borrowed storage valid until the next replay of that bucket.
"""
from dataclasses import dataclass
import threading
from time import perf_counter

import torch
from torch.nn import functional as F

from native_ar import NativeAR, SOS, TASK, CODEC_SIZE


@dataclass
class DecodeGraph:
    graph: torch.cuda.CUDAGraph
    logits: torch.Tensor


class NativeARGraph(NativeAR):
    def __init__(self, model_dir, device="cuda"):
        super().__init__(model_dir, device)
        self._init_graph_state()

    @classmethod
    def from_eager(cls, model):
        """Borrow existing model tensors; no second checkpoint load or GPU weight copy."""
        if type(model) is not NativeAR:
            raise TypeError("Pass a NativeAR eager model")
        self = cls.__new__(cls)
        self.__dict__.update(vars(model))
        self._init_graph_state()
        return self

    def _init_graph_state(self):
        self._arena = None
        self._capacity = 0
        self._graphs = {}
        self._active = threading.Lock()
        self._finished = None
        self.graph_captures = []
        self.replays = 0
        self.allow_capture = True

    @torch.inference_mode()
    def prewarm(self):
        """Capture once while no other stream is rendering. Release the dummy KV."""
        with self._active:
            buffers = self._buffers(2048)
            sample = self.speech_embedding[0:1]
            for position in (1,128,256,512):
                self._logits(sample,position,buffers)
            torch.cuda.current_stream(self.device).synchronize()
            self.replays = 0
            # Larger or previously unseen shapes can always use eager decoding.
            self.allow_capture = False

    def _buffers(self, n):
        if n > self.max_positions or n < 1:
            raise ValueError("Invalid AR request capacity")
        if self._finished is not None:
            torch.cuda.current_stream(self.device).wait_event(self._finished)
        if self._arena is not None and not self.allow_capture and n > self._capacity:
            # A rare long prompt can use its own eager buffers. Keep the captured
            # pointers valid for the usual short requests that follow it.
            return super()._buffers(n)
        if self._capacity < n:
            # Keep addresses fixed across ordinary desktop requests; grow only at a
            # request boundary. Old captures cannot survive a change of KV addresses.
            if self._finished is not None:
                self._finished.synchronize()
            self._graphs.clear()
            self._capacity = min(self.max_positions, max(2048, 1 << (n-1).bit_length()))
            self._arena = super()._buffers(self._capacity)
            self._columns = torch.arange(self._capacity, device=self.device)
            self._position = torch.empty(1, dtype=torch.long, device=self.device)
            self._embedding = torch.empty((1,self.width), dtype=self.dtype, device=self.device)
        self._arena[0].zero_()
        return self._arena

    def _fixed_decode(self, embed, pos, buffers, columns):
        """One teacher-forced decode step with an explicit per-position visibility mask."""
        cache, cosines, sines = buffers
        cos = cosines.index_select(0,pos).unsqueeze(1)
        sin = sines.index_select(0,pos).unsqueeze(1)
        mask = columns <= pos
        width = columns.numel()
        kv_width = self.kv_heads*self.head_dim

        def rotate(x):
            a,b = x.chunk(2, dim=-1)
            return torch.cat((a*cos-b*sin, b*cos+a*sin), dim=-1)
        def norm(x,w):
            return F.rms_norm(x,(self.width,),w,self.rms_eps)

        x = embed
        for index, block in enumerate(self.blocks):
            q,k,v = F.linear(norm(x,block.pre_norm),block.qkv_weight,block.qkv_bias).split(
                (self.width,kv_width,kv_width), dim=-1)
            q = rotate(q.reshape(1,self.heads,self.head_dim)).reshape(
                1,self.kv_heads,self.heads//self.kv_heads,self.head_dim)
            k = rotate(k.reshape(1,self.kv_heads,self.head_dim)).unsqueeze(2)
            v = v.reshape(1,self.kv_heads,1,self.head_dim)
            keys, values = cache[index].unbind(0)
            keys.index_copy_(2,pos,k)
            values.index_copy_(2,pos,v)
            attn = F.scaled_dot_product_attention(q,keys[:,:,:width],values[:,:,:width],
                                                  attn_mask=mask.view(1,1,1,width))
            x = x + F.linear(attn.reshape(1,self.width),block.out_weight)
            gate,up = F.linear(norm(x,block.post_norm),block.gate_up_weight).chunk(2,-1)
            x = x + F.linear(F.silu(gate)*up,block.down_weight)
        hidden = norm(x,self.final_norm)
        if hidden.is_cuda:
            return torch.mm(hidden,self.decoder.T,out_dtype=torch.float32).squeeze(0)
        return F.linear(hidden,self.decoder).squeeze(0).float()

    def _logits(self, embed, offset, buffers):
        if offset == 0 or buffers is not self._arena:
            return super()._logits(embed,offset,buffers)
        if buffers is not self._arena or embed.shape != (1,self.width) or not 0 < offset < self._capacity:
            raise ValueError("Graph decode expects one token and the current request's KV arena")
        if not embed.is_cuda:
            raise ValueError("CUDA graph replay requires a CUDA device")
        bucket = min(self._capacity, max(128,1 << offset.bit_length()))
        if bucket not in self._graphs and not self.allow_capture:
            return super()._logits(embed,offset,buffers)
        self._embedding.copy_(embed)
        self._position.fill_(offset)
        if bucket not in self._graphs:
            with torch.cuda.device(self.device):
                current = torch.cuda.current_stream(self.device)
                capture_stream = torch.cuda.Stream(device=self.device)
                capture_stream.wait_stream(current)
                columns = self._columns[:bucket]
                started = perf_counter()
                # All three launches overwrite this step's same KV slot. The earlier
                # prefix stays intact, and every layer sees the same forced token.
                with torch.cuda.stream(capture_stream):
                    for _ in range(2):
                        self._fixed_decode(self._embedding,self._position,buffers,columns)
                capture_stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=capture_stream):
                    out = self._fixed_decode(self._embedding,self._position,buffers,columns)
                current.wait_stream(capture_stream)
                self._graphs[bucket] = DecodeGraph(graph,out)
                self.graph_captures.append({"bucket":bucket, "first_offset":offset,
                                            "warmup_and_capture_s":round(perf_counter()-started,4)})
        captured = self._graphs[bucket]
        captured.graph.replay()
        self.replays += 1
        return captured.logits

    def _release(self):
        try:
            if self.device.type=="cuda" and self._arena is not None:
                self._finished = torch.cuda.Event()
                self._finished.record(torch.cuda.current_stream(self.device))
        finally:
            self._active.release()

    def generate(self, *args, **kwargs):
        if not self._active.acquire(blocking=False):
            raise RuntimeError("This graph decoder already owns an active request")
        try:
            yield from super().generate(*args,**kwargs)
        finally:
            self._release()

    @torch.inference_mode()
    def parity(self,target_ids,prompt_ids,reference_tokens,forced_ids):
        """Teacher-force actual codec IDs; compare prefill and every eager/graph output."""
        if not self._active.acquire(blocking=False):
            raise RuntimeError("Run graph parity between synthesis requests")
        try:
            def ids(value):
                return torch.as_tensor(value,device=self.device,dtype=torch.long).reshape(-1)
            target,prompt,reference,forced = map(ids,(target_ids,prompt_ids,reference_tokens,forced_ids))
            if forced.numel()==0 or forced.min().item()<0 or forced.max().item()>=CODEC_SIZE:
                raise ValueError("Supply at least one codec token, excluding the final control")
            text = torch.cat((prompt,target))
            prefix = torch.cat((self.speech_embedding[SOS:SOS+1],self.text_embedding[text],
                                self.speech_embedding[TASK:TASK+1],self.speech_embedding[reference]))
            n = len(prefix) + min(2048, max(80, len(target) * 20))
            if len(prefix) + len(forced) > n:
                raise ValueError("Forced sequence exceeds the generation budget")
            eager_buffers = super()._buffers(n)
            graph_buffers = self._buffers(n)
            def measure(a,b):
                d=(a-b).float()
                return torch.stack((d.abs().max(),d.square().mean(),
                                    a.float().square().mean(),(a.argmax()==b.argmax()).float(),
                                    (a==b).all().float()))
            rows = [measure(super()._logits(prefix,0,eager_buffers),self._logits(prefix,0,graph_buffers))]
            for i in range(len(forced)):
                inp=self.speech_embedding[forced[i:i+1]]
                offset=len(prefix)+i
                rows.append(measure(super()._logits(inp,offset,eager_buffers),
                                    self._logits(inp,offset,graph_buffers)))
            result=torch.stack(rows).cpu()
            decode=result[1:]
            if not torch.isfinite(result).all():
                raise FloatingPointError("Nonfinite eager or graph logits in parity check")
            return dict(prefill_bit_equal=bool(result[0,4]), checked_steps=len(forced),
                        decode_max_abs=float(decode[:,0].max()),
                        decode_relative_rmse=float((decode[:,1].sum()/decode[:,2].sum().clamp_min(1e-30)).sqrt()),
                        equal_argmax_steps=int(decode[:,3].sum()),bit_equal_steps=int(decode[:,4].sum()),
                        per_step_max_abs=decode[:,0].tolist())
        finally:
            self._release()
