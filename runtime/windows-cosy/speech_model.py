"""One native two-step CosyVoice session for a single Windows workstation."""
from contextlib import closing
from pathlib import Path
from time import perf_counter

import torch

from native_acoustic import NativeAcoustic
from native_ar_graph import NativeARGraph
from native_front import NativeFront, PREFIX, text_tokenizer
from reference_cache import Cache
from token_pipeline import produce_tokens


class SpeechModel:
    def __init__(self, runtime, model_index, device_tag, *, model_dir=None, prewarm=True, parallel=False,
                 acoustic_factory=NativeAcoustic):
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("本机未检测到支持 BF16 的 NVIDIA 显卡。")
        folder = Path(model_dir) if model_dir is not None else Path(runtime) / "model"
        self.folder = folder
        self.cache = Cache(model_index,folder,device_tag=device_tag)
        self.front = None
        self.front_loads = 0
        self.reference_hit = None
        self.tokenizer = text_tokenizer(folder)
        self.ar = NativeARGraph(folder)
        self.acoustic = acoustic_factory(folder)
        self.parallel = parallel
        self.after_first_packet = False
        self.ar_stream = torch.cuda.Stream()
        self.prewarm_seconds = 0.
        if prewarm:
            start = perf_counter()
            self.ar.prewarm()
            self.acoustic.prewarm()
            self.prewarm_seconds = perf_counter() - start
        torch.cuda.synchronize()

    def extract_reference(self, audio, rate):
        if self.front is None:
            self.front = NativeFront(self.folder,provider="cuda")
            self.front_loads += 1
        return self.front.reference(audio,rate)

    def reference(self, cache_file, blob, audio, rate):
        features,self.reference_hit = self.cache.resolve(cache_file,blob,lambda: self.extract_reference(audio,rate))
        return features

    def stream(self, text, transcript, features, seed):
        prompt = self.tokenizer.encode(PREFIX + transcript).ids
        target = self.tokenizer.encode(text).ids
        ref_tokens = features["llm_prompt_speech_token"].reshape(-1).tolist()
        def generate():
            return self.ar.generate(target,prompt,ref_tokens,seed=seed)
        if self.after_first_packet:
            def handoff():
                # Keep all AR temporaries on one stream for their entire lifetime,
                # including early cancellation. Only CPU integers cross threads.
                self.ar_stream.wait_stream(torch.cuda.current_stream(self.ar_stream.device))
                source = generate()
                try:
                    for _ in range(18):
                        with torch.cuda.stream(self.ar_stream):
                            token = next(source,None)
                        if token is None:
                            return
                        yield token
                    self.acoustic.flow.capture_early = False
                    with produce_tokens(lambda:source,self.ar_stream) as ahead:
                        yield from ahead
                finally:
                    with torch.cuda.stream(self.ar_stream):
                        source.close()
            if self.ar.allow_capture:
                raise RuntimeError("AR graphs must be prepared before concurrent playback")
            with closing(handoff()) as tokens, closing(self.acoustic.stream(tokens,features)) as pcm:
                for part in pcm:
                    yield part.astype("<i2",copy=False).tobytes()
            return
        if self.parallel and (self.ar.allow_capture or self.acoustic.flow.capture_early):
            raise RuntimeError("GPU capture must finish before concurrent playback")
        source = produce_tokens(generate,self.ar_stream) if self.parallel else closing(generate())
        with source as tokens, closing(self.acoustic.stream(tokens,features)) as pcm:
            for part in pcm:
                yield part.astype("<i2",copy=False).tobytes()
