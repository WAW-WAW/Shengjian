# 第三方来源

仓库包含 Python 源码、工作台网页、模型结构参数和模型下载清单。安装命令会另外下载依赖与指定的官方模型文件。模型、解释器、加速运行库、FFmpeg 和录音均由源码包之外提供。

| 项目 | 用途与许可证 |
| --- | --- |
| CosyVoice | 仓库内 `runtime/windows-cosy/cosyvoice/` 的五个模型实现文件保留上游版权标头。CosyVoice 源码采用 Apache-2.0。[上游源码](https://github.com/QwenAudio/CosyVoice) · [许可证](https://github.com/QwenAudio/CosyVoice/blob/main/LICENSE) |
| ESPnet、HiFi-GAN、Parallel WaveGAN、BigVGAN | CosyVoice 声码器和卷积代码注明的来源。ESPnet 采用 Apache-2.0，后三者的 MIT 许可文本随源代码提供。[ESPnet](https://github.com/espnet/espnet) · [HiFi-GAN](https://github.com/jik876/hifi-gan) · [Parallel WaveGAN](https://github.com/kan-bayashi/ParallelWaveGAN) · [BigVGAN](https://github.com/NVIDIA/BigVGAN) |
| Fun-CosyVoice3-0.5B-2512 | 原生 GPU 路径使用的预训练模型。模型卡标记 Apache-2.0。权重由准备程序从固定上游版本取得，随后在本机构建推理用权重。[模型卡](https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512) |
| M5-TTS | CPU 路径下载上游 ONNX 模型和固定版本的 `infer_onnx.py`。上游项目和该模型卡标记 Apache-2.0。音频编解码器的来源与归属见上游说明。[代码](https://github.com/ASLP-lab/M5-TTS) · [模型卡](https://huggingface.co/ASLP-lab/M5-TTS-50M-ONNX) |
| Whisper | 转写使用 OpenAI Whisper small 及其分词资源。代码和模型权重按上游 MIT 许可提供。[上游说明](https://github.com/openai/whisper#license) · [分词器](https://huggingface.co/openai/whisper-small) |

安装时由 Python 包管理器获取的运行依赖包括 PyTorch、ONNX Runtime、NumPy、SciPy、Tokenizers、safetensors、PyYAML 以及 Whisper 的依赖。各自发行包中的许可证和告知适用于这些组件。FFmpeg 是可选的本机程序，具体编解码器和分发条件取决于所装版本。[FFmpeg 法律说明](https://ffmpeg.org/legal.html)

再次打包或分发模型、Python 运行时、CUDA 库或编解码器时，需要按实际分发的文件保留相应许可和告知。本仓库的 Apache-2.0 声明适用于声间原创部分。
