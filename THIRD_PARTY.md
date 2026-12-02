# 第三方来源

仓库包含 Python 源码、工作台网页、模型结构参数和模型下载清单。安装命令会另外下载依赖与指定的官方模型文件。模型、解释器、加速运行库、FFmpeg 和录音均由源码包之外提供。

| 项目 | 用途与许可证 |
| --- | --- |
| CosyVoice | 仓库内 `runtime/windows-cosy/cosyvoice/` 的五个模型实现文件保留上游版权标头。CosyVoice 源码采用 Apache-2.0。[上游源码](https://github.com/QwenAudio/CosyVoice) · [许可证](https://github.com/QwenAudio/CosyVoice/blob/main/LICENSE) |
| ESPnet、HiFi-GAN、Parallel WaveGAN、BigVGAN | CosyVoice 声码器和卷积代码注明的来源。ESPnet 采用 Apache-2.0，后三者的 MIT 许可文本随源代码提供。[ESPnet](https://github.com/espnet/espnet) · [HiFi-GAN](https://github.com/jik876/hifi-gan) · [Parallel WaveGAN](https://github.com/kan-bayashi/ParallelWaveGAN) · [BigVGAN](https://github.com/NVIDIA/BigVGAN) |
| Fun-CosyVoice3-0.5B-2512 | 原生 GPU 路径使用的预训练模型。模型卡标记 Apache-2.0。权重由准备程序从固定上游版本取得，随后在本机构建推理用权重。[模型卡](https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512) |
| Whisper | 转写使用 OpenAI Whisper small 及其分词资源。代码和模型权重按上游 MIT 许可提供。[上游说明](https://github.com/openai/whisper#license) · [分词器](https://huggingface.co/openai/whisper-small) |

启动器包含本仓库的源文件和编译后的启动代码。首次准备环境时从 Astral 的 python-build-standalone 取得固定版本的 CPython，并保留压缩包内的许可证。缺少 Microsoft Visual C++ 运行库时从微软取得其官方安装程序，验证微软签名后调用。[Python 许可](https://docs.python.org/3/license.html) · [Python 构建发行说明](https://github.com/astral-sh/python-build-standalone) · [微软运行库](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist)

安装时从上游取得 PyTorch CUDA 构建、ONNX Runtime、NumPy、SciPy、Tokenizers、safetensors、PyYAML、Whisper 及其依赖。ONNX Runtime 使用微软发布的 CUDA 13 构建，与本版 PyTorch 配套。音频格式转换使用 imageio-ffmpeg 发行包提供的 FFmpeg 程序。各组件适用其发行包内的许可和告知。FFmpeg 的许可取决于该二进制的构建配置。[Windows 依赖清单](tools/windows-packages.json) · [ONNX Runtime 安装说明](https://onnxruntime.ai/docs/install/) · [imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg) · [FFmpeg 许可说明](https://ffmpeg.org/legal.html)

再次打包或分发模型、Python 运行时、CUDA 库或编解码器时，需要按实际分发的文件保留相应许可和告知。本仓库的 Apache-2.0 声明适用于声间原创部分。
