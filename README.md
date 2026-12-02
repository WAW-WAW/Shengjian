# 声间 · Shengjian

Windows 上的本地中文声音工作室。导入一段有权使用的参考录音，写下想让它说的话，试听生成结果，再保存成 WAV。长稿可以先看分段与数字读法，有一句读得不对，可以只重读那一段。

| 引擎 | 适用场景 |
| --- | --- |
| Windows 原生 GPU · Fun-CosyVoice3-0.5B | 使用支持 BF16 的 NVIDIA 显卡。单请求自回归生成、两步 Flow 与 HiFT 在 Windows 上运行，边生成边播放。可复用已保存的参考特征。 |
| Windows CPU · M5-TTS-50M-ONNX | 使用 ONNX Runtime 的 CPU 后端，可在没有独显的 Windows 电脑上尝试。生成能否跟上原速播放取决于 CPU 和文本。 |

## 从源码运行

面向 Windows 64 位、Python 3.12。下面是 PowerShell 命令。打开工作台只需 Python 标准库。第一次合成之前，需要安装所选引擎的运行库、模型与转写组件。模型准备程序会联网向上游下载并校验 SHA-256。准备好后，日常合成在本机进行。

```powershell
git clone https://github.com/WAW-WAW/Shengjian.git
cd Shengjian
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
```

**使用 NVIDIA GPU**。以下是原生 GPU 路径使用的 CUDA 13.0 PyTorch 构建，显卡驱动需与之兼容。

```powershell
.\.venv\Scripts\python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
.\.venv\Scripts\python -m pip install -r requirements.txt onnxruntime-gpu==1.26.0
.\.venv\Scripts\python tools/prepare_models.py --engine gpu
.\.venv\Scripts\python app/launcher.py --engine gpu
```

**使用 CPU**。为这个配置使用单独的虚拟环境，以免两个 ONNX Runtime 发行包覆盖彼此。

```powershell
py -3.12 -m venv .venv-cpu
.\.venv-cpu\Scripts\python -m pip install --upgrade pip
.\.venv-cpu\Scripts\python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv-cpu\Scripts\python -m pip install -r requirements.txt onnxruntime==1.26.0
.\.venv-cpu\Scripts\python tools/prepare_models.py --engine cpu
.\.venv-cpu\Scripts\python app/launcher.py --engine cpu
```

默认工作台地址是 `http://127.0.0.1:17880/`。有模型时，点击合成会启动所选引擎。模型在同一会话内可反复使用，页面可设置空闲卸载。关闭启动窗口会结束工作台和模型进程。

模型保存在项目的 `models/`。GPU 安装会保留上游检查点，并在本机转换出推理用权重，准备时请预留约 10 GB 磁盘空间，Python、PyTorch 和驱动还需额外空间。两个引擎共用 Whisper 文件。可给模型准备程序和启动器传入相同的 `--models` 路径来更换模型盘。已有完整镜像时可用 `--offline-source`，目录结构及每个文件的预期摘要见 [模型清单](tools/model-sources.json)。

## 生成第一句

1. 在「我的声音」选择「导入音频」。建议从 3–10 秒安静、单人、连续说话的片段开始。参考转写可以留空，也可自行校对。
2. 确认自己拥有相应授权，保存声音。在编辑区输入普通话文本，可展开「查看分段与读法」。
3. 点击「生成我的声音」。可以取消任务、试听成品、保存 WAV，或在生成记录里重读某一段。多段稿的时间轴与重新生成记录均保存在本地。

基础输入输出为 WAV。自行安装 FFmpeg 并将 `ffmpeg.exe` 加入 PATH 后重开工作台，页面会显示额外的输入和导出格式。可用编码器取决于安装的 FFmpeg 构建。

## 声音、文件与使用边界

- 声音库默认在 `%LOCALAPPDATA%\Shengjian-Open\Studio`，可用 `--data-dir` 指定新目录。参考录音以副本保存在库中，生成记录和 WAV 也在本机。更换引擎前请先关闭正在使用同一声音库的工作台。
- 「本地数据」可查看位置和占用，并在确认后清理缓存或声音资料。浏览器草稿按浏览器和工作台地址分别保存。自己另存的文件、其他浏览器和系统备份需分别管理。异常退出可能留下系统临时目录中的 `shengjian-worker-*` 文件夹。
- 当前单次提交上限为 1000 个计数字符、最多 128 段。模型分段生成，同一份长稿仍可能有漏读、误读或接缝。强伴奏、多人同时说话、耳语和远场录音也可能使声音偏离目标。自动文字核对可帮助定位值得重听的段落。
- 请使用自己的声音或已经获得授权的录音。分享生成音频时请标明 AI 合成，尊重说话人的身份与意愿。不要用于冒充、欺诈或未经授权的声音复制。

## 这次发布验证了什么

在 Windows 上从本仓库的源码和上游模型运行了两个真实引擎。以临时生成的中文系统语音作为唯一参考，用浏览器完成了导入、分段、合成和 WAV 导出。GPU 两段、CPU 单段的两次回归中，浏览器收到的 PCM 与对应 WAV 的音频数据逐字节一致，页面未发出外部网络请求。该检查涵盖这两条样例的交付完整性。自然录音的音色相似度、噪声环境和不同电脑上的延迟需要分别实测。

本次发布为源码开发者预览。依赖及模型准备步骤见上文，完整的空白 Windows 安装器验收仍待进行。欢迎提交带有复现条件的问题，请避免上传个人录音、声纹缓存或整份声音库。

空声音库、前端资源及分段预览的回归可以直接运行 `python -B -m unittest discover -s tests -v`。

声间原创部分采用 Apache-2.0。[许可证](LICENSE) · [第三方来源](THIRD_PARTY.md) · [开源声明](OPEN_SOURCE.md)
