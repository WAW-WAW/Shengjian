# 声间 · Shengjian

声间是 Windows 本地中文声音工作室。导入一段有权使用的录音，写下想说的话，就能试听、保存 WAV。长稿可以先查看分段与数字读法，读错的一段可以单独重读。

## 安装并启动

**[下载 Windows 一键启动器 Shengjian.exe](https://github.com/WAW-WAW/Shengjian/releases/download/v1.0.0-preview.2/Shengjian.exe)**

1. 把文件放到准备存放模型的位置，例如空间充足的数据盘文件夹。全新安装的固定下载清单约 7.2 GB。建议预留 20 GB，以容纳运行库、下载缓存、原始模型和转换后的权重。
2. 双击。声间先检测 NVIDIA 显卡、驱动与可用显存，然后自动准备专用 Python、GPU 运行库、FFmpeg、参考转写组件和模型。窗口显示各阶段进度。首次需要联网，大文件校验完成后进入本地模型转换。
3. 工作台在默认浏览器中打开，桌面会尝试创建「声间工作台」快捷方式。保存参考声音，输入普通话文本，点击「生成我的声音」。以后双击桌面快捷方式即可，已准备好的依赖和模型可离线复用。在同一会话连续生成会复用已加载的引擎。

工作台导航里有「使用说明」。也可以离线打开安装目录里的「使用说明.html」，或单独下载一份。[中文使用说明书](https://github.com/WAW-WAW/Shengjian/releases/download/v1.0.0-preview.2/Shengjian-Guide.html)

合成使用 **Fun-CosyVoice3-0.5B-2512，Windows 原生 GPU，两步 Flow + HiFT**。要求 64 位 Windows 10/11、支持原生 BF16 的 NVIDIA 显卡（计算能力 8.0 或以上）及支持 CUDA 13 的驱动。用户无需另装 Python、CUDA Toolkit、WSL 或手动选模型。缺少兼容显卡、驱动不合适或可用显存不足时会显示原因并停止，声音生成只会在 GPU 上执行。参考转写等辅助工作会用到 CPU。

首次下载中断可重新双击，大文件在上游支持时按已完成的分块续传。缺少 Microsoft Visual C++ 运行库的系统会提示安装经过签名验证的微软组件。启动器未使用商业代码签名，可在发布页对照 SHA-256。关闭启动窗口会结束工作台服务，下一次使用时模型需要重新载入显存。[发布文件与校验值](https://github.com/WAW-WAW/Shengjian/releases/tag/v1.0.0-preview.2)

## 使用和数据

- 建议先用 3–10 秒清楚、连续的单人普通话录音。可直接导入 WAV，其他可用格式会随本地 FFmpeg 编解码能力显示。参考转写可以留空或自行校对。
- 最长可提交 1000 个计数字符、128 段。长稿仍可能出现漏读、读错和段间接缝。伴奏、多人重叠、耳语或远场录音可能影响音色。工作台支持取消、重试、试听、单段重读和导出。
- 程序、模型和下载缓存默认在启动器旁的 `Shengjian-GPU`。新声音库位于其中的 `Data`。用过上一公开预览版且已建立声音库的用户会沿用 `%LOCALAPPDATA%\Shengjian-Open\Studio`。工作台的「本地数据」显示实际位置，可在确认后删除录音、历史和缓存。用户自行另存的文件由用户管理。
- 浏览器访问本机 `127.0.0.1:17880`。录音、特征和生成结果留在本机。使用自己的声音或已获授权的录音，分享时请说明音频由 AI 合成。

## 从源码运行

Windows 用户也可以解压源码并双击 `Start Shengjian.cmd`，使用相同的显卡检测、安装和启动流程。维护者可在 Windows 的 Git 工作树中运行 `python tools/build_windows.py --revision HEAD`，从指定提交重新构建单文件启动器。模型地址、字节数与 SHA-256 记录在[模型清单](tools/model-sources.json)中。

启动器支持 `--check-gpu`（仅检测显卡）、`--prepare-only`（仅完成安装）、`--home`（安装与模型目录）、`--data-dir`（声音库目录）。从源码检查轻量回归可运行 `python -B -m unittest discover -s tests -v`。

声间原创代码采用 Apache-2.0。[许可证](LICENSE) · [第三方来源](THIRD_PARTY.md) · [开源声明](OPEN_SOURCE.md)
