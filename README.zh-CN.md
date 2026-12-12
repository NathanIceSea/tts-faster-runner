# TTS Faster Runner

[English](README.md)

TTS Faster Runner 可在本机高效运行 Qwen3-TTS 和 Kokoro 开源语音合成模型，提供 Web 界面管理语音、模型和运行环境。你可以在网页上设计、试听和克隆语音，再通过 OpenAI 兼容 API 调用已保存的语音。项目支持 Windows 和 Linux，GPU 推理使用 NVIDIA CUDA，其中 qwentts.cpp 针对 RTX 图灵系列显卡做了优化，Kokoro 也可在 CPU 上运行。

- **语音**：保存一套可调用的配置，包括模型、推理后端、设备，以及内置音色、声音描述或参考样本等声音参数，供客户端通过语音 ID 调用
- **模型**：一套具体的权重，例如 Qwen3-TTS 1.7B Base 的 GGUF Q8_0 版本，相关模型归组在「模型」页的**模型族**下
- **推理后端**：借助 GGML 或 PyTorch 等框架在兼容设备上运行模型，权重格式和硬件决定可选的推理后端和设备

## 安装

将 [GitHub 最新正式版](https://github.com/NathanIceSea/tts-faster-runner/releases/latest) 的 wheel 装到自己指定目录下的虚拟环境，用于存放 Runner 和 Python 依赖，服务启动后再通过「运行环境」页按需安装推理组件。

Runner 支持 Python 3.12 和 3.13，使用 Kokoro 时需要 3.12。你可以用 [uv](https://docs.astral.sh/uv/) 选择 Python 3.12 并在缺少时按需下载，也可以直接使用电脑上已有的受支持版本和 pip。两种方式都会为「运行环境」页的安装命令准备 pip，其中 uv 通过 `--seed` 将 pip 装入虚拟环境。

### Windows (PowerShell)

选择安装目录，并在当前终端保留以下变量

```powershell
$runnerEnv = 'D:\tts-faster-runner-env'
$runnerPython = Join-Path $runnerEnv 'Scripts\python.exe'
```

使用 uv 时，在选定的安装目录创建虚拟环境

```powershell
uv venv --python 3.12 --seed $runnerEnv
```

使用 Python + pip 时，用 `python --version` 确认版本受支持，再创建环境

```powershell
python -m venv $runnerEnv
```

从 GitHub Releases 查询最新正式版的 wheel，并将下载地址保存在当前终端供安装命令使用

```powershell
$release = Invoke-RestMethod 'https://api.github.com/repos/NathanIceSea/tts-faster-runner/releases/latest'
$runnerWheel = ($release.assets | Where-Object name -Like 'tts_faster_runner-*-py3-none-any.whl' |
    Select-Object -First 1).browser_download_url
if (-not $runnerWheel) { throw 'The latest release has no Runner wheel.' }
```

使用 uv 时，将查到的 wheel 装入刚创建的虚拟环境

```powershell
uv pip install --python $runnerPython $runnerWheel
```

使用 Python + pip 时，通过环境里的 Python 安装 wheel

```powershell
& $runnerPython -m pip install --upgrade $runnerWheel
```

### Linux (shell)

选择运行服务的账号有权写入的目录，如果无法写入 `/opt`，可以改用用户目录下的路径，例如 `$HOME/.local/share/tts-faster-runner-env`

```bash
runner_env=/opt/tts-faster-runner-env
runner_python="$runner_env/bin/python"
```

使用 uv 时，在选定的安装目录创建虚拟环境

```bash
uv venv --python 3.12 --seed "$runner_env"
```

使用 Python + pip 时，先用 `python3 --version` 确认版本受支持，如果缺少 `venv`，再安装与 Python 版本匹配的发行版软件包，例如 Debian 默认 Python 对应的 [`python3-venv`](https://packages.debian.org/stable/python3-venv)

```bash
python3 -m venv "$runner_env"
```

用环境里的 Python 查询最新正式版的 wheel，并将下载地址保存在当前终端供安装命令使用

```bash
runner_wheel=$("$runner_python" - <<'PY'
import json
from fnmatch import fnmatchcase
from urllib.request import urlopen

with urlopen("https://api.github.com/repos/NathanIceSea/tts-faster-runner/releases/latest", timeout=20) as response:
    assets = json.load(response)["assets"]
for asset in assets:
    if fnmatchcase(asset["name"], "tts_faster_runner-*-py3-none-any.whl"):
        print(asset["browser_download_url"])
        break
else:
    raise SystemExit("The latest release has no Runner wheel.")
PY
)
```

使用 uv 时，将查到的 wheel 装入刚创建的虚拟环境

```bash
uv pip install --python "$runner_python" "$runner_wheel"
```

使用 Python + pip 时，通过环境里的 Python 安装 wheel

```bash
"$runner_python" -m pip install --upgrade "$runner_wheel"
```

## 选择数据目录并启动

首次启动前，先选择用于保存语音、样本、下载的模型权重和日志的**数据目录**。Windows 默认使用 `%LOCALAPPDATA%\tts-faster-runner`，Linux 默认使用 `~/.local/share/tts-faster-runner`，可以通过 `TTS_FASTER_RUNNER_DATA_DIR` 指定其他位置，也可以在启动时用 `--data-dir` 覆盖环境变量。

每个平台任选一种启动方式，安装目录与示例不同时，将命令中的路径换成实际路径。

### Windows

激活虚拟环境后启动

```powershell
$env:TTS_FASTER_RUNNER_DATA_DIR = 'D:\tts-faster-runner-data'
& 'D:\tts-faster-runner-env\Scripts\Activate.ps1'
tts-faster-runner serve --open
```

直接使用虚拟环境的 Python 启动

```powershell
$env:TTS_FASTER_RUNNER_DATA_DIR = 'D:\tts-faster-runner-data'
& 'D:\tts-faster-runner-env\Scripts\python.exe' -m tts_faster_runner serve --open
```

### Linux

激活虚拟环境后启动

```bash
export TTS_FASTER_RUNNER_DATA_DIR="$HOME/tts-faster-runner-data"
. /opt/tts-faster-runner-env/bin/activate
tts-faster-runner serve
```

直接使用虚拟环境的 Python 启动

```bash
export TTS_FASTER_RUNNER_DATA_DIR="$HOME/tts-faster-runner-data"
/opt/tts-faster-runner-env/bin/python -m tts_faster_runner serve
```

启动后，用终端打印的带令牌地址进入管理页面，也可以在装有浏览器的电脑上通过 `--open` 自动打开该地址。同一台主机一次只运行一个 Runner 服务实例，即使指定了不同的端口或数据目录。

## 生成音频

- 在 **运行环境** 页按「安装命令」准备所需的框架和后端，完成后点「重新检测」。使用 PyTorch 时，先安装与后端和设备匹配的构建。
- 在 **模型** 页下载与后端匹配的权重，也可以指定已有文件或批量识别目录里的本地模型。
- 在 **试听与生成** 页选择模型、后端和设备，再填写声音参数，或导入已有语音并调整参数以对比效果。生成后，可以通过「另存为新语音」取得语音 ID 供客户端调用，也可以选择「保存为样本」保留音频。

克隆语音时，在「样本库」选择一份样本并点「用于克隆」。也可以先用声音描述生成样本，再把它作为 Base 模型的参考音。「样本库」接受上传或录制的 16 位 PCM WAV (8–96 kHz，单声道或双声道，0.25–120 秒，最大 12 MiB)。「试听与生成」中的「载入配置」会保留当前文本和种子。要重复某次生成，可以从结果卡片复制当时的文本和种子。

## 升级与卸载

**升级**时，先按 `Ctrl+C` 停止 Runner，再查询最新 wheel 并对原虚拟环境重新执行安装命令。如果新开了终端，按安装章节重新设置路径变量，重启时继续使用原数据目录。

**卸载**前先停止 Runner，再按平台和安装方式选择对应的命令。

| 平台 | uv | Python + pip |
| --- | --- | --- |
| Windows | `uv pip uninstall --python $runnerPython tts-faster-runner` | `& $runnerPython -m pip uninstall tts-faster-runner` |
| Linux | `uv pip uninstall --python "$runner_python" tts-faster-runner` | `"$runner_python" -m pip uninstall tts-faster-runner` |

删除专用虚拟环境目录可以释放依赖占用的空间。如果还要使用原来的语音、样本或模型，保留数据目录即可。

## 支持的模型与运行环境

| 模型族 | 权重 | 声音能力 |
| --- | --- | --- |
| Qwen3-TTS 0.6B、1.7B Base | GGUF Q8_0、GGUF Q4_K_M、Safetensors BF16 | 参考音克隆，可选仅使用音色 |
| Qwen3-TTS 0.6B、1.7B CustomVoice | GGUF Q8_0、GGUF Q4_K_M、Safetensors BF16 | 内置音色，1.7B 可加声音描述 |
| Qwen3-TTS 1.7B VoiceDesign | GGUF Q8_0、GGUF Q4_K_M、Safetensors BF16 | 通过文字描述设计声音 |
| Kokoro v1.0、v1.1-zh | PTH FP32 | 普通话、美式英语、英式英语的内置音色，可选音色取决于已有的音色文件 |

| 推理后端 | 权重与设备 | 框架与依赖库 |
| --- | --- | --- |
| qwentts.cpp | Qwen3-TTS GGUF，NVIDIA 图灵显卡（计算能力 7.5） | 内置 GGML CUDA 构建、NumPy、SciPy |
| faster-qwen3-tts | Qwen3-TTS Safetensors BF16，使用兼容 CUDA 构建的 NVIDIA 图灵及更新显卡 | PyTorch (CUDA Graph)、`qwen-tts-hf`、Transformers 5.15.1、torchaudio、NumPy、SciPy |
| Kokoro | Kokoro PTH，CPU 或受支持的 NVIDIA 显卡 | PyTorch、misaki 及语言依赖、NumPy、SciPy，英语音色另需 spaCy 的 `en_core_web_sm` |

Linux 上的 qwentts.cpp wheel 需要 glibc 2.35 或更新版本。「运行环境」页会显示当前硬件适用的 PyTorch 构建。只用 CPU 运行 Kokoro 时，建议先选装 CPU 版 PyTorch，尤其是在 Linux 上，默认安装可能会带入 CUDA 库。NumPy 和 SciPy 随 Runner 安装。

## 客户端接入与局域网访问

管理页面和管理接口使用 **17800**，OpenAI 兼容的客户端 API 使用 **17801**，两者默认监听 `127.0.0.1`。要在局域网访问，可以在启动命令中追加 `--lan-host 192.168.1.25`，把示例 IP 换成服务器的局域网 IPv4 地址，也可以用 `--port` 或 `--api-port` 分别修改端口。

访问管理页面时使用启动时打印的带令牌地址。由于客户端 API 无需鉴权，且局域网连接使用明文 HTTP，请在可信网络中开启局域网访问。

客户端的 API 地址填 `http://127.0.0.1:17801/v1`。从其他设备连接时，把 `127.0.0.1` 换成服务器的局域网 IP。从「语音」页或 `GET /v1/audio/voices` 获取语音 ID，替换示例中的 `YOUR_VOICE_ID`。模型填 `tts-1` 时，Runner 使用该语音保存的模型。

```bash
curl -f http://127.0.0.1:17801/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"tts-1","voice":"YOUR_VOICE_ID","input":"清晨，山谷里响起了钟声。","response_format":"wav"}' \
  -o speech.wav
```

`GET /v1/models` 列出可用模型。合成接口支持 `speed`，默认输出 MP3，也支持 WAV 和裸 PCM。如果 OpenAI 客户端要求填写 API Key，填任意占位值即可。

## 存储与配置

- 下载的权重默认放在数据目录的 `models/` 中，需要单独存放时，可以在数据目录的 `server.toml` 中把 `models_dir` 设为绝对路径。该目录由 Runner 管理，指定已有模型时请选择此目录以外的文件。
- 迁移时先停止服务，复制数据目录，再用新路径启动，如果外部模型文件也移动了，请更新对应的文件路径。
- 安装路径决定虚拟环境的存放位置。如果也要指定安装包的下载缓存位置，可在安装前设置对应的 `UV_CACHE_DIR` 或 `PIP_CACHE_DIR`。

## 开发

在仓库目录中使用 Python 3.12 或 3.13 建立开发环境。检查管理界面脚本需要 Node.js。

```bash
python -m pip install -e ".[test]" build
python -m pytest
git ls-files '*.js' | xargs -n 1 node --check
python -m build
```

以上命令适用于 POSIX Shell，Windows 可以使用 Git Bash。推理测试使用替身，无需模型权重或显卡。CI 在 Windows 和 Linux 上运行检查，并核对管理页面的文件是否随 wheel 打包。推送与 `__version__` 一致的 `vX.Y.Z` 标签，即可将通过检查的 wheel 和源码包发布到 GitHub Releases。

项目概念和实现见 [设计文档](docs/DESIGN.md)。本项目以 [MIT 许可证](LICENSE)发布，推理后端、依赖库和模型权重遵循各自的许可证。
