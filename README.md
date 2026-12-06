# TTS Faster Runner

TTS Faster Runner 把本机的 Qwen3-TTS 和 Kokoro 模型变成可以在网页上试听、管理并由插件调用的语音。选定模型和运行配置后，你可以调声音、保存参考样本，再发布一条有固定 ID 的语音。

Qwen3-TTS 通过原生 CUDA 后端运行 GGUF Q8_0 权重，面向 RTX 20 系列。Kokoro 用官方 PyTorch 权重和 Misaki 分词，适合在 CPU 上运行，也可以使用 CUDA。服务按实际选用的模型加载依赖和权重。

## 安装和运行

需要 Python 3.12 或 3.13。以下命令在项目目录中运行。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install ".[qwen-cuda,kokoro]"
python -m spacy download en_core_web_sm
tts-faster-runner serve --open
```

只使用 Qwen3-TTS 时，安装 `".[qwen-cuda]"`。只使用 Kokoro 时，安装 `".[kokoro]"`，并为英语安装 `en_core_web_sm`。将已构建的 wheel 交给用户时，安装命令为 `python -m pip install "tts_faster_runner-0.1.0-py3-none-any.whl[qwen-cuda,kokoro]"`。也可以通过 `python -m tts_faster_runner serve` 启动。

Qwen3-TTS 需要能运行 CUDA 12 后端的 NVIDIA 驱动。Kokoro 默认在 CPU 运行。给 Kokoro 运行配置选择 CUDA 前，请先按 PyTorch 的安装说明为对应 Python 安装 CUDA 版 PyTorch。服务启动时会打印管理地址，默认是 `http://127.0.0.1:17800`。[`realtimetts-qwen-native`](https://pypi.org/project/realtimetts-qwen-native/) · [PyTorch 安装说明](https://pytorch.org/get-started/locally/)

## 制作一条语音

- 在「模型」下载所需模型，或选择已有权重目录。下载完成后会创建一份运行配置，也可以为同一模型建立多份运行配置。
- 在「试听与生成」选择模型。Kokoro 和 Qwen3-TTS CustomVoice 可以直接挑内置音色。Qwen3-TTS VoiceDesign 接受声音描述，可以多次生成，每次结果都保存在样本库。
- 制作克隆语音时，在「样本库」上传 WAV、录制，或挑一份生成结果。选择「用作参考音」，用 Qwen3-TTS Base 为它创建语音配置。结合同类发音和节奏时请补齐逐字稿。只提取音色时可打开「仅使用音色」。
- 在「语音」保存可复用的语音配置，再选择模型、运行配置和兼容的语音配置来发布。发布后可以直接试听，或复制语音 ID 给插件。

样本库接受 8 至 96 kHz、16 位 PCM WAV，单声道和双声道均可。单份样本应为 0.25 至 120 秒，大小上限 12 MiB。试听文本会保存为生成样本的逐字稿。长文本可经 API 合成，试听结果仍受样本时长上限约束。

## 模型

| 模型 | 可用的语音配置 | 运行方式 |
| --- | --- | --- |
| Qwen3-TTS 12Hz Base 0.6B、1.7B | 参考音克隆，支持逐字稿和仅音色 | GGUF Q8_0，原生 CUDA |
| Qwen3-TTS 12Hz CustomVoice 0.6B、1.7B | 内置音色，1.7B 支持声音描述 | GGUF Q8_0，原生 CUDA |
| Qwen3-TTS 12Hz VoiceDesign 1.7B | 使用声音描述设计音色 | GGUF Q8_0，原生 CUDA |
| Kokoro v1.0、v1.1-zh | 普通话、美式英语和英式英语的内置音色，具体音色取决于本地权重包 | PyTorch、Misaki，CPU 或 CUDA |

本地 Qwen3-TTS 目录同时需要 talker 权重和共享的 12Hz tokenizer。Kokoro 目录需要模型权重、`config.json` 和 `voices/` 中的音色文件。管理界面会列出选定模型需要的文件。下载使用模型目录中固定的仓库修订版本。当前模型范围和推理取舍见[设计文档](DESIGN.md)。[Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) · [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M) · [Misaki](https://github.com/hexgrad/misaki)

## 接入客户端

同机客户端使用 `http://127.0.0.1:17800/v1`。手机上的 TTS Server 使用电脑的局域网 IPv4 地址。启动时填写本机实际地址，命令行会打印可用的 API 地址。

```powershell
tts-faster-runner serve --lan-host 192.168.1.25 --lan-port 17801
```

公开接口支持 `GET /v1/models` 和 `POST /v1/audio/speech`。插件可以通过扩展接口 `GET /v1/audio/voices` 读取已发布语音。对于只允许填写通用模型名的客户端，填写 `tts-1`。服务会按照语音 ID 选择绑定的模型与运行配置。下例可在 PowerShell 中运行。

```powershell
$request = @{
    model = "tts-1"
    input = "清晨，山谷里响起了钟声。"
    voice = "<语音 ID>"
    response_format = "wav"
} | ConvertTo-Json
Invoke-WebRequest -Method Post -Uri http://127.0.0.1:17800/v1/audio/speech `
    -ContentType "application/json; charset=utf-8" -Body ([Text.Encoding]::UTF8.GetBytes($request)) `
    -OutFile speech.wav
```

标准接口的首版兼容范围包括 `model`、`input`、`voice`、`speed` 和 `response_format`。默认 MP3，也支持 WAV 和 PCM。WAV 和 PCM 输出均为单声道、24 kHz、16 位，裸 PCM 使用小端序。请求返回完整音频。OpenAI 客户端需要在构造函数中填 API Key 时可填写任意占位值。局域网端口只提供插件 API 和健康检查，管理界面留在本机。[`Create speech` 接口](https://platform.openai.com/docs/api-reference/audio/createSpeech)

## 数据位置

`--data-dir` 优先，其次是环境变量 `TTS_FASTER_RUNNER_DATA_DIR`，最后是系统用户数据目录。Windows 默认使用 `%LOCALAPPDATA%\tts-faster-runner`。服务页可查看当前目录。

```powershell
tts-faster-runner serve --data-dir "D:\TTS\Runner" --open
```

数据库和样本放在数据目录中。权重默认下载到 `models/`，也可以在数据目录创建 `server.toml` 单独设置。引用已有权重时，服务记录目录位置，原目录继续由你管理。迁移前停服务，再复制整个数据目录。外部权重目录也要一并保留，或在新位置更新运行配置中的路径。

```toml
models_dir = 'D:\TTS\Models'

[server]
port = 17800

[runtime_python]
qwen-cuda = 'D:\TTS\QwenRuntime\Scripts\python.exe'
kokoro = 'D:\TTS\KokoroRuntime\Scripts\python.exe'
```

`runtime_python` 可省略。指定独立环境时，在该环境中安装对应后端以及 NumPy、SciPy。相同设备一次保留一份已加载的运行配置。比较性能时，用同一段文字连续试听两次。RTF 是本次服务端耗时除以音频时长，低于 1 代表完成生成所需的时间短于音频本身。切换配置后，首条试听也会计入加载耗时。

## 开发

```powershell
python -m pip install -e ".[test]"
python -m pytest
python -m pip install build
python -m build
```
