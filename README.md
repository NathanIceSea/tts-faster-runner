# TTS Faster Runner

TTS Faster Runner 把本机的 Qwen3-TTS 和 Kokoro 模型做成可以在网页上调试、试听，并由插件按 ID 调用的语音。一条语音由模型、运行环境和声音参数组成，保存后立即可用。

Qwen3-TTS 通过 qwentts.cpp 原生 CUDA 后端运行 GGUF 权重，面向 RTX 20 系列。Kokoro 用官方 PyTorch 权重和 Misaki 分词，适合在 CPU 上运行，也可以使用 CUDA。程序只加载语音实际用到的模型。

## 安装和运行

需要 Python 3.12 或 3.13。以下命令在项目目录中运行。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install ".[qwen-cuda,kokoro]"
python -m spacy download en_core_web_sm
tts-faster-runner serve --open
```

只使用 Qwen3-TTS 时，安装 `".[qwen-cuda]"`。只使用 Kokoro 时，安装 `".[kokoro]"`；要用美式英语和英式英语音色，还要安装 `en_core_web_sm`。将已构建的 wheel 交给用户时，安装命令为 `python -m pip install "tts_faster_runner-0.1.0-py3-none-any.whl[qwen-cuda,kokoro]"`。也可以通过 `python -m tts_faster_runner serve` 启动。

程序只检测运行环境，不负责安装。Qwen3-TTS 需要能运行 CUDA 12 后端的 NVIDIA 驱动。Kokoro 默认在 CPU 运行，要在显卡上运行，先按 PyTorch 的安装说明为对应的 Python 安装 CUDA 版 PyTorch。「状态」页列出每个后端能否使用、检测到哪些设备，以及缺少的组件。服务启动时会打印管理地址，默认是 `http://127.0.0.1:17800`。[`realtimetts-qwen-native`](https://pypi.org/project/realtimetts-qwen-native/) · [PyTorch 安装说明](https://pytorch.org/get-started/locally/)

## 制作语音

制作顺序跟着依赖走：先做不需要样本的语音，用它生成样本，再用样本做克隆语音。

- 在「模型」准备模型。可以直接下载，也可以在模型条目上指定已有的文件。已有的本地权重较多时，用「批量识别本地目录」一次认出并使用它们。
- 在「语音」新建语音。选模型后，表单只显示这个模型接受的参数。内置音色和声音描述不需要样本，可以直接保存。
- 在「试听与生成」选择语音、输入文字并生成。结果先临时保留，满意的点「保存为样本」，未保存的结果在服务重启后清除。
- 在「样本库」挑一份样本，选「用它创建克隆语音」，再到语音表单补全参数。样本也可以录制或上传。
- 语音保存后即可复制 ID，交给插件调用。

声音描述适合“先设计、再克隆”。同一段描述每次生成的音色都有差异，用 VoiceDesign 多生成几次，挑一条存为样本，再用 Base 克隆，就得到音色固定的语音。克隆时默认结合逐字稿模仿发音和节奏，只想提取音色时选「仅使用音色」。

样本库接受 8 至 96 kHz、16 位 PCM WAV，单声道和双声道均可。单份样本应为 0.25 至 120 秒，大小上限 12 MiB。样本可以写备注，记下语言、录制条件或用途。生成的样本会记下生成它的语音、模型、运行环境、声音参数和种子。

## 模型

每个模型对应一份确定的权重：检查点、格式和量化任一项不同就是不同的模型。由同一检查点派生的模型属于同一个模型族，「模型」页按模型族分组。

| 模型族 | 模型 | 声音参数 | 后端与设备 |
| --- | --- | --- | --- |
| Qwen3-TTS 0.6B、1.7B Base | GGUF Q8_0、GGUF Q4_K_M | 参考音克隆，可选仅使用音色 | qwentts.cpp，CUDA 显卡 |
| Qwen3-TTS 0.6B、1.7B CustomVoice | GGUF Q8_0、GGUF Q4_K_M | 内置音色，1.7B 可加声音描述 | qwentts.cpp，CUDA 显卡 |
| Qwen3-TTS 1.7B VoiceDesign | GGUF Q8_0、GGUF Q4_K_M | 声音描述 | qwentts.cpp，CUDA 显卡 |
| Kokoro v1.0、v1.1-zh | PyTorch FP32 | 普通话、美式英语、英式英语的内置音色 | PyTorch，CPU 或 CUDA 显卡 |

Qwen3-TTS 的语言是汉语、英语、日语、韩语、德语、法语、俄语、葡萄牙语、西班牙语和意大利语。同一量化的 Qwen3-TTS 模型共用一份 12Hz tokenizer，下载时已有就复用，删除某个模型时保留其他模型仍要用的文件。Kokoro 的可用音色取决于权重包里实际带有的音色文件。下载使用模型清单中固定的仓库修订版本。

指定已有文件时，程序读取文件自带的信息确认它属于哪个模型，而不比对字节，所以在本地从原始权重转换出的同一份 GGUF 也能使用。GGUF 看文件头里的架构、尺寸、类型和量化；Kokoro 权重看官方文件的哈希。指定的文件被移走后，模型显示「文件失效」，用到它的语音暂时不可用。设计取舍见[设计文档](DESIGN.md)。[Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) · [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M) · [Misaki](https://github.com/hexgrad/misaki)

## 接入客户端

同机客户端使用 `http://127.0.0.1:17800/v1`。手机上的 TTS Server 使用电脑的局域网 IPv4 地址。启动时填写本机实际地址，命令行会打印可用的 API 地址。

```powershell
tts-faster-runner serve --lan-host 192.168.1.25 --lan-port 17801
```

公开接口支持 `GET /v1/models` 和 `POST /v1/audio/speech`。插件可以通过扩展接口 `GET /v1/audio/voices` 读取可用的语音，每项包含 `id`、`name`、`model`、`language` 和中文语言名 `language_name`。对于只允许填写通用模型名的客户端，填写 `tts-1`，服务按语音 ID 选择模型。下例可在 PowerShell 中运行。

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

标准接口的兼容范围包括 `model`、`input`、`voice`、`speed`、`response_format` 和 `instructions`。默认 MP3，也支持 WAV 和 PCM。WAV 和 PCM 输出均为单声道、24 kHz、16 位，裸 PCM 使用小端序。请求返回完整音频。`instructions` 只在请求写明模型 ID、且这个模型接受声音描述时生效。OpenAI 客户端需要在构造函数中填 API Key 时可填写任意占位值。局域网端口只提供插件 API 和健康检查，管理界面留在本机。[`Create speech` 接口](https://platform.openai.com/docs/api-reference/audio/createSpeech)

## 数据位置

`--data-dir` 优先，其次是环境变量 `TTS_FASTER_RUNNER_DATA_DIR`，最后是系统用户数据目录。Windows 默认使用 `%LOCALAPPDATA%\tts-faster-runner`。「状态」页可查看当前目录。

```powershell
tts-faster-runner serve --data-dir "D:\TTS\Runner" --open
```

数据库、样本和临时生成结果放在数据目录中。权重默认下载到 `models/`，也可以在数据目录创建 `server.toml` 单独设置。指定已有文件时，服务只记录位置，文件仍由你管理。迁移前停服务，再复制整个数据目录；指定文件的模型在新位置要重新指定路径。

```toml
models_dir = 'D:\TTS\Models'

[server]
port = 17800

[runtime_python]
qwentts = 'D:\TTS\QwenRuntime\Scripts\python.exe'
pytorch = 'D:\TTS\KokoroRuntime\Scripts\python.exe'
```

`runtime_python` 可省略，按后端指定独立的 Python 环境。指定后，检测和推理都在那个环境中进行，需要在其中安装对应后端以及 NumPy、SciPy。同一设备一次保留一个已加载的模型，换模型时重新加载，所以常用的两条语音最好分在不同设备上，例如 Kokoro 用 CPU、Qwen3-TTS 用显卡。RTF 是本次服务端耗时除以音频时长，低于 1 代表生成比播放快。首次使用一条语音时，耗时包含模型加载。

## 开发

```powershell
python -m pip install -e ".[test]"
python -m pytest
python -m pip install build
python -m build
```
