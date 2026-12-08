# TTS Faster Runner

TTS Faster Runner 把本机的 Qwen3-TTS 和 Kokoro 模型做成可以在网页上调试、试听，并由插件按 ID 调用的语音。一条语音由模型、运行环境和声音参数组成，保存后立即可用。

Qwen3-TTS 有两个推理后端。qwentts.cpp 运行 GGUF 权重，运行框架是随它安装的 GGML CUDA 版，用的是为图灵架构（RTX 20 系列）构建、调优和测试的版本，只在图灵显卡上提供，是这类显卡上更快的一条路径。faster-qwen3-tts 在 PyTorch 上用 CUDA Graph 运行官方 BF16 权重，在图灵及更新的显卡上提供，是 RTX 30 系列及以后唯一的路径。Kokoro 由推理后端 kokoro 在 PyTorch 上运行官方权重，用 misaki 分词，可以在 CPU 或 NVIDIA 显卡上运行。程序只加载语音实际用到的模型。

## 安装和运行

支持 Windows 和 Linux。需要 Python 3.12 或 3.13。Kokoro 只能装在 Python 3.12 上，用 Python 3.13 时只安装 Qwen3-TTS，或在 `server.toml` 里为 Kokoro 指定一个单独的 Python 3.12 环境（见「数据位置」）。以下命令在项目目录中运行，按 Windows PowerShell 写；Linux 上把激活环境换成 `source .venv/bin/activate`，其余相同。

Linux 上有几点不同：qwentts.cpp 需要 glibc 2.35 或更新（Ubuntu 22.04、Debian 12 起）；PyPI 上的 PyTorch 默认就是 CUDA 版，连同 CUDA 库约 3 GB，只用 CPU 时先从 CPU 源安装；只带 Python 3.13 的发行版（如 Debian 13）要用 Kokoro 时，另装一个 3.12（例如用 `uv python install 3.12`），建一个虚拟环境并在 `server.toml` 里指给 Kokoro。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

装有图灵显卡（RTX 20 系列）时安装 qwentts.cpp（更快）：

```powershell
python -m pip install ".[qwen-cuda,kokoro]"
```

装有 RTX 30 系列或更新的显卡时，或在图灵显卡上也要用 PyTorch 路径时，先装 CUDA 版 PyTorch，再装 faster-qwen3-tts。下面的 `cu134` 适用于支持 CUDA 13.4 以上的驱动，其他驱动按「运行环境」页给出的命令：

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cu134
```

```powershell
python -m pip install ".[qwen-torch,kokoro]"
```

`qwen-torch` 把 transformers 固定在 5.15.1，这是 faster-qwen3-tts 验证过、本项目实测过的版本。5.17 及更新的版本装得上但装载模型时会失败；5.16 未经实测。装的不是 5.15.1 时，「运行环境」页标为版本不兼容。

然后安装英语模型并启动：

```powershell
python -m spacy download en_core_web_sm
```

```powershell
tts-faster-runner serve --open
```

没有图灵或更新显卡的电脑只安装 `".[kokoro]"`。只使用 Qwen3-TTS 时去掉 `kokoro`。只使用 Kokoro 时，安装 `".[kokoro]"`；要用美式英语和英式英语音色，还要安装 `en_core_web_sm`。Kokoro v1.1-zh 的普通话里夹带英文时，装有 `en_core_web_sm` 读得最准，没有时改用 espeak 读出英文。从 GitHub Releases 下载 wheel，或把自己构建的 wheel 交给用户时，安装命令为 `python -m pip install "tts_faster_runner-0.1.1-py3-none-any.whl[qwen-cuda,kokoro]"`（用 PyTorch 路径时换成 `qwen-torch`，并先装 CUDA 版 PyTorch）。也可以通过 `python -m tts_faster_runner serve` 启动。

程序只检测运行环境，不负责安装。检测从设备开始：电脑上的显卡决定能运行哪些推理后端，「运行环境」页只列出这台电脑能运行的推理后端和它们的依赖，分推理后端、运行框架、依赖库和设备显示检测结果，缺少的组件下有可以展开的「安装命令」，给出可以复制的命令，Windows 上是 PowerShell 写法，Linux 上是 shell 写法。没有图灵显卡的电脑不列出 qwentts.cpp，没有图灵或更新显卡的电脑不列出 faster-qwen3-tts。qwentts.cpp 需要支持 CUDA 12 的 NVIDIA 驱动。缺少某个语言需要的依赖库时，只有这个语言不可选，例如没有 spaCy 英语模型时，Kokoro 的美式英语和英式英语不可选。

PyTorch 有 CPU 版和 CUDA 版，一个 Python 环境里只能装其中一种。CPU 版体积小，只能用 CPU；CUDA 版体积大得多，CPU 和 NVIDIA 显卡都能用，在 CPU 上的速度与 CPU 版相同。有 NVIDIA 显卡时两种都能用，「运行环境」页并列给出两条安装命令，CUDA 版按显卡驱动支持的 CUDA 版本选择对应的构建。`pip install kokoro` 在没有装 PyTorch 时，Windows 上装上 CPU 版，Linux 上装上 CUDA 版；要在 Windows 上让 Kokoro 用显卡，先装 CUDA 版 PyTorch；已经装了 CPU 版时，页面给出换装命令。PyTorch 的构建缺少某张显卡的架构时，这张显卡不出现在可选设备中，页面同样给出换装命令。

服务用两个端口：管理页面和管理接口在 17800，OpenAI 兼容的客户端 API 在 17801。启动时会打印管理地址，形如 `http://127.0.0.1:17800/?token=…`。管理界面需要这个令牌，用打印的地址或 `--open` 打开一次，浏览器就会记住，之后直接打开 `http://127.0.0.1:17800` 即可。令牌保存在数据目录的 `admin-token` 文件里，重启后不变；删除这个文件，下次启动时会换成新的令牌，之前的浏览器需要重新用打印的地址打开。侧栏底部可以切换主题（跟随系统、浅色、深色）和界面语言（中文、英文）。[`realtimetts-qwen-native`](https://pypi.org/project/realtimetts-qwen-native/) · [PyTorch 安装说明](https://pytorch.org/get-started/locally/)

## 制作语音

制作顺序跟着依赖走：先做不需要样本的语音，用它生成样本，再用样本做克隆语音。

- 在「模型」准备模型。可以直接下载，也可以在模型条目上指定已有的文件。已有的本地权重较多时，用「批量识别本地目录」一次认出并使用它们。
- 在「语音」新建语音。选模型后，表单只显示这个模型接受的参数。内置音色和声音描述不需要样本，可以直接保存。
- 在「试听与生成」调声音。左边是语音表单里的模型、运行环境和声音参数，在顶部选一条语音或「自定义」，点「导入」后开始调，改完直接生成，不影响已保存的语音；右边列出每次的结果和当时用的参数，适合反复调 VoiceDesign 的声音描述再对比。调满意了点「另存为新语音」，这时再起名字。已有语音要改，到「语音」里编辑。
- 生成前可以填写种子，留空则每次随机。点「载入配置」回到某次结果用的参数和种子，用同一配置和种子再生成会得到相同的音频；固定种子后只改声音描述，对比出的就只是描述的差别。
- 结果先临时保留，满意的点「保存为样本」，未保存的结果在服务重启后清除。超过 120 秒的结果可以试听，但不能保存为样本。
- 在「样本库」挑一份样本，选「用于克隆」，程序会在「试听与生成」里用支持克隆的模型填好参考音，试听满意后另存为语音。样本也可以录制或上传。
- 语音保存后即可复制 ID，交给插件调用。

声音描述适合“先设计、再克隆”。同一段描述每次生成的音色都有差异，用 VoiceDesign 多生成几次，挑一条存为样本，再用 Base 克隆，就得到音色固定的语音。克隆时默认结合逐字稿模仿发音和节奏，只想提取音色时选「仅使用音色」。

样本库接受 8 至 96 kHz、16 位 PCM WAV，单声道和双声道均可。单份样本应为 0.25 至 120 秒，大小上限 12 MiB。样本可以写备注，记下语言、录制条件或用途。生成的样本会记下生成时的模型、运行环境、声音参数、参考音当时的名称和种子，不记录来自哪条语音；凭这份配置，可以在「样本库」把它另存为新语音。

## 模型

每个模型对应一份确定的权重：检查点、格式和量化任一项不同就是不同的模型。由同一检查点派生的模型属于同一个模型族，「模型」页按模型族分组。

| 模型族 | 模型 | 声音参数 | 推理后端与设备 |
| --- | --- | --- | --- |
| Qwen3-TTS 0.6B、1.7B Base | GGUF Q8_0、GGUF Q4_K_M、Safetensors BF16 | 参考音克隆，可选仅使用音色 | GGUF 用 qwentts.cpp（图灵显卡），BF16 用 faster-qwen3-tts（图灵及更新） |
| Qwen3-TTS 0.6B、1.7B CustomVoice | GGUF Q8_0、GGUF Q4_K_M、Safetensors BF16 | 内置音色，1.7B 可加声音描述 | 同上 |
| Qwen3-TTS 1.7B VoiceDesign | GGUF Q8_0、GGUF Q4_K_M、Safetensors BF16 | 声音描述 | 同上 |
| Kokoro v1.0、v1.1-zh | PTH FP32 | 普通话、美式英语、英式英语的内置音色 | kokoro（PyTorch），CPU 或 CUDA 显卡 |

Qwen3-TTS 的语言是汉语、英语、日语、韩语、德语、法语、俄语、葡萄牙语、西班牙语和意大利语。同一量化的 GGUF 模型共用一份 12Hz tokenizer，下载时已有就复用，删除某个模型时保留其他模型仍要用的文件。Safetensors BF16 模型按官方仓库的布局各带一份，单个模型 2.5 GB（0.6B）或 4.5 GB（1.7B）。Kokoro 的可用音色取决于权重包里实际带有的音色文件。下载使用模型清单中固定的仓库修订版本。

指定已有文件时，程序读取文件自带的信息确认它属于哪个模型，而不比对字节，所以在本地从原始权重转换出的同一份 GGUF 也能使用。GGUF 看文件头里的架构、尺寸、类型和量化；Safetensors BF16 看 `config.json` 里的类型和尺寸以及权重的数据类型，指定的目录要保持官方仓库的布局（含 `speech_tokenizer` 子目录），Hugging Face 缓存里的快照目录可以直接用；Kokoro 权重看官方文件的哈希。指定的文件被移走后，模型显示「文件失效」，用到它的语音暂时不可用。设计取舍见[设计文档](docs/DESIGN.md)。[Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) · [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M) · [Misaki](https://github.com/hexgrad/misaki)

## 局域网访问

默认只在本机监听。用 `--lan-host` 指定这台电脑的局域网 IPv4 地址后，管理页面和客户端 API 在本机之外也监听这个地址，适合把服务放在 NAS 或其他个人服务器上，从别的设备使用和管理。命令行会打印本机和局域网各自的管理地址与 API 地址。

```powershell
tts-faster-runner serve --lan-host 192.168.1.25
```

两个端口可以用 `--port`（管理页面）和 `--api-port`（客户端 API）改。从别的设备打开管理页面，用打印的局域网管理地址，令牌同样只需带一次。管理页面按 IP 地址访问，用主机名访问会被拒绝；客户端 API 在局域网上可以用主机名。局域网上走的是不加密的 HTTP，令牌和操作内容可能被同一网络里的其他设备截获，只在可信的网络里开启。浏览器只允许本机地址或 HTTPS 页面使用麦克风，所以从别的设备上不能录制样本，可以上传。

## 接入客户端

同机客户端使用 `http://127.0.0.1:17801/v1`。手机上的 TTS Server 使用 `--lan-host` 打印的局域网 API 地址。

公开接口支持 `GET /v1/models` 和 `POST /v1/audio/speech`。插件可以通过扩展接口 `GET /v1/audio/voices` 读取可用的语音，每项包含 `id`、`name`、`model`、`language` 和语言名 `language_name`。语言名和错误信息按请求的 `Accept-Language` 用中文或英文返回，未指定时使用电脑的系统语言。列表中的语音都可以调用；语音暂时不可用时，调用返回 409 和原因。对于只允许填写通用模型名的客户端，填写 `tts-1`，服务按语音 ID 选择模型。下例可在 PowerShell 中运行。

```powershell
$request = @{
    model = "tts-1"
    input = "清晨，山谷里响起了钟声。"
    voice = "<语音 ID>"
    response_format = "wav"
} | ConvertTo-Json
Invoke-WebRequest -Method Post -Uri http://127.0.0.1:17801/v1/audio/speech `
    -ContentType "application/json; charset=utf-8" -Body ([Text.Encoding]::UTF8.GetBytes($request)) `
    -OutFile speech.wav
```

标准接口的兼容范围包括 `model`、`input`、`voice`、`speed`、`response_format` 和 `instructions`。默认 MP3，也支持 WAV 和 PCM。WAV 和 PCM 输出均为单声道、24 kHz、16 位，裸 PCM 使用小端序。请求返回完整音频。`instructions` 只在请求写明模型 ID、且这个模型接受声音描述时生效。OpenAI 客户端需要在构造函数中填 API Key 时可填写任意占位值。客户端 API 不需要鉴权，局域网中能访问这个端口的设备都可以调用。17801 只提供客户端 API 和健康检查，管理页面和管理接口只在 17800。[`Create speech` 接口](https://platform.openai.com/docs/api-reference/audio/createSpeech)

## 数据位置

`--data-dir` 优先，其次是环境变量 `TTS_FASTER_RUNNER_DATA_DIR`，最后是系统用户数据目录。Windows 默认使用 `%LOCALAPPDATA%\tts-faster-runner`，Linux 默认使用 `~/.local/share/tts-faster-runner`。「状态」页可查看当前目录。

```powershell
tts-faster-runner serve --data-dir "D:\TTS\Runner" --open
```

数据库、样本、临时生成结果、日志和管理令牌 `admin-token` 放在数据目录中。推理进程的日志按设备记录，超过 1 MiB 时转存为同名的 `.1` 文件，只保留最近一份旧日志。下载成功后不留日志，失败的下载日志可以在「状态」页查看和删除。权重默认下载到 `models/`，也可以在数据目录创建 `server.toml` 单独设置。指定已有文件时，服务只记录位置，文件仍由你管理。迁移前停服务，再复制整个数据目录；指定文件的模型在新位置要重新指定路径。

```toml
models_dir = 'D:\TTS\Models'

[server]
port = 17800
api_port = 17801
lan_host = '192.168.1.25'

[runtime_python]
qwentts = 'D:\TTS\QwenRuntime\Scripts\python.exe'
kokoro = 'D:\TTS\KokoroRuntime\Scripts\python.exe'
```

`runtime_python` 可省略，按推理后端指定独立的 Python 环境，键名是 `qwentts`、`faster-qwen3-tts` 和 `kokoro`。指定后，推理后端的运行框架和依赖库都在那个环境中检测，推理也在那里进行，需要在其中安装推理后端及其依赖库。同一设备一次保留一个已加载的模型，换模型时重新加载，所以常用的两条语音最好分在不同设备上，例如 Kokoro 用 CPU、Qwen3-TTS 用显卡。RTF 是本次服务端耗时（含排队、合成和编码）除以音频时长，低于 1 代表生成比播放快。首次使用一条语音时，耗时包含模型加载。

## 开发

CI 在每次推送到 main、每个拉取请求和每个版本标签时于 GitHub Actions 上运行，在 Windows 和 Linux 上分别用 Python 3.12 和 3.13 跑测试、检查管理界面脚本的语法、构建 sdist 和 wheel，并核对管理界面的每个文件都打进了 wheel。构建出的包作为附件 `dist` 留在这次运行的记录里，可以下载试用。测试用替身代替模型和推理，不需要模型、显卡或推理后端；检查脚本语法需要 Node.js。提交前可以在本机运行同样的检查：

```powershell
python -m pip install -e ".[test]" build
python -m pytest
git ls-files '*.js' | ForEach-Object { node --check $_ }
python -m build
```

`python -m build` 把 sdist 和 wheel 写到 `dist/`。`src/tts_faster_runner/web/` 下的 `.html`、`.css`、`.js` 都随 wheel 发布，新增文件不需要改打包配置。仓库统一使用 LF 换行，`.gitattributes` 在提交时把 Windows 上写出的 CRLF 换回 LF。

发布由版本标签触发。先把 `src/tts_faster_runner/__init__.py` 里的 `__version__` 改成新版本号并提交，再推送同名的标签，例如版本 0.2.0 对应 `v0.2.0`：

```powershell
git tag v0.2.0
```

```powershell
git push origin v0.2.0
```

CI 的检查通过后，这次构建的 wheel 和 sdist 发布为同名的 GitHub Release，发布说明由提交记录生成。标签与 `__version__` 不一致时不发布。

## 许可证

本项目以 [MIT 许可证](LICENSE) 发布。推理后端、依赖库和模型权重不随本项目分发，使用时遵循各自的许可证。
