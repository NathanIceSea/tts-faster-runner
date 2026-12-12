"""Text the service shows to people, kept by key in every interface language.

Code and stored data refer to text by key with parameters. It becomes words in one language only when it leaves the
service: in an HTTP response, in the language the request asks for, or on the command line, in the system's language.
Switching languages therefore never changes what is stored or how anything works.
"""
import os
import re

LANGUAGES = ("zh", "en")
SEPARATORS = {"list": ("、", ", "), "clauses": ("；", "; ")}

# Each key holds its Chinese and English text side by side, so neither can be left out.
PAIRS = {
    # Catalog: voice parameters
    "param.language": ("语言", "Language"),
    "param.speaker": ("内置音色", "Built-in speaker"),
    "param.sample_id": ("参考音", "Reference audio"),
    "param.speaker_only": ("仅使用音色", "Timbre only"),
    "param.instructions": ("声音描述", "Voice description"),
    "param.speaker_only.help": ("只提取参考音的音色，不结合逐字稿模仿发音和节奏。",
                                "Takes only the timbre of the reference audio, without following its transcript "
                                "for pronunciation and pacing."),
    "param.instructions.design.placeholder": ("例如：温和沉稳的中年男声，语速适中，略带磁性。",
                                              "e.g., A warm, steady middle-aged male voice at a moderate pace"),
    "param.instructions.style.help": ("可选，用来调整内置音色的语气和风格。",
                                      "Optional. Adjusts the tone and style of the built-in speaker."),
    "param.instructions.style.placeholder": ("例如：用轻快、带笑意的语气说话。",
                                             "e.g., Speak in a light, cheerful tone"),
    "language.Chinese": ("汉语", "Chinese"),
    "language.English": ("英语", "English"),
    "language.Japanese": ("日语", "Japanese"),
    "language.Korean": ("韩语", "Korean"),
    "language.German": ("德语", "German"),
    "language.French": ("法语", "French"),
    "language.Russian": ("俄语", "Russian"),
    "language.Portuguese": ("葡萄牙语", "Portuguese"),
    "language.Spanish": ("西班牙语", "Spanish"),
    "language.Italian": ("意大利语", "Italian"),
    "language.z": ("普通话", "Mandarin"),
    "language.a": ("美式英语", "American English"),
    "language.b": ("英式英语", "British English"),

    # Catalog: runtime and files
    "library.misaki-zh": ("misaki 中文依赖", "misaki Chinese extras"),
    "library.misaki-en": ("misaki 英语依赖", "misaki English extras"),
    "library.en-core-web-sm": ("spaCy 英语模型", "spaCy English model"),
    "backend.qwentts.requires": ("需要图灵架构（RTX 20 系列）的 NVIDIA 显卡",
                                 "Requires an NVIDIA graphics card of the Turing generation (RTX 20 series)"),
    "backend.faster-qwen3-tts.requires": ("需要图灵架构（RTX 20 系列）或更新的 NVIDIA 显卡",
                                          "Requires an NVIDIA graphics card of the Turing generation (RTX 20 series) or newer"),
    "framework.pytorch.cpu": ("CPU 版：只能用 CPU", "CPU build: CPU only"),
    "framework.pytorch.cuda": ("CUDA 版：CPU 和显卡都能用", "CUDA build: CPU and graphics card"),
    "framework.pytorch.driverTooOld": ("驱动不支持 PyTorch 的 CUDA 构建", "The driver supports no CUDA build of PyTorch"),
    "fileRole.talker": ("模型权重", "Model weights"),
    "fileRole.codec": ("12Hz tokenizer", "12Hz tokenizer"),
    "fileRole.weights": ("模型权重", "Model weights"),
    "fileRole.config": ("配置文件", "Config file"),
    "fileRole.voices": ("音色目录", "Voices folder"),
    "fileRole.generation_config": ("生成配置", "Generation config"),
    "fileRole.preprocessor": ("预处理配置", "Preprocessor config"),
    "fileRole.tokenizer_config": ("分词配置", "Tokenizer config"),
    "fileRole.vocab": ("词表", "Vocabulary"),
    "fileRole.merges": ("分词合并表", "Merges"),
    "fileRole.codec_config": ("12Hz tokenizer 配置", "12Hz tokenizer config"),
    "fileRole.codec_preprocessor": ("12Hz tokenizer 预处理配置", "12Hz tokenizer preprocessor config"),
    "fact.general.architecture": ("架构", "architecture"),
    "fact.general.name": ("名称", "name"),
    "fact.general.file_type": ("量化", "quantization"),
    "fact.qwen3-tts.model_size": ("尺寸", "size"),
    "fact.qwen3-tts.model_type": ("类型", "type"),
    "fact.qwen3-tts.tokenizer_type": ("tokenizer", "tokenizer"),
    "fact.model_type": ("模型种类", "model type"),
    "fact.tts_model_type": ("类型", "type"),
    "fact.tts_model_size": ("尺寸", "size"),
    "fact.tokenizer_type": ("tokenizer", "tokenizer"),
    "fact.safetensors.dtype": ("数据类型", "data type"),

    # Shared pieces
    "quote": ("「{text}」", "“{text}”"),

    # Request errors
    "error.request": ("请求", "Request"),
    "error.invalidField": ("{field}：{detail}", "{field}: {detail}"),
    "error.origin": ("请在管理页面操作。", "Use the admin page."),
    "error.unauthorized": ("需要管理令牌。请用启动服务时命令行打印的地址打开管理页面。",
                           "Admin token required. Open the admin page with the address the service printed when it started."),

    # The page shown to a browser without the admin token
    "gate.title": ("需要管理令牌", "Admin token required"),
    "gate.missing": ("管理页面要用带令牌的地址打开。启动服务时，命令行会打印这个地址：",
                     "The admin page opens with an address that carries its token. The service prints it when it starts:"),
    "gate.invalid": ("令牌不对，或者已经换过。请用启动服务时命令行打印的地址重新打开：",
                     "The token is wrong or has been replaced. Open the address the service printed when it started:"),
    "gate.remember": ("用它打开一次，这个浏览器就会记住令牌，之后直接打开管理页面即可。",
                      "Open it once and this browser remembers the token; after that, the admin page opens directly."),
    "gate.lost": ("找不到这个地址时，重新启动服务会再次打印。令牌也保存在数据目录的 admin-token 文件中。",
                  "If you can’t find it, restart the service to print it again. The token is also kept in the "
                  "admin-token file in the data directory."),
    "error.notFound": ("所选项目不存在。", "The selected item does not exist."),
    "error.inUse": ("这个项目仍在使用中。", "This item is still in use."),
    "error.deleteFailed": ("无法删除 {path}：{detail}", "Could not delete {path}: {detail}"),

    # Models
    "error.modelNotFound": ("未找到指定模型。", "Model not found."),
    "error.modelNotReady": ("模型「{name}」还没有就绪。请先在「模型」准备。",
                            "The model “{name}” is not ready. Prepare it in Models first."),
    "error.downloadUsesLocation": ("这个模型正在使用指定文件。移除路径后才能下载。",
                                   "This model uses local files. Remove the path before downloading."),
    "error.noDownload": ("这个模型没有已下载的文件。", "This model has no downloaded files."),
    "error.absolutePath": ("请填写完整路径。", "Enter an absolute path."),
    "error.outsideModels": ("无法删除模型目录以外的文件。", "Cannot delete files outside the managed models directory."),
    "error.pathNotFound": ("找不到这个路径。", "Path not found."),
    "error.folderNotFound": ("找不到这个目录。", "Folder not found."),
    "error.noModelFiles": ("这里没有这个模型可用的文件。{problems}", "No usable files for this model here. {problems}"),

    # Voice configurations
    "error.extraParams": ("这个模型不接受这些声音参数：{params}", "This model does not accept these voice parameters: {params}"),
    "error.chooseParam": ("请选择{param}。", "Choose a value for {param}."),
    "error.fillParam": ("请填写{param}。", "Fill in {param}."),
    "error.paramType": ("{param}的取值无效。", "The value for {param} is not valid."),
    "error.paramTooLong": ("{param}不能超过 {limit} 个字符。", "{param} must be at most {limit} characters."),
    "error.chooseSpeaker": ("请选择这个模型提供的内置音色。", "Choose a built-in speaker this model provides."),
    "error.speakerLanguage": ("所选音色与语言不一致。", "The selected speaker does not match the language."),
    "error.chooseSample": ("请从样本库选择参考音。", "Choose reference audio from the sample library."),
    "error.sampleNoTranscript": ("这份参考音还没有逐字稿。请补写逐字稿，或选择「{option}」。",
                                 "This reference audio has no transcript. Add one, or choose “{option}”."),
    "error.sampleFileMissing": ("参考音的音频文件已不在样本库目录中。",
                                "The reference audio file is no longer in the sample library."),
    "error.backendUnsupported": ("请选择这个模型支持的推理后端。", "Choose an inference backend this model supports."),
    "error.deviceInvalid": ("请选择这个推理后端可用的设备。", "Choose a device this inference backend can use."),
    "error.backendUnsupportedHere": ("这台电脑不能运行 {backend}，请选择其他模型。",
                                     "This computer cannot run {backend}. Choose another model."),
    "error.voiceUnavailable": ("这条语音暂时不可用：{reason}", "This voice is unavailable: {reason}"),
    "error.configUnavailable": ("这份配置暂时无法生成：{reason}", "This configuration cannot be generated now: {reason}"),
    "error.modelMismatch": ("指定模型与这条语音的模型不一致。", "The requested model does not match this voice’s model."),
    "error.instructionsUnsupported": ("此模型请求不支持 instructions。请在语音中设置声音描述。",
                                      "This request does not support instructions. Set a voice description in the voice instead."),

    # Why a voice or configuration cannot run now
    "problem.modelRemoved": ("模型已不在清单中", "The model is no longer in the catalog"),
    "problem.modelMissing": ("模型文件失效", "Model files are missing"),
    "problem.modelNotReady": ("模型未就绪", "The model is not ready"),
    "problem.backendUnsupported": ("模型不支持 {backend}", "The model does not support {backend}"),
    "problem.checking": ("正在检测运行环境", "Checking the runtime environment"),
    "problem.backendUnavailable": ("{backend} 不可用", "{backend} is unavailable"),
    "problem.backendUnsupportedHere": ("这台电脑不能运行 {backend}", "This computer cannot run {backend}"),
    "problem.deviceMissing": ("找不到设备", "Device not found"),
    "problem.deviceUnavailable": ("{backend} 无法使用 {device}", "{backend} cannot use {device}"),
    "problem.languageNeeds": ("{language}需要 {library}", "{language} requires {library}"),
    "problem.sampleMissing": ("参考音文件缺失", "The reference audio file is missing"),
    "problem.speakerMissing": ("内置音色文件缺失", "The built-in speaker file is missing"),

    # Samples and generations
    "error.sampleTooLarge": ("请选择小于 12 MiB 的 WAV。", "Choose a WAV file smaller than 12 MiB."),
    "error.wavFormat": ("请选择 8 至 96 kHz、16 位 PCM 的单声道或双声道 WAV。",
                        "Choose a 16-bit PCM WAV, mono or stereo, at 8 to 96 kHz."),
    "error.wavDuration": ("样本时长应为 0.25 至 120 秒。", "A sample must be 0.25 to 120 seconds long."),
    "error.wavIncomplete": ("WAV 文件不完整。", "The WAV file is incomplete."),
    "error.wavInvalid": ("请选择有效的 WAV 音频。", "Choose a valid WAV file."),
    "error.sampleMoved": ("样本文件已移走。", "The sample file has been moved."),
    "error.transcriptNeeded": ("语音「{name}」需要这份参考音的逐字稿，请保留逐字稿。",
                               "The voice “{name}” needs this reference audio’s transcript. Keep the transcript."),
    "error.sampleInUse": ("{voices}正在用这份样本作参考音。请先让这些语音改用其他样本。",
                          "{voices} use this sample as reference audio. Switch them to another sample first."),
    "error.generationGone": ("这条生成结果已清除。", "This generation has been cleared."),
    "error.textEmpty": ("请输入要朗读的文字。", "Enter the text to read."),
    "error.textSpanTooLong": ("有一段网址、数字或连续字符过长，请缩短后重试。",
                              "A URL, number or run of characters is too long. Shorten it and try again."),
    "error.noAudio": ("模型没有返回可用音频。", "The model returned no usable audio."),

    # Logs
    "error.logNotFound": ("没有这个日志。", "Log not found."),
    "error.logInUse": ("这个日志正在使用。", "This log is in use."),

    # Inference processes
    "error.workerStart": ("无法启动推理进程。请查看 {log}。", "Could not start the inference process. See {log}."),
    "error.workerHandshake": ("推理进程握手失败。", "The inference process handshake failed."),
    "error.workerInterrupted": ("推理进程中断。请检查设备、运行环境和工作进程日志。{detail}",
                                "The inference process stopped. Check the device, the runtime environment and the "
                                "worker log. {detail}"),
    "error.workerExited": ("推理进程已退出。", "The inference process exited."),
    "error.messageTooLarge": ("推理消息或音频超过允许大小。", "An inference message or its audio exceeds the size limit."),
    "error.replyTooLarge": ("推理进程返回的消息过大。", "The inference process returned an oversized message."),
    "error.workerNotLoaded": ("推理进程尚未加载模型。", "The inference process has not loaded a model."),
    "error.modelFilesMissing": ("模型文件缺失：{paths}", "Model files are missing: {paths}"),
    "error.runtimeLoad": ("运行环境缺失或无法加载。{detail}", "The runtime environment is missing or could not load. {detail}"),
    "error.qwenNeedsCuda": ("qwentts.cpp 只能使用 CUDA 显卡。", "qwentts.cpp can only use CUDA GPUs."),
    "error.torchNoCuda": ("PyTorch 无法使用所选 CUDA 设备。", "PyTorch cannot use the selected CUDA device."),
    "error.noPhonemes": ("该段文字没有可用的音素。", "This text has no usable phonemes."),
    "error.tooManyPhonemes": ("该段文字超过 Kokoro 的音素容量。", "This text exceeds Kokoro’s phoneme capacity."),
    "error.inferenceFailed": ("推理失败。请查看工作进程日志。", "Inference failed. See the worker log."),

    # Downloads
    "download.failed": ("下载失败：{detail}", "Download failed: {detail}"),
    "download.exitCode": ("退出码 {code}", "exit code {code}"),
    "download.invalid": ("下载的文件未通过校验：{problems}", "The downloaded files failed verification: {problems}"),
    "download.unfinished": ("下载结束后无法登记：{detail}", "The download ended but could not be recorded: {detail}"),

    # Runtime detection
    "probe.error": ("{source} 检测出错，详情见 detection.log", "{source} check failed. See detection.log for details"),
    "probe.hardware": ("硬件", "Hardware"),
    "probe.loadFailed": ("加载失败", "Failed to load"),
    "probe.failedLibraries": ("{libraries} 加载失败", "Failed to load {libraries}"),
    "probe.notInstalled": ("未安装 {name}", "{name} is not installed"),
    "probe.frameworkUnavailable": ("运行框架不可用", "The framework is unavailable"),
    "probe.missingLibraries": ("缺少 {libraries}", "Missing {libraries}"),
    "probe.pythonTooNew": ("需要 Python {needs}，当前是 {version}", "Requires Python {needs}; this is {version}"),
    "probe.incompatibleLibraries": ("{libraries} 版本不兼容", "Incompatible version: {libraries}"),
    "probe.noNvidia": ("没有检测到 NVIDIA 显卡", "No NVIDIA GPU detected"),
    "probe.noUsableCard": ("{framework} 没有可用的显卡", "{framework} has no usable graphics card"),
    "probe.ggmlWithoutCuda": ("这个 GGML 构建不支持 CUDA", "This GGML build does not support CUDA"),

    # File verification
    "verify.managed": ("指定的路径位于 Runner 管理的模型目录中。", "The selected path is inside Runner’s managed models directory."),
    "verify.invalid": ("{name} 文件结构无效或不完整", "{name} is malformed or incomplete"),
    "verify.noVoicesFolder": ("缺少 voices 目录", "The voices folder is missing"),
    "verify.noVoiceFiles": ("voices 目录中没有可用的音色文件", "The voices folder has no usable voice files"),
    "verify.missingFile": ("缺少 {path}", "{path} is missing"),
    "verify.unreadable": ("{name} 无法读取", "{name} cannot be read"),
    "verify.factMismatch": ("{name} 的{fact}是 {actual}，需要 {expected}", "{name} has {fact} {actual}; {expected} is required"),
    "verify.unknown": ("未知", "unknown"),
    "verify.notOfficial": ("{name} 与官方权重不一致", "{name} does not match the official weights"),
    "verify.problem": ("{role}：{reason}", "{role}: {reason}"),
    "verify.notInFolder": ("目录中没有找到 {path}", "{path} was not found in the folder"),

    # Settings
    "config.port": ("端口必须为 1 至 65535 之间的整数。", "Ports must be whole numbers from 1 to 65535."),
    "config.lanHost": ("请使用这台电脑在局域网中的 IPv4 地址。", "Use this computer’s IPv4 address on the local network."),
    "config.samePorts": ("管理端口和 API 端口需要使用不同的值。", "The admin port and the API port must differ."),

    # Command line
    "cli.alreadyRunning": ("TTS Faster Runner 已在运行。", "TTS Faster Runner is already running."),
    "cli.description": ("本地语音合成服务", "Local speech synthesis service"),
    "cli.serve": ("启动管理页面和 TTS API", "Start the admin page and the TTS API"),
    "cli.dataDir": ("数据目录", "Data directory"),
    "cli.port": ("管理端口", "Admin port"),
    "cli.apiPort": ("API 端口", "API port"),
    "cli.lanHost": ("管理页面和 API 同时监听的局域网 IPv4 地址", "Local network IPv4 address the admin page and the API also listen on"),
    "cli.open": ("启动后打开浏览器", "Open the browser after starting"),
    "cli.admin": ("管理页面 {url}", "Admin page {url}"),
    "cli.data": ("数据目录 {path}", "Data directory {path}"),
    "cli.api": ("API {url}", "API {url}"),
    "cli.failed": ("启动失败。{detail}", "Could not start. {detail}"),
}
MESSAGES = {language: {key: pair[index] for key, pair in PAIRS.items()} for index, language in enumerate(LANGUAGES)}


class Text:
    """A message by key. Parameters may be plain values or further Text, rendered in the same language."""
    __slots__ = ("key", "params")

    def __init__(self, key, **params):
        self.key, self.params = key, params

    def __eq__(self, other):
        return isinstance(other, Text) and (self.key, self.params) == (other.key, other.params)

    def __hash__(self):
        return hash(self.key)

    def __repr__(self):
        return f"Text({self.key!r}, {self.params!r})"

    def __str__(self):
        return render(self, default)


class Joined:
    """Several pieces shown as one, with the separator the language uses for lists or for clauses."""
    __slots__ = ("items", "separator")

    def __init__(self, items, separator="list"):
        self.items, self.separator = list(items), separator

    def __eq__(self, other):
        return isinstance(other, Joined) and (self.items, self.separator) == (other.items, other.separator)

    def __hash__(self):
        return hash(self.separator)

    def __str__(self):
        return render(self, default)


def quoted(text):
    return Text("quote", text=text)


def render(value, language):
    """Words for a message, or the same structure with every message inside it rendered."""
    if isinstance(value, Text):
        entry = MESSAGES[language].get(value.key, value.key)
        params = {name: render(item, language) for name, item in value.params.items()}
        return re.sub(r"\{(\w+)\}", lambda match: str(params.get(match.group(1), "")), entry)
    if isinstance(value, Joined):
        return SEPARATORS[value.separator][LANGUAGES.index(language)].join(render(item, language) for item in value.items)
    if isinstance(value, dict):
        return {key: render(item, language) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [render(item, language) for item in value]
    return value


def dump(value):
    """A message as plain JSON, for passing it between processes."""
    if isinstance(value, Text):
        return {"text": value.key, "params": {name: dump(item) for name, item in value.params.items()}}
    if isinstance(value, Joined):
        return {"join": [dump(item) for item in value.items], "separator": value.separator}
    return value


def load(value):
    if isinstance(value, dict) and "text" in value:
        return Text(value["text"], **{name: load(item) for name, item in value.get("params", {}).items()})
    if isinstance(value, dict) and "join" in value:
        return Joined([load(item) for item in value["join"]], value.get("separator", "list"))
    return value


def describe(exc):
    """What an exception says, as a message when it carries one."""
    value = exc.args[0] if exc.args else ""
    return value if isinstance(value, (Text, Joined)) else str(exc) or type(exc).__name__


def negotiate(header, fallback):
    """The language an Accept-Language header prefers, among the interface languages."""
    choices = []
    for index, part in enumerate((header or "").split(",")):
        tag, _, rest = part.strip().partition(";")
        quality = 1.0
        if rest.strip().startswith("q="):
            try:
                quality = float(rest.strip()[2:])
            except ValueError:
                continue
        language = tag.strip().lower().split("-")[0]
        if language in LANGUAGES and quality > 0:
            choices.append((-quality, index, language))
    return min(choices)[2] if choices else fallback


def system_language():
    """The language of this computer's interface, for the command line and for requests that state none."""
    if os.name == "nt":
        try:
            import ctypes
            return "zh" if ctypes.windll.kernel32.GetUserDefaultUILanguage() & 0x3FF == 0x04 else "en"
        except (AttributeError, OSError):
            pass
    for name in ("LC_ALL", "LC_MESSAGES", "LANG"):
        if os.environ.get(name):
            return "zh" if os.environ[name].lower().startswith("zh") else "en"
    return "en"


default = system_language()
