from dataclasses import asdict, dataclass
from pathlib import Path
import re

QWEN_LANGUAGES = {
    "zh": "Chinese", "en": "English", "ja": "Japanese", "ko": "Korean",
    "de": "German", "fr": "French", "ru": "Russian", "pt": "Portuguese",
    "es": "Spanish", "it": "Italian",
}
LANGUAGE_LABELS = {
    "zh": "普通话", "en": "英语", "en-US": "美式英语", "en-GB": "英式英语",
    "ja": "日语", "ko": "韩语", "de": "德语", "fr": "法语",
    "ru": "俄语", "pt": "葡萄牙语", "es": "西班牙语", "it": "意大利语",
}
QWEN_SPEAKERS = (
    "vivian", "serena", "uncle_fu", "dylan", "eric", "ryan", "aiden", "ono_anna", "sohee",
)
KOKORO_LANGUAGES = {"af": "en-US", "am": "en-US", "bf": "en-GB", "bm": "en-GB", "zf": "zh", "zm": "zh"}
QWEN_REPO = "Serveurperso/Qwen3-TTS-GGUF"
QWEN_REV = "b7ee2e8c7459c3bea99da23e3d178125a7d1713c"
QWEN_CODEC = "qwen-tokenizer-12hz-Q8_0.gguf"


@dataclass(frozen=True)
class Model:
    id: str
    name: str
    adapter: str
    recipe_kind: str
    languages: tuple[str, ...]
    repo: str
    revision: str
    weight: str
    default_device: str
    instructions: bool = False
    speakers: tuple[str, ...] = ()
    quantization: str | None = None

    @property
    def files(self):
        return (self.weight, QWEN_CODEC) if self.adapter == "qwen-cuda" else (self.weight, "config.json")

    def to_view(self):
        return asdict(self) | {"files": list(self.files)}


def qwen(size, variant, kind, *, instructions=False):
    suffix = variant.lower()
    model_id = f"qwen3-tts-12hz-{size.lower()}-{suffix}"
    return Model(
        model_id, f"Qwen3-TTS {size} {variant}", "qwen-cuda", kind,
        tuple(QWEN_LANGUAGES), QWEN_REPO, QWEN_REV,
        f"qwen-talker-{size.lower()}-{suffix}-Q8_0.gguf", "cuda:0",
        instructions, QWEN_SPEAKERS if kind == "qwen-preset" else (), "Q8_0",
    )


MODELS = {
    model.id: model for model in (
        qwen("0.6B", "Base", "qwen-clone"),
        qwen("1.7B", "Base", "qwen-clone"),
        qwen("0.6B", "CustomVoice", "qwen-preset"),
        qwen("1.7B", "CustomVoice", "qwen-preset", instructions=True),
        qwen("1.7B", "VoiceDesign", "qwen-design", instructions=True),
        Model("kokoro-v1.0", "Kokoro v1.0", "kokoro", "kokoro-preset", ("zh", "en-US", "en-GB"),
              "hexgrad/Kokoro-82M", "f3ff3571791e39611d31c381e3a41a3af07b4987", "kokoro-v1_0.pth", "cpu"),
        Model("kokoro-v1.1-zh", "Kokoro v1.1-zh", "kokoro", "kokoro-preset", ("zh", "en-US", "en-GB"),
              "hexgrad/Kokoro-82M-v1.1-zh", "01e7505bd6a7a2ac4975463114c3a7650a9f7218", "kokoro-v1_1-zh.pth", "cpu"),
    )
}
CUDA_DEVICE = re.compile(r"cuda:(?:0|[1-9][0-9]?)\Z")
SPEAKER_NAME = re.compile(r"[a-z0-9_]+\Z")


def validate_device(model, device):
    if CUDA_DEVICE.fullmatch(device) or (model.adapter == "kokoro" and device == "cpu"):
        return
    raise ValueError("请选择该模型支持的设备。CUDA 设备格式为 cuda:0。")


def speakers_at(model: Model, directory: Path, language=None):
    if model.adapter != "kokoro":
        return model.speakers
    voices = []
    for path in sorted((directory / "voices").glob("*.pt")):
        code = KOKORO_LANGUAGES.get(path.stem[:2])
        if code and (language is None or code == language) and path.is_file() and path.stat().st_size:
            voices.append(path.stem)
    return tuple(voices)


def validate_assets(model, directory):
    missing = [file for file in model.files if not (directory / file).is_file() or not (directory / file).stat().st_size]
    if model.adapter == "kokoro" and not speakers_at(model, directory):
        missing.append("voices/*.pt")
    if missing:
        raise ValueError("模型文件缺失：" + "、".join(missing))
    if model.adapter == "qwen-cuda":
        for file in model.files:
            with (directory / file).open("rb") as stream:
                if stream.read(4) != b"GGUF":
                    raise ValueError(f"{file} 不是可读取的 GGUF 文件。")
