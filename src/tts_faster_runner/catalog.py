"""Predefined models: each one is a fixed set of weight files with its own parameters."""
from dataclasses import dataclass
from pathlib import Path
import re

QWEN_REPO = "Serveurperso/Qwen3-TTS-GGUF"
QWEN_REVISION = "b7ee2e8c7459c3bea99da23e3d178125a7d1713c"
QWEN_LANGUAGES = (
    ("Chinese", "汉语"), ("English", "英语"), ("Japanese", "日语"), ("Korean", "韩语"),
    ("German", "德语"), ("French", "法语"), ("Russian", "俄语"), ("Portuguese", "葡萄牙语"),
    ("Spanish", "西班牙语"), ("Italian", "意大利语"),
)
QWEN_SPEAKERS = (
    ("vivian", "Vivian"), ("serena", "Serena"), ("uncle_fu", "Uncle Fu"), ("dylan", "Dylan"),
    ("eric", "Eric"), ("ryan", "Ryan"), ("aiden", "Aiden"), ("ono_anna", "Ono Anna"), ("sohee", "Sohee"),
)
QWEN_FILE_SIZES = {
    "qwen-talker-0.6b-base-Q8_0.gguf": 992615488, "qwen-talker-0.6b-base-Q4_K_M.gguf": 628905056,
    "qwen-talker-1.7b-base-Q8_0.gguf": 2079448256, "qwen-talker-1.7b-base-Q4_K_M.gguf": 1219245248,
    "qwen-talker-0.6b-customvoice-Q8_0.gguf": 968588544, "qwen-talker-0.6b-customvoice-Q4_K_M.gguf": 604878080,
    "qwen-talker-1.7b-customvoice-Q8_0.gguf": 2042834304, "qwen-talker-1.7b-customvoice-Q4_K_M.gguf": 1182631296,
    "qwen-talker-1.7b-voicedesign-Q8_0.gguf": 2042833824, "qwen-talker-1.7b-voicedesign-Q4_K_M.gguf": 1182630816,
    "qwen-tokenizer-12hz-Q8_0.gguf": 291150624, "qwen-tokenizer-12hz-Q4_K_M.gguf": 254974752,
}
KOKORO_LANGUAGES = (("z", "普通话"), ("a", "美式英语"), ("b", "英式英语"))
# Kokoro voice files start with a language letter and a gender letter.
KOKORO_VOICE_LANGUAGE = {"af": "a", "am": "a", "bf": "b", "bm": "b", "zf": "z", "zm": "z"}
KOKORO_VOICE_PATTERN = "voices/[abz][fm]_*.pt"
CUDA_DEVICE = re.compile(r"cuda:(?:0|[1-9][0-9]?)\Z")
SPEAKER_NAME = re.compile(r"[a-z0-9_]+\Z")


@dataclass(frozen=True)
class Backend:
    id: str
    label: str
    devices: tuple[str, ...]


BACKENDS = {
    "qwentts": Backend("qwentts", "qwentts.cpp", ("cuda",)),
    "pytorch": Backend("pytorch", "PyTorch", ("cpu", "cuda")),
}


def valid_device(backend, device):
    kinds = BACKENDS[backend].devices
    return (device == "cpu" and "cpu" in kinds) or ("cuda" in kinds and bool(CUDA_DEVICE.fullmatch(device or "")))


@dataclass(frozen=True)
class FileSpec:
    role: str
    path: str
    size: int
    # Facts the verifier reads from the file itself, as (key, expected value) pairs.
    expect: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class Param:
    key: str
    kind: str
    label: str
    required: bool = False
    options: tuple[tuple[str, str], ...] = ()
    help: str = ""
    placeholder: str = ""


@dataclass(frozen=True)
class Family:
    id: str
    name: str


@dataclass(frozen=True)
class Model:
    id: str
    family: Family
    variant: str
    format: str
    quantization: str
    repo: str
    revision: str
    files: tuple[FileSpec, ...]
    backends: tuple[str, ...]
    params: tuple[Param, ...]
    engine: str
    segment_limit: int

    @property
    def name(self):
        return f"{self.family.name} · {self.variant}"

    @property
    def size(self):
        return sum(spec.size for spec in self.files)

    def param(self, key):
        return next((param for param in self.params if param.key == key), None)

    def download_patterns(self):
        return [KOKORO_VOICE_PATTERN if spec.role == "voices" else spec.path for spec in self.files]

    def speakers(self, paths):
        """Built-in voices the given files provide."""
        if not self.param("speaker"):
            return []
        if self.engine != "kokoro":
            return [{"value": value, "label": label} for value, label in QWEN_SPEAKERS]
        if not paths:
            return []
        result = []
        for path in sorted(Path(paths["voices"]).glob("*.pt")):
            language = KOKORO_VOICE_LANGUAGE.get(path.stem[:2])
            if language and SPEAKER_NAME.fullmatch(path.stem) and path.stat().st_size:
                result.append({"value": path.stem, "label": path.stem, "language": language})
        return result

    def view(self):
        return {
            "id": self.id, "name": self.name, "family": self.family.id, "family_name": self.family.name,
            "variant": self.variant, "format": self.format, "quantization": self.quantization,
            "size": self.size, "backends": list(self.backends),
            "files": [{"role": spec.role, "path": spec.path, "size": spec.size} for spec in self.files],
            "params": [{"key": p.key, "kind": p.kind, "label": p.label, "required": p.required,
                        "options": [{"value": value, "label": label} for value, label in p.options],
                        "help": p.help, "placeholder": p.placeholder} for p in self.params],
        }


def language(options):
    return Param("language", "choice", "语言", True, options)


SPEAKER = Param("speaker", "speaker", "内置音色", True)
REFERENCE = Param("sample_id", "sample", "参考音", True)
SPEAKER_ONLY = Param("speaker_only", "flag", "仅使用音色",
                     help="只提取参考音的音色，不结合逐字稿模仿发音和节奏。")
DESIGN = Param("instructions", "text", "声音描述", True,
               placeholder="例如：温和沉稳的中年男声，语速适中，略带磁性。")
STYLE = Param("instructions", "text", "声音描述", False, help="可选，用来调整内置音色的语气和风格。",
              placeholder="例如：用轻快、带笑意的语气说话。")


def qwen_models(size, kind):
    title = {"base": "Base", "customvoice": "CustomVoice", "voicedesign": "VoiceDesign"}[kind]
    family = Family(f"qwen3-tts-12hz-{size.lower()}-{kind}", f"Qwen3-TTS {size} {title}")
    params = (language(QWEN_LANGUAGES),) + {
        "base": (REFERENCE, SPEAKER_ONLY),
        "customvoice": (SPEAKER, STYLE) if size == "1.7B" else (SPEAKER,),
        "voicedesign": (DESIGN,),
    }[kind]
    for quant in ("Q8_0", "Q4_K_M"):
        talker = f"qwen-talker-{size.lower()}-{kind}-{quant}.gguf"
        codec = f"qwen-tokenizer-12hz-{quant}.gguf"
        files = (
            FileSpec("talker", talker, QWEN_FILE_SIZES[talker], (
                ("general.architecture", "qwen3-tts"), ("qwen3-tts.model_size", {"0.6B": "0b6", "1.7B": "1b7"}[size]),
                ("qwen3-tts.model_type", kind), ("qwen3-tts.tokenizer_type", "qwen3_tts_tokenizer_12hz"),
                ("general.file_type", quant),
            )),
            FileSpec("codec", codec, QWEN_FILE_SIZES[codec], (
                ("general.architecture", "qwen3-tts-tokenizer"), ("general.name", "Qwen3-TTS-Tokenizer-12Hz"),
                ("general.file_type", quant),
            )),
        )
        yield Model(f"{family.id}-gguf-{quant.lower()}", family, f"GGUF {quant}", "gguf", quant,
                    QWEN_REPO, QWEN_REVISION, files, ("qwentts",), params, "qwen", 270)


def kokoro_model(version, repo, revision, weight, size, sha256, config_size, voices_size):
    family = Family(f"kokoro-{version}", f"Kokoro {version}")
    files = (
        FileSpec("weights", weight, size, (("sha256", sha256),)),
        FileSpec("config", "config.json", config_size),
        FileSpec("voices", "voices", voices_size),
    )
    return Model(f"kokoro-{version}-pytorch-fp32", family, "PyTorch FP32", "pytorch", "FP32", repo, revision,
                 files, ("pytorch",), (language(KOKORO_LANGUAGES), SPEAKER), "kokoro", 155)


MODELS = {model.id: model for model in (
    *qwen_models("0.6B", "base"),
    *qwen_models("1.7B", "base"),
    *qwen_models("0.6B", "customvoice"),
    *qwen_models("1.7B", "customvoice"),
    *qwen_models("1.7B", "voicedesign"),
    kokoro_model("v1.0", "hexgrad/Kokoro-82M", "f3ff3571791e39611d31c381e3a41a3af07b4987", "kokoro-v1_0.pth",
                 327212226, "496dba118d1a58f5f3db2efc88dbdc216e0483fc89fe6e47ee1f2c53f18ad1e4", 2351, 18843291),
    kokoro_model("v1.1-zh", "hexgrad/Kokoro-82M-v1.1-zh", "01e7505bd6a7a2ac4975463114c3a7650a9f7218",
                 "kokoro-v1_1-zh.pth", 327247856,
                 "b1d8410fa44dfb5c15471fd6c4225ea6b4e9ac7fa03c98e8bea47a9928476e2b", 3228, 53903301),
)}
