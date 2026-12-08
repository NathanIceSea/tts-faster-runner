"""Predefined models: each one is a fixed set of weight files with its own parameters."""
from dataclasses import dataclass
from pathlib import Path
import re

from .messages import Text

QWEN_REPO = "Serveurperso/Qwen3-TTS-GGUF"
QWEN_REVISION = "b7ee2e8c7459c3bea99da23e3d178125a7d1713c"
# Language values are the model's own; their names are translated by key, so Qwen3-TTS "Chinese" (汉语) and
# Kokoro "z" (普通话) stay different values.
QWEN_LANGUAGES = ("Chinese", "English", "Japanese", "Korean", "German", "French", "Russian", "Portuguese",
                  "Spanish", "Italian")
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
KOKORO_LANGUAGES = ("z", "a", "b")
# Default preview text for each language value, so a voice can be heard before anything is typed.
CHINESE_SAMPLE = "清晨六点，山谷里响起了钟声。雾气慢慢散开，远处的村庄露出了屋顶。"
ENGLISH_SAMPLE = "At six in the morning, a bell rang across the valley, and the mist slowly lifted from the village."
SAMPLE_TEXTS = {
    "Chinese": CHINESE_SAMPLE, "z": CHINESE_SAMPLE, "English": ENGLISH_SAMPLE, "a": ENGLISH_SAMPLE, "b": ENGLISH_SAMPLE,
    "Japanese": "朝六時、谷に鐘の音が響き、霧がゆっくりと晴れて、遠くの村の屋根が見えてきた。",
    "Korean": "아침 여섯 시, 골짜기에 종소리가 울려 퍼지고 안개가 천천히 걷히며 먼 마을의 지붕이 드러났다.",
    "German": "Um sechs Uhr morgens hallte eine Glocke durch das Tal, und der Nebel gab langsam die Dächer des Dorfes frei.",
    "French": "À six heures du matin, une cloche résonna dans la vallée, et la brume découvrit lentement les toits du village.",
    "Russian": "В шесть утра над долиной разнёсся звон колокола, и туман медленно открыл крыши далёкой деревни.",
    "Portuguese": "Às seis da manhã, um sino ecoou pelo vale, e a névoa revelou aos poucos os telhados da aldeia.",
    "Spanish": "A las seis de la mañana, una campana resonó en el valle y la niebla dejó ver poco a poco los tejados del pueblo.",
    "Italian": "Alle sei del mattino una campana risuonò nella valle, e la nebbia scoprì lentamente i tetti del villaggio.",
}
# Kokoro voice files start with a language letter and a gender letter.
KOKORO_VOICE_LANGUAGE = {"af": "a", "am": "a", "bf": "b", "bm": "b", "zf": "z", "zm": "z"}
KOKORO_VOICE_PATTERN = "voices/[abz][fm]_*.pt"
CUDA_DEVICE = re.compile(r"cuda:(?:0|[1-9][0-9]?)\Z")
SPEAKER_NAME = re.compile(r"[a-z0-9_]+\Z")


@dataclass(frozen=True)
class Framework:
    """General compute layer an inference backend runs on. It decides which kinds of device are usable."""
    id: str
    label: str
    devices: tuple[str, ...]


@dataclass(frozen=True)
class Library:
    """Something a backend imports besides its framework. Empty languages means the backend needs it."""
    id: str
    label: str | Text
    modules: tuple[str, ...]
    install: str
    languages: tuple[str, ...] = ()


@dataclass(frozen=True)
class Backend:
    """The code that turns one weight format and its voice parameters into audio."""
    id: str
    label: str
    framework: str
    package: str
    module: str
    install: str
    libraries: tuple[Library, ...]
    # Compute capabilities of the graphics cards the installed build runs on; None leaves it to the framework,
    # which reports the cards its own build supports.
    capabilities: tuple[str, ...] | None = None
    # What the machine needs for this backend; a machine without it is not offered the backend at all.
    requires: Text | None = None


FRAMEWORKS = {
    "ggml": Framework("ggml", "GGML", ("cuda",)),
    "pytorch": Framework("pytorch", "PyTorch", ("cpu", "cuda")),
}
NUMPY = Library("numpy", "NumPy", ("numpy",), "pip install numpy")
SCIPY = Library("scipy", "SciPy", ("scipy",), "pip install scipy")
MISAKI = Library("misaki", "misaki", ("misaki",), 'pip install "misaki==0.9.4"')
MISAKI_ZH = Library("misaki-zh", Text("library.misaki-zh"), ("jieba", "pypinyin", "cn2an"), 'pip install "misaki[zh]==0.9.4"', ("z",))
MISAKI_EN = Library("misaki-en", Text("library.misaki-en"), ("spacy", "num2words"), 'pip install "misaki[en]==0.9.4"', ("a", "b"))
SPACY_EN = Library("en-core-web-sm", Text("library.en-core-web-sm"), ("en_core_web_sm",), "spacy download en_core_web_sm", ("a", "b"))
BACKENDS = {
    # The prebuilt wheel carries machine code for Turing (compute capability 7.5) only, the cards it was tuned
    # and tested on. Newer cards would have to compile its kernels from PTX at first use, untested and slow.
    "qwentts": Backend("qwentts", "qwentts.cpp", "ggml", "realtimetts-qwen-native", "qwentts_cpp",
                       'pip install "realtimetts-qwen-native[cuda12]==0.2.3"', (NUMPY, SCIPY),
                       capabilities=("7.5",), requires=Text("backend.qwentts.requires")),
    "kokoro": Backend("kokoro", "kokoro", "pytorch", "kokoro", "kokoro", 'pip install "kokoro==0.9.4"',
                      (MISAKI, MISAKI_ZH, MISAKI_EN, SPACY_EN, NUMPY, SCIPY)),
}
# PyTorch's CUDA builds, newest first, each with the CUDA version the graphics driver must support. The newest
# one the installed driver supports is offered. Each covers Turing (RTX 20) through Blackwell (RTX 50).
TORCH_CUDA_BUILDS = (("13.4", "cu134"), ("13.2", "cu132"), ("13.0", "cu130"), ("12.8", "cu128"), ("12.6", "cu126"))
TORCH_INDEX = "https://download.pytorch.org/whl/"


def valid_device(backend, device):
    kinds = FRAMEWORKS[BACKENDS[backend].framework].devices
    return (device == "cpu" and "cpu" in kinds) or ("cuda" in kinds and bool(CUDA_DEVICE.fullmatch(device or "")))


def usable_gpus(backend, gpus):
    """The detected graphics cards a backend's build can run on, before its framework has been checked."""
    spec = BACKENDS[backend]
    if "cuda" not in FRAMEWORKS[spec.framework].devices:
        return []
    return [gpu for gpu in gpus if spec.capabilities is None or gpu.get("capability") in spec.capabilities]


def supported(backend, gpus):
    """Whether this machine can run a backend at all: on the CPU, or on one of its graphics cards."""
    return "cpu" in FRAMEWORKS[BACKENDS[backend].framework].devices or bool(usable_gpus(backend, gpus))


def _version(text):
    return tuple(int(part) for part in re.findall(r"\d+", text or "")[:2])


def torch_cuda_build(driver_cuda):
    """The PyTorch CUDA build for a driver that supports this CUDA version, or None for a driver too old."""
    return next((build for needs, build in TORCH_CUDA_BUILDS if _version(driver_cuda) >= _version(needs)), None)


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
    required: bool = False
    options: tuple[tuple[str, Text], ...] = ()
    help: Text | None = None
    placeholder: Text | None = None

    @property
    def label(self):
        return Text("param." + self.key)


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
        language = self.param("language")
        samples = {value: SAMPLE_TEXTS[value] for value, _ in (language.options if language else ()) if value in SAMPLE_TEXTS}
        return {
            "sample_texts": samples,
            "id": self.id, "name": self.name, "family": self.family.id, "family_name": self.family.name,
            "variant": self.variant, "format": self.format, "quantization": self.quantization,
            "size": self.size, "backends": list(self.backends),
            "files": [{"role": spec.role, "label": Text("fileRole." + spec.role), "path": spec.path, "size": spec.size}
                      for spec in self.files],
            "params": [{"key": p.key, "kind": p.kind, "label": p.label, "required": p.required,
                        "options": [{"value": value, "label": label} for value, label in p.options],
                        "help": p.help or "", "placeholder": p.placeholder or ""} for p in self.params],
        }


def language(values):
    return Param("language", "choice", True, tuple((value, Text("language." + value)) for value in values))


SPEAKER = Param("speaker", "speaker", True)
REFERENCE = Param("sample_id", "sample", True)
SPEAKER_ONLY = Param("speaker_only", "flag", help=Text("param.speaker_only.help"))
DESIGN = Param("instructions", "text", True, placeholder=Text("param.instructions.design.placeholder"))
STYLE = Param("instructions", "text", False, help=Text("param.instructions.style.help"),
              placeholder=Text("param.instructions.style.placeholder"))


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
                 files, ("kokoro",), (language(KOKORO_LANGUAGES), SPEAKER), "kokoro", 155)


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
