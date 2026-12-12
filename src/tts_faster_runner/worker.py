"""Run model code in a subprocess with a separate diagnostic log."""
from functools import lru_cache
import importlib.util
from pathlib import Path
import os
import socket
import sys
import traceback
from types import SimpleNamespace

from . import ipc
from .database import RunnerError
from .messages import Joined, Text, describe, dump


class Qwen:
    def __init__(self, model, paths, device):
        if not device.startswith("cuda:"):
            raise RunnerError(Text("error.qwenNeedsCuda"), "runtime_unavailable", 503)
        os.environ["GGML_BACKEND"] = "CUDA" + device.split(":", 1)[1]
        from qwentts_cpp import QwenTTS
        self.runtime = QwenTTS(paths["talker"], paths["codec"], clamp_fp16=True)

    @lru_cache(maxsize=16)
    def reference(self, path, stamp):
        from .audio import read_wav, resample
        audio, rate = read_wav(Path(path).read_bytes())
        return self.runtime.extract_voice_ref(resample(audio, rate))

    def render(self, text, params, sample, seed):
        options = {"lang": params["language"], "seed": seed}
        if params.get("instructions"):
            options["instruct"] = params["instructions"]
        if params.get("speaker"):
            options["speaker"] = params["speaker"]
        if sample:
            path = Path(sample["path"])
            ref = self.reference(str(path), path.stat().st_mtime_ns)
            options["ref_spk_emb"] = ref.ref_spk_emb
            if not params.get("speaker_only"):
                options.update(ref_codes=ref.ref_codes, ref_text=sample["transcript"])
        return self.runtime.synthesize(text=text, **options)


class QwenTorch:
    """Qwen3-TTS from the official weights on PyTorch, with the CUDA graphs of faster-qwen3-tts."""
    def __init__(self, model, paths, device):
        import torch
        if not device.startswith("cuda:") or not torch.cuda.is_available():
            raise RunnerError(Text("error.torchNoCuda"), "runtime_unavailable", 503)
        # Everything is read from the model's own folder; nothing is fetched.
        os.environ["HF_HUB_OFFLINE"] = "1"
        from faster_qwen3_tts import FasterQwen3TTS
        self.torch = torch
        torch.cuda.set_device(device)
        self.runtime = FasterQwen3TTS.from_pretrained(str(Path(paths["weights"]).parent), device=device,
                                                      dtype=torch.bfloat16, attn_implementation="sdpa")
        # Capture the CUDA graphs now. Capturing draws random numbers, which would otherwise happen inside the first
        # generation and make it differ from later ones with the same seed.
        self.runtime.warmup()

    def render(self, text, params, sample, seed):
        self.torch.manual_seed(seed)
        language = params["language"]
        if sample:
            only = bool(params.get("speaker_only"))
            audio, rate = self.runtime.generate_voice_clone(text, language, ref_audio=sample["path"], xvec_only=only,
                                                            ref_text="" if only else sample["transcript"])
        elif params.get("speaker"):
            audio, rate = self.runtime.generate_custom_voice(text, params["speaker"], language,
                                                             instruct=params.get("instructions") or None)
        else:
            audio, rate = self.runtime.generate_voice_design(text, params["instructions"], language)
        return audio[0], rate


class Kokoro:
    def __init__(self, model, paths, device):
        import torch
        from kokoro import KModel
        if device.startswith("cuda:") and not torch.cuda.is_available():
            raise RunnerError(Text("error.torchNoCuda"), "runtime_unavailable", 503)
        self.spec, self.voices = model, Path(paths["voices"])
        self.model = KModel(repo_id=model.repo, config=paths["config"], model=paths["weights"]).to(device).eval()
        self.pipelines = {}
        self.english = None

    def pipeline(self, language):
        from kokoro import KPipeline
        if language not in self.pipelines:
            options = {}
            if language == "z" and self.spec.family.id == "kokoro-v1.1-zh":
                options["en_callable"] = self.english_phonemes
            self.pipelines[language] = KPipeline(lang_code=language, repo_id=self.spec.repo, model=self.model, **options)
        return self.pipelines[language]

    def english_phonemes(self, text):
        """English inside Mandarin text (v1.1-zh). misaki's English G2P needs the spaCy English model, which misaki
        would download on its own when missing; the service never installs anything, so without the model the
        English is read with espeak, and without espeak it is left out."""
        if self.english is None:
            self.english = self.english_reader()
        return self.english(text)

    def english_reader(self):
        if importlib.util.find_spec("en_core_web_sm") is not None:
            try:
                from spacy.util import is_package
                if is_package("en_core_web_sm"):
                    pipeline = self.pipeline("a")
                    return lambda text: token_phonemes(*pipeline.g2p(text))
            except Exception:
                # Broken optional English resources must not block a Mandarin voice.
                traceback.print_exc()
        try:
            from misaki.espeak import EspeakFallback
            espeak = EspeakFallback(british=False)
        except Exception:
            return lambda text: ""
        return lambda text: espeak(SimpleNamespace(text=text))[0] or ""

    def render(self, text, params, sample, seed):
        import numpy as np
        import torch
        from kokoro import KPipeline
        from .text import plan_text

        # Kokoro's vocoder adds random noise: without the seed the same request sounds, and lasts, a little differently.
        torch.manual_seed(seed)
        language = params["language"]
        pipeline = self.pipeline(language)
        pack = pipeline.load_single_voice(str(self.voices / f"{params['speaker']}.pt")).to(self.model.device)

        def render_segment(segment):
            phonemes, tokens = pipeline.g2p(segment)
            if language != "z":
                phonemes = token_phonemes(phonemes, tokens)
            if not phonemes:
                raise RunnerError(Text("error.noPhonemes"), "generation_failed", 502)
            if len(phonemes) <= min(510, self.model.context_length - 2):
                with torch.inference_mode():
                    result = KPipeline.infer(self.model, phonemes, pack, 1.0)
                return result.audio.detach().cpu().numpy()
            if len(segment) < 2:
                raise RunnerError(Text("error.tooManyPhonemes"), "generation_failed", 502)
            return np.concatenate([render_segment(part) for part in plan_text(segment, max(1, len(segment) // 2))])

        audio = render_segment(text)
        active = np.flatnonzero(np.abs(audio) > 0.005)
        if active.size:
            start = max(0, active[0] - 600)
            stop = min(len(audio), active[-1] + 1200)
            audio = audio[start:stop]
        return audio, 24000


def token_phonemes(phonemes, tokens):
    """Phonemes from misaki's English tokens. Words neither the lexicon nor a fallback could read carry no
    phonemes; they are left out, as Kokoro's own English pipeline does."""
    if not tokens:
        return phonemes
    return "".join(token.phonemes + (" " if token.whitespace else "") for token in tokens if token.phonemes).strip()


ENGINES = {"qwen": Qwen, "qwen-torch": QwenTorch, "kokoro": Kokoro}


def run_worker(port):
    with socket.create_connection(("127.0.0.1", port), timeout=10) as channel:
        channel.settimeout(None)
        ipc.send(channel, {"token": os.environ.pop("TTS_RUNNER_WORKER_TOKEN")})
        engine = None
        while True:
            try:
                message, _ = ipc.receive(channel)
            except (EOFError, ConnectionError):
                return
            try:
                if message["op"] == "load":
                    from .catalog import MODELS
                    runtime = message["runtime"]
                    model = MODELS[runtime["model_id"]]
                    missing = [path for path in runtime["paths"].values() if not Path(path).exists()]
                    if missing:
                        raise RunnerError(Text("error.modelFilesMissing", paths=Joined(missing)),
                                          "runtime_unavailable", 503)
                    try:
                        engine = ENGINES[model.engine](model, runtime["paths"], runtime["device"])
                    except (ModuleNotFoundError, OSError) as exc:
                        raise RunnerError(Text("error.runtimeLoad", detail=describe(exc)),
                                          "runtime_unavailable", 503) from exc
                    ipc.send(channel, {"ready": True})
                    continue
                if message["op"] != "speech" or engine is None:
                    raise RunnerError(Text("error.workerNotLoaded"), "runtime_unavailable", 503)
                import numpy as np
                from .audio import RATE, resample
                request = message["request"]
                parts = []
                for index, segment in enumerate(request["segments"]):
                    audio, rate = engine.render(segment, request["params"], request["sample"],
                                                (request["seed"] + index) % (2**31 - 1))
                    chunk = resample(audio, rate)
                    if not chunk.size or not np.isfinite(chunk).all():
                        raise RunnerError(Text("error.noAudio"), "generation_failed", 502)
                    if parts:
                        parts.append(np.zeros(RATE // 10, dtype=np.float32))
                    parts.append(chunk)
                ipc.send(channel, {"sample_rate": RATE}, np.concatenate(parts).astype("<f4").tobytes())
            except RunnerError as exc:
                traceback.print_exc()
                ipc.send(channel, {"error": dump(exc.message), "code": exc.code, "status": exc.status})
            except Exception:
                traceback.print_exc()
                ipc.send(channel, {"error": dump(Text("error.inferenceFailed")), "code": "generation_failed",
                                   "status": 502})


if __name__ == "__main__":
    run_worker(int(sys.argv[1]))
