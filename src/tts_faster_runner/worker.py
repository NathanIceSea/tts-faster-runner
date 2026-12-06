"""Run model code in a subprocess with a separate diagnostic log."""
from functools import lru_cache
from pathlib import Path
import os
import socket
import sys
import traceback

from . import ipc
from .database import RunnerError


class Qwen:
    def __init__(self, model, directory, device):
        from .catalog import QWEN_CODEC
        os.environ["GGML_BACKEND"] = "CUDA" + device.split(":", 1)[1]
        from qwentts_cpp import QwenTTS
        self.runtime = QwenTTS(directory / model.weight, directory / QWEN_CODEC, clamp_fp16=True)

    @lru_cache(maxsize=16)
    def reference(self, path, stamp):
        from .audio import read_wav, resample
        audio, rate = read_wav(Path(path).read_bytes())
        return self.runtime.extract_voice_ref(resample(audio, rate))

    def render(self, text, recipe, sample, seed):
        from .catalog import QWEN_LANGUAGES
        options = {"lang": QWEN_LANGUAGES[recipe["language"]], "seed": seed}
        if recipe["instructions"]:
            options["instruct"] = recipe["instructions"]
        if recipe["speaker"]:
            options["speaker"] = recipe["speaker"]
        if sample:
            path = Path(sample["path"])
            ref = self.reference(str(path), path.stat().st_mtime_ns)
            options["ref_spk_emb"] = ref.ref_spk_emb
            if not recipe["speaker_only"]:
                options.update(ref_codes=ref.ref_codes, ref_text=sample["transcript"])
        return self.runtime.synthesize(text=text, **options)


class Kokoro:
    def __init__(self, spec, directory, device):
        import torch
        from kokoro import KModel
        if device.startswith("cuda:") and not torch.cuda.is_available():
            raise RunnerError("PyTorch 无法使用所选 CUDA 设备。", "runtime_unavailable", 503)
        self.spec, self.directory = spec, directory
        self.model = KModel(repo_id=spec.repo, config=str(directory / "config.json"),
                            model=str(directory / spec.weight)).to(device).eval()
        self.pipelines = {}

    def pipeline(self, language):
        from kokoro import KPipeline
        if language not in self.pipelines:
            options = {}
            if language == "zh" and self.spec.id == "kokoro-v1.1-zh":
                options["en_callable"] = self.english_phonemes
            lang_code = {"zh": "z", "en-US": "a", "en-GB": "b"}[language]
            self.pipelines[language] = KPipeline(
                lang_code=lang_code, repo_id=self.spec.repo, model=self.model, **options
            )
        return self.pipelines[language]

    def english_phonemes(self, text):
        pipeline = self.pipeline("en-US")
        phonemes, tokens = pipeline.g2p(text)
        return pipeline.tokens_to_ps(tokens) if tokens else phonemes

    def render(self, text, recipe, sample, seed):
        import numpy as np
        import torch
        from kokoro import KPipeline
        from .text import plan_text

        language = recipe["language"]
        pipeline = self.pipeline(language)
        voice = str(self.directory / "voices" / f"{recipe['speaker']}.pt")
        pack = pipeline.load_single_voice(voice).to(self.model.device)

        def render_segment(segment):
            phonemes, tokens = pipeline.g2p(segment)
            if language != "zh" and tokens:
                phonemes = pipeline.tokens_to_ps(tokens)
            if not phonemes:
                raise ValueError("该段文字没有可用的音素。")
            if len(phonemes) <= min(510, self.model.context_length - 2):
                with torch.inference_mode():
                    result = KPipeline.infer(self.model, phonemes, pack, 1.0)
                return result.audio.detach().cpu().numpy()
            if len(segment) < 2:
                raise ValueError("该段文字超过 Kokoro 的音素容量。")
            return np.concatenate([render_segment(part) for part in plan_text(segment, max(1, len(segment) // 2))])

        audio = render_segment(text)
        active = np.flatnonzero(np.abs(audio) > 0.005)
        if active.size:
            start = max(0, active[0] - 600)
            stop = min(len(audio), active[-1] + 1200)
            audio = audio[start:stop]
        return audio, 24000


def run_worker(port):
    with socket.create_connection(("127.0.0.1", port), timeout=10) as channel:
        channel.settimeout(None)
        ipc.send(channel, {"token": os.environ.pop("TTS_RUNNER_WORKER_TOKEN")})
        engine = None
        while True:
            try:
                message, _ = ipc.receive(channel)
            except EOFError:
                return
            try:
                if message["op"] == "load":
                    from .catalog import MODELS, validate_assets
                    runtime = message["runtime"]
                    spec = MODELS[runtime["model_id"]]
                    directory = Path(runtime["directory"])
                    validate_assets(spec, directory)
                    try:
                        engine = {"qwen-cuda": Qwen, "kokoro": Kokoro}[spec.adapter](spec, directory, runtime["device"])
                    except (ModuleNotFoundError, OSError) as exc:
                        raise RunnerError(
                            f"运行环境缺失或无法加载。请检查 {spec.adapter} 的依赖。{exc}",
                            "runtime_unavailable", 503,
                        ) from exc
                    ipc.send(channel, {"ready": True})
                    continue
                if message["op"] != "speech" or engine is None:
                    raise ValueError("推理进程尚未加载模型。")
                import numpy as np
                from .audio import RATE, resample
                request = message["request"]
                parts = []
                for index, segment in enumerate(request["segments"]):
                    seed = request["seed"]
                    audio, rate = engine.render(segment, request["recipe"], request["sample"],
                                                seed if seed < 0 else (seed + index) % (2**31 - 1))
                    chunk = resample(audio, rate)
                    if not chunk.size or not np.isfinite(chunk).all():
                        raise ValueError("模型没有返回可用音频。")
                    if parts:
                        parts.append(np.zeros(RATE // 10, dtype=np.float32))
                    parts.append(chunk)
                ipc.send(channel, {"sample_rate": RATE}, np.concatenate(parts).astype("<f4").tobytes())
            except RunnerError as exc:
                traceback.print_exc()
                ipc.send(channel, {"error": str(exc), "code": exc.code, "status": exc.status})
            except Exception:
                traceback.print_exc()
                ipc.send(channel, {"error": "推理失败。请查看工作进程日志。", "code": "generation_failed", "status": 502})


if __name__ == "__main__":
    run_worker(int(sys.argv[1]))
