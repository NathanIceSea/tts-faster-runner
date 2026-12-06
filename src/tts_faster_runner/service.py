from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
import time
import uuid

from .audio import MAX_SAMPLE_BYTES, RATE, encode, read_wav
from .catalog import MODELS, SPEAKER_NAME, validate_assets, validate_device, speakers_at
from .database import Database, RunnerError
from .inference import Inference
from .text import plan_text


class Runner:
    def __init__(self, settings, inference=None):
        self.settings = settings
        settings.prepare()
        self.db = Database(settings.root / "runner.sqlite3")
        self.inference = inference if inference is not None else Inference(settings)
        self.downloads = {}
        self.download_lock = threading.Lock()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="model-download")

    def _directory(self, value):
        return (self.settings.root / Path(value).expanduser()).resolve()

    @staticmethod
    def model(model_id):
        if model_id not in MODELS:
            raise RunnerError("未找到指定模型。", "model_not_found", 404)
        return MODELS[model_id]

    def _runtime(self, runtime_id, db):
        runtime = self.db.get("runtimes", runtime_id, db)
        model = self.model(runtime["model_id"])
        directory = self._directory(runtime["directory"])
        return runtime | {"directory": str(directory), "adapter": model.adapter,
                          "speakers": speakers_at(model, directory)}

    def _sample_path(self, sample_id):
        return self.settings.samples_dir / f"{sample_id}.wav"

    def state(self):
        with self.db.connect() as db:
            runtimes = [self._runtime(value["id"], db) for value in self.db.list("runtimes", db)]
            result = {table: self.db.list(table, db) for table in ("samples", "recipes", "voices")}
        with self.download_lock:
            downloads = {key: value.copy() for key, value in self.downloads.items()}
        return result | {"models": [model.to_view() for model in MODELS.values()],
                         "runtimes": runtimes, "downloads": downloads}

    def runtime_save(self, data, key=None):
        model = self.model(data["model_id"])
        try:
            validate_device(model, data["device"])
            directory = self._directory(data["directory"])
            validate_assets(model, directory)
        except (OSError, ValueError) as exc:
            raise RunnerError(str(exc), "assets_unavailable") from exc
        data = data | {"directory": str(directory.relative_to(self.settings.root)
                                        if directory.is_relative_to(self.settings.root) else directory)}
        with self.db.connect(write=True) as db:
            runtime = self.db.update("runtimes", key, data, db) if key else self.db.add("runtimes", data, db)
            if key:
                for voice in db.execute("SELECT recipe_id FROM voices WHERE runtime_id=?", (key,)):
                    self._resolve(runtime["id"], voice["recipe_id"], db)
            return self._runtime(runtime["id"], db)

    def start_download(self, model_id, device):
        model = self.model(model_id)
        try:
            validate_device(model, device)
        except ValueError as exc:
            raise RunnerError(str(exc)) from exc
        with self.download_lock:
            current = self.downloads.get(model_id)
            if current and current["status"] in ("queued", "running"):
                return current.copy()
            self.downloads[model_id] = {"status": "queued", "message": ""}
        self.executor.submit(self._download, model, device)
        return {"status": "queued"}

    def _download(self, model, device):
        from huggingface_hub import snapshot_download

        with self.download_lock:
            self.downloads[model.id] = {"status": "running", "message": ""}
        try:
            directory = self.settings.models_dir / model.repo.replace("/", "--") / model.revision
            patterns = list(model.files)
            if model.adapter == "kokoro":
                patterns.append("voices/[abz][fm]_*.pt")
            snapshot_download(model.repo, revision=model.revision, allow_patterns=patterns, local_dir=directory)
            # A registered runtime is the readiness marker. Hub can resume partial files.
            with self.db.connect() as db:
                runtime = next((value for value in self.db.list("runtimes", db)
                                if value["model_id"] == model.id and value["device"] == device
                                and self._directory(value["directory"]) == directory), None)
            if runtime is None:
                runtime = self.runtime_save(
                    {"name": f"{model.name} · {device}", "model_id": model.id,
                     "directory": str(directory), "device": device}
                )
            result = {"status": "ready", "message": "", "runtime_id": runtime["id"]}
        except Exception as exc:
            result = {"status": "failed", "message": f"下载失败：{exc}"}
        with self.download_lock:
            self.downloads[model.id] = result

    def save_sample(self, content, metadata):
        if len(content) > MAX_SAMPLE_BYTES:
            raise RunnerError("请选择小于 12 MiB 的 WAV。", "sample_too_large", 413)
        try:
            read_wav(content)
        except ValueError as exc:
            raise RunnerError(str(exc), "invalid_sample") from exc
        key = uuid.uuid4().hex
        path = self._sample_path(key)
        try:
            with self.db.connect(write=True) as db:
                path.write_bytes(content)
                sample = self.db.add("samples", metadata, db, key)
        except Exception:
            path.unlink(missing_ok=True)
            raise
        return sample

    def sample(self, sample_id):
        with self.db.connect() as db:
            self.db.get("samples", sample_id, db)
        path = self._sample_path(sample_id)
        if not path.is_file():
            raise RunnerError("样本文件已移走。", "sample_not_found", 404)
        return path

    def sample_update(self, sample_id, data):
        with self.db.connect(write=True) as db:
            sample = self.db.update("samples", sample_id, data, db)
            if not sample["transcript"].strip():
                used = db.execute(
                    "SELECT 1 FROM recipes WHERE sample_id=? AND speaker_only=0", (sample_id,)
                ).fetchone()
                if used:
                    raise RunnerError("这份样本用于需要逐字稿的克隆配置，请保留参考文字。", "in_use", 409)
            return sample

    def _validate_recipe(self, recipe, db):
        kind = recipe["kind"]
        language = recipe["language"]
        models = [model for model in MODELS.values() if model.recipe_kind == kind]
        if not models or not any(language in model.languages for model in models):
            raise RunnerError("请选择该类语音配置支持的语言。")
        if kind.endswith("-preset"):
            if not SPEAKER_NAME.fullmatch(recipe["speaker"]):
                raise RunnerError("请选择内置音色。")
        elif recipe["speaker"]:
            raise RunnerError("这种语音配置使用参考音或声音描述。")
        if kind == "qwen-design" and not recipe["instructions"].strip():
            raise RunnerError("请填写声音描述。")
        if recipe["instructions"] and not any(model.instructions for model in models):
            raise RunnerError("这种语音配置不接受声音描述。")
        if kind == "qwen-clone":
            if not recipe["sample_id"]:
                raise RunnerError("请从样本库选择一条参考音。")
            sample = self.db.get("samples", recipe["sample_id"], db)
            if not recipe["speaker_only"] and not sample["transcript"].strip():
                raise RunnerError("请先给参考音补齐逐字稿。")
            path = self._sample_path(sample["id"])
            if not path.is_file():
                raise RunnerError("参考音文件已移走。请在样本库中更换。")
            return sample | {"path": str(path)}
        if recipe["sample_id"] or recipe["speaker_only"]:
            raise RunnerError("请选择参考音克隆配置后再使用样本。")
        return None

    def recipe_save(self, data, key=None):
        with self.db.connect(write=True) as db:
            self._validate_recipe(data, db)
            result = self.db.update("recipes", key, data, db) if key else self.db.add("recipes", data, db)
            if key:
                for voice in db.execute("SELECT runtime_id FROM voices WHERE recipe_id=?", (key,)):
                    self._resolve(voice["runtime_id"], key, db)
            return result

    def _compatible(self, runtime, recipe, db):
        model = self.model(runtime["model_id"])
        if recipe["kind"] != model.recipe_kind or recipe["language"] not in model.languages:
            raise RunnerError("语音配置和所选模型不匹配。", "voice_not_compatible")
        if recipe["instructions"] and not model.instructions:
            raise RunnerError("这个模型不支持声音描述。", "voice_not_compatible")
        if recipe["speaker"]:
            speakers = speakers_at(model, Path(runtime["directory"]), recipe["language"])
            if recipe["speaker"] not in speakers:
                raise RunnerError("所选音色在这个运行配置中不可用。", "voice_not_compatible")
        return self._validate_recipe(recipe, db)

    def _resolve(self, runtime_id, recipe_id, db):
        runtime = self._runtime(runtime_id, db)
        recipe = self.db.get("recipes", recipe_id, db)
        return runtime, recipe, self._compatible(runtime, recipe, db)

    def voice_save(self, data, key=None):
        with self.db.connect(write=True) as db:
            self._resolve(data["runtime_id"], data["recipe_id"], db)
            if key:
                return self.db.update("voices", key, data, db)
            return self.db.add("voices", data, db, "voice_" + uuid.uuid4().hex)

    def list_voices(self):
        with self.db.connect() as db:
            result = []
            for voice in self.db.list("voices", db):
                try:
                    runtime, recipe, _ = self._resolve(voice["runtime_id"], voice["recipe_id"], db)
                    spec = self.model(runtime["model_id"])
                    validate_assets(spec, Path(runtime["directory"]))
                except (RunnerError, OSError, ValueError):
                    continue
                result.append({"id": voice["id"], "name": voice["name"], "source": "profile",
                               "language": recipe["language"], "model": runtime["model_id"],
                               "engine": "kokoro" if spec.adapter == "kokoro" else "qwen"})
        return result

    def list_models(self):
        with self.db.connect() as db:
            models = {value["model_id"] for value in self.db.list("runtimes", db)}
        return [{"id": model_id, "object": "model", "owned_by": "local", "created": 0}
                for model_id in sorted(models | ({"tts-1"} if models else set()))]

    def delete(self, table, key):
        with self.db.connect(write=True) as db:
            self.db.delete(table, key, db)
        if table == "samples":
            self._sample_path(key).unlink(missing_ok=True)

    def speech(self, data):
        voice_id = data["voice"] if isinstance(data["voice"], str) else data["voice"]["id"]
        with self.db.connect() as db:
            voice = self.db.get("voices", voice_id, db)
            runtime, recipe, sample = self._resolve(voice["runtime_id"], voice["recipe_id"], db)
        if data["model"] not in ("tts-1", runtime["model_id"]):
            raise RunnerError("指定模型与这条语音的绑定不一致。", "model_mismatch")
        if data["instructions"]:
            if data["model"] == "tts-1" or not self.model(runtime["model_id"]).instructions:
                raise RunnerError("此模型请求不支持 instructions。请在语音配置中设置。", "unsupported_parameter")
            recipe = recipe | {"instructions": data["instructions"]}
        return self._render(runtime, recipe, sample, data["input"], data["response_format"], data["speed"])[:2]

    def preview(self, data):
        with self.db.connect() as db:
            if data["voice_id"]:
                voice = self.db.get("voices", data["voice_id"], db)
                runtime, recipe, sample = self._resolve(voice["runtime_id"], voice["recipe_id"], db)
            else:
                runtime = self._runtime(data["runtime_id"], db)
                recipe = (self.db.get("recipes", data["recipe_id"], db)
                          if data["recipe_id"] else data["recipe"])
                sample = self._compatible(runtime, recipe, db)
        started = time.perf_counter()
        encoded, _, segments, duration = self._render(runtime, recipe, sample, data["input"], "wav", 1.0)
        sample = self.save_sample(encoded, {
            "name": data["name"], "language": recipe["language"], "transcript": data["input"],
            "source": f"generated:{runtime['model_id']}",
        })
        return {"sample": sample, "segments": segments, "rtf": (time.perf_counter() - started) / duration}

    def _render(self, runtime, recipe, sample, text, fmt, speed):
        limit = 155 if runtime["adapter"] == "kokoro" else 270
        try:
            segments = plan_text(text, limit)
            validate_assets(self.model(runtime["model_id"]), Path(runtime["directory"]))
        except (ValueError, OSError) as exc:
            raise RunnerError(str(exc)) from exc
        samples = self.inference.synthesize(runtime, {
            "segments": segments, "recipe": recipe, "sample": sample, "seed": -1,
        })
        try:
            content, mime = encode(samples, fmt, speed)
        except ValueError as exc:
            raise RunnerError(str(exc), "generation_failed", 502) from exc
        return content, mime, segments, len(samples) / RATE

    def close(self):
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.inference.close()
