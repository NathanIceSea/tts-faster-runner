from collections import OrderedDict, deque
import json
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import threading
import time
import uuid

from . import probe as probes
from .audio import MAX_SAMPLE_BYTES, RATE, encode, read_wav
from .catalog import BACKENDS, FRAMEWORKS, MODELS, QWEN_SPEAKERS, valid_device
from .database import Database, RunnerError, now
from .inference import NO_WINDOW, Inference, child_env
from .text import plan_text
from .verify import check, locate, scan

READY = ("downloaded", "specified")
GENERATION_LIMIT = 30
PARAM_LABELS = {"language": "语言", "speaker": "内置音色", "instructions": "声音描述",
                "sample_id": "参考音", "speaker_only": "仅使用音色"}


def run_probe(settings):
    """Check an inference backend in the Python it will actually run in."""
    def probe(backend):
        python = settings.runtime_python.get(backend, sys.executable)
        try:
            result = subprocess.run([python, "-m", "tts_faster_runner.probe", backend], capture_output=True,
                                    text=True, encoding="utf-8", errors="replace", timeout=180,
                                    env=child_env(), creationflags=NO_WINDOW)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {"python": python, "backend": {"state": "unavailable", "message": f"无法运行检测：{exc}"}}
        for line in reversed(result.stdout.splitlines()):
            if line.startswith("{"):
                try:
                    return json.loads(line)
                except ValueError:
                    break
        lines = result.stderr.strip().splitlines()
        return {"python": python, "backend": {"state": "unavailable",
                                              "message": lines[-1] if lines else "检测没有返回结果"}}
    return probe


def environment_view(key, report, python):
    """Spell out one backend's probe report layer by layer, with commands for what is missing."""
    spec, framework = BACKENDS[key], FRAMEWORKS[BACKENDS[key].framework]
    python = report.get("python") or python
    command = f'& "{python}" -m '
    backend = report.get("backend", {})
    found = report.get("framework", {})
    items = report.get("libraries") or [{} for _ in spec.libraries]
    libraries = [{"id": library.id, "label": library.label, "state": item.get("state", "missing"),
                  "version": item.get("version", ""), "missing": item.get("missing", list(library.modules)),
                  "languages": list(library.languages), "install": command + library.install}
                 for library, item in zip(spec.libraries, items)]
    unavailable = {language: library["label"] for library in libraries if library["state"] != "ready"
                   for language in library["languages"]}
    framework_state = found.get("state", "unavailable")
    return {
        "label": spec.label, "state": backend.get("state", "unavailable"), "version": backend.get("version", ""),
        "message": backend.get("message", ""), "python": python,
        "install": "" if backend.get("installed") else command + spec.install,
        "framework": {"id": framework.id, "label": framework.label, "unusable_help": framework.unusable_help,
                      "state": framework_state,
                      "version": found.get("version", ""), "build": found.get("build", ""),
                      "message": found.get("message", ""), "devices": found.get("devices", [])},
        "libraries": libraries, "unavailable_languages": unavailable,
        "devices": found.get("devices", []) if framework_state == "ready" else [],
    }


def checking_view(key):
    spec = BACKENDS[key]
    framework = FRAMEWORKS[spec.framework]
    return {"label": spec.label, "state": "checking", "framework": {"id": framework.id, "label": framework.label,
            "state": "checking", "devices": []}, "libraries": [], "unavailable_languages": {}, "devices": []}


class Runner:
    def __init__(self, settings, inference=None, probe=None, hardware=None):
        self.settings = settings
        settings.prepare()
        self.db = Database(settings.root / "runner.sqlite3")
        self.inference = inference if inference is not None else Inference(settings)
        self.probe = probe or run_probe(settings)
        self.check_hardware = hardware or probes.hardware
        self.lock = threading.Lock()
        self.downloads = {}
        self.backends = {key: checking_view(key) for key in BACKENDS}
        self.hardware = {"state": "checking"}
        self.detection = []
        self.generations = OrderedDict()
        self.errors = deque(maxlen=20)
        # Unsaved generations do not outlive the service.
        for path in settings.generations_dir.glob("*.wav"):
            path.unlink(missing_ok=True)
        # Only failed downloads keep a log.
        with self.db.connect() as db:
            for model_id in self.db.downloaded(db):
                self._download_log(model_id).unlink(missing_ok=True)
        self.detect()

    @staticmethod
    def model(model_id):
        if model_id not in MODELS:
            raise RunnerError("未找到指定模型。", "model_not_found", 404)
        return MODELS[model_id]

    def _error(self, message):
        with self.lock:
            self.errors.appendleft({"time": now(), "message": message})

    # Runtime environment

    def detect(self, wait=False):
        with self.lock:
            if not any(thread.is_alive() for thread in self.detection):
                self.backends = {key: checking_view(key) for key in BACKENDS}
                self.hardware = {"state": "checking"}
                self.detection = [threading.Thread(target=self._detect, args=(key,), daemon=True) for key in BACKENDS]
                self.detection.append(threading.Thread(target=self._detect_hardware, daemon=True))
                for thread in self.detection:
                    thread.start()
            threads = list(self.detection)
        if wait:
            for thread in threads:
                thread.join()

    def _detect(self, backend):
        python = self.settings.runtime_python.get(backend, sys.executable)
        try:
            report = self.probe(backend)
        except Exception as exc:
            report = {"backend": {"state": "unavailable", "message": str(exc)}}
        view = environment_view(backend, report, python)
        with self.lock:
            self.backends[backend] = view

    def _detect_hardware(self):
        try:
            report = {"state": "ready", **self.check_hardware()}
        except Exception as exc:
            report = {"state": "unavailable", "message": str(exc), "gpus": [], "cpu": {}}
        with self.lock:
            self.hardware = report

    # Model files

    def _download_dir(self, model):
        return self.settings.models_dir / model.repo.replace("/", "--") / model.revision

    def _download_paths(self, model):
        directory = self._download_dir(model)
        return {spec.role: str(directory / spec.path) for spec in model.files}

    @staticmethod
    def _complete(model, paths):
        for spec in model.files:
            path = Path(paths[spec.role])
            if spec.role == "voices":
                if not path.is_dir() or not any(path.glob("*.pt")):
                    return False
            elif not path.is_file() or path.stat().st_size != spec.size:
                return False
        return True

    def _progress(self, model):
        directory = self._download_dir(model)
        done = 0
        try:
            for spec in model.files:
                path = directory / spec.path
                if spec.role == "voices":
                    done += sum(item.stat().st_size for item in path.glob("*.pt")) if path.is_dir() else 0
                elif path.is_file():
                    done += path.stat().st_size
            cache = directory / ".cache" / "huggingface" / "download"
            if cache.is_dir():
                done += sum(item.stat().st_size for item in cache.rglob("*.incomplete"))
        except OSError:
            pass
        return min(1.0, done / model.size) if model.size else 0.0

    def _model_state(self, model, location, downloaded, job):
        if location:
            missing = [path for path in location.values() if not Path(path).exists()]
            return {"state": "missing" if missing else "specified", "paths": location, "missing": missing}
        if job and job["state"] == "running":
            return {"state": "downloading", "progress": self._progress(model)}
        paths = self._download_paths(model)
        if downloaded and self._complete(model, paths):
            return {"state": "downloaded", "paths": paths}
        if job and job["state"] == "failed":
            return {"state": "failed", "message": job["message"]}
        return {"state": "absent"}

    def _model_states(self, db):
        locations, downloaded = self.db.locations(db), self.db.downloaded(db)
        with self.lock:
            jobs = {key: {"state": value["state"], "message": value.get("message", "")}
                    for key, value in self.downloads.items()}
        return {model.id: self._model_state(model, locations.get(model.id), model.id in downloaded, jobs.get(model.id))
                for model in MODELS.values()}

    def _ready_paths(self, model, db):
        state = self._model_state(model, self.db.locations(db).get(model.id), model.id in self.db.downloaded(db), None)
        if state["state"] not in READY:
            raise RunnerError(f"模型「{model.name}」还没有就绪。请先在「模型」准备。", "model_unavailable", 409)
        return state["paths"]

    def start_download(self, model_id):
        model = self.model(model_id)
        with self.db.connect() as db:
            if model.id in self.db.locations(db):
                raise RunnerError("这个模型正在使用指定文件。移除路径后才能下载。")
        with self.lock:
            job = self.downloads.get(model.id)
            if job and job["state"] == "running":
                return
            directory = self._download_dir(model)
            directory.mkdir(parents=True, exist_ok=True)
            log = self._download_log(model.id)
            job = {"repo": model.repo, "revision": model.revision, "patterns": model.download_patterns(),
                   "directory": str(directory)}
            with log.open("w", encoding="utf-8") as output:
                process = subprocess.Popen(
                    [sys.executable, "-m", "tts_faster_runner.download", json.dumps(job)],
                    env=child_env(HF_HUB_DISABLE_PROGRESS_BARS="1"), stdin=subprocess.DEVNULL,
                    stdout=output, stderr=subprocess.STDOUT, creationflags=NO_WINDOW,
                )
            self.downloads[model.id] = {"state": "running", "process": process}
        threading.Thread(target=self._finish_download, args=(model, process, log), daemon=True).start()

    def _finish_download(self, model, process, log):
        code = process.wait()
        with self.lock:
            job = self.downloads.get(model.id)
            if job is None or job.get("process") is not process:
                return
            if job["state"] == "cancelled":
                del self.downloads[model.id]
                log.unlink(missing_ok=True)
                return
        result = None
        if code != 0:
            lines = [line.strip() for line in log.read_text(encoding="utf-8", errors="replace").splitlines()
                     if line.strip()]
            result = {"state": "failed", "message": "下载失败：" + (lines[-1] if lines else f"退出码 {code}")}
        else:
            paths = self._download_paths(model)
            problems = [reason for spec in model.files if (reason := check(spec, paths[spec.role]))]
            if problems:
                result = {"state": "failed", "message": "下载的文件未通过校验：" + "；".join(problems)}
            else:
                with self.db.connect(write=True) as db:
                    self.db.mark_downloaded(model.id, db)
                log.unlink(missing_ok=True)
        with self.lock:
            if result:
                self.downloads[model.id] = result
            else:
                self.downloads.pop(model.id, None)

    def cancel_download(self, model_id):
        with self.lock:
            job = self.downloads.get(model_id)
            if not job or job["state"] != "running":
                return
            job["state"] = "cancelled"
            process = job["process"]
        process.terminate()

    def _paths_in_use(self, db, exclude):
        used = set()
        for model_id, paths in self.db.locations(db).items():
            used.update(paths.values())
        for model_id in self.db.downloaded(db):
            if model_id != exclude and model_id in MODELS:
                used.update(self._download_paths(MODELS[model_id]).values())
        return used

    def delete_download(self, model_id):
        model = self.model(model_id)
        with self.db.connect(write=True) as db:
            if model.id not in self.db.downloaded(db):
                raise RunnerError("这个模型没有已下载的文件。", "not_found", 404)
            self.db.forget_download(model.id, db)
            keep = self._paths_in_use(db, model.id)
        for spec in model.files:
            path = Path(self._download_paths(model)[spec.role])
            if str(path) in keep:
                continue
            if spec.role == "voices":
                shutil.rmtree(path, ignore_errors=True)
            else:
                path.unlink(missing_ok=True)
        with self.lock:
            self.downloads.pop(model.id, None)

    @staticmethod
    def _absolute(value):
        path = Path(value.strip().strip('"')).expanduser()
        if not path.is_absolute():
            raise RunnerError("请填写完整路径，例如 D:\\TTS\\Models。")
        return path

    def set_location(self, model_id, value):
        model = self.model(model_id)
        target = self._absolute(value)
        if target.is_file():
            directory, preferred = target.parent, target
        elif target.is_dir():
            directory, preferred = target, None
        else:
            raise RunnerError("找不到这个路径。")
        paths, problems = locate(model, directory, preferred)
        if problems:
            raise RunnerError("这里没有这个模型可用的文件。" + "；".join(problems), "assets_unavailable")
        with self.db.connect(write=True) as db:
            self.db.set_location(model.id, paths, db)
        with self.lock:
            self.downloads.pop(model.id, None)
        return paths

    def remove_location(self, model_id):
        self.model(model_id)
        with self.db.connect(write=True) as db:
            self.db.remove_location(model_id, db)

    def scan(self, value):
        root = self._absolute(value)
        if not root.is_dir():
            raise RunnerError("找不到这个目录。")
        found = scan(root, MODELS.values())
        with self.db.connect() as db:
            states = self._model_states(db)
        return [item | {"name": MODELS[item["model_id"]].name, "state": states[item["model_id"]]["state"]}
                for item in found]

    def apply_scan(self, value, model_ids):
        root = self._absolute(value)
        found = scan(root, [MODELS[key] for key in model_ids if key in MODELS])
        with self.db.connect(write=True) as db:
            for item in found:
                self.db.set_location(item["model_id"], item["paths"], db)
        return len(found)

    # Voices

    def _check_params(self, model, paths, values, db):
        keys = {param.key for param in model.params}
        extra = [key for key, value in values.items() if key not in keys and value not in (None, "", False)]
        if extra:
            raise RunnerError("这个模型不接受这些声音参数：" + "、".join(PARAM_LABELS.get(key, key) for key in extra))
        result = {}
        for param in model.params:
            value = values.get(param.key)
            if param.kind == "choice":
                if value not in {option for option, _ in param.options}:
                    raise RunnerError(f"请选择{param.label}。")
            elif param.kind == "speaker":
                speakers = {speaker["value"]: speaker for speaker in model.speakers(paths)}
                if value not in speakers:
                    raise RunnerError("请选择这个模型提供的内置音色。")
                if speakers[value].get("language") not in (None, values.get("language")):
                    raise RunnerError("所选音色与语言不一致。")
            elif param.kind == "text":
                value = str(value or "").strip()
                if param.required and not value:
                    raise RunnerError(f"请填写{param.label}。")
            elif param.kind == "flag":
                value = bool(value)
            elif param.kind == "sample":
                if not value:
                    raise RunnerError("请从样本库选择参考音。")
                sample = self.db.get("samples", value, db)
                if not values.get("speaker_only") and not sample["transcript"].strip():
                    raise RunnerError("这份参考音还没有逐字稿。请补写逐字稿，或选择「仅使用音色」。")
                if not self._sample_path(value).is_file():
                    raise RunnerError("参考音的音频文件已不在样本库目录中。")
            result[param.key] = value
        return result

    def _config(self, data, db):
        """Check a voice configuration (model, runtime and params) whether or not it is saved as a voice."""
        model = self.model(data["model_id"])
        paths = self._ready_paths(model, db)
        runtime = {"backend": data["runtime"].get("backend"), "device": data["runtime"].get("device") or ""}
        if runtime["backend"] not in model.backends:
            raise RunnerError("请选择这个模型支持的后端。")
        if not valid_device(runtime["backend"], runtime["device"]):
            raise RunnerError("请选择这个后端可用的设备。")
        return model, paths, runtime, self._check_params(model, paths, data["params"], db)

    def voice_save(self, data, key=None):
        with self.db.connect(write=True) as db:
            model, _, runtime, params = self._config(data, db)
            record = {"name": data["name"], "model_id": model.id, "runtime": runtime,
                      "sample_id": params.pop("sample_id", None), "params": params}
            row = (self.db.update("voices", key, record, db) if key
                   else self.db.add("voices", record, db, "voice_" + uuid.uuid4().hex))
            return self._voice_view(row)

    @staticmethod
    def _voice_view(row):
        params = dict(row["params"])
        if row["sample_id"]:
            params["sample_id"] = row["sample_id"]
        return {key: value for key, value in row.items() if key != "sample_id"} | {"params": params}

    def _voice_problem(self, voice, states, speakers, backends):
        model = MODELS.get(voice["model_id"])
        if model is None:
            return "模型已不在清单中"
        state = states[model.id]["state"]
        if state not in READY:
            return "模型文件失效" if state == "missing" else "模型未就绪"
        backend = backends.get(voice["runtime"]["backend"], {})
        label = BACKENDS[voice["runtime"]["backend"]].label
        if backend.get("state") == "unavailable":
            return f"{label} 不可用"
        if backend.get("state") == "ready" and voice["runtime"]["device"] not in {d["id"] for d in backend["devices"]}:
            return f"{label} 无法使用 {voice['runtime']['device']}"
        language = voice["params"].get("language")
        library = backend.get("unavailable_languages", {}).get(language)
        if library:
            name = dict(model.param("language").options).get(language, language)
            return f"{name}需要 {library}"
        sample_id = voice["params"].get("sample_id")
        if sample_id and not self._sample_path(sample_id).is_file():
            return "参考音文件缺失"
        speaker = voice["params"].get("speaker")
        if speaker and speaker not in speakers[model.id]:
            return "内置音色文件缺失"
        return None

    # Samples

    def _sample_path(self, sample_id):
        return self.settings.samples_dir / f"{sample_id}.wav"

    def save_sample(self, content, metadata):
        if len(content) > MAX_SAMPLE_BYTES:
            raise RunnerError("请选择小于 12 MiB 的 WAV。", "sample_too_large", 413)
        try:
            audio, rate = read_wav(content)
        except ValueError as exc:
            raise RunnerError(str(exc), "invalid_sample") from exc
        key = uuid.uuid4().hex
        path = self._sample_path(key)
        try:
            with self.db.connect(write=True) as db:
                path.write_bytes(content)
                return self.db.add("samples", metadata | {"duration": round(len(audio) / rate, 3), "sample_rate": rate},
                                   db, key)
        except Exception:
            path.unlink(missing_ok=True)
            raise

    def sample(self, sample_id):
        with self.db.connect() as db:
            self.db.get("samples", sample_id, db)
        path = self._sample_path(sample_id)
        if not path.is_file():
            raise RunnerError("样本文件已移走。", "sample_not_found", 404)
        return path

    def _sample_users(self, sample_id, db):
        return [(row["name"], json.loads(row["params"]))
                for row in db.execute("SELECT name, params FROM voices WHERE sample_id=?", (sample_id,))]

    def sample_update(self, sample_id, data):
        with self.db.connect(write=True) as db:
            if not data["transcript"].strip():
                needs = [name for name, params in self._sample_users(sample_id, db) if not params.get("speaker_only")]
                if needs:
                    raise RunnerError(f"语音「{needs[0]}」需要这份参考音的逐字稿，请保留逐字稿。", "in_use", 409)
            return self.db.update("samples", sample_id, data, db)

    def delete_sample(self, sample_id):
        with self.db.connect(write=True) as db:
            users = [name for name, _ in self._sample_users(sample_id, db)]
            if users:
                raise RunnerError("".join(f"「{name}」" for name in users) + "正在用这份样本作参考音。请先让这些语音改用其他样本。",
                                  "in_use", 409)
            self.db.delete("samples", sample_id, db)
        self._sample_path(sample_id).unlink(missing_ok=True)

    def delete_voice(self, voice_id):
        with self.db.connect(write=True) as db:
            self.db.delete("voices", voice_id, db)

    # Synthesis

    def _resolve(self, voice_id, db):
        voice = self._voice_view(self.db.get("voices", voice_id, db))
        model = MODELS.get(voice["model_id"])
        if model is None:
            raise RunnerError("这条语音的模型已不在清单中。", "model_unavailable", 409)
        paths = self._ready_paths(model, db)
        runtime = {"model_id": model.id, **voice["runtime"], "paths": paths}
        return voice, model, runtime, self._reference(voice["params"].get("sample_id"), db)

    def _reference(self, sample_id, db):
        if not sample_id:
            return None
        row = self.db.get("samples", sample_id, db)
        path = self._sample_path(row["id"])
        if not path.is_file():
            raise RunnerError("参考音文件缺失。", "voice_unavailable", 409)
        return {"id": row["id"], "name": row["name"], "path": str(path), "transcript": row["transcript"]}

    def _render(self, model, runtime, params, sample, text, seed):
        try:
            segments = plan_text(text, model.segment_limit)
        except ValueError as exc:
            raise RunnerError(str(exc)) from exc
        request = {"segments": segments, "seed": seed, "sample": sample,
                   "params": {key: value for key, value in params.items() if key != "sample_id"}}
        try:
            return self.inference.synthesize(runtime, request)
        except RunnerError as exc:
            if exc.status >= 500:
                self._error(str(exc))
            raise

    @staticmethod
    def _summary(model, params, sample):
        items = []
        for param in model.params:
            value = params.get(param.key)
            if param.kind == "choice":
                value = dict(param.options).get(value, value)
            elif param.kind == "speaker":
                value = dict(QWEN_SPEAKERS).get(value, value)
            elif param.kind == "sample":
                value = sample["name"] if sample else None
            elif param.kind == "flag":
                value = "是" if value else None
            if value:
                items.append([param.label, value])
        return items

    def generate(self, data):
        """Render a voice configuration being tuned. Only the configuration is recorded, not any voice it came from."""
        with self.db.connect() as db:
            model, paths, runtime, params = self._config(data, db)
            sample = self._reference(params.get("sample_id"), db)
        seed = secrets.randbelow(2**31 - 1)
        started = time.perf_counter()
        audio = self._render(model, {"model_id": model.id, **runtime, "paths": paths}, params, sample, data["input"], seed)
        seconds = time.perf_counter() - started
        try:
            content, _ = encode(audio, "wav")
        except ValueError as exc:
            raise RunnerError(str(exc), "generation_failed", 502) from exc
        duration = len(audio) / RATE
        key = uuid.uuid4().hex
        (self.settings.generations_dir / f"{key}.wav").write_bytes(content)
        record = {
            "id": key, "model_id": model.id, "model_name": model.name, "runtime": runtime,
            "params": params, "summary": self._summary(model, params, sample),
            "seed": seed, "text": data["input"], "duration": round(duration, 3), "seconds": round(seconds, 3),
            "rtf": round(seconds / duration, 3) if duration else None, "created_at": now(),
        }
        with self.lock:
            self.generations[key] = record
            while len(self.generations) > GENERATION_LIMIT:
                old, _ = self.generations.popitem(last=False)
                (self.settings.generations_dir / f"{old}.wav").unlink(missing_ok=True)
        return record

    def _generation(self, key):
        with self.lock:
            record = self.generations.get(key)
        path = self.settings.generations_dir / f"{key}.wav"
        if record is None or not path.is_file():
            raise RunnerError("这条生成结果已清除。", "not_found", 404)
        return record, path

    def generation_audio(self, key):
        return self._generation(key)[1]

    def discard_generation(self, key):
        with self.lock:
            self.generations.pop(key, None)
        (self.settings.generations_dir / f"{key}.wav").unlink(missing_ok=True)

    def save_generation(self, key, data):
        record, path = self._generation(key)
        origin = {name: value for name, value in record.items() if name not in ("id", "created_at")}
        return self.save_sample(path.read_bytes(), data | {"source": "generated", "origin": origin})

    def speech(self, data):
        voice_id = data["voice"] if isinstance(data["voice"], str) else data["voice"]["id"]
        with self.db.connect() as db:
            voice, model, runtime, sample = self._resolve(voice_id, db)
        if data["model"] not in ("tts-1", model.id):
            raise RunnerError("指定模型与这条语音的模型不一致。", "model_mismatch")
        params = dict(voice["params"])
        if data["instructions"]:
            if data["model"] == "tts-1" or not model.param("instructions"):
                raise RunnerError("此模型请求不支持 instructions。请在语音中设置声音描述。", "unsupported_parameter")
            params["instructions"] = data["instructions"]
        audio = self._render(model, runtime, params, sample, data["input"], secrets.randbelow(2**31 - 1))
        try:
            return encode(audio, data["response_format"], data["speed"])
        except ValueError as exc:
            raise RunnerError(str(exc), "generation_failed", 502) from exc

    # Views

    def _download_log(self, model_id):
        return self.settings.root / f"download-{model_id}.log"

    def _logs(self):
        with self.lock:
            running = {self._download_log(key).name for key, job in self.downloads.items() if job["state"] == "running"}
        paths = sorted([*self.settings.root.glob("*.log"), *self.settings.root.glob("*.log.1")])
        # Worker logs belong to running workers; a download log is free once its download has stopped.
        return [{"name": path.name, "size": path.stat().st_size,
                 "deletable": path.name.startswith("download-") and path.suffix == ".log" and path.name not in running}
                for path in paths]

    def delete_log(self, name):
        log = next((item for item in self._logs() if item["name"] == name), None)
        if log is None:
            if name.startswith("download-") and name.endswith(".log") and "/" not in name and "\\" not in name:
                return  # Already gone; the page was showing an older list.
            raise RunnerError("没有这个日志。", "not_found", 404)
        if not log["deletable"]:
            raise RunnerError("这个日志正在使用。", "in_use", 409)
        (self.settings.root / name).unlink(missing_ok=True)

    def log_tail(self, name, lines=300):
        if name not in {item["name"] for item in self._logs()}:
            raise RunnerError("没有这个日志。", "not_found", 404)
        content = (self.settings.root / name).read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(content[-lines:])

    def state(self):
        with self.db.connect() as db:
            states = self._model_states(db)
            voices = [self._voice_view(row) for row in self.db.list("voices", db)]
            samples = self.db.list("samples", db)
        speakers = {model.id: model.speakers(states[model.id]["paths"] if states[model.id]["state"] in READY else None)
                    for model in MODELS.values()}
        with self.lock:
            backends = {key: dict(value) for key, value in self.backends.items()}
            hardware = dict(self.hardware)
            generations = list(reversed(self.generations.values()))
            errors = list(self.errors)
        values = {key: {speaker["value"] for speaker in items} for key, items in speakers.items()}
        loaded = getattr(self.inference, "loaded", dict)()
        return {
            "models": [model.view() | {"status": states[model.id], "speakers": speakers[model.id]}
                       for model in MODELS.values()],
            "voices": [voice | {"problem": self._voice_problem(voice, states, values, backends)} for voice in voices],
            "samples": samples, "generations": generations, "backends": backends, "hardware": hardware,
            "loaded": loaded, "errors": errors, "logs": self._logs(),
        }

    def list_voices(self):
        result = []
        for voice in self.state()["voices"]:
            if voice["problem"]:
                continue
            language = voice["params"].get("language")
            param = MODELS[voice["model_id"]].param("language")
            result.append({"id": voice["id"], "name": voice["name"], "model": voice["model_id"], "language": language,
                           "language_name": dict(param.options).get(language, language) if param else None})
        return result

    def list_models(self):
        with self.db.connect() as db:
            states = self._model_states(db)
        ready = sorted(key for key, value in states.items() if value["state"] in READY)
        return [{"id": key, "object": "model", "owned_by": "local", "created": 0}
                for key in ready + (["tts-1"] if ready else [])]

    def close(self):
        with self.lock:
            jobs = [job for job in self.downloads.values() if job["state"] == "running"]
            for job in jobs:
                job["state"] = "cancelled"
        for job in jobs:
            job["process"].terminate()
        self.inference.close()
