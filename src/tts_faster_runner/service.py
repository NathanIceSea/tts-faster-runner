from collections import OrderedDict, deque
import base64
import hashlib
import json
import os
from pathlib import Path
import secrets
import shlex
import shutil
import subprocess
import sys
import threading
import time
import traceback
import uuid

from . import probe as probes
from .audio import MAX_SAMPLE_BYTES, RATE, encode, read_wav, sample_length_ok
from .catalog import (BACKENDS, FRAMEWORKS, MODELS, TORCH_INDEX, compute_capability, device_kinds, supported,
                      torch_cuda_build, usable_gpus, valid_device)
from .database import Database, RunnerError, now
from .inference import NO_WINDOW, Inference, RollingLog, child_env
from .messages import Joined, Text, describe, load, quoted
from .text import plan_text
from .verify import check, locate, managed, normalized, path_key, scan

READY = ("downloaded", "specified")
GENERATION_LIMIT = 30
SEED_LIMIT = 2**31 - 1
TEXT_LIMIT = 4096
WINDOWS = os.name == "nt"
PROBE_TIMEOUT = 180
LOG_TAIL_BYTES = 256 * 1024
PARAM_KEYS = {param.key for model in MODELS.values() for param in model.params}


def run_probe(settings):
    """Check an inference backend in the Python it will actually run in."""
    def probe(backend):
        python = settings.runtime_python.get(backend, sys.executable)
        result = subprocess.run([python, "-m", "tts_faster_runner.probe", backend], capture_output=True,
                                text=True, encoding="utf-8", errors="replace", timeout=PROBE_TIMEOUT,
                                env=child_env(), creationflags=NO_WINDOW)
        if result.returncode:
            raise RuntimeError(f"Probe exited with {result.returncode}: {result.stderr[-8192:]}")
        for line in reversed(result.stdout.splitlines()):
            if line.startswith("{"):
                return json.loads(line)
        raise RuntimeError(f"No probe report: {result.stderr[-8192:]}")
    return probe


def python_command(python):
    """The start of a command that runs this Python's modules in this system's shell: PowerShell on Windows, where
    single quotes keep $ and ` in the path literal, a POSIX shell elsewhere."""
    if WINDOWS:
        return "& '" + python.replace("'", "''") + "' -m "
    return shlex.quote(python) + " -m "


def card_label(gpu):
    return {key: gpu[key] for key in ("id", "name", "index")}


def device_problem(device_id, backend, hardware):
    """Only a completed inventory can establish that a saved physical device is missing."""
    if hardware["state"] == "checking":
        return None
    label = "CPU"
    if device_id != "cpu":
        if hardware["state"] == "error":
            return hardware["message"]
        gpu = next((card for card in hardware["gpus"] if card["id"] == device_id), None)
        if not gpu:
            return Text("problem.deviceMissing")
        label = f"{gpu['name']} (GPU {gpu['index']})"
    if backend["state"] == "ready" and not any(device["id"] == device_id for device in backend["devices"]):
        return Text("problem.deviceUnavailable", backend=backend["label"], device=label)
    return None


def framework_advice(key, found, gpus, command):
    """Install commands for a backend's framework, and the cards it could reach but does not, with the reason
    when no command can help. Only PyTorch is installed on its own: each of its builds that runs the backend here
    is offered, the CPU build only to a backend that runs on the CPU, the CUDA build when the machine has a card
    it supports (Turing or newer). The other frameworks come with their backend."""
    if BACKENDS[key].framework != "pytorch":
        return [], [], ""
    build = torch_cuda_build(next((gpu["cuda"] for gpu in gpus if gpu.get("cuda")), None))
    cards = [gpu for gpu in usable_gpus(key, gpus) if compute_capability(gpu) >= (7, 5)]
    if not found.get("installed", True):
        options = []
        if "cpu" in device_kinds(key):
            options.append({"label": Text("framework.pytorch.cpu"),
                            "command": command + f"pip install torch --index-url {TORCH_INDEX}cpu"})
        if cards and build:
            options.append({"label": Text("framework.pytorch.cuda"),
                            "command": command + f"pip install torch --index-url {TORCH_INDEX}{build}"})
        if cards and not build:
            return options, [card_label(gpu) for gpu in cards], Text("framework.pytorch.driverTooOld")
        return options, [], ""
    reached = {device["id"] for device in found.get("devices", [])}
    unusable = [card_label(gpu) for gpu in cards if gpu["id"] not in reached]
    if found.get("state") != "ready" or not unusable:
        return [], [], ""
    if not build:
        return [], unusable, Text("framework.pytorch.driverTooOld")
    if found.get("build") != "CPU":
        # A CUDA build may have been given a restricted device list. Reinstalling cannot change that.
        return [], unusable, ""
    # Swap only torch: reinstalling it with its dependencies would take their versions from PyTorch's index too,
    # downgrading unrelated packages.
    switch = {"label": Text("framework.pytorch.cuda"),
              "command": command + "pip uninstall -y torch; " + command + f"pip install torch --index-url {TORCH_INDEX}{build}"}
    return [switch], unusable, ""


def environment_view(key, report, python, hardware):
    """Spell out one backend's probe report layer by layer, with commands for what is missing. The machine's
    cards decide which devices count: only those the backend's build runs on."""
    spec, framework = BACKENDS[key], FRAMEWORKS[BACKENDS[key].framework]
    python = report.get("python") or python
    command = python_command(python)
    # A Python the backend does not support: no command could work in it.
    impossible = bool(report.get("python_too_new"))
    backend = report.get("backend", {})
    found = report.get("framework", {})
    gpus = hardware.get("gpus") or []
    usable = {gpu["id"]: gpu for gpu in usable_gpus(key, gpus)}
    kinds = device_kinds(key)
    devices = []
    for device in found.get("devices", []):
        if device["id"] == "cpu" and "cpu" in kinds:
            devices.append(device)
        elif device["id"] in usable:
            devices.append(card_label(usable[device["id"]]) | {"target": device["target"]})
    devices.sort(key=lambda device: device.get("index", -1))
    install, unusable, unusable_reason = ([], [], "") if impossible else framework_advice(key, found, gpus, command)
    items = report.get("libraries") or [{} for _ in spec.libraries]
    libraries = [{"id": library.id, "label": library.label, "state": item.get("state", "missing"),
                  "version": item.get("version", ""), "missing": item.get("missing", list(library.modules)),
                  "languages": list(library.languages), "install": "" if impossible else command + library.install}
                 for library, item in zip(spec.libraries, items)]
    # Language values a missing library blocks, each with that library's id.
    unavailable = {language: library["id"] for library in libraries if library["state"] != "ready"
                   for language in library["languages"]}
    framework_state = found.get("state", "unavailable")
    state, message = backend.get("state", "unavailable"), load(backend.get("message", ""))
    # Installed, but with no device it can run on, such as a card backend on the CPU build of PyTorch.
    if state == "ready" and framework_state == "ready" and not devices:
        state, message = "unavailable", Text("probe.noUsableCard", framework=framework.label)
    return {
        "label": spec.label, "state": state, "version": backend.get("version", ""),
        "message": message, "python": python, "python_version": report.get("python_version"),
        "install": "" if backend.get("installed") or impossible else command + spec.install,
        "framework": {"id": framework.id, "label": framework.label, "state": framework_state,
                      "version": found.get("version", ""), "build": found.get("build", ""),
                      "message": load(found.get("message", "")), "devices": devices, "install": install,
                      "unusable": unusable, "unusable_reason": unusable_reason},
        "libraries": libraries, "unavailable_languages": unavailable,
        "devices": devices if framework_state == "ready" else [],
    }


def _placeholder_view(key, state, message=""):
    spec = BACKENDS[key]
    framework = FRAMEWORKS[spec.framework]
    return {"label": spec.label, "state": state, "message": message, "install": "",
            "framework": {"id": framework.id, "label": framework.label, "state": state, "devices": [], "install": [],
                          "unusable": [], "unusable_reason": ""},
            "libraries": [], "unavailable_languages": {}, "devices": []}


def checking_view(key):
    return _placeholder_view(key, "checking")


def unsupported_view(key):
    """A backend this machine cannot run at all. Pages leave it out; voices that use it say why they cannot run."""
    return _placeholder_view(key, "unsupported", BACKENDS[key].requires or "")


def partial_name(path):
    """The name huggingface_hub gives a file while downloading it into a local folder (see its _local_folder)."""
    digest = hashlib.sha1((Path(path).name + ".metadata").encode()).digest()
    return base64.urlsafe_b64encode(digest).decode()


def tail(path, limit=LOG_TAIL_BYTES):
    """The last lines of a file, reading at most limit bytes of it."""
    with Path(path).open("rb") as stream:
        size = stream.seek(0, 2)
        stream.seek(max(0, size - limit))
        lines = stream.read().decode("utf-8", "replace").splitlines()
    return lines[1:] if size > limit else lines


class Runner:
    def __init__(self, settings, inference=None, probe=None, hardware=None):
        self.settings = settings
        settings.prepare()
        self.db = Database(settings.root / "runner.sqlite3")
        self.inference = inference if inference is not None else Inference(settings)
        self.probe = probe or run_probe(settings)
        self.check_hardware = hardware or probes.hardware
        self.lock = threading.Lock()
        self.checked = threading.Condition(self.lock)
        self.probe_log_lock = threading.Lock()
        self.downloads = {}
        self.backends = {key: checking_view(key) for key in BACKENDS}
        self.hardware = {"state": "checking"}
        self.detection = None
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
            raise RunnerError(Text("error.modelNotFound"), "model_not_found", 404)
        return MODELS[model_id]

    def _error(self, message):
        with self.lock:
            self.errors.appendleft({"time": now(), "message": message})

    # Runtime environment

    def _probe_error(self, source, detail):
        message = Text("probe.error", source=source)
        self._error(message)
        try:
            with self.probe_log_lock:
                log = RollingLog(self.settings.root / "detection.log")
                try:
                    log.write(f"=== {now()} {source} ===\n{detail.rstrip()}\n")
                finally:
                    log.close()
        except OSError:
            print(f"{source}: {detail}", file=sys.stderr)
        return message

    def detect(self, wait=False):
        with self.lock:
            if not (self.detection and self.detection.is_alive()):
                self.backends = {key: checking_view(key) for key in BACKENDS}
                self.hardware = {"state": "checking"}
                self.detection = threading.Thread(target=self._detect_all, daemon=True)
                self.detection.start()
        if wait:
            self._detected()

    def _detected(self, backend=None):
        """A synthesis request can start as soon as its own backend finishes checking."""
        with self.checked:
            if backend is not None:
                if backend in self.backends:
                    self.checked.wait_for(lambda: self.backends[backend]["state"] != "checking", PROBE_TIMEOUT + 60)
                return
            thread = self.detection
        if thread:
            thread.join(PROBE_TIMEOUT + 60)

    def _detect_all(self):
        """The machine first: its cards decide which backends it can run at all. Only those are checked, in
        parallel; the others are not offered."""
        self._detect_hardware()
        with self.lock:
            hardware = dict(self.hardware)
        threads = [threading.Thread(target=self._detect, args=(key, hardware), daemon=True) for key in BACKENDS]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

    def _backend_view(self, backend, hardware):
        if not supported(backend, hardware.get("gpus") or []):
            return unsupported_view(backend)
        python = self.settings.runtime_python.get(backend, sys.executable)
        if not isinstance(python, str) or not python.strip():
            raise ValueError(f"runtime_python.{backend} must be a nonempty Python executable path")
        report = self.probe(backend)
        if report["backend"]["state"] not in ("ready", "unavailable"):
            raise ValueError("Invalid backend detection result")
        view = environment_view(backend, report, python, hardware)
        if report.get("diagnostics"):
            self._probe_error(view["label"], "\n".join(report["diagnostics"]))
        return view

    def _detect(self, backend, hardware):
        try:
            view = self._backend_view(backend, hardware)
        except Exception:
            message = self._probe_error(BACKENDS[backend].label, traceback.format_exc())
            view = _placeholder_view(backend, "error", message)
        try:
            self.inference.configure(backend, view)
        except Exception:
            message = self._probe_error(BACKENDS[backend].label, traceback.format_exc())
            view = _placeholder_view(backend, "error", message)
        with self.checked:
            self.backends[backend] = view
            self.checked.notify_all()

    def _detect_hardware(self):
        try:
            report = {"state": "ready", **self.check_hardware()}
        except Exception:
            message = self._probe_error(Text("probe.hardware"), traceback.format_exc())
            report = {"state": "error", "message": message, "gpus": [], "cpu": {}}
        with self.lock:
            self.hardware = report

    # Model files

    def _download_dir(self, model):
        return self.settings.models_dir / model.repo.replace("/", "--") / model.revision

    def _download_paths(self, model):
        directory = self._download_dir(model)
        return {spec.role: str(directory / spec.path) for spec in model.files}

    @staticmethod
    def _download_problem(model, paths):
        for spec in model.files:
            path = Path(paths[spec.role])
            reason = check(spec, path)
            if reason:
                return reason
            if spec.role != "voices" and path.stat().st_size != spec.size:
                return Text("verify.invalid", name=path.name)
        return None

    def _progress(self, model):
        """Bytes of this model's own files, finished or partial. Other models of the same repository download into
        the same folder, so only partial files named after this model's files count."""
        directory = self._download_dir(model)
        cache = directory / ".cache" / "huggingface" / "download"
        done = 0
        try:
            for spec in model.files:
                path = directory / spec.path
                if spec.role == "voices":
                    done += sum(item.stat().st_size for item in path.glob("*.pt")) if path.is_dir() else 0
                    partial = (cache / spec.path).glob("*.incomplete")
                else:
                    done += path.stat().st_size if path.is_file() else 0
                    partial = (cache / spec.path).parent.glob(partial_name(spec.path) + ".*.incomplete")
                done += sum(item.stat().st_size for item in partial)
        except OSError:
            pass
        return min(1.0, done / model.size) if model.size else 0.0

    def _model_state(self, model, location, downloaded, job):
        if location:
            for spec in model.files:
                reason = check(spec, location[spec.role], exclude=self.settings.models_dir)
                if reason:
                    return {"state": "missing", "paths": location, "message": reason}
            return {"state": "specified", "paths": location}
        if job and job["state"] == "running":
            return {"state": "downloading", "progress": self._progress(model)}
        paths = self._download_paths(model)
        if downloaded:
            try:
                problem = self._download_problem(model, paths)
            except OSError as exc:
                problem = describe(exc)
            if not problem:
                return {"state": "downloaded", "paths": paths}
            if job and job["state"] == "failed":
                problem = job["message"]
            return {"state": "damaged", "message": problem}
        if job and job["state"] == "failed":
            return {"state": "failed", "message": job["message"]}
        return {"state": "absent"}

    def _model_states(self, db, model_id=None):
        locations, downloaded = self.db.locations(db), self.db.downloaded(db)
        with self.lock:
            jobs = {key: {"state": value["state"], "message": value.get("message", "")}
                    for key, value in self.downloads.items()}
        return {model.id: self._model_state(model, locations.get(model.id), model.id in downloaded, jobs.get(model.id))
                for model in MODELS.values() if model_id is None or model.id == model_id}

    def start_download(self, model_id):
        model = self.model(model_id)
        with self.db.connect() as db:
            if model.id in self.db.locations(db):
                raise RunnerError(Text("error.downloadUsesLocation"))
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

    def _job(self, model_id, process):
        """The download job of this process, or None once a newer job or a cancellation has replaced it."""
        job = self.downloads.get(model_id)
        return job if job is not None and job.get("process") is process else None

    def _finish_download(self, model, process, log):
        """Record how a download ended. Whatever fails while checking or recording it, the job ends failed and
        never stays running; and a job only ever records its own result."""
        code = process.wait()
        with self.lock:
            job = self._job(model.id, process)
            cancelled = job is not None and job["state"] == "cancelled"
        result = None
        if job is not None and not cancelled:
            try:
                result = self._download_result(model, process, code, log)
            except Exception as exc:
                result = {"state": "failed", "message": Text("download.unfinished", detail=describe(exc))}
        with self.lock:
            job = self._job(model.id, process)
            if job is None:
                return
            cancelled = job["state"] == "cancelled"
            if result and not cancelled:
                self.downloads[model.id] = result
            else:
                del self.downloads[model.id]
        if cancelled:
            log.unlink(missing_ok=True)

    def _download_result(self, model, process, code, log):
        if code != 0:
            lines = [line.strip() for line in tail(log) if line.strip()]
            return {"state": "failed",
                    "message": Text("download.failed", detail=lines[-1] if lines else Text("download.exitCode", code=code))}
        paths = self._download_paths(model)
        problem = self._download_problem(model, paths)
        if problem:
            return {"state": "failed", "message": Text("download.invalid", problems=problem)}
        with self.db.connect(write=True) as db:
            with self.lock:
                job = self._job(model.id, process)
                if job is None or job["state"] != "running":
                    return None
            self.db.mark_downloaded(model.id, db)
        log.unlink(missing_ok=True)
        return None

    def cancel_download(self, model_id):
        with self.lock:
            job = self.downloads.get(model_id)
            if not job or job["state"] != "running":
                return
            job["state"] = "cancelled"
            process = job["process"]
        process.terminate()

    def _paths_in_use(self, db, exclude):
        return {path_key(Path(path)) for key in self.db.downloaded(db) if key != exclude and key in MODELS
                for path in self._download_paths(MODELS[key]).values()}

    def delete_download(self, model_id):
        """Delete a model's downloaded files, keeping those other models still use. Workers holding the model let
        go of it first. The files go before the record does: when one cannot be deleted, the record stays and the
        deletion can be tried again."""
        model = self.model(model_id)
        self.inference.release(model.id)
        with self.db.connect(write=True) as db:
            if model.id not in self.db.downloaded(db):
                raise RunnerError(Text("error.noDownload"), "not_found", 404)
            self.db.forget_download(model.id, db)
            keep = self._paths_in_use(db, model.id)
            for spec in model.files:
                path = Path(self._download_paths(model)[spec.role])
                try:
                    key = path_key(path)
                    if not key.is_relative_to(normalized(self.settings.models_dir)):
                        raise RunnerError(Text("error.outsideModels"), "delete_failed", 409)
                    if key in keep:
                        continue
                    if spec.role == "voices":
                        if path.exists():
                            shutil.rmtree(path)
                    else:
                        path.unlink(missing_ok=True)
                except OSError as exc:
                    raise RunnerError(Text("error.deleteFailed", path=str(path), detail=describe(exc)),
                                      "delete_failed", 409) from exc
        with self.lock:
            self.downloads.pop(model.id, None)

    def _external(self, value):
        path = Path(value.strip().strip('"')).expanduser()
        if not path.is_absolute():
            raise RunnerError(Text("error.absolutePath"))
        try:
            if managed(path, self.settings.models_dir):
                raise RunnerError(Text("verify.managed"))
            # Keep a file symlink's name and containing directory, e.g. a Hugging Face snapshot.
            return path.parent.resolve(strict=True) / path.name if path.is_file() else path.resolve(strict=True)
        except (OSError, ValueError, RuntimeError) as exc:
            raise RunnerError(Text("error.pathNotFound")) from exc

    def set_location(self, model_id, value):
        model = self.model(model_id)
        target = self._external(value)
        if target.is_file():
            directory, preferred = target.parent, target
        elif target.is_dir():
            directory, preferred = target, None
        else:
            raise RunnerError(Text("error.pathNotFound"))
        paths, problems = locate(model, directory, preferred, exclude=self.settings.models_dir)
        if problems:
            raise RunnerError(Text("error.noModelFiles", problems=Joined(problems, "clauses")), "assets_unavailable")
        with self.db.connect(write=True) as db:
            self.db.set_location(model.id, paths, db)
        with self.lock:
            self.downloads.pop(model.id, None)
        self.inference.release(model.id)
        return paths

    def remove_location(self, model_id):
        self.model(model_id)
        with self.db.connect(write=True) as db:
            self.db.remove_location(model_id, db)
        self.inference.release(model_id)

    def _scan(self, value, models):
        root = self._external(value)
        if not root.is_dir():
            raise RunnerError(Text("error.folderNotFound"))
        return scan(root, models, exclude=self.settings.models_dir)

    def scan(self, value):
        found = self._scan(value, MODELS.values())
        with self.db.connect() as db:
            states = self._model_states(db)
        return [item | {"name": MODELS[item["model_id"]].name, "state": states[item["model_id"]]["state"]}
                for item in found]

    def apply_scan(self, value, model_ids):
        found = self._scan(value, [MODELS[key] for key in model_ids if key in MODELS])
        with self.db.connect(write=True) as db:
            for item in found:
                self.db.set_location(item["model_id"], item["paths"], db)
        for item in found:
            self.inference.release(item["model_id"])
        return len(found)

    # Voice configurations

    def _check_params(self, model, paths, values, db):
        """The params a model accepts, with their JSON types checked: a string where a choice is due, a real boolean
        for a flag, so an ambiguous value such as the string "false" is refused rather than guessed at."""
        extra = [key for key, value in values.items()
                 if key not in {param.key for param in model.params} and value not in (None, "", False)]
        if extra:
            labels = [Text("param." + key) if key in PARAM_KEYS else key for key in extra]
            raise RunnerError(Text("error.extraParams", params=Joined(labels)))
        result = {}
        for param in model.params:
            value = values.get(param.key)
            if param.kind == "choice":
                if not isinstance(value, str) or value not in {option for option, _ in param.options}:
                    raise RunnerError(Text("error.chooseParam", param=param.label))
            elif param.kind == "speaker":
                speakers = {speaker["value"]: speaker for speaker in model.speakers(paths)}
                if not isinstance(value, str) or value not in speakers:
                    raise RunnerError(Text("error.chooseSpeaker"))
                if speakers[value].get("language") not in (None, values.get("language")):
                    raise RunnerError(Text("error.speakerLanguage"))
            elif param.kind == "text":
                if value is not None and not isinstance(value, str):
                    raise RunnerError(Text("error.paramType", param=param.label))
                value = (value or "").strip()
                if param.required and not value:
                    raise RunnerError(Text("error.fillParam", param=param.label))
                if len(value) > TEXT_LIMIT:
                    raise RunnerError(Text("error.paramTooLong", param=param.label, limit=TEXT_LIMIT))
            elif param.kind == "flag":
                if value is not None and not isinstance(value, bool):
                    raise RunnerError(Text("error.paramType", param=param.label))
                value = bool(value)
            elif param.kind == "sample":
                if not value or not isinstance(value, str):
                    raise RunnerError(Text("error.chooseSample"))
                sample = self.db.get("samples", value, db)
                if values.get("speaker_only") is not True and not sample["transcript"].strip():
                    raise RunnerError(Text("error.sampleNoTranscript", option=Text("param.speaker_only")))
                if not self._sample_path(value).is_file():
                    raise RunnerError(Text("error.sampleFileMissing"))
            result[param.key] = value
        return result

    def _config(self, data, db, states, backends, hardware):
        """Check that a configuration is valid, saved as a voice or not: a ready model, one of its backends, a device
        that backend can drive, and params the model accepts. Once detection has reported a backend, only the
        devices it found are valid; while it is unknown, the device must at least suit the backend's framework.
        Whether a valid configuration can run right now is _problem's question."""
        model = self.model(data["model_id"])
        status = states[model.id]
        if status["state"] not in READY:
            raise RunnerError(Text("error.modelNotReady", name=model.name), "model_unavailable", 409)
        paths = status["paths"]
        runtime = {"backend": data["runtime"].get("backend"), "device": data["runtime"].get("device") or ""}
        if runtime["backend"] not in model.backends:
            raise RunnerError(Text("error.backendUnsupported"))
        backend = backends[runtime["backend"]]
        if not valid_device(runtime["backend"], runtime["device"]):
            raise RunnerError(Text("error.deviceInvalid"))
        problem = device_problem(runtime["device"], backend, hardware)
        if problem:
            raise RunnerError(problem)
        if backend["state"] == "unsupported":
            raise RunnerError(Text("error.backendUnsupportedHere", backend=backend["label"]))
        return model, paths, runtime, self._check_params(model, paths, data["params"], db)

    def _context(self, db, model_id=None):
        """What _problem needs: every model's state and the detected runtime environment."""
        states = self._model_states(db, model_id)
        with self.lock:
            backends = {key: dict(value) for key, value in self.backends.items()}
            hardware = dict(self.hardware)
        return states, backends, hardware

    def _problem(self, config, states, backends, hardware):
        """Why a configuration cannot run now, or None. The voices page, the client voice list, client calls and
        generations all decide with this one judgment."""
        model = MODELS.get(config["model_id"])
        if model is None:
            return Text("problem.modelRemoved")
        status = states[model.id]
        if status["state"] not in READY:
            return Text("problem.modelMissing" if status["state"] in ("missing", "damaged") else "problem.modelNotReady")
        runtime = config["runtime"]
        if runtime["backend"] not in model.backends:
            return Text("problem.backendUnsupported", backend=runtime["backend"])
        backend = backends[runtime["backend"]]
        problem = device_problem(runtime["device"], backend, hardware)
        if problem:
            return problem
        if backend["state"] == "checking":
            return Text("problem.checking")
        if backend["state"] == "unsupported":
            return Text("problem.backendUnsupportedHere", backend=backend["label"])
        if backend["state"] != "ready":
            return Text("problem.backendUnavailable", backend=backend["label"])
        params = config["params"]
        language = model.param("language")
        library = backend["unavailable_languages"].get(params.get("language")) if language else None
        if library:
            labels = {item["id"]: item["label"] for item in backend["libraries"]}
            return Text("problem.languageNeeds", language=dict(language.options).get(params["language"], params["language"]),
                        library=labels.get(library, library))
        if params.get("sample_id") and not self._sample_path(params["sample_id"]).is_file():
            return Text("problem.sampleMissing")
        if params.get("speaker") and params["speaker"] not in {item["value"] for item in model.speakers(status["paths"])}:
            return Text("problem.speakerMissing")
        return None

    # Voices

    def voice_save(self, data, key=None):
        with self.db.connect(write=True) as db:
            model, _, runtime, params = self._config(data, db, *self._context(db, data["model_id"]))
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

    def delete_voice(self, voice_id):
        with self.db.connect(write=True) as db:
            self.db.delete("voices", voice_id, db)

    # Samples

    def _sample_path(self, sample_id):
        return self.settings.samples_dir / f"{sample_id}.wav"

    def save_sample(self, content, metadata):
        if len(content) > MAX_SAMPLE_BYTES:
            raise RunnerError(Text("error.sampleTooLarge"), "sample_too_large", 413)
        try:
            audio, rate = read_wav(content)
        except ValueError as exc:
            raise RunnerError(describe(exc), "invalid_sample") from exc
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
            raise RunnerError(Text("error.sampleMoved"), "sample_not_found", 404)
        return path

    def _sample_users(self, sample_id, db):
        return [(row["name"], json.loads(row["params"]))
                for row in db.execute("SELECT name, params FROM voices WHERE sample_id=?", (sample_id,))]

    def sample_update(self, sample_id, data):
        with self.db.connect(write=True) as db:
            if not data["transcript"].strip():
                needs = [name for name, params in self._sample_users(sample_id, db) if not params.get("speaker_only")]
                if needs:
                    raise RunnerError(Text("error.transcriptNeeded", name=needs[0]), "in_use", 409)
            return self.db.update("samples", sample_id, data, db)

    def delete_sample(self, sample_id):
        """The audio goes before the record does; when it cannot be deleted, the sample stays as it was."""
        with self.db.connect(write=True) as db:
            users = [name for name, _ in self._sample_users(sample_id, db)]
            if users:
                raise RunnerError(Text("error.sampleInUse", voices=Joined(quoted(name) for name in users)), "in_use", 409)
            self.db.delete("samples", sample_id, db)
            path = self._sample_path(sample_id)
            try:
                path.unlink(missing_ok=True)
            except OSError as exc:
                raise RunnerError(Text("error.deleteFailed", path=path.name, detail=describe(exc)),
                                  "delete_failed", 409) from exc

    # Synthesis

    def _reference(self, sample_id, db):
        if not sample_id:
            return None
        row = self.db.get("samples", sample_id, db)
        path = self._sample_path(row["id"])
        if not path.is_file():
            raise RunnerError(Text("error.sampleFileMissing"), "voice_unavailable", 409)
        return {"id": row["id"], "name": row["name"], "path": str(path), "transcript": row["transcript"]}

    def _render(self, model, runtime, params, sample, text, seed):
        try:
            segments = plan_text(text, model.segment_limit)
        except ValueError as exc:
            raise RunnerError(describe(exc)) from exc
        request = {"segments": segments, "seed": seed, "sample": sample,
                   "params": {key: value for key, value in params.items() if key != "sample_id"}}
        try:
            return self.inference.synthesize(runtime, request)
        except RunnerError as exc:
            if exc.status >= 500:
                self._error(exc.message)
            raise

    def generate(self, data):
        """Render a configuration being tuned. The record keeps the configuration and the seed, which reproduce the
        audio, and the reference audio's name as it was; never the voice the configuration came from."""
        self._detected(data["runtime"]["backend"])
        with self.db.connect() as db:
            context = self._context(db, data["model_id"])
            model, paths, runtime, params = self._config(data, db, *context)
            problem = self._problem({"model_id": model.id, "runtime": runtime, "params": params}, *context)
            if problem:
                raise RunnerError(Text("error.configUnavailable", reason=problem), "voice_unavailable", 409)
            sample = self._reference(params.get("sample_id"), db)
        seed = data.get("seed")
        if seed is None:
            seed = secrets.randbelow(SEED_LIMIT)
        started = time.perf_counter()
        audio = self._render(model, {"model_id": model.id, **runtime, "paths": paths}, params, sample, data["input"], seed)
        try:
            content, _ = encode(audio, "wav")
        except ValueError as exc:
            raise RunnerError(describe(exc), "generation_failed", 502) from exc
        seconds = time.perf_counter() - started
        duration = len(audio) / RATE
        key = uuid.uuid4().hex
        (self.settings.generations_dir / f"{key}.wav").write_bytes(content)
        record = {
            "id": key, "model_id": model.id, "model_name": model.name, "runtime": runtime, "params": params,
            "sample_name": sample["name"] if sample else None, "seed": seed, "text": data["input"],
            "duration": round(duration, 3), "seconds": round(seconds, 3),
            "rtf": round(seconds / duration, 3) if duration else None, "created_at": now(),
            "saveable": sample_length_ok(duration),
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
        path = self.settings.generations_dir / f"{record['id']}.wav" if record else None
        if path is None or not path.is_file():
            raise RunnerError(Text("error.generationGone"), "not_found", 404)
        return record, path

    def generation_audio(self, key):
        return self._generation(key)[1]

    def discard_generation(self, key):
        """Forget a generation and its audio. The file name comes from the record, never from the request."""
        with self.lock:
            record = self.generations.pop(key, None)
        if record is not None:
            (self.settings.generations_dir / f"{record['id']}.wav").unlink(missing_ok=True)

    def save_generation(self, key, data):
        """Keep a generation as a sample; in the same step it leaves the generations, so it cannot be saved twice."""
        record, path = self._generation(key)
        origin = {name: value for name, value in record.items() if name not in ("id", "saveable")}
        sample = self.save_sample(path.read_bytes(), data | {"source": "generated", "origin": origin})
        self.discard_generation(key)
        return sample

    def speech(self, data):
        voice_id = data["voice"] if isinstance(data["voice"], str) else data["voice"]["id"]
        with self.db.connect() as db:
            voice = self._voice_view(self.db.get("voices", voice_id, db))
            self._detected(voice["runtime"]["backend"])
            states, backends, hardware = self._context(db, voice["model_id"])
            problem = self._problem(voice, states, backends, hardware)
            if problem:
                raise RunnerError(Text("error.voiceUnavailable", reason=problem), "voice_unavailable", 409)
            model = MODELS[voice["model_id"]]
            runtime = {"model_id": model.id, **voice["runtime"], "paths": states[model.id]["paths"]}
            sample = self._reference(voice["params"].get("sample_id"), db)
        if data["model"] not in ("tts-1", model.id):
            raise RunnerError(Text("error.modelMismatch"), "model_mismatch")
        params = dict(voice["params"])
        if data["instructions"]:
            if data["model"] == "tts-1" or not model.param("instructions"):
                raise RunnerError(Text("error.instructionsUnsupported"), "unsupported_parameter")
            params["instructions"] = data["instructions"]
        audio = self._render(model, runtime, params, sample, data["input"], secrets.randbelow(SEED_LIMIT))
        try:
            return encode(audio, data["response_format"], data["speed"])
        except ValueError as exc:
            raise RunnerError(describe(exc), "generation_failed", 502) from exc

    # Views

    def _download_log(self, model_id):
        return self.settings.root / f"download-{model_id}.log"

    def _logs(self):
        with self.lock:
            running = {self._download_log(key).name for key, job in self.downloads.items() if job["state"] == "running"}
        logs = []
        for path in sorted([*self.settings.root.glob("*.log"), *self.settings.root.glob("*.log.1")]):
            try:
                size = path.stat().st_size
            except OSError:
                continue  # Rolled over or removed while listing.
            # Worker logs belong to running workers; a download log is free once its download has stopped.
            logs.append({"name": path.name, "size": size,
                         "deletable": path.name.startswith("download-") and path.suffix == ".log"
                         and path.name not in running})
        return logs

    def delete_log(self, name):
        log = next((item for item in self._logs() if item["name"] == name), None)
        if log is None:
            if name.startswith("download-") and name.endswith(".log") and "/" not in name and "\\" not in name:
                return  # Already gone; the page was showing an older list.
            raise RunnerError(Text("error.logNotFound"), "not_found", 404)
        if not log["deletable"]:
            raise RunnerError(Text("error.logInUse"), "in_use", 409)
        (self.settings.root / name).unlink(missing_ok=True)

    def log_tail(self, name, lines=300):
        if name not in {item["name"] for item in self._logs()}:
            raise RunnerError(Text("error.logNotFound"), "not_found", 404)
        try:
            return "\n".join(tail(self.settings.root / name)[-lines:])
        except FileNotFoundError as exc:
            raise RunnerError(Text("error.logNotFound"), "not_found", 404) from exc

    def state(self):
        with self.db.connect() as db:
            states, backends, hardware = self._context(db)
            voices = [self._voice_view(row) for row in self.db.list("voices", db)]
            samples = self.db.list("samples", db)
        speakers = {model.id: model.speakers(states[model.id]["paths"] if states[model.id]["state"] in READY else None)
                    for model in MODELS.values()}
        with self.lock:
            generations = list(reversed(self.generations.values()))
            errors = list(self.errors)
        problems = [self._problem(voice, states, backends, hardware) for voice in voices]
        return {
            "models": [model.view() | {"status": states[model.id], "speakers": speakers[model.id]}
                       for model in MODELS.values()],
            "voices": [voice | {"problem": problem, "checking": problem == Text("problem.checking")}
                       for voice, problem in zip(voices, problems)],
            "samples": samples, "generations": generations, "backends": backends, "hardware": hardware,
            "loaded": self.inference.loaded(), "errors": errors, "logs": self._logs(),
        }

    def list_voices(self):
        self._detected()
        with self.db.connect() as db:
            voices = [self._voice_view(row) for row in self.db.list("voices", db)]
            context = self._context(db)
        result = []
        for voice in voices:
            if self._problem(voice, *context):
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
