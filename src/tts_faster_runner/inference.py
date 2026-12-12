from dataclasses import dataclass, field
from pathlib import Path
import os
import secrets
import socket
import subprocess
import threading
import time

import numpy as np

from . import ipc
from .database import RunnerError
from .messages import Text, describe, load

NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
# Seconds to wait for a worker to answer, loading a model or synthesizing, before it is taken to have hung. Both can
# take minutes: several GB read from a slow disk such as a NAS's, or a long text on a slow processor.
WORKER_TIMEOUT = 600


def child_env(**extra):
    """Environment for a child Python that must import this package from source or wheel."""
    env = os.environ.copy()
    package_parent = str(Path(__file__).resolve().parent.parent)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (package_parent, env.get("PYTHONPATH"))))
    env["PYTHONUTF8"] = "1"
    env.update(extra)
    return env


def runtime_key(runtime):
    return (runtime["model_id"], runtime["backend"], runtime["device"], tuple(sorted(runtime["paths"].items())))


class RollingLog:
    """Append to a log and move it to <name>.1 once it reaches the limit, so each log stays bounded."""

    def __init__(self, path, limit=1 << 20):
        self.path, self.limit = Path(path), limit
        self.lock = threading.Lock()
        self.stream = self._open()

    def _open(self):
        # The worker's own line endings are kept as they are.
        return self.path.open("a", encoding="utf-8", newline="")

    def write(self, text):
        with self.lock:
            if self.stream is None:
                return
            self.stream.write(text)
            self.stream.flush()
            if self.stream.tell() < self.limit:
                return
            self.stream.close()
            try:
                os.replace(self.path, self.path.with_name(self.path.name + ".1"))
            except OSError:
                pass  # Someone is reading it; roll on the next write instead.
            self.stream = self._open()

    def close(self):
        with self.lock:
            if self.stream is not None:
                self.stream.close()
                self.stream = None


def _pump(stream, log):
    """Copy the worker's output into its log. The output is read to the end even when the log cannot be written,
    so a full pipe never stalls the worker."""
    try:
        for line in iter(stream.readline, b""):
            try:
                log.write(line.decode("utf-8", "replace"))
            except OSError:
                pass
    finally:
        stream.close()
        log.close()


class Worker:
    def __init__(self, executable, runtime, log_path):
        self.process = None
        self.socket = None
        self.pump = None
        self.log = None
        self.key = runtime_key(runtime)
        self.model_id = runtime["model_id"]
        self.backend = runtime["backend"]
        token = secrets.token_hex(32)
        with socket.create_server(("127.0.0.1", 0)) as listener:
            listener.settimeout(0.3)
            try:
                self.log = RollingLog(log_path)
                self.log.write(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} {runtime['model_id']} · "
                               f"{runtime['backend']} · {runtime['device']} ===\n")
                self.process = subprocess.Popen(
                    [executable, "-m", "tts_faster_runner.worker", str(listener.getsockname()[1])],
                    env=child_env(TTS_RUNNER_WORKER_TOKEN=token, PYTHONUNBUFFERED="1"), stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, creationflags=NO_WINDOW,
                )
                self.pump = threading.Thread(target=_pump, args=(self.process.stdout, self.log), daemon=True)
                self.pump.start()
                deadline = time.monotonic() + 25
                while time.monotonic() < deadline and self.process.poll() is None:
                    try:
                        self.socket, _ = listener.accept()
                        break
                    except TimeoutError:
                        continue
                if self.socket is None:
                    raise RunnerError(Text("error.workerStart", log=log_path.name), "runtime_unavailable", 503)
                self.socket.settimeout(15)
                hello, _ = ipc.receive(self.socket)
                if not secrets.compare_digest(str(hello.get("token", "")), token):
                    raise ValueError(Text("error.workerHandshake"))
                self.socket.settimeout(WORKER_TIMEOUT)
                self.call("load", runtime=runtime)
            except Exception:
                self.close()
                raise

    def call(self, op, **payload):
        ipc.send(self.socket, {"op": op, **payload})
        reply, audio = ipc.receive(self.socket)
        if "error" in reply:
            raise RunnerError(load(reply["error"]), reply.get("code", "generation_failed"), reply.get("status", 502))
        return audio

    def close(self):
        """Stop the worker: it exits once its socket closes; one that does not is terminated, then killed.
        The log is closed whatever happens to the process."""
        try:
            if self.socket:
                self.socket.close()
                self.socket = None
            if self.process:
                for stop, wait in ((None, 2), (self.process.terminate, 5), (self.process.kill, 5)):
                    if self.process.poll() is not None:
                        break
                    if stop:
                        stop()
                    try:
                        self.process.wait(timeout=wait)
                    except subprocess.TimeoutExpired:
                        continue
                self.process = None
        finally:
            if self.pump:
                # Let the last lines reach the log before another worker appends to it.
                self.pump.join(timeout=2)
                self.pump = None
            if self.log:
                self.log.close()
                self.log = None


@dataclass(frozen=True)
class ExecutionTarget:
    python: str
    device: str
    versions: tuple
    log_label: str = field(compare=False)


@dataclass
class Slot:
    lock: threading.Lock = field(default_factory=threading.Lock)
    worker: Worker | None = None
    environment: ExecutionTarget | None = None

    def release(self):
        worker, self.worker = self.worker, None
        self.environment = None
        if worker is not None:
            worker.close()


class Inference:
    """One worker per device. A device keeps one loaded model and reloads when another is asked for."""

    def __init__(self, settings):
        self.settings = settings
        self.slots = {}
        self.slots_lock = threading.Lock()
        self.environments = {}

    def configure(self, backend, view):
        """Publish this backend's execution targets and retire only workers whose environment changed."""
        framework = view["framework"]
        versions = (view.get("python_version"), view.get("version"), framework.get("version"), framework.get("build"),
                    tuple((lib["id"], lib["state"], lib["version"]) for lib in view["libraries"]))
        targets = {}
        if view["state"] == "ready":
            for device in view["devices"]:
                label = "cpu" if device["id"] == "cpu" else f"gpu-{device['index']}"
                target = "cpu" if device["id"] == "cpu" else device["target"]
                targets[device["id"]] = ExecutionTarget(view["python"], target, versions, label)
        with self.slots_lock:
            self.environments[backend] = targets
            slots = list(self.slots.items())
        for device, slot in slots:
            # Active requests retire their own worker on completion.
            if slot.lock.acquire(blocking=False):
                try:
                    if slot.worker and slot.worker.backend == backend and slot.environment != targets.get(device):
                        slot.release()
                finally:
                    slot.lock.release()

    def loaded(self):
        """The model each device holds. A worker is replaced under its slot's lock, so read each one once."""
        with self.slots_lock:
            workers = {device: slot.worker for device, slot in self.slots.items()}
        return {device: {"model_id": worker.model_id, "backend": worker.backend}
                for device, worker in workers.items() if worker is not None}

    def release(self, model_id):
        """Close the workers holding a model whose files are about to change or go, waiting for requests in progress."""
        with self.slots_lock:
            slots = list(self.slots.values())
        for slot in slots:
            with slot.lock:
                if slot.worker is not None and slot.worker.model_id == model_id:
                    slot.release()

    def synthesize(self, runtime, request):
        device, backend = runtime["device"], runtime["backend"]
        with self.slots_lock:
            slot = self.slots.setdefault(device, Slot())
        with slot.lock:
            with self.slots_lock:
                environment = self.environments[backend].get(device)
            if environment is None:
                raise RunnerError(Text("error.deviceInvalid"), "runtime_unavailable", 503)
            # Only the worker sees the process-local CUDA ordinal. Scheduling uses the physical GPU.
            execution = runtime | {"device": environment.device}
            try:
                if slot.worker and (slot.environment != environment or slot.worker.key != runtime_key(execution)):
                    slot.release()
                if slot.worker is None:
                    log = self.settings.root / f"worker-{environment.log_label}.log"
                    slot.worker = Worker(environment.python, execution, log)
                    slot.environment = environment
                result = slot.worker.call("speech", request=request)
                return np.frombuffer(result, dtype="<f4")
            except (OSError, EOFError, ValueError) as exc:
                slot.release()
                raise RunnerError(Text("error.workerInterrupted", detail=describe(exc)), "runtime_unavailable", 503) from exc
            finally:
                with self.slots_lock:
                    current = self.environments[backend].get(device)
                if current != environment:
                    slot.release()

    def close(self):
        """Stop every worker; one that fails to stop does not keep the others running."""
        with self.slots_lock:
            slots = list(self.slots.values())
        for slot in slots:
            with slot.lock:
                try:
                    slot.release()
                except Exception:
                    pass
