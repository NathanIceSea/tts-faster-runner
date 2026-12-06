from dataclasses import dataclass, field
from pathlib import Path
import os
import secrets
import socket
import subprocess
import sys
import threading
import time

import numpy as np

from . import ipc
from .database import RunnerError

NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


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


class Worker:
    def __init__(self, executable, runtime, log_path):
        self.process = None
        self.socket = None
        self.key = runtime_key(runtime)
        self.model_id = runtime["model_id"]
        token = secrets.token_hex(32)
        with socket.create_server(("127.0.0.1", 0)) as listener:
            listener.settimeout(0.3)
            try:
                with log_path.open("w", encoding="utf-8") as output:
                    self.process = subprocess.Popen(
                        [executable, "-m", "tts_faster_runner.worker", str(listener.getsockname()[1])],
                        env=child_env(TTS_RUNNER_WORKER_TOKEN=token), stdin=subprocess.DEVNULL,
                        stdout=output, stderr=subprocess.STDOUT, creationflags=NO_WINDOW,
                    )
                deadline = time.monotonic() + 25
                while time.monotonic() < deadline and self.process.poll() is None:
                    try:
                        self.socket, _ = listener.accept()
                        break
                    except TimeoutError:
                        continue
                if self.socket is None:
                    raise RunnerError(f"无法启动推理进程。请查看 {log_path.name}。", "runtime_unavailable", 503)
                self.socket.settimeout(15)
                hello, _ = ipc.receive(self.socket)
                if not secrets.compare_digest(str(hello.get("token", "")), token):
                    raise ValueError("推理进程握手失败。")
                self.socket.settimeout(180)
                self.call("load", runtime=runtime)
            except Exception:
                self.close()
                raise

    def call(self, op, **payload):
        ipc.send(self.socket, {"op": op, **payload})
        reply, audio = ipc.receive(self.socket)
        if "error" in reply:
            raise RunnerError(reply["error"], reply.get("code", "generation_failed"), reply.get("status", 502))
        return audio

    def close(self):
        if self.socket:
            self.socket.close()
            self.socket = None
        if self.process:
            if self.process.poll() is None:
                try:
                    self.process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.process.terminate()
                    self.process.wait(timeout=5)
            self.process = None


@dataclass
class Slot:
    lock: threading.Lock = field(default_factory=threading.Lock)
    worker: Worker | None = None


class Inference:
    """One worker per device. A device keeps one loaded model and reloads when another is asked for."""

    def __init__(self, settings):
        self.settings = settings
        self.slots = {}
        self.slots_lock = threading.Lock()

    def loaded(self):
        with self.slots_lock:
            return {device: slot.worker.model_id for device, slot in self.slots.items() if slot.worker}

    def synthesize(self, runtime, request):
        device = runtime["device"]
        with self.slots_lock:
            slot = self.slots.setdefault(device, Slot())
        with slot.lock:
            if slot.worker is not None and slot.worker.key != runtime_key(runtime):
                slot.worker.close()
                slot.worker = None
            try:
                if slot.worker is None:
                    python = self.settings.runtime_python.get(runtime["backend"], sys.executable)
                    log = self.settings.root / f"worker-{device.replace(':', '-')}.log"
                    slot.worker = Worker(python, runtime, log)
                result = slot.worker.call("speech", request=request)
                return np.frombuffer(result, dtype="<f4")
            except (OSError, EOFError, ValueError) as exc:
                if slot.worker is not None:
                    slot.worker.close()
                    slot.worker = None
                raise RunnerError(
                    f"推理进程中断。请检查设备、运行环境和工作进程日志。{exc}", "runtime_unavailable", 503,
                ) from exc

    def close(self):
        for slot in self.slots.values():
            with slot.lock:
                if slot.worker is not None:
                    slot.worker.close()
                    slot.worker = None
