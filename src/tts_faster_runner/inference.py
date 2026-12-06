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


class Worker:
    def __init__(self, executable, runtime, log_path):
        self.process = None
        self.socket = None
        self.runtime_key = (runtime["id"], runtime["model_id"], runtime["directory"], runtime["device"])
        token = secrets.token_hex(32)
        with socket.create_server(("127.0.0.1", 0)) as listener:
            listener.settimeout(0.3)
            env = os.environ.copy()
            package_parent = str(Path(__file__).resolve().parent.parent)
            env["PYTHONPATH"] = os.pathsep.join(filter(None, (package_parent, env.get("PYTHONPATH"))))
            env["TTS_RUNNER_WORKER_TOKEN"] = token
            env["PYTHONUTF8"] = "1"
            try:
                with log_path.open("w", encoding="utf-8") as output:
                    self.process = subprocess.Popen(
                        [executable, "-m", "tts_faster_runner.worker", str(listener.getsockname()[1])],
                        env=env, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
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
    def __init__(self, settings):
        self.settings = settings
        self.slots = {}
        self.slots_lock = threading.Lock()

    def synthesize(self, runtime, request):
        device = runtime["device"]
        with self.slots_lock:
            slot = self.slots.setdefault(device, Slot())
        with slot.lock:
            model_key = (runtime["id"], runtime["model_id"], runtime["directory"], device)
            if slot.worker is not None and slot.worker.runtime_key != model_key:
                slot.worker.close()
                slot.worker = None
            try:
                if slot.worker is None:
                    python = self.settings.runtime_python.get(runtime["adapter"], sys.executable)
                    slot.worker = Worker(python, runtime, self.settings.root / f"worker-{device.replace(':', '-')}.log")
                result = slot.worker.call("speech", request=request)
                return np.frombuffer(result, dtype="<f4")
            except (OSError, EOFError, ValueError) as exc:
                if slot.worker is not None:
                    slot.worker.close()
                    slot.worker = None
                raise RunnerError(
                    f"推理进程中断。请检查设备、运行环境和工作进程日志。{exc}",
                    "runtime_unavailable", 503,
                ) from exc

    def close(self):
        for slot in self.slots.values():
            with slot.lock:
                if slot.worker is not None:
                    slot.worker.close()
                    slot.worker = None
