"""Check one inference backend in the Python it runs in, and the machine's devices.

Run as `python -m tts_faster_runner.probe <backend>`; it prints one JSON line. Each layer reports
its own state and version: the backend package, the framework under it and the libraries it imports.
Messages travel as message keys (see messages.dump), so the service can word them in any language.
"""
import ctypes
import importlib
import importlib.metadata as metadata
import importlib.util
import json
import os
import platform
import re
import subprocess
import sys
import uuid

from .messages import Joined, Text, describe, dump

NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def _run(command):
    try:
        result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace",
                                timeout=20, creationflags=NO_WINDOW)
    except FileNotFoundError:
        return ""
    if result.returncode and "compute_cap" not in " ".join(command):
        raise RuntimeError((result.stderr or result.stdout).strip() or f"nvidia-smi exited with {result.returncode}")
    return result.stdout


def nvidia_gpus():
    """The NVIDIA graphics cards with their compute capability, which decides the builds that run on them.
    A driver too old to report it is asked again without it; its cards then have no capability."""
    for fields in ("uuid,name,memory.total,driver_version,compute_cap", "uuid,name,memory.total,driver_version"):
        gpus = []
        for line in _run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"]).splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) == fields.count(",") + 1:
                identity, name, memory, driver, *capability = parts
                gpus.append({"id": gpu_id(identity), "name": name,
                             "memory": round(int(memory) / 1024) if memory.isdigit() else None, "driver": driver,
                             "capability": capability[0] if capability and re.fullmatch(r"\d+\.\d+", capability[0])
                             else None})
        if gpus:
            # Number the complete inventory before any backend filters or reorders it.
            gpus.sort(key=lambda gpu: (gpu["name"].casefold(), gpu["id"]))
            return [gpu | {"index": index} for index, gpu in enumerate(gpus)]
    return []


def _cpu_name():
    try:
        if os.name == "nt":
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        # Linux leaves platform.processor() empty; x86 lists the name in /proc/cpuinfo.
        with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine() or "CPU"


def hardware():
    """The devices: the CPU and each NVIDIA card. The driver and the CUDA version it supports are facts about the
    cards, so each card carries them; they are not a device of their own."""
    gpus = nvidia_gpus()
    match = re.search(r"CUDA (?:UMD )?Version:\s*([\d.]+)", _run(["nvidia-smi"])) if gpus else None
    return {"cpu": {"name": _cpu_name(), "threads": os.cpu_count()},
            "gpus": [gpu | {"cuda": match.group(1) if match else None} for gpu in gpus]}


def _version(name):
    """The version of the package, or of the one that provides the module of this name (qwen_tts)."""
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        distribution = metadata.packages_distributions().get(name)
        return metadata.version(distribution[0]) if distribution else None


def gpu_id(value):
    return "GPU-" + str(uuid.UUID(str(value).removeprefix("GPU-")))


def cuda_ids():
    """GGML uses CUDA ordinals. Ask the driver for the UUIDs in this process's visible order."""
    driver = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")

    def call(function, *args):
        status = function(*args)
        if status:
            raise OSError(f"{function.__name__} returned CUDA error {status}")

    call(driver.cuInit, 0)
    count = ctypes.c_int()
    call(driver.cuDeviceGetCount, ctypes.byref(count))
    ids = []
    for index in range(count.value):
        device, raw = ctypes.c_int(), ctypes.create_string_buffer(16)
        call(driver.cuDeviceGet, ctypes.byref(device), index)
        call(driver.cuDeviceGetUuid_v2, raw, device)
        ids.append(gpu_id(uuid.UUID(bytes=raw.raw)))
    return ids


def ggml():
    """qwentts.cpp runs only on CUDA, so a build without CUDA offers no device at all, whatever cards are present."""
    from qwentts_cpp import QwenLibrary
    library = QwenLibrary()
    version = library.version() if callable(library.version) else library.version
    major = library.cuda_major() if callable(library.cuda_major) else library.cuda_major
    if not major:
        raise RuntimeError(Text("probe.ggmlWithoutCuda"))
    devices = [{"id": identity, "target": f"cuda:{index}"} for index, identity in enumerate(cuda_ids())]
    if not devices:
        raise RuntimeError(Text("probe.noNvidia"))
    return {"version": str(version), "build": f"CUDA {major}", "devices": devices}


def pytorch():
    """Confirm a kernel runs on each visible card. PTX and native code have different compatibility rules."""
    import torch
    devices = [{"id": "cpu", "name": "CPU"}]
    failures = []
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            target = f"cuda:{index}"
            try:
                identity = gpu_id(torch.cuda.get_device_properties(index).uuid)
                # item() synchronizes, so asynchronous kernel errors are caught here too.
                if torch.ones(1, device=target).add_(1).item() != 2:
                    raise RuntimeError("CUDA arithmetic check failed")
                devices.append({"id": identity, "target": target})
            except Exception as exc:
                failures.append(f"{target}: {exc}")
    return {"version": torch.__version__.split("+")[0],
            "build": f"CUDA {torch.version.cuda}" if torch.version.cuda else "CPU", "devices": devices,
            "failures": failures}


FRAMEWORK_CHECKS = {"ggml": ggml, "pytorch": pytorch}
ENTRY_POINTS = {"qwentts": ("QwenTTS",), "kokoro": ("KModel", "KPipeline"), "faster-qwen3-tts": ("FasterQwen3TTS",)}


def check_library(library):
    missing = [module for module in library.modules if importlib.util.find_spec(module) is None]
    versions = {name: _version(name) for name in library.modules if name not in missing}
    label = " · ".join(f"{name} {value}" if len(library.modules) > 1 else value
                       for name, value in versions.items() if value)
    report = {"id": library.id, "state": "ready", "version": label, "missing": missing}
    if missing:
        report["state"] = "missing"
    elif library.version and versions[library.modules[0]] != library.version:
        report["state"] = "incompatible"
    else:
        try:
            for name in library.modules:
                importlib.import_module(name)
        except Exception as exc:
            report.update(state="failed", detail=f"{name}: {exc}")
    return report


def check(backend):
    diagnostics = []
    try:
        framework = {"state": "ready", **FRAMEWORK_CHECKS[backend.framework]()}
        diagnostics.extend(framework.pop("failures", []))
    except ModuleNotFoundError as exc:
        installed = exc.name != ("torch" if backend.framework == "pytorch" else backend.module)
        framework = {"state": "unavailable", "installed": installed, "message": dump(Text("probe.notInstalled", name=exc.name))}
        if installed:
            diagnostics.append(str(exc))
    except Exception as exc:
        detail = describe(exc)
        if not isinstance(detail, Text):
            diagnostics.append(str(detail))
            detail = Text("probe.loadFailed")
        framework = {"state": "unavailable", "message": dump(detail)}
    libraries = [check_library(library) for library in backend.libraries]
    diagnostics.extend(item.pop("detail") for item in libraries if "detail" in item)
    installed = importlib.util.find_spec(backend.module) is not None
    problems = [] if installed else [Text("probe.notInstalled", name=backend.package)]
    if framework["state"] != "ready":
        problems.append(Text("probe.frameworkUnavailable"))
    needed = [(library, report) for library, report in zip(backend.libraries, libraries) if not library.languages]
    required = [library.label for library, report in needed if report["state"] == "missing"]
    if required:
        problems.append(Text("probe.missingLibraries", libraries=Joined(required)))
    wrong = [f"{library.label} {report['version']}" for library, report in needed if report["state"] == "incompatible"]
    if wrong:
        problems.append(Text("probe.incompatibleLibraries", libraries=Joined(wrong)))
    failed = [library.label for library, report in needed if report["state"] == "failed"]
    if failed:
        problems.append(Text("probe.failedLibraries", libraries=Joined(failed)))
    if not problems:
        try:
            module = importlib.import_module(backend.module)
            for name in ENTRY_POINTS[backend.id]:
                getattr(module, name)
        except Exception as exc:
            diagnostics.append(f"{backend.module}: {exc}")
            problems.append(Text("probe.loadFailed"))
    too_new = bool(not installed and backend.python_below and sys.version_info[:2] >= backend.python_below)
    if too_new:
        # The missing pieces follow from the Python version, which is the one fact to report.
        major, minor = backend.python_below
        problems = [Text("probe.pythonTooNew", version="{}.{}".format(*sys.version_info[:2]), needs=f"{major}.{minor - 1}")]
    return {
        "python_too_new": too_new, "diagnostics": diagnostics,
        "python": sys.executable, "python_version": ".".join(map(str, sys.version_info[:3])),
        "backend": {"state": "unavailable" if problems else "ready", "version": (_version(backend.package) or "") if installed else "",
                    "installed": installed, "message": dump(Joined(problems, "clauses")) if problems else ""},
        "framework": framework, "libraries": libraries,
    }


def main():
    from .catalog import BACKENDS
    os.environ["HF_HUB_OFFLINE"] = "1"
    print(json.dumps(check(BACKENDS[sys.argv[1]]), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
