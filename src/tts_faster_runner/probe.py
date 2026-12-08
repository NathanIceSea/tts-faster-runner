"""Check one inference backend in the Python it runs in, and the machine's devices.

Run as `python -m tts_faster_runner.probe <backend>`; it prints one JSON line. Each layer reports
its own state and version: the backend package, the framework under it and the libraries it imports.
Messages travel as message keys (see messages.dump), so the service can word them in any language.
"""
import importlib.metadata as metadata
import importlib.util
import json
import os
import platform
import re
import subprocess
import sys

from .messages import Joined, Text, describe, dump

NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def _run(command):
    try:
        return subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=20, creationflags=NO_WINDOW).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def nvidia_gpus():
    gpus = []
    for line in _run(["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version",
                      "--format=csv,noheader,nounits"]).splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 4 and parts[0].isdigit():
            index, name, memory, driver = parts
            gpus.append({"id": f"cuda:{index}", "name": name,
                         "memory": round(int(memory) / 1024) if memory.isdigit() else None, "driver": driver})
    return gpus


def _cpu_name():
    if os.name == "nt":
        try:
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return platform.processor() or "CPU"


def hardware():
    gpus = nvidia_gpus()
    match = re.search(r"CUDA (?:UMD )?Version:\s*([\d.]+)", _run(["nvidia-smi"]))
    return {"cpu": {"name": _cpu_name(), "threads": os.cpu_count()}, "gpus": gpus,
            "driver": gpus[0]["driver"] if gpus else None, "cuda": match.group(1) if match else None}


def _version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def ggml():
    """qwentts.cpp runs only on CUDA, so a build without CUDA offers no device at all, whatever cards are present."""
    from qwentts_cpp import QwenLibrary
    library = QwenLibrary()
    version = library.version() if callable(library.version) else library.version
    major = library.cuda_major() if callable(library.cuda_major) else library.cuda_major
    if not major:
        raise RuntimeError(Text("probe.ggmlWithoutCuda"))
    devices = [{"id": gpu["id"], "name": gpu["name"]} for gpu in nvidia_gpus()]
    if not devices:
        raise RuntimeError(Text("probe.noNvidia"))
    return {"version": str(version), "build": f"CUDA {major}", "devices": devices}


def pytorch():
    import torch
    devices = [{"id": "cpu", "name": "CPU"}]
    if torch.cuda.is_available():
        devices += [{"id": f"cuda:{index}", "name": torch.cuda.get_device_name(index)}
                    for index in range(torch.cuda.device_count())]
    return {"version": torch.__version__.split("+")[0],
            "build": f"CUDA {torch.version.cuda}" if torch.version.cuda else "CPU", "devices": devices}


FRAMEWORK_CHECKS = {"ggml": ggml, "pytorch": pytorch}


def check(backend):
    try:
        framework = {"state": "ready", **FRAMEWORK_CHECKS[backend.framework]()}
    except ModuleNotFoundError as exc:
        framework = {"state": "unavailable", "message": dump(Text("probe.notInstalled", name=exc.name))}
    except Exception as exc:
        framework = {"state": "unavailable", "message": dump(describe(exc))}
    libraries = []
    for library in backend.libraries:
        missing = [module for module in library.modules if importlib.util.find_spec(module) is None]
        versions = [f"{module} {_version(module)}" if len(library.modules) > 1 else _version(module)
                    for module in library.modules if module not in missing and _version(module)]
        libraries.append({"id": library.id, "state": "missing" if missing else "ready",
                          "version": " · ".join(versions), "missing": missing})
    installed = importlib.util.find_spec(backend.module) is not None
    problems = [] if installed else [Text("probe.notInstalled", name=backend.package)]
    if framework["state"] != "ready":
        problems.append(Text("probe.frameworkUnavailable"))
    required = [library.label for library, report in zip(backend.libraries, libraries)
                if not library.languages and report["state"] != "ready"]
    if required:
        problems.append(Text("probe.missingLibraries", libraries=Joined(required)))
    return {
        "python": sys.executable,
        "backend": {"state": "unavailable" if problems else "ready", "version": _version(backend.package) or "",
                    "installed": installed, "message": dump(Joined(problems, "clauses")) if problems else ""},
        "framework": framework, "libraries": libraries,
    }


def main():
    from .catalog import BACKENDS
    print(json.dumps(check(BACKENDS[sys.argv[1]]), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
