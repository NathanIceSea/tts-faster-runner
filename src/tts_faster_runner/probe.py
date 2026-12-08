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
    """The NVIDIA graphics cards with their compute capability, which decides the builds that run on them.
    A driver too old to report it is asked again without it; its cards then have no capability."""
    for fields in ("index,name,memory.total,driver_version,compute_cap", "index,name,memory.total,driver_version"):
        gpus = []
        for line in _run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"]).splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) == fields.count(",") + 1 and parts[0].isdigit():
                index, name, memory, driver, *capability = parts
                gpus.append({"id": f"cuda:{index}", "name": name,
                             "memory": round(int(memory) / 1024) if memory.isdigit() else None, "driver": driver,
                             "capability": capability[0] if capability and re.fullmatch(r"\d+\.\d+", capability[0])
                             else None})
        if gpus:
            return gpus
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
    """CPU always; a graphics card only when this build carries code for its architecture. PyTorch counts a card
    whose architecture it lacks as available, then fails on it, so the card is checked the way PyTorch's own
    warning checks it: the build must hold machine code of the card's major compute capability."""
    import torch
    devices = [{"id": "cpu", "name": "CPU"}]
    if torch.cuda.is_available():
        majors = {int(arch[3:]) // 10 for arch in torch.cuda.get_arch_list() if re.fullmatch(r"sm_\d+", arch)}
        devices += [{"id": f"cuda:{index}", "name": torch.cuda.get_device_name(index)}
                    for index in range(torch.cuda.device_count())
                    if torch.cuda.get_device_capability(index)[0] in majors]
    return {"version": torch.__version__.split("+")[0],
            "build": f"CUDA {torch.version.cuda}" if torch.version.cuda else "CPU", "devices": devices}


FRAMEWORK_CHECKS = {"ggml": ggml, "pytorch": pytorch}


def check(backend):
    try:
        framework = {"state": "ready", **FRAMEWORK_CHECKS[backend.framework]()}
    except ModuleNotFoundError as exc:
        framework = {"state": "unavailable", "installed": False, "message": dump(Text("probe.notInstalled", name=exc.name))}
    except Exception as exc:
        framework = {"state": "unavailable", "message": dump(describe(exc))}
    libraries = []
    for library in backend.libraries:
        missing = [module for module in library.modules if importlib.util.find_spec(module) is None]
        versions = [f"{module} {_version(module)}" if len(library.modules) > 1 else _version(module)
                    for module in library.modules if module not in missing and _version(module)]
        state = "missing" if missing else "ready"
        if state == "ready" and library.version and _version(library.modules[0]) != library.version:
            state = "incompatible"
        libraries.append({"id": library.id, "state": state, "version": " · ".join(versions), "missing": missing})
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
    too_new = bool(not installed and backend.python_below and sys.version_info[:2] >= backend.python_below)
    if too_new:
        # The missing pieces follow from the Python version, which is the one fact to report.
        major, minor = backend.python_below
        problems = [Text("probe.pythonTooNew", version="{}.{}".format(*sys.version_info[:2]), needs=f"{major}.{minor - 1}")]
    return {
        "python_too_new": too_new,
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
