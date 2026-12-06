"""Report whether one backend can run here. Runs in the backend's own Python and prints one JSON line."""
import importlib.metadata as metadata
import importlib.util
import json
import os
import subprocess
import sys


def nvidia_gpus():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
    except (OSError, subprocess.TimeoutExpired):
        return [], None
    gpus, driver = [], None
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 4 and parts[0].isdigit():
            index, name, memory, driver = parts
            size = f"，{round(int(memory) / 1024)} GB" if memory.isdigit() else ""
            gpus.append({"id": f"cuda:{index}", "name": f"{name}（cuda:{index}{size}）"})
    return gpus, driver


def qwentts():
    from qwentts_cpp import QwenLibrary
    QwenLibrary()
    gpus, driver = nvidia_gpus()
    if not gpus:
        raise RuntimeError("没有检测到 NVIDIA 显卡。")
    return {"version": metadata.version("realtimetts-qwen-native"), "devices": gpus,
            "notes": [f"NVIDIA 驱动 {driver}"] if driver else []}


def pytorch():
    import torch
    missing = [name for name in ("kokoro", "misaki") if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError("缺少 " + "、".join(missing) + "。")
    devices = [{"id": "cpu", "name": "CPU"}]
    notes = []
    if torch.cuda.is_available():
        devices += [{"id": f"cuda:{index}", "name": f"{torch.cuda.get_device_name(index)}（cuda:{index}）"}
                    for index in range(torch.cuda.device_count())]
    else:
        notes.append("当前 PyTorch 不支持 CUDA，只能使用 CPU。")
    if importlib.util.find_spec("en_core_web_sm") is None:
        notes.append("未安装 spaCy 英语模型 en_core_web_sm，美式英语和英式英语无法分词。")
    return {"version": f"{torch.__version__} · Kokoro {metadata.version('kokoro')}", "devices": devices, "notes": notes}


def main():
    try:
        report = {"state": "ready", **{"qwentts": qwentts, "pytorch": pytorch}[sys.argv[1]]()}
    except ModuleNotFoundError as exc:
        report = {"state": "unavailable", "message": f"未安装 {exc.name}。"}
    except Exception as exc:
        report = {"state": "unavailable", "message": str(exc) or type(exc).__name__}
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
