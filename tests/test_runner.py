import contextlib
import io
import json
from pathlib import Path
import re
import signal
import socket
import struct
import subprocess
import sys
import threading
import types
import wave

from fastapi.testclient import TestClient
import numpy as np
import pytest

from tts_faster_runner import __version__, cli, inference, messages, probe as probes, service, verify
from tts_faster_runner.api import admin_cookie, create_app
from tts_faster_runner.audio import RATE, pcm16, wav_bytes
from tts_faster_runner.catalog import BACKENDS, FileSpec, MODELS, Model, torch_cuda_build as catalog_build
from tts_faster_runner.config import Settings
from tts_faster_runner.inference import RollingLog
from tts_faster_runner.messages import Text
from tts_faster_runner.service import Runner, partial_name
from tts_faster_runner.text import plan_text
from tts_faster_runner.worker import QwenTorch, token_phonemes

BASE_Q8 = "qwen3-tts-12hz-0.6b-base-gguf-q8_0"
LARGE_Q8 = "qwen3-tts-12hz-1.7b-base-gguf-q8_0"
PRESET_Q8 = "qwen3-tts-12hz-0.6b-customvoice-gguf-q8_0"
DESIGN_Q8 = "qwen3-tts-12hz-1.7b-voicedesign-gguf-q8_0"
GPU0 = "GPU-00000000-aaaa-bbbb-cccc-000000000000"
GPU1 = "GPU-11111111-aaaa-bbbb-cccc-111111111111"
CUDA = {"backend": "qwentts", "device": GPU0}


class StubAudio:
    def __init__(self):
        self.requests = []

    def configure(self, backend, view):
        pass

    def synthesize(self, runtime, request):
        self.requests.append((runtime, request))
        return np.sin(np.arange(RATE, dtype=np.float32) * 0.08) / 4

    def loaded(self):
        return {}

    def release(self, model_id):
        self.released = model_id

    def close(self):
        pass


def probe(backend):
    devices = [{"id": GPU0, "target": "cuda:0"}] if backend == "qwentts" else [{"id": "cpu", "name": "CPU"}]
    return {"python": "python", "backend": {"state": "ready", "version": "test", "installed": True},
            "framework": {"state": "ready", "version": "1", "build": "test", "devices": devices},
            "libraries": [{"state": "ready"} for _ in BACKENDS[backend].libraries]}


TURING = {"id": GPU0, "index": 0, "name": "RTX 2080", "memory": 8, "driver": "1", "capability": "7.5", "cuda": "13.5"}


def hardware(*gpus):
    return {"cpu": {"name": "CPU", "threads": 8}, "gpus": list(gpus or [TURING])}


def gguf(path, metadata):
    """Write a minimal GGUF file with a single float. A string array checks that the reader skips arrays."""
    def text(value):
        data = value.encode()
        return struct.pack("<Q", len(data)) + data
    items = list(metadata.items()) + [("tokenizer.ggml.tokens", ["a", "bc"])]
    with open(path, "wb") as stream:
        stream.write(b"GGUF" + struct.pack("<IQQ", 3, 1, len(items)))
        for key, value in items:
            stream.write(text(key))
            if isinstance(value, list):
                stream.write(struct.pack("<IIQ", 9, 8, len(value)) + b"".join(text(item) for item in value))
            else:
                stream.write(struct.pack("<I", 8) + text(value))
        stream.write(text("test") + struct.pack("<IQIQ", 1, 1, 0, 0))
        stream.write(bytes(-stream.tell() % 32) + bytes(4))


def qwen_files(directory, model_id):
    directory.mkdir(parents=True, exist_ok=True)
    for spec in MODELS[model_id].files:
        gguf(directory / spec.path, dict(spec.expect))


@pytest.fixture
def server(tmp_path):
    inference = StubAudio()
    runner = Runner(Settings.read(tmp_path / "data"), inference, probe, hardware)
    runner.detect(wait=True)
    client = TestClient(create_app(runner, admin=True), base_url="http://127.0.0.1:17800",
                        headers={"Accept-Language": "zh"})
    # The admin page is opened through the printed link, which trades the token for a cookie.
    client.get("/?token=" + runner.settings.admin_token())
    # The client API, on its own port.
    client.public = TestClient(create_app(runner), base_url="http://127.0.0.1:17801", headers={"Accept-Language": "zh"})
    try:
        yield client, runner, inference
    finally:
        runner.close()


def ok(result):
    assert result.is_success, result.text
    return result.json() if result.content else None


def wav_sample(seconds=1.0):
    return wav_bytes(pcm16(np.zeros(int(RATE * seconds), dtype=np.float32)))


def upload(client, name="参考音", transcript="今天晴天。"):
    return ok(client.post("/admin/api/samples", files={"file": ("ref.wav", wav_sample(), "audio/wav")},
                          data={"name": name, "transcript": transcript, "note": "安静房间录制"}))


def models_by_state(client):
    return {model["id"]: model["status"]["state"] for model in ok(client.get("/admin/api/state"))["models"]}


def test_local_files_are_recognised_by_metadata(server, tmp_path):
    client, _, _ = server
    weights = tmp_path / "weights"
    for model_id in (BASE_Q8, LARGE_Q8, PRESET_Q8):
        qwen_files(weights / "qwen", model_id)
    # A Q4_K_M talker without its tokenizer is not a usable model.
    q4 = MODELS["qwen3-tts-12hz-0.6b-base-gguf-q4_k_m"].files[0]
    gguf(weights / "qwen" / q4.path, dict(q4.expect))
    found = ok(client.post("/admin/api/scan", json={"path": str(weights)}))["models"]
    assert {item["model_id"] for item in found} == {BASE_Q8, LARGE_Q8, PRESET_Q8}
    assert ok(client.post("/admin/api/scan/apply", json={"path": str(weights), "model_ids": [BASE_Q8, LARGE_Q8]})) == {"count": 2}
    states = models_by_state(client)
    assert states[BASE_Q8] == states[LARGE_Q8] == "specified" and states[PRESET_Q8] == "absent"

    # Metadata decides identity: a renamed Q8_0 file is still the Q8_0 model, never the Q4_K_M one.
    renamed = tmp_path / "renamed"
    qwen_files(renamed, PRESET_Q8)
    (renamed / MODELS[PRESET_Q8].files[0].path).rename(renamed / "talker.gguf")
    ok(client.put(f"/admin/api/models/{PRESET_Q8}/location", json={"path": str(renamed / "talker.gguf")}))
    wrong = client.put("/admin/api/models/qwen3-tts-12hz-0.6b-customvoice-gguf-q4_k_m/location",
                       json={"path": str(renamed)})
    assert wrong.status_code == 400 and "Q4_K_M" in wrong.json()["error"]["message"]

    (renamed / "talker.gguf").unlink()
    assert models_by_state(client)[PRESET_Q8] == "missing"
    ok(client.delete(f"/admin/api/models/{PRESET_Q8}/location"))
    assert models_by_state(client)[PRESET_Q8] == "absent"


def register(client, tmp_path, *model_ids):
    directory = tmp_path / "weights"
    for model_id in model_ids:
        qwen_files(directory, model_id)
    ok(client.post("/admin/api/scan/apply", json={"path": str(directory), "model_ids": list(model_ids)}))


def test_voice_generation_and_sample_flow(server, tmp_path):
    client, runner, inference = server
    register(client, tmp_path, BASE_Q8, LARGE_Q8, PRESET_Q8, DESIGN_Q8)

    design = ok(client.post("/admin/api/voices", json={
        "name": "电台", "model_id": DESIGN_Q8, "runtime": CUDA,
        "params": {"language": "Chinese", "instructions": "温和的中年男声"},
    }))
    rejected = client.post("/admin/api/voices", json={
        "name": "错误", "model_id": DESIGN_Q8, "runtime": CUDA, "params": {"language": "z", "instructions": "x"},
    })
    assert rejected.status_code == 400
    rejected = client.post("/admin/api/voices", json={
        "name": "错误", "model_id": BASE_Q8, "runtime": CUDA, "params": {"language": "Chinese", "instructions": "x"},
    })
    assert "声音描述" in rejected.json()["error"]["message"]

    # Generations render any configuration, saved as a voice or not, and record only the configuration.
    # They stay temporary until saved; the saved sample keeps the configuration, enough to become a voice again.
    config = {key: design[key] for key in ("model_id", "runtime", "params")}
    first = ok(client.post("/admin/api/generations", json=config | {"input": "清晨，山谷里响起了钟声。"}))
    tuned = config | {"params": design["params"] | {"instructions": "沙哑的老人声音"}}
    second = ok(client.post("/admin/api/generations", json=tuned | {"input": "第二次。"}))
    assert not {"voice_id", "voice_name", "edited"} & set(first) and second["params"]["instructions"] == "沙哑的老人声音"
    assert inference.requests[-1][1]["params"]["instructions"] == "沙哑的老人声音"
    assert inference.requests[-1][1]["seed"] == second["seed"]
    assert ok(client.get("/admin/api/state"))["samples"] == []
    ok(client.delete(f"/admin/api/generations/{second['id']}"))
    sample = ok(client.post(f"/admin/api/generations/{first['id']}/save",
                            json={"name": "设计结果", "transcript": first["text"], "note": ""}))
    origin = sample["origin"]
    assert sample["source"] == "generated" and not {"voice_id", "voice_name", "edited"} & set(origin)
    assert origin["model_id"] == DESIGN_Q8 and origin["seed"] == first["seed"]
    assert origin["sample_name"] is None and origin["created_at"] == first["created_at"]
    assert client.get(f"/admin/api/samples/{sample['id']}/audio").content.startswith(b"RIFF")
    again = ok(client.post("/admin/api/voices", json={"name": "设计结果", **{key: origin[key] for key in config}}))
    assert again["params"] == design["params"]
    ok(client.delete(f"/admin/api/voices/{again['id']}"))

    clone = {"name": "克隆", "model_id": BASE_Q8, "runtime": CUDA,
             "params": {"language": "Chinese", "sample_id": sample["id"], "speaker_only": False}}
    small = ok(client.post("/admin/api/voices", json=clone))
    large = ok(client.post("/admin/api/voices", json=clone | {"name": "克隆大", "model_id": LARGE_Q8}))
    listed = ok(client.public.get("/v1/audio/voices"))["data"]
    assert {voice["id"] for voice in listed} == {design["id"], small["id"], large["id"]}
    assert next(v for v in listed if v["id"] == small["id"])["language_name"] == "汉语"
    preview = {model["id"]: model["sample_texts"] for model in ok(client.get("/admin/api/state"))["models"]}
    assert preview[BASE_Q8]["Chinese"].startswith("清晨") and set(preview[BASE_Q8]) == {
        value for value, _ in MODELS[BASE_Q8].param("language").options}
    assert set(preview["kokoro-v1.0-pth-fp32"]) == {"z", "a", "b"}

    speech = {"model": "tts-1", "input": "窗外的风轻了。", "voice": {"id": large["id"]}, "response_format": "wav"}
    result = client.public.post("/v1/audio/speech", json=speech | {"speed": 2})
    assert result.headers["content-type"] == "audio/wav"
    with wave.open(io.BytesIO(result.content)) as audio:
        assert audio.getframerate() == RATE and audio.getnframes() == RATE // 2
    runtime, request = inference.requests[-1]
    assert runtime["model_id"] == LARGE_Q8 and runtime["device"] == GPU0
    assert request["sample"]["transcript"] == first["text"] and "sample_id" not in request["params"]
    assert client.public.post("/v1/audio/speech", json=speech | {"response_format": "mp3"}).headers["content-type"] == "audio/mpeg"
    assert client.public.post("/v1/audio/speech", json=speech | {"model": BASE_Q8}).json()["error"]["code"] == "model_mismatch"
    override = client.public.post("/v1/audio/speech", json=speech | {"model": LARGE_Q8, "instructions": "快一点"})
    assert override.json()["error"]["code"] == "unsupported_parameter"
    assert {item["id"] for item in ok(client.public.get("/v1/models"))["data"]} == {BASE_Q8, LARGE_Q8, PRESET_Q8, DESIGN_Q8, "tts-1"}

    assert client.delete(f"/admin/api/samples/{sample['id']}").status_code == 409
    blank = client.put(f"/admin/api/samples/{sample['id']}", json={"name": "设计结果", "transcript": "", "note": ""})
    assert blank.status_code == 409
    ok(client.put(f"/admin/api/voices/{small['id']}", json=clone | {"params": clone["params"] | {"speaker_only": True}}))
    ok(client.put(f"/admin/api/voices/{large['id']}", json={"name": "改用描述", "model_id": DESIGN_Q8, "runtime": CUDA,
                                                          "params": {"language": "English", "instructions": "calm"}}))
    ok(client.put(f"/admin/api/samples/{sample['id']}", json={"name": "设计结果", "transcript": "", "note": "只取音色"}))


def test_unavailable_voices_are_hidden_from_clients(server, tmp_path):
    client, runner, _ = server
    register(client, tmp_path, PRESET_Q8)
    voice = ok(client.post("/admin/api/voices", json={
        "name": "内置", "model_id": PRESET_Q8, "runtime": CUDA, "params": {"language": "English", "speaker": "ryan"},
    }))
    assert [item["id"] for item in ok(client.public.get("/v1/audio/voices"))["data"]] == [voice["id"]]
    ready = runner.backends["qwentts"]
    runner.backends["qwentts"] = ready | {"unavailable_languages": {"English": "en-core-web-sm"},
                                          "libraries": [{"id": "en-core-web-sm", "label": "spaCy 英语模型"}]}
    assert ok(client.get("/admin/api/state"))["voices"][0]["problem"] == "英语需要 spaCy 英语模型"
    runner.backends["qwentts"] = ready | {"devices": []}
    state = ok(client.get("/admin/api/state"))
    assert state["voices"][0]["problem"] == "qwentts.cpp 无法使用 RTX 2080 (GPU 0)"
    assert ok(client.public.get("/v1/audio/voices"))["data"] == []
    for spec in MODELS[PRESET_Q8].files:
        (tmp_path / "weights" / spec.path).unlink()
    assert ok(client.get("/admin/api/state"))["voices"][0]["problem"] == "模型文件失效"
    assert client.public.post("/v1/audio/speech", json={"model": "tts-1", "input": "你好", "voice": voice["id"]}).status_code == 409


def test_removed_card_is_distinct_from_an_unusable_card_and_keeps_its_binding(server, tmp_path):
    client, runner, _ = server
    register(client, tmp_path, PRESET_Q8)
    config = {"name": "内置", "model_id": PRESET_Q8, "runtime": CUDA,
              "params": {"language": "English", "speaker": "ryan"}}
    voice = ok(client.post("/admin/api/voices", json=config))
    # A different physical card now occupies GPU 0. The old binding must not follow the number.
    runner.check_hardware = lambda: hardware(TURING | {"id": GPU1})
    runner.detect(wait=True)
    for language, reason in (("zh", "找不到设备"), ("en", "Device not found")):
        state = ok(client.get("/admin/api/state", headers={"Accept-Language": language}))
        assert state["voices"][0]["problem"] == reason
        assert state["voices"][0]["runtime"] == CUDA
    assert ok(client.public.get("/v1/audio/voices"))["data"] == []
    refused = client.put("/admin/api/voices/" + voice["id"], json=config)
    assert refused.status_code == 400 and refused.json()["error"]["message"] == "找不到设备"
    runner.check_hardware = hardware
    runner.detect(wait=True)
    assert ok(client.get("/admin/api/state"))["voices"][0]["problem"] is None


def test_environment_is_reported_layer_by_layer(server, monkeypatch):
    _, runner, _ = server
    monkeypatch.setattr(service, "WINDOWS", True)
    libraries = [{"state": "missing", "missing": ["en_core_web_sm"]} if library.id == "en-core-web-sm"
                 else {"state": "ready"} for library in BACKENDS["kokoro"].libraries]
    view = service.environment_view("kokoro", {
        "python": "C:/py/python.exe", "backend": {"state": "ready", "version": "0.9.4", "installed": True},
        "framework": {"state": "ready", "version": "2.15.0", "build": "CPU", "devices": [{"id": "cpu", "name": "CPU"}]},
        "libraries": libraries}, "unused", hardware())
    assert view["framework"]["label"] == "PyTorch" and view["devices"] == [{"id": "cpu", "name": "CPU"}]
    # The CPU build cannot reach the card: switching to the CUDA build the driver supports is offered.
    assert view["framework"]["unusable"] == [{"id": GPU0, "index": 0, "name": "RTX 2080"}] and view["framework"]["unusable_reason"] == ""
    assert [option["command"] for option in view["framework"]["install"]] == [
        "& 'C:/py/python.exe' -m pip uninstall -y torch; "
        "& 'C:/py/python.exe' -m pip install torch --index-url https://download.pytorch.org/whl/cu134"]
    # A missing optional library blocks only the languages it serves, not the backend.
    assert view["state"] == "ready" and view["unavailable_languages"] == {"a": "en-core-web-sm", "b": "en-core-web-sm"}
    spacy = next(library for library in view["libraries"] if library["id"] == "en-core-web-sm")
    assert spacy["install"] == "& 'C:/py/python.exe' -m spacy download en_core_web_sm" and view["install"] == ""

    absent = service.environment_view("qwentts", {"backend": {"state": "unavailable", "installed": False}}, "C:/py.exe",
                                      hardware())
    assert absent["install"] == "& 'C:/py.exe' -m pip install \"realtimetts-qwen-native[cuda12]==0.2.3\""
    assert absent["devices"] == [] and absent["framework"]["state"] == "unavailable"
    state = runner.state()
    assert state["hardware"]["cpu"]["threads"] == 8 and state["backends"]["kokoro"]["framework"]["id"] == "pytorch"
    assert ok(server[0].get("/admin/api/state"))["service"]["version"] == __version__


def test_deleting_a_download_keeps_shared_files(server, monkeypatch):
    client, runner, _ = server
    shared = FileSpec("codec", "codec.bin", 3)
    first = Model("first", MODELS[BASE_Q8].family, "A", "gguf", "Q8_0", "repo/x", "rev",
                  (FileSpec("talker", "a.bin", 3), shared), ("qwentts",), MODELS[BASE_Q8].params, "qwen", 270)
    second = Model("second", MODELS[BASE_Q8].family, "B", "gguf", "Q8_0", "repo/x", "rev",
                   (FileSpec("talker", "b.bin", 3), shared), ("qwentts",), MODELS[BASE_Q8].params, "qwen", 270)
    monkeypatch.setattr(service, "MODELS", {"first": first, "second": second})
    directory = runner._download_dir(first)
    directory.mkdir(parents=True)
    for name in ("a.bin", "b.bin", "codec.bin"):
        (directory / name).write_bytes(b"abc")
    with runner.db.connect(write=True) as db:
        runner.db.mark_downloaded("first", db)
        runner.db.mark_downloaded("second", db)
    assert set(models_by_state(client).values()) == {"downloaded"}
    (directory / "a.bin").write_bytes(b"ab")
    assert models_by_state(client) == {"first": "damaged", "second": "downloaded"}
    ok(client.delete("/admin/api/models/first/files"))
    assert not (directory / "a.bin").exists() and (directory / "codec.bin").exists()
    ok(client.delete("/admin/api/models/second/files"))
    assert not any(directory.iterdir())
    assert set(models_by_state(client).values()) == {"absent"}


def test_logs_stay_bounded_and_only_failed_downloads_keep_one(server, tmp_path):
    client, runner, _ = server
    log = RollingLog(tmp_path / "worker.log", limit=100)
    for index in range(30):
        log.write(f"line {index:03}\n")
    log.close()
    assert (tmp_path / "worker.log.1").stat().st_size >= 100 and (tmp_path / "worker.log").stat().st_size < 100
    assert (tmp_path / "worker.log").read_text(encoding="utf-8").endswith("line 029\n")

    root = runner.settings.root
    with runner.db.connect(write=True) as db:
        runner.db.mark_downloaded(BASE_Q8, db)
    (root / f"download-{BASE_Q8}.log").write_text("done", encoding="utf-8")
    (root / "download-failed.log").write_text("HTTP 503", encoding="utf-8")
    (root / "worker-cpu.log").write_text("busy", encoding="utf-8")
    Runner(runner.settings, StubAudio(), probe, hardware).close()
    assert not (root / f"download-{BASE_Q8}.log").exists()

    logs = {item["name"]: item["deletable"] for item in ok(client.get("/admin/api/state"))["logs"]}
    assert logs == {"download-failed.log": True, "worker-cpu.log": False}
    assert client.delete("/admin/api/logs/worker-cpu.log").status_code == 409
    ok(client.delete("/admin/api/logs/download-failed.log"))
    assert not (root / "download-failed.log").exists()
    ok(client.delete("/admin/api/logs/download-failed.log"))
    assert client.delete("/admin/api/logs/runner.sqlite3").status_code == 404


def test_each_port_serves_only_its_own_side(server):
    client, runner, _ = server
    assert client.get("/v1/models").status_code == 404 and client.get("/health").status_code == 200
    with TestClient(create_app(runner), base_url="http://127.0.0.1:17801") as public:
        assert public.get("/health").json() == {"status": "ok"}
        assert public.get("/admin/api/state").status_code == 404
        assert public.get("/").status_code == 404


def test_admin_checks_browser_origin(server):
    client, _, _ = server
    assert client.get("/admin/api/state", headers={"Host": "other.example"}).status_code == 400
    assert client.get("/admin/api/state", headers={"Origin": "https://other.example"}).status_code == 403
    assert client.get("/admin/api/state", headers={"Origin": str(client.base_url)}).status_code == 200


def test_admin_needs_the_token_and_clients_do_not(server):
    _, runner, _ = server
    token = runner.settings.admin_token()
    stranger = TestClient(create_app(runner, admin=True), base_url="http://127.0.0.1:17800")
    assert stranger.get("/health").status_code == 200 and stranger.get("/v1/models").status_code == 404
    client_app = TestClient(create_app(runner), base_url="http://127.0.0.1:17801")
    assert client_app.get("/v1/models").status_code == 200
    assert stranger.get("/admin/api/state").json()["error"]["code"] == "unauthorized"
    assert stranger.get("/js/main.js").status_code == 401
    # Without the token the browser gets a page that says how to get in, styled like the admin page.
    gate = stranger.get("/", headers={"Accept-Language": "zh"})
    assert gate.status_code == 401 and "需要管理令牌" in gate.text and "/?token=…" in gate.text
    assert stranger.get("/style.css").status_code == stranger.get("/theme.js").status_code == 200
    wrong = stranger.get("/?token=wrong", headers={"Accept-Language": "en"})
    assert wrong.status_code == 401 and "has been replaced" in wrong.text and 'lang="en"' in wrong.text
    assert stranger.get("/?token=非ASCII").status_code == 401
    # The printed link trades the token for a cookie and leaves an address without it.
    opened = stranger.get("/?token=" + token, follow_redirects=False)
    assert opened.status_code == 303 and opened.headers["location"] == "/"
    assert stranger.cookies.get(admin_cookie(runner.settings)) == token
    assert stranger.get("/admin/api/state").status_code == 200 and stranger.get("/").status_code == 200
    # The token outlives a restart, so an open page keeps working.
    assert Settings.read(runner.settings.root).admin_token() == token


def test_messages_follow_the_request_language_and_data_does_not(server, tmp_path):
    client, runner, _ = server
    register(client, tmp_path, PRESET_Q8)
    voice = ok(client.post("/admin/api/voices", json={
        "name": "内置", "model_id": PRESET_Q8, "runtime": CUDA, "params": {"language": "English", "speaker": "ryan"},
    }))
    runner.backends["qwentts"] = runner.backends["qwentts"] | {"devices": []}
    english = {"Accept-Language": "en-US,en;q=0.9"}
    state = {language: ok(client.get("/admin/api/state", headers={"Accept-Language": language})) for language in ("zh", "en")}
    assert state["zh"]["voices"][0]["problem"] == "qwentts.cpp 无法使用 RTX 2080 (GPU 0)"
    assert state["en"]["voices"][0]["problem"] == "qwentts.cpp cannot use RTX 2080 (GPU 0)"
    assert state["zh"]["voices"][0]["params"] == state["en"]["voices"][0]["params"] == voice["params"]
    model = {language: next(m for m in state[language]["models"] if m["id"] == PRESET_Q8) for language in state}
    assert [p["label"] for p in model["zh"]["params"]] == ["语言", "内置音色"]
    assert [p["label"] for p in model["en"]["params"]] == ["Language", "Built-in speaker"]
    assert model["en"]["params"][0]["options"][0] == {"value": "Chinese", "label": "Chinese"}
    refused = client.public.post("/v1/audio/speech", headers=english, json={"model": "tts-1", "input": "Hi", "voice": voice["id"]})
    assert refused.status_code == 409 and refused.json()["error"]["message"] == (
        "This voice is unavailable: qwentts.cpp cannot use RTX 2080 (GPU 0)")
    wrong = client.post("/admin/api/voices", headers=english, json={"name": "x", "model_id": "nothing", "runtime": CUDA,
                                                                     "params": {}})
    assert wrong.json()["error"]["message"] == "Model not found."
    assert messages.negotiate("fr-FR, zh-CN;q=0.5, en;q=0.4", "en") == "zh"
    assert messages.negotiate("", "zh") == "zh" and messages.negotiate("de", "en") == "en"


def test_message_catalog_is_complete():
    assert all(len(pair) == 2 and all(pair) for pair in messages.PAIRS.values())
    source = Path(service.__file__).parent
    used = set()
    for path in source.glob("*.py"):
        code = path.read_text(encoding="utf-8")
        # Literal keys; keys built from a prefix ("param." + key) are covered through the catalog below.
        used.update(re.findall(r'Text\(\s*"([\w.-]*\w)"', code) + re.findall(r'else "([a-z]+\.[A-Za-z]+)"\)', code))
    for model in MODELS.values():
        for param in model.params:
            used.add(param.label.key)
            used.update(label.key for _, label in param.options)
            used.update(text.key for text in (param.help, param.placeholder) if text)
        used.update("fileRole." + spec.role for spec in model.files)
        used.update("fact." + key for spec in model.files for key, _ in spec.expect if key != "sha256")
    assert used and not used - set(messages.PAIRS)


def test_generations_take_a_seed_and_save_in_one_step(server, tmp_path, monkeypatch):
    client, runner, inference = server
    register(client, tmp_path, DESIGN_Q8)
    config = {"model_id": DESIGN_Q8, "runtime": CUDA, "params": {"language": "Chinese", "instructions": "温和"}}
    fixed = ok(client.post("/admin/api/generations", json=config | {"input": "你好。", "seed": 1234}))
    assert fixed["seed"] == 1234 and inference.requests[-1][1]["seed"] == 1234 and fixed["saveable"]
    assert client.post("/admin/api/generations", json=config | {"input": "你好。", "seed": -1}).status_code == 400
    sample = ok(client.post(f"/admin/api/generations/{fixed['id']}/save", json={"name": "一", "transcript": "", "note": ""}))
    assert sample["origin"]["seed"] == 1234 and "saveable" not in sample["origin"]
    assert ok(client.get("/admin/api/state"))["generations"] == []
    assert client.post(f"/admin/api/generations/{fixed['id']}/save", json={"name": "二", "transcript": "", "note": ""}).status_code == 404

    # Longer than a sample may be: it can be heard, but the record says it cannot be kept.
    monkeypatch.setattr(inference, "synthesize", lambda runtime, request: np.zeros(RATE * 121, dtype=np.float32))
    long = ok(client.post("/admin/api/generations", json=config | {"input": "很长。"}))
    assert not long["saveable"]

    # Discarding takes the file name from the record: an id that is a path deletes nothing.
    outside = runner.settings.root / "keep.wav"
    outside.write_bytes(b"RIFF")
    for key in ("..%5Ckeep", "..%2Fkeep", "C:%5Ckeep"):
        client.delete(f"/admin/api/generations/{key}")
    assert outside.exists()


def test_configurations_are_checked_by_type_and_by_detected_devices(server, tmp_path):
    client, runner, _ = server
    register(client, tmp_path, BASE_Q8, DESIGN_Q8)
    sample = upload(client)
    base = {"name": "克隆", "model_id": BASE_Q8, "runtime": CUDA,
            "params": {"language": "Chinese", "sample_id": sample["id"], "speaker_only": "false"}}
    assert client.post("/admin/api/voices", json=base).status_code == 400
    assert client.post("/admin/api/voices", json=base | {"params": base["params"] | {"language": ["Chinese"]}}).status_code == 400
    assert client.post("/admin/api/voices", json=base | {"runtime": {"backend": "qwentts", "device": "cuda:7"}}).status_code == 400
    assert client.post("/admin/api/voices", json=base | {"runtime": {"backend": "qwentts", "device": "cpu"}}).status_code == 400
    design = {"model_id": DESIGN_Q8, "runtime": CUDA, "params": {"language": "Chinese", "instructions": "x" * 4097}}
    assert client.post("/admin/api/generations", json=design | {"input": "你好"}).status_code == 400
    # A configuration that is valid but cannot run now is refused with the reason, as client calls are.
    runner.backends["qwentts"] = runner.backends["qwentts"] | {"unavailable_languages": {"Chinese": "numpy"}}
    design["params"]["instructions"] = "温和"
    refused = client.post("/admin/api/generations", json=design | {"input": "你好"})
    assert refused.status_code == 409 and refused.json()["error"]["message"] == "这份配置暂时无法生成：汉语需要 NumPy"


def test_deleting_model_files_lets_go_of_them_first(server, monkeypatch):
    client, runner, inference = server
    model = Model("only", MODELS[BASE_Q8].family, "A", "gguf", "Q8_0", "repo/x", "rev",
                  (FileSpec("talker", "a.bin", 3), FileSpec("codec", "c.gguf", 3)), ("qwentts",),
                  MODELS[BASE_Q8].params, "qwen", 270)
    monkeypatch.setattr(service, "MODELS", {"only": model})
    directory = runner._download_dir(model)
    directory.mkdir(parents=True)
    (directory / "a.bin").write_bytes(b"abc")
    (directory / "c.gguf").mkdir()  # Stands for a file that cannot be deleted.
    with runner.db.connect(write=True) as db:
        runner.db.mark_downloaded("only", db)
    failed = client.delete("/admin/api/models/only/files")
    assert failed.status_code == 409 and inference.released == "only"
    with runner.db.connect() as db:
        assert "only" in runner.db.downloaded(db)
    (directory / "c.gguf").rmdir()
    ok(client.delete("/admin/api/models/only/files"))
    with runner.db.connect() as db:
        assert "only" not in runner.db.downloaded(db)


def test_a_download_always_ends(server, monkeypatch):
    _, runner, _ = server
    model = MODELS[BASE_Q8]

    class Finished:
        def wait(self):
            return 0

        def terminate(self):
            pass

    def broken(spec, path):
        raise RuntimeError("disk gone")

    monkeypatch.setattr(service, "check", broken)
    process = Finished()
    runner.downloads[model.id] = {"state": "running", "process": process}
    runner._finish_download(model, process, runner._download_log(model.id))
    job = runner.downloads[model.id]
    assert job["state"] == "failed" and "disk gone" in messages.render(job["message"], "en")

    # A newer job is never overwritten by an older one finishing.
    newer = Finished()
    runner.downloads[model.id] = {"state": "running", "process": newer}
    runner._finish_download(model, process, runner._download_log(model.id))
    assert runner.downloads[model.id]["process"] is newer


def test_progress_counts_only_the_models_own_files(server):
    _, runner, _ = server
    small, large = MODELS[BASE_Q8], MODELS[LARGE_Q8]
    cache = runner._download_dir(small) / ".cache" / "huggingface" / "download"
    cache.mkdir(parents=True)
    (cache / f"{partial_name(large.files[0].path)}.etag.incomplete").write_bytes(b"x" * 4096)
    assert runner._progress(small) == 0
    (cache / f"{partial_name(small.files[0].path)}.etag.incomplete").write_bytes(b"x" * 4096)
    assert runner._progress(small) > 0


def test_a_second_start_leaves_the_running_service_alone(tmp_path, monkeypatch):
    settings = Settings.read(tmp_path / "data")
    with socket.create_server(("127.0.0.1", 0)) as taken:
        settings = Settings.read(tmp_path / "data", port=taken.getsockname()[1])
        monkeypatch.setattr(cli, "Runner", lambda *args: pytest.fail("the data directory was touched"))
        with pytest.raises(OSError):
            cli.serve(settings, False)


def test_ggml_offers_devices_only_with_cuda(monkeypatch):
    class Library:
        version = "1"
        cuda_major = 0

    monkeypatch.setitem(sys.modules, "qwentts_cpp", types.SimpleNamespace(QwenLibrary=Library))
    monkeypatch.setattr(probes, "cuda_ids", lambda: [GPU0])
    with pytest.raises(RuntimeError) as failure:
        probes.ggml()
    assert messages.render(messages.describe(failure.value), "en") == "This GGML build does not support CUDA"
    Library.cuda_major = 12
    assert probes.ggml()["devices"] == [{"id": GPU0, "target": "cuda:0"}]


def test_english_words_without_phonemes_are_left_out():
    token = lambda text, phonemes, whitespace: types.SimpleNamespace(text=text, phonemes=phonemes, whitespace=whitespace)
    tokens = [token("Hello", "həlˈO", " "), token("Zyxq", None, " "), token("world", "wˈɜɹld", "")]
    assert token_phonemes("unused", tokens) == "həlˈO wˈɜɹld"
    assert token_phonemes("kept", []) == "kept"


def test_natural_breaks_preserve_technical_terms():
    value = "她说：“跑了 3.14 公里。”今天要在 https://example.com/a 查看 OpenAI-compatible 调用示例。"
    parts = plan_text(value, 27)
    assert all(0 < len(part) <= 27 for part in parts)
    for term in ("3.14", "example.com/a", "OpenAI-compatible", "。”"):
        assert any(term in part for part in parts)
    assert "".join(parts).replace(" ", "") == value.replace(" ", "")
    # Accented and Cyrillic words stay whole too.
    french = "Les élèves étudiaient attentivement la littérature française contemporaine."
    assert {"élèves", "étudiaient", "littérature", "française"} <= set(" ".join(plan_text(french, 14)).split())
    assert "достопримечательности" in plan_text("Мы осматривали достопримечательности города.", 24)[1]


def test_settings_precedence_and_runtime_python(tmp_path, monkeypatch):
    root = tmp_path / "runner"
    root.mkdir()
    (root / "server.toml").write_text(
        'models_dir = "../weights"\n[server]\nport = 17808\n[runtime_python]\nkokoro = "C:/py/python.exe"\n',
        encoding="utf-8")
    monkeypatch.setenv("TTS_FASTER_RUNNER_DATA_DIR", str(tmp_path / "env"))
    settings = Settings.read(root)
    assert (settings.root, settings.models_dir, settings.port) == (root, tmp_path / "weights", 17808)
    assert settings.runtime_python == {"kokoro": "C:/py/python.exe"}
    assert Settings.read().root == tmp_path / "env"


def test_the_machine_decides_which_backends_are_offered(tmp_path):
    """qwentts.cpp's build runs on Turing cards only: a machine without one is not offered it, and is not even
    checked for it. Its other cards do not count as qwentts.cpp devices."""
    checked = []

    def recording_probe(backend):
        checked.append(backend)
        report = probe(backend)
        if backend == "qwentts":
            report["framework"]["devices"] = [{"id": GPU0, "target": "cuda:0"}, {"id": GPU1, "target": "cuda:1"}]
        return report

    ada = {"id": GPU1, "index": 1, "name": "RTX 4090", "memory": 24, "driver": "1", "capability": "8.9", "cuda": "13.5"}
    for case, (gpus, offered) in enumerate((((TURING, ada), [GPU0]), ((ada,), None), ((), None))):
        checked.clear()
        runner = Runner(Settings.read(tmp_path / f"data-{case}"), StubAudio(), recording_probe,
                        lambda: {"cpu": {}, "gpus": list(gpus)})
        try:
            runner.detect(wait=True)
            backends = runner.state()["backends"]
            assert backends["kokoro"]["state"] == "ready" and "kokoro" in checked
            if offered:
                assert [device["id"] for device in backends["qwentts"]["devices"]] == offered
            else:
                assert backends["qwentts"]["state"] == "unsupported" and "qwentts" not in checked
                assert backends["qwentts"]["message"] == Text("backend.qwentts.requires")
                config = {"model_id": DESIGN_Q8, "runtime": {"backend": "qwentts", "device": GPU1}, "params": {}}
                reason = runner._problem(config, {DESIGN_Q8: {"state": "downloaded"}}, backends, runner.hardware)
                assert reason == (Text("problem.backendUnsupportedHere", backend="qwentts.cpp") if gpus
                                  else Text("problem.deviceMissing"))
        finally:
            runner.close()


def test_pytorch_is_offered_in_both_builds_where_both_run():
    cpu_only = "& 'py' -m pip install torch --index-url https://download.pytorch.org/whl/cpu"
    missing = {"state": "unavailable", "installed": False}
    install, unusable, _ = service.framework_advice("kokoro", missing, [TURING], "& 'py' -m ")
    assert [option["command"] for option in install] == [
        cpu_only, "& 'py' -m pip install torch --index-url https://download.pytorch.org/whl/cu134"]
    assert [option["label"] for option in install] == [Text("framework.pytorch.cpu"), Text("framework.pytorch.cuda")]
    # Without a card, or with a card older than Turing, only the CPU build runs here.
    pascal = TURING | {"capability": "6.1"}
    for gpus in ([], [pascal]):
        install, _, _ = service.framework_advice("kokoro", missing, gpus, "& 'py' -m ")
        assert [option["command"] for option in install] == [cpu_only]
    # Reinstalling a CUDA build cannot fix a hidden card. A CPU-only build can be switched.
    cuda_build = {"state": "ready", "build": "CUDA 12.6", "devices": [{"id": "cpu", "name": "CPU"}]}
    install, unusable, help_text = service.framework_advice("kokoro", cuda_build, [TURING | {"cuda": "12.9"}], "& 'py' -m ")
    assert unusable == [{"id": GPU0, "index": 0, "name": "RTX 2080"}] and help_text == ""
    assert install == []
    install, unusable, help_text = service.framework_advice("kokoro", cuda_build, [TURING | {"cuda": "12.4"}], "& 'py' -m ")
    assert install == [] and help_text == Text("framework.pytorch.driverTooOld")
    # qwentts.cpp installs its own framework.
    assert service.framework_advice("qwentts", missing, [TURING], "& 'py' -m ") == ([], [], "")
    assert [catalog_build(version) for version in ("13.5", "13.2", "13.1", "12.9", "12.6", "12.4", None)] == [
        "cu134", "cu132", "cu130", "cu128", "cu126", None, None]


def test_cards_are_read_with_their_compute_capability(monkeypatch):
    answers = {
        "uuid,name,memory.total,driver_version,compute_cap": f"{GPU0}, NVIDIA GeForce RTX 2080, 8192, 621.24, 7.5\n",
        "uuid,name,memory.total,driver_version": f"{GPU0}, Old Card, 4096, 470.00\n",
    }
    monkeypatch.setattr(probes, "_run", lambda command: answers.get(command[1].split("=", 1)[1], ""))
    assert probes.nvidia_gpus() == [{"id": GPU0, "index": 0, "name": "NVIDIA GeForce RTX 2080", "memory": 8,
                                     "driver": "621.24", "capability": "7.5"}]
    # A driver that cannot report the capability is asked without it.
    answers["uuid,name,memory.total,driver_version,compute_cap"] = "Field \"compute_cap\" is not a valid field\n"
    assert probes.nvidia_gpus() == [{"id": GPU0, "index": 0, "name": "Old Card", "memory": 4, "driver": "470.00",
                                     "capability": None}]


def test_gpu_labels_follow_name_then_uuid_independently_of_driver_and_backend_order(monkeypatch):
    other = "GPU-22222222-aaaa-bbbb-cccc-222222222222"
    rows = [f"{GPU0}, RTX 4090, 24576, 621.24, 8.9", f"{other}, RTX 2080, 8192, 621.24, 7.5",
            f"{GPU1}, RTX 2080, 8192, 621.24, 7.5"]
    monkeypatch.setattr(probes, "_run", lambda command: "\n".join(rows))
    cards = probes.nvidia_gpus()
    rows.reverse()
    assert probes.nvidia_gpus() == cards
    assert [(card["id"], card["index"]) for card in cards] == [(GPU1, 0), (other, 1), (GPU0, 2)]
    report = probe("kokoro")
    report["framework"]["devices"] = [{"id": GPU0, "target": "cuda:0"}, {"id": "cpu", "name": "CPU"},
                                      {"id": other, "target": "cuda:1"}]
    view = service.environment_view("kokoro", report, "python", hardware(*cards))
    assert [device["id"] for device in view["devices"]] == ["cpu", other, GPU0]
    assert [(d["index"], d["target"]) for d in view["devices"][1:]] == [(1, "cuda:1"), (2, "cuda:0")]


def test_pytorch_only_offers_cards_that_execute_a_kernel(monkeypatch):
    # CUDA is visible, but the installed kernels fail on the second card.
    cuda = types.SimpleNamespace(is_available=lambda: True, device_count=lambda: 2,
                                 get_device_properties=lambda i: types.SimpleNamespace(uuid=(GPU1, GPU0)[i][4:]))

    def ones(size, device):
        if device == "cuda:1":
            raise RuntimeError("no kernel image for sm_80")
        return types.SimpleNamespace(add_=lambda n: types.SimpleNamespace(item=lambda: 1 + n))

    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda, ones=ones, __version__="2.6.0+cu126",
                                                                   version=types.SimpleNamespace(cuda="12.6")))
    report = probes.pytorch()
    assert report["devices"] == [{"id": "cpu", "name": "CPU"}, {"id": GPU1, "target": "cuda:0"}]
    assert "sm_80" in report["failures"][0]


def torch_checkpoint(directory, model_id, dtype="BF16"):
    """A PyTorch model folder with the official layout: config facts and a safetensors header, no real weights."""
    for spec in MODELS[model_id].files:
        path = directory / spec.path
        path.parent.mkdir(parents=True, exist_ok=True)
        if spec.path.endswith(".safetensors"):
            length = 2 if spec.role == "weights" else 4
            header = json.dumps({"__metadata__": {"format": "pt"},
                                 "weight": {"dtype": dtype if spec.role == "weights" else "F32", "shape": [1],
                                            "data_offsets": [0, length]}}).encode()
            path.write_bytes(struct.pack("<Q", len(header)) + header + bytes(length))
        elif spec.path.endswith(".json"):
            path.write_text(json.dumps(dict(spec.expect)), encoding="utf-8")
        else:
            path.write_text("a b", encoding="utf-8")


def test_pytorch_checkpoints_are_told_apart_by_config_and_data_type(server, tmp_path):
    client, runner, _ = server
    design = "qwen3-tts-12hz-1.7b-voicedesign-safetensors-bf16"
    torch_checkpoint(tmp_path / "hub" / "design", design)
    found = ok(client.post("/admin/api/scan", json={"path": str(tmp_path / "hub")}))["models"]
    assert [entry["model_id"] for entry in found] == [design]
    torch_checkpoint(tmp_path / "other", design, dtype="F16")
    answer = client.put(f"/admin/api/models/{design}/location", json={"path": str(tmp_path / "other")})
    assert answer.status_code == 400 and "数据类型是 F16，需要 BF16" in answer.json()["error"]["message"]
    # A folder of another checkpoint says which fact differs.
    torch_checkpoint(tmp_path / "base", "qwen3-tts-12hz-1.7b-base-safetensors-bf16")
    answer = client.put(f"/admin/api/models/{design}/location", json={"path": str(tmp_path / "base")})
    assert answer.status_code == 400 and "类型是 base，需要 voice_design" in answer.json()["error"]["message"]


def test_turing_runs_both_qwen_backends_and_newer_cards_only_pytorch(tmp_path):
    ada = TURING | {"id": GPU1, "index": 1, "name": "RTX 4090", "capability": "8.9"}
    pascal = TURING | {"capability": "6.1"}

    def both(backend):
        report = probe(backend)
        report["framework"]["devices"] = [{"id": "cpu", "name": "CPU"}, {"id": GPU0, "target": "cuda:0"},
                                          {"id": GPU1, "target": "cuda:1"}]
        return report

    for case, (gpus, qwentts, torch_devices) in enumerate((
            ((TURING,), [GPU0], [GPU0]), ((ada,), None, [GPU1]), ((pascal,), None, None),
            ((TURING, ada), [GPU0], [GPU0, GPU1]))):
        runner = Runner(Settings.read(tmp_path / f"data-{case}"), StubAudio(), both,
                        lambda gpus=gpus: {"cpu": {}, "gpus": list(gpus)})
        try:
            runner.detect(wait=True)
            backends = runner.state()["backends"]
            for key, devices in (("qwentts", qwentts), ("faster-qwen3-tts", torch_devices)):
                if devices is None:
                    assert backends[key]["state"] == "unsupported"
                else:
                    assert backends[key]["state"] == "ready"
                    # Never the CPU, only the cards of the backend's generation.
                    assert [device["id"] for device in backends[key]["devices"]] == devices
        finally:
            runner.close()


def test_a_card_backend_needs_the_cuda_build():
    ada = TURING | {"capability": "8.9"}
    view = service.environment_view("faster-qwen3-tts", {
        "python": "py", "backend": {"state": "ready", "version": "0.5.4", "installed": True},
        "framework": {"state": "ready", "version": "2.15.0", "build": "CPU", "devices": [{"id": "cpu", "name": "CPU"}]},
        "libraries": [{"state": "ready"} for _ in BACKENDS["faster-qwen3-tts"].libraries]}, "py", hardware(ada))
    assert view["state"] == "unavailable" and view["devices"] == []
    assert view["message"] == Text("probe.noUsableCard", framework="PyTorch")
    assert view["framework"]["install"][0]["command"].endswith("pip install torch --index-url "
                                                              "https://download.pytorch.org/whl/cu134")
    missing = {"state": "unavailable", "installed": False}
    install, _, _ = service.framework_advice("faster-qwen3-tts", missing, [ada], "& 'py' -m ")
    assert [option["label"] for option in install] == [Text("framework.pytorch.cuda")]
    install, unusable, reason = service.framework_advice("faster-qwen3-tts", missing, [ada | {"cuda": "12.0"}], "& 'py' -m ")
    assert install == [] and unusable and reason == Text("framework.pytorch.driverTooOld")


def test_the_pytorch_engine_passes_each_voice_to_its_method():
    calls = []

    class Runtime:
        def __getattr__(self, name):
            return lambda *args, **kwargs: calls.append((name, args, kwargs)) or ([np.zeros(10)], 24000)

    engine = QwenTorch.__new__(QwenTorch)
    seeds = []
    engine.torch, engine.runtime = types.SimpleNamespace(manual_seed=seeds.append), Runtime()
    sample = {"path": "ref.wav", "transcript": "今天晴天。"}
    engine.render("你好", {"language": "Chinese", "speaker_only": False}, sample, 7)
    engine.render("你好", {"language": "Chinese", "speaker_only": True}, sample, 8)
    engine.render("hi", {"language": "English", "speaker": "ryan"}, None, 9)
    engine.render("你好", {"language": "Chinese", "instructions": "温和"}, None, 10)
    assert seeds == [7, 8, 9, 10]
    assert [name for name, _, _ in calls] == [
        "generate_voice_clone", "generate_voice_clone", "generate_custom_voice", "generate_voice_design"]
    assert calls[0][2] == {"ref_audio": "ref.wav", "xvec_only": False, "ref_text": "今天晴天。"}
    assert calls[1][2] == {"ref_audio": "ref.wav", "xvec_only": True, "ref_text": ""}
    assert calls[2][1:] == (("hi", "ryan", "English"), {"instruct": None})
    assert calls[3][1:] == (("你好", "温和", "Chinese"), {})


def test_a_library_of_the_wrong_version_makes_the_backend_unavailable(monkeypatch):
    versions = {"transformers": "5.24.1"}
    monkeypatch.setattr(probes.importlib, "import_module", lambda name: types.SimpleNamespace(FasterQwen3TTS=object))
    monkeypatch.setattr(probes, "_version", lambda name: versions.get(name, "1.0"))
    monkeypatch.setattr(probes.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setitem(probes.FRAMEWORK_CHECKS, "pytorch", lambda: {"version": "2", "build": "CUDA", "devices": []})
    report = probes.check(BACKENDS["faster-qwen3-tts"])
    library = next(item for item, spec in zip(report["libraries"], BACKENDS["faster-qwen3-tts"].libraries)
                   if spec.id == "transformers")
    assert library["state"] == "incompatible" and report["backend"]["state"] == "unavailable"
    assert messages.render(messages.load(report["backend"]["message"]), "zh") == "transformers 5.24.1 版本不兼容"
    versions["transformers"] = "5.15.1"
    assert probes.check(BACKENDS["faster-qwen3-tts"])["backend"]["state"] == "ready"


def test_the_network_address_reaches_both_sides(tmp_path):
    runner = Runner(Settings.read(tmp_path / "data", lan_host="192.168.1.25"), StubAudio(), probe, hardware)
    try:
        token = runner.settings.admin_token()
        admin = TestClient(create_app(runner, admin=True), base_url="http://192.168.1.25:17800",
                           headers={"Accept-Language": "zh"})
        # The page without the token names the address the browser used.
        gate = admin.get("/")
        assert gate.status_code == 401 and "http://192.168.1.25:17800/?token=…" in gate.text
        assert admin.get("/?token=" + token).status_code == 200
        assert admin.get("/admin/api/state", headers={"Origin": "http://192.168.1.25:17800"}).status_code == 200
        # Another service on the same host is another origin.
        assert admin.get("/admin/api/state", headers={"Origin": "http://192.168.1.25:8080"}).status_code == 403
        assert admin.get("/admin/api/state", headers={"Host": "other.example"}).status_code == 400
        state = ok(admin.get("/admin/api/state"))["service"]
        assert (state["url"], state["lan_url"]) == ("http://127.0.0.1:17801", "http://192.168.1.25:17801")

        over_network = TestClient(create_app(runner), base_url="http://192.168.1.25:17801")
        assert over_network.get("/v1/models", headers={"Host": "nas.local:17801"}).status_code == 200
        loopback = TestClient(create_app(runner), base_url="http://127.0.0.1:17801")
        assert loopback.get("/v1/models").status_code == 200
        assert loopback.get("/v1/models", headers={"Host": "other.example"}).status_code == 400
    finally:
        runner.close()


def test_serve_listens_on_each_address_and_port(tmp_path, monkeypatch, capsys):
    served, handlers = {}, []

    class Server:
        def __init__(self, config):
            self.app, self.started, self.should_exit = config, True, False

        def run(self, sockets):
            served[self.app] = sockets
            handlers.append(signal.getsignal(signal.SIGTERM))

    monkeypatch.setattr(cli, "bind", lambda host, port: contextlib.nullcontext((host, port)))
    monkeypatch.setattr(cli, "Runner", lambda settings: types.SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(cli, "create_app", lambda runner, admin=False: "admin" if admin else "api")
    monkeypatch.setattr(cli, "uvicorn", types.SimpleNamespace(Server=Server, Config=lambda app, port: app))
    settings = Settings.read(tmp_path / "data", lan_host="192.168.1.25")
    before = signal.getsignal(signal.SIGTERM)
    cli.serve(settings, False)
    # While serving, SIGTERM ends the service through its cleanup; afterwards the previous handler is back.
    assert handlers == [cli._terminate, cli._terminate] and signal.getsignal(signal.SIGTERM) == before
    assert served == {"admin": [("127.0.0.1", 17800), ("192.168.1.25", 17800)],
                      "api": [("127.0.0.1", 17801), ("192.168.1.25", 17801)]}
    printed = capsys.readouterr().out
    for address in ("http://127.0.0.1:17800/?token=", "http://192.168.1.25:17800/?token=", "http://192.168.1.25:17801"):
        assert address in printed
    # The two ports differ even without a network address.
    with pytest.raises(ValueError):
        Settings.read(tmp_path / "data", port=17801)

def test_install_commands_follow_the_systems_shell(monkeypatch):
    monkeypatch.setattr(service, "WINDOWS", False)
    view = service.environment_view("kokoro", {"python": "/opt/my env/bin/python",
                                               "backend": {"state": "unavailable", "installed": False}}, "x", hardware())
    assert view["install"] == "'/opt/my env/bin/python' -m pip install \"kokoro==0.9.4\""


def test_a_python_too_new_for_the_backend_gets_no_commands(monkeypatch):
    monkeypatch.setattr(probes, "sys", types.SimpleNamespace(version_info=(3, 13, 5), executable="py"))
    monkeypatch.setattr(probes.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setitem(probes.FRAMEWORK_CHECKS, "pytorch", lambda: {"version": "2", "build": "CPU", "devices": []})
    report = probes.check(BACKENDS["kokoro"])
    assert messages.render(messages.load(report["backend"]["message"]), "zh") == "需要 Python 3.12，当前是 3.13"
    view = service.environment_view("kokoro", report, "py", hardware())
    assert view["install"] == "" and view["framework"]["install"] == []
    assert [library["install"] for library in view["libraries"]] == [""] * len(view["libraries"])
    # qwentts.cpp installs on it, so its commands stay.
    assert not probes.check(BACKENDS["qwentts"])["python_too_new"]


def test_managed_directory_cannot_be_attached_or_scanned(server, tmp_path):
    client, runner, _ = server
    managed = runner._download_dir(MODELS[BASE_Q8])
    qwen_files(managed, BASE_Q8)
    file = managed / MODELS[BASE_Q8].files[0].path
    for path in (file, managed, managed / ".." / managed.name):
        result = client.put(f"/admin/api/models/{BASE_Q8}/location", json={"path": str(path)})
        assert result.status_code == 400 and "Runner" in result.json()["error"]["message"]
    for action in ("scan", "scan/apply"):
        data = {"path": str(managed)}
        if action.endswith("apply"):
            data["model_ids"] = [BASE_Q8]
        assert client.post("/admin/api/" + action, json=data).status_code == 400
    # Scanning a parent still finds external weights, even if the managed tree comes first.
    root = runner.settings.root
    assert runner.scan(str(root)) == []
    external = root / "models-local"
    qwen_files(external, LARGE_Q8)
    assert runner.apply_scan(str(root), [LARGE_Q8, BASE_Q8]) == 1
    assert models_by_state(client)[BASE_Q8] == "absent"
    paths = runner.set_location(LARGE_Q8, str(external / ".." / external.name))
    assert all(Path(path).parent == external for path in paths.values())
    assert verify.managed(tmp_path / "cafe\u0301" / "x", tmp_path / "caf\u00e9")


def test_external_model_cannot_borrow_managed_files_through_links(server, tmp_path):
    client, runner, _ = server
    external = tmp_path / "links"
    qwen_files(external, LARGE_Q8)
    codec = external / MODELS[LARGE_Q8].files[1].path
    runner.set_location(LARGE_Q8, str(external))
    managed = runner.settings.models_dir / codec.name
    codec.rename(managed)
    try:
        codec.symlink_to(managed)
    except OSError as exc:
        pytest.skip(f"Symlinks unavailable: {exc}")
    assert models_by_state(client)[LARGE_Q8] == "missing"
    assert runner.scan(str(external)) == []
    assert runner.apply_scan(str(external), [LARGE_Q8]) == 0
    assert client.put(f"/admin/api/models/{LARGE_Q8}/location", json={"path": str(external)}).status_code == 400


def test_model_structure_is_checked_at_registration_and_after_change(server, tmp_path):
    client, runner, _ = server
    folder = tmp_path / "local"
    qwen_files(folder, DESIGN_Q8)
    path = folder / MODELS[DESIGN_Q8].files[0].path
    full = path.read_bytes()
    runner.set_location(DESIGN_Q8, str(folder))
    path.write_bytes(full[:-1])
    assert models_by_state(client)[DESIGN_Q8] == "missing"
    assert not runner.scan(str(folder))
    path.write_bytes(full[:8] + struct.pack("<Q", 0) + full[16:])
    assert not runner.scan(str(folder))
    path.write_bytes(full)
    assert models_by_state(client)[DESIGN_Q8] == "specified"
    torch_model = "qwen3-tts-12hz-1.7b-voicedesign-safetensors-bf16"
    for role in ("weights", "codec"):
        torch_checkpoint(folder, torch_model)
        path = folder / next(spec.path for spec in MODELS[torch_model].files if spec.role == role)
        path.write_bytes(path.read_bytes()[:-1])
        response = client.put(f"/admin/api/models/{torch_model}/location", json={"path": str(folder)})
        assert response.status_code == 400 and "不完整" in response.json()["error"]["message"]


def test_previews_outlive_their_model_and_do_not_wait_for_other_backends(server, tmp_path):
    client, runner, _ = server
    register(client, tmp_path, DESIGN_Q8)
    other_started, resume = threading.Event(), threading.Event()

    def slow_probe(key):
        if key == "kokoro":
            other_started.set()
            resume.wait(5)
        return probe(key)

    runner.probe = slow_probe
    runner.detect()
    config = {"model_id": DESIGN_Q8, "runtime": CUDA, "input": "Hello", "seed": 0,
              "params": {"language": "English", "instructions": "Calm"}}
    try:
        assert other_started.wait(2)
        a, b = [ok(client.post("/admin/api/generations", json=config)) for _ in range(2)]
        assert runner.backends["kokoro"]["state"] == "checking"
    finally:
        resume.set()
        runner._detected()
    runner.remove_location(DESIGN_Q8)
    assert not set(models_by_state(client).values()) & set(service.READY)
    assert len(ok(client.get("/admin/api/state"))["generations"]) == 2
    assert client.get(f"/admin/api/generations/{a['id']}/audio").content.startswith(b"RIFF")
    saved = ok(client.post(f"/admin/api/generations/{a['id']}/save", json={"name": "A"}))
    assert saved["origin"]["seed"] == 0 and saved["origin"]["text"] == "Hello"
    ok(client.delete(f"/admin/api/generations/{b['id']}"))
    assert not runner.generations


def test_single_instance_is_independent_of_ports_and_data_directory(tmp_path):
    other = Settings.read(tmp_path / "other", port=29100, api_port=29101)
    with cli.single_instance():
        with pytest.raises(ValueError) as failure:
            cli.serve(other, False)
        assert failure.value.args[0] == Text("cli.alreadyRunning")
        assert not other.root.exists()
        result = subprocess.run([sys.executable, "-B", "-c",
                                 "from tts_faster_runner.cli import single_instance\n"
                                 "try:\n with single_instance(): pass\n"
                                 "except ValueError as exc:\n assert exc.args[0].key == 'cli.alreadyRunning'\n"
                                 "else: raise AssertionError('second service accepted')"], timeout=30)
        assert result.returncode == 0
    with cli.single_instance():
        pass


def test_detection_failures_are_terminal_and_logged(server, monkeypatch):
    _, runner, _ = server
    runner.settings.runtime_python["kokoro"] = 42
    runner.detect(wait=True)
    state = runner.state()
    error = state["backends"]["kokoro"]
    assert error["state"] == "error" and not error["install"] and not error["devices"]
    assert "runtime_python" not in messages.render(error["message"], "en")
    assert state["errors"] and "runtime_python.kokoro" in runner.log_tail("detection.log")
    assert state["backends"]["qwentts"]["state"] == "ready"
    runner.settings.runtime_python.clear()
    monkeypatch.setattr(runner, "probe", lambda key: {"backend": {}})
    runner.detect(wait=True)
    assert all(item["state"] == "error" for item in runner.backends.values())
    assert "KeyError" in runner.log_tail("detection.log")
    monkeypatch.setattr(runner, "probe", probe)
    runner.detect(wait=True)
    assert runner.backends["kokoro"]["state"] == "ready"


def test_import_failure_blocks_only_its_consumers(monkeypatch):
    def load(name):
        if name in ("torchaudio", "en_core_web_sm"):
            raise OSError("broken native library")
        return types.SimpleNamespace(KPipeline=object, KModel=object, FasterQwen3TTS=object)

    monkeypatch.setattr(probes.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(probes.importlib, "import_module", load)
    monkeypatch.setattr(probes, "_version", lambda name: "5.15.1")
    monkeypatch.setitem(probes.FRAMEWORK_CHECKS, "pytorch", lambda: {"version": "2", "build": "CPU",
                                                                   "devices": [{"id": "cpu", "name": "CPU"}]})
    report = probes.check(BACKENDS["faster-qwen3-tts"])
    assert report["backend"]["state"] == "unavailable"
    assert "broken native library" in report["diagnostics"][0]
    key = "kokoro"
    view = service.environment_view(key, probes.check(BACKENDS[key]), "py", hardware())
    assert view["state"] == "ready"
    assert view["unavailable_languages"] == {"a": "en-core-web-sm", "b": "en-core-web-sm"}


def test_physical_device_scheduling_and_worker_recheck(tmp_path, monkeypatch):
    key = "faster-qwen3-tts"
    report = probe(key)
    report["framework"]["devices"] = [{"id": GPU1, "target": "cuda:0"}]
    cards = hardware(TURING | {"capability": "6.1"},
                     TURING | {"index": 1, "id": GPU1, "name": "Ada", "capability": "8.9"})
    view = service.environment_view(key, report, "py", cards)
    assert view["state"] == "ready" and not view["framework"]["install"]
    assert view["devices"] == [{"id": GPU1, "name": "Ada", "index": 1, "target": "cuda:0"}]
    pool = inference.Inference(Settings.read(tmp_path))
    pool.configure(key, view)
    workers = []

    class Worker:
        def __init__(self, python, runtime, log):
            self.key = inference.runtime_key(runtime)
            self.model_id, self.backend, self.target = runtime["model_id"], runtime["backend"], runtime["device"]
            self.closed = False
            workers.append(self)

        def call(self, op, request):
            if request:
                pool.configure(key, request)
                assert not self.closed
            return bytes(4)

        def close(self):
            self.closed = True

    monkeypatch.setattr(inference, "Worker", Worker)
    runtime = {"model_id": "A", "backend": key, "device": GPU1, "paths": {"weights": "A"}}
    pool.synthesize(runtime, {})
    assert list(pool.loaded()) == [GPU1] and workers[0].target == "cuda:0"
    pool.configure(key, view)
    pool.synthesize(runtime, view | {"version": "2"})
    assert len(workers) == 1 and workers[0].closed and not pool.loaded()
    pool.synthesize(runtime, {})
    moved = view | {"version": "2", "devices": [view["devices"][0] | {"target": "cuda:1"}]}
    pool.configure(key, moved)
    assert workers[1].closed
    pool.synthesize(runtime, {})
    assert workers[2].target == "cuda:1"
    pool.close()
