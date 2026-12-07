import io
import struct
import wave

from fastapi.testclient import TestClient
import numpy as np
import pytest

from tts_faster_runner import service
from tts_faster_runner.api import create_app
from tts_faster_runner.audio import RATE, pcm16, wav_bytes
from tts_faster_runner.catalog import BACKENDS, FileSpec, MODELS, Model
from tts_faster_runner.config import Settings
from tts_faster_runner.inference import RollingLog
from tts_faster_runner.service import Runner
from tts_faster_runner.text import plan_text

BASE_Q8 = "qwen3-tts-12hz-0.6b-base-gguf-q8_0"
LARGE_Q8 = "qwen3-tts-12hz-1.7b-base-gguf-q8_0"
PRESET_Q8 = "qwen3-tts-12hz-0.6b-customvoice-gguf-q8_0"
DESIGN_Q8 = "qwen3-tts-12hz-1.7b-voicedesign-gguf-q8_0"
CUDA = {"backend": "qwentts", "device": "cuda:0"}


class StubAudio:
    def __init__(self):
        self.requests = []

    def synthesize(self, runtime, request):
        self.requests.append((runtime, request))
        return np.sin(np.arange(RATE, dtype=np.float32) * 0.08) / 4

    def loaded(self):
        return {}

    def close(self):
        pass


def probe(backend):
    devices = [{"id": "cuda:0", "name": "GPU"}] if backend == "qwentts" else [{"id": "cpu", "name": "CPU"}]
    return {"python": "python", "backend": {"state": "ready", "version": "test", "installed": True},
            "framework": {"state": "ready", "version": "1", "build": "test", "devices": devices},
            "libraries": [{"state": "ready"} for _ in BACKENDS[backend].libraries]}


def hardware():
    return {"cpu": {"name": "CPU", "threads": 8}, "gpus": [], "driver": None, "cuda": None}


def gguf(path, metadata):
    """Write a header-only GGUF file. A string array checks that the reader skips arrays."""
    def text(value):
        data = value.encode()
        return struct.pack("<Q", len(data)) + data
    items = list(metadata.items()) + [("tokenizer.ggml.tokens", ["a", "bc"])]
    with open(path, "wb") as stream:
        stream.write(b"GGUF" + struct.pack("<IQQ", 3, 0, len(items)))
        for key, value in items:
            stream.write(text(key))
            if isinstance(value, list):
                stream.write(struct.pack("<IIQ", 9, 8, len(value)) + b"".join(text(item) for item in value))
            else:
                stream.write(struct.pack("<I", 8) + text(value))


def qwen_files(directory, model_id):
    directory.mkdir(parents=True, exist_ok=True)
    for spec in MODELS[model_id].files:
        gguf(directory / spec.path, dict(spec.expect))


@pytest.fixture
def server(tmp_path):
    inference = StubAudio()
    runner = Runner(Settings.read(tmp_path / "data"), inference, probe, hardware)
    runner.detect(wait=True)
    try:
        yield TestClient(create_app(runner, admin=True), base_url="http://127.0.0.1:17800"), runner, inference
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
    assert ["语言", "汉语"] in origin["summary"]
    assert client.get(f"/admin/api/samples/{sample['id']}/audio").content.startswith(b"RIFF")
    again = ok(client.post("/admin/api/voices", json={"name": "设计结果", **{key: origin[key] for key in config}}))
    assert again["params"] == design["params"]
    ok(client.delete(f"/admin/api/voices/{again['id']}"))

    clone = {"name": "克隆", "model_id": BASE_Q8, "runtime": CUDA,
             "params": {"language": "Chinese", "sample_id": sample["id"], "speaker_only": False}}
    small = ok(client.post("/admin/api/voices", json=clone))
    large = ok(client.post("/admin/api/voices", json=clone | {"name": "克隆大", "model_id": LARGE_Q8}))
    listed = ok(client.get("/v1/audio/voices"))["data"]
    assert {voice["id"] for voice in listed} == {design["id"], small["id"], large["id"]}
    assert next(v for v in listed if v["id"] == small["id"])["language_name"] == "汉语"
    preview = {model["id"]: model["sample_texts"] for model in ok(client.get("/admin/api/state"))["models"]}
    assert preview[BASE_Q8]["Chinese"].startswith("清晨") and set(preview[BASE_Q8]) == {
        value for value, _ in MODELS[BASE_Q8].param("language").options}
    assert set(preview["kokoro-v1.0-pytorch-fp32"]) == {"z", "a", "b"}

    speech = {"model": "tts-1", "input": "窗外的风轻了。", "voice": {"id": large["id"]}, "response_format": "wav"}
    result = client.post("/v1/audio/speech", json=speech | {"speed": 2})
    assert result.headers["content-type"] == "audio/wav"
    with wave.open(io.BytesIO(result.content)) as audio:
        assert audio.getframerate() == RATE and audio.getnframes() == RATE // 2
    runtime, request = inference.requests[-1]
    assert runtime["model_id"] == LARGE_Q8 and runtime["device"] == "cuda:0"
    assert request["sample"]["transcript"] == first["text"] and "sample_id" not in request["params"]
    assert client.post("/v1/audio/speech", json=speech | {"response_format": "mp3"}).headers["content-type"] == "audio/mpeg"
    assert client.post("/v1/audio/speech", json=speech | {"model": BASE_Q8}).json()["error"]["code"] == "model_mismatch"
    override = client.post("/v1/audio/speech", json=speech | {"model": LARGE_Q8, "instructions": "快一点"})
    assert override.json()["error"]["code"] == "unsupported_parameter"
    assert {item["id"] for item in ok(client.get("/v1/models"))["data"]} == {BASE_Q8, LARGE_Q8, PRESET_Q8, DESIGN_Q8, "tts-1"}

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
    assert [item["id"] for item in ok(client.get("/v1/audio/voices"))["data"]] == [voice["id"]]
    ready = runner.backends["qwentts"]
    runner.backends["qwentts"] = ready | {"unavailable_languages": {"English": "spaCy 英语模型"}}
    assert ok(client.get("/admin/api/state"))["voices"][0]["problem"] == "英语需要 spaCy 英语模型"
    runner.backends["qwentts"] = ready | {"devices": []}
    state = ok(client.get("/admin/api/state"))
    assert state["voices"][0]["problem"] == "qwentts.cpp 无法使用 cuda:0"
    assert ok(client.get("/v1/audio/voices"))["data"] == []
    for spec in MODELS[PRESET_Q8].files:
        (tmp_path / "weights" / spec.path).unlink()
    assert ok(client.get("/admin/api/state"))["voices"][0]["problem"] == "模型文件失效"
    assert client.post("/v1/audio/speech", json={"model": "tts-1", "input": "你好", "voice": voice["id"]}).status_code == 409


def test_environment_is_reported_layer_by_layer(server):
    _, runner, _ = server
    libraries = [{"state": "missing", "missing": ["en_core_web_sm"]} if library.id == "en-core-web-sm"
                 else {"state": "ready"} for library in BACKENDS["kokoro"].libraries]
    view = service.environment_view("kokoro", {
        "python": "C:/py/python.exe", "backend": {"state": "ready", "version": "0.9.4", "installed": True},
        "framework": {"state": "ready", "version": "2.15.0", "build": "CPU", "devices": [{"id": "cpu", "name": "CPU"}]},
        "libraries": libraries}, "unused")
    assert view["framework"]["label"] == "PyTorch" and view["devices"] == [{"id": "cpu", "name": "CPU"}]
    # A missing optional library blocks only the languages it serves, not the backend.
    assert view["state"] == "ready" and view["unavailable_languages"] == {"a": "spaCy 英语模型", "b": "spaCy 英语模型"}
    spacy = next(library for library in view["libraries"] if library["id"] == "en-core-web-sm")
    assert spacy["install"] == '& "C:/py/python.exe" -m spacy download en_core_web_sm' and view["install"] == ""

    absent = service.environment_view("qwentts", {"backend": {"state": "unavailable", "installed": False}}, "C:/py.exe")
    assert absent["install"] == '& "C:/py.exe" -m pip install "realtimetts-qwen-native[cuda12]==0.2.3"'
    assert absent["devices"] == [] and absent["framework"]["state"] == "unavailable"
    state = runner.state()
    assert state["hardware"]["cpu"]["threads"] == 8 and state["backends"]["kokoro"]["framework"]["id"] == "pytorch"


def test_deleting_a_download_keeps_shared_files(server, monkeypatch):
    client, runner, _ = server
    shared = FileSpec("codec", "codec.gguf", 3)
    first = Model("first", MODELS[BASE_Q8].family, "A", "gguf", "Q8_0", "repo/x", "rev",
                  (FileSpec("talker", "a.gguf", 3), shared), ("qwentts",), MODELS[BASE_Q8].params, "qwen", 270)
    second = Model("second", MODELS[BASE_Q8].family, "B", "gguf", "Q8_0", "repo/x", "rev",
                   (FileSpec("talker", "b.gguf", 3), shared), ("qwentts",), MODELS[BASE_Q8].params, "qwen", 270)
    monkeypatch.setattr(service, "MODELS", {"first": first, "second": second})
    directory = runner._download_dir(first)
    directory.mkdir(parents=True)
    for name in ("a.gguf", "b.gguf", "codec.gguf"):
        (directory / name).write_bytes(b"abc")
    with runner.db.connect(write=True) as db:
        runner.db.mark_downloaded("first", db)
        runner.db.mark_downloaded("second", db)
    assert set(models_by_state(client).values()) == {"downloaded"}
    ok(client.delete("/admin/api/models/first/files"))
    assert not (directory / "a.gguf").exists() and (directory / "codec.gguf").exists()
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


def test_public_listener_excludes_admin(server):
    _, runner, _ = server
    with TestClient(create_app(runner)) as public:
        assert public.get("/health").json() == {"status": "ok"}
        assert public.get("/admin/api/state").status_code == 404
        assert public.get("/").status_code == 404


def test_admin_checks_browser_origin(server):
    client, _, _ = server
    assert client.get("/admin/api/state", headers={"Host": "other.example"}).status_code == 400
    assert client.get("/admin/api/state", headers={"Origin": "https://other.example"}).status_code == 403
    assert client.get("/admin/api/state", headers={"Origin": str(client.base_url)}).status_code == 200


def test_natural_breaks_preserve_technical_terms():
    value = "她说：“跑了 3.14 公里。”今天要在 https://example.com/a 查看 OpenAI-compatible 调用示例。"
    parts = plan_text(value, 27)
    assert all(0 < len(part) <= 27 for part in parts)
    for term in ("3.14", "example.com/a", "OpenAI-compatible", "。”"):
        assert any(term in part for part in parts)
    assert "".join(parts).replace(" ", "") == value.replace(" ", "")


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
