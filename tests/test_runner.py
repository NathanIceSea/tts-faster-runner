
import io
import wave

from fastapi.testclient import TestClient
import numpy as np
import pytest

from tts_faster_runner.api import create_app
from tts_faster_runner.audio import RATE, pcm16, wav_bytes
from tts_faster_runner.catalog import MODELS
from tts_faster_runner.config import Settings
from tts_faster_runner.service import Runner
from tts_faster_runner.text import plan_text


class StubAudio:
    def __init__(self):
        self.requests = []

    def synthesize(self, runtime, request):
        self.requests.append((runtime, request))
        return np.sin(np.arange(RATE, dtype=np.float32) * 0.08) / 4

    def close(self):
        pass


@pytest.fixture
def server(tmp_path):
    inference = StubAudio()
    runner = Runner(Settings.read(tmp_path), inference)
    try:
        yield TestClient(create_app(runner, admin=True), base_url="http://127.0.0.1:17800"), runner, inference
    finally:
        runner.close()


def create(client, table, json):
    result = client.post("/admin/api/" + table, json=json)
    assert result.is_success, result.text
    return result.json()


def local_qwen(client, root, model):
    assets = root / model
    assets.mkdir()
    for name in MODELS[model].files:
        (assets / name).write_bytes(b"GGUF")
    return create(client, "runtimes", {"name": model, "model_id": model, "directory": str(assets), "device": "cuda:0"})


def test_sample_recipe_and_published_voice_flow(server):
    client, runner, inference = server
    small = local_qwen(client, runner.settings.root, "qwen3-tts-12hz-0.6b-base")
    large = local_qwen(client, runner.settings.root, "qwen3-tts-12hz-1.7b-base")
    preset = local_qwen(client, runner.settings.root, "qwen3-tts-12hz-0.6b-customvoice")
    sample_bytes = wav_bytes(pcm16(np.zeros(RATE, dtype=np.float32)))
    upload = client.post("/admin/api/samples", files={"file": ("ref.wav", sample_bytes, "audio/wav")},
                         data={"name": "参考音", "language": "zh", "transcript": "今天晴天。"})
    assert upload.is_success, upload.text
    sample = upload.json()
    recipe = create(client, "recipes", {"name": "克隆", "kind": "qwen-clone", "sample_id": sample["id"], "language": "zh"})
    first = create(client, "voices", {"name": "小模型", "runtime_id": small["id"], "recipe_id": recipe["id"]})
    second = create(client, "voices", {"name": "大模型", "runtime_id": large["id"], "recipe_id": recipe["id"]})
    assert {entry["id"] for entry in client.get("/v1/audio/voices").json()["data"]} == {first["id"], second["id"]}
    incompatible = client.post("/admin/api/voices", json={
        "name": "错误", "runtime_id": preset["id"], "recipe_id": recipe["id"],
    })
    assert incompatible.json()["error"]["code"] == "voice_not_compatible"

    speech = {"model": "tts-1", "input": "窗外的风轻了。", "voice": {"id": second["id"]}, "response_format": "wav"}
    result = client.post("/v1/audio/speech", json=speech | {"speed": 2})
    assert result.headers["content-type"] == "audio/wav"
    with wave.open(io.BytesIO(result.content)) as audio:
        assert audio.getframerate() == RATE and audio.getnframes() == RATE // 2
    assert inference.requests[-1][0]["id"] == large["id"]
    assert inference.requests[-1][1]["sample"]["transcript"] == "今天晴天。"
    result = client.post("/v1/audio/speech", json=speech | {"response_format": "mp3"})
    assert result.headers["content-type"] == "audio/mpeg" and len(result.content) > 500
    result = client.post("/v1/audio/speech", json=speech | {"model": small["model_id"]})
    assert result.json()["error"]["code"] == "model_mismatch"
    assert len(client.get("/admin/api/state").json()["samples"]) == 1

    preview = create(client, "preview", {"name": "样本试听", "input": speech["input"], "voice_id": first["id"]})
    assert preview["sample"]["transcript"] == speech["input"] and preview["rtf"] > 0
    assert client.get(f"/admin/api/samples/{preview['sample']['id']}/audio").content.startswith(b"RIFF")
    assert client.delete(f"/admin/api/samples/{sample['id']}").status_code == 409
    assert client.put(f"/admin/api/samples/{sample['id']}", json={"name": "参考音", "language": "zh"}).status_code == 409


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


def test_settings_precedence_and_external_weights(tmp_path, monkeypatch):
    root = tmp_path / "runner"
    root.mkdir()
    (root / "server.toml").write_text('models_dir = "../weights"\n[server]\nport = 17808\n', encoding="utf-8")
    monkeypatch.setenv("TTS_FASTER_RUNNER_DATA_DIR", str(tmp_path / "env"))
    settings = Settings.read(root)
    assert (settings.root, settings.models_dir, settings.port) == (root, tmp_path / "weights", 17808)
    assert Settings.read().root == tmp_path / "env"
