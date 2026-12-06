from ipaddress import IPv4Address
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from platformdirs import user_data_path


@dataclass(frozen=True)
class Settings:
    root: Path
    models_dir: Path
    port: int = 17800
    lan_host: str | None = None
    lan_port: int = 17801
    runtime_python: dict[str, str] = field(default_factory=dict)

    @classmethod
    def read(cls, data_dir=None, **overrides):
        root = Path(
            data_dir or os.environ.get("TTS_FASTER_RUNNER_DATA_DIR")
            or user_data_path("tts-faster-runner", appauthor=False)
        ).expanduser().resolve()
        path = root / "server.toml"
        raw = tomllib.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        server = raw.get("server", {}) | {k: v for k, v in overrides.items() if v is not None}
        models = root / Path(raw.get("models_dir", "models")).expanduser()
        settings = cls(root=root, models_dir=models.resolve(), runtime_python=raw.get("runtime_python", {}), **server)
        for port in (settings.port, settings.lan_port):
            if type(port) is not int or not 1 <= port <= 65535:
                raise ValueError("端口必须为 1 至 65535 之间的整数。")
        if settings.lan_host:
            address = IPv4Address(settings.lan_host)
            if address.is_unspecified or address.is_loopback or address.is_multicast:
                raise ValueError("请使用这台电脑在局域网中的 IPv4 地址。")
        if settings.lan_host and settings.port == settings.lan_port:
            raise ValueError("管理端口和局域网 API 端口需要使用不同的值。")
        return settings

    @property
    def samples_dir(self):
        return self.root / "samples"

    @property
    def generations_dir(self):
        return self.root / "generations"

    def prepare(self):
        for path in (self.root, self.models_dir, self.samples_dir, self.generations_dir):
            path.mkdir(parents=True, exist_ok=True)
