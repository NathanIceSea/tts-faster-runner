from ipaddress import IPv4Address
import os
import secrets
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from platformdirs import user_data_path

from .messages import Text


@dataclass(frozen=True)
class Settings:
    root: Path
    models_dir: Path
    # The admin page and the client API each have their own port. Both listen on this computer's loopback address,
    # and also on lan_host when one is given.
    port: int = 17800
    api_port: int = 17801
    lan_host: str | None = None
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
        for port in (settings.port, settings.api_port):
            if type(port) is not int or not 1 <= port <= 65535:
                raise ValueError(Text("config.port"))
        if settings.lan_host:
            address = IPv4Address(settings.lan_host)
            if address.is_unspecified or address.is_loopback or address.is_multicast:
                raise ValueError(Text("config.lanHost"))
        if settings.port == settings.api_port:
            raise ValueError(Text("config.samePorts"))
        return settings

    @property
    def hosts(self):
        """The addresses both services listen on."""
        return ("127.0.0.1", self.lan_host) if self.lan_host else ("127.0.0.1",)

    @property
    def samples_dir(self):
        return self.root / "samples"

    @property
    def generations_dir(self):
        return self.root / "generations"

    def prepare(self):
        for path in (self.root, self.models_dir, self.samples_dir, self.generations_dir):
            path.mkdir(parents=True, exist_ok=True)

    def admin_token(self):
        """The secret that opens the admin page. It is kept in the data directory, so a bookmarked page keeps
        working after a restart; deleting the file issues a new one on the next start."""
        path = self.root / "admin-token"
        token = path.read_text(encoding="utf-8").strip() if path.exists() else ""
        if not token:
            token = secrets.token_urlsafe(24)
            path.write_text(token, encoding="utf-8")
        return token
