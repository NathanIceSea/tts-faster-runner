from html import escape
import mimetypes
from pathlib import Path
import secrets
from typing import Annotated, Any, Literal

from fastapi import APIRouter, FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from . import __version__, messages
from .audio import MAX_SAMPLE_BYTES
from .database import RunnerError
from .messages import Text, render

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
Key = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160)]
Spoken = Annotated[str, StringConstraints(min_length=1, max_length=4096)]
Note = Annotated[str, Field(default="", max_length=4096)]
PathText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4096)]


class Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class VoiceRef(Body):
    id: Key


class Speech(Body):
    model: Key
    input: Spoken
    voice: Key | VoiceRef
    speed: float = Field(default=1.0, ge=0.25, le=4.0)
    response_format: Literal["mp3", "wav", "pcm"] = "mp3"
    stream_format: Literal["audio"] = "audio"
    instructions: str = Field(default="", max_length=4096)


class Runtime(Body):
    backend: Key
    device: Key


class Voice(Body):
    name: Name
    model_id: Key
    runtime: Runtime
    params: dict[str, Any]


class SampleMetadata(Body):
    name: Name
    transcript: Note
    note: Note


class Generate(Body):
    model_id: Key
    runtime: Runtime
    params: dict[str, Any]
    input: Spoken
    # Empty for a new random seed; a recorded seed renders the same audio again.
    seed: int | None = Field(default=None, ge=0, le=2**31 - 2)


class Location(Body):
    path: PathText


class ScanApply(Body):
    path: PathText
    model_ids: list[Key]


def language(request: Request):
    """The language a request asks for. The admin page states its own; other clients get their Accept-Language
    or, without one, the language of this computer."""
    return messages.negotiate(request.headers.get("accept-language"), messages.default)


def error(request, message, code, status, **extra):
    return JSONResponse({"error": {"message": render(message, language(request)), "code": code,
                                   "type": "server_error" if status >= 500 else "invalid_request_error", **extra}},
                        status_code=status)


def _errors(app):
    @app.exception_handler(RunnerError)
    async def runner_error(request, exc):
        return error(request, exc.message, exc.code, exc.status)

    @app.exception_handler(RequestValidationError)
    async def request_error(request, exc):
        problem = exc.errors()[0]
        parameter = ".".join(str(part) for part in problem["loc"] if part != "body")
        return error(request, Text("error.invalidField", field=parameter or Text("error.request"), detail=problem["msg"]),
                     "invalid_request", 400, param=parameter)


def health_api():
    """Served on both ports: the admin page checks that the service is up, and so can a client."""
    routes = APIRouter()

    @routes.get("/health")
    def health():
        return {"status": "ok"}

    return routes


def public_api(runner):
    """The OpenAI-compatible client API, served on its own port without authentication."""
    routes = APIRouter()

    @routes.get("/v1/models")
    def models():
        return {"object": "list", "data": runner.list_models()}

    @routes.get("/v1/audio/voices")
    def voices(request: Request):
        return {"object": "list", "data": render(runner.list_voices(), language(request))}

    @routes.post("/v1/audio/speech")
    def speech(payload: Speech):
        audio, mime = runner.speech(payload.model_dump())
        return Response(audio, media_type=mime)

    return routes


def admin_api(runner):
    routes = APIRouter(prefix="/admin/api")

    @routes.get("/state")
    def state(request: Request):
        settings = runner.settings
        return render(runner.state(), language(request)) | {
            "service": {"version": __version__, "data_dir": str(settings.root), "models_dir": str(settings.models_dir),
                        "url": f"http://127.0.0.1:{settings.api_port}",
                        "lan_url": f"http://{settings.lan_host}:{settings.api_port}" if settings.lan_host else None},
        }

    @routes.post("/backends/detect", status_code=202)
    def detect():
        runner.detect()
        return {"status": "checking"}

    @routes.post("/models/{model_id}/download", status_code=202)
    def download(model_id: str):
        runner.start_download(model_id)
        return {"status": "downloading"}

    @routes.delete("/models/{model_id}/download", status_code=204)
    def cancel_download(model_id: str):
        runner.cancel_download(model_id)

    @routes.delete("/models/{model_id}/files", status_code=204)
    def delete_files(model_id: str):
        runner.delete_download(model_id)

    @routes.put("/models/{model_id}/location")
    def set_location(model_id: str, payload: Location):
        return {"paths": runner.set_location(model_id, payload.path)}

    @routes.delete("/models/{model_id}/location", status_code=204)
    def remove_location(model_id: str):
        runner.remove_location(model_id)

    @routes.post("/scan")
    def scan(payload: Location):
        return {"models": runner.scan(payload.path)}

    @routes.post("/scan/apply")
    def apply_scan(payload: ScanApply):
        return {"count": runner.apply_scan(payload.path, payload.model_ids)}

    @routes.post("/voices")
    def create_voice(payload: Voice):
        return runner.voice_save(payload.model_dump())

    @routes.put("/voices/{key}")
    def update_voice(key: str, payload: Voice):
        return runner.voice_save(payload.model_dump(), key)

    @routes.delete("/voices/{key}", status_code=204)
    def delete_voice(key: str):
        runner.delete_voice(key)

    @routes.post("/samples")
    def upload_sample(
        file: Annotated[UploadFile, File()], name: Annotated[Name, Form()],
        transcript: Annotated[str, Form(max_length=4096)] = "", note: Annotated[str, Form(max_length=4096)] = "",
        source: Annotated[Literal["uploaded", "recorded"], Form()] = "uploaded",
    ):
        data = file.file.read(MAX_SAMPLE_BYTES + 1)
        return runner.save_sample(data, {"name": name, "transcript": transcript, "note": note,
                                         "source": source, "origin": None})

    @routes.get("/samples/{sample_id}/audio")
    def sample_audio(sample_id: str):
        return FileResponse(runner.sample(sample_id), media_type="audio/wav")

    @routes.put("/samples/{key}")
    def update_sample(key: str, payload: SampleMetadata):
        return runner.sample_update(key, payload.model_dump())

    @routes.delete("/samples/{key}", status_code=204)
    def delete_sample(key: str):
        runner.delete_sample(key)

    @routes.post("/generations")
    def generate(payload: Generate):
        return runner.generate(payload.model_dump())

    @routes.get("/generations/{key}/audio")
    def generation_audio(key: str):
        return FileResponse(runner.generation_audio(key), media_type="audio/wav")

    @routes.post("/generations/{key}/save")
    def save_generation(key: str, payload: SampleMetadata):
        return runner.save_generation(key, payload.model_dump())

    @routes.delete("/generations/{key}", status_code=204)
    def discard_generation(key: str):
        runner.discard_generation(key)

    @routes.get("/logs/{name}", response_class=PlainTextResponse)
    def log(name: str):
        return runner.log_tail(name)

    @routes.delete("/logs/{name}", status_code=204)
    def delete_log(name: str):
        runner.delete_log(name)

    return routes


class Page(StaticFiles):
    """The admin page's files, revalidated on every load so an updated page never mixes with cached modules."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


def admin_cookie(settings):
    # Cookies are kept per host, not per port, so services on other ports need cookies of their own.
    return f"tts-admin-{settings.port}"


def admin_url(settings, host="127.0.0.1"):
    """An address that opens the admin page: it carries the token, which the page trades for a cookie."""
    return f"http://{host}:{settings.port}/?token={settings.admin_token()}"


# What a browser without the token may load: the page that says how to get in, and what it looks like.
GATE_ASSETS = ("/style.css", "/theme.js")
BRAND = "M5 10v4M9 6v12M13 9v6M17 4v16M21 10v4"


def gate_page(request, rejected):
    """The page a browser sees without the admin token, styled like the admin page and in its language.
    rejected: a token was given but is not the current one, for example after the token file was deleted."""
    language_code = language(request)
    say = lambda key: escape(render(Text(key), language_code))
    # The address the browser used, so a page opened over the network shows the one that works from there.
    address = escape(f"{request.url.scheme}://{request.url.netloc}/?token=…")
    return HTMLResponse(f"""<!doctype html>
<html lang="{'zh-CN' if language_code == 'zh' else 'en'}">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{say("gate.title")} · TTS Faster Runner</title>
  <script src="/theme.js"></script>
  <link rel="stylesheet" href="/style.css">
</head>
<body class="gate">
  <main class="card gate-card">
    <p class="brand"><span class="brand-mark" aria-hidden="true"><svg class="icon" viewBox="0 0 24 24"><path d="{BRAND}"/></svg></span><span>TTS Faster Runner</span></p>
    <h1>{say("gate.title")}</h1>
    <p>{say("gate.invalid" if rejected else "gate.missing")}</p>
    <div class="command"><code>{address}</code></div>
    <p>{say("gate.remember")}</p>
    <p class="hint">{say("gate.lost")}</p>
  </main>
</body>
</html>
""", status_code=401)


def _guard_admin(app, runner):
    """Everything on the admin port needs the admin token. The link printed at start carries it once; the response
    stores it in a cookie and drops it from the address. Admin API calls must also come from the admin page itself:
    the same scheme, host and port, so no other site or service on the same host can act through the browser."""
    token = runner.settings.admin_token().encode()
    cookie = admin_cookie(runner.settings)

    def matches(value):
        return secrets.compare_digest((value or "").encode(), token)

    @app.middleware("http")
    async def check_admin(request: Request, call_next):
        path = request.url.path
        # The client API is not served here: its paths answer 404 rather than ask for a token.
        if path == "/health" or path.startswith("/v1/") or path in GATE_ASSETS:
            return await call_next(request)
        given = request.query_params.get("token")
        if given is not None and matches(given):
            response = RedirectResponse(path, status_code=303)
            response.set_cookie(cookie, token.decode(), max_age=400 * 86400, httponly=True, samesite="strict")
            return response
        stored = request.cookies.get(cookie)
        if not matches(stored):
            if path.startswith("/admin/"):
                return error(request, Text("error.unauthorized"), "unauthorized", 401)
            return gate_page(request, rejected=given is not None or stored is not None)
        origin = request.headers.get("origin")
        if path.startswith("/admin/api/") and origin and origin != f"{request.url.scheme}://{request.url.netloc}":
            return error(request, Text("error.origin"), "invalid_origin", 403)
        return await call_next(request)


def _guard_loopback_names(app):
    """On the loopback address the client API answers only to this computer's own names, so a web page cannot reach
    it by pointing its own name at 127.0.0.1 (DNS rebinding). Over the network clients may use any name."""
    @app.middleware("http")
    async def check_host(request: Request, call_next):
        if request.scope["server"][0] == "127.0.0.1" and request.url.hostname not in ("127.0.0.1", "localhost"):
            return PlainTextResponse("Invalid host header", status_code=400)
        return await call_next(request)


def create_app(runner, *, admin=False):
    """The admin page with its API (admin=True), or the client API. Each is served on its own port."""
    app = FastAPI(title="TTS Faster Runner", docs_url=None, redoc_url=None,
                  openapi_url="/admin/openapi.json" if admin else None)
    app.include_router(health_api())
    _errors(app)
    if not admin:
        app.include_router(public_api(runner))
        _guard_loopback_names(app)
        return app

    _guard_admin(app, runner)
    # Added last, so it runs first: requests for other host names (DNS rebinding) stop before anything else.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", *runner.settings.hosts])
    app.include_router(admin_api(runner))
    # Module scripts need a JavaScript type; some Windows registries map .js to text/plain.
    mimetypes.add_type("text/javascript", ".js")
    app.mount("/", Page(directory=Path(__file__).resolve().parent / "web", html=True))
    return app
