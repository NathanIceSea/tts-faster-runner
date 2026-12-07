import mimetypes
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import APIRouter, FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from .audio import MAX_SAMPLE_BYTES
from .database import RunnerError

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
Key = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160)]
Text = Annotated[str, StringConstraints(min_length=1, max_length=4096)]
Note = Annotated[str, Field(default="", max_length=4096)]
PathText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4096)]


class Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class VoiceRef(Body):
    id: Key


class Speech(Body):
    model: Key
    input: Text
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
    input: Text


class Location(Body):
    path: PathText


class ScanApply(Body):
    path: PathText
    model_ids: list[Key]


def _errors(app):
    @app.exception_handler(RunnerError)
    async def runner_error(request, exc):
        return JSONResponse({"error": {"message": str(exc), "code": exc.code,
                                       "type": "server_error" if exc.status >= 500 else "invalid_request_error"}},
                            status_code=exc.status)

    @app.exception_handler(RequestValidationError)
    async def request_error(request, exc):
        problem = exc.errors()[0]
        parameter = ".".join(str(part) for part in problem["loc"] if part != "body")
        return JSONResponse({"error": {"message": f"{parameter or '请求'}：{problem['msg']}",
                                       "type": "invalid_request_error", "code": "invalid_request", "param": parameter}},
                            status_code=400)


def public_api(runner):
    routes = APIRouter()

    @routes.get("/health")
    def health():
        return {"status": "ok"}

    @routes.get("/v1/models")
    def models():
        return {"object": "list", "data": runner.list_models()}

    @routes.get("/v1/audio/voices")
    def voices():
        return {"object": "list", "data": runner.list_voices()}

    @routes.post("/v1/audio/speech")
    def speech(payload: Speech):
        audio, mime = runner.speech(payload.model_dump())
        return Response(audio, media_type=mime)

    return routes


def admin_api(runner):
    routes = APIRouter(prefix="/admin/api")

    @routes.get("/state")
    def state():
        settings = runner.settings
        return runner.state() | {
            "service": {"data_dir": str(settings.root), "models_dir": str(settings.models_dir),
                        "url": f"http://127.0.0.1:{settings.port}",
                        "lan_url": f"http://{settings.lan_host}:{settings.lan_port}" if settings.lan_host else None},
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


def create_app(runner, *, admin=False):
    app = FastAPI(title="TTS Faster Runner", docs_url=None, redoc_url=None,
                  openapi_url="/admin/openapi.json" if admin else None)
    app.include_router(public_api(runner))
    _errors(app)
    if not admin:
        return app

    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @app.middleware("http")
    async def check_admin_origin(request: Request, call_next):
        origin = request.headers.get("origin")
        local_origin = f"{request.url.scheme}://{request.url.netloc}"
        if request.url.path.startswith("/admin/api/") and origin and origin != local_origin:
            return JSONResponse({"error": {"message": "请在本机管理页面操作。", "code": "invalid_origin",
                                           "type": "invalid_request_error"}}, status_code=403)
        return await call_next(request)

    app.include_router(admin_api(runner))
    # Module scripts need a JavaScript type; some Windows registries map .js to text/plain.
    mimetypes.add_type("text/javascript", ".js")
    app.mount("/", Page(directory=Path(__file__).resolve().parent / "web", html=True))
    return app
