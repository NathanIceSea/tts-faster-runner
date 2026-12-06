from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from .audio import MAX_SAMPLE_BYTES
from .database import RunnerError

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
Key = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160)]
Text = Annotated[str, StringConstraints(min_length=1, max_length=4096)]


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
    name: Name
    model_id: Key
    directory: str = Field(min_length=1, max_length=4096)
    device: Key


class Recipe(Body):
    name: Name
    kind: Literal["qwen-clone", "qwen-preset", "qwen-design", "kokoro-preset"]
    language: Key
    speaker: str = Field(default="", max_length=100)
    instructions: str = Field(default="", max_length=4096)
    sample_id: Key | None = None
    speaker_only: bool = False


class Voice(Body):
    name: Name
    runtime_id: Key
    recipe_id: Key


class SampleMetadata(Body):
    name: Name
    language: Key
    transcript: str = Field(default="", max_length=4096)


class Download(Body):
    model_id: Key
    device: Key


class Preview(Body):
    name: Name
    input: Text
    voice_id: Key | None = None
    runtime_id: Key | None = None
    recipe_id: Key | None = None
    recipe: Recipe | None = None

    @model_validator(mode="after")
    def validate_source(self):
        if self.voice_id and not (self.runtime_id or self.recipe_id or self.recipe):
            return self
        if not self.voice_id and self.runtime_id and bool(self.recipe_id) != bool(self.recipe):
            return self
        raise ValueError("请选择已发布语音，或选择运行配置和一份语音配置。")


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
            return JSONResponse(
                {"error": {"message": "请在本机管理页面操作。", "code": "invalid_origin",
                           "type": "invalid_request_error"}},
                status_code=403,
            )
        return await call_next(request)

    routes = APIRouter(prefix="/admin/api")

    @routes.get("/state")
    def state():
        settings = runner.settings
        return runner.state() | {
            "service": {"data_dir": str(settings.root), "models_dir": str(settings.models_dir),
                        "url": f"http://127.0.0.1:{settings.port}",
                        "lan_url": (f"http://{settings.lan_host}:{settings.lan_port}"
                                    if settings.lan_host else None)},
        }

    @routes.post("/runtimes")
    def create_runtime(payload: Runtime):
        return runner.runtime_save(payload.model_dump())

    @routes.put("/runtimes/{key}")
    def update_runtime(key: str, payload: Runtime):
        return runner.runtime_save(payload.model_dump(), key)

    @routes.post("/downloads", status_code=202)
    def download(payload: Download):
        return runner.start_download(payload.model_id, payload.device)

    @routes.post("/recipes")
    def create_recipe(payload: Recipe):
        return runner.recipe_save(payload.model_dump())

    @routes.put("/recipes/{key}")
    def update_recipe(key: str, payload: Recipe):
        return runner.recipe_save(payload.model_dump(), key)

    @routes.post("/voices")
    def create_voice(payload: Voice):
        return runner.voice_save(payload.model_dump())

    @routes.put("/voices/{key}")
    def update_voice(key: str, payload: Voice):
        return runner.voice_save(payload.model_dump(), key)

    @routes.post("/samples")
    def upload_sample(
        file: Annotated[UploadFile, File()], name: Annotated[Name, Form()],
        language: Annotated[Key, Form()], transcript: Annotated[str, Form(max_length=4096)] = "",
        source: Annotated[Literal["uploaded", "recorded"], Form()] = "uploaded",
    ):
        data = file.file.read(MAX_SAMPLE_BYTES + 1)
        return runner.save_sample(data, {"name": name, "language": language, "transcript": transcript,
                                         "source": source})

    @routes.get("/samples/{sample_id}/audio")
    def sample_audio(sample_id: str):
        return FileResponse(runner.sample(sample_id), media_type="audio/wav")

    @routes.put("/samples/{key}")
    def update_sample(key: str, payload: SampleMetadata):
        return runner.sample_update(key, payload.model_dump())

    @routes.delete("/{table}/{key}", status_code=204)
    def delete(table: Literal["samples", "runtimes", "recipes", "voices"], key: str):
        runner.delete(table, key)
        return Response(status_code=204)

    @routes.post("/preview")
    def preview(payload: Preview):
        return runner.preview(payload.model_dump())

    web = Path(__file__).resolve().parent / "web"
    app.include_router(routes)
    app.mount("/", StaticFiles(directory=web, html=True))
    return app
