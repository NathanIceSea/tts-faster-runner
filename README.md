# TTS Faster Runner

[简体中文](README.zh-CN.md)

TTS Faster Runner runs the open-source text-to-speech models Qwen3-TTS and Kokoro locally. You can manage models and runtime environments and design, preview, and clone voices in the web interface, then call saved voices through an OpenAI-compatible API. It supports Windows and Linux with NVIDIA CUDA for GPU inference, including a qwentts.cpp backend optimized for RTX Turing GPUs, while Kokoro can also run on a CPU.

- A **voice** is a saved configuration, callable by its voice ID, that specifies a model, an inference backend, a device, and voice settings such as a built-in speaker, a description, or a reference sample.
- A **model** is a specific set of weights, such as Qwen3-TTS 1.7B Base in GGUF Q8_0. A **model family** groups related models on the Models page.
- An **inference backend** uses a framework such as GGML or PyTorch to run the model on a compatible device, with the available choices determined by the weight format and your hardware.

## Install

Install the wheel from the [latest GitHub release](https://github.com/NathanIceSea/tts-faster-runner/releases/latest) into a virtual environment in a directory you choose for Runner and its Python dependencies, then use the **Runtime** page to install the inference components you need after starting the service.

Runner supports Python 3.12 and 3.13, with 3.12 required for Kokoro. [uv](https://docs.astral.sh/uv/) can select Python 3.12 and download it on demand, while the Python + pip path uses an existing supported version. Both methods make pip available in the virtual environment for the commands on the **Runtime** page, with uv doing so through `--seed`.

### Windows (PowerShell)

Choose an installation directory and keep these variables in the current terminal.

```powershell
$runnerEnv = 'D:\tts-faster-runner-env'
$runnerPython = Join-Path $runnerEnv 'Scripts\python.exe'
```

With uv, create the virtual environment in the installation directory you selected.

```powershell
uv venv --python 3.12 --seed $runnerEnv
```

With Python + pip, check that `python --version` shows a supported version, then create the environment.

```powershell
python -m venv $runnerEnv
```

Query GitHub Releases for the latest Runner wheel and keep its URL in the current terminal for the installation command.

```powershell
$release = Invoke-RestMethod 'https://api.github.com/repos/NathanIceSea/tts-faster-runner/releases/latest'
$runnerWheel = ($release.assets | Where-Object name -Like 'tts_faster_runner-*-py3-none-any.whl' |
    Select-Object -First 1).browser_download_url
if (-not $runnerWheel) { throw 'The latest release has no Runner wheel.' }
```

With uv, install the wheel into the virtual environment you just created.

```powershell
uv pip install --python $runnerPython $runnerWheel
```

With Python + pip, use the environment's Python to install the wheel.

```powershell
& $runnerPython -m pip install --upgrade $runnerWheel
```

### Linux (shell)

Choose a directory the account running Runner can write to, such as `$HOME/.local/share/tts-faster-runner-env` if `/opt` is unavailable.

```bash
runner_env=/opt/tts-faster-runner-env
runner_python="$runner_env/bin/python"
```

With uv, create the virtual environment in the installation directory you selected.

```bash
uv venv --python 3.12 --seed "$runner_env"
```

With Python + pip, check that `python3 --version` shows a supported version. If `venv` is missing, install the package for your Python version, such as [`python3-venv`](https://packages.debian.org/stable/python3-venv) for Debian's default Python.

```bash
python3 -m venv "$runner_env"
```

Use the virtual environment's Python to look up the latest Runner wheel and keep its URL for the installation command.

```bash
runner_wheel=$("$runner_python" - <<'PY'
import json
from fnmatch import fnmatchcase
from urllib.request import urlopen

with urlopen("https://api.github.com/repos/NathanIceSea/tts-faster-runner/releases/latest", timeout=20) as response:
    assets = json.load(response)["assets"]
for asset in assets:
    if fnmatchcase(asset["name"], "tts_faster_runner-*-py3-none-any.whl"):
        print(asset["browser_download_url"])
        break
else:
    raise SystemExit("The latest release has no Runner wheel.")
PY
)
```

With uv, install the wheel into the virtual environment you just created.

```bash
uv pip install --python "$runner_python" "$runner_wheel"
```

With Python + pip, use the environment's Python to install the wheel.

```bash
"$runner_python" -m pip install --upgrade "$runner_wheel"
```

## Choose a data directory and start Runner

Before starting Runner for the first time, choose the **data directory** where it will keep your voices, samples, downloaded model weights, and logs. Windows defaults to `%LOCALAPPDATA%\tts-faster-runner` and Linux defaults to `~/.local/share/tts-faster-runner`. Set `TTS_FASTER_RUNNER_DATA_DIR` to use a different location, or pass `--data-dir` to override that environment variable for a particular launch.

Choose either launch method for your platform and substitute your own virtual environment path if you used a different installation directory.

### Windows

Run the activation script before starting the service from the virtual environment.

```powershell
$env:TTS_FASTER_RUNNER_DATA_DIR = 'D:\tts-faster-runner-data'
& 'D:\tts-faster-runner-env\Scripts\Activate.ps1'
tts-faster-runner serve --open
```

To launch directly, use the Python executable in the virtual environment.

```powershell
$env:TTS_FASTER_RUNNER_DATA_DIR = 'D:\tts-faster-runner-data'
& 'D:\tts-faster-runner-env\Scripts\python.exe' -m tts_faster_runner serve --open
```

### Linux

Activate the virtual environment in your shell before starting the service.

```bash
export TTS_FASTER_RUNNER_DATA_DIR="$HOME/tts-faster-runner-data"
. /opt/tts-faster-runner-env/bin/activate
tts-faster-runner serve
```

To launch directly, use the Python executable in the virtual environment.

```bash
export TTS_FASTER_RUNNER_DATA_DIR="$HOME/tts-faster-runner-data"
/opt/tts-faster-runner-env/bin/python -m tts_faster_runner serve
```

To access the admin interface, open the token-bearing URL printed at startup or let Runner open it automatically with `--open` on a machine with a browser. Runner runs one service instance at a time, even if you choose other ports or a different data directory.

## Generate audio

- In **Runtime**, follow the **Install commands** for your hardware and click **Check again** after installing the framework and backend. For PyTorch, choose a build compatible with the backend and device first.
- In **Models**, download compatible weights, select existing local files, or use the folder scan to recognize several local models at once.
- In **Studio**, choose a model, backend, and device, then set the voice parameters or import an existing voice to compare adjustments. After generating audio, use **Save as new voice** to get a voice ID for clients or **Save as sample** to keep the audio.

Use an existing audio sample for cloning from **Samples**, or generate one with a voice description first and use it as the reference for a Base model. The sample library accepts uploaded or recorded 16-bit PCM WAV audio from 8 to 96 kHz (mono or stereo, 0.25 to 120 seconds, up to 12 MiB). In Studio, **Load settings** keeps your current text and seed. To repeat an earlier run, copy its text and seed from the result card.

## Update or uninstall

To **update**, stop Runner with `Ctrl+C`, look up the latest wheel, and rerun the install command for your existing environment. If you opened a new terminal, set the installation path variables again and use the same data directory when restarting.

To **uninstall**, stop Runner before running the command that matches your platform and installer.

| Platform | uv | Python + pip |
| --- | --- | --- |
| Windows | `uv pip uninstall --python $runnerPython tts-faster-runner` | `& $runnerPython -m pip uninstall tts-faster-runner` |
| Linux | `uv pip uninstall --python "$runner_python" tts-faster-runner` | `"$runner_python" -m pip uninstall tts-faster-runner` |

To reclaim space used by the dependencies, delete the dedicated virtual environment directory. Keep the data directory if you want to reuse your voices, samples, or models.

## Supported models and runtimes

| Model family | Weights | Voice features |
| --- | --- | --- |
| Qwen3-TTS 0.6B and 1.7B Base | GGUF Q8_0, GGUF Q4_K_M, Safetensors BF16 | Clone a reference sample, with an option to use its timbre only |
| Qwen3-TTS 0.6B and 1.7B CustomVoice | GGUF Q8_0, GGUF Q4_K_M, Safetensors BF16 | Built-in speakers, with optional voice instructions on 1.7B |
| Qwen3-TTS 1.7B VoiceDesign | GGUF Q8_0, GGUF Q4_K_M, Safetensors BF16 | Design a voice from a text description |
| Kokoro v1.0 and v1.1-zh | PTH FP32 | Built-in voices for Mandarin, American English, and British English, depending on the installed voice files |

| Backend | Weights and device | Framework and libraries |
| --- | --- | --- |
| qwentts.cpp | Qwen3-TTS GGUF on NVIDIA Turing (compute capability 7.5) | Bundled GGML CUDA build, NumPy, SciPy |
| faster-qwen3-tts | Qwen3-TTS Safetensors BF16 on NVIDIA Turing or newer with a compatible CUDA build | PyTorch with CUDA Graphs, `qwen-tts-hf`, Transformers 5.15.1, torchaudio, NumPy, SciPy |
| Kokoro | Kokoro PTH on CPU or a supported NVIDIA GPU | PyTorch, misaki and language packages, NumPy, SciPy, and spaCy's `en_core_web_sm` for English voices |

The qwentts.cpp wheel requires glibc 2.35 or newer on Linux. For PyTorch, the Runtime page shows the builds available for your hardware. Choose the CPU build first if you only use Kokoro on CPU, especially on Linux, where a default installation can bring in CUDA libraries. NumPy and SciPy are installed with Runner.

## Connect a client or serve on a LAN

Both services listen on `127.0.0.1` by default, with the admin interface and API on port **17800** and the OpenAI-compatible client API on port **17801**. To listen on the LAN as well, add `--lan-host 192.168.1.25` to the startup command with your server's LAN IPv4 address, and use `--port` or `--api-port` to change the corresponding port if needed.

Use the printed token-bearing URL for admin access, and enable LAN access on a network you trust because the client API is unauthenticated and connections use plain HTTP.

Set the client base URL to `http://127.0.0.1:17801/v1`, replacing `127.0.0.1` with the server's LAN address for another device. Replace `YOUR_VOICE_ID` below with a voice ID from the **Voices** page or `GET /v1/audio/voices`. Use `tts-1` for the model so Runner uses the model saved with the voice.

```bash
curl -f http://127.0.0.1:17801/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"tts-1","voice":"YOUR_VOICE_ID","input":"A bell rang across the valley.","response_format":"wav"}' \
  -o speech.wav
```

`GET /v1/models` lists available models. Speech accepts `speed` and outputs MP3 by default, with WAV and raw PCM as alternatives. If an OpenAI client requires an API key field, enter any placeholder value.

## Storage and configuration

- Downloaded weights go to `models/` in the data directory by default. To store them elsewhere, set `models_dir` to an absolute path in `server.toml` in the data directory. This directory is reserved for downloads. Select existing model files outside it, where they remain under your control.
- To move your data, stop Runner, copy the data directory, and start with the new path. Update any configured paths to external model files if those files moved.
- The installation path determines where the virtual environment is stored. To choose where package downloads are cached, set `UV_CACHE_DIR` or `PIP_CACHE_DIR` before running the corresponding installer.

## Development

In a checkout, use Python 3.12 or 3.13 in a development environment. Install Node.js to check the admin scripts.

```bash
python -m pip install -e ".[test]" build
python -m pytest
git ls-files '*.js' | xargs -n 1 node --check
python -m build
```

The commands above use a POSIX shell, including Git Bash on Windows. Tests use stand-ins for inference and run without model weights or a GPU. CI checks Windows and Linux, including the admin assets in the wheel. Push a `vX.Y.Z` tag that matches `__version__` to publish the tested wheel and source distribution to GitHub Releases.

See [Design](docs/DESIGN.md) for the project's concepts and implementation. Code is released under the [MIT License](LICENSE). Backends, libraries, and model weights follow their own licenses.
