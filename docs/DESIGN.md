# TTS Faster Runner Design

TTS Faster Runner turns local speech synthesis models into voices that clients can use by ID. A voice author can tune and save a configuration in the browser, while a client can request audio through an OpenAI-compatible API. The service coordinates both entry points and delegates model loading and synthesis to workers.

```mermaid
flowchart LR
    Author["Voice author"] --> Admin["Management UI and API"]
    Client["Client"] --> Speech["Speech API"]
    Admin --> Runner["Runner service"]
    Speech --> Runner
    Runner -->|Dispatches synthesis| Worker["Inference worker for a device"]
    Runner -->|Manages records and files| Storage["Local storage"]
    Worker -->|Loads model weights| Storage
```

The [README](../README.md) provides installation steps, usage examples, and the support matrix. This document describes the product model, its workflows, and the mechanisms that enforce them.

## Product Model

A voice is the durable configuration at the center of the product. A specific model determines the inputs it accepts, a backend and device determine where it runs, and the voice parameters determine how it sounds. Audio produced while tuning can become a sample and serve as input for another voice.

### System Scope

Runner supports two users of the same synthesis service. The author chooses how a voice sounds and where it runs. The client selects a saved voice and supplies the text to speak.

#### Local Voice Authoring

The web interface lets an author prepare models and dependencies, tune voices, and build a library of reference audio. The Models and Runtime pages prepare the inputs to synthesis. Voices manages saved configurations, Studio provides a place to experiment, and Samples maintains the audio that can be reused. Status exposes the service's connection details, loaded models, and recent failures.

Model execution and audio storage are local to the machine running Runner. That machine can be a desktop or a headless server, with the browser running on another device when LAN access is enabled.

#### Client Speech Synthesis

A client uses a voice ID to refer to a configuration the author has saved. The voice encapsulates model and runtime choices so integrations can keep the same reference as the author refines a voice.

Clients can discover models and available voices and request rendered audio. This surface is designed for synthesis, with a small request contract that fits clients built for the OpenAI speech interface.

### Voice Configuration

Saved voices and Studio drafts use the same configuration structure. They carry a model, a backend and device, and the parameter values accepted by that model.

#### Saved Voices and Stable IDs

Saving a configuration as a voice gives it a name and an application-assigned ID. The name helps authors and clients recognize the voice, and the ID is the reference used for synthesis. Editing a voice preserves that ID, while creating a copy or saving a new voice gives the new configuration its own identity.

#### Models and Model Families

A model identifies a concrete set of weights by checkpoint, fine-tune, format, and quantization. Separate GGUF quantizations and a Safetensors release can therefore appear as separate models under the same family. The built-in catalog defines recognized models, and a deployment supplies the files for the entries it wants to run.

A model family groups related entries on the Models page. The individual model defines its accepted voice parameters and backends, allowing variants to differ in supported features or available speakers.

#### Backend and Device Selection

A voice explicitly selects a backend that can load its model and a device that backend can drive. This gives the author control over where a voice runs and allows frequently used voices to be placed on different devices when that avoids repeated loads.

A saved GPU choice refers to a physical card by its UUID. Runner sorts all detected cards by model name, breaks ties by UUID, and numbers them from zero before filtering them by backend. The interface shows the same name and number everywhere, such as NVIDIA GeForce RTX 2080 (GPU 0). Adding or removing a card can change these numbers without changing which card a voice selects.

Each backend can see a different subset of cards in a different order. Runner matches the physical UUIDs to that backend's local execution ordinals. A saved voice retains its binding when a card disappears. The editor distinguishes a missing device from a detected device that the selected backend cannot use.

The backend uses a framework such as GGML or PyTorch and may depend on additional libraries or language resources. The Runtime page exposes these layers for diagnosis. A voice stores the backend and device, while the Python environment that supplies their dependencies is configured for the deployment.

#### Model-Specific Voice Parameters

The model defines the fields the author can set and the values each field accepts. Language values map directly to the model's choices, while built-in speaker options depend on the model and its available voice files. A design model can require a description, a supported preset speaker model can accept optional style instructions, and a cloning model can accept a sample as reference audio.

Cloning uses both the reference audio and its transcript when the author wants to reproduce aspects of the delivery. Timbre-only cloning uses the audio and allows the transcript to be empty.

### Audio Assets

Studio uses temporary audio for comparisons and the sample library holds audio the author intends to keep. Both can be played, while a saved sample can also become an input to a new configuration.

#### Temporary Generations

A generation pairs the audio from a Studio run with a record of the configuration used to produce it. Keeping several temporary results lets the author compare outcomes during a single tuning session. Playing, saving, and discarding these results remain available if the model files go away.

#### Saved Samples and Reference Audio

A sample is saved audio with a name, transcript, and optional note. It can come from a recording, an upload, or a Studio generation. The sample record includes its creation time, duration, sample rate, and source. A sample saved from Studio also retains the generation's provenance.

A cloning configuration refers to the sample by ID, which lets authors rename it and share the same reference across voices. Audio from a sample can be previewed before the author chooses it as a reference.

## Product Workflows

The author prepares the input assets and checks the runtime before tuning a voice. Runner applies the same availability rules when it displays saved voices and when it accepts a request to generate audio.

### Preparing Models and Runtimes

Model preparation establishes which weight files Runner can load. Runtime preparation establishes which backends and devices can use those files on the current machine.

#### Downloaded and User-Provided Weights

Each catalog entry can be supplied by a download from a pinned repository revision or by attaching existing files. Both paths make the same model entry ready once its required files pass verification. A directory scan can recognize several catalog entries at once, and the author confirms which matches to use.

The model view shows the action that fits the current state. Runner can download, cancel, or retry a download. The download directory is reserved for Runner. Paths supplied by the user must be outside it, including the targets of linked files and folders. Directory scans skip the managed tree. Runner resolves paths and compares normalized names while retaining the filesystem spelling for access. For user-managed files the available actions edit or remove the association. If a recorded location becomes invalid, the model becomes unavailable and the saved association gives the author a starting point for repair.

#### Model Identity Verification

Verification checks the facts that distinguish the model entry. GGUF headers identify the architecture, model type, size, and quantization, with checks for the matching speech tokenizer. Official Qwen3-TTS Safetensors models use their repository layout and configuration together with the tensor data type. Kokoro uses a hash for its official weights and checks for the files needed by the model, including an available voice collection.

Format-specific checks allow a compatible local GGUF conversion to be recognized by its metadata. Runner also checks that GGUF and Safetensors tensor descriptions fit the data in each file. Downloads must match the catalog sizes for individual files. Registration and subsequent readiness checks share these rules. A bounded cache reuses metadata and digest results for unchanged files, keyed by resolved path, file identity, size and modification time.

#### Hardware and Dependency Detection

Detection starts with the machine's hardware and probes the backends that can run on it. A probe checks the framework build, imports required modules and backend entry points, and enumerates devices in the Python environment selected for that backend. A small arithmetic operation tests PyTorch execution on each visible CUDA device without loading model weights. A GPU enters the device choices only when the backend and framework can use that GPU. The Runtime page reports the CPU and the detected GPUs as devices, including NVIDIA driver and CUDA information with the corresponding GPU.

Backend requirements and language-specific requirements are tracked separately. A missing required library blocks the backend, while a missing language resource blocks synthesis for the affected language and explains its availability in the editor. The page gives installation commands for components the user can add and offers CPU or CUDA builds of PyTorch where appropriate. The driver and supported GPU targets determine the eligible CUDA build, and the user controls installation and the size of the resulting environment.

### Working with Voice Configurations

Runner uses one set of configuration rules for editing saved voices and tuning drafts. The editor helps authors keep valid settings as they change models, and the service checks the submitted configuration before accepting it.

#### Configuration Validity and Runtime Readiness

Validity establishes whether a configuration can be saved. It requires a ready model, a supported backend, a valid device selection, and well-formed parameters. When detection has identified the backend's devices, the choice must match one of them. While detection is pending, Runner checks that the device type is compatible with the backend.

Runtime readiness establishes whether a configuration can produce audio now. It also checks the current backend and device status, language requirements, and referenced sample or speaker files. The management view, client voice list, client synthesis, and Studio generation share that decision and its failure reasons. The management view can show a check in progress, while synthesis waits a bounded time for just the selected backend.

#### Parameter Compatibility When Switching Models

On a model change, the editor carries over values the new model can still accept and resolves the rest using that model's defaults. It evaluates the new model's choices and available speaker files directly, so the same rule applies to a change within a family and a change across families.

The device selection is resolved in the context of its backend. When the backend stays selected, the editor preserves the device choice and can flag it if detection reports the device missing. When the backend changes, the editor selects a device for the new backend and prefers the CPU when available. The resulting fields are visible before the author saves.

#### Editing, Importing, and Saving as a New Voice

Studio holds a draft that can start from custom settings or from a saved voice. The author chooses an import source and applies the import explicitly, which lets them browse saved voices while preserving their current draft. After an import, Studio can show that the draft differs from the selected saved configuration.

When restoring a draft from browser storage, Studio drops a stale device choice and applies the usual device default once detection confirms the mismatch. The other settings, input text, and seed stay intact. Pending or failed checks leave the choice in place. Explicitly importing a configuration preserves its binding so the author can inspect and change it.

Studio shares the voice editor for model, runtime, and parameter selection. Saving as a new voice asks for a name and registers a new ID. Updates to a voice that clients already call are made in the Voices page, where the author explicitly edits that saved configuration.

### Generating and Reusing Audio

A Studio run turns a draft and input text into audio for comparison. A client request resolves its voice ID to a saved configuration and uses the same validation and rendering path.

#### Studio Preview and Client Requests

Studio retains each successful run as a temporary result with its settings and timing. The author can listen to the results and load a previous configuration back into the editor. Client requests return audio directly to the caller, with the saved voice supplying the model and settings.

For clients that expect a generic model name, `tts-1` delegates model selection to the voice. A request using an explicit compatible model can supply per-request instructions when that model accepts them. Such instructions apply to the request, and the saved configuration stays available as the base for later calls.

#### Configuration Snapshots and Repeatability

A Studio result records the model, backend, device, parameter values, text, and effective seed. Runner generates a random seed when the author leaves it blank. Loading settings restores only the voice configuration. Studio keeps the current input text and seed field, including a blank seed, so the author can compare configurations under the same input conditions. To repeat a particular run, the author can copy its text and seed from the result.

Repeatability depends on the same effective inputs, including the model files, runtime, and reference audio and transcript when used. The snapshot stores parameter values and the reference sample ID, along with the sample name at the time of generation. Audio and transcript are read from the referenced sample when it is used again, so changes to that sample can change a subsequent render. Capturing the run's configuration lets the result retain its meaning when a saved voice is renamed, edited, or deleted.

#### Saving Samples and Using Them for Cloning

Keeping an audio result is an explicit action. A successful save creates a sample with the result's provenance and removes the result from the transient list. The same sample validation applies to recordings, uploads, and saved results. Longer generations can still be played in Studio even when their duration exceeds the reference-sample limit.

A saved sample can be opened in Studio as the reference for a ready cloning model, then used to create a new voice. For example, an author can generate candidates from a VoiceDesign description, save a preferred result, and use it as the reference for a Base model. A generated sample with a complete configuration can also be used to save that configuration as a new voice.

## System Architecture

Runner keeps request handling and durable state in the main service, and gives each active inference device its own worker process. This division lets the service share product rules across interfaces and manage loaded models at the device boundary.

### Service Interfaces

The management interface and client API serve different callers through separate listeners tied to the same service. Changes to a saved voice take effect for subsequent client requests that refer to it.

#### Management Interface and Client API

The management listener serves the web interface and its API for models, runtime detection, voices, samples, and Studio results. The client listener serves model and voice discovery and speech synthesis. Both expose health checks, so the admin view and external clients can monitor the service at their respective addresses.

Management state refreshes more frequently during downloads and detection so the UI can present progress. During idle periods it checks connectivity less often and refreshes state when the connection returns.

#### Authentication and Network Exposure

Management requires authorization because it can change persistent records, expose local paths, and delete application-managed files. The startup link exchanges a persistent admin token for an HTTP-only browser cookie and redirects to an address without the token. Management requests also use an allowed host, and the admin API checks that a supplied browser origin matches the listener's origin.

Both listeners bind to loopback by default. Setting a LAN address adds that address to both listeners for remote use on the local network. The client API is unauthenticated for compatibility with speech clients that accept an address, a model, and a voice ID. LAN deployment assumes a trusted network because this access uses plain HTTP.

Microphone recording depends on the browser's secure-context rules. When a plain HTTP LAN page cannot use the microphone, authors can supply reference audio through file upload. The interface also provides a copy fallback for browsers that withhold the clipboard API on such pages.

#### Locale-Independent Data and Localized Responses

Model, backend, language, and parameter identifiers have stable meanings across languages. Runner stores these values as data and renders labels and configuration summaries for the current display language. User-entered names, transcripts, notes, and synthesis text keep the user's language.

The browser translates its controls and sends its locale when requesting labels or errors from the server. Server-provided descriptions and structured errors also serve the CLI and client API. Keeping those messages with the service gives all consumers the same wording for a given outcome.

### Inference Execution

An inference backend adapts the model's expected input and output to a common synthesis operation. The service handles validation, request preparation, and audio delivery, leaving backend-specific preprocessing and model execution with the worker.

#### Backend Strategy and Hardware Support

The available backend paths reflect the model formats and the hardware they target. qwentts.cpp runs quantized Qwen3-TTS GGUF weights with a GGML CUDA build optimized for RTX Turing GPUs. The tested Turing build determines the GPUs that Runner offers for this path, and quantized weights reduce the memory needed for the model.

The faster-qwen3-tts backend runs the official BF16 weights with PyTorch and CUDA Graphs on compatible NVIDIA GPUs, including Turing and newer generations. This path retains the official model format and reuses the upstream CUDA Graph implementation. Kokoro keeps the model's voice files and misaki language processing and can use either the CPU or a compatible CUDA device with PyTorch.

#### Python Environment Binding

A deployment can assign a Python interpreter to a backend. Probes and workers for that backend use the same selected interpreter, which keeps dependency detection aligned with execution. Backends without an explicit assignment use the interpreter running the main service.

The current process launch adds Runner's package directory to the child's import path so the child can use the same application code. In a wheel installation that path is the main environment's package directory. As a result, selecting another interpreter changes where the backend runs, while imports can still resolve packages from the main environment. This matters when environments carry different builds of a dependency or use different Python versions.

#### Text Segmentation and Audio Encoding

The service segments long input at natural boundaries within the model's text limit. It keeps sentence punctuation and avoids breaking decimals, URLs, and supported word forms when choosing a cut point. The backend then applies its own tokenizer or phoneme pipeline and can segment further to satisfy its model's limits.

For Kokoro Mandarin with embedded English, the worker uses the installed English pipeline when available, falls back to eSpeak, and can omit English words that it cannot convert to phonemes. That fallback lets Mandarin synthesis continue without initiating an installation. Dedicated English voices have their own dependency check.

Workers return audio for the service to encode. Studio uses WAV for preview, while clients can request MP3, WAV, or raw PCM and can apply speed changes during output processing. Studio reports real-time factor as elapsed rendering time divided by audio duration, including device wait, model loading, synthesis, and encoding.

#### Device Scheduling and Loaded Model Reuse

Each active device has one worker slot and handles synthesis requests serially. Different devices can run independently. Requests with the same model, backend, physical device and weight paths reuse the loaded worker while its environment remains unchanged. A runtime check compares the interpreter, backend and framework versions, framework build, dependency versions and availability, and the device mapping. A change retires the affected worker after any active request finishes. The next request loads the model on demand.

Model loading and synthesis have a ten-minute worker communication timeout, which accommodates slow storage and substantial CPU work. Interrupted worker communication releases the slot so a later request can start a fresh worker. For seeded output, the worker passes a seed to the backend for each segment. The faster-qwen3-tts worker captures its CUDA Graph during loading so that graph setup happens before the first seeded synthesis call.

### Persistence and Recovery

Runner manages durable records and large files together. The database stores identities, settings, and relationships, while audio and model artifacts remain as files that can be loaded, played, or removed separately.

#### Persistent Records and Temporary Files

The configured data directory holds durable records and sample audio, with an optional separate location for managed model weights.

| Stored data | Lifetime and owner |
| --- | --- |
| Voices, sample metadata, external model locations, and registered downloads | SQLite records survive service restarts |
| Saved sample audio and downloaded weights | Local files managed by Runner, with downloaded weights stored in the configured models directory |
| User-provided weights | Files stay in the user's chosen location, and Runner stores the association |
| Studio results | Audio is stored in temporary files and results are indexed in memory for the current service session |

Registering a download follows file verification. Completion checks the job's identity and running state before recording readiness so Runner can drop a replaced job's result. Cancellation and failure leave the model available for another attempt, and failed verification or registration produces a failure status.

#### Sample References and Shared Model Files

A saved voice's reference protects the sample from deletion. Voices that use a transcript also protect it from being cleared. Generation provenance can keep the original sample name for display, while a usable reference still requires the underlying sample.

A weight file can serve several model entries. For example, GGUF models at the same quantization can share a tokenizer from the same repository revision. Removing a download preserves files that other registered downloads still reference. Runner releases workers that hold the model when its files are deleted or its binding changes, so subsequent requests load the current files.

For managed files, Runner completes deletion of the required files before committing the corresponding record removal. If deletion fails, the record stays available for retry. Removing model files or a location keeps the saved voices, which can become available again when the files are restored.

#### Startup Cleanup, Shutdown, and Diagnostics

One service instance manages the host's devices. Startup reserves an operating system name before binding the listeners or initializing the data directory, even when the requested ports and data directory differ. Windows uses a global named mutex and Linux uses an abstract socket within the network namespace. Process exit releases the reservation, allowing the next instance to clear stale temporary generations. During a session, Runner bounds the number of retained Studio results and removes the oldest when the limit is reached.

On shutdown, Runner terminates active download processes and closes inference workers. Workers normally stop when their connection closes, with termination available if a process fails to exit. The status view shows the loaded model per device, recent errors, and logs. Detection failures end the check with an error and put diagnostic details in the detection log. Worker and detection logs rotate by size. Successful download logs are removed, and failed download logs are retained for inspection and can be deleted.
