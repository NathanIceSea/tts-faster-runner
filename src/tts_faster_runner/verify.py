"""Tell which model a file belongs to from the file's own metadata, never from its bytes alone."""
import hashlib
import json
from pathlib import Path
import re
import struct
import threading

from .catalog import KOKORO_VOICE_LANGUAGE
from .messages import Text

GGUF_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
GGUF_STRING, GGUF_ARRAY = 8, 9
# general.file_type is either a llama.cpp file type number or its name.
GGUF_FILE_TYPES = {0: "F32", 1: "F16", 7: "Q8_0", 15: "Q4_K_M", 32: "BF16"}
# Metadata strings longer than this are not names or labels; the file is damaged.
MAX_STRING = 1 << 20
# A safetensors header lists the tensors; even large models stay far below this.
MAX_HEADER = 100 << 20
_cache = {}
_cache_lock = threading.Lock()


def _cached(kind, path, compute):
    stat = path.stat()
    key = (kind, str(path), stat.st_size, stat.st_mtime_ns)
    with _cache_lock:
        if key in _cache:
            return _cache[key]
    value = compute(path)
    with _cache_lock:
        _cache[key] = value
    return value


def _read(stream, fmt):
    size = struct.calcsize(fmt)
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("GGUF file is truncated")
    return struct.unpack(fmt, data)[0]


def _string(stream):
    length = _read(stream, "<Q")
    if length > MAX_STRING:
        raise ValueError("GGUF string is too long")
    data = stream.read(length)
    if len(data) != length:
        raise ValueError("GGUF file is truncated")
    return data.decode("utf-8", "replace")


def _value(stream, kind):
    if kind in GGUF_SCALARS:
        return _read(stream, GGUF_SCALARS[kind])
    if kind == GGUF_STRING:
        return _string(stream)
    if kind == GGUF_ARRAY:
        item, count = _read(stream, "<I"), _read(stream, "<Q")
        if item in GGUF_SCALARS:
            stream.seek(count * struct.calcsize(GGUF_SCALARS[item]), 1)
        elif item == GGUF_STRING:
            for _ in range(count):
                stream.seek(_read(stream, "<Q"), 1)
        else:
            raise ValueError("unknown GGUF array type")
        return None
    raise ValueError("unknown GGUF value type")


def _gguf(path):
    with path.open("rb") as stream:
        if stream.read(4) != b"GGUF" or _read(stream, "<I") < 2:
            raise ValueError("not a GGUF file")
        _read(stream, "<Q")
        metadata = {}
        for _ in range(_read(stream, "<Q")):
            key = _string(stream)
            metadata[key] = _value(stream, _read(stream, "<I"))
        return metadata


def gguf_metadata(path):
    return _cached("gguf", Path(path), _gguf)


def _safetensors(path):
    """The data types the tensors of a safetensors file are stored in, read from its header."""
    with path.open("rb") as stream:
        length = stream.read(8)
        size = struct.unpack("<Q", length)[0] if len(length) == 8 else 0
        if not 0 < size <= MAX_HEADER:
            raise ValueError("not a safetensors file")
        header = json.loads(stream.read(size))
    return sorted({str(entry["dtype"]) for name, entry in header.items() if name != "__metadata__"})


def safetensors_dtypes(path):
    return _cached("safetensors", Path(path), _safetensors)


def sha256(path):
    def compute(target):
        digest = hashlib.sha256()
        with target.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 24), b""):
                digest.update(chunk)
        return digest.hexdigest()
    return _cached("sha256", Path(path), compute)


def _norm(value):
    return re.sub(r"[\s_\-]", "", str(value)).lower()


def _mismatch(path, key, actual, expected):
    return Text("verify.factMismatch", name=path.name, fact=Text("fact." + key),
                actual=actual if actual is not None else Text("verify.unknown"), expected=expected)


def check(spec, path):
    """Return None when the file fits the spec, or a short reason (a Text) when it does not."""
    path = Path(path)
    if spec.role == "voices":
        if not path.is_dir():
            return Text("verify.noVoicesFolder")
        if not any(item.stem[:2] in KOKORO_VOICE_LANGUAGE for item in path.glob("*.pt")):
            return Text("verify.noVoiceFiles")
        return None
    if not path.is_file() or not path.stat().st_size:
        return Text("verify.missingFile", path=spec.path)
    if path.suffix.lower() == ".json":
        try:
            content = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return Text("verify.unreadable", name=path.name)
        for key, expected in spec.expect:
            actual = content.get(key) if isinstance(content, dict) else None
            if _norm(actual) != _norm(expected):
                return _mismatch(path, key, actual, expected)
        return None
    if path.suffix.lower() == ".safetensors" and spec.expect:
        try:
            dtypes = safetensors_dtypes(path)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return Text("verify.unreadable", name=path.name)
        for key, expected in spec.expect:
            if dtypes != [expected]:
                return _mismatch(path, key, ", ".join(dtypes) or None, expected)
        return None
    if path.suffix.lower() == ".gguf":
        try:
            metadata = gguf_metadata(path)
        except (OSError, ValueError, OverflowError):
            return Text("verify.notGguf", name=path.name)
        for key, expected in spec.expect:
            actual = metadata.get(key)
            if key == "general.file_type" and isinstance(actual, int):
                actual = GGUF_FILE_TYPES.get(actual, actual)
            if _norm(actual) != _norm(expected):
                return _mismatch(path, key, actual, expected)
        return None
    for key, expected in spec.expect:
        if key == "sha256":
            if path.stat().st_size != spec.size or sha256(path) != expected:
                return Text("verify.notOfficial", name=path.name)
    return None


def _other_architecture(reason):
    return reason.key == "verify.factMismatch" and reason.params["fact"] in (
        Text("fact.general.architecture"), Text("fact.model_type"))


def _candidates(spec, directory, preferred):
    """Weights in one file (GGUF, .pth) may have been renamed; the other files are found by their names."""
    if spec.role == "voices":
        return [directory / "voices"]
    suffix = Path(spec.path).suffix
    if suffix not in (".gguf", ".pth"):
        return [directory / spec.path]
    found = sorted(directory.glob("*" + suffix), key=lambda item: (item.name != spec.path, item.name))
    if preferred is not None and preferred in found:
        found.remove(preferred)
        found.insert(0, preferred)
    return found


def locate(model, directory, preferred=None):
    """Find each of the model's files in one directory. Returns (paths, problems), the problems as Text."""
    directory = Path(directory)
    paths, problems = {}, []
    for spec in model.files:
        reasons = []
        for candidate in _candidates(spec, directory, preferred):
            reason = check(spec, candidate)
            if reason is None:
                paths[spec.role] = str(candidate)
                break
            reasons.append(reason)
        else:
            # A file of another kind (wrong architecture) says nothing useful about what is missing.
            related = [reason for reason in reasons if not _other_architecture(reason)]
            problems.append(Text("verify.problem", role=Text("fileRole." + spec.role),
                                 reason=related[0] if related else Text("verify.notInFolder", path=spec.path)))
    return (paths if not problems else None), problems


def scan(root, models, depth=3):
    """Find every model whose files sit together in root or one of its subdirectories."""
    root = Path(root)
    directories, queue = [], [(root, 0)]
    while queue:
        directory, level = queue.pop(0)
        directories.append(directory)
        if level < depth:
            try:
                children = sorted(child for child in directory.iterdir()
                                  if child.is_dir() and not child.name.startswith(".") and child.name != "voices")
            except OSError:
                children = []
            queue.extend((child, level + 1) for child in children)
    results, seen = [], set()
    for directory in directories:
        if not (any(directory.glob("*.gguf")) or any(directory.glob("*.pth")) or (directory / "model.safetensors").is_file()):
            continue
        for model in models:
            if model.id in seen:
                continue
            paths, _ = locate(model, directory)
            if paths:
                seen.add(model.id)
                results.append({"model_id": model.id, "directory": str(directory), "paths": paths})
    return results
