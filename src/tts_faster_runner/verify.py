"""Check model identity, tensor bounds and catalog-specific integrity without loading weights."""
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import unicodedata

from .catalog import KOKORO_VOICE_LANGUAGE
from .messages import Text

GGUF_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
GGUF_STRING, GGUF_ARRAY = 8, 9
# general.file_type is either a llama.cpp file type number or its name.
GGUF_FILE_TYPES = {0: "F32", 1: "F16", 7: "Q8_0", 15: "Q4_K_M", 32: "BF16"}
# GGML tensor type -> (elements per block, bytes per block). A quantized file can mix
# floating-point tensors and different quantizations, including Q6_K in a Q4_K_M file.
GGML_BLOCKS = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24),
    8: (32, 34), 9: (32, 36), 10: (256, 84), 11: (256, 110), 12: (256, 144),
    13: (256, 176), 14: (256, 210), 15: (256, 292), 24: (1, 1), 25: (1, 2),
    26: (1, 4), 27: (1, 8), 28: (1, 8), 30: (1, 2),
}
TENSOR_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "BOOL": 1,
                **{f"{kind}{bits}": bits // 8 for kind in ("I", "U") for bits in (8, 16, 32, 64)}}
# Metadata strings longer than this are not names or labels; the file is damaged.
MAX_STRING = 1 << 20
# A safetensors header lists the tensors; even large models stay far below this.
MAX_HEADER = 100 << 20


def normalized(path):
    """Use canonical Unicode and the platform's case convention for comparisons only."""
    name = os.path.normcase(path)
    if os.name == "nt":
        # Extended Windows paths can name the same drive or network share.
        if name.startswith("\\\\?\\unc\\"):
            name = "\\\\" + name[8:]
        elif name.startswith("\\\\?\\") and name[5:7] == ":\\":
            name = name[4:]
    return Path(unicodedata.normalize("NFC", name))


def path_key(path):
    return normalized(path.resolve())


def managed(path, models_dir):
    # Check both the directory entry and its target, including junctions and symlinked parents.
    root = normalized(models_dir)  # Settings resolves the managed root once.
    entry = normalized(os.path.abspath(path))
    return entry.is_relative_to(root) or path_key(path).is_relative_to(root)


def _cached(path, read):
    stat = path.stat()
    return _read_version(path.resolve(), read, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)


@lru_cache(maxsize=128)
def _read_version(path, read, *version):
    return read(path)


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


class InvalidStructure(ValueError):
    pass


def _gguf_tensors(stream, count, alignment):
    if not count or type(alignment) is not int or alignment <= 0 or alignment % 8:
        raise InvalidStructure
    ranges = []
    for _ in range(count):
        _string(stream)
        rank = _read(stream, "<I")
        if not 1 <= rank <= 4:
            raise InvalidStructure
        shape = [_read(stream, "<Q") for _ in range(rank)]
        block = GGML_BLOCKS.get(_read(stream, "<I"))
        offset = _read(stream, "<Q")
        if not block or not all(shape) or shape[0] % block[0] or offset % alignment:
            raise InvalidStructure
        ranges.append((offset, offset + math.prod(shape) // block[0] * block[1]))
    start = (stream.tell() + alignment - 1) // alignment * alignment
    available = stream.seek(0, 2) - start
    previous = 0
    for offset, end in sorted(ranges):
        if offset < previous or end > available:
            raise InvalidStructure
        previous = end


def _gguf(path):
    with path.open("rb") as stream:
        if stream.read(4) != b"GGUF" or _read(stream, "<I") < 2:
            raise ValueError("not a GGUF file")
        count = _read(stream, "<Q")
        metadata = {}
        for _ in range(_read(stream, "<Q")):
            key = _string(stream)
            metadata[key] = _value(stream, _read(stream, "<I"))
        try:
            _gguf_tensors(stream, count, metadata.get("general.alignment", 32))
        except ValueError as exc:
            raise InvalidStructure from exc
        return metadata


def _safetensors(path):
    """The data types the tensors of a safetensors file are stored in, read from its header."""
    with path.open("rb") as stream:
        length = stream.read(8)
        size = struct.unpack("<Q", length)[0] if len(length) == 8 else 0
        if not 0 < size <= MAX_HEADER:
            raise ValueError("not a safetensors file")
        header = json.loads(stream.read(size))
        available = stream.seek(0, 2) - 8 - size
    dtypes, ranges = set(), []
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        dtype, shape = entry["dtype"], entry["shape"]
        start, end = entry["data_offsets"]
        if (dtype not in TENSOR_BYTES or not isinstance(shape, list)
                or any(type(dim) is not int or dim < 0 for dim in shape)
                or type(start) is not int or type(end) is not int
                or end - start != math.prod(shape) * TENSOR_BYTES[dtype]):
            raise InvalidStructure
        ranges.append((start, end))
        dtypes.add(dtype)
    position = 0
    for start, end in sorted(ranges):
        if start != position:
            raise InvalidStructure
        position = end
    if not position or position != available:
        raise InvalidStructure
    return sorted(dtypes)


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _check_json(path):
    _json(path)  # Do not retain entire vocabularies in the metadata cache.


def _norm(value):
    return re.sub(r"[\s_\-]", "", str(value)).lower()


def _mismatch(path, key, actual, expected):
    return Text("verify.factMismatch", name=path.name, fact=Text("fact." + key),
                actual=actual if actual is not None else Text("verify.unknown"), expected=expected)


def check(spec, path, *, exclude=None):
    """Return None when the file fits the spec, or a short reason (a Text) when it does not."""
    path = Path(path)
    try:
        if exclude and managed(path, exclude):
            return Text("verify.managed")
        if spec.role == "voices":
            if not path.is_dir():
                return Text("verify.noVoicesFolder")
            files = [item for item in path.glob("*.pt") if item.stem[:2] in KOKORO_VOICE_LANGUAGE and item.is_file()]
            if exclude and any(managed(item, exclude) for item in files):
                return Text("verify.managed")
            return None if files else Text("verify.noVoiceFiles")
        if not path.is_file() or not path.stat().st_size:
            return Text("verify.missingFile", path=spec.path)
        return _check_file(spec, path)
    except InvalidStructure:
        return Text("verify.invalid", name=path.name)
    except (OSError, RuntimeError, ValueError, OverflowError, KeyError, TypeError, AttributeError):
        return Text("verify.unreadable", name=path.name)


def _check_file(spec, path):
    if path.suffix.lower() == ".json":
        content = _cached(path, _json if spec.expect else _check_json)
        for key, expected in spec.expect:
            actual = content.get(key) if isinstance(content, dict) else None
            if _norm(actual) != _norm(expected):
                return _mismatch(path, key, actual, expected)
        return None
    if path.suffix.lower() == ".safetensors":
        dtypes = _cached(path, _safetensors)
        for key, expected in spec.expect:
            if dtypes != [expected]:
                return _mismatch(path, key, ", ".join(dtypes) or None, expected)
        return None
    if path.suffix.lower() == ".gguf":
        metadata = _cached(path, _gguf)
        for key, expected in spec.expect:
            actual = metadata.get(key)
            if key == "general.file_type" and isinstance(actual, int):
                actual = GGUF_FILE_TYPES.get(actual, actual)
            if _norm(actual) != _norm(expected):
                return _mismatch(path, key, actual, expected)
        return None
    for key, expected in spec.expect:
        if key == "sha256":
            if path.stat().st_size != spec.size or _cached(path, _sha256) != expected:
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
    if preferred is not None and preferred.suffix.lower() == suffix:
        first = path_key(preferred)
        found.sort(key=lambda item: path_key(item) != first)
    return found


def locate(model, directory, preferred=None, *, exclude):
    """Find each of the model's files in one directory. Returns (paths, problems), the problems as Text."""
    directory = Path(directory)
    paths, problems = {}, []
    for spec in model.files:
        reasons = []
        for candidate in _candidates(spec, directory, preferred):
            reason = check(spec, candidate, exclude=exclude)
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


def scan(root, models, *, exclude, depth=3):
    """Find every model whose files sit together in root or one of its subdirectories."""
    root = Path(root)
    directories, queue, visited = [], [(root, 0)], set()
    while queue:
        directory, level = queue.pop(0)
        try:
            key = path_key(directory)
            if key in visited or managed(directory, exclude):
                continue
            visited.add(key)
            directory = directory.resolve()
        except (OSError, RuntimeError):
            continue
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
            paths, _ = locate(model, directory, exclude=exclude)
            if paths:
                seen.add(model.id)
                results.append({"model_id": model.id, "directory": str(directory), "paths": paths})
    return results
