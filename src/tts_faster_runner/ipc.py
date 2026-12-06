import json
import struct

HEADER = struct.Struct("!II")
MAX_HEADER = 512 * 1024
MAX_AUDIO = 64 * 1024 * 1024


def _read_exact(socket, size):
    result = bytearray(size)
    view = memoryview(result)
    while view:
        count = socket.recv_into(view)
        if not count:
            raise EOFError("推理进程已退出。")
        view = view[count:]
    return result


def send(socket, message, audio=b""):
    body = json.dumps(message, ensure_ascii=False, allow_nan=False).encode("utf-8")
    if len(body) > MAX_HEADER or len(audio) > MAX_AUDIO:
        raise ValueError("推理消息或音频超过允许大小。")
    socket.sendall(HEADER.pack(len(body), len(audio)))
    socket.sendall(body)
    socket.sendall(audio)


def receive(socket):
    size, audio_size = HEADER.unpack(_read_exact(socket, HEADER.size))
    if size > MAX_HEADER or audio_size > MAX_AUDIO:
        raise ValueError("推理进程返回的消息过大。")
    return json.loads(_read_exact(socket, size)), _read_exact(socket, audio_size)
