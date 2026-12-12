"""A service instance owns the host's inference devices for its lifetime."""
import contextlib
import errno
import os
import socket

from .messages import Text


@contextlib.contextmanager
def single_instance():
    """Reserve one OS-wide name for the lifetime of serve, independent of ports and data paths."""
    busy = Text("cli.alreadyRunning")
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateMutexW.argtypes = (ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR)
        kernel.CreateMutexW.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = kernel.CreateMutexW(None, False, r"Global\tts-faster-runner")
        error = ctypes.get_last_error()
        if not handle:
            if error == 5:  # Another user owns the mutex.
                raise ValueError(busy)
            raise ctypes.WinError(error)
        try:
            if error == 183:  # ERROR_ALREADY_EXISTS
                raise ValueError(busy)
            yield
        finally:
            kernel.CloseHandle(handle)
    else:
        # Linux abstract sockets require no writable shared directory or stale lock cleanup.
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as guard:
            try:
                guard.bind("\0tts-faster-runner")
            except OSError as exc:
                if exc.errno == errno.EADDRINUSE:
                    raise ValueError(busy) from exc
                raise
            yield
