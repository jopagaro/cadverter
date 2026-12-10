"""The engine as a desktop app runs it: ``python -m cadvert.desktop``.

A desktop shell (``windows/`` in this repository) starts this as a child process, reads its
output until it sees one line

    CADVERT_ENGINE_READY {"url": "http://127.0.0.1:47823", "version": "0.3.2"}

and opens ``<url>/app/``. Unlike ``cadvert-server``, which serves a network, this engine

* listens on 127.0.0.1 only, and answers only its own page: a web site open in the user's
  browser can't reach it (the Host and Origin headers must be the engine's own);
* exits when the app does, however the app ends, so no engine is left running;
* skips the rendered views, since the app draws the part itself.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import threading
import time
from pathlib import Path

READY = "CADVERT_ENGINE_READY"
# Tried first, so the page keeps the same address, and with it its saved settings (theme,
# model, window split), from one launch to the next. Any free port does if it's taken.
PREFERRED_PORT = 47823


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="cadvert.desktop", description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=PREFERRED_PORT,
                        help="port to try first (0 for any free port)")
    parser.add_argument("--parent-pid", type=int, help="exit when this process does")
    parser.add_argument("--data-dir", help="folder for opened parts and other caches")
    args = parser.parse_args(argv)

    if args.parent_pid:
        threading.Thread(target=_exit_with, args=(args.parent_pid,), daemon=True).start()

    # Read when the server is imported, so these come first.
    if args.data_dir:
        data = Path(args.data_dir)
        os.environ["CADVERT_DATA_DIR"] = str(data / "parts")
        os.environ.setdefault("XDG_CACHE_HOME", str(data))      # ezdxf's list of system fonts
    os.environ.setdefault("CADVERT_RENDER_VIEWS", "0")
    os.environ.setdefault("SESSION_TTL_HOURS", "72")

    sock = _listen(args.port)
    url = f"http://127.0.0.1:{sock.getsockname()[1]}"

    import uvicorn
    from . import __version__
    from .server import app

    class Server(uvicorn.Server):
        async def startup(self, sockets=None):
            await super().startup(sockets=sockets)
            if self.started:
                print(f"{READY} {json.dumps({'url': url, 'version': __version__})}", flush=True)

    Server(uvicorn.Config(LocalOnly(app, url), log_level="info", access_log=False)).run(sockets=[sock])


class LocalOnly:
    """Let in only requests addressed to this engine, from its own page or from no page at all."""

    def __init__(self, app, url: str):
        self.app = app
        self.url = url
        self.host = url.split("//", 1)[1]

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            headers = {k.lower(): v.decode("latin-1") for k, v in scope["headers"]}
            if headers.get(b"host") != self.host or headers.get(b"origin", self.url) != self.url:
                await send({"type": "http.response.start", "status": 403,
                            "headers": [(b"content-type", b"text/plain")]})
                await send({"type": "http.response.body", "body": b"This engine only serves its own app."})
                return
        await self.app(scope, receive, send)


def _listen(port: int) -> socket.socket:
    for candidate in dict.fromkeys((port, 0)):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if sys.platform == "win32":
            # Otherwise Windows lets another program bind the same port and take the requests.
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", candidate))
            return sock
        except OSError:
            sock.close()
    raise SystemExit("No port is free on 127.0.0.1")


def _exit_with(parent: int) -> None:
    """Wait for the app to end, then end too.

    (Waiting for end-of-file on standard input is the usual way, but on Windows a thread
    blocked reading it makes loading some libraries hang.)
    """
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        synchronize, invalid_parameter, infinite = 0x00100000, 87, 0xFFFFFFFF
        handle = kernel32.OpenProcess(synchronize, False, parent)
        if handle:
            kernel32.WaitForSingleObject(handle, infinite)
        elif ctypes.get_last_error() != invalid_parameter:     # there, but we may not watch it
            return
    else:
        while os.getppid() == parent:
            time.sleep(1)
    os._exit(0)


if __name__ == "__main__":
    main()
