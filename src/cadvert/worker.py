"""Building in a process of its own, so a shape that breaks the kernel can't break the app.

OpenCascade reports most of what it can't do, but some shapes make it crash or calculate for
ever, and a crash takes the whole process with it: every open part and the answer being
written. So the server has recipes built here, in a second process that writes the STEP file
the server then reads. If it dies or runs out of time, the model is told which step did it and
can try another way, and the next build gets a fresh process. Building here also leaves the
server free to answer while a long build runs.

The two talk in lines of JSON over the worker's standard input and output.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from .build import RecipeError

TIME_LIMIT = 180                # seconds; people give up before this
# What the worker runs. Isolated, like the engine itself: nothing is loaded from the folder the app
# happened to be started in, only from where this package is.
_PROGRAM = "import sys; sys.path.insert(0, {folder!r}); from cadvert.worker import main; main()"
_reply = None                   # where a worker's answers go; None in any other process


class Worker:
    """The server's side: starts the process when it is first needed and again after a crash."""

    def __init__(self, command: list[str] | None = None, time_limit: float = TIME_LIMIT):
        self._command = command or [
            sys.executable, "-I", *(["-B"] if sys.dont_write_bytecode else []), "-X", "utf8",
            "-c", _PROGRAM.format(folder=str(Path(__file__).parent.parent))]
        self._time_limit = time_limit
        self._process: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._unusable = False

    def start(self) -> None:
        """Get the process going, so the first build needn't wait for it."""
        with self._lock:
            self._start()

    def build(self, kind: str, recipe: dict, folder: Path) -> dict:
        """Build a "part" or an "assembly" into a STEP file in *folder*. Returns its ``path``,
        ``name``, ``warnings`` and ``facts``; raises RecipeError like build_part."""
        job = {"kind": kind, "recipe": recipe, "folder": str(folder), "time_limit": self._time_limit}
        with self._lock:
            self._start()
            answer = None if self._unusable else self._ask(job)
        if answer is None:                  # no second process to be had: build in this one
            answer = carry_out(job)
        if "error" in answer:
            raise RecipeError(answer["error"], step=answer.get("step"))
        return answer

    def stop(self) -> None:
        with self._lock:
            if self._process:
                self._process.kill()
                self._process.wait()
                self._process = None

    def _start(self) -> None:
        if self._unusable or self._process and self._process.poll() is None:
            return
        try:
            self._process = subprocess.Popen(
                self._command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                encoding="utf-8", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError as exc:
            print(f"Parts are built in the engine's own process: {exc}", file=sys.stderr)
            self._unusable = True

    def _ask(self, job: dict) -> dict | None:
        process, doing, ready = self._process, None, False
        began = time.monotonic()
        try:
            process.stdin.write(json.dumps(job) + "\n")
            process.stdin.flush()
        except OSError:
            pass                            # it has ended; its output says the rest
        for line in process.stdout:
            said = json.loads(line)
            if "doing" in said:
                ready, doing = True, said["doing"]
            else:
                return said
        process.wait()
        if not ready:                       # it never got as far as building
            self._unusable = True
            return None
        if time.monotonic() - began >= job["time_limit"]:
            return {"error": f"Stopped after {job['time_limit']:g} seconds{_at(doing)}: this is more than the "
                             "geometry kernel can work out in a reasonable time. Make that step simpler: fewer "
                             "copies, fewer points, or a plainer shape."}
        return {"error": f"The geometry kernel broke down{_at(doing)}. Build that differently: other sizes, a "
                         "simpler shape, or another kind of step."}


def _at(doing: str | None) -> str:
    return f" at {doing}" if doing else ""


# ── The worker's side ────────────────────────────────────────────────────────

def doing(what: str) -> None:
    """Say what is about to be built, for the message if it goes no further."""
    if _reply:
        _send({"doing": what})


def carry_out(job: dict) -> dict:
    """Build what *job* asks for and write it as STEP."""
    from .utils import file_stem

    folder = Path(job["folder"])
    try:
        if job["kind"] == "assembly":
            from .assemble import build_assembly
            built = build_assembly(job["recipe"])
            facts = {"parts": built.parts, "components": built.components}
            write = built.write
        else:
            from .build import build_part, write_step
            built = build_part(job["recipe"])
            facts = {"volume": built.volume}

            def write(path):
                write_step(built.shape, path, built.name)
    except RecipeError as exc:
        return {"error": str(exc), "step": exc.step}
    doing("the finished shape")
    path = folder / f"{file_stem(built.name, 'Part')}.step"
    write(path)
    return {"path": str(path), "name": built.name, "warnings": built.warnings, "facts": facts}


def main() -> None:
    import faulthandler
    global _reply
    # OpenCascade prints to standard output; keep a way to the server that it doesn't know of.
    _reply = os.fdopen(os.dup(1), "w", encoding="utf-8")
    nowhere = open(os.devnull, "w")
    os.dup2(nowhere.fileno(), 1)
    _crash_quietly(nowhere)
    for line in sys.stdin:
        job = json.loads(line)
        doing("the start")
        # A thread here couldn't stop a kernel call that never returns, as it would never get to run.
        faulthandler.dump_traceback_later(job["time_limit"], exit=True, file=nowhere)
        try:
            answer = carry_out(job)
        except Exception as exc:
            answer = {"error": f"The part couldn't be built: {exc}"}
        faulthandler.cancel_dump_traceback_later()
        _send(answer)
    os._exit(0)                             # the app has closed


def _send(message: dict) -> None:
    _reply.write(json.dumps(message) + "\n")
    _reply.flush()


def _crash_quietly(nowhere) -> None:
    """Just end on a crash: the server explains it, and the system shouldn't show a window."""
    import ctypes
    import faulthandler
    import signal
    try:
        if sys.platform == "win32":
            ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002)      # no "has stopped working"
        else:
            libc = ctypes.CDLL(None)
            libc.signal.argtypes, libc.signal.restype = [ctypes.c_int, ctypes.c_void_p], ctypes.c_void_p
            for kind in (signal.SIGSEGV, signal.SIGBUS, signal.SIGABRT, signal.SIGILL, signal.SIGFPE):
                libc.signal(kind, ctypes.cast(libc._exit, ctypes.c_void_p))
        faulthandler.enable(nowhere)        # handles a stack that has run out, then does the above
    except Exception:
        pass


if __name__ == "__main__":
    main()
