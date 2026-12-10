"""Building in a separate process (worker.py): what happens when the kernel crashes or hangs."""
import json
import sys
import time

import pytest

from cadvert.build import RecipeError
from cadvert.worker import Worker

PLATE = {"name": "Plate", "steps": [{"op": "box", "size": [20, 10, 2]}]}

# A worker whose kernel misbehaves at the second step of a recipe called Crash, Hang or Print.
BAD = """
import ctypes, time
from cadvert import build, worker
real = build._run_step
def step(op, s, body, warnings, label):
    if label.startswith("Step 2"):
        if s["note"] == "crash": ctypes.string_at(0)
        if s["note"] == "hang": ctypes.PyDLL(None).usleep(20_000_000)     # never lets another thread run
        if s["note"] == "print": ctypes.CDLL(None).puts(b"** kernel chatter **")
    return real(op, s, body, warnings, label)
build._run_step = step
worker.main()
"""


def recipe(note):
    return {"name": "Bad", "steps": [PLATE["steps"][0], {"op": "sphere", "diameter": 3, "note": note}]}


@pytest.fixture
def worker():
    made = []

    def start(program=None, **options):
        made.append(Worker([sys.executable, "-c", program] if program else None, **options))
        return made[-1]
    yield start
    for w in made:
        w.stop()


def test_builds_and_explains_like_build_part(worker, tmp_path):
    w = worker()
    built = w.build("part", PLATE, tmp_path)
    assert built["name"] == "Plate" and built["facts"]["volume"] == pytest.approx(400)
    assert (tmp_path / "Plate.step").read_bytes().startswith(b"ISO-10303-21")
    with pytest.raises(RecipeError, match="unknown op 'cube'") as caught:
        w.build("part", {"steps": [{"op": "cube"}]}, tmp_path)
    assert caught.value.step == 1
    json.dumps(built)


@pytest.mark.skipif(sys.platform == "win32", reason="uses the C library by its POSIX name")
def test_a_kernel_crash_is_explained_and_the_next_build_works(worker, tmp_path):
    w = worker(BAD)
    for _ in range(2):
        with pytest.raises(RecipeError, match=r"broke down at Step 2 \(sphere\)"):
            w.build("part", recipe("crash"), tmp_path)
        assert w.build("part", PLATE, tmp_path)["name"] == "Plate"


@pytest.mark.skipif(sys.platform == "win32", reason="uses the C library by its POSIX name")
def test_a_build_that_never_ends_is_stopped(worker, tmp_path):
    w = worker(BAD, time_limit=4)
    began = time.monotonic()
    with pytest.raises(RecipeError, match=r"Stopped after 4 seconds at Step 2"):
        w.build("part", recipe("hang"), tmp_path)
    assert time.monotonic() - began < 10


@pytest.mark.skipif(sys.platform == "win32", reason="uses the C library by its POSIX name")
def test_the_kernels_own_printing_is_not_taken_for_an_answer(worker, tmp_path):
    assert worker(BAD).build("part", recipe("print"), tmp_path)["name"] == "Bad"


@pytest.mark.parametrize("command", [["/no/such/python"], [sys.executable, "-c", "raise SystemExit(3)"]])
def test_without_a_second_process_parts_are_built_in_this_one(tmp_path, command):
    assert Worker(command).build("part", PLATE, tmp_path)["name"] == "Plate"
