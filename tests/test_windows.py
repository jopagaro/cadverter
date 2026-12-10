"""What broke, or could break, on Windows. These run everywhere, so a change made on a Mac that
would break Windows fails there too."""

import io
import json
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
import time
from pathlib import Path

import pytest

pytest.importorskip("OCP")

SAMPLE = Path(__file__).parent.parent / "samples" / "test_block_with_holes.step"


@pytest.fixture
def sample():
    if not SAMPLE.exists():
        pytest.skip("sample STEP missing")
    return SAMPLE


# ── paths ────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("folder", ["With Spaces", "José Müller", "部品"])
def test_files_open_from_any_folder(sample, tmp_path, folder):
    """A Windows account name is part of every path the app uses, and needn't be ASCII."""
    from cadvert.build import build_part, write_step
    from cadvert.export import export_part
    from cadvert.ingest import load_step

    here = tmp_path / folder
    here.mkdir()
    shape, bodies, _ = load_step(shutil.copy(sample, here / "part ø.step"))
    assert bodies == 1
    (here / "part ø.stl").write_bytes(export_part("stl", shape))
    assert not load_step(here / "part ø.stl")[0].IsNull()

    from OCP.BRepTools import BRepTools
    BRepTools.Write_s(shape, str(here / "part ø.brep"))
    assert load_step(here / "part ø.brep")[1] == 1

    built = build_part({"name": "Plate", "steps": [{"op": "box", "size": [40, 30, 5]}]})
    write_step(built.shape, here / "plaque é.step", built.name)
    assert load_step(here / "plaque é.step")[1] == 1


@pytest.mark.parametrize("name, stem", [
    ("Motor mount", "Motor mount"),
    ("Aux", "Aux_"), ("com1", "com1_"), ("NUL.v2", "NUL.v2_"),
    ("a/b\\c:d*e?", "abcde"), ("Plate.", "Plate"), ("ø ", "Part"), ("", "Part"),
    ("x" * 300, "x" * 80),
])
def test_part_names_make_valid_file_names(name, stem):
    from cadvert.utils import file_stem
    assert file_stem(name, "Part") == stem


# ── text encodings ───────────────────────────────────────────────────────────

def test_cli_output_survives_a_windows_code_page(sample, tmp_path):
    """`cadvert part.step > out.txt` failed on the document's → and ∅."""
    part = shutil.copy(sample, tmp_path / "part.step")
    run = subprocess.run([sys.executable, "-m", "cadvert.cli", str(part), "--no-render"],
                         capture_output=True, env=_env(PYTHONIOENCODING="cp1252", PYTHONUTF8="0"))
    assert run.returncode == 0, run.stderr.decode("utf-8", "replace")
    assert "∅" in run.stdout.decode("utf-8")


def test_utf8_output_leaves_a_callers_stream_alone(monkeypatch):
    from cadvert.utils import use_utf8_output
    monkeypatch.setattr(sys, "stdout", io.StringIO())
    use_utf8_output()


def test_scripts_are_served_as_scripts(monkeypatch):
    """The Windows registry may call .js text/plain, and browsers won't run that."""
    pytest.importorskip("fastapi")
    import importlib
    import mimetypes

    from cadvert import server
    real_init = mimetypes.init

    def init_with_registry(files=None):
        real_init(files)
        mimetypes.add_type("text/plain", ".js")

    monkeypatch.setattr(mimetypes, "init", init_with_registry)
    importlib.reload(server)
    assert mimetypes.guess_type("app.js")[0] == "text/javascript"


# ── the engine as a desktop app runs it ──────────────────────────────────────

# Stands in for the app: starts the engine, passes on its output, and waits to be killed.
PARENT = """
import os, subprocess, sys
engine = subprocess.Popen([sys.executable, "-u", "-m", "cadvert.desktop", "--port", "0",
                           "--parent-pid", str(os.getpid()), "--data-dir", sys.argv[1]],
                          stdin=subprocess.DEVNULL)
engine.wait()
"""


def test_desktop_engine(tmp_path):
    pytest.importorskip("uvicorn")
    app = subprocess.Popen([sys.executable, "-u", "-c", PARENT, str(tmp_path / "données")],
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, encoding="utf-8",
                           env=_env(PYTHONUTF8="1"))
    try:
        line = next(line for line in app.stdout if line.startswith("CADVERT_ENGINE_READY "))
        url = json.loads(line.split(" ", 1)[1])["url"]
        assert url.startswith("http://127.0.0.1:")
        assert _get(url + "/config")[0] == 200
        status, headers = _get(url + "/app/")
        assert status == 200 and headers["Cache-Control"] == "no-cache"
        for script in ("main.js", "vendor/three.js"):
            status, headers = _get(f"{url}/app/js/{script}")
            assert status == 200 and headers["Content-Type"].startswith("text/javascript")
        # Its own page may call it; a web site may not, even through a name that points here.
        assert _get(url + "/config", Origin=url)[0] == 200
        assert _get(url + "/config", Origin="https://example.com")[0] == 403
        assert _get(url + "/config", Host="example.com")[0] == 403
    finally:
        app.kill()
        app.wait()
    deadline = time.time() + 15
    while time.time() < deadline:
        try:
            _get(url + "/config")
        except (urllib.error.URLError, ConnectionError):
            return
        time.sleep(0.25)
    pytest.fail("the engine outlived the app")


# Opens, designs, draws and exports with the modules named on the command line missing.
WITHOUT = """
import sys
from pathlib import Path
for name in sys.argv[2].split(","):
    sys.modules[name] = None          # importing it now fails
here = Path(sys.argv[1])
from cadvert import server
from cadvert.build import build_part, write_step
from cadvert.draw import build_drawing, drawing_preview, drawing_svg, write_dxf
from cadvert.dxf import load_dxf
from cadvert.export import export_part

part = build_part({"name": "Plate", "steps": [{"op": "box", "size": [40, 30, 5]}]})
write_step(part.shape, here / "plate.step", part.name)
for kind in ("stl", "obj"):
    (here / f"plate.{kind}").write_bytes(export_part(kind, part.shape))
drawing = build_drawing({"name": "Gasket", "units": "mm", "steps": [
    {"op": "circle", "center": [0, 0], "diameter": 40}]})
write_dxf(drawing.doc, here / "gasket.dxf")
assert load_dxf(here / "gasket.dxf") and drawing_preview(drawing.doc) and drawing_svg(drawing.doc)
for name in ("plate.step", "plate.stl", "plate.obj"):
    out = here / f"{name} out"
    out.mkdir()
    server._run_pipeline(here / name, out, False)
    print("opened", name)
"""


def test_engine_runs_without_what_the_installer_leaves_out(tmp_path):
    """The packages windows/scripts/build-engine.py drops are installed here, so without this a
    needed one would only be missed on Windows."""
    pytest.importorskip("fastapi")
    pytest.importorskip("ezdxf")
    pytest.importorskip("trimesh")
    import importlib.util
    script = Path(__file__).parent.parent / "windows" / "scripts" / "build-engine.py"
    spec = importlib.util.spec_from_file_location("build_engine", script)
    build_engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build_engine)
    modules = [{"python-dateutil": "dateutil"}.get(p, p) for p in build_engine.UNUSED_PACKAGES]

    run = subprocess.run([sys.executable, "-c", WITHOUT, str(tmp_path), ",".join([*modules, "vtk", "vtkmodules"])],
                         capture_output=True, encoding="utf-8", env=_env(PYTHONUTF8="1"))
    assert run.returncode == 0, run.stderr
    assert run.stdout.count("opened") == 3, run.stdout


def test_desktop_engine_moves_to_a_free_port():
    from cadvert.desktop import _listen
    first = _listen(0)
    first.listen()
    second = _listen(first.getsockname()[1])
    try:
        assert second.getsockname()[1] != first.getsockname()[1]
    finally:
        first.close()
        second.close()


def _get(url, **headers):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=10) as r:
            return r.status, r.headers
    except urllib.error.HTTPError as exc:
        return exc.code, exc.headers


def _env(**extra):
    import os
    return {**os.environ, **extra}
