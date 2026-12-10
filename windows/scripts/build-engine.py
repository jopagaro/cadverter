#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = ["pefile==2024.8.26"]
# ///
"""Put together the Python engine the Windows app ships: windows/build/engine.

    uv run windows/scripts/build-engine.py           # needs uv (pip install uv)
    uv run windows/scripts/build-engine.py --lock    # take newer dependencies: rewrite the lock file

The result is a whole CPython (python-build-standalone, which runs from any folder) with the
engine and its dependencies in Lib/site-packages — nothing is frozen or unpacked at run time,
as in the Mac app. Every download is pinned and checked against its hash.

It only unpacks files, so it also runs on a Mac or Linux. There the result can't be started,
but its contents and size can be looked at.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

WINDOWS = Path(__file__).resolve().parent.parent
REPO = WINDOWS.parent
OUT = WINDOWS / "build" / "engine"
DOWNLOADS = WINDOWS / "build" / "downloads"
LOCK = WINDOWS / "engine-requirements.txt"

PYTHON = "3.12"
PYTHON_URL = ("https://github.com/astral-sh/python-build-standalone/releases/download/20261208/"
              "cpython-3.12.16%2B20261208-x86_64-pc-windows-msvc-install_only_stripped.tar.gz")
PYTHON_SHA256 = "82436afd216d3c0b6475bca0a89303805e1f06078403daee00704f702759c7d8"

PLATFORM = ["--python-platform", "x86_64-pc-windows-msvc", "--python-version", PYTHON,
            "--only-binary", ":all:"]
EXTRAS = ["server", "llm", "mesh", "graph", "dxf"]

# vtk asks for matplotlib to draw formulas in its own plots, and nothing here does that.
# (pyparsing is matplotlib's too, but ezdxf can't be imported without it.)
# tests/test_windows.py runs the engine without these: add a package here and it is checked.
UNUSED_PACKAGES = ["matplotlib", "contourpy", "cycler", "kiwisolver", "python-dateutil"]

# Thousands of tiny modules, which are slow to install one by one. Python imports them from one
# archive just as well.
ZIPPED_PACKAGES = ["anthropic", "openai"]
ARCHIVE = "llm-sdks"

# Parts of CPython an engine without a console or windows has no use for, and the files a
# package ships for people compiling against it.
UNUSED = [
    "include", "libs", "Scripts", "share", "tcl",
    "Lib/idlelib", "Lib/tkinter", "Lib/turtledemo", "Lib/turtle.py", "Lib/ensurepip", "Lib/test",
    "Lib/lib2to3", "Lib/site-packages/pip", "Lib/site-packages/bin", "Lib/site-packages/Scripts",
    "DLLs/_tkinter.pyd", "DLLs/tcl86t.dll", "DLLs/tk86t.dll",
]
UNUSED_PATTERNS = [
    "Lib/site-packages/pip-*.dist-info",
    "Lib/site-packages/*/tests", "Lib/site-packages/*/*/tests",
    "Lib/site-packages/**/*.pyi", "Lib/site-packages/**/*.lib", "Lib/site-packages/**/*.pdb",
    "Lib/site-packages/numpy/**/include",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lock", action="store_true", help="rewrite the lock file and stop")
    args = parser.parse_args()
    if not shutil.which("uv"):
        sys.exit("uv is needed to fetch the Windows wheels:  pip install uv")
    if args.lock:
        lock()
        return

    step("Python")
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    unpack_python()

    site = OUT / "Lib" / "site-packages"
    step("dependencies")
    run("uv", "pip", "install", "--require-hashes", "--no-deps", "--target", site, *PLATFORM,
        "-r", requirements())
    step("cadvert")
    dist = OUT.parent / "dist"
    shutil.rmtree(dist, ignore_errors=True)
    run("uv", "build", "--wheel", "--out-dir", dist, REPO)
    run("uv", "pip", "install", "--no-deps", "--target", site, *PLATFORM, next(dist.glob("*.whl")))

    step("leaving out what the app doesn't use")
    prune()
    prune_vtk(site)
    step("compiling")
    compile_all()
    zip_packages(site)
    report()


def lock() -> None:
    extras = [a for extra in EXTRAS for a in ("--extra", extra)]
    run("uv", "pip", "compile", REPO / "pyproject.toml", *extras, *PLATFORM, "--generate-hashes",
        "--upgrade", "--no-annotate", "--quiet",
        "--custom-compile-command", "uv run windows/scripts/build-engine.py --lock", "-o", LOCK)


def unpack_python() -> None:
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    archive = DOWNLOADS / PYTHON_URL.rsplit("/", 1)[1].replace("%2B", "+")
    if not archive.exists():
        part = archive.with_suffix(".part")
        with urllib.request.urlopen(PYTHON_URL) as response, open(part, "wb") as f:
            shutil.copyfileobj(response, f)
        part.replace(archive)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != PYTHON_SHA256:
        archive.unlink()
        sys.exit("The Python download doesn't match its checksum; it has been deleted. Try again.")
    with tarfile.open(archive) as tar:
        tar.extractall(OUT.parent / "unpacked", filter="data")
    (OUT.parent / "unpacked" / "python").replace(OUT)
    (OUT.parent / "unpacked").rmdir()


def requirements() -> Path:
    """The lock file without the packages the engine never loads."""
    keep, skipping = [], False
    for line in LOCK.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith((" ", "#")):
            skipping = line.split("==")[0] in UNUSED_PACKAGES
        if not skipping:
            keep.append(line)
    path = OUT.parent / "requirements.txt"
    path.write_text("\n".join(keep) + "\n", encoding="utf-8")
    return path


def prune() -> None:
    for path in [OUT / p for p in UNUSED] + [p for pat in UNUSED_PATTERNS for p in list(OUT.glob(pat))]:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)


def prune_vtk(site: Path) -> None:
    """Keep only the VTK libraries OpenCascade itself loads. VTK is here because OpenCascade's
    Python module is linked against it; the engine draws nothing with it (the app has its own
    3D view, and cadvert.desktop turns the rendered views off)."""
    libraries = {p.name.lower(): p for p in [*site.rglob("*.dll"), *site.rglob("*.pyd")]}
    needed, todo = set(), list((site / "OCP").rglob("*.pyd"))
    if not todo:
        sys.exit("OpenCascade's module isn't where it was; check prune_vtk()")
    while todo:
        path = todo.pop()
        if path not in needed:
            needed.add(path)
            todo += [libraries[name] for name in imported_libraries(path) if name in libraries]
    for path in (site / "vtk.libs").iterdir():
        if path not in needed:
            path.unlink()
    shutil.rmtree(site / "vtkmodules")
    (site / "vtk.py").unlink()


def imported_libraries(path: Path) -> set[str]:
    """The DLLs a module or DLL is linked against, read from its import tables: an array of
    records (20 bytes, or 32 for libraries loaded on first use) that each point to a name.
    pefile's own listing stops at 8,192 functions, and OpenCascade's module imports more."""
    import pefile

    names = set()
    with pefile.PE(str(path), fast_load=True) as pe:
        for table, size, name_at in (("IMPORT", 20, 12), ("DELAY_IMPORT", 32, 4)):
            entry = pefile.DIRECTORY_ENTRY[f"IMAGE_DIRECTORY_ENTRY_{table}"]
            at = pe.OPTIONAL_HEADER.DATA_DIRECTORY[entry].VirtualAddress
            while at and (name := int.from_bytes(pe.get_data(at, size)[name_at:name_at + 4], "little")):
                names.add(pe.get_string_at_rva(name).decode().lower())
                at += size
    return names


def compile_all() -> None:
    """Ship compiled modules, so the first launch doesn't compile thousands of them. They are
    marked as matching their sources, because installing changes the files' dates. Only the
    same Python can compile them: on another system, uv provides it."""
    python = [OUT / "python.exe"] if sys.platform == "win32" else ["uv", "run", "--no-project", "--python", PYTHON, "python"]
    run(*python, "-m", "compileall", "-q", "-j", "0", "--invalidation-mode", "unchecked-hash", OUT / "Lib",
        "-s", OUT, check=False)        # some packages carry templates that aren't valid Python


def zip_packages(site: Path) -> None:
    """Move ZIPPED_PACKAGES, compiled, into one archive that a .pth file puts on the path."""
    with zipfile.ZipFile(site / f"{ARCHIVE}.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for package in ZIPPED_PACKAGES:
            for source in sorted((site / package).rglob("*")):
                if source.suffix == ".pyc" or source.name == "__pycache__":
                    continue
                if source.is_dir():
                    # Python finds a package without an __init__.py only if its folder is listed.
                    archive.writestr(f"{source.relative_to(site).as_posix()}/", "")
                    continue
                compiled = source.parent / "__pycache__" / f"{source.stem}.cpython-{PYTHON.replace('.', '')}.pyc"
                if source.suffix == ".py":
                    archive.write(compiled, source.relative_to(site).with_suffix(".pyc"))
                else:
                    archive.write(source, source.relative_to(site))
            shutil.rmtree(site / package)
    (site / f"{ARCHIVE}.pth").write_text(f"{ARCHIVE}.zip\n", encoding="utf-8")


def report() -> None:
    files = [p for p in OUT.rglob("*") if p.is_file()]
    size = sum(p.stat().st_size for p in files)
    longest = max(len(str(p.relative_to(OUT))) for p in files)
    print(f"▸ {OUT}: {len(files)} files, {size / 1e6:.0f} MB, longest path {longest} characters")
    # Windows allows 260 characters, and the app installs under C:\Users\<name>\AppData\Local.
    if longest > 170:
        sys.exit("A path in the engine is too long to install under a user's folder")


def step(name: str) -> None:
    print(f"▸ {name}", flush=True)


def run(*args, check: bool = True) -> None:
    subprocess.run([str(a) for a in args], check=check)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
