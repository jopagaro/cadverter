#!/usr/bin/env python3
"""Name the parts of a bundled engine the app never loads, so copy-engine.sh can leave them out.

    Engine/engine-arm64/bin/python3 -I -B scripts/unused-in-engine.py Engine/engine-x86_64
    <app>/Contents/Resources/engine-arm64/bin/python3 -I -B scripts/unused-in-engine.py --check

The first form prints rsync exclude patterns for the engine it is given, about 300 of its 800 MB.
Any engine can do it for another architecture; if the two don't hold the same cadvert and VTK,
VTK is kept whole.

Most of it is VTK: OpenCASCADE links against a part of it, and the images of a part are drawn
with a little more. Which part is measured, not listed here: the script draws a part with the
engine's own cadvert and keeps what that loaded, plus every library those files link to. An
engine with an older cadvert, which loaded all of VTK, therefore keeps all of it.

--check runs inside the trimmed copy: it draws, opens and exports with what is left, and fails
if anything needed is gone.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

# vtk asks for these to draw formulas in its own plots, and nothing here does that. (pyparsing
# came along with them, but ezdxf needs it.)
UNUSED_PACKAGES = {
    "matplotlib": ["matplotlib", "mpl_toolkits", "pylab.py"],
    "contourpy": ["contourpy"],
    "cycler": ["cycler", "cycler.py"],
    "kiwisolver": ["kiwisolver"],
    "python_dateutil": ["dateutil"],
}


def main() -> None:
    if sys.argv[1:] == ["--check"]:
        draw_a_part()
        use_the_rest()
        print("unused-in-engine: the trimmed engine draws, opens and exports")
        return
    engine = Path(sys.argv[1])
    site = next((engine / "lib").glob("python3.*")) / "site-packages"
    for path in sorted({*unused_packages(site), *unused_vtk(site), *(engine / "lib").glob("libpython3*.dylib")}):
        print(f"/{path.relative_to(engine).as_posix()}")


def unused_packages(site: Path):
    for package, names in UNUSED_PACKAGES.items():
        yield from (site / name for name in names if (site / name).exists())
        yield from site.glob(f"{package}-*.dist-info")


def unused_vtk(site: Path):
    draw_a_part()
    if "vtk" in sys.modules:                # this cadvert loads all of VTK
        return
    import vtkmodules
    mine = Path(vtkmodules.__file__).parent.parent
    if versions(site) != versions(mine):
        print(f"unused-in-engine: keeping all of VTK: {site} and {mine} hold different versions; "
              "run scripts/refresh-engine.sh", file=sys.stderr)
        return
    modules = {name.split(".", 1)[1].replace(".", "/") for name in sys.modules if name.startswith("vtkmodules.")}
    files = [p for p in (site / "vtkmodules").rglob("*") if p.is_file()]
    used = {p for p in files if module_name(p.relative_to(site / "vtkmodules")) in modules | {""}}
    if not any(p.suffix == ".so" for p in used):
        sys.exit("unused-in-engine: found none of VTK's modules; has its layout changed?")

    # Libraries are found by name: each package keeps its own in .dylibs, and no two share one.
    libraries = {p.name: p for p in files if p.suffix == ".dylib"}
    todo, seen = [p for p in used if p.suffix == ".so"], set()
    todo += [p for p in (site / "OCP").rglob("*") if p.suffix in (".so", ".dylib")]
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        listing = subprocess.run(["otool", "-L", str(path)], capture_output=True, text=True, check=True).stdout
        for line in listing.splitlines()[1:]:
            library = libraries.get(line.split(" (")[0].strip().rsplit("/", 1)[-1])
            if library:
                used.add(library)
                todo.append(library)
    yield from (p for p in files if p not in used)
    yield site / "vtk.py"


def versions(site: Path):
    """What decides which parts of VTK are used: the code that draws, and VTK itself."""
    return ((site / "cadvert" / "renderer.py").read_bytes(),
            sorted(p.name for package in ("vtk", "cadquery_ocp") for p in site.glob(f"{package}-*.dist-info")))


def module_name(path: Path) -> str | None:
    """'vtkIOImage.cpython-312-darwin.so' → 'vtkIOImage', 'util/__init__.py' → 'util', '__init__.py' → ''."""
    if path.suffix not in (".so", ".py"):
        return None
    name = path.with_name(path.name.split(".")[0]).as_posix()
    return name.removesuffix("__init__").rstrip("/")


def draw_a_part() -> None:
    from cadvert.renderer import render_shape
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox

    with tempfile.TemporaryDirectory() as folder:
        images = render_shape(BRepPrimAPI_MakeBox(30.0, 20.0, 10.0).Shape(), folder, image_size=(80, 60))
        if len(images) != 7 or not all(p.stat().st_size for p in images):
            sys.exit("unused-in-engine: this engine can't draw a part")


def use_the_rest() -> None:
    import anthropic, ezdxf, openai, trimesh, uvicorn  # noqa: E401, F401
    import cadvert.server  # noqa: F401
    from cadvert.export import export_part
    from cadvert.ingest import load_step
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox

    box = BRepPrimAPI_MakeBox(30.0, 20.0, 10.0).Shape()
    with tempfile.TemporaryDirectory() as folder:
        for kind in ("step", "stl", "obj", "3mf", "glb"):
            path = Path(folder) / f"box.{kind}"
            path.write_bytes(export_part(kind, box))
            if kind in ("step", "stl", "obj"):
                load_step(path)


if __name__ == "__main__":
    main()
