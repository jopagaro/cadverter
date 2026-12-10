"""Shared utilities: hashing, rounding, unit formatting."""

import hashlib
import math
import re
import sys
from pathlib import Path


DISPLAY_PRECISION = 3  # decimal places in output


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# Names Windows keeps for devices: a file called "con.step" can't be created there.
_DEVICE_NAMES = {"con", "prn", "aux", "nul"} | {f"{d}{n}" for d in ("com", "lpt") for n in range(1, 10)}


def file_stem(name: str, fallback: str) -> str:
    """*name* as a file name (without extension) that every system accepts."""
    stem = re.sub(r"[^A-Za-z0-9 _.-]+", "", name)[:80].strip(" .") or fallback
    return f"{stem}_" if stem.split(".")[0].strip().lower() in _DEVICE_NAMES else stem


def each(occ_list) -> list:
    """The items of an OpenCascade list. A plain ``for`` over one ends with a C++ exception, which
    takes milliseconds, and these lists are read once for every edge of a part."""
    return [item for _, item in zip(range(occ_list.Extent()), occ_list)]


# ── Measuring a shape ────────────────────────────────────────────────────────
# OpenCascade's usual way of measuring is exact and quick on planes, cylinders and the like, and
# neither on freeform faces: a hollow computer mouse came out at a third of its volume, a threaded
# plate 0.4 mm too thick, and its areas took seconds. Those get the careful way, which in turn is
# slower on plain faces.

def volume_properties(shape):
    """A solid's volume and centre of mass, as GProp_GProps."""
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    props = GProp_GProps()
    if any(_is_freeform(f) for f in _faces(shape)):
        BRepGProp.VolumeProperties_s(shape, props, 1e-5, False, False)
    else:
        BRepGProp.VolumeProperties_s(shape, props)
    return props


def surface_area(shape) -> float:
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    total = 0.0
    for face in _faces(shape):
        props = GProp_GProps()
        if _is_freeform(face):
            BRepGProp.SurfaceProperties_s(face, props, 1e-4)
        else:
            BRepGProp.SurfaceProperties_s(face, props)
        total += props.Mass()
    return total


def extent(shape) -> dict[str, tuple[float, float]] | None:
    """How far a shape reaches: {"X": (min, max), "Y": …, "Z": …}, or None if it is empty."""
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    box = Bnd_Box()
    if any(_is_freeform(f) for f in _faces(shape)):
        BRepBndLib.AddOptimal_s(shape, box, False, False)
    else:
        BRepBndLib.Add_s(shape, box)
    if box.IsVoid():
        return None
    x0, y0, z0, x1, y1, z1 = box.Get()
    return {"X": (x0, x1), "Y": (y0, y1), "Z": (z0, z1)}


def _faces(shape):
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    faces = TopExp_Explorer(shape, TopAbs_FACE)
    while faces.More():
        yield TopoDS.Face_s(faces.Current())
        faces.Next()


def _is_freeform(face) -> bool:
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Cone, GeomAbs_Cylinder, GeomAbs_Plane, GeomAbs_Sphere, GeomAbs_Torus
    if BRep_Tool.Surface_s(face) is None:          # a mesh: triangles and no surface
        return False
    return BRepAdaptor_Surface(face, False).GetType() not in (
        GeomAbs_Plane, GeomAbs_Cylinder, GeomAbs_Cone, GeomAbs_Sphere, GeomAbs_Torus)


def use_utf8_output() -> None:
    """Print in UTF-8 when the output's own encoding can't hold our text.

    On Windows, output sent to a file or another program is encoded in the system code page,
    and the document's "→" and "∅" made ``cadvert part.step > out.txt`` fail.
    """
    for stream in (sys.stdout, sys.stderr):
        if (getattr(stream, "encoding", None) or "").lower().replace("-", "") != "utf8":
            try:
                stream.reconfigure(encoding="utf-8")
            except (AttributeError, ValueError):
                pass                      # replaced by the caller; leave it as it is


def fmt(value: float, prec: int = DISPLAY_PRECISION) -> str:
    """Format a float to fixed decimal places, stripping unnecessary trailing zeros."""
    return f"{value:.{prec}f}"


def fmt_pt(pt: tuple[float, float, float], prec: int = DISPLAY_PRECISION) -> str:
    return f"({fmt(pt[0], prec)}, {fmt(pt[1], prec)}, {fmt(pt[2], prec)})"


def fmt_vec(v: tuple[float, float, float], prec: int = DISPLAY_PRECISION) -> str:
    return f"({fmt(v[0], prec)}, {fmt(v[1], prec)}, {fmt(v[2], prec)})"


def angle_between_normals(n1: tuple, n2: tuple) -> float:
    """Return angle in degrees between two unit normal vectors."""
    dot = sum(a * b for a, b in zip(n1, n2))
    dot = max(-1.0, min(1.0, dot))
    return math.degrees(math.acos(dot))


def normalize(v: tuple[float, float, float]) -> tuple[float, float, float]:
    mag = math.sqrt(sum(x * x for x in v))
    if mag < 1e-12:
        return (0.0, 0.0, 0.0)
    return (v[0] / mag, v[1] / mag, v[2] / mag)


def cross(a: tuple, b: tuple) -> tuple:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )
