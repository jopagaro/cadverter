"""Shared utilities: hashing, rounding, unit formatting."""

import hashlib
import math
import re
import sys
from collections import OrderedDict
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
# OpenCascade's usual way of measuring is exact and quick on planes, cylinders and the like inside
# straight and round edges, and neither on anything freeform: a hollow computer mouse came out at a
# third of its volume, a flat face with a curved outline at almost twice its area, a threaded plate
# 0.4 mm too thick. Those get the careful way, which in turn is slower on plain faces. Even that is a
# tenth out on the sides of a freeform extrusion, so those are added up here.

class MassProperties:
    """A solid's volume and centre of mass, asked for the way GProp_GProps is."""

    def __init__(self, volume: float, centre: tuple[float, float, float]):
        self._volume, self._centre = volume, centre

    def Mass(self) -> float:
        return self._volume

    def CentreOfMass(self):
        from OCP.gp import gp_Pnt
        return gp_Pnt(*self._centre)


def volume_properties(shape):
    """A solid's volume and centre of mass, as Mass() and CentreOfMass()."""
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    faces = list(faces_of(shape))
    if not any(_is_freeform(f) for f in faces):
        props = GProp_GProps()
        BRepGProp.VolumeProperties_s(shape, props)
        return props
    # The volume is the sum of what each face shuts off from one point. Every copy of a part in
    # an assembly is measured where the part itself stands, then moved.
    from OCP.gp import gp_Pnt
    total, moment = 0.0, [0.0, 0.0, 0.0]
    for solid, place in _placed_solids(shape):
        volume, centre, near = 0.0, [0.0, 0.0, 0.0], _landmark(solid)
        for face in faces_of(solid):
            share, at = _share(face, near)
            volume += share
            centre = [c + share * x for c, x in zip(centre, at)]
        if volume:
            c = gp_Pnt(*(c / volume for c in centre)).Transformed(place)
            total += volume
            moment = [m + volume * x for m, x in zip(moment, (c.X(), c.Y(), c.Z()))]
    return MassProperties(total, tuple(m / total if total else 0.0 for m in moment))


def surface_area(shape) -> float:
    return sum(_area(face) for face in faces_of(shape))


def _placed_solids(shape):
    """Each solid without its placing, and the placing; then whatever faces are in none."""
    from OCP.gp import gp_Trsf
    from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    solids = TopExp_Explorer(shape, TopAbs_SOLID)
    while solids.More():
        solid = solids.Current()
        yield solid.Located(TopLoc_Location()), solid.Location().Transformation()
        solids.Next()
    loose = TopExp_Explorer(shape, TopAbs_FACE, TopAbs_SOLID)
    while loose.More():
        yield loose.Current(), gp_Trsf()
        loose.Next()


# What was measured of the last few thousand faces. Most steps of a recipe change only a few of
# the part's faces, and a screw may be in an assembly forty times.
_KEEP = 8000
_measured: OrderedDict = OrderedDict()


def _remembered(what, shape, work):
    """*work()*, or what it gave for *what* of this very shape before."""
    key = what, hash(shape)
    for other, value in _measured.get(key, ()):
        if other.IsEqual(shape):
            _measured.move_to_end(key)
            return value
    value = work()
    _measured[key] = [*_measured.get(key, ()), (shape, value)]
    while len(_measured) > _KEEP:
        _measured.popitem(last=False)
    return value


def _area(face) -> float:
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.TopLoc import TopLoc_Location

    def measure() -> float:
        kind = _kind(face)
        if kind == "swept":
            return _meshed(face)[0]
        props = GProp_GProps()
        if kind == "freeform":
            BRepGProp.SurfaceProperties_s(face, props, 1e-4)
        else:
            BRepGProp.SurfaceProperties_s(face, props)
        return props.Mass()

    return _remembered("area", face.Located(TopLoc_Location()), measure)


def _landmark(solid) -> tuple[float, float, float]:
    """A point near a solid to measure it from: the origin, unless that is far off. It hardly ever
    moves while a part is being built, so what was measured from it stays good."""
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    box = Bnd_Box()
    BRepBndLib.Add_s(solid, box)
    if box.IsVoid():
        return 0.0, 0.0, 0.0
    ends = box.Get()
    grid = 2.0 ** math.ceil(math.log2(max(math.dist(ends[:3], ends[3:]), 1e-6)))
    return tuple(round((a + b) / 2 / grid) * grid for a, b in zip(ends[:3], ends[3:]))


def _share(face, near: tuple[float, float, float]) -> tuple[float, tuple[float, float, float]]:
    """The volume between a face and the point *near*, less than nothing where the face looks
    towards it, and that volume's centre of mass."""
    from OCP.BRep import BRep_Builder, BRep_Tool
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepGProp import BRepGProp
    from OCP.gp import gp_Pnt
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_VERTEX
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS, TopoDS_Compound

    def measure():
        kind = _kind(face)
        if kind == "swept":
            return _meshed(face, near)[1:]
        # OpenCascade measures from the average of the vertices: one more puts that where we want it.
        corners, total = 0, [0.0, 0.0, 0.0]
        vertices = TopExp_Explorer(face, TopAbs_VERTEX)
        while vertices.More():
            p = BRep_Tool.Pnt_s(TopoDS.Vertex_s(vertices.Current()))
            corners, total = corners + 1, [a + b for a, b in zip(total, (p.X(), p.Y(), p.Z()))]
            vertices.Next()
        both, make = TopoDS_Compound(), BRep_Builder()
        make.MakeCompound(both)
        make.Add(both, face)
        make.Add(both, BRepBuilderAPI_MakeVertex(
            gp_Pnt(*(n * (corners + 1) - a for n, a in zip(near, total)))).Vertex())
        props = GProp_GProps()
        if kind == "freeform":
            BRepGProp.VolumeProperties_s(both, props, 1e-5, False, False)
        else:
            BRepGProp.VolumeProperties_s(both, props)
        c = props.CentreOfMass()
        return props.Mass(), (c.X(), c.Y(), c.Z())

    return _remembered(near, face, measure)


def extent(shape) -> dict[str, tuple[float, float]] | None:
    """How far a shape reaches: {"X": (min, max), "Y": …, "Z": …}, or None if it is empty."""
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    faces = list(faces_of(shape))

    def quick(part):                     # never too small
        box = Bnd_Box()
        BRepBndLib.Add_s(part, box)
        return None if box.IsVoid() else box.Get()

    if not any(_is_freeform(f) or _is_boxed_loosely(f) for f in faces):
        ends = quick(shape)
    else:
        # Only the faces that may reach furthest need the careful way.
        ends, rough = None, sorted(((q, f) for f in faces if (q := quick(f))), key=lambda x: -math.dist(x[0][:3], x[0][3:]))
        for q, face in rough:
            if ends and all(a <= b for a, b in zip(ends[:3], q[:3])) and all(a >= b for a, b in zip(ends[3:], q[3:])):
                continue
            if box := _face_box(face):
                ends = box if ends is None else (*map(min, ends[:3], box[:3]), *map(max, ends[3:], box[3:]))
    return {axis: (ends[k], ends[k + 3]) for k, axis in enumerate("XYZ")} if ends else None


def _face_box(face) -> tuple | None:
    """The lowest and highest corners of a face, in one row. A copy that was only shifted is not measured again."""
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    from OCP.gp import gp_Identity, gp_Translation
    from OCP.TopLoc import TopLoc_Location
    move = face.Location().Transformation()
    still = move.Form() in (gp_Identity, gp_Translation)
    by = move.TranslationPart().Coord() if still else (0.0, 0.0, 0.0)
    one = face.Located(TopLoc_Location()) if still else face

    def measure():
        box = Bnd_Box()
        BRepBndLib.AddOptimal_s(one, box, False, False)
        return None if box.IsVoid() else box.Get()

    ends = _remembered("box", one, measure)
    return ends and tuple(a + b for a, b in zip(ends, by * 2))


def faces_of(shape):
    """Every face of a shape, one that is used twice twice."""
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    faces = TopExp_Explorer(shape, TopAbs_FACE)
    while faces.More():
        yield TopoDS.Face_s(faces.Current())
        faces.Next()


def _is_freeform(face) -> bool:
    return _kind(face) != "plain"


def _is_boxed_loosely(face) -> bool:
    """Whether the quick box of a face is too big: of a rounded edge (a piece of a torus) by up to a
    tenth of its size, and of a piece of a ball."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Sphere, GeomAbs_Torus
    return BRep_Tool.Surface_s(face) is not None \
        and BRepAdaptor_Surface(face, False).GetType() in (GeomAbs_Torus, GeomAbs_Sphere)


def _kind(face) -> str:
    """How a face has to be measured: "plain", "freeform" or "swept"."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
    from OCP.GeomAbs import (GeomAbs_Circle, GeomAbs_Cone, GeomAbs_Cylinder, GeomAbs_Line, GeomAbs_Plane,
                             GeomAbs_Sphere, GeomAbs_SurfaceOfExtrusion, GeomAbs_Torus)
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    if BRep_Tool.Surface_s(face) is None:          # a mesh: triangles and no surface
        return "plain"
    surface = BRepAdaptor_Surface(face, False).GetType()
    if surface == GeomAbs_SurfaceOfExtrusion:
        return "swept"
    if surface not in (GeomAbs_Plane, GeomAbs_Cylinder, GeomAbs_Cone, GeomAbs_Sphere, GeomAbs_Torus):
        return "freeform"
    edges = TopExp_Explorer(face, TopAbs_EDGE)
    while edges.More():
        edge = TopoDS.Edge_s(edges.Current())
        if not BRep_Tool.Degenerated_s(edge) and BRepAdaptor_Curve(edge).GetType() not in (GeomAbs_Line, GeomAbs_Circle):
            return "freeform"
        edges.Next()
    return "plain"


# Where to look inside a triangle, and how much each point counts, to add up something smooth.
_GAUSS = [((2 / 3, 1 / 6, 1 / 6), 1 / 3), ((1 / 6, 2 / 3, 1 / 6), 1 / 3), ((1 / 6, 1 / 6, 2 / 3), 1 / 3)]


def _meshed(face, near=(0.0, 0.0, 0.0)) -> tuple[float, float, tuple[float, float, float]]:
    """The area of a face, and what _share says of it. A mesh only cuts the face up: the sums are
    of the surface itself, inside each triangle."""
    import numpy as np
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.gp import gp_Pnt, gp_Vec
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS
    copy = TopoDS.Face_s(BRepBuilderAPI_Copy(face).Shape())
    BRepMesh_IncrementalMesh(copy, 0.01, True, 0.1, False)
    mesh = BRep_Tool.Triangulation_s(copy, TopLoc_Location())
    if mesh is None or not mesh.HasUVNodes():
        return 0.0, 0.0, tuple(near)
    at = np.array([mesh.UVNode(i).Coord() for i in range(1, mesh.NbNodes() + 1)])
    corners = at[[[mesh.Triangle(i).Value(k) - 1 for k in (1, 2, 3)] for i in range(1, mesh.NbTriangles() + 1)]]
    (au, av), (bu, bv) = (corners[:, 1] - corners[:, 0]).T, (corners[:, 2] - corners[:, 0]).T
    sizes = np.abs(au * bv - av * bu) / 2
    surface = BRepAdaptor_Surface(face)
    p, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
    points, slopes, weights = [], [], []
    for mix, count in _GAUSS:
        for (u, v), size in zip(np.einsum("k,tkc->tc", mix, corners), sizes):
            surface.D1(float(u), float(v), p, du, dv)
            points.append((p.X(), p.Y(), p.Z()))
            slopes.append(((du.X(), du.Y(), du.Z()), (dv.X(), dv.Y(), dv.Z())))
            weights.append(count * size)
    slopes, middle = np.array(slopes), np.array(near)
    patches = np.cross(slopes[:, 0], slopes[:, 1]) * np.array(weights)[:, None]
    out = np.array(points) - middle
    shares = np.einsum("ij,ij->i", out, patches) / 3 * (-1 if face.Orientation() == TopAbs_REVERSED else 1)
    share = float(shares.sum())
    centre = 0.75 * (shares[:, None] * out).sum(axis=0) / share if share else np.zeros(3)
    return float(np.linalg.norm(patches, axis=1).sum()), share, tuple(float(x) for x in centre + middle)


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
