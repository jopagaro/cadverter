"""Export: the part as a file other programs open.

Meshes for 3D printing and the web (STL, 3MF, OBJ, GLB), a STEP file for solids that came
in as IGES or BREP, and the part's tables as CSV (the bill of materials of an assembly, and
every detected feature).

The mesh writers need nothing beyond numpy, so the core library stays light. Coordinates
are millimetres throughout: OpenCascade converts every file to millimetres when it reads it,
which is also what slicers expect. GLB is the one exception — glTF is defined in metres
with Y up, so that file is scaled and turned to match.

STL, 3MF and OBJ are welded: a vertex shared by two faces is written once, so a slicer sees
one closed surface rather than a pile of loose patches. GLB keeps each face's own vertices,
so the edges between faces stay sharp when it is lit.
"""

from __future__ import annotations

import csv
import io
import json
import struct
import zipfile
from dataclasses import dataclass
from xml.sax.saxutils import quoteattr

import numpy as np

# kind → (file extension, media type)
FORMATS = {
    "stl":          (".stl", "model/stl"),
    "3mf":          (".3mf", "model/3mf"),
    "obj":          (".obj", "model/obj"),
    "glb":          (".glb", "model/gltf-binary"),
    "step":         (".step", "model/step"),
    "bom.csv":      (".csv", "text/csv"),
    "features.csv": (".csv", "text/csv"),
}

MESH_KINDS = ("stl", "3mf", "obj", "glb")


class ExportError(ValueError):
    """The part can't be written in the format asked for (e.g. a BOM of a single part)."""


@dataclass
class Body:
    """One piece of the export — the whole part, or one component of an assembly."""

    name: str
    positions: np.ndarray       # (V, 3) float64, millimetres
    triangles: np.ndarray       # (T, 3) int64, wound outward
    normals: np.ndarray         # (V, 3) float64, smooth within a face
    color: str = ""             # "#rrggbb", for the formats that have colour


# ── Entry point ──────────────────────────────────────────────────────────────

def export_part(kind: str, shape, *, name: str = "Part", graph=None, features=None,
                feature_ids=None, assembly=None, is_mesh: bool = False,
                originating_system: str | None = None) -> bytes:
    """The part written as *kind* (a key of FORMATS). A STEP file's product is called *name*."""
    if kind not in FORMATS:
        raise ExportError(f"Unknown export format {kind!r}")
    if kind == "bom.csv":
        return bom_csv(assembly)
    if kind == "features.csv":
        return features_csv(features, feature_ids, graph, assembly)
    if kind == "step":
        if is_mesh:
            raise ExportError("A mesh has no solid geometry to write as STEP")
        if assembly and assembly.instance_count > 1 and assembly.document is not None:
            return document_bytes(assembly.document, name, originating_system)
        return step_bytes(shape, name=name, originating_system=originating_system)

    bodies = tessellate(shape, name=name, assembly=assembly)
    if not bodies:
        raise ExportError("The part has no surfaces to export")
    if kind == "glb":
        return glb_bytes(bodies)
    welded = [weld(b) for b in bodies]
    if kind == "stl":
        return stl_bytes(welded, name)
    if kind == "3mf":
        return threemf_bytes(welded)
    return obj_bytes(welded)


# ── Tessellation ─────────────────────────────────────────────────────────────

def tessellate(shape, *, name: str = "Part", assembly=None) -> list[Body]:
    """Triangles fine enough to print, one Body per component (or one for a single part).

    Meshes a copy, so the session's own shape keeps the coarser triangles the 3D view uses.
    """
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.BRepTools import BRepTools
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp
    from OCP.TopTools import TopTools_IndexedMapOfShape
    from OCP.TopoDS import TopoDS

    from .viewmesh import _bounds, _face_triangles

    copy = BRepBuilderAPI_Copy(shape, True, False).Shape()
    lo, hi = _bounds(copy)
    diag = float(np.linalg.norm(hi - lo)) or 1.0
    # About 0.015 mm off the true surface on a hand-sized part and never coarser than 0.1 mm
    # on a large assembly, with 0.2 rad (about 31 sides to a hole) so small holes print round.
    linear = min(max(diag * 0.0002, 0.002), 0.1)
    BRepMesh_IncrementalMesh(copy, linear, False, 0.2, True)

    faces = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(copy, TopAbs_FACE, faces)
    # Now and then a few triangles are missing in the middle of a freeform face with a lot cut out
    # of it. A little finer, they are there.
    for finer in (0.93, 0.86, 0.8, 0.74):
        if not any(_is_torn(TopoDS.Face_s(faces.FindKey(i))) for i in range(1, faces.Extent() + 1)):
            break
        BRepTools.Clean_s(copy)
        BRepMesh_IncrementalMesh(copy, linear * finer, False, 0.2, True)

    owner = assembly.face_owner if assembly else {}
    groups: dict[int, list[tuple[np.ndarray, ...]]] = {}
    for i in range(1, faces.Extent() + 1):
        face = TopoDS.Face_s(faces.FindKey(i))
        pts, tris, smooth = _face_triangles(face, reversed_=face.Orientation() == TopAbs_REVERSED)
        if len(tris):
            groups.setdefault(owner.get(i, -1), []).append((pts, tris, smooth))

    names = _body_names(assembly, name)
    colors = dict(enumerate(assembly.colors())) if assembly and assembly.instance_count > 1 else {}
    bodies = []
    for key in sorted(groups):
        positions, triangles, normals, base = [], [], [], 0
        for pts, tris, smooth in groups[key]:
            positions.append(pts)
            normals.append(smooth)
            triangles.append(tris + base)
            base += len(pts)
        bodies.append(Body(names.get(key, name), np.concatenate(positions),
                           np.concatenate(triangles), np.concatenate(normals), colors.get(key, "")))
    return bodies


def _is_torn(face) -> bool:
    """Whether a freeform face's triangles have an open edge away from the face's own boundary."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_BezierSurface, GeomAbs_BSplineSurface
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    if BRepAdaptor_Surface(face, False).GetType() not in (GeomAbs_BSplineSurface, GeomAbs_BezierSurface):
        return False
    place = TopLoc_Location()
    mesh = BRep_Tool.Triangulation_s(face, place)
    if mesh is None or not mesh.NbTriangles():
        return False
    rim, edges = set(), TopExp_Explorer(face, TopAbs_EDGE)
    while edges.More():
        line = BRep_Tool.PolygonOnTriangulation_s(TopoDS.Edge_s(edges.Current()), mesh, place)
        if line is not None:
            rim |= {line.Node(k) for k in range(1, line.NbNodes() + 1)}
        edges.Next()
    tris = np.array([mesh.Triangle(k).Get() for k in range(1, mesh.NbTriangles() + 1)])
    sides = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    sides, uses = np.unique(sides, axis=0, return_counts=True)
    return not np.isin(sides[uses == 1], list(rim)).all()


def _body_names(assembly, fallback: str) -> dict[int, str]:
    """Component names, numbered where a part appears more than once ("Bolt 2")."""
    if not assembly:
        return {}
    from collections import Counter
    totals = Counter(inst.name for inst in assembly.instances)
    seen: Counter = Counter()
    out = {}
    for inst in assembly.instances:
        seen[inst.name] += 1
        out[inst.index] = inst.name if totals[inst.name] == 1 else f"{inst.name} {seen[inst.name]}"
    out[-1] = fallback
    return out


def weld(body: Body, tolerance: float = 1e-5) -> Body:
    """Merge vertices that sit at the same point and drop triangles that collapse.

    Neighbouring faces are meshed along the same edge points, so after welding a closed
    solid has every edge shared by exactly two triangles.
    """
    key = np.round(body.positions / tolerance).astype(np.int64)
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    tris = inverse[body.triangles]
    keep = (tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])
    return Body(body.name, body.positions[first], tris[keep], np.zeros((len(first), 3)), body.color)


def open_edges(triangles: np.ndarray) -> int:
    """How many edges are used by other than two triangles — 0 for a watertight mesh."""
    if not len(triangles):
        return 0
    edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    edges.sort(axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return int(np.count_nonzero(counts != 2))


# ── Mesh writers ─────────────────────────────────────────────────────────────

def stl_bytes(bodies: list[Body], name: str = "Part") -> bytes:
    """Binary STL — every body in one file, as slicers expect."""
    pts = np.concatenate([b.positions[b.triangles] for b in bodies])        # (T, 3, 3)
    normal = np.cross(pts[:, 1] - pts[:, 0], pts[:, 2] - pts[:, 0])
    length = np.linalg.norm(normal, axis=1, keepdims=True)
    normal = np.divide(normal, length, out=np.zeros_like(normal), where=length > 0)

    record = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    rows = np.zeros(len(pts), dtype=record)
    rows["n"] = normal
    rows["v"] = pts
    header = f"CADVERT export: {name} (millimetres)".encode("ascii", "replace")[:80].ljust(80, b" ")
    return header + struct.pack("<I", len(rows)) + rows.tobytes()


def threemf_bytes(bodies: list[Body]) -> bytes:
    """3MF, one object per body, so a slicer can place or skip components separately."""
    objects, items = [], []
    colors = list(dict.fromkeys(b.color for b in bodies if b.color))
    palette = len(bodies) + 1           # the colours' own resource, after the objects' numbers
    for n, body in enumerate(bodies, start=1):
        paint = f' pid="{palette}" pindex="{colors.index(body.color)}"' if body.color else ""
        vertices = _repeat('<vertex x="%.5f" y="%.5f" z="%.5f"/>', body.positions)
        triangles = _repeat('<triangle v1="%d" v2="%d" v3="%d"/>', body.triangles)
        objects.append(f'<object id="{n}" type="model" name={quoteattr(body.name)}{paint}><mesh>'
                       f"<vertices>{vertices}</vertices><triangles>{triangles}</triangles>"
                       "</mesh></object>")
        items.append(f'<item objectid="{n}"/>')
    if colors:
        bases = "".join(f'<base name="{c}" displaycolor="{c.upper()}"/>' for c in colors)
        objects.insert(0, f'<basematerials id="{palette}">{bases}</basematerials>')
    model = ('<?xml version="1.0" encoding="UTF-8"?>\n'
             '<model unit="millimeter" xml:lang="en-US" '
             'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
             '<metadata name="Application">CADVERT</metadata>'
             f'<resources>{"".join(objects)}</resources><build>{"".join(items)}</build></model>')

    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml",
                   '<?xml version="1.0" encoding="UTF-8"?>\n'
                   '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                   '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                   '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
                   "</Types>")
        z.writestr("_rels/.rels",
                   '<?xml version="1.0" encoding="UTF-8"?>\n'
                   '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   '<Relationship Target="/3D/3dmodel.model" Id="rel0" '
                   'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>'
                   "</Relationships>")
        z.writestr("3D/3dmodel.model", model)
    return out.getvalue()


def obj_bytes(bodies: list[Body]) -> bytes:
    """Wavefront OBJ, one named object per body."""
    lines = ["# CADVERT export (millimetres)\n"]
    base = 1
    for body in bodies:
        lines.append(f"o {_obj_name(body.name)}\n")
        lines.append(_repeat("v %.5f %.5f %.5f\n", body.positions))
        lines.append(_repeat("f %d %d %d\n", body.triangles + base))
        base += len(body.positions)
    return "".join(lines).encode()


def _obj_name(name: str) -> str:
    return "_".join(name.split()) or "Part"


def _repeat(fmt: str, rows: np.ndarray) -> str:
    """*fmt* filled in once per row — one C-level format call, far quicker than a loop."""
    return (fmt * len(rows)) % tuple(rows.ravel().tolist())


def glb_bytes(bodies: list[Body]) -> bytes:
    """Binary glTF 2.0 for the web: metres, Y up, one mesh node per body."""
    blob = bytearray()
    views, accessors, meshes, nodes = [], [], [], []
    colors = list(dict.fromkeys(b.color for b in bodies))

    def add(array: np.ndarray, target: int) -> int:
        while len(blob) % 4:
            blob.append(0)
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": array.nbytes, "target": target})
        blob.extend(array.tobytes())
        return len(views) - 1

    for body in bodies:
        pos = body.positions.astype(np.float32)
        nrm = body.normals.astype(np.float32)
        idx = body.triangles.astype(np.uint32).reshape(-1)
        p = len(accessors)
        accessors += [
            {"bufferView": add(pos, 34962), "componentType": 5126, "count": len(pos), "type": "VEC3",
             "min": pos.min(axis=0).tolist(), "max": pos.max(axis=0).tolist()},
            {"bufferView": add(nrm, 34962), "componentType": 5126, "count": len(nrm), "type": "VEC3"},
            {"bufferView": add(idx, 34963), "componentType": 5125, "count": len(idx), "type": "SCALAR"},
        ]
        meshes.append({"name": body.name, "primitives": [
            {"attributes": {"POSITION": p, "NORMAL": p + 1}, "indices": p + 2,
             "material": colors.index(body.color)}]})
        nodes.append({"name": body.name, "mesh": len(meshes) - 1})

    # The root turns CAD's Z-up millimetres into glTF's Y-up metres.
    nodes.append({"name": "CADVERT export", "children": list(range(len(bodies))),
                  "rotation": [-0.70710678, 0.0, 0.0, 0.70710678], "scale": [0.001, 0.001, 0.001]})
    gltf = {
        "asset": {"version": "2.0", "generator": "CADVERT"},
        "scene": 0,
        "scenes": [{"nodes": [len(nodes) - 1]}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": [{"name": c or "Part", "doubleSided": False, "pbrMetallicRoughness": {
            "baseColorFactor": _linear(c) if c else [0.72, 0.74, 0.77, 1.0],
            "metallicFactor": 0.3, "roughnessFactor": 0.5}} for c in colors],
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": len(blob)}],
    }
    while len(blob) % 4:
        blob.append(0)
    head = json.dumps(gltf, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 4)
    total = 12 + 8 + len(head) + 8 + len(blob)
    return b"".join([
        struct.pack("<4sII", b"glTF", 2, total),
        struct.pack("<I4s", len(head), b"JSON"), head,
        struct.pack("<I4s", len(blob), b"BIN\0"), bytes(blob),
    ])


def _linear(color: str) -> list[float]:
    """A "#rrggbb" colour as glTF's linear RGBA."""
    out = []
    for v in bytes.fromhex(color[1:]):
        c = v / 255
        out.append(round(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4, 5))
    return out + [1.0]


# ── STEP ─────────────────────────────────────────────────────────────────────

def document_bytes(document, name: str | None = None, originating_system: str | None = None) -> bytes:
    """An assembly as a STEP file, from the XDE document that holds its tree, names, colours and
    materials. Each distinct part is written once, however many copies of it there are."""
    from OCP.STEPCAFControl import STEPCAFControl_Writer

    writer = STEPCAFControl_Writer()
    writer.SetNameMode(True)
    writer.SetColorMode(True)
    writer.SetMaterialMode(True)
    if not writer.Transfer(document):
        raise ExportError("OpenCascade couldn't convert the assembly to STEP")
    _label_file(writer.ChangeWriter().Model(), name, originating_system)
    return _escaped(_written(writer))


def step_bytes(shape, name: str | None = None, originating_system: str | None = None) -> bytes:
    """The solid as an AP214 STEP file, in millimetres.

    With *name*, the file's product is called that instead of OpenCascade's default
    ("Open CASCADE STEP translator 7.9 1"), which CAD programs show as the part name.
    """
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

    writer = STEPControl_Writer()
    if writer.Transfer(shape, STEPControl_AsIs) != IFSelect_RetDone:
        raise ExportError("OpenCascade couldn't convert the part to STEP")
    if name or originating_system:
        _label_step(writer.Model(), name, originating_system)
    return _written(writer)


def _written(writer) -> bytes:
    """What a STEP writer writes, by way of a file: the only place it can write to."""
    import os
    import tempfile
    from OCP.IFSelect import IFSelect_RetDone

    fd, path = tempfile.mkstemp(suffix=".step")
    os.close(fd)
    try:
        if writer.Write(path) != IFSelect_RetDone:
            raise ExportError("OpenCascade couldn't write the STEP file")
        with open(path, "rb") as f:
            return f.read()
    finally:
        os.unlink(path)


def _label_step(model, name: str | None, originating_system: str | None) -> None:
    """Name the product and say which program wrote the file."""
    from OCP.StepBasic import StepBasic_Product
    from OCP.TCollection import TCollection_HAsciiString

    name = _ascii(name)
    _label_file(model, name, originating_system)
    for i in range(1, model.NbEntities() + 1) if name else ():
        entity = model.Value(i)
        if isinstance(entity, StepBasic_Product):
            entity.SetName(TCollection_HAsciiString(name))
            entity.SetId(TCollection_HAsciiString(name))


def _label_file(model, name: str | None, originating_system: str | None) -> None:
    from OCP.APIHeaderSection import APIHeaderSection_MakeHeader
    from OCP.TCollection import TCollection_HAsciiString

    header = APIHeaderSection_MakeHeader(model)
    if name := _ascii(name):
        header.SetName(TCollection_HAsciiString(name))
    if originating_system:
        header.SetOriginatingSystem(TCollection_HAsciiString(originating_system))


def _ascii(name: str | None) -> str:
    """STEP strings are ASCII here; "Ø" or "ü" would otherwise reach the file raw."""
    import unicodedata
    return unicodedata.normalize("NFKD", name or "").encode("ascii", "ignore").decode().strip()


def _escaped(step: bytes) -> bytes:
    """A STEP file with the letters its names may have beyond ASCII written the way the standard
    has it (``\\X2\\00FC\\X0\\``); OpenCascade writes them raw, which other programs misread."""
    import re
    return re.sub(rb"[\x80-\xff]+", lambda m: b"\\X2\\" + m[0].decode("utf-8", "replace").encode("utf-16-be").hex()
                  .upper().encode() + b"\\X0\\", step)


# ── Tables ───────────────────────────────────────────────────────────────────

def bom_csv(assembly) -> bytes:
    """The bill of materials: one row per distinct part, most used first."""
    if not assembly or assembly.instance_count < 2:
        raise ExportError("This file is a single part, so it has no bill of materials")
    parts = assembly.bill_of_materials()
    material = any(r["material"] for r in parts)         # no column for what no part has
    rows = [["Item", "Part", "Quantity", "Volume each (mm³)", "Volume total (mm³)", "Where"]
            + ["Material"] * material]
    for n, r in enumerate(parts, start=1):
        rows.append([n, r["name"], r["quantity"], _num(r["volume_each"]), _num(r["volume_total"]),
                     "; ".join(r["locations"])] + [r["material"]] * material)
    return _csv(rows)


def features_csv(features, feature_ids, graph=None, assembly=None) -> bytes:
    """Every detected feature: what it is, its key sizes, and where it is.

    For a hole the position is the centre of its opening; for other features it is the
    centre the detector recorded, if any.
    """
    from .viewmesh import _feature_detail

    if not features:
        raise ExportError("No features were found on this part")
    edges = {e.id: e for e in graph.edges} if graph is not None else {}
    rows = [["ID", "Type", "Description", "Diameter (mm)", "Depth (mm)", "Radius (mm)",
             "Standard", "X (mm)", "Y (mm)", "Z (mm)", "Axis", "Component", "Faces"]]
    for feat, fid in zip(features, feature_ids or [""] * len(features)):
        p = feat.parameters
        diameter = p.get("diameter") or p.get("bore_diameter")
        point = _feature_point(feat, edges)
        axis = p.get("axis") or p.get("axis_dir")
        owner = assembly.owner_of_faces(feat.face_ids) if assembly else None
        rows.append([
            fid, feat.feature_type.replace("_", " ").title(), _feature_detail(feat, "mm"),
            _num(diameter), _num(p.get("depth")), _num(p.get("radius") if feat.feature_type == "FILLET" else None),
            feat.standard_match or "",
            *(_num(v) for v in (point if point is not None else (None, None, None))),
            _axis_label(axis), owner.name if owner else "",
            " ".join(f"F{f}" for f in sorted(set(feat.face_ids))),
        ])
    return _csv(rows)


def _feature_point(feat, edges: dict):
    p = feat.parameters
    entry = p.get("entry_face_id")
    if entry is not None:
        for eid in feat.edge_ids:
            e = edges.get(eid)
            if e is not None and entry in e.face_ids and (e.geometry or {}).get("center"):
                return e.geometry["center"]
    return p.get("center") or p.get("axis_origin")


def _axis_label(axis) -> str:
    if not axis:
        return ""
    v = np.asarray(axis, dtype=float)
    k = int(np.argmax(np.abs(v)))
    if abs(v[k]) > 0.9999:
        return ("+" if v[k] > 0 else "-") + "XYZ"[k]
    return "(" + ", ".join(f"{c:.3f}" for c in v) + ")"


def _num(v) -> str:
    if v is None:
        return ""
    v = round(float(v), 4)
    return f"{v:.4f}".rstrip("0").rstrip(".") if v != 0 else "0"


def _csv(rows) -> bytes:
    out = io.StringIO()
    csv.writer(out, lineterminator="\r\n").writerows(rows)
    # The byte-order mark makes Excel read the file as UTF-8 (the ∅ and ³ signs).
    return ("﻿" + out.getvalue()).encode("utf-8")
