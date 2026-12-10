"""Viewer mesh: the part as triangles an app can draw, each one tagged with its B-REP face.

An interactive 3D view needs triangles, but CADVERT's view also needs to know which face a
triangle came from, so a click lands on "F212 · hole_7" rather than an anonymous polygon.
Faces are numbered exactly as topology.py numbers them (TopExp map order, 1-based), and each
face's triangles are contiguous, so a picked triangle maps back to its face with a binary
search over the face ranges.

Binary layout (little-endian), version 1:

    b"CVM1"                 magic
    uint32                  header length H
    H bytes                 JSON header, space-padded to a multiple of 4
    float32[3V]             vertex positions
    float32[3V]             vertex normals (smooth within a face, sharp across edges)
    uint32[3T]              triangle vertex indices
    uint32[2F]              per face: first triangle, triangle count (face ID = index + 1)
    float32[3P]             edge points
    uint32[2S]              edge segments, as pairs of edge-point indices

The header carries the counts (V, T, F, P, S), the bounding box and the units. An assembly's also
has ``components``: ``[{"name", "color", "first", "count"}, …]``, one per placed copy in face
order, where ``first`` is the 0-based index of its first face and ``count`` how many follow on.
"""

from __future__ import annotations

import json
import struct

import numpy as np

MAGIC = b"CVM1"


def build_view_mesh(shape, graph=None, units: str = "mm", assembly=None) -> bytes:
    """Tessellate *shape* for display and pack it in the format described above.

    *graph* (a TopologyGraph) is optional; with it, seam edges — the line where a cylinder's
    surface wraps onto itself — are left out, as every CAD viewer does. *assembly* (an
    AssemblyInfo) adds which faces belong to which component, and its colour.
    """
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp
    from OCP.TopTools import TopTools_IndexedMapOfShape
    from OCP.TopoDS import TopoDS

    lo, hi = _bounds(shape)
    diag = float(np.linalg.norm(hi - lo)) or 1.0
    # Fine enough that small holes read as round on a large assembly, coarse enough to stay
    # quick: the angular limit does most of the work on curved faces.
    linear = max(diag * 0.0008, 1e-4)
    BRepMesh_IncrementalMesh(shape, linear, False, 0.3, True)

    faces = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, TopAbs_FACE, faces)

    positions: list[np.ndarray] = []
    normals: list[np.ndarray] = []
    triangles: list[np.ndarray] = []
    ranges = np.zeros((faces.Extent(), 2), dtype=np.uint32)
    vertex_base = tri_base = 0

    for i in range(1, faces.Extent() + 1):
        face = TopoDS.Face_s(faces.FindKey(i))
        pts, tris, smooth = _face_triangles(face, reversed_=face.Orientation() == TopAbs_REVERSED)
        ranges[i - 1] = (tri_base, len(tris))
        if not len(tris):
            continue
        positions.append(pts)
        normals.append(smooth)
        triangles.append(tris + vertex_base)
        vertex_base += len(pts)
        tri_base += len(tris)

    edge_points, edge_segments = _edges(shape, graph, linear)

    pos = np.concatenate(positions).astype(np.float32) if positions else np.zeros((0, 3), np.float32)
    nrm = np.concatenate(normals).astype(np.float32) if normals else np.zeros((0, 3), np.float32)
    idx = np.concatenate(triangles).astype(np.uint32) if triangles else np.zeros((0, 3), np.uint32)

    # The box of what is drawn, which is tighter than OpenCascade's (that one is padded
    # for curved surfaces) — the app labels the part's overall size from it.
    if len(pos):
        lo, hi = pos.min(axis=0).astype(np.float64), pos.max(axis=0).astype(np.float64)

    header = {
        "version": 1,
        "units": units,
        "vertices": int(len(pos)),
        "triangles": int(len(idx)),
        "faces": int(len(ranges)),
        "edge_points": int(len(edge_points)),
        "edge_segments": int(len(edge_segments)),
        "bbox": [float(v) for v in (*lo, *hi)],
    }
    if assembly and assembly.instance_count > 1:
        header["components"] = component_ranges(assembly, len(ranges))
    head = json.dumps(header).encode()
    head += b" " * (-len(head) % 4)
    return b"".join([
        MAGIC, struct.pack("<I", len(head)), head,
        pos.tobytes(), nrm.tobytes(), idx.tobytes(), ranges.tobytes(),
        edge_points.astype(np.float32).tobytes(), edge_segments.astype(np.uint32).tobytes(),
    ])


def component_ranges(assembly, faces: int) -> list[dict]:
    """Which run of faces each placed component is, for a view to colour or pick it whole.

    Faces are numbered component by component, so a component is one run; a file that mixes them
    gives a component with several runs an entry for each, and faces of no component have none.
    """
    colors = assembly.colors()
    out: list[dict] = []
    last = None
    for face in range(1, faces + 1):
        owner = assembly.face_owner.get(face)
        if owner is None:
            last = None
        elif owner == last:
            out[-1]["count"] += 1
        else:
            out.append({"name": assembly.instances[owner].name, "color": colors[owner],
                        "first": face - 1, "count": 1})
            last = owner
    return out


def read_header(data: bytes) -> dict:
    """The JSON header of a packed mesh (for tests and debugging)."""
    if data[:4] != MAGIC:
        raise ValueError("not a CADVERT view mesh")
    (n,) = struct.unpack_from("<I", data, 4)
    return json.loads(data[8:8 + n])


# ── Faces ────────────────────────────────────────────────────────────────────

def _face_triangles(face, reversed_: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """World-space nodes, 0-based triangles wound outward, and the normal at each node, of one
    meshed face."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepLib import BRepLib_ToolTriangulatedShape
    from OCP.TopLoc import TopLoc_Location

    loc = TopLoc_Location()
    tri = BRep_Tool.Triangulation_s(face, loc)
    if tri is None or tri.NbTriangles() == 0:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), np.zeros((0, 3))

    pts = np.array([tri.Node(k).Coord() for k in range(1, tri.NbNodes() + 1)], dtype=np.float64)
    tris = np.array([tri.Triangle(k).Get() for k in range(1, tri.NbTriangles() + 1)], dtype=np.int64) - 1
    if reversed_:
        tris = tris[:, [0, 2, 1]]
    normals = None
    if BRep_Tool.Surface_s(face) is not None:
        # From the surface itself: averaged from the triangles, long thin ones show as scratches.
        BRepLib_ToolTriangulatedShape.ComputeNormals_s(face, tri)
        if tri.HasNormals():
            normals = np.array([tri.Normal(k).Coord() for k in range(1, len(pts) + 1)], dtype=np.float64)
            normals = -normals if reversed_ else normals
    if not loc.IsIdentity():
        pts = _apply(loc.Transformation(), pts)
        if normals is not None:
            normals = _apply(loc.Transformation(), normals) - _apply(loc.Transformation(), np.zeros((1, 3)))
    averaged = _vertex_normals(pts, tris)
    if normals is None:
        return pts, tris, averaged
    # A cone's tip has no normal of its own, and a surface may face the other way than its face.
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, length, out=np.zeros_like(normals), where=length > 0)
    return pts, tris, np.where(np.sum(normals * averaged, axis=1, keepdims=True) > 0.5, normals, averaged)


def _vertex_normals(pts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals within one face, so curved faces shade smoothly."""
    a, b, c = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
    fn = np.cross(b - a, c - a)
    vn = np.zeros_like(pts)
    for k in range(3):
        np.add.at(vn, tris[:, k], fn)
    length = np.linalg.norm(vn, axis=1, keepdims=True)
    return np.divide(vn, length, out=np.zeros_like(vn), where=length > 0)


def _apply(trsf, pts: np.ndarray) -> np.ndarray:
    m = np.array([[trsf.Value(r, c) for c in range(1, 5)] for r in range(1, 4)])
    return pts @ m[:, :3].T + m[:, 3]


def _bounds(shape) -> tuple[np.ndarray, np.ndarray]:
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib

    box = Bnd_Box()
    BRepBndLib.Add_s(shape, box)
    if box.IsVoid():
        return np.zeros(3), np.ones(3)
    x0, y0, z0, x1, y1, z1 = box.Get()
    return np.array([x0, y0, z0]), np.array([x1, y1, z1])


# ── Edges ────────────────────────────────────────────────────────────────────

def _edges(shape, graph, deflection: float) -> tuple[np.ndarray, np.ndarray]:
    """Polylines for the part's visible edges, as a point list and index pairs."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GCPnts import GCPnts_TangentialDeflection
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp
    from OCP.TopTools import TopTools_IndexedMapOfShape
    from OCP.TopoDS import TopoDS

    seams: set[int] = set()
    if graph is not None:
        seams = {e.id for e in graph.edges if len(set(e.face_ids)) < 2}

    edges = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, TopAbs_EDGE, edges)

    points: list[tuple[float, float, float]] = []
    segments: list[tuple[int, int]] = []
    for i in range(1, edges.Extent() + 1):
        if i in seams:
            continue
        edge = TopoDS.Edge_s(edges.FindKey(i))
        if BRep_Tool.Degenerated_s(edge):
            continue
        try:
            curve = BRepAdaptor_Curve(edge)
            sampler = GCPnts_TangentialDeflection(curve, 0.3, deflection, 2)
        except Exception:
            continue
        n = sampler.NbPoints()
        if n < 2:
            continue
        base = len(points)
        points.extend(sampler.Value(k).Coord() for k in range(1, n + 1))
        segments.extend((base + k, base + k + 1) for k in range(n - 1))

    if not points:
        return np.zeros((0, 3)), np.zeros((0, 2), dtype=np.uint32)
    return np.array(points, dtype=np.float64), np.array(segments, dtype=np.uint32)


# ── Face info for a click ────────────────────────────────────────────────────

_KIND = {
    "PLANE": "Flat face", "CYLINDER": "Cylindrical face", "CONE": "Conical face",
    "SPHERE": "Spherical face", "TORUS": "Toroidal face", "NURBS_SURFACE": "Freeform face",
    "BSPLINE_SURFACE": "Freeform face", "BEZIER_SURFACE": "Freeform face",
}


def face_summary(face_id: int, graph, features=None, feature_ids=None, assembly=None,
                 units: str = "mm") -> dict | None:
    """A short, human description of one face and what it belongs to — what the app shows
    when someone clicks it. None if the face doesn't exist."""
    from .utils import fmt

    face = next((f for f in graph.faces if f.id == face_id), None) if graph else None
    if face is None:
        return None
    g = face.geometry or {}
    kind = g.get("type", "")
    out: dict = {"id": f"F{face_id}", "kind": _KIND.get(kind, "Face")}

    if kind == "CYLINDER" and g.get("radius"):
        out["detail"] = f"∅{fmt(2 * g['radius'])} {units}"
    elif kind == "CONE" and g.get("half_angle") is not None:
        out["detail"] = f"{fmt(2 * g['half_angle'])}° included"
    elif kind == "SPHERE" and g.get("radius"):
        out["detail"] = f"R{fmt(g['radius'])} {units}"
    elif kind == "TORUS" and g.get("minor_radius"):
        out["detail"] = f"R{fmt(g['minor_radius'])} {units}"
    elif face.area:
        out["detail"] = f"{fmt(face.area)} {units}²"

    for feat, fid in zip(features or [], feature_ids or []):
        if face_id in feat.face_ids:
            out["feature"] = fid
            out["feature_detail"] = _feature_detail(feat, units)
            out["feature_faces"] = sorted(set(feat.face_ids))
            break

    if assembly is not None:
        owner = assembly.owner_of_faces([face_id])
        if owner is not None:
            out["component"] = owner.name
    return out


def _feature_detail(feat, units: str) -> str:
    from .utils import fmt

    p, t = feat.parameters, feat.feature_type
    if p.get("thread"):
        hand = ", left-hand" if p.get("hand") == "left" else ""
        long = f", {fmt(p['thread_depth'])} {units} of thread" if p.get("thread_depth") else ""
        kind = "Thread" if t == "BOSS" else f"Pattern of {p['count']} threads" if t == "PATTERN" else "Tapped hole"
        return f"{kind} {p['thread']}{hand}{long}"
    if t in ("THROUGH_HOLE", "BLIND_HOLE"):
        kind = "Through hole" if t == "THROUGH_HOLE" else "Blind hole"
        depth = f", {fmt(p['depth'])} {units} deep" if p.get("depth") else ""
        std = f" ({feat.standard_match})" if getattr(feat, "standard_match", None) else ""
        return f"{kind} ∅{fmt(p['diameter'])} {units}{depth}{std}"
    if t == "COUNTERBORE":
        return f"Counterbore ∅{fmt(p['bore_diameter'])} / ∅{fmt(p['cbore_diameter'])} {units}"
    if t == "COUNTERSINK":
        return f"Countersink {fmt(p['cone_half_angle'] * 2)}°, ∅{fmt(p['bore_diameter'])} {units}"
    if t == "BOSS":
        return f"Boss ∅{fmt(p['diameter'])} {units}, {fmt(p['height'])} {units} high"
    if t == "FILLET":
        return f"Fillet R{fmt(p['radius'])} {units}"
    if t == "CHAMFER":
        return f"Chamfer {fmt(p['width'])} {units}" if p.get("width") else "Chamfer"
    if t == "POCKET":
        return f"Pocket, {fmt(p['depth'])} {units} deep" if p.get("depth") is not None else "Pocket"
    if t == "SLOT":
        return f"Slot {fmt(p['width'])} × {fmt(p['length'])} {units}"
    if t == "TEETH":
        size = f", module {fmt(p['module'])}" if p.get("module") else ""
        return f"{p['teeth']} {'teeth' if size else 'teeth or lobes'}{size}, ∅{fmt(p['tip_diameter'])} {units} at the tips"
    if t == "GROOVE":
        size = f"{fmt(p['depth'])} {units} deep" if "depth" in p else f"{fmt(p['width'])} {units} wide"
        return f"Groove, {size}, ∅{fmt(p['inner_diameter'])} {units} at its {'inside' if 'depth' in p else 'bottom'}"
    if t in ("RIB", "PAD"):
        size = (f"hexagon {fmt(p['across_flats'])} {units} across flats" if p.get("across_flats")
                else f"{fmt(p['width'])} × {fmt(p['length'])} {units}")
        return f"{'Rib' if t == 'RIB' else 'Raised pad'} {size}, {fmt(p['height'])} {units} high"
    if t == "PATTERN":
        return f"Pattern of {p['count']}"
    return t.replace("_", " ").capitalize()
