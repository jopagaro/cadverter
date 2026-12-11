"""Assemble the Hierarchical Spatial Document (HSD) from topology data.

Complexity budgeting
────────────────────
Parts with ≤ INLINE_TOPOLOGY_THRESHOLD faces get the full topology map inline
(current behaviour). Larger parts produce two documents:

  <stem>.hsd.txt         — SUMMARY: global props + features + spatial + views.
                           The topology map is replaced by a compact overview
                           (face-type histogram, connectivity stats). Self-
                           contained for ~90% of engineering questions.

  <stem>.full_topology.txt — complete face/edge dump, same format as the inline
                             topology map, referenced from the summary.

Both documents are written by render_document() when the part is large.
The caller receives the summary text; the full topology is written to disk
and its path reported in the summary header.
"""

from __future__ import annotations
import re
from pathlib import Path

from .topology import TopologyGraph, FaceInfo, EdgeInfo
from .features import HOLES, DetectedFeature, _guarded, assign_feature_ids
from . import spatial as measured
from .spatial import SpatialRelationship
from .ingest import GDTAnnotation
from .utils import fmt, fmt_pt, fmt_vec, file_sha256


HEADER_WIDTH = 70
INLINE_TOPOLOGY_THRESHOLD = 100   # faces — above this, split the document


def render_document(
    graph: TopologyGraph | None,
    source_path: str | Path,
    part_name: str | None = None,
    features: list[DetectedFeature] | None = None,
    spatial: list[SpatialRelationship] | None = None,
    rendered_views: list[Path] | None = None,
    validation_report: str | None = None,
    units: str = "mm",
    gdt_annotations: list[GDTAnnotation] | None = None,
    mesh_info: dict | None = None,
    metadata=None,
) -> str:
    """Render the HSD document (sections 1–5).

    For parts with > INLINE_TOPOLOGY_THRESHOLD faces, the topology map is
    written to a separate <stem>.full_topology.txt file and only a compact
    topology overview is inlined in the returned summary.
    """
    source_path = Path(source_path)
    part_name = part_name or source_path.stem
    sha = file_sha256(source_path)
    is_mesh = mesh_info is not None
    units, drawn_in = _units(units, is_mesh, metadata)
    large_part = (not is_mesh) and graph is not None and len(graph.faces) > INLINE_TOPOLOGY_THRESHOLD

    lines: list[str] = []

    # ── Header ────────────────────────────────────────────────────────────────
    precision_note = (
        "PRECISION: approximate — mesh format, no analytical geometry"
        if is_mesh else
        "PRECISION: all values exact from B-REP analytical definitions"
    )
    lines += [
        f"PART: {part_name}",
        f"SOURCE: {source_path.name} (SHA256: {sha})",
        f"UNITS: {units}{drawn_in}",
        precision_note,
    ]
    if is_mesh:
        fmt = mesh_info.get("format", "MESH")
        tri = mesh_info.get("triangle_count", 0)
        lines.append(
            f"FORMAT: {fmt} (mesh — {tri:,} triangles)\n"
            "NOTE: Topology map, feature detection, and spatial analysis are not\n"
            "available for mesh formats. Export as STEP from your CAD tool for\n"
            "full analysis with exact geometry and manufacturing features."
        )
    if large_part:
        topo_path = source_path.with_suffix(".full_topology.txt")
        lines.append(
            f"DOCUMENT MODE: SUMMARY ({len(graph.faces)} faces exceeds inline threshold "
            f"of {INLINE_TOPOLOGY_THRESHOLD}). "
            f"Full topology: {topo_path.name}"
        )
    if validation_report:
        lines.append("")
        lines.extend(validation_report.splitlines())
    lines.append("")
    # Full document lists every component; the Tier-0 summary caps the list.
    lines.extend(_whole(lambda: _render_components(metadata, limit=400)))

    # ── Section 1: Global Properties ─────────────────────────────────────────
    lines += _section_header("GLOBAL PROPERTIES")
    if is_mesh:
        lines += _global_properties_mesh(mesh_info, units)
    else:
        lines += _whole(_global_properties, graph, units)
    lines.append("")

    # ── Section 2: Topology Map (B-REP only) ──────────────────────────────────
    if not is_mesh and graph is not None:
        if large_part:
            lines += _section_header("TOPOLOGY OVERVIEW")
            lines += _whole(_topology_overview, graph)
            lines.append(
                f"\nFull per-face topology is in: {topo_path.name}\n"
                "Reference it when you need exact geometry for a specific face or edge."
            )
            lines.append("")
            full_topo = _render_full_topology(graph, part_name)
            topo_path.write_text(full_topo, encoding="utf-8")
        else:
            lines += _section_header("TOPOLOGY MAP")
            lines.append(
                "Every face is listed with its exact analytical surface definition.\n"
                "Every edge shows which two faces it connects, the curve geometry,\n"
                "and the dihedral angle (convex = outside corner, concave = inside corner).\n"
            )
            edge_by_id = {e.id: e for e in graph.edges}
            for face in graph.faces:
                lines += _guarded(_face_block, face, edge_by_id, graph) or [f"[F{face.id}]"]
                lines.append("")

    # ── Section 3: Identified Features ───────────────────────────────────────
    assembly = _assembly(metadata) if features else None
    if features is not None:
        lines += _section_header("IDENTIFIED FEATURES")
        lines += _whole(_features_section, features, assembly) if features else ["No manufacturing features detected."]
        lines.append("")

    # ── Section 4: Spatial Relationships ─────────────────────────────────────
    if spatial is not None:
        lines += _section_header("SPATIAL RELATIONSHIPS")
        rels = (_guarded(_of_designed, spatial, features or [], assembly) or []) + _clearances(graph, assembly)
        lines += _whole(_spatial_section, rels) if rels else ["No spatial relationships computed."]
        lines.append("")

    # ── Section 5: GD&T Annotations (AP242 only) ─────────────────────────────
    if gdt_annotations:
        lines += _section_header("GD&T ANNOTATIONS (AP242 PMI)")
        lines += _whole(_gdt_section, gdt_annotations, units)
        lines.append("")

    # ── Section 6: Rendered Views ─────────────────────────────────────────────
    if rendered_views is not None:
        lines += _section_header("RENDERED VIEWS")
        if rendered_views:
            lines += _views_section(rendered_views)
        else:
            lines.append("No rendered views available.")
        lines.append("")

    return _clean("\n".join(lines))


def _whole(section, *args) -> list[str]:
    """A section of the text, or a line in its place if this part is beyond it."""
    lines = _guarded(section, *args)
    return ["(This couldn't be worked out for this part.)"] if lines is None else lines


# ---------------------------------------------------------------------------
# Topology overview (large-part summary replacement for section 2)
# ---------------------------------------------------------------------------

def _topology_overview(graph: TopologyGraph) -> list[str]:
    from collections import Counter
    type_counts = Counter(f.geometry.get("type", "OTHER") for f in graph.faces)
    edge_type_counts = Counter(e.geometry.get("type", "OTHER") for e in graph.edges)

    # Connectivity stats
    edge_face_counts = [len(e.face_ids) for e in graph.edges]
    manifold = sum(1 for c in edge_face_counts if c == 2)
    boundary = sum(1 for c in edge_face_counts if c == 1)
    non_manifold = sum(1 for c in edge_face_counts if c > 2)

    lines = ["Face type distribution:"]
    for t, c in sorted(type_counts.items(), key=lambda x: -x[1]):
        lines.append(f"  {t:<20} {c:>4} faces")
    lines.append("")
    lines.append("Edge type distribution:")
    for t, c in sorted(edge_type_counts.items(), key=lambda x: -x[1]):
        lines.append(f"  {t:<20} {c:>4} edges")
    lines.append("")
    lines.append("Connectivity:")
    lines.append(f"  Manifold edges (2 faces):     {manifold}")
    lines.append(f"  Boundary edges (1 face):      {boundary}")
    lines.append(f"  Non-manifold edges (>2 faces):{non_manifold}")

    # List the analytically distinct cylinders (holes/bores) — highest LLM value
    cyls = [f for f in graph.faces if f.geometry.get("type") == "CYLINDER"]
    if cyls:
        lines.append("")
        lines.append(f"Cylindrical features ({len(cyls)} faces):")
        for f in sorted(cyls, key=lambda x: x.geometry["radius"]):
            g = f.geometry
            lines.append(
                f"  [F{f.id}]  R={fmt(g['radius'])}  axis={fmt_vec(g['axis_dir'])}"
                f"  origin=({fmt(g['axis_origin'][0])},{fmt(g['axis_origin'][1])},{fmt(g['axis_origin'][2])})"
            )

    return lines


def _render_full_topology(graph: TopologyGraph, part_name: str) -> str:
    """Render the complete face/edge topology map as a standalone document."""
    lines = [
        f"FULL TOPOLOGY: {part_name}",
        f"Faces: {len(graph.faces)}  Edges: {len(graph.edges)}  Vertices: {len(graph.vertices)}",
        "",
    ]
    lines += _section_header("TOPOLOGY MAP")
    lines.append(
        "Every face with its exact analytical surface definition.\n"
        "Every edge showing which two faces it connects, curve geometry,\n"
        "and dihedral angle (convex = outside corner, concave = inside corner).\n"
    )
    edge_by_id = {e.id: e for e in graph.edges}
    for face in graph.faces:
        lines += _guarded(_face_block, face, edge_by_id, graph) or [f"[F{face.id}]"]
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Section 1
# ---------------------------------------------------------------------------

def _global_properties_mesh(mesh_info: dict, units: str = "mm") -> list[str]:
    """Render global properties for a mesh-format file."""
    lines = [f"Format:        {mesh_info.get('format', 'MESH')} (triangulated mesh)"]
    lines.append(f"Triangles:     {mesh_info.get('triangle_count', 0):,}")

    if "bbox" in mesh_info:
        bb = mesh_info["bbox"]
        lines.append(
            f"Bounding box:  X[{fmt(bb['X'][0])}, {fmt(bb['X'][1])}]"
            f"  Y[{fmt(bb['Y'][0])}, {fmt(bb['Y'][1])}]"
            f"  Z[{fmt(bb['Z'][0])}, {fmt(bb['Z'][1])}]"
        )
    if "volume" in mesh_info:
        lines.append(f"Volume:        ~{mesh_info['volume']:,.3f} {units}³  (approximation from mesh)")
    if "surface_area" in mesh_info:
        lines.append(f"Surface area:  ~{mesh_info['surface_area']:,.3f} {units}²  (approximation from mesh)")

    if mesh_info.get("units_assumed"):
        lines.append(f"Units:         {units} assumed — this format does not record units")
    if mesh_info.get("coordinate_hint"):
        lines.append(f"               {mesh_info['coordinate_hint']}")

    lines += [
        "",
        "NOTE: Values marked ~ are approximations from the triangle mesh.",
        "Feature detection, exact hole diameters, and surface types are not",
        "available. Export as STEP from your CAD tool for full analysis.",
    ]
    return lines


def _global_properties(g: TopologyGraph, units: str = "mm") -> list[str]:
    bb = g.bounding_box
    lines = [
        f"Bounding box:  X[{fmt(bb['X'][0])}, {fmt(bb['X'][1])}]"
        f"  Y[{fmt(bb['Y'][0])}, {fmt(bb['Y'][1])}]"
        f"  Z[{fmt(bb['Z'][0])}, {fmt(bb['Z'][1])}]",
        f"Volume:        {g.volume:,.3f} {units}³",
        f"Surface area:  {g.surface_area:,.3f} {units}²",
        f"Center of mass: {fmt_pt(g.center_of_mass)}",
        f"Total faces:   {len(g.faces)}",
        f"Total edges:   {len(g.edges)}",
        f"Total vertices:{len(g.vertices)}",
        f"Unique bodies: {g.body_count}",
    ]
    return lines


# ---------------------------------------------------------------------------
# Section 2
# ---------------------------------------------------------------------------

def _face_block(face: FaceInfo, edge_by_id: dict, graph: TopologyGraph) -> list[str]:
    lines = []
    geom = face.geometry
    face_label = _face_label(face, geom)
    lines.append(f"[F{face.id}] {face_label}  (area={fmt(face.area)} mm²)")

    for eid in face.edge_ids:
        edge = edge_by_id.get(eid)
        if edge is None:
            continue
        lines.append(_edge_line(edge, face.id))

    return lines


def _face_label(face: FaceInfo, geom: dict) -> str:
    t = geom.get("type", "UNKNOWN")

    if t == "PLANE":
        n = geom["normal"]
        d = geom["d"]
        # Determine dominant axis for a readable label
        dominant = _dominant_axis(n)
        if dominant:
            return f"PLANE {dominant}={fmt(d / _axis_component(n, dominant))}"
        return (
            f"PLANE  normal={fmt_vec(n)}  offset={fmt(d)}"
        )

    elif t == "CYLINDER":
        ax = geom["axis_dir"]
        orig = geom["axis_origin"]
        r = geom["radius"]
        return (
            f"CYLINDER  axis={fmt_vec(ax)}"
            f"  center=({fmt(orig[0])},{fmt(orig[1])})"
            f"  R={fmt(r)}"
        )

    elif t == "CONE":
        apex = geom["apex"]
        ax = geom["axis_dir"]
        return (
            f"CONE  apex={fmt_pt(apex)}  axis={fmt_vec(ax)}"
            f"  half_angle={fmt(geom['half_angle'])}°"
        )

    elif t == "SPHERE":
        c = geom["center"]
        return f"SPHERE  center={fmt_pt(c)}  R={fmt(geom['radius'])}"

    elif t == "TORUS":
        c = geom["center"]
        return (
            f"TORUS  center={fmt_pt(c)}"
            f"  R_major={fmt(geom['major_radius'])}"
            f"  R_minor={fmt(geom['minor_radius'])}"
        )

    elif t == "NURBS_SURFACE":
        if "error" in geom:
            return f"NURBS_SURFACE  (extraction error: {geom['error']})"
        return (
            f"NURBS_SURFACE  degree=({geom['degree_u']},{geom['degree_v']})"
            f"  poles={geom['n_poles_u']}×{geom['n_poles_v']}"
            + ("  rational" if geom.get("is_rational") else "")
        )

    return f"{t}"


def _edge_line(edge: EdgeInfo, current_face_id: int) -> str:
    geom = edge.geometry
    # seam edge: same face on both sides (cylinder/torus seam)
    if len(edge.face_ids) == 2 and edge.face_ids[0] == edge.face_ids[1]:
        other_str = f"[F{edge.face_ids[0]}] (seam)"
    else:
        other_faces = [fid for fid in edge.face_ids if fid != current_face_id]
        other_str = ", ".join(f"[F{fid}]" for fid in other_faces) if other_faces else "boundary"

    angle_str = ""
    if edge.dihedral_angle is not None:
        angle_str = f" — {fmt(edge.dihedral_angle)}° {edge.convexity}"

    curve_desc = _curve_desc(geom)
    return f"  ├─ E{edge.id} ({curve_desc}) → {other_str}{angle_str}"


def _curve_desc(geom: dict) -> str:
    t = geom.get("type", "UNKNOWN")

    if t == "LINE":
        return f"line, L={fmt(geom['length'])}"

    elif t == "CIRCLE":
        c = geom["center"]
        r = geom["radius"]
        full = " full" if geom.get("is_full_circle") else ""
        return (
            f"circle{full}, R={fmt(r)}"
            f", center=({fmt(c[0])},{fmt(c[1])},{fmt(c[2])})"
        )

    elif t == "ELLIPSE":
        return (
            f"ellipse, R_maj={fmt(geom['major_radius'])}"
            f", R_min={fmt(geom['minor_radius'])}"
        )

    elif t == "NURBS_CURVE":
        if "error" in geom:
            return "nurbs_curve (error)"
        return f"nurbs_curve, deg={geom['degree']}, {len(geom['control_points'])} poles"

    return t.lower()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _section_header(title: str) -> list[str]:
    bar = "═" * HEADER_WIDTH
    return [bar, f"{'═══ ' + title + ' ═══':^{HEADER_WIDTH}}", bar, ""]


def _dominant_axis(normal: tuple) -> str | None:
    """If normal is essentially aligned to one axis, return 'x', 'y', or 'z'."""
    tol = 1e-6
    nx, ny, nz = (abs(v) for v in normal)
    if nx > 1 - tol and ny < tol and nz < tol:
        return "x"
    if ny > 1 - tol and nx < tol and nz < tol:
        return "y"
    if nz > 1 - tol and nx < tol and ny < tol:
        return "z"
    return None


def _axis_component(normal: tuple, axis: str) -> float:
    return {"x": normal[0], "y": normal[1], "z": normal[2]}[axis]


# ---------------------------------------------------------------------------
# Section 3: Identified Features
# ---------------------------------------------------------------------------

def _features_section(features: list[DetectedFeature], assembly=None) -> list[str]:
    pairs = list(zip(assign_feature_ids(features), features))
    if assembly is None:
        # Patterns appear last
        pairs.sort(key=lambda x: x[1].feature_type == "PATTERN")
        return [line for fid, feat in pairs for line in [*_block(fid, feat), ""]]
    lines = []
    designed, bought = _split_parts(assembly)
    owned = _by_owner(pairs, assembly)
    for instance, count in designed:
        if owned.get(instance.index):
            lines += [f"── {instance.name}" + (f" (one of {count} the same)" if count > 1 else "") + " ──", ""]
            for fid, feat in owned[instance.index]:
                lines += [*_block(fid, feat), ""]
    if bought:
        lines += ["Not listed, standard or small parts: " + ", ".join(f"{n}× {i.name}" for i, n in bought), ""]
    return lines


def _block(fid: str, feat: DetectedFeature) -> list[str]:
    return _guarded(_feature_block, fid, feat) or [f"FEATURE: {feat.feature_type.replace('_', ' ').title()} {fid}",
                                                   "  Faces: " + ", ".join(f"[F{f}]" for f in feat.face_ids)]


# How each parameter is called in the full document, in the order they are given there.
_PARAMETERS = (
    ("teeth", "Teeth", ""), ("tip_diameter", "Tip diameter", "mm"), ("root_diameter", "Root diameter", "mm"),
    ("pitch_diameter", "Pitch diameter", "mm"), ("thread", "Thread", ""), ("hand", "Hand", ""), ("diameter", "Diameter", "mm"), ("radius", "Radius", "mm"),
    ("bore_diameter", "Bore diameter", "mm"), ("cbore_diameter", "Cbore diameter", "mm"),
    ("cbore_depth", "Cbore depth", "mm"), ("sink_diameter", "Sink diameter", "mm"), ("sink_depth", "Sink depth", "mm"),
    ("major_diameter", "Major diameter", "mm"), ("minor_diameter", "Minor diameter", "mm"), ("lead", "Lead", "mm"),
    ("thread_depth", "Thread length", "mm"), ("inner_diameter", "Inner diameter", "mm"),
    ("outer_diameter", "Outer diameter", "mm"), ("width", "Width", "mm"), ("length", "Length", "mm"),
    ("across_flats", "Across flats", "mm"), ("height", "Height", "mm"), ("depth", "Depth", "mm"),
    ("face_width", "Face width", "mm"), ("mouth_chamfer", "Mouth chamfer", "mm"), ("mouth_radius", "Mouth radius", "mm"),
    ("axis", "Axis", "way"), ("axis_origin", "Axis point", "at"), ("center", "Center", "at"),
)


def _feature_block(fid: str, feat: DetectedFeature) -> list[str]:
    p = feat.parameters
    conf_str = f"  (confidence: {feat.confidence:.0%})" if feat.confidence < 1.0 else ""
    lines = [f"FEATURE: {feat.feature_type.replace('_', ' ').title()} {fid}{conf_str}",
             "  Faces: " + ", ".join(f"[F{f}]" for f in feat.face_ids)]
    if feat.edge_ids:
        lines.append("  Edges: " + ", ".join(f"E{e}" for e in feat.edge_ids))

    def add(label: str, text: str) -> None:
        lines.append(f"  {label + ':':<16} {text}")

    if feat.feature_type == "PATTERN":
        add("Count", f"{p['count']}× {p['child_type'].replace('_', ' ').title()} {p['size']}")
        add("Layout", p["layout"])
        add("Members", ", ".join(f"[F{f}]" for f in p.get("child_face_ids", [])))
        return lines
    for key, label, kind in _PARAMETERS:
        value = p.get(key)
        if value is None:
            continue
        if kind == "mm":
            text = f"{fmt(value)} mm"
            if key == "depth" and "through" in p:
                text += " (through)" if p["through"] else " (blind)"
        else:
            text = fmt_vec(value) if kind == "way" else fmt_pt(value) if kind == "at" else str(value)
        add(label, text)
    if p.get("cone_half_angle"):
        add("Included angle", f"{fmt(p['cone_half_angle'] * 2)}°")
    if p.get("steps"):
        add("From its mouth", ", then ".join(f"∅{fmt(d)} for {fmt(length)} mm" for d, length in p["steps"]))
    for key, label in (("entry_face_id", "Entry face"), ("exit_face_id", "Exit face"), ("bottom_face_id", "Bottom face"),
                       ("floor_face_id", "Floor face"), ("top_face_id", "Top face")):
        if p.get(key) is not None:
            add(label, f"[F{p[key]}]")
    for key, label in (("wall_face_ids", "Wall faces"), ("adjacent_face_ids", "Between")):
        if p.get(key):
            add(label, ", ".join(f"[F{f}]" for f in p[key]))
    if feat.standard_match:
        add("Standard", feat.standard_match)
    if feat.notes:
        lines.append(f"  Note: {feat.notes}")
    return lines


# ---------------------------------------------------------------------------
# Section 4: Spatial Relationships
# ---------------------------------------------------------------------------

def _spatial_section(rels: list[SpatialRelationship]) -> list[str]:
    lines = []
    # Group by description type
    groups: dict[str, list[SpatialRelationship]] = {}
    for r in rels:
        groups.setdefault(r.description, []).append(r)

    for desc, group in groups.items():
        lines.append(f"{desc}:")
        for r in group:
            note = f"  [{r.notes}]" if r.notes else ""
            value = fmt(r.value) if r.unit else f"{r.value:g}"
            lines.append(f"  {r.from_ref} → {r.to_ref}:  {value}{r.unit if r.unit == '°' else ' ' + r.unit if r.unit else ''}{note}")
        lines.append("")

    return lines


# ---------------------------------------------------------------------------
# Section 5: GD&T Annotations
# ---------------------------------------------------------------------------

def _gdt_section(annotations: list[GDTAnnotation], units: str) -> list[str]:
    """Render AP242 GD&T annotations as a compact block."""
    lines = [
        f"Extracted from AP242 PMI data ({len(annotations)} annotations).",
        f"All tolerance values in {units}.",
        "",
    ]
    dim = [a for a in annotations if a.annotation_type == "DIMENSIONAL"]
    geo = [a for a in annotations if a.annotation_type == "GEOMETRIC"]

    if dim:
        lines.append("Dimensional tolerances:")
        for a in dim:
            face_note = (
                f" → STEP faces {a.face_step_ids}" if a.face_step_ids else ""
            )
            lines.append(f"  {a.symbol}{face_note}")
        lines.append("")

    if geo:
        lines.append("Geometric tolerances:")
        for a in geo:
            face_note = (
                f" → STEP faces {a.face_step_ids}" if a.face_step_ids else ""
            )
            datum_note = (
                f"  datums: {', '.join(a.datum_refs)}" if a.datum_refs else ""
            )
            lines.append(f"  {a.symbol:<30}{datum_note}{face_note}")

    return lines


# ---------------------------------------------------------------------------
# Section 6: Rendered Views
# ---------------------------------------------------------------------------

def _views_section(paths: list[Path]) -> list[str]:
    lines = ["The following PNG files have been written alongside this document:"]
    for p in paths:
        lines.append(f"  {p.name}")
    return lines


# ---------------------------------------------------------------------------
# NURBS detail block (appended to NURBS faces for full lossless dump)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Tier 0 — compact executive summary (always in LLM system prompt, <15KB)
# ---------------------------------------------------------------------------

def _render_components(metadata, *, limit: int) -> list[str]:
    """Assembly components as named in the CAD file.

    For an assembly this is the strongest signal about *what the thing is*: catalog parts
    arrive as real order codes (``Belt S5M-300``, ``DIN 625 T1 - 6205``, ``ISO 4762 - M8 x 20``)
    which describe function in a way raw geometry cannot. Catalog parts are listed first
    because they carry the most meaning per line, and the list is capped to protect the
    prompt budget on large assemblies.
    """
    if metadata is None:
        return []
    components = list(getattr(metadata, "components", None) or [])
    project = (getattr(metadata, "project", "") or "").strip()
    system = (getattr(metadata, "originating_system", "") or "").strip()
    if not components and not project and not system:
        return []

    out: list[str] = []
    if project:
        out.append(f"DESIGN: {project}")
    if system:
        out.append(f"AUTHORED IN: {system}")

    assembly = getattr(metadata, "assembly", None)
    if assembly and assembly.instance_count == 1:
        # A file of one part has a product tree too; calling that an assembly only confuses.
        out.append(f"PART NAME: {assembly.instances[0].name}")
        out.append("")
        return out
    if assembly:
        # A real product tree beats a flat name list: quantities and per-part volume turn
        # "what do the screws weigh" into arithmetic instead of a guess.
        bom = assembly.bill_of_materials()
        shown = bom[:limit]
        hidden = len(bom) - len(shown)
        head = (f"ASSEMBLY — {assembly.instance_count} parts of {assembly.part_count} types"
                f"  |  use get_component(name) for one part's faces and features")
        out.append(head)
        out.append(f"  {'qty':>4}  {'part':44} {'volume each':>14}")
        for row in shown:
            vol = f"{row['volume_each']:,.1f} mm³" if row["volume_each"] else "—"
            out.append(f"  {row['quantity']:>4}  {row['name'][:44]:44} {vol:>14}")
        if hidden > 0:
            out.append(f"  … and {hidden} more part types")
        out.append("NOTE: volumes are of the modelled solid. Fastener threads are usually")
        out.append("      not modelled, so a mass from these runs slightly high.")
        out.append("")
        return out

    if components:
        # A component naming a recognised standard or a vendor order code says more than
        # an internal drawing number, so surface those first.
        standard = re.compile(
            r"\b(ISO|DIN|ANSI|JIS|GB|BS|EN|SKF|NSK|THK|MISUMI|SMC|FESTO|BOSCH)\b|"
            r"\b(bearing|belt|pulley|screw|bolt|nut|washer|ring|shaft|bushing|"
            r"cylinder|motor|gear|spring|seal|coupling|sensor|valve)\b",
            re.IGNORECASE,
        )
        catalog = [c for c in components if standard.search(c)]
        rest = [c for c in components if not standard.search(c)]
        ordered = catalog + rest

        shown = ordered[:limit]
        hidden = len(ordered) - len(shown)
        head = f"COMPONENTS — {len(components)} named in the file"
        if hidden > 0:
            head += f" (showing {len(shown)})"
        out.append(head)
        for c in shown:
            out.append(f"  {c}")
        if hidden > 0:
            out.append(f"  … and {hidden} more")
    out.append("")
    return out


def render_tier0(
    graph,
    source_path,
    feature_ids: list[str] | None = None,
    features: list | None = None,
    spatial: list | None = None,
    units: str = "mm",
    gdt_annotations: list | None = None,
    mesh_info: dict | None = None,
    validation_report: str | None = None,
    metadata=None,
) -> str:
    """Compact executive summary for the LLM system prompt.

    Target size: under 5 KB for simple parts, under 15 KB for complex assemblies.
    This is the *only* thing placed in the system prompt by default.
    The LLM drills into full geometry via tool calls when needed.
    """
    from collections import Counter
    source_path = Path(source_path)
    is_mesh = mesh_info is not None
    units, drawn_in = _units(units, is_mesh, metadata)
    lines: list[str] = []

    # ── Header ────────────────────────────────────────────────────────────────
    lines.append(f"PART: {source_path.stem}")
    lines.append(f"FILE: {source_path.name}  |  UNITS: {units}{drawn_in}")
    if is_mesh:
        lines.append(f"FORMAT: {mesh_info.get('format', 'MESH')} "
                     "(triangulated mesh — no exact analytical geometry)")
    else:
        lines.append("PRECISION: exact B-REP analytical geometry")
    lines.append("")
    lines.extend(_whole(lambda: _render_components(metadata, limit=40)))

    # ── Global properties ─────────────────────────────────────────────────────
    lines.append("[GLOBAL PROPERTIES]")
    if is_mesh:
        tri = mesh_info.get("triangle_count", 0)
        lines.append(f"Triangles: {tri:,}")
        if "bbox" in mesh_info:
            bb = mesh_info["bbox"]
            lines.append(
                f"Bbox: X[{fmt(bb['X'][0])},{fmt(bb['X'][1])}]"
                f"  Y[{fmt(bb['Y'][0])},{fmt(bb['Y'][1])}]"
                f"  Z[{fmt(bb['Z'][0])},{fmt(bb['Z'][1])}]"
            )
        if "volume" in mesh_info:
            lines.append(f"Volume: ~{mesh_info['volume']:,.1f} {units}³")
        if "surface_area" in mesh_info:
            lines.append(f"Area:   ~{mesh_info['surface_area']:,.1f} {units}²")
    elif graph is not None:
        bb = graph.bounding_box
        lines.append(
            f"Bodies: {graph.body_count}  |  Faces: {len(graph.faces)}"
            f"  |  Edges: {len(graph.edges)}"
        )
        lines.append(
            f"Bbox: X[{fmt(bb['X'][0])},{fmt(bb['X'][1])}]"
            f"  Y[{fmt(bb['Y'][0])},{fmt(bb['Y'][1])}]"
            f"  Z[{fmt(bb['Z'][0])},{fmt(bb['Z'][1])}]"
            f"  |  Size: {' × '.join(fmt(bb[k][1] - bb[k][0]) for k in 'XYZ')} {units}"
        )
        lines.append(
            f"Volume: {graph.volume:,.1f} {units}³  |  "
            f"Area: {graph.surface_area:,.1f} {units}²"
        )
        lines.append(f"CoM: {fmt_pt(graph.center_of_mass)}")
        # Face type census — counts only, no face-by-face detail
        type_counts = Counter(f.geometry.get("type", "OTHER") for f in graph.faces)
        census = "  ".join(
            f"{c}×{t.lower()}"
            for t, c in sorted(type_counts.items(), key=lambda x: -x[1])
        )
        lines.append(f"Face types: {census}")
    lines.append("")

    # ── Features and what can be measured between them ─────────────────────────
    assembly = _assembly(metadata) if features else None
    if features:
        fids = feature_ids if feature_ids else assign_feature_ids(features)
        lines += [*_whole(_tier0_features, list(zip(fids, features)), assembly, units), ""]
    if not is_mesh and graph is not None:
        measures = _guarded(_measures, _of_designed(spatial or [], features or [], assembly), features or [], units,
                            3 if assembly else 6) or []
        measures += _guarded(_clearance_lines, _clearances(graph, assembly), units) or []
        if measures:
            lines += ["[SPATIAL RELATIONSHIPS]", *measures, ""]

    # ── GD&T ─────────────────────────────────────────────────────────────────
    if gdt_annotations:
        lines.append(f"[GD&T — {len(gdt_annotations)} annotations, AP242 PMI]")
        for a in gdt_annotations:
            lines.append(f"  {a.symbol}")
        lines.append("")

    # ── Validation summary (one line only) ───────────────────────────────────
    if validation_report:
        first = validation_report.strip().splitlines()[0]
        if first:
            lines.append(f"[VALIDATION] {first}")
            lines.append("")

    # ── Tools notice (B-REP only) ────────────────────────────────────────────
    if not is_mesh and graph is not None:
        lines.append("[TOOLS AVAILABLE — call to drill into full geometry]")
        lines.append("  get_feature(feature_id)   — full faces/edges for one feature")
        lines.append("  get_face(face_id)          — exact surface geometry for F##")
        lines.append("  get_edge(edge_id)          — curve geometry for E##")
        lines.append("  measure_distance(a, b)     — exact min distance between entities")
        lines.append("  get_neighbors(face_id)     — faces adjacent to F##")
        lines.append("  search_faces(...)          — find faces by type/radius/area")

    return _clean("\n".join(lines))


def _units(units: str, is_mesh: bool, metadata=None) -> tuple[str, str]:
    """(the unit the numbers are in, a note). A CAD file is converted to millimetres as it is read,
    whatever it was drawn in; a mesh's numbers are its own."""
    if is_mesh:
        return units, ""
    drawn_in = units if units != "mm" else getattr(metadata, "file_units", "mm")
    name = {"in": "inches", "inch": "inches", "ft": "feet", "foot": "feet", "m": "metres", "cm": "centimetres"}.get(drawn_in, drawn_in)
    return "mm", "" if drawn_in == "mm" else f" (the file was drawn in {name}; everything here is in mm)"


def _clean(text: str) -> str:
    """Without the minus signs that rounding leaves on zeros."""
    return re.sub(r"(?<![\w.])-(0\.0+)(?!\d)", r"\1", text)


# ── The features, a line each ──────────────────────────────────────────────

_ORDER = ["THROUGH_HOLE", "BLIND_HOLE", "COUNTERBORE", "COUNTERSINK", "SLOT", "POCKET", "BOSS", "TEETH", "GROOVE", "RIB", "PAD",
          "PATTERN", "CHAMFER", "FILLET"]
_INLINE_MAX = 12          # more than this many features of a type are told together, the same ones in one line
_SIZES_MAX = 8            # … and no more than this many lines of them


def _tier0_features(pairs: list[tuple], assembly, units: str) -> list[str]:
    if assembly:
        return _assembly_features(pairs, assembly, units)
    return [f"[FEATURES — {len(pairs)} total | use get_feature(id) for full geometry]", *_feature_lines(pairs, units)]


def _say(feat, units: str) -> tuple[str, str, str]:
    """(what a feature is, its size, what its size is standard for)."""
    return _guarded(_describe, feat, units) or (feat.feature_type.replace("_", " "), "", "")


def _describe(feat, units: str) -> tuple[str, str, str]:
    p, t = feat.parameters, feat.feature_type

    def mm(key: str) -> str:
        return f"{fmt(p[key])}{units}"
    name, size, tag = t.replace("_", " "), "", feat.standard_match or ""
    thread = p.get("thread")
    if thread and t != "PATTERN":
        size = thread + ("" if "x" in thread or "-" in thread else f" (pitch {fmt(p['lead'])}{units})")
        size += "  left-hand" if p["hand"] == "left" else ""
        tag = ""
    if t in HOLES:
        ending = "through" if p["through"] else "closed at both ends" if p.get("enclosed") else "blind"
        d = "diameter" if t in ("THROUGH_HOLE", "BLIND_HOLE") else "bore_diameter"
        bits = [size] if thread else []
        bits.append(f"{'d' if d == 'diameter' else 'bore_d'}={mm(d)}")
        if t == "COUNTERBORE":
            bits += [f"cbore_d={mm('cbore_diameter')}", f"cbore_depth={mm('cbore_depth')}"]
        elif t == "COUNTERSINK":
            bits += [f"sink_d={mm('sink_diameter')}", f"angle={fmt(p['cone_half_angle'] * 2)}°"]
        elif thread:
            name = "TAPPED HOLE"
        if thread and p["thread_depth"] < p["depth"] - 1e-3:
            bits.append(f"thread_length={mm('thread_depth')}")
        bits.append(f"depth={mm('depth')}" + (f" {ending}" if thread or t not in ("THROUGH_HOLE", "BLIND_HOLE")
                                              or p.get("enclosed") else ""))
        if p.get("steps"):
            tapers = sum(b for _, b in p["steps"]) < p["depth"] - 0.01
            bits.append("as " + " then ".join(f"∅{fmt(a)}×{fmt(b)}" for a, b in p["steps"]) + (" and tapers between" if tapers else ""))
        if p.get("mouth_chamfer"):
            bits.append(f"chamfered {mm('mouth_chamfer')} at its mouth")
        if p.get("open_side"):
            bits.append("open along one side")
        size = "  ".join(bits)
    elif t == "BOSS":
        if thread:
            name, size = "THREAD", f"{size}  external  length={mm('thread_depth')}"
        else:
            size = f"d={mm('diameter')}  h={mm('height')}"
    elif t == "FILLET":
        size = f"r={mm('radius')}" + {True: "  outside edge", False: "  inside corner"}.get(p.get("convex"), "  round edge")
    elif t == "CHAMFER":
        a, b = p["legs"]
        size = f"{fmt(a)}{units} × 45°" if b - a < 1e-3 else f"{fmt(a)} × {fmt(b)}{units}"
    elif t == "POCKET":
        size = f"hexagon {mm('across_flats')} across flats" if p.get("across_flats") else \
            f"{fmt(p['length'])} × {mm('width')}" if p.get("length") else ""
        if p.get("depth") is not None:
            size += f"  depth={mm('depth')}" + (" through" if p.get("through") else "")
        if p.get("through"):
            name = "CUT-OUT"
    elif t == "SLOT" and p.get("open_ends") and p["length"] < p["width"]:
        name, size = "NOTCH", f"w={mm('width')}  depth={mm('depth')}  across {mm('length')}"
    elif t == "SLOT":
        size = f"w={mm('width')}  l={mm('length')}  depth={mm('depth')}" + (" through" if p["through"] else "") \
            + ("  open at the end" if p.get("open_ends") else "")
    elif t == "GROOVE":
        size = (f"in a face, ∅{fmt(p['inner_diameter'])} to ∅{mm('outer_diameter')}  depth={mm('depth')}" if "depth" in p
                else f"round a shaft, w={mm('width')}  ∅{mm('inner_diameter')} at the bottom")
    elif t == "TEETH":
        name = "TEETH" if "module" in p else "LOBES/TEETH"
        size = (f"{p['teeth']} round the {'inside' if p['internal'] else 'outside'}  ∅{mm('tip_diameter')} at the tips"
                f"  ∅{mm('root_diameter')} at the roots  w={mm('width')}")
        tag += f", pitch ∅{mm('pitch_diameter')}" if "pitch_diameter" in p else ""
    elif t in ("RIB", "PAD"):
        name = "RIB" if t == "RIB" else "RAISED PAD"
        size = (f"hexagon {mm('across_flats')} across flats" if p.get("across_flats") else
                f"{fmt(p['width'])} × {mm('length')}") + f"  h={mm('height')}"
    elif t == "PATTERN":
        child = p["child_type"].replace("_", " ").lower()
        if thread and p["child_type"] != "BOSS":
            child = child.replace("through hole", "tapped hole").replace("blind hole", "tapped hole")
        size = f"{p['count']}× {child} {p['size']}: {p['layout']}"
    return name, size, f"  [{tag}]" if tag else ""


def _place(feat) -> str:
    p = feat.parameters
    at = p.get("axis_origin") or p.get("center")
    if not at or feat.feature_type in ("FILLET", "CHAMFER", "PATTERN"):
        return ""
    floor = f"  floor=F{p['floor_face_id']}" if p.get("floor_face_id") else ""
    return f"  axis={fmt_vec(p['axis'])}  at {fmt_pt(at)}{floor}"


def _id_list(ids: list[str], most: int = 5) -> str:
    """Feature ids, runs of them shortened: hole_1–hole_4, hole_9."""
    runs: list[list[str]] = []
    for fid in ids:
        slug, _, n = fid.rpartition("_")
        if runs and n.isdigit() and runs[-1][-1] == f"{slug}_{int(n) - 1}":
            runs[-1].append(fid)
        else:
            runs.append([fid])
    words = [r[0] if len(r) == 1 else f"{r[0]}–{r[-1]}" for r in runs]
    return ", ".join(words[:most]) + (" …" if len(words) > most else "")


def _feature_lines(pairs: list[tuple], units: str, inline: int = _INLINE_MAX, most: int = _SIZES_MAX) -> list[str]:
    """A line for each feature, or for all those of one size when there are many of a type."""
    by_type: dict[str, list] = {}
    for fid, feat in pairs:
        by_type.setdefault(feat.feature_type, []).append((fid, feat))
    first_face = {f.face_ids[0]: fid for fid, f in pairs if f.feature_type != "PATTERN" and f.face_ids}
    together = {t for t, group in by_type.items() if len(group) > inline or t in ("FILLET", "CHAMFER")} - {"PATTERN"}
    lines: list[str] = []
    for ftype in sorted(by_type, key=lambda t: _ORDER.index(t) if t in _ORDER else len(_ORDER)):
        group = by_type[ftype]
        if ftype == "PATTERN":
            for fid, feat in group:
                if feat.parameters.get("child_type") not in together:
                    members = [first_face[f] for f in feat.parameters.get("child_face_ids", ()) if f in first_face]
                    name, size, _ = _say(feat, units)
                    lines.append(f"  {fid}: {name:<13} {size}  [{_id_list(members)}]")
            continue
        if ftype not in together:
            for fid, feat in group:
                name, size, tag = _say(feat, units)
                lines.append(f"  {fid}: {name:<13} {size}{_place(feat)}{tag}")
            continue
        # Those in a pattern by their layout, the rest by their size.
        kinds: list[tuple[str, list]] = []
        left = dict(group)
        for _, pattern in by_type.get("PATTERN", ()):
            members = [first_face.get(f) for f in pattern.parameters.get("child_face_ids", ())]
            if pattern.parameters.get("child_type") == ftype and members and all(m in left for m in members):
                kinds.append((pattern.parameters.get("layout", ""), [(m, left.pop(m)) for m in members]))
        same: dict[tuple, list] = {}
        for fid, feat in left.items():
            same.setdefault(_say(feat, units), []).append((fid, feat))
        kinds += [("", members) for members in same.values()]
        kinds.sort(key=lambda k: -len(k[1]))
        shown = most if ftype != "FILLET" or most > 4 else 2          # the least telling of them
        for layout, members in kinds[:shown]:
            fid, feat = members[0]
            name, size, tag = _say(feat, units)
            place = _place(feat)
            if len(members) == 1:
                lines.append(f"  {fid}: {name:<13} {size}{place}{tag}")
            else:
                lines.append(f"  {len(members)}× {name}  {size}{place.replace('  at ', '  first at ')}"
                             + (f"  {layout}" if layout else "") + f"  [{_id_list([m for m, _ in members])}]{tag}")
        rest = [m for _, members in kinds[shown:] for m in members]
        if rest:
            lines.append(f"  … and {len(rest)} more of other sizes  [{_id_list([m for m, _ in rest])}]")
    return lines


# ── Assemblies: the parts that someone designed ────────────────────────────

# Screws and the like by the names CADVERT and CAD libraries give them: a kind, then a size
# ("Socket head screw M5x12", "Ball bearing 608"), or a standard's number ("ISO 4762 - M5 x 16").
_CATALOGUE = re.compile(
    r"^(?:(?:(?:socket|button|cheese|pan|flat|hex|hexagon|dome|countersunk|set|cap|machine|grub|nyloc|lock|wing|spring|plain|"
    r"flanged?|shoulder|threaded|heat-set|head)[ -])*(?:screw|bolt|nut|washer|rod|insert|stud)s?\s+(?:M|#|UNC|UNF|\d+/\d+)\s?\d*"
    r"|(?:dowel pin|circlip|retaining ring|(?:ball |needle |roller |thrust )?bearing|stepper motor|o-ring)s?\s+.*\d"
    r"|(?:ISO|DIN|ANSI|ASME|JIS|EN|BS|GB|UNI|SKF|NSK|FAG|INA)[ /-]*(?:EN |ISO |B)*[ ]?\d{2,})", re.IGNORECASE)
_PARTS_MAX = 14           # designed parts whose features are listed, and lines for each
_PART_LINES = 9


def _assembly(metadata):
    """The product tree, when there is more than one part in it."""
    assembly = getattr(metadata, "assembly", None)
    return assembly if assembly and assembly.instance_count > 1 else None


def _split_parts(assembly) -> tuple[list[tuple], list[tuple]]:
    """(the parts someone designed, standard parts and small ones used many times), each as
    (its first instance, how many there are)."""
    kinds: dict[str, list] = {}
    for instance in assembly.instances:
        kinds.setdefault(instance.name, []).append(instance)
    total = sum((i.volume or 0.0) for i in assembly.instances) or 1.0
    designed, bought = [], []
    for name, instances in kinds.items():
        small = len(instances) >= 6 and (instances[0].volume or 0.0) < 0.01 * total
        (bought if small or _CATALOGUE.match(name) else designed).append((instances[0], len(instances)))
    # An assembly of nothing but standard parts is about those.
    return (designed, bought) if designed else (bought, [])


def _by_owner(pairs: list[tuple], assembly) -> dict[int, list[tuple]]:
    owned: dict[int, list[tuple]] = {}
    for fid, feat in pairs:
        owner = assembly.owner_of_face(feat.face_ids[0]) if feat.face_ids else None
        if owner is not None:
            owned.setdefault(owner.index, []).append((fid, feat))
    return owned


def _assembly_features(pairs: list[tuple], assembly, units: str) -> list[str]:
    designed, bought = _split_parts(assembly)
    lines = [f"[FEATURES — {len(pairs)} total, listed here for the {len(designed)} designed part{'s' if len(designed) > 1 else ''}"
             " | use get_feature(id) for full geometry, get_component(name) for one part]"]
    owned = _by_owner(pairs, assembly)
    shown = [(i, n) for i, n in designed if owned.get(i.index)]
    for instance, count in shown[:_PARTS_MAX]:
        lines.append(f" {instance.name}" + (f" (one of {count} the same)" if count > 1 else "") + ":")
        own = _feature_lines(owned[instance.index], units, inline=1, most=4)
        lines += own[:_PART_LINES]
        if len(own) > _PART_LINES:
            lines.append(f"  … and {len(own) - _PART_LINES} more lines of smaller features")
    if len(shown) > _PARTS_MAX:
        lines.append(f" … and {len(shown) - _PARTS_MAX} more parts: " + ", ".join(i.name for i, _ in shown[_PARTS_MAX:][:20]))
    if bought:
        lines.append(" Standard and small parts, features not listed: " + ", ".join(f"{n}× {i.name}" for i, n in bought[:30])
                     + (" …" if len(bought) > 30 else ""))
    return lines


def _of_designed(rels: list, features: list, assembly) -> list:
    """Only what was measured on the parts listed, when there are several."""
    if assembly is None:
        return rels
    listed = {i.index for i, _ in _split_parts(assembly)[0]}
    own = _by_owner(list(zip(assign_feature_ids(features), features)), assembly)
    ids = {fid for index in listed for fid, _ in own.get(index, ())}
    return [r for r in rels if r.from_ref in ids]


def _clearances(graph, assembly) -> list:
    """The room between designed parts, and round the bearings and pins they carry."""
    if assembly is None or graph is None:
        return []
    designed, _ = _split_parts(assembly)
    names = {i.name for i, _ in designed}
    parts = [i for i in assembly.instances if i.name in names or re.match(r"(?i)(dowel|ball bearing|bearing)\b", i.name)]
    if not 1 < len(parts) <= 60:
        return []
    return _guarded(measured.part_clearances, graph, assembly, parts) or []


def _clearance_lines(rels: list, units: str, most: int = 8) -> list[str]:
    """The neighbours that are made to a fit or a gap, tightest first, then those that just touch."""
    room: dict[tuple, str] = {}
    same: dict[str, None] = {}
    touching: dict[str, None] = {}
    for r in rels:
        one, two = sorted(name if len(name) < 33 else name.split(" (")[0][:32] for name in (r.from_ref, r.to_ref))
        flat = r.notes.startswith("flat")
        if r.value == 0:
            (touching if flat else same)[f"{one}–{two}" + ("" if flat else f" ({r.notes.split(' ')[0]})")] = None
        else:
            # Equal pairs are said once, with the place of the first.
            where = "".join(r.notes.partition(", around ")[1:])
            room.setdefault((one, two, "between flat faces" if flat else r.notes, r.value), where)
    lines = [f"  {a} and {b if b != a else 'the next one'}: " + (f"overlap by {fmt(-v)}{units}" if v < 0 else f"{fmt(v)}{units} of room") + f" ({note}{where})"
             for (a, b, note, v), where in sorted(room.items(), key=lambda x: x[0][3])]
    if len(lines) > most:
        lines[most:] = [f"  … and {len(lines) - most} more pairs of parts with more room"]
    for words, pairs in (("Exactly the same size, shaft and hole", list(same)), ("Flat against each other", list(touching))):
        if pairs:
            lines.append(f"  {words}: " + ", ".join(pairs[:8]) + (f" and {len(pairs) - 8} more" if len(pairs) > 8 else ""))
    return lines


# ── What can be measured between the features ──────────────────────────────

def _measures(rels: list, features: list, units: str, most: int) -> list[str]:
    """The distances someone checking the part would ask about, tightest first, in a line each."""
    kinds: dict[str, list] = {}
    for r in rels:
        kinds.setdefault(r.description, []).append(r)
    ids = assign_feature_ids(features)
    first_face = {f.face_ids[0]: fid for fid, f in zip(ids, features) if f.feature_type != "PATTERN" and f.face_ids}
    patterns = {fid: [first_face.get(i) for i in f.parameters.get("child_face_ids", ())]
                for fid, f in zip(ids, features) if f.feature_type == "PATTERN"}

    kind_of = {fid: "holes" if f.parameters.get("child_type") in HOLES else f.parameters.get("child_type", "").lower() + "s"
               for fid, f in zip(ids, features) if f.feature_type == "PATTERN"}

    def called(members: list[str]) -> str:
        """A whole pattern by its own name."""
        for fid, own in patterns.items():
            if len(own) == len(members) and set(own) == set(members):
                return f"{fid} ({len(own)} {kind_of[fid]})"
        return _id_list(members, 3)

    member_of = {m: fid for fid, own in patterns.items() for m in own}

    across = {fid: f.parameters.get("diameter") or f.parameters.get("cbore_diameter") or f.parameters.get("bore_diameter") or 0.0
              for fid, f in zip(ids, features)}

    # Round each hole: the sides of the part, and what is left underneath.
    sides: dict[str, list] = {}
    for r in kinds.get(measured.HOLE_TO_SIDE, ()):
        sides.setdefault(r.from_ref, []).append(r)
    # A floor many times as thick as the hole is wide is no concern.
    under = {r.from_ref: r.value for r in kinds.get(measured.UNDER, ()) if r.value <= 5 * (across.get(r.from_ref) or 1e9)}
    alike: dict[tuple, list[str]] = {}
    for fid in [*sides, *(f for f in under if f not in sides)]:
        own = sides.get(fid, [])
        alike.setdefault((*sorted(r.value for r in own), min((float(r.notes.split()[0]) for r in own), default=None),
                          under.get(fid)), []).append(fid)
    around, told = [], set()
    for (*centers, left, below), members in sorted(alike.items(), key=lambda x: min(v for v in x[0][-2:] if v is not None)):
        # Of a big pattern, those nearest the sides are enough.
        big = {member_of[m] for m in members if len(patterns.get(member_of.get(m), ())) > 4}
        if big and big <= told and len({member_of.get(m) for m in members}) == len(big):
            continue
        told |= big
        bits = []
        if centers:
            bits.append(f"center {' and '.join(fmt(c) for c in centers)}{units} from the nearest side{'s' if len(centers) > 1 else ''}"
                        f", {fmt(left)}{units} of material")
        if below is not None:
            bits.append(f"{fmt(below)}{units} of material underneath")
        around.append((min(x for x in (left, below) if x is not None), f"  {called(members)}: " + "; ".join(bits)))
    around.sort(key=lambda x: x[0])
    lines = [text for _, text in around[:most]]

    # Between neighbours.
    spacing = {(r.from_ref, r.to_ref): r.value for r in kinds.get(measured.HOLE_SPACING, ())}
    between: dict[tuple, list[tuple]] = {}
    for r in kinds.get(measured.HOLE_WALL, ()):
        shared = member_of.get(r.from_ref) if member_of.get(r.from_ref) == member_of.get(r.to_ref) else None
        between.setdefault((r.value, spacing.get((r.from_ref, r.to_ref)), shared), []).append((r.from_ref, r.to_ref))
    nearest = sorted(between.items(), key=lambda x: x[0][0])
    # Far apart, nobody asks; but the nearest two of a part are worth a line in any case.
    nearest = [x for k, x in enumerate(nearest) if x[0][0] < 3 * max(across.get(i, 0.0) for i in x[1][0]) or k == 0 and most > 3]
    for (wall, apart, shared), pairs in nearest[:max(2, most // 2)]:
        one = set(pairs[0]).intersection(*pairs[1:]) if len(pairs) > 1 else ()
        if shared:
            who = f"Neighbours in {shared}"
        elif one:                                      # several holes round the same one
            middle = min(one)
            who = f"{called([a if b == middle else b for a, b in pairs])} to {middle}"
        else:
            who = ", ".join(f"{a} to {b}" for a, b in pairs[:3]) + (" …" if len(pairs) > 3 else "")
        lines.append(f"  {who}: {fmt(apart)}{units} center to center, {fmt(wall)}{units} of material between them")
    meet: dict[str, list[str]] = {}
    for r in kinds.get(measured.HOLES_MEET, ()):
        meet.setdefault(r.to_ref, []).append(r.from_ref)
    for into, those in list(meet.items())[:3]:
        lines.append(f"  {_id_list(those)} and {into} run into each other")

    if thin := kinds.get(measured.THINNEST):
        lines.append(f"  Thinnest wall between flat faces: {fmt(thin[0].value)}{units} ({thin[0].from_ref} to {thin[0].to_ref})")
    if mirror := kinds.get(measured.SYMMETRY):
        lines.append("  Symmetric about: " + ", ".join(r.from_ref for r in mirror))
    if draft := kinds.get(measured.DRAFT):
        upright = sum(abs(r.value) < 0.01 for r in draft)
        leaning = sorted(abs(r.value) for r in draft if abs(r.value) >= 0.01)
        rest = f", {len(leaning)} at {fmt(leaning[0])}°" + (f" to {fmt(leaning[-1])}°" if leaning[-1] > leaning[0] else "") if leaning else ""
        lines.append(f"  Draft: of {len(draft)} flat side faces, {upright} at 0° to {draft[0].to_ref}{rest}")
    threaded = any("thread" in f.parameters for f in features)
    for r in kinds.get(measured.UNDERCUT, ()):
        lines.append(f"  Undercuts for a mould opening along {r.from_ref.split()[-1].lstrip('+-')}: "
                     + (r.to_ref if r.value else "none") + (", besides the threads" if threaded else ""))
    return lines


# ---------------------------------------------------------------------------
# NURBS detail block (appended to NURBS faces for full lossless dump)
# ---------------------------------------------------------------------------

def render_nurbs_detail(face_id: int, geom: dict) -> str:
    """Return the full control-point dump for a NURBS face."""
    lines = [f"[F{face_id}] NURBS_SURFACE — full definition:"]
    lines.append(f"  Degree: ({geom['degree_u']}, {geom['degree_v']})")
    lines.append(f"  Control point grid: {geom['n_poles_u']} × {geom['n_poles_v']}")
    for i, row in enumerate(geom["control_points"]):
        for j, (x, y, z, w) in enumerate(row):
            wstr = f", w={fmt(w)}" if abs(w - 1.0) > 1e-6 else ""
            lines.append(f"    CP[{i}][{j}] = ({fmt(x)}, {fmt(y)}, {fmt(z)}){wstr}")
    lines.append(f"  Knot vector U: {geom['knot_vector_u']}")
    lines.append(f"  Knot vector V: {geom['knot_vector_v']}")
    return "\n".join(lines)
