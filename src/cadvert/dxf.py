"""DXF ingest — the drawing counterpart to the B-REP pipeline.

DXF is the format of 2D shop drawings, laser/waterjet/plasma cutting, and
sheet-metal flat patterns. It is also how survey and mine-design packages
exchange 3D wireframes: contour lines (polylines at an elevation), 3D
polylines (pit crests and toes, drive centrelines) and triangulated surfaces
(3DFACE, polyface meshes, MESH). It carries no B-REP solid, so it gets its own
light pipeline: read the vector entities, layers, dimensions, elevations and
title-block text, and emit the same kind of LLM-ready structured document
CADVERT produces for 3D parts — plus a JSON-safe dict.

2D keys (``points``, ``start``, ``end``, ``center``) stay (x, y) so flat-part
consumers are unaffected; elevations are carried alongside them (``elevation``,
``z``, ``points_3d``, ``vertices``) whenever a drawing has any.

Requires the ``dxf`` extra: ``pip install cadvert[dxf]``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .ingest import IngestError

# AutoCAD $INSUNITS code → unit name
_INSUNITS = {
    0: "unitless", 1: "inch", 2: "feet", 4: "mm", 5: "cm",
    6: "m", 8: "microinch", 9: "mil", 10: "yd", 11: "angstrom",
    12: "nm", 13: "micron", 14: "dm", 21: "us_survey_foot",
}


@dataclass
class DxfEntity:
    kind: str                       # LINE, CIRCLE, ARC, LWPOLYLINE, TEXT, ...
    layer: str = "0"
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class DxfResult:
    """Analysis of a 2D DXF drawing. Mirrors CadvertResult's output interface."""

    source_path: Path
    units: str = "unitless"
    dxf_version: str = ""
    layers: list[str] = field(default_factory=list)
    entities: list[DxfEntity] = field(default_factory=list)
    bounds: dict[str, tuple[float, float]] | None = None
    format: str = "DXF"
    is_mesh: bool = False

    # ── 3D content ────────────────────────────────────────────────────────────
    @property
    def is_3d(self) -> bool:
        """True when the drawing has real elevation (a non-zero Z span)."""
        if not self.bounds or "Z" not in self.bounds:
            return False
        lo, hi = self.bounds["Z"]
        return hi - lo > 1e-9

    @property
    def layer_z_ranges(self) -> dict[str, tuple[float, float]]:
        """Elevation range of each layer, from every Z the entities carry."""
        out: dict[str, tuple[float, float]] = {}
        for e in self.entities:
            zs = _entity_zs(e)
            if not zs:
                continue
            lo, hi = min(zs), max(zs)
            if e.layer in out:
                a, b = out[e.layer]
                lo, hi = min(lo, a), max(hi, b)
            out[e.layer] = (lo, hi)
        return out

    @property
    def contour_elevations(self) -> list[float]:
        """Distinct elevations of flat polylines (contours, bench crests/toes)."""
        levels = set()
        for e in self.entities:
            el = e.params.get("elevation")
            if isinstance(el, (int, float)):
                levels.add(round(float(el), 3))
        return sorted(levels)

    # ── Counts by entity kind ─────────────────────────────────────────────────
    @property
    def counts(self) -> dict[str, int]:
        c: dict[str, int] = {}
        for e in self.entities:
            c[e.kind] = c.get(e.kind, 0) + 1
        return c

    # ── LLM-ready text ────────────────────────────────────────────────────────
    def to_text(self, limit: int | None = None) -> str:
        """The analysis as text. ``limit`` caps each list (layers, dimensions, texts, circles),
        for a drawing with thousands of them that has to fit in a model's context."""
        def listed(items: list, line) -> list[str]:
            shown = items if limit is None else items[:limit]
            more = len(items) - len(shown)
            return [line(i) for i in shown] + ([f"  … and {more:,} more, not listed"] if more else [])

        lines: list[str] = []
        p = self.source_path
        lines.append(f"DRAWING: {p.stem}")
        lines.append(f"FILE: {p.name}  |  UNITS: {self.units}  |  DXF: {self.dxf_version}")
        if self.is_3d:
            lines.append("FORMAT: DXF (3D wireframe / surfaces with elevations — no B-REP solid)")
        else:
            lines.append("FORMAT: DXF (2D vector drawing — no 3D solid geometry)")
        lines.append("")

        lines.append("[EXTENTS]")
        if self.bounds:
            for ax in ("X", "Y", "Z"):
                if ax not in self.bounds:
                    continue
                lo, hi = self.bounds[ax]
                lines.append(f"{ax}[{lo:.3f}, {hi:.3f}]  span {hi - lo:.3f}")
        else:
            lines.append("(no measurable extents)")
        lines.append("")

        if self.is_3d:
            zr = self.layer_z_ranges
            if zr:
                lines.append(f"[ELEVATION BY LAYER — {len(zr)}]")
                for name in sorted(zr):
                    lo, hi = zr[name]
                    lines.append(f"  {name}: Z {lo:.2f} to {hi:.2f}  (span {hi - lo:.2f})")
                lines.append("")
            levels = self.contour_elevations
            if levels:
                lines.append(f"[POLYLINE ELEVATIONS — {len(levels)} distinct levels]")
                shown = levels if len(levels) <= 40 else levels[:20] + levels[-20:]
                lines.append("  " + ", ".join(f"{z:g}" for z in shown)
                             + ("  (middle levels omitted)" if len(levels) > 40 else ""))
                if len(levels) >= 3:
                    steps = sorted({round(b - a, 3) for a, b in zip(levels, levels[1:])})
                    lines.append("  Spacing between levels: "
                                 + ", ".join(f"{d:g}" for d in steps[:8]))
                lines.append("")
            surf = [e for e in self.entities if e.kind in ("3DFACE", "MESH")
                    or e.params.get("mode") in ("polyface", "polymesh")]
            if surf:
                faces = sum(int(e.params.get("face_count", 1)) for e in surf)
                lines.append(f"[TRIANGULATED SURFACES — {len(surf)} entities, ~{faces:,} faces]")
                lines.append("")

        lines.append(f"[LAYERS — {len(self.layers)}]")
        shown = self.layers if limit is None else self.layers[:limit]
        more = len(self.layers) - len(shown)
        lines.append("  " + (", ".join(shown) or "(none)") + (f", … and {more:,} more" if more else ""))
        lines.append("")

        counts = self.counts
        total = len(self.entities)
        lines.append(f"[ENTITIES — {total} total]")
        for kind in sorted(counts):
            lines.append(f"  {counts[kind]}× {kind}")
        lines.append("")

        # Dimensions and text are the numbers a reader cares about most
        dims = [e for e in self.entities if e.kind == "DIMENSION"]
        if dims:
            lines.append(f"[DIMENSIONS — {len(dims)}]")
            def dimension(e: DxfEntity) -> str:
                m = e.params.get("measurement")
                txt = e.params.get("text", "")
                mstr = f"{m:.3f}" if isinstance(m, (int, float)) else "?"
                if shown := e.params.get("shown"):
                    return f"  {shown:.3f} (drawn {mstr} {self.units} long)" + (f'  "{txt}"' if txt else "")
                return f"  {mstr} {self.units}" + (f'  "{txt}"' if txt else "")

            lines += listed(dims, dimension)
            lines.append("")

        texts = [e for e in self.entities if e.kind in ("TEXT", "MTEXT")]
        if texts:
            lines.append(f"[TEXT / ANNOTATIONS — {len(texts)}]")
            lines += listed([e for e in texts if e.params.get("text", "").strip()],
                            lambda e: f'  [{e.layer}] "{e.params["text"].strip()}"')
            lines.append("")

        labelled = [e for e in self.entities if e.params.get("attributes")]
        if labelled:
            lines.append(f"[BLOCKS WITH ENTRIES, such as title blocks — {len(labelled)}]")
            lines += listed(labelled, lambda e: f"  {e.params['block']}: " + ", ".join(
                f'{tag} "{text}"' for tag, text in e.params["attributes"].items()))
            lines.append("")

        # Notable geometry: circles/arcs (holes, radii) with exact values
        circles = [e for e in self.entities if e.kind in ("CIRCLE", "ARC")]
        if circles:
            lines.append(f"[CIRCLES / ARCS — {len(circles)}]")
            def circle(e: DxfEntity) -> str:
                r = e.params.get("radius", 0.0)
                cx, cy = e.params.get("center", (0.0, 0.0))[:2]
                tag = "⌀%.3f" % (2 * r) if e.kind == "CIRCLE" else "R%.3f" % r
                return f"  {e.kind} {tag} at ({cx:.3f}, {cy:.3f})"

            lines += listed(circles, circle)
            lines.append("")

        # Bytes that weren't text in the file's encoding can't be written out as text either.
        return "\n".join(lines).encode("utf-8", "replace").decode("utf-8").rstrip() + "\n"

    # ── JSON-safe dict ────────────────────────────────────────────────────────
    def to_dict(self) -> dict:
        return {
            "drawing": self.source_path.stem,
            "file": self.source_path.name,
            "format": "DXF",
            "units": self.units,
            "dxf_version": self.dxf_version,
            "is_mesh": False,
            "bounds": {k: list(v) for k, v in self.bounds.items()} if self.bounds else None,
            "is_3d": self.is_3d,
            "layer_z_ranges": {k: list(v) for k, v in self.layer_z_ranges.items()} or None,
            "contour_elevations": self.contour_elevations or None,
            "layers": list(self.layers),
            "entity_counts": self.counts,
            "entities": [
                {"kind": e.kind, "layer": e.layer, "params": _jsonify(e.params)}
                for e in self.entities
            ],
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        import json
        return json.dumps(self.to_dict(), indent=indent)


def load_dxf(path: str | Path) -> DxfResult:
    """Read a DXF file into a :class:`DxfResult`.

    Raises IngestError on a missing file or an unreadable/corrupt DXF.
    """
    return analyze_dxf(read_dxf(path), path)


def read_dxf(path: str | Path):
    """Read a DXF file into an ezdxf document, repairing what can be repaired: files that other
    programs open without complaint often bend the rules.

    Raises IngestError on a missing file or an unreadable/corrupt DXF.
    """
    src = Path(path)
    if not src.exists():
        raise IngestError(f"File not found: {src}")

    try:
        import ezdxf
        from ezdxf import recover
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise IngestError(
            "DXF support needs ezdxf. Install with: pip install cadvert[dxf]"
        ) from exc

    readers = [ezdxf.readfile, lambda name: recover.readfile(name)[0]]
    try:
        # Before 2007, AutoCAD wrote a diameter sign as \U+2205. Only the repairing reader decodes it.
        if b"\\U+" in src.read_bytes():
            readers.reverse()
        try:
            return readers[0](str(src))
        except (ezdxf.DXFError, ValueError):     # ValueError: text in an encoding it doesn't declare
            return readers[1](str(src))
    except (IOError, ezdxf.DXFError, ValueError) as exc:
        raise IngestError(f"Could not read DXF: {exc}") from exc


def analyze_dxf(doc, path: str | Path) -> DxfResult:
    """What an ezdxf document read from *path* contains."""
    from ezdxf import bbox

    src = Path(path)
    units_code = int(doc.header.get("$INSUNITS", 0))
    if b"$INSUNITS" not in src.read_bytes():
        units_code = 0          # ezdxf fills in metres when a file has no header at all
    result = DxfResult(
        source_path=src,
        units=_INSUNITS.get(units_code, "unitless"),
        dxf_version=doc.dxfversion,
        layers=sorted(layer.dxf.name for layer in doc.layers),
    )

    msp = doc.modelspace()
    for e in msp:
        try:
            result.entities.append(_read_entity(e))
        except Exception:
            # Never let one odd entity sink the whole read
            result.entities.append(DxfEntity(kind=e.dxftype(), layer=_layer_of(e)))

    # A file may use layers it never declares. Their names ignore case.
    declared = {name.lower() for name in result.layers}
    used = {e.layer.lower(): e.layer for e in result.entities}
    result.layers = sorted(result.layers + [name for key, name in used.items() if key not in declared])

    # Overall drawing extents
    try:
        ext = bbox.extents(msp)
        if ext.has_data:
            result.bounds = {
                "X": (ext.extmin.x, ext.extmax.x),
                "Y": (ext.extmin.y, ext.extmax.y),
            }
            if ext.extmax.z - ext.extmin.z > 1e-9:
                result.bounds["Z"] = (ext.extmin.z, ext.extmax.z)
    except Exception:
        pass

    return result


# ---------------------------------------------------------------------------
# Entity readers
# ---------------------------------------------------------------------------

def _layer_of(e) -> str:
    try:
        return e.dxf.layer
    except Exception:
        return "0"


def _plain(text: str) -> str:
    """Text as the drawing shows it: ``%%c`` is the diameter sign, ``%%d`` a degree sign, …"""
    from ezdxf.tools.text import plain_text

    return plain_text(text)


def _read_entity(e) -> DxfEntity:
    kind = e.dxftype()
    layer = _layer_of(e)
    p: dict[str, Any] = {}

    if kind == "LINE":
        s, t = e.dxf.start, e.dxf.end
        p["start"] = (s.x, s.y)
        p["end"] = (t.x, t.y)
        p["length"] = math.dist((s.x, s.y), (t.x, t.y))
        if s.z or t.z:
            p["z"] = (s.z, t.z)
            p["length_3d"] = math.dist((s.x, s.y, s.z), (t.x, t.y, t.z))
    elif kind == "CIRCLE":
        c = e.dxf.center
        p["center"] = (c.x, c.y)
        p["radius"] = e.dxf.radius
        p["diameter"] = 2 * e.dxf.radius
    elif kind == "ARC":
        c = e.dxf.center
        p["center"] = (c.x, c.y)
        p["radius"] = e.dxf.radius
        p["start_angle"] = e.dxf.start_angle
        p["end_angle"] = e.dxf.end_angle
    elif kind == "LWPOLYLINE":
        pts = [(x, y) for x, y, *_ in e.get_points()]
        p["points"] = pts
        p["closed"] = bool(e.closed)
        p["vertex_count"] = len(pts)
        # An LWPOLYLINE is flat: one elevation for every vertex (a contour or a bench line)
        elevation = float(e.dxf.get("elevation", 0.0) or 0.0)
        if elevation:
            p["elevation"] = elevation
    elif kind == "POLYLINE":
        if e.is_poly_face_mesh or e.is_polygon_mesh:
            p["mode"] = "polyface" if e.is_poly_face_mesh else "polymesh"
            try:
                from ezdxf.render import MeshVertexMerger
                mesh = MeshVertexMerger.from_polyface(e)
                p["vertex_count"] = len(mesh.vertices)
                p["face_count"] = len(mesh.faces)
                p["z_range"] = _z_range(v.z for v in mesh.vertices)
            except Exception:
                p["vertex_count"] = len(e.vertices)
        else:
            locs = [v.dxf.location for v in e.vertices]
            p["points"] = [(v.x, v.y) for v in locs]
            p["closed"] = bool(e.is_closed)
            p["vertex_count"] = len(locs)
            zs = [v.z for v in locs]
            if any(zs):
                p["mode"] = "3d" if e.is_3d_polyline else "2d"
                if len(set(zs)) == 1:
                    p["elevation"] = zs[0]
                else:
                    p["points_3d"] = [(v.x, v.y, v.z) for v in locs]
                    p["z_range"] = _z_range(zs)
    elif kind == "3DFACE":
        verts = [e.dxf.get(f"vtx{i}") for i in range(4)]
        pts = [(v.x, v.y, v.z) for v in verts if v is not None]
        if len(pts) == 4 and pts[3] == pts[2]:
            pts = pts[:3]          # a triangle stored as a quad with a repeated corner
        p["vertices"] = pts
        p["face_count"] = 1
    elif kind == "MESH":
        try:
            verts = list(e.vertices)
            p["vertex_count"] = len(verts)
            p["face_count"] = len(e.faces)
            p["z_range"] = _z_range(v[2] for v in verts)
        except Exception:
            pass
    elif kind == "TEXT":
        p["text"] = _plain(e.dxf.text)
    elif kind == "MTEXT":
        p["text"] = " ".join(e.plain_text().split())
    elif kind == "DIMENSION":
        try:
            p["measurement"] = float(e.get_measurement())
            # A detail drawn five times larger than life measures too much; its style says by how much.
            factor = abs(e.override().get("dimlfac", 1.0)) or 1.0
            if e.dimtype not in (2, 5) and abs(factor - 1) > 1e-9:          # angles have no scale
                p["shown"] = p["measurement"] * factor
        except Exception:
            pass
        try:
            p["text"] = _plain(e.dxf.text)
        except Exception:
            pass
    elif kind == "ELLIPSE":
        c = e.dxf.center
        p["center"] = (c.x, c.y)
        p["ratio"] = e.dxf.ratio
    elif kind == "POINT":
        loc = e.dxf.location
        p["location"] = (loc.x, loc.y)
        if loc.z:
            p["z"] = loc.z
    elif kind == "INSERT":
        p["block"] = e.dxf.name
        ip = e.dxf.insert
        p["at"] = (ip.x, ip.y)
        filled_in = {a.dxf.tag: _plain(a.dxf.text) for a in e.attribs if a.dxf.text.strip()}
        if filled_in:
            p["attributes"] = filled_in      # a title block's entries, a door's number, …

    return DxfEntity(kind=kind, layer=layer, params=p)


def _z_range(zs) -> tuple[float, float] | None:
    zs = [float(z) for z in zs]
    return (min(zs), max(zs)) if zs else None


def _entity_zs(e: DxfEntity) -> list[float]:
    """Every elevation an entity carries, for per-layer Z ranges."""
    p = e.params
    zs: list[float] = []
    if isinstance(p.get("elevation"), (int, float)):
        zs.append(float(p["elevation"]))
    z = p.get("z")
    if isinstance(z, (int, float)):
        zs.append(float(z))
    elif isinstance(z, (list, tuple)):
        zs.extend(float(v) for v in z)
    zr = p.get("z_range")
    if zr:
        zs.extend(float(v) for v in zr)
    for pt in p.get("points_3d") or p.get("vertices") or []:
        zs.append(float(pt[2]))
    return zs


def _jsonify(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_jsonify(v) for v in obj]
    return obj
