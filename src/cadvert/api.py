"""High-level one-call API for CADVERT.

Most users only need this::

    import cadvert
    result = cadvert.analyze("bracket.step")
    print(result.to_text())          # LLM-ready structured text (the flagship)
    data  = result.to_dict()         # JSON-safe dict for programmatic consumers
    graph = result.to_graph()        # networkx face-adjacency graph for GNNs

The five-stage pipeline (ingest → topology → features → spatial → document)
is still available module-by-module for advanced use; this wrapper just wires
it together, handles the mesh/B-REP split, and exposes every representation
from a single object.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from .ingest import load_step, IngestError, PartMetadata, SUPPORTED_EXTENSIONS

__all__ = ["analyze", "CadvertResult", "IngestError", "SUPPORTED_EXTENSIONS"]


@dataclass
class CadvertResult:
    """Everything CADVERT knows about one CAD file, in every representation.

    Attributes are plain data — no OCC objects leak out except ``shape``,
    which is kept only so downstream helpers (rendering, cadquery edits) can
    reuse the already-loaded geometry.
    """

    source_path: Path
    metadata: PartMetadata
    body_count: int

    # B-REP analysis (None for mesh formats)
    graph: Any = None                       # TopologyGraph
    features: list = field(default_factory=list)   # list[DetectedFeature]
    spatial: list = field(default_factory=list)    # list[SpatialRelationship]

    # Kept for optional downstream reuse (rendering, cadquery). Not serialized.
    shape: Any = field(default=None, repr=False)
    _mesh_info: Optional[dict] = field(default=None, repr=False)

    # ── Convenience properties ────────────────────────────────────────────────
    @property
    def is_mesh(self) -> bool:
        return self.metadata.is_mesh

    @property
    def units(self) -> str:
        return self.metadata.units

    @property
    def format(self) -> str:
        return self.metadata.source_format

    # ── Text representation (the flagship LLM context) ────────────────────────
    def to_text(self) -> str:
        """Compact, LLM-ready structured document (a few KB).

        This is the representation to drop into a prompt or system message.
        """
        from .document import render_tier0

        return render_tier0(
            self.graph,
            self.source_path,
            features=self.features,
            spatial=self.spatial,
            units=self.metadata.units,
            gdt_annotations=self.metadata.gdt_annotations or None,
            mesh_info=self._mesh_info,
            metadata=self.metadata,
        )

    def to_full_text(self, rendered_views=None, validation_report=None) -> str:
        """Complete multi-section HSD document (full face/edge dump)."""
        from .document import render_document

        return render_document(
            self.graph,
            self.source_path,
            features=self.features,
            spatial=self.spatial,
            rendered_views=rendered_views,
            validation_report=validation_report,
            units=self.metadata.units,
            gdt_annotations=self.metadata.gdt_annotations or None,
            mesh_info=self._mesh_info,
            metadata=self.metadata,
        )

    # ── Structured dict / JSON (programmatic consumers) ───────────────────────
    def to_dict(self) -> dict:
        """JSON-safe dict of the analysis — for quoting engines, CI checks, DBs."""
        d: dict[str, Any] = {
            "part": self.source_path.stem,
            "file": self.source_path.name,
            "format": self.metadata.source_format,
            "units": self.metadata.units,
            "is_mesh": self.metadata.is_mesh,
            "schema": self.metadata.schema or None,
            "originating_system": self.metadata.originating_system or None,
            # Assembly component names as written in the CAD file (STEP PRODUCT entities).
            # Catalog parts arrive as real order codes, which is what makes a BOM or a
            # quoting engine possible without a human opening the model.
            "components": list(self.metadata.components or []),
            "project": self.metadata.project or None,
        }
        a = self.assembly
        if a:
            d["assembly"] = {
                "instance_count": a.instance_count,
                "part_count": a.part_count,
                "bill_of_materials": [
                    {k: v for k, v in row.items() if k != "locations"}
                    for row in a.bill_of_materials()
                ],
            }

        if self.metadata.is_mesh:
            d["global"] = _jsonify(self._mesh_info or {})
            return d

        g = self.graph
        d["global"] = {
            "body_count": g.body_count,
            "face_count": len(g.faces),
            "edge_count": len(g.edges),
            "vertex_count": len(g.vertices),
            "bounding_box": _jsonify(g.bounding_box),
            "volume": g.volume,
            "surface_area": g.surface_area,
            "center_of_mass": _jsonify(g.center_of_mass),
        }
        d["faces"] = [
            {
                "id": f.id,
                "type": f.geometry.get("type", "UNKNOWN"),
                "area": f.area,
                "edge_ids": list(f.edge_ids),
                "geometry": _jsonify(f.geometry),
            }
            for f in g.faces
        ]
        d["edges"] = [
            {
                "id": e.id,
                "type": e.geometry.get("type", "UNKNOWN"),
                "face_ids": list(e.face_ids),
                "dihedral_angle": e.dihedral_angle,
                "convexity": e.convexity,
            }
            for e in g.edges
        ]
        d["features"] = [
            {
                "type": ft.feature_type,
                "face_ids": list(ft.face_ids),
                "edge_ids": list(ft.edge_ids),
                "parameters": _jsonify(ft.parameters),
                "confidence": ft.confidence,
                "standard_match": ft.standard_match,
                "notes": ft.notes,
            }
            for ft in self.features
        ]
        d["spatial"] = [
            {
                "description": r.description,
                "value": r.value,
                "from_ref": r.from_ref,
                "to_ref": r.to_ref,
                "notes": r.notes,
            }
            for r in self.spatial
        ]
        if self.metadata.gdt_annotations:
            d["gdt"] = [
                {
                    "annotation_type": a.annotation_type,
                    "symbol": a.symbol,
                    "gdt_type": a.gdt_type,
                    "tolerance_value": a.tolerance_value,
                    "tolerance_lower": a.tolerance_lower,
                    "tolerance_upper": a.tolerance_upper,
                    "datum_refs": list(a.datum_refs),
                }
                for a in self.metadata.gdt_annotations
            ]
        return d

    def to_json(self, *, indent: int | None = 2) -> str:
        """Serialize :meth:`to_dict` to a JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    # ── Graph representation (occwl-style, for GNNs) ──────────────────────────
    def to_graph(self, *, simple: bool = False, include_seams: bool = True):
        """Face-adjacency graph as a networkx graph — a lossless topology map.

        Nodes are faces (attrs: ``type``, ``area``, ``geometry``). Edges connect
        faces that share a B-REP edge (attrs: ``edge_id``, ``curve_type``,
        ``dihedral_angle``, ``convexity``, plus ``seam`` / ``nonmanifold`` flags
        where relevant).

        By default returns a ``networkx.MultiGraph`` that preserves **every**
        B-REP edge, so the graph's edge count matches the part's topology
        exactly — nothing merged, nothing dropped:

        * Two faces sharing several edges get one graph edge **per** shared edge
          (a plain ``Graph`` would collapse them to one, losing connectivity).
        * A closed face meeting itself (a cylinder/cone/sphere/torus **seam**)
          is kept as a self-loop tagged ``seam=True`` — set
          ``include_seams=False`` to omit these.
        * A non-manifold edge shared by >2 faces links every pair of those
          faces, each tagged ``nonmanifold=True``.

        Pass ``simple=True`` for a plain ``networkx.Graph`` instead: at most one
        edge per face pair and no self-loops — binary "are these two faces
        adjacent" adjacency, the common GNN input.

        Requires the ``graph`` extra: ``pip install cadvert[graph]``.
        """
        if self.metadata.is_mesh or self.graph is None:
            raise ValueError(
                "to_graph() requires B-REP topology; mesh formats (STL/OBJ) "
                "have no face-adjacency graph."
            )
        try:
            import networkx as nx
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise ImportError(
                "to_graph() needs networkx. Install with: pip install cadvert[graph]"
            ) from exc

        g = nx.Graph() if simple else nx.MultiGraph()
        for f in self.graph.faces:
            g.add_node(
                f.id,
                type=f.geometry.get("type", "UNKNOWN"),
                area=f.area,
                geometry=f.geometry,
            )

        for e in self.graph.edges:
            fids = e.face_ids
            if not fids:
                continue

            attrs = {
                "edge_id": e.id,
                "curve_type": e.geometry.get("type", "UNKNOWN"),
                "dihedral_angle": e.dihedral_angle,
                "convexity": e.convexity,
            }

            # Resolve the face pair(s) this edge implies.
            if len(fids) == 1:                      # boundary edge on one face
                pairs = [(fids[0], fids[0])]
                attrs["seam"] = True
            elif len(fids) == 2:                    # manifold edge (or a seam)
                a, b = fids
                pairs = [(a, b)]
                if a == b:
                    attrs["seam"] = True
            else:                                   # non-manifold: link all pairs
                attrs["nonmanifold"] = True
                pairs = [
                    (fids[i], fids[j])
                    for i in range(len(fids))
                    for j in range(i + 1, len(fids))
                ]

            for a, b in pairs:
                if a == b:                          # self-loop (seam / boundary)
                    if simple or not include_seams:
                        continue
                g.add_edge(a, b, **attrs)

        return g

    # ── Point-cloud representation (for PointNet / 3D CNNs) ────────────────────
    def to_points(self, count: int = 2048, *, deflection: float = 0.1, seed: int = 0):
        """Sample ``count`` surface points as an (N, 3) numpy array.

        Works for both B-REP and mesh inputs (B-REP is tessellated on demand).
        Area-weighted via trimesh when installed; otherwise falls back to
        tessellation vertices. Install ``cadvert[mesh]`` for proper sampling.
        """
        from .mesh import sample_points

        return sample_points(self.shape, count, deflection=deflection, seed=seed)

    # ── Assembly structure ────────────────────────────────────────────────────
    @property
    def assembly(self):
        """Product tree with face→component mapping, or None for a file without one."""
        return getattr(self.metadata, "assembly", None)

    def component_of_face(self, face_id: int):
        """The named component owning a face, or None."""
        a = self.assembly
        return a.owner_of_face(face_id) if a else None

    def component_of_feature(self, feature) -> Optional[str]:
        """The component a detected feature sits in, by majority of its faces."""
        a = self.assembly
        if not a:
            return None
        owner = a.owner_of_faces(getattr(feature, "face_ids", ()) or ())
        return owner.name if owner else None

    def mass_properties(self, density_g_cm3: float = 7.85,
                        name_filter: str | None = None) -> dict:
        """Mass of the assembly, or of the parts whose name contains ``name_filter``.

        ``density_g_cm3`` defaults to plain carbon steel. The arithmetic is done here,
        not by a language model, because chaining hundreds of multiplications through
        one is exactly where quiet errors appear.

        Volumes are of the modelled solid; unmodelled fastener threads make a fastener
        mass a slight over-estimate. ``assumptions`` says so in the returned data.
        """
        a = self.assembly
        if not a:
            return {"error": "This file has no assembly structure; per-part mass is unavailable."}
        density_mm3 = density_g_cm3 / 1000.0          # g/cm³ → g/mm³
        rows, total_mass, total_qty = [], 0.0, 0
        for row in a.bill_of_materials():
            if name_filter and name_filter.lower() not in row["name"].lower():
                continue
            each = row["volume_each"] * density_mm3
            tot = each * row["quantity"]
            total_mass += tot
            total_qty += row["quantity"]
            rows.append({
                "name": row["name"], "quantity": row["quantity"],
                "volume_each_mm3": round(row["volume_each"], 3),
                "mass_each_g": round(each, 4), "mass_total_g": round(tot, 3),
            })
        return {
            "density_g_cm3": density_g_cm3,
            "filter": name_filter,
            "part_types": len(rows), "total_parts": total_qty,
            "total_mass_g": round(total_mass, 3),
            "total_mass_kg": round(total_mass / 1000.0, 5),
            "total_mass_oz": round(total_mass / 28.349523125, 4),
            "total_mass_lb": round(total_mass / 453.59237, 5),
            "parts": rows,
            "assumptions": [
                f"density {density_g_cm3} g/cm³ applied to every matched part",
                "volumes are of the modelled solid; unmodelled threads make fastener mass slightly high",
            ],
        }

    # ── Rendering passthrough ─────────────────────────────────────────────────
    def render(self, output_dir: str | Path, image_size=(1200, 900)) -> list[Path]:
        """Render orthographic + isometric PNG views. Requires cadvert[server]."""
        from .renderer import render_shape

        return render_shape(
            self.shape, Path(output_dir),
            image_size=image_size,
            stem=self.source_path.stem,
        )


def analyze(
    path: str | Path,
    *,
    features: bool = True,
    spatial: bool = True,
    pull_direction: tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> CadvertResult:
    """Load a CAD file and run the full analysis pipeline in one call.

    Supports ``.step .stp .iges .igs .brep`` (full B-REP analysis),
    ``.stl .obj`` (global properties only), and ``.dxf`` (2D drawing —
    returns a :class:`~cadvert.dxf.DxfResult`). For 3D inputs, returns a
    :class:`CadvertResult` exposing every representation — ``.to_text()``,
    ``.to_dict()``, ``.to_json()``, ``.to_graph()``, ``.to_points()``.

    Args:
        path: CAD file to analyze.
        features: run manufacturing-feature detection (B-REP only).
        spatial: compute spatial relationships (requires ``features=True``).
        pull_direction: draft/undercut analysis direction for spatial stage.

    Raises:
        IngestError: unsupported format or parse failure.
    """
    src = Path(path)

    # DXF is 2D — it has its own light pipeline and result type.
    if src.suffix.lower() == ".dxf":
        from .dxf import load_dxf
        return load_dxf(src)

    shape, body_count, metadata = load_step(src)

    result = CadvertResult(
        source_path=src,
        metadata=metadata,
        body_count=body_count,
        shape=shape,
    )

    if metadata.is_mesh:
        result._mesh_info = _compute_mesh_info(metadata, shape)
        return result

    from .topology import build_topology
    result.graph = build_topology(shape, body_count)

    if features:
        from .features import detect_features
        result.features = detect_features(result.graph)

        if spatial:
            from .spatial import compute_spatial_relationships
            result.spatial = compute_spatial_relationships(
                result.graph, result.features,
                shape=shape,
                pull_direction=pull_direction,
            )

    return result


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _jsonify(obj: Any) -> Any:
    """Recursively convert tuples/sets to lists so the result is JSON-safe."""
    if isinstance(obj, dict):
        return {k: _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_jsonify(v) for v in obj]
    return obj


def _coordinate_hint(xmin: float, ymin: float, xmax: float, ymax: float, zspan: float) -> str | None:
    """Say when a unitless mesh's numbers look like a survey grid rather than a part in mm.

    Map-grid eastings/northings run to hundreds of thousands or millions; a machined part
    in mm almost never does.
    """
    reach = max(abs(xmin), abs(ymin), abs(xmax), abs(ymax))
    span = max(xmax - xmin, ymax - ymin, zspan)
    if reach >= 100_000 or span >= 20_000:
        return ("Coordinates reach {:,.0f} with a span of {:,.0f}: this looks like a "
                "survey or mine grid, which is normally in metres, not mm.").format(reach, span)
    return None


def _compute_mesh_info(metadata: PartMetadata, shape) -> dict:
    """Basic global properties for a mesh shape (no topology available)."""
    info: dict[str, Any] = {
        "format": metadata.source_format,
        "triangle_count": metadata.triangle_count,
        "units": metadata.units,
        "units_assumed": metadata.units_assumed,
    }
    try:
        from OCP.GProp import GProp_GProps
        from OCP.BRepGProp import BRepGProp
        from OCP.Bnd import Bnd_Box
        from OCP.BRepBndLib import BRepBndLib

        vol = GProp_GProps()
        BRepGProp.VolumeProperties_s(shape, vol)
        info["volume"] = vol.Mass()

        surf = GProp_GProps()
        BRepGProp.SurfaceProperties_s(shape, surf)
        info["surface_area"] = surf.Mass()

        box = Bnd_Box()
        BRepBndLib.Add_s(shape, box)
        if not box.IsVoid():
            xmin, ymin, zmin, xmax, ymax, zmax = box.Get()
            info["bbox"] = {"X": (xmin, xmax), "Y": (ymin, ymax), "Z": (zmin, zmax)}
            if metadata.units_assumed:
                info["coordinate_hint"] = _coordinate_hint(xmin, ymin, xmax, ymax, zmax - zmin)
    except Exception:
        pass
    return info
