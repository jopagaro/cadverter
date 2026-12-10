"""CAD file ingestion — multi-format loader.

Supported formats
-----------------
Full B-REP pipeline (exact analytical geometry, features, topology):
  .step / .stp   ISO-10303 STEP (AP203, AP214, AP242)
  .iges / .igs   IGES 5.x
  .brep          OCC native B-REP

Mesh pipeline (global properties + rendering only, no feature detection):
  .stl           STereoLithography
  .obj           Wavefront OBJ  (requires trimesh: pip install trimesh)

The returned PartMetadata.is_mesh flag tells the caller which pipeline to use.
Mesh files skip topology, feature detection, spatial analysis, and validation —
those stages require exact analytical surface definitions that mesh formats
do not contain.

Unit detection for STEP: reads the DATA section via regex (OCC's StepBasic
API is unreliable across versions).  IGES and BREP default to mm.
AP242 GD&T is extracted from STEP files only.
"""

from __future__ import annotations
import re
from dataclasses import dataclass, field
from typing import Any
from pathlib import Path

from OCP.TopoDS import TopoDS_Shape
from OCP.TopExp import TopExp_Explorer
from OCP.TopAbs import TopAbs_SOLID, TopAbs_SHELL


class IngestError(Exception):
    pass


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class GDTAnnotation:
    """One GD&T annotation extracted from an AP242 STEP file."""
    annotation_type: str            # "DIMENSIONAL" | "GEOMETRIC"
    symbol: str                     # human-readable: "±0.050", "⊕0.010 |A|"
    gdt_type: str = ""              # "FLATNESS", "POSITION", "PLUS_MINUS", ...
    tolerance_value: float | None = None
    tolerance_lower: float | None = None
    tolerance_upper: float | None = None
    datum_refs: list[str] = field(default_factory=list)
    face_step_ids: list[int] = field(default_factory=list)
    notes: str = ""


@dataclass
class PartMetadata:
    """File-level metadata from any supported CAD format."""
    source_format: str = "STEP"     # "STEP", "IGES", "BREP", "STL", "OBJ"
    is_mesh: bool = False           # True → mesh pipeline, False → B-REP pipeline
    # The units of every number in the analysis. A CAD file is converted to millimetres as it is
    # read, whatever it was drawn in; `file_units` is what that was.
    units: str = "mm"
    unit_scale_to_mm: float = 1.0
    file_units: str = "mm"
    schema: str = ""                # AP203 / AP214 / AP242 (STEP only)
    originating_system: str = ""
    description: str = ""
    project: str = ""               # design/project name from the FILE_NAME path, if any
    components: list[str] = field(default_factory=list)   # assembly component names (STEP PRODUCT)
    assembly: Any = None            # AssemblyInfo — face → named component, quantities, volumes
    triangle_count: int = 0         # populated for mesh formats
    # True when the file format has no unit encoding (STL, OBJ) and `units` is the mm
    # convention rather than something the file said. Mine and survey models in these
    # formats are usually in metres on a grid with large coordinates.
    units_assumed: bool = False
    gdt_annotations: list[GDTAnnotation] = field(default_factory=list)

# Keep old name as alias so existing imports don't break
StepMetadata = PartMetadata


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

# Map extension → format tag
_EXT_FORMAT: dict[str, str] = {
    ".step": "STEP",
    ".stp":  "STEP",
    ".iges": "IGES",
    ".igs":  "IGES",
    ".brep": "BREP",
    ".stl":  "STL",
    ".obj":  "OBJ",
}

SUPPORTED_EXTENSIONS = sorted(_EXT_FORMAT.keys())


def load_step(path: str | Path) -> tuple[TopoDS_Shape, int, PartMetadata]:
    """Load any supported CAD file and return (shape, body_count, metadata).

    body_count is 0 for mesh files (no concept of solids in a mesh).
    Raises IngestError on failure.
    """
    path = Path(path)
    if not path.exists():
        raise IngestError(f"File not found: {path}")

    ext = path.suffix.lower()
    fmt = _EXT_FORMAT.get(ext)
    if fmt is None:
        supported = ", ".join(SUPPORTED_EXTENSIONS)
        raise IngestError(
            f"Unsupported file type '{ext}'. Supported: {supported}"
        )

    if fmt == "STEP":
        return _load_step(path)
    elif fmt == "IGES":
        return _load_iges(path)
    elif fmt == "BREP":
        return _load_brep(path)
    elif fmt == "STL":
        return _load_stl(path)
    elif fmt == "OBJ":
        return _load_obj(path)
    else:
        raise IngestError(f"Internal error: unhandled format {fmt}")


# ---------------------------------------------------------------------------
# B-REP loaders (full pipeline)
# ---------------------------------------------------------------------------

def _load_step(path: Path) -> tuple[TopoDS_Shape, int, PartMetadata]:
    from OCP.STEPControl import STEPControl_Reader
    from OCP.IFSelect import IFSelect_RetDone

    # Prefer the XDE reader: same geometry, plus the named product tree that lets every
    # face be attributed to a component. Face IDs are only comparable within one load,
    # so whichever reader produces the shape must also produce the structure.
    shape = None
    assembly = None
    try:
        from .assembly import read_step_with_structure, extract_assembly

        struct = read_step_with_structure(path)
        if struct and not struct.shape.IsNull() and _count_faces(struct.shape) > 0:
            # With no usable structure, one body is the same either way; anything more complicated
            # falls through to the plain read.
            assembly = extract_assembly(struct.shape, struct.shape_tool) or None
            if assembly or _count_bodies(struct.shape) == 1:
                shape = struct.shape
    except Exception:
        shape, assembly = None, None

    if shape is None:
        reader = STEPControl_Reader()
        status = reader.ReadFile(str(path))
        if status != IFSelect_RetDone:
            raise IngestError(f"STEP reader failed (status {status}): {path}")

        reader.TransferRoots()
        shape = reader.OneShape()
    if shape is None or shape.IsNull():
        raise IngestError(f"No usable shape in STEP file: {path}")

    # Check for FACETED_BREP: OCC loads it without error but finds 0 faces
    # because FACETED_BREP uses POLY_LOOP entities, not ADVANCED_FACE.
    # This is common in AI-generated STEP files (ChatGPT, etc.).
    face_count = _count_faces(shape)
    if face_count == 0:
        # Check if file contains FACETED_BREP to give a specific message
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
            if "FACETED_BREP" in text or "POLY_LOOP" in text:
                raise IngestError(
                    "This STEP file uses FACETED_BREP geometry (polygon mesh in STEP format), "
                    "which CADVERT cannot analyse for exact dimensions or features.\n\n"
                    "This is common with AI-generated STEP files (e.g. from ChatGPT).\n\n"
                    "To get full analysis, export a proper STEP file from a real CAD tool: "
                    "FreeCAD, Fusion 360, SolidWorks, Onshape, or CATIA."
                )
        except IngestError:
            raise
        except Exception:
            pass
        raise IngestError(
            f"STEP file loaded but contains no geometry faces. "
            f"The file may be empty, use an unsupported geometry type, or be corrupt."
        )

    body_count = _count_bodies(shape)
    meta = _parse_step_metadata(path)
    meta.source_format = "STEP"
    meta.assembly = assembly
    if assembly and not meta.components:
        # Names from the product tree, de-duplicated, if the text scan found none.
        seen: dict[str, str] = {}
        for inst in assembly.instances:
            seen.setdefault(inst.name.lower(), inst.name)
        meta.components = list(seen.values())
    return shape, body_count, meta


def _count_faces(shape) -> int:
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopAbs import TopAbs_FACE
    count = 0
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        count += 1
        exp.Next()
    return count


def _load_iges(path: Path) -> tuple[TopoDS_Shape, int, PartMetadata]:
    from OCP.IGESControl import IGESControl_Reader
    from OCP.IFSelect import IFSelect_RetDone

    reader = IGESControl_Reader()
    status = reader.ReadFile(str(path))
    if status != IFSelect_RetDone:
        raise IngestError(f"IGES reader failed (status {status}): {path}")

    reader.TransferRoots()
    shape = reader.OneShape()
    if shape is None or shape.IsNull():
        raise IngestError(f"No usable shape in IGES file: {path}")

    body_count = _count_bodies(shape)
    meta = PartMetadata(source_format="IGES", units="mm", unit_scale_to_mm=1.0)
    # IGES files sometimes encode units in their global section
    meta.file_units, _ = _parse_iges_units(path)
    return shape, body_count, meta


def _load_brep(path: Path) -> tuple[TopoDS_Shape, int, PartMetadata]:
    from OCP.BRep import BRep_Builder
    from OCP.BRepTools import BRepTools

    builder = BRep_Builder()
    shape = TopoDS_Shape()
    ok = BRepTools.Read_s(shape, str(path), builder)
    if not ok or shape.IsNull():
        raise IngestError(f"Failed to read BREP file: {path}")

    body_count = _count_bodies(shape)
    meta = PartMetadata(source_format="BREP", units="mm", unit_scale_to_mm=1.0)
    return shape, body_count, meta


# ---------------------------------------------------------------------------
# Mesh loaders (partial pipeline)
# ---------------------------------------------------------------------------

def _load_stl(path: Path) -> tuple[TopoDS_Shape, int, PartMetadata]:
    """Load STL as a triangulated shell. Returns is_mesh=True metadata."""
    shape = _stl_to_shape(path)
    tri_count = _count_triangles(shape)
    meta = PartMetadata(
        source_format="STL",
        is_mesh=True,
        units="mm",           # STL has no unit encoding — mm is the convention
        unit_scale_to_mm=1.0,
        triangle_count=tri_count,
        units_assumed=True,
    )
    return shape, 0, meta


def _stl_to_shape(path: Path) -> TopoDS_Shape:
    """Try multiple OCC STL APIs (they vary across OCC versions)."""
    # Method 1: RWStl (preferred, available in OCC 7.4+)
    try:
        from OCP.RWStl import RWStl
        from OCP.Message import Message_ProgressRange
        from OCP.BRep import BRep_Builder
        from OCP.TopoDS import TopoDS_Shape as _Shape

        tri_shape = RWStl.ReadFile_s(str(path), Message_ProgressRange())
        if tri_shape is not None and not tri_shape.IsNull():
            # Wrap triangulated data into a TopoDS_Shape via sewing
            from OCP.BRepBuilderAPI import BRepBuilderAPI_Sewing
            sewing = BRepBuilderAPI_Sewing(1e-3)
            sewing.Add(tri_shape)
            sewing.Perform()
            result = sewing.SewedShape()
            if result is not None and not result.IsNull():
                return result
            return tri_shape
    except Exception:
        pass

    # Method 2: StlAPI_Reader (older OCC)
    try:
        from OCP.StlAPI import StlAPI_Reader
        reader = StlAPI_Reader()
        shape = TopoDS_Shape()
        reader.Read(shape, str(path))
        if not shape.IsNull():
            return shape
    except Exception:
        pass

    raise IngestError(
        f"Could not read STL file with available OCC APIs: {path}\n"
        "Ensure pythonocc-core 7.4+ is installed."
    )


def _load_obj(path: Path) -> tuple[TopoDS_Shape, int, PartMetadata]:
    """Load OBJ by converting to STL via trimesh, then loading as mesh."""
    try:
        import trimesh  # type: ignore
    except ImportError:
        raise IngestError(
            "OBJ support requires trimesh: pip install trimesh\n"
            "Alternatively, convert your OBJ to STEP using FreeCAD or Blender."
        )

    try:
        mesh = trimesh.load(str(path), force="mesh")
    except Exception as e:
        raise IngestError(f"trimesh failed to load OBJ: {e}")

    if mesh is None or (hasattr(mesh, "is_empty") and mesh.is_empty):
        raise IngestError(f"OBJ file contains no geometry: {path}")

    # Write a temporary STL and reload via OCC so the rest of the pipeline
    # works with a proper TopoDS_Shape
    import tempfile, os
    with tempfile.NamedTemporaryFile(suffix=".stl", delete=False) as tmp:
        tmp_path = Path(tmp.name)

    try:
        mesh.export(str(tmp_path))
        shape = _stl_to_shape(tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)

    tri_count = len(mesh.faces)
    meta = PartMetadata(
        source_format="OBJ",
        is_mesh=True,
        units="mm",
        unit_scale_to_mm=1.0,
        triangle_count=tri_count,
        units_assumed=True,
    )
    return shape, 0, meta


# ---------------------------------------------------------------------------
# Body / triangle counting
# ---------------------------------------------------------------------------

def _count_bodies(shape: TopoDS_Shape) -> int:
    count = 0
    exp = TopExp_Explorer(shape, TopAbs_SOLID)
    while exp.More():
        count += 1
        exp.Next()
    if count > 0:
        return count

    exp = TopExp_Explorer(shape, TopAbs_SHELL)
    while exp.More():
        count += 1
        exp.Next()
    return max(count, 1)


def _count_triangles(shape: TopoDS_Shape) -> int:
    """Count the triangles of a mesh shape.

    OpenCASCADE loads an STL as one flat face per triangle, without a triangulation of its own,
    so such a face counts as one. A face that does carry a triangulation counts all of it.
    """
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    total = 0
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        tri = BRep_Tool.Triangulation_s(TopoDS.Face_s(exp.Current()), TopLoc_Location())
        total += 1 if tri is None else tri.NbTriangles()
        exp.Next()
    return total


# ---------------------------------------------------------------------------
# IGES unit extraction
# ---------------------------------------------------------------------------

def _parse_iges_units(path: Path) -> tuple[str, float]:
    """Read the IGES Global Section to extract the length unit."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
        # IGES Global Section: parameter 15 is unit flag, 16 is unit name
        # Format: fixed 72-char columns, section ID 'G' in col 73
        global_lines = [l[:72] for l in text.splitlines() if len(l) > 72 and l[72] == "G"]
        global_section = "".join(global_lines).replace("\n", "")
        params = global_section.split(",")
        # Parameter 15 (0-indexed: 14) is the unit flag
        if len(params) > 14:
            unit_flag = params[14].strip().strip(";")
            _iges_unit_map = {
                "1": ("inch", 25.4), "2": ("mm", 1.0), "3": ("ft", 304.8),
                "4": ("mi", 1_609_344.0), "5": ("m", 1000.0), "6": ("km", 1_000_000.0),
                "7": ("mil", 0.0254), "8": ("µm", 0.001), "9": ("cm", 10.0),
                "10": ("µin", 0.0000254),
            }
            if unit_flag in _iges_unit_map:
                return _iges_unit_map[unit_flag]
    except Exception:
        pass
    return "mm", 1.0


# ---------------------------------------------------------------------------
# STEP metadata parsing
# ---------------------------------------------------------------------------

def _parse_step_metadata(path: Path) -> PartMetadata:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return PartMetadata()

    meta = PartMetadata()
    meta.schema = _parse_schema(text)
    meta.originating_system = _parse_originating_system(text)
    meta.description = _parse_description(text)
    meta.components = _parse_components(text)
    meta.project = _parse_project(text)
    meta.file_units, to_mm = _parse_units(text)

    if _is_ap242(meta.schema):
        meta.gdt_annotations = _parse_gdt_ap242(text, to_mm)

    return meta


def _is_ap242(schema: str) -> bool:
    s = schema.upper()
    return "AP242" in s or "242" in s


def _parse_schema(text: str) -> str:
    m = re.search(r"FILE_SCHEMA\s*\(\s*\(\s*'([^']+)'", text, re.IGNORECASE)
    return m.group(1).split(";")[0].strip() if m else ""


def _parse_originating_system(text: str) -> str:
    m = re.search(r"ORIGINATING_SYSTEM\s*\(\s*'([^']*)'", text, re.IGNORECASE)
    if m:
        return m.group(1)
    # FILE_NAME(name, time_stamp, (author), (organization), preprocessor, originating_system,
    # authorisation) — the CAD path often wraps across lines, so match with DOTALL and take
    # the sixth quoted field rather than assuming a single line.
    block = re.search(r"FILE_NAME\s*\((.*?)\)\s*;", text, re.IGNORECASE | re.DOTALL)
    if block:
        fields = re.findall(r"'((?:[^']|'')*)'", block.group(1))
        if len(fields) >= 6:
            return fields[5].strip()
    return ""


def _decode_step_string(s: str) -> str:
    r"""Decode ISO 10303-21 character escapes so non-ASCII names read correctly.

    ``\X\E1`` is one byte; ``\X2\1EA1...\X0\`` is a run of UTF-16 code units.
    Vietnamese, Japanese and German part names all arrive this way.
    """
    def _utf16(m):
        hexrun = m.group(1)
        try:
            return "".join(chr(int(hexrun[i:i + 4], 16)) for i in range(0, len(hexrun), 4))
        except ValueError:
            return m.group(0)

    s = re.sub(r"\\X2\\((?:[0-9A-Fa-f]{4})+)\\X0\\", _utf16, s)
    s = re.sub(r"\\X\\([0-9A-Fa-f]{2})", lambda m: chr(int(m.group(1), 16)), s)
    s = re.sub(r"\\S\\(.)", lambda m: m.group(1), s)        # ISO 8859 shift
    return s.replace("''", "'")


# Component names that carry no information about the design.
_GENERIC_COMPONENT_NAMES = {
    "", "part", "part1", "assembly", "assembly1", "product", "component",
    "unknown", "none", "solid", "body", "shape", "model", "default",
}


def _parse_components(text: str, limit: int = 400) -> list[str]:
    """Assembly component names from STEP ``PRODUCT`` entities.

    For an assembly these are the single richest clue to what the model is looking at:
    catalog parts arrive as their real order codes (``Belt S5M-300``, ``ISO 4762 - M8 x 20``,
    ``DIN 625 T1 - 6205``), which say far more about function than the geometry alone.
    Returned in first-seen order, de-duplicated case-insensitively.
    """
    seen: dict[str, str] = {}
    for m in re.finditer(r"PRODUCT\s*\(\s*'((?:[^']|'')*)'", text, re.IGNORECASE):
        name = _decode_step_string(re.sub(r"[\r\n]+", "", m.group(1))).strip()
        if not name or name.lower() in _GENERIC_COMPONENT_NAMES:
            continue
        key = name.lower()
        if key not in seen:
            seen[key] = name
            if len(seen) >= limit:
                break
    return list(seen.values())


def _parse_project(text: str) -> str:
    """Design/project name from the FILE_NAME path — often the only plain-language
    description of what the assembly is for. Returns the deepest meaningful folder."""
    block = re.search(r"FILE_NAME\s*\((.*?)\)\s*;", text, re.IGNORECASE | re.DOTALL)
    if not block:
        return ""
    fields = re.findall(r"'((?:[^']|'')*)'", block.group(1))
    if not fields:
        return ""
    # STEP writers wrap long strings across lines. Drop only the newline itself — any
    # leading space on the continuation line is real data (it separates words).
    path = _decode_step_string(re.sub(r"[\r\n]+", "", fields[0])).strip()
    if not path:
        return ""
    parts = [p for p in re.split(r"[\\/]+", path) if p.strip()]
    if len(parts) < 2:
        return ""
    folder = parts[-2].strip()
    # Skip drive letters and folders that are just a date or a number.
    if len(folder) <= 2 or re.fullmatch(r"[\d.]+", folder):
        return ""
    return folder


def _parse_description(text: str) -> str:
    m = re.search(r"FILE_DESCRIPTION\s*\(\s*\(\s*'([^']*)'", text, re.IGNORECASE)
    return m.group(1) if m else ""


# ---------------------------------------------------------------------------
# Unit extraction (STEP)
# ---------------------------------------------------------------------------

_SI_PREFIX_SCALE = {
    ".ATTO.": 1e-18, ".FEMTO.": 1e-15, ".PICO.": 1e-12, ".NANO.": 1e-9,
    ".MICRO.": 1e-6, ".MILLI.": 1e-3, ".CENTI.": 1e-2, ".DECI.": 1e-1,
    "$": 1.0, "": 1.0,
    ".DECA.": 1e1, ".HECTO.": 1e2, ".KILO.": 1e3, ".MEGA.": 1e6, ".GIGA.": 1e9,
}

_SI_BASE_LENGTH = {".METRE.": (1000.0, "m")}

_NAMED_UNIT_MM = {
    "INCH": (25.4, "inch"), "IN": (25.4, "inch"), '"': (25.4, "inch"),
    "FOOT": (304.8, "foot"), "FT": (304.8, "foot"),
    "YARD": (914.4, "yard"), "MILE": (1_609_344.0, "mile"),
    "MM": (1.0, "mm"), "MILLIMETER": (1.0, "mm"), "MILLIMETRE": (1.0, "mm"),
    "CM": (10.0, "cm"), "CENTIMETER": (10.0, "cm"), "CENTIMETRE": (10.0, "cm"),
    "M": (1000.0, "m"), "METER": (1000.0, "m"), "METRE": (1000.0, "m"),
}


def _parse_units(text: str) -> tuple[str, float]:
    # The length unit the geometry is said to be in. An inch is defined from the millimetre, so a
    # file in inches has both, and only the one named here counts.
    lengths = {m[1]: m[2] for m in re.finditer(r"(#\d+)\s*=\s*\(([^;]*?\bLENGTH_UNIT\s*\(\s*\)[^;]*?)\)\s*;", text, re.IGNORECASE)}
    for used in re.finditer(r"GLOBAL_UNIT_ASSIGNED_CONTEXT\s*\(\s*\(([^)]*)\)", text, re.IGNORECASE):
        for ref in re.findall(r"#\d+", used[1]):
            if ref not in lengths:
                continue
            if m := re.search(r"CONVERSION_BASED_UNIT\s*\(\s*'([^']+)'", lengths[ref], re.IGNORECASE):
                for key, (mm_val, short) in _NAMED_UNIT_MM.items():
                    if key in m[1].upper():
                        return short, mm_val
            if m := re.search(r"SI_UNIT\s*\(\s*([^,)]*)\s*,\s*([^)]*)\s*\)", lengths[ref], re.IGNORECASE):
                return _si_decode(m[1].strip(), m[2].strip())

    # Compound entity form: LENGTH_UNIT() ... SI_UNIT(.PREFIX.,.UNIT.)
    m = re.search(
        r"LENGTH_UNIT\s*\(\s*\).*?SI_UNIT\s*\(\s*([^,)]*)\s*,\s*([^)]*)\s*\)",
        text, re.DOTALL | re.IGNORECASE,
    )
    if m:
        return _si_decode(m.group(1).strip(), m.group(2).strip())

    # Bare SI_UNIT with a length unit name
    for m in re.finditer(r"SI_UNIT\s*\(\s*([^,)]*)\s*,\s*([^)]*)\s*\)", text, re.IGNORECASE):
        prefix, unit = m.group(1).strip(), m.group(2).strip()
        if unit in _SI_BASE_LENGTH:
            return _si_decode(prefix, unit)

    # CONVERSION_BASED_UNIT('name', ...)
    m = re.search(r"CONVERSION_BASED_UNIT\s*\(\s*'([^']+)'", text, re.IGNORECASE)
    if m:
        name = m.group(1).upper().strip()
        for key, (mm_val, short) in _NAMED_UNIT_MM.items():
            if key in name:
                return short, mm_val

    return "mm", 1.0


def _si_decode(prefix: str, unit: str) -> tuple[str, float]:
    base_mm, base_short = _SI_BASE_LENGTH.get(unit, (1000.0, "m"))
    scale_to_mm = base_mm * _SI_PREFIX_SCALE.get(prefix, 1.0)

    if base_short == "m":
        short = {
            ".MILLI.": "mm", ".CENTI.": "cm", ".DECI.": "dm",
            ".KILO.": "km", "$": "m", "": "m",
        }.get(prefix, f"{prefix}m")
        return short, scale_to_mm
    return base_short, scale_to_mm


# ---------------------------------------------------------------------------
# AP242 GD&T parser
# ---------------------------------------------------------------------------

_GDT_SYMBOLS: dict[str, str] = {
    "FLATNESS_TOLERANCE": "⏥",
    "STRAIGHTNESS_TOLERANCE": "—",
    "CIRCULARITY_TOLERANCE": "○",
    "CYLINDRICITY_TOLERANCE": "⌭",
    "PROFILE_OF_A_LINE_TOLERANCE": "⌒",
    "PROFILE_OF_A_SURFACE_TOLERANCE": "⌓",
    "PERPENDICULARITY_TOLERANCE": "⊥",
    "ANGULARITY_TOLERANCE": "∠",
    "PARALLELISM_TOLERANCE": "∥",
    "POSITION_TOLERANCE": "⊕",
    "CONCENTRICITY_TOLERANCE": "◎",
    "SYMMETRY_TOLERANCE": "≡",
    "CIRCULAR_RUNOUT_TOLERANCE": "↗",
    "TOTAL_RUNOUT_TOLERANCE": "⟳",
}


def _parse_gdt_ap242(text: str, to_mm: float = 1.0) -> list[GDTAnnotation]:
    """The tolerances in a file, in millimetres like the geometry they belong to."""
    entity_map = _build_entity_map(text)
    annotations: list[GDTAnnotation] = []
    annotations.extend(_extract_plus_minus(entity_map, to_mm))
    annotations.extend(_extract_geometric_tolerances(entity_map, to_mm))
    return annotations


def _build_entity_map(text: str) -> dict[int, tuple[str, str]]:
    entity_map: dict[int, tuple[str, str]] = {}
    for line in text.splitlines():
        line = line.strip()
        m = re.match(r"#(\d+)\s*=\s*([A-Z_]+)\s*\((.*)\)\s*;?\s*$", line, re.IGNORECASE)
        if m:
            entity_map[int(m.group(1))] = (m.group(2).upper(), m.group(3))
    return entity_map


def _extract_plus_minus(entity_map: dict, to_mm: float) -> list[GDTAnnotation]:
    annotations = []
    for eid, (ename, args) in entity_map.items():
        if ename != "PLUS_MINUS_TOLERANCE":
            continue
        refs = [int(r) for r in re.findall(r"#(\d+)", args)]
        lower = upper = None
        for ref_id in refs:
            ref_name, ref_args = entity_map.get(ref_id, ("", ""))
            if ref_name == "TOLERANCE_VALUE":
                nums = re.findall(r"[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?", ref_args)
                if len(nums) >= 2:
                    lower, upper = float(nums[0]), float(nums[1])
                break
        if lower is None and upper is None:
            nums = re.findall(r"[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?", args)
            if nums:
                v = abs(float(nums[0]))
                lower, upper = -v, v
        if upper is not None:
            lower, upper = (None if v is None else round(v * to_mm, 6) for v in (lower, upper))
            sym = f"+{upper}/{lower}" if lower != -upper else f"±{upper}"
            tol = (abs(lower or 0) + abs(upper)) / 2
            annotations.append(GDTAnnotation(
                annotation_type="DIMENSIONAL", symbol=sym, gdt_type="PLUS_MINUS",
                tolerance_value=tol, tolerance_lower=lower, tolerance_upper=upper,
                face_step_ids=_resolve_to_advanced_faces(refs, entity_map),
            ))
    return annotations


def _extract_geometric_tolerances(entity_map: dict, to_mm: float) -> list[GDTAnnotation]:
    annotations = []
    for eid, (ename, args) in entity_map.items():
        symbol = _GDT_SYMBOLS.get(ename)
        if symbol is None:
            continue
        gdt_type = ename.replace("_TOLERANCE", "")
        refs = [int(r) for r in re.findall(r"#(\d+)", args)]
        nums = re.findall(r"[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?", args)
        tol_value = float(nums[0]) if nums else None
        for ref_id in refs:
            ref_name, ref_args = entity_map.get(ref_id, ("", ""))
            if ref_name in ("MEASURE_WITH_UNIT", "LENGTH_MEASURE_WITH_UNIT"):
                sub_nums = re.findall(r"[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?", ref_args)
                if sub_nums:
                    tol_value = float(sub_nums[0])
                    break
        if tol_value is not None:
            tol_value = round(tol_value * to_mm, 6)
        datum_refs = _resolve_datum_refs(refs, entity_map)
        face_ids = _resolve_to_advanced_faces(refs, entity_map)
        sym_str = f"{symbol}{tol_value}" if tol_value is not None else symbol
        if datum_refs:
            sym_str += " |" + "|".join(datum_refs) + "|"
        annotations.append(GDTAnnotation(
            annotation_type="GEOMETRIC", symbol=sym_str, gdt_type=gdt_type,
            tolerance_value=tol_value, datum_refs=datum_refs, face_step_ids=face_ids,
        ))
    return annotations


def _resolve_to_advanced_faces(
    ref_ids: list[int], entity_map: dict, max_depth: int = 5,
) -> list[int]:
    found: list[int] = []
    visited: set[int] = set()

    def follow(eid: int, depth: int) -> None:
        if depth > max_depth or eid in visited:
            return
        visited.add(eid)
        entry = entity_map.get(eid)
        if not entry:
            return
        ename, eargs = entry
        if ename == "ADVANCED_FACE":
            found.append(eid)
            return
        for sub in re.findall(r"#(\d+)", eargs):
            follow(int(sub), depth + 1)

    for r in ref_ids:
        follow(r, 0)
    return found


def _resolve_datum_refs(ref_ids: list[int], entity_map: dict) -> list[str]:
    labels: list[str] = []
    for rid in ref_ids:
        entry = entity_map.get(rid)
        if not entry:
            continue
        ename, eargs = entry
        if ename in (
            "DATUM", "DATUM_REFERENCE", "DATUM_REFERENCE_COMPARTMENT",
            "DATUM_REFERENCE_ELEMENT", "DATUM_FEATURE",
        ):
            m = re.search(r"'([A-Za-z0-9_]{1,4})'", eargs)
            if m:
                labels.append(m.group(1))
    return labels
