"""Assembly structure: which named component each face belongs to.

A STEP assembly names its parts. Catalog components arrive as real order codes
(``Belt S5M-300``, ``DIN 625 T1 - 6205``, ``ISO 4762 - M8 x 20``) and those names say
more about what a machine *does* than the geometry alone ever will. Without this module
cadvert sees 4,322 anonymous faces and, separately, a list of names; with it, every face
belongs to a named part, quantities are known, and questions like "what do the screws
weigh" become arithmetic over measured geometry instead of guesswork.

The structure is read with OpenCASCADE's XDE reader (``STEPCAFControl_Reader``), which
returns the same shapes as the plain reader *plus* the product tree. Everything here is
already inside the ``cadquery-ocp`` wheel, so this costs no extra install size.

One rule matters: face indices are only comparable when they come from the *same* loaded
shape. The plain and XDE readers build disjoint shape trees, so a mapping built against
one is meaningless against the other. :func:`extract_assembly` therefore takes the very
shape the rest of the pipeline uses and indexes faces exactly the way ``topology.py``
does — ``TopExp.MapShapes_s`` over ``TopAbs_FACE`` — so the IDs line up by construction.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Optional

__all__ = [
    "ComponentInstance", "AssemblyInfo", "StepStructure",
    "extract_assembly", "read_step_with_structure", "components_summary", "fill_colors",
]

# What parts are drawn in when nothing says otherwise: told apart from each other and from the
# greys of steel hardware, and readable on white and on near-black.
PALETTE = (
    "#6a93bf", "#c48a58", "#8bab6b", "#a87bb5", "#d6b558", "#4f9f99", "#bb636b", "#5f6bab", "#d79db8", "#647d42",
    "#8b6748", "#7fbfb5", "#b7a6e3", "#d8a388", "#3f7f63", "#a34f86", "#a8a35a", "#7a5a96", "#77b6dd",
)
_CLEAR, _CLEAR_BESIDE = 20.0, 25.0      # how different two parts' colours should be; two in a row


def fill_colors(given: list[str]) -> list[str]:
    """A colour for every distinct part: *given* in parts-list order, with a colour from the
    palette wherever it is "".

    Each is the first of the palette that is clearly different from every other colour in the
    list, and above all from the parts listed next to it. When there are more parts than the
    palette has colours, the least used come round again."""
    import numpy as np

    out = list(given)
    shades = {c: _shade(c) for c in [*PALETTE, *filter(None, given)]}
    used = Counter(filter(None, given))

    def apart(color: str, others, enough: float) -> float:
        others = np.array([shades[o] for o in others])
        return min(1.0, float(np.linalg.norm(others - shades[color], axis=1).min()) / enough) if len(others) else 1.0

    for k, color in enumerate(out):
        if color:
            continue
        beside = [c for c in out[max(0, k - 2):k + 3] if c]
        out[k] = max(PALETTE, key=lambda c: (round(apart(c, used, _CLEAR) + 2 * apart(c, beside, _CLEAR_BESIDE), 3),
                                             -used[c]))
        used[out[k]] += 1
    return out


def _shade(color: str) -> list[float]:
    """A "#rrggbb" colour as CIE L*a*b*, where distance is how different two colours look."""
    r, g, b = (v / 3294.6 if v <= 10 else ((v / 255 + 0.055) / 1.055) ** 2.4 for v in bytes.fromhex(color[1:]))
    x, y, z = (v ** (1 / 3) if v > 0.008856 else 7.787 * v + 16 / 116 for v in (
        (0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.9505, 0.2126 * r + 0.7152 * g + 0.0722 * b,
        (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.089))
    return [116 * y - 16, 500 * (x - y), 200 * (y - z)]


# CAD translators stamp their own name on a shape that had none. Surfacing
# "Open CASCADE STEP translator 7.9 1" as a component would be worse than saying nothing.
_PLACEHOLDER_PATTERNS = (
    "step translator", "iges translator", "open cascade", "opencascade",
    "shape", "compound", "solid", "unnamed", "product", "part", "assembly",
)


def _is_placeholder_name(name: str) -> bool:
    n = (name or "").strip().lower()
    if not n:
        return True
    if any(p in n for p in _PLACEHOLDER_PATTERNS):
        # "Belt S5M-300" must survive; only reject when the name is *mostly* boilerplate.
        stripped = n
        for p in _PLACEHOLDER_PATTERNS:
            stripped = stripped.replace(p, "")
        return len(stripped.strip(" -_.0123456789")) == 0
    return False


@dataclass
class ComponentInstance:
    """One *occurrence* of a part. Four identical shafts are four instances."""

    index: int                      # 0-based, unique per occurrence
    name: str                       # as written in the CAD file
    path: tuple[str, ...] = ()      # enclosing sub-assemblies, outermost first
    face_ids: list[int] = field(default_factory=list)   # 1-based, matches TopologyGraph
    volume: float = 0.0             # mm³ of the modelled solid
    bbox: Optional[dict] = None     # {"X": (min,max), ...}
    color: str = ""                 # "#rrggbb" if the file gives the part a colour
    material: str = ""              # the material's name, if the file has one

    @property
    def location(self) -> str:
        return " / ".join(self.path) if self.path else "(top level)"


@dataclass
class AssemblyInfo:
    """The product tree of one file, plus the face → component mapping."""

    instances: list[ComponentInstance] = field(default_factory=list)
    face_owner: dict[int, int] = field(default_factory=dict)   # face id → instance index
    root_name: str = ""
    # The XDE document the structure was read from: what writes the assembly out again with its
    # tree, names and colours.
    document: Any = field(default=None, repr=False, compare=False)

    # ── convenience ───────────────────────────────────────────────────────────
    def __bool__(self) -> bool:
        return bool(self.instances)

    @property
    def instance_count(self) -> int:
        return len(self.instances)

    @property
    def part_count(self) -> int:
        return len({i.name for i in self.instances})

    def owner_of_face(self, face_id: int) -> Optional[ComponentInstance]:
        idx = self.face_owner.get(face_id)
        return self.instances[idx] if idx is not None else None

    def owner_of_faces(self, face_ids) -> Optional[ComponentInstance]:
        """The component a feature belongs to — the one owning most of its faces."""
        votes = Counter(
            self.face_owner[f] for f in face_ids or () if f in self.face_owner
        )
        if not votes:
            return None
        return self.instances[votes.most_common(1)[0][0]]

    def colors(self) -> list[str]:
        """A colour for every instance, as "#rrggbb": the file's own, or one from the palette,
        where every copy of a part gets the same one."""
        parts: dict[str, str] = {}
        for inst in self.instances:
            parts[inst.name] = parts.get(inst.name) or inst.color
        parts = dict(zip(parts, fill_colors(list(parts.values()))))
        return [inst.color or parts[inst.name] for inst in self.instances]

    def bill_of_materials(self) -> list[dict]:
        """One row per distinct part name, quantity first.

        ``volume_each`` is the modelled solid volume of one instance, so a mass follows
        from any density the caller supplies. Threads are usually not modelled on
        fasteners, which makes such a mass a slight over-estimate — state that when
        quoting.
        """
        from collections import defaultdict

        rows: dict[str, dict] = defaultdict(
            lambda: {"name": "", "quantity": 0, "faces_each": 0, "volume_each": 0.0,
                     "locations": set(), "material": ""}
        )
        for inst in self.instances:
            r = rows[inst.name]
            r["name"] = inst.name
            r["quantity"] += 1
            r["faces_each"] = max(r["faces_each"], len(inst.face_ids))
            r["volume_each"] = max(r["volume_each"], inst.volume)
            r["locations"].add(inst.location)
            r["material"] = r["material"] or inst.material
        out = []
        for r in rows.values():
            r["locations"] = sorted(r["locations"])
            r["volume_total"] = r["volume_each"] * r["quantity"]
            out.append(r)
        out.sort(key=lambda r: (-r["quantity"], r["name"]))
        return out


def components_summary(assembly: Optional[AssemblyInfo], looks: dict | None = None) -> list[dict]:
    """The distinct parts of an assembly, in the order they first appear, as the apps list them:
    ``[{"name", "quantity", "color", "material"}]``, without a colour or material nobody gave.

    *looks* is ``{part name: {"color", "material"}}`` for an assembly made here, and wins over
    what the file says.
    """
    rows: dict[str, dict] = {}
    for inst in assembly.instances if assembly else ():
        row = rows.setdefault(inst.name, {"name": inst.name, "quantity": 0})
        row["quantity"] += 1
        given = (looks or {}).get(inst.name) or {}
        for key in ("color", "material"):
            value = given.get(key) or getattr(inst, key)
            if value and key not in row:
                row[key] = value
    return list(rows.values())


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

@dataclass
class StepStructure:
    """Shape plus product tree from one XDE read.

    The document must outlive the shape tool — OpenCASCADE's tool borrows it rather than
    owning it — so all three are held together here instead of being returned loose.
    """

    shape: Any = None
    shape_tool: Any = None
    document: Any = field(default=None, repr=False)

    def __bool__(self) -> bool:
        return self.shape is not None and self.shape_tool is not None


def read_step_with_structure(path) -> StepStructure:
    """Read a STEP file with the XDE reader.

    Returns an empty :class:`StepStructure` when the file has no usable product
    structure; the plain reader then remains the source of truth for the geometry.
    """
    from OCP.STEPCAFControl import STEPCAFControl_Reader
    from OCP.TDocStd import TDocStd_Document
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.XCAFDoc import XCAFDoc_DocumentTool
    from OCP.TDF import TDF_LabelSequence
    from OCP.IFSelect import IFSelect_RetDone

    doc = TDocStd_Document(TCollection_ExtendedString("cadvert"))
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    reader.SetColorMode(True)
    reader.SetLayerMode(False)
    reader.SetMatMode(True)
    if reader.ReadFile(str(path)) != IFSelect_RetDone:
        return StepStructure()
    if not reader.Transfer(doc):
        return StepStructure()

    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    roots = TDF_LabelSequence()
    tool.GetFreeShapes(roots)
    if roots.Length() == 0:
        return StepStructure()

    if roots.Length() == 1:
        shape = tool.GetShape_s(roots.Value(1))
    else:                                    # several roots — compound them
        from OCP.BRep import BRep_Builder
        from OCP.TopoDS import TopoDS_Compound
        builder = BRep_Builder()
        shape = TopoDS_Compound()
        builder.MakeCompound(shape)
        for i in range(1, roots.Length() + 1):
            builder.Add(shape, tool.GetShape_s(roots.Value(i)))
    return StepStructure(shape=shape, shape_tool=tool, document=doc)


def _color(label) -> str:
    """The surface colour a label carries itself, as "#rrggbb", or ""."""
    from OCP.Quantity import Quantity_Color
    from OCP.XCAFDoc import XCAFDoc_ColorGen, XCAFDoc_ColorSurf, XCAFDoc_ColorTool

    color = Quantity_Color()
    if (XCAFDoc_ColorTool.GetColor_s(label, XCAFDoc_ColorSurf, color)
            or XCAFDoc_ColorTool.GetColor_s(label, XCAFDoc_ColorGen, color)):
        return Quantity_Color.ColorToHex_s(color, True).ToCString().lower()
    return ""


def _part_look(label) -> tuple[str, str]:
    """A part's (colour, material): its own, unless its solids or most of its faces have theirs;
    then the one most of those have."""
    from OCP.TopAbs import TopAbs_FACE
    from OCP.XCAFDoc import XCAFDoc_ShapeTool

    color, material = _color(label), _material(label)
    colors, materials, faces = Counter(), Counter(), 0
    for piece in _pieces(label):
        if c := _color(piece):
            colors[c] += 1
            shape = XCAFDoc_ShapeTool.GetShape_s(piece)
            faces += not shape.IsNull() and shape.ShapeType() == TopAbs_FACE
        if not material and (m := _material(piece)):
            materials[m] += 1
    if colors and (not color or faces and 2 * faces > _count_faces(XCAFDoc_ShapeTool.GetShape_s(label))):
        color = colors.most_common(1)[0][0]
    return color, material or (materials.most_common(1)[0][0] if materials else "")


def _count_faces(shape) -> int:
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer

    n, it = 0, TopExp_Explorer(shape, TopAbs_FACE)
    while it.More():
        n += 1
        it.Next()
    return n


def _pieces(label, most: int = 2000):
    """The labels of the solids and faces of a part that carry something of their own."""
    from OCP.TDF import TDF_LabelSequence
    from OCP.XCAFDoc import XCAFDoc_ShapeTool

    pieces = TDF_LabelSequence()
    XCAFDoc_ShapeTool.GetSubShapes_s(label, pieces)
    for i in range(1, min(pieces.Length(), most) + 1):
        yield pieces.Value(i)


def _material(label) -> str:
    """The name of the material a part refers to, or "".

    Read by walking the label's attributes: asking for a tree node by its ID crashes inside OCP.
    """
    from OCP.TDataStd import TDataStd_TreeNode
    from OCP.TDF import TDF_AttributeIterator
    from OCP.XCAFDoc import XCAFDoc, XCAFDoc_Material

    link = XCAFDoc.MaterialRefGUID_s()
    if not label.IsAttribute(link):
        return ""

    def attributes(of, kind):
        it = TDF_AttributeIterator(of)
        while it.More():
            if isinstance(it.Value(), kind):
                yield it.Value()
            it.Next()

    for node in attributes(label, TDataStd_TreeNode):
        if node.ID().IsSame(link) and node.HasFather():
            for material in attributes(node.Father().Label(), XCAFDoc_Material):
                if material.GetName() is not None:
                    return str(material.GetName().ToCString()).strip()
    return ""


def extract_assembly(shape, shape_tool, *, measure: bool = True,
                     max_instances: int = 20000) -> AssemblyInfo:
    """Map every face of ``shape`` to the named component that owns it.

    ``shape`` must be the shape returned alongside ``shape_tool`` by
    :func:`read_step_with_structure`; face IDs are only meaningful within one load.
    Set ``measure=False`` to skip per-part volume when only names are wanted.
    """
    from OCP.XCAFDoc import XCAFDoc_ShapeTool
    from OCP.TDF import TDF_LabelSequence, TDF_Label
    from OCP.TDataStd import TDataStd_Name
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopTools import TopTools_IndexedMapOfShape
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp, TopExp_Explorer

    info = AssemblyInfo()
    if shape is None or shape_tool is None:
        return info

    # Index faces exactly as topology.py does, so IDs agree.
    fmap = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, TopAbs_FACE, fmap)

    def label_name(label) -> str:
        attr = TDataStd_Name()
        if label.FindAttribute(TDataStd_Name.GetID_s(), attr):
            name = str(attr.Get().ToExtString()).strip()
            return "" if _is_placeholder_name(name) else name
        return ""

    looks: dict[int, tuple[str, str]] = {}           # master label tag → (colour, material)

    def look(target, comp) -> tuple[str, str]:
        """A colour given to this occurrence, else the part's own."""
        tag = target.Tag()
        if tag not in looks:
            looks[tag] = _part_look(target)
        color, material = looks[tag]
        return _color(comp) or color, material

    measured: dict[str, tuple[float, dict]] = {}     # master label tag → (volume, bbox)

    def measure_master(label) -> tuple[float, Optional[dict]]:
        if not measure:
            return 0.0, None
        tag = label.Tag()
        key = f"{tag}"
        if key in measured:
            return measured[key]
        try:
            from .utils import extent, volume_properties

            master = XCAFDoc_ShapeTool.GetShape_s(label)
            if master is None or master.IsNull():
                return 0.0, None
            vol = abs(volume_properties(master).Mass())
            bbox = extent(master)
            measured[key] = (vol, bbox)
            return vol, bbox
        except Exception:
            measured[key] = (0.0, None)
            return 0.0, None

    def attribute(instance: ComponentInstance, located_shape) -> None:
        if located_shape is None or located_shape.IsNull():
            return
        exp = TopExp_Explorer(located_shape, TopAbs_FACE)
        while exp.More():
            idx = fmap.FindIndex(exp.Current())
            if idx > 0 and idx not in info.face_owner:
                info.face_owner[idx] = instance.index
                instance.face_ids.append(idx)
            exp.Next()

    def walk(label, loc, path: tuple[str, ...]) -> None:
        if len(info.instances) >= max_instances:
            return
        children = TDF_LabelSequence()
        XCAFDoc_ShapeTool.GetComponents_s(label, children)
        for i in range(1, children.Length() + 1):
            comp = children.Value(i)
            # Compose this occurrence's placement with everything above it. Skipping
            # this is the classic bug: nested instances then fail to match any face.
            comp_loc = loc * XCAFDoc_ShapeTool.GetLocation_s(comp)
            referred = TDF_Label()
            target = referred if XCAFDoc_ShapeTool.GetReferredShape_s(comp, referred) else comp
            name = label_name(target) or label_name(comp) or "unnamed"

            if XCAFDoc_ShapeTool.IsAssembly_s(target):
                walk(target, comp_loc, path + (name,))
                continue

            vol, bbox = measure_master(target)
            color, material = look(target, comp)
            inst = ComponentInstance(index=len(info.instances), name=name, path=path,
                                     volume=vol, bbox=bbox, color=color, material=material)
            info.instances.append(inst)
            try:
                placed = XCAFDoc_ShapeTool.GetShape_s(target).Moved(comp_loc)
            except Exception:
                continue
            attribute(inst, placed)

    roots = TDF_LabelSequence()
    shape_tool.GetFreeShapes(roots)
    for i in range(1, roots.Length() + 1):
        root = roots.Value(i)
        info.root_name = info.root_name or label_name(root)
        if XCAFDoc_ShapeTool.IsAssembly_s(root):
            walk(root, TopLoc_Location(), ())
        else:
            # A single part: one instance covering everything.
            vol, bbox = measure_master(root)
            color, material = look(root, root)
            inst = ComponentInstance(index=len(info.instances), name=label_name(root) or "",
                                     volume=vol, bbox=bbox, color=color, material=material)
            info.instances.append(inst)
            attribute(inst, XCAFDoc_ShapeTool.GetShape_s(root))

    # An instance that matched no face is noise from an empty or failed placement.
    info.instances = [i for i in info.instances if i.face_ids]
    # A lone unnamed instance tells the reader nothing; treat it as "no structure".
    if len(info.instances) <= 1 and not any(i.name for i in info.instances):
        return AssemblyInfo()
    for new_index, inst in enumerate(info.instances):
        if inst.index != new_index:
            for f in inst.face_ids:
                info.face_owner[f] = new_index
            inst.index = new_index
    from OCP.TDocStd import TDocStd_Document
    info.document = TDocStd_Document.Get_s(shape_tool.Label())
    return info
