"""Drawings from a description: a JSON recipe drawn as a DXF file.

The 2D counterpart of build.py. The model writes a recipe — layers, then steps such as
line, rect, circle, wall, text, dimension and sheet — and this turns it into a DXF document
that AutoCAD, BricsCAD, DraftSight, LibreCAD or any CAD program opens (and saves as DWG).
As with parts, nothing the model writes runs as code: every step is checked against a fixed
vocabulary, and a step that can't be drawn is named with the reason.

    recipe = {"name": "Gasket", "units": "mm", "steps": [
        {"op": "rect", "center": [0, 0], "size": [120, 80], "corner_radius": 8},
        {"op": "circle", "center": [-50, -30], "diameter": 6.6, "center_mark": True,
         "pattern": {"type": "linear", "direction": [1, 0], "count": 3, "spacing": 50}},
        {"op": "dimension", "from": [-60, -40], "to": [60, -40], "offset": -10},
    ]}
    drawing = build_drawing(recipe)
    write_dxf(drawing.doc, "gasket.dxf")

Sizes that should read the same on paper whatever the drawing's scale — text, arrows, dash
lengths, hatch spacing — are worked out at the end from the sheet's scale, or from the
drawing's size when it has no sheet, so a 100 mm gasket and a 20 m floor plan both come out
legible. ``drawing_preview`` flattens a document into the vector JSON the app's 2D view
draws; ``drawing_svg`` writes it as an SVG.

Requires ezdxf (the ``dxf`` extra).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

from .build import RecipeError, _label, _number

MAX_STEPS = 300
MAX_COPIES = 500           # entities one step may make through its pattern
MAX_COORD = 1e7            # drawing units; anything bigger is a typo
MIN_SIZE = 1e-6
MAX_TEXT = 1000            # characters in one text

# unit → ($INSUNITS code, millimetres per unit)
_UNITS = {"mm": (4, 1.0), "cm": (5, 10.0), "m": (6, 1000.0), "in": (1, 25.4), "ft": (2, 304.8)}

_ACI = {"red": 1, "yellow": 2, "green": 3, "cyan": 4, "blue": 5, "magenta": 6, "white": 7,
        "black": 7, "gray": 8, "grey": 8, "light_gray": 9, "light_grey": 9, "orange": 30,
        "bylayer": 256}
_LINETYPES = {"continuous": "Continuous", "solid": "Continuous", "dashed": "DASHED",
              "hidden": "HIDDEN", "center": "CENTER", "centre": "CENTER", "phantom": "PHANTOM",
              "dot": "DOT", "dotted": "DOT", "dashdot": "DASHDOT", "dash_dot": "DASHDOT",
              "divide": "DIVIDE"}
# DXF lineweights, hundredths of a millimetre
_LINEWEIGHTS = (0, 5, 9, 13, 15, 18, 20, 25, 30, 35, 40, 50, 53, 60, 70, 80, 90, 100, 106,
                120, 140, 158, 200, 211)
# Layers the drawing uses on its own, unless the recipe declares them differently.
_STANDARD_LAYERS = {
    "DIMENSIONS": {"color": 7},
    "TEXT":       {"color": 7},
    "CENTER":     {"color": 1, "linetype": "center", "lineweight": 0.18},
    "HIDDEN":     {"color": 7, "linetype": "hidden"},
    "HATCH":      {"color": 8, "lineweight": 0.13},
    "BORDER":     {"color": 7, "lineweight": 0.5},
    "TITLE":      {"color": 7},
}

# Paper sizes, landscape, in millimetres.
_SHEETS = {
    "A0": (1189, 841), "A1": (841, 594), "A2": (594, 420), "A3": (420, 297), "A4": (297, 210),
    "LETTER": (279.4, 215.9), "LEGAL": (355.6, 215.9), "TABLOID": (431.8, 279.4),
    "ANSI_A": (279.4, 215.9), "ANSI_B": (431.8, 279.4), "ANSI_C": (558.8, 431.8),
    "ANSI_D": (863.6, 558.8), "ANSI_E": (1117.6, 863.6),
    "ARCH_A": (304.8, 228.6), "ARCH_B": (457.2, 304.8), "ARCH_C": (609.6, 457.2),
    "ARCH_D": (914.4, 609.6), "ARCH_E": (1219.2, 914.4),
}
# Scales tried, largest drawing first, when a sheet doesn't name one: (paper, real).
_SCALES = [(10, 1), (5, 1), (2, 1), (1, 1), (1, 2), (1, 5), (1, 10), (1, 20), (1, 25), (1, 50),
           (1, 100), (1, 200), (1, 250), (1, 500), (1, 1000), (1, 2000), (1, 2500), (1, 5000),
           (1, 10000), (1, 20000), (1, 50000)]
_MARGIN = 10.0             # paper mm between the paper's edge and the border
_TITLE_W, _TITLE_H = 180.0, 36.0
_TEXT_ON_PAPER = 3.5       # paper mm: notes and dimension text
_DASH_ON_PAPER = 4.0       # paper mm: one dash of a dashed line
_HATCH_ON_PAPER = 3.175    # paper mm between hatch lines (the patterns' own spacing)

_STYLE = {"layer", "color", "linetype", "lineweight"}
_COMMON = {"op", "id", "note"}
_COPY = {"pattern", "mirror"}
_CLOSED = {"hatch", "outline", "holes"}
_FIELDS = {
    "line":        {"from", "to"} | _STYLE | _COPY,
    "polyline":    {"points", "closed", "corner_radius"} | _CLOSED | _STYLE | _COPY,
    "rect":        {"corner", "center", "size", "corner_radius", "angle"} | _CLOSED | _STYLE | _COPY,
    "circle":      {"center", "diameter", "radius", "center_mark"} | _CLOSED | _STYLE | _COPY,
    "arc":         {"center", "radius", "diameter", "start_angle", "end_angle", "from", "through",
                    "to"} | _STYLE | _COPY,
    "ellipse":     {"center", "size", "angle", "hatch", "outline"} | _STYLE | _COPY,
    "slot":        {"center", "length", "width", "angle"} | _CLOSED | _STYLE | _COPY,
    "polygon":     {"center", "sides", "across_flats", "diameter", "angle"} | _CLOSED | _STYLE | _COPY,
    "wall":        {"points", "thickness", "closed", "justify", "hatch"} | _STYLE | _COPY,
    "text":        {"text", "at", "height", "align", "angle"} | _STYLE | _COPY,
    "leader":      {"points", "text", "height"} | _STYLE,
    "center_mark": {"center", "size"} | _STYLE | _COPY,
    "dimension":   {"type", "from", "to", "offset", "center", "radius", "diameter", "angle",
                    "text"} | {"layer", "color"},
    "sheet":       {"size", "orientation", "scale", "title", "number", "revision", "drawn_by",
                    "date", "company", "material"},
}
_HOLE_OPS = {"rect", "circle", "slot", "polygon", "polyline"}
_ALIGN = {
    "left": "LEFT", "center": "CENTER", "right": "RIGHT",
    "top_left": "TOP_LEFT", "top_center": "TOP_CENTER", "top_right": "TOP_RIGHT",
    "middle_left": "MIDDLE_LEFT", "middle_center": "MIDDLE_CENTER", "middle": "MIDDLE_CENTER",
    "middle_right": "MIDDLE_RIGHT", "bottom_left": "BOTTOM_LEFT", "bottom_center": "BOTTOM_CENTER",
    "bottom_right": "BOTTOM_RIGHT",
}
# MTEXT attachment points for the same names (baseline aligns attach at the bottom).
_ATTACH = {"left": 7, "center": 8, "right": 9, "top_left": 1, "top_center": 2, "top_right": 3,
           "middle_left": 4, "middle_center": 5, "middle": 5, "middle_right": 6,
           "bottom_left": 7, "bottom_center": 8, "bottom_right": 9}


@dataclass
class DrawingResult:
    doc: Any                                   # the ezdxf document
    name: str
    units: str
    warnings: list[str] = field(default_factory=list)
    steps: list[dict] = field(default_factory=list)   # what each step drew, and where
    extents: tuple[float, float, float, float] | None = None
    scale: str | None = None                   # "1:50" when the drawing is on a sheet
    sheet: str | None = None                   # "A3 landscape"
    paper: tuple[float, float] | None = None   # the sheet's width and height in millimetres
    entity_count: int = 0


def build_drawing(recipe: dict) -> DrawingResult:
    """Draw what a recipe describes. Raises RecipeError naming the step that failed."""
    import ezdxf

    if not isinstance(recipe, dict):
        raise RecipeError("The recipe must be a JSON object with a \"steps\" list")
    unknown = set(recipe) - {"name", "units", "text_height", "layers", "steps", "note",
                             "description"}
    if unknown:
        raise RecipeError(f"unknown recipe field(s) {', '.join(sorted(unknown))}; a recipe has "
                          "name, units, text_height, layers and steps")
    steps = recipe.get("steps")
    if not isinstance(steps, list) or not steps:
        raise RecipeError("The recipe needs a non-empty \"steps\" list")
    if len(steps) > MAX_STEPS:
        raise RecipeError(f"A recipe can have at most {MAX_STEPS} steps")
    units = str(recipe.get("units", "mm")).strip().lower()
    if units not in _UNITS:
        raise RecipeError(f"\"units\" must be one of {', '.join(_UNITS)}")
    name = str(recipe.get("name") or "Drawing").strip()[:80] or "Drawing"
    text_height = None
    if recipe.get("text_height") is not None:
        text_height = _positive(recipe, "text_height")

    code, mm_per_unit = _UNITS[units]
    doc = ezdxf.new("R2018", setup=True, units=code)
    doc.header["$MEASUREMENT"] = 0 if units in ("in", "ft") else 1
    doc.header["$PROJECTNAME"] = name
    d = _Drawing(doc, units, mm_per_unit, text_height)
    d.declare_layers(recipe.get("layers"))

    for i, step in enumerate(steps, start=1):
        label = _label(i, step)
        try:
            if not isinstance(step, dict):
                raise RecipeError("each step must be an object with an \"op\"")
            op = step.get("op")
            if op not in _FIELDS:
                raise RecipeError(f"unknown op {op!r}; use one of {', '.join(sorted(_FIELDS))}")
            bad = set(step) - _FIELDS[op] - _COMMON
            if bad:
                raise RecipeError(f"unknown field(s) {', '.join(sorted(bad))}; "
                                  f"{op} takes {', '.join(sorted(_FIELDS[op]))}")
            d.run(i, op, step)
        except RecipeError as exc:
            raise RecipeError(f"{label}: {exc}", step=i) from None
        except Exception as exc:          # ezdxf's own failures
            raise RecipeError(f"{label}: couldn't draw this step ({exc})", step=i) from None

    d.finish()
    return DrawingResult(doc=doc, name=name, units=units, warnings=d.warnings,
                         steps=d.step_summaries(), extents=d.extents, scale=d.scale_label,
                         sheet=d.sheet_label, paper=_sheet_size(d.sheet[1]) if d.sheet else None,
                         entity_count=len(doc.modelspace()))


def write_dxf(doc, path) -> None:
    doc.saveas(str(path))


class _Drawing:
    def __init__(self, doc, units: str, mm_per_unit: float, text_height: float | None):
        self.doc = doc
        self.msp = doc.modelspace()
        self.units = units
        self.mm_per_unit = mm_per_unit
        self.text_height = text_height        # None: worked out at the end
        self.warnings: list[str] = []
        self.made: dict[int, list] = {}       # step → entities it drew
        self.ops: dict[int, dict] = {}
        self.auto_text: list = []             # text whose height is set at the end
        self.explicit_text: list[float] = []          # heights the recipe gave
        self.hatches: list[tuple] = []                # (hatch, pattern, scale, angle), sized at the end
        self.dimensions: list[tuple[int, dict]] = []
        self.leaders: list[tuple[int, dict]] = []
        self.sheet: tuple[int, dict] | None = None
        self.extents = None
        self.scale_label = None
        self.sheet_label = None
        self._add_hidden_linetype()

    # ── layers and style ──────────────────────────────────────────────────────

    def declare_layers(self, layers) -> None:
        if layers is None:
            return
        if not isinstance(layers, list):
            raise RecipeError("\"layers\" must be a list of {\"name\", \"color\", \"linetype\", "
                              "\"lineweight\"}")
        for k, spec in enumerate(layers, start=1):
            try:
                if not isinstance(spec, dict) or not isinstance(spec.get("name"), str):
                    raise RecipeError("each layer needs a \"name\"")
                bad = set(spec) - {"name", "color", "linetype", "lineweight", "note"}
                if bad:
                    raise RecipeError(f"unknown field(s) {', '.join(sorted(bad))}; a layer has "
                                      "name, color, linetype and lineweight")
                self._make_layer(spec["name"], spec)
            except RecipeError as exc:
                raise RecipeError(f"Layer {k}: {exc}") from None

    def _make_layer(self, name: str, spec: dict) -> str:
        from ezdxf.lldxf.validator import is_valid_layer_name
        name = name.strip()
        if not name or not is_valid_layer_name(name):
            raise RecipeError(f"{name!r} isn't a valid layer name (no <>/\\\":;?*|=`)")
        attribs: dict[str, Any] = {}
        if "color" in spec:
            attribs.update(_color(spec["color"], "color", layer=True))
        if "linetype" in spec:
            attribs["linetype"] = _linetype(spec["linetype"])
        if "lineweight" in spec:
            attribs["lineweight"] = _lineweight(spec["lineweight"])
        if name in self.doc.layers:
            layer = self.doc.layers.get(name)
            for key, value in attribs.items():
                if key == "true_color":
                    layer.rgb = _rgb(value)
                else:
                    layer.dxf.set(key, value)
        else:
            layer = self.doc.layers.add(name)
            for key, value in attribs.items():
                if key == "true_color":
                    layer.rgb = _rgb(value)
                else:
                    layer.dxf.set(key, value)
        return name

    def _layer(self, name: str) -> str:
        """A layer the drawing uses, made on first use (with the standard look if it has one)."""
        if name not in self.doc.layers:
            self._make_layer(name, _STANDARD_LAYERS.get(name.upper(), {}))
        return name

    def _attribs(self, s: dict, default_layer: str = "0") -> dict:
        layer = s.get("layer", default_layer)
        if not isinstance(layer, str):
            raise RecipeError("\"layer\" must be a layer name")
        out: dict[str, Any] = {"layer": self._layer(layer.strip() or "0")}
        if "color" in s:
            out.update(_color(s["color"], "color"))
        if "linetype" in s:
            out["linetype"] = _linetype(s["linetype"])
        if "lineweight" in s:
            out["lineweight"] = _lineweight(s["lineweight"])
        return out

    def _add_hidden_linetype(self) -> None:
        # ezdxf's standard set has no HIDDEN; make it from the dashed line's own measure.
        dashed = self._pattern("DASHED")
        dash = dashed[0] if dashed else 1.27
        self.doc.linetypes.add("HIDDEN", pattern=[dash, dash * 0.6, -dash * 0.4],
                               description="Hidden __ __ __ __ __ __ __ __ __ __ __ __")

    def _pattern(self, name: str) -> list[float]:
        lt = self.doc.linetypes.get(name)
        if lt is None:
            return []
        return [t.value for t in lt.pattern_tags.tags if t.code == 49]

    # ── steps ─────────────────────────────────────────────────────────────────

    def run(self, i: int, op: str, s: dict) -> None:
        self.ops[i] = {"op": op, **({"id": s["id"]} if s.get("id") else {})}
        self.label = _label(i, s)
        if op == "dimension":
            _check_dimension(s)
            self.dimensions.append((i, s))
            return
        if op == "leader":
            _check_leader(s)
            self.leaders.append((i, s))
            return
        if op == "sheet":
            if self.sheet is not None:
                raise RecipeError(f"a drawing has one sheet; step {self.sheet[0]} already added it")
            _sheet_size(s)            # check it now, draw it at the end
            self.sheet = (i, s)
            return

        made = getattr(self, f"_op_{op}")(s)
        made = self._copies(made, s)
        self.made[i] = made

    def _op_line(self, s: dict) -> list:
        a, b = _xy(s, "from"), _xy(s, "to")
        if _dist(a, b) < MIN_SIZE:
            raise RecipeError("\"from\" and \"to\" are the same point")
        return [self.msp.add_line(a, b, dxfattribs=self._attribs(s))]

    def _op_polyline(self, s: dict) -> list:
        closed = _bool(s, "closed", False)
        pts = _path(s.get("points"), "points", closed)
        if "corner_radius" in s:
            pts = _round_corners(pts, closed, _positive(s, "corner_radius"))
        return self._closed_shape(s, ("poly", pts, closed))

    def _op_rect(self, s: dict) -> list:
        return self._closed_shape(s, ("poly", _rect_points(s), True))

    def _op_circle(self, s: dict) -> list:
        c, r = _xy(s, "center"), _radius(s)
        made = self._closed_shape(s, ("circle", c, r))
        if _bool(s, "center_mark", False):
            made += self._center_mark(c, 2 * r, {"layer": self._layer("CENTER")})
        return made

    def _op_slot(self, s: dict) -> list:
        return self._closed_shape(s, ("poly", _slot_points(s), True))

    def _op_polygon(self, s: dict) -> list:
        return self._closed_shape(s, ("poly", _polygon_points(s), True))

    def _op_ellipse(self, s: dict) -> list:
        c = _xy(s, "center")
        w, h = _size(s)
        a = math.radians(_number(s, "angle", default=0.0))
        if h > w:
            w, h, a = h, w, a + math.pi / 2
        major = (w / 2 * math.cos(a), w / 2 * math.sin(a))
        return self._closed_shape(s, ("ellipse", c, major, h / w))

    def _op_arc(self, s: dict) -> list:
        if "from" in s or "through" in s or "to" in s:
            if {"center", "radius", "diameter", "start_angle", "end_angle"} & set(s):
                raise RecipeError("give \"from\", \"through\" and \"to\", or \"center\", "
                                  "\"radius\", \"start_angle\" and \"end_angle\" — not both")
            c, r, a0, a1 = _arc_3p(_xy(s, "from"), _xy(s, "through"), _xy(s, "to"))
        else:
            c, r = _xy(s, "center"), _radius(s)
            a0 = _number(s, "start_angle")
            a1 = _number(s, "end_angle")
            if abs((a1 - a0) % 360) < 1e-9:
                raise RecipeError("the arc's start and end angles are the same; use a circle "
                                  "for a full turn")
        return [self.msp.add_arc(c, r, a0, a1, dxfattribs=self._attribs(s))]

    def _op_wall(self, s: dict) -> list:
        from ezdxf.math import offset_vertices_2d

        raw = s.get("points")
        if not isinstance(raw, list) or len(raw) < 2:
            raise RecipeError("\"points\" must list at least two [x, y] points")
        pts = [_vec2(p, f"points[{k}]") for k, p in enumerate(raw)]
        closed = _bool(s, "closed", False)
        if closed and _dist(pts[0], pts[-1]) < MIN_SIZE:
            pts = pts[:-1]
        if len(pts) < (3 if closed else 2):
            raise RecipeError("a closed wall needs at least three corners")
        for a, b in zip(pts, pts[1:] + (pts[:1] if closed else [])):
            if _dist(a, b) < MIN_SIZE:
                raise RecipeError("two consecutive points are the same")
        t = _positive(s, "thickness")
        justify = s.get("justify", "center")
        sides = {"center": (t / 2, -t / 2), "left": (0.0, t), "right": (0.0, -t)}.get(justify)
        if sides is None:
            raise RecipeError("\"justify\" must be \"center\", \"left\" or \"right\"")
        one, two = ([tuple(v) for v in offset_vertices_2d(pts, off, closed=closed)] for off in sides)
        attribs = self._attribs(s)
        if closed:
            loops = [("poly", [(x, y, 0.0) for x, y in one], True),
                     ("poly", [(x, y, 0.0) for x, y in two], True)]
        else:
            outline = [(x, y, 0.0) for x, y in one] + [(x, y, 0.0) for x, y in reversed(two)]
            loops = [("poly", outline, True)]
        made = [self._add_loop(loop, attribs) for loop in loops]
        if s.get("hatch") is not None:
            made.append(self._hatch(loops, s["hatch"]))
        return made

    def _op_text(self, s: dict) -> list:
        text = _text(s, "text")
        at = _xy(s, "at")
        align = s.get("align", "left")
        if align not in _ALIGN:
            raise RecipeError(f"\"align\" must be one of {', '.join(_ALIGN)}")
        angle = _number(s, "angle", default=0.0)
        height = _positive(s, "height") if "height" in s else None
        attribs = self._attribs(s)
        entity = self._add_text(text, at, height, align, angle, attribs)
        return [entity]

    def _add_text(self, text: str, at, height, align: str, angle: float, attribs: dict):
        from ezdxf.enums import TextEntityAlignment

        h = height or 1.0
        if "\n" in text:
            entity = self.msp.add_mtext(text.replace("\n", "\\P"), dxfattribs={
                **attribs, "char_height": h, "insert": at, "attachment_point": _ATTACH[align],
                "rotation": angle})
        else:
            entity = self.msp.add_text(text, height=h, rotation=angle, dxfattribs=attribs)
            entity.set_placement(at, align=TextEntityAlignment[_ALIGN[align]])
        if height is None:
            self.auto_text.append(entity)
        else:
            self.explicit_text.append(height)
        return entity

    def _op_center_mark(self, s: dict) -> list:
        return self._center_mark(_xy(s, "center"), _positive(s, "size"), self._attribs(s, "CENTER"))

    def _center_mark(self, c, size: float, attribs: dict) -> list:
        reach = size / 2 + size * 0.15
        return [self.msp.add_line((c[0] - reach, c[1]), (c[0] + reach, c[1]), dxfattribs=attribs),
                self.msp.add_line((c[0], c[1] - reach), (c[0], c[1] + reach), dxfattribs=attribs)]

    # ── closed shapes, holes and hatching ─────────────────────────────────────

    def _closed_shape(self, s: dict, loop) -> list:
        outline = _bool(s, "outline", True)
        hatch = s.get("hatch")
        holes = self._hole_loops(s.get("holes"))
        if loop[0] == "poly" and not loop[2]:
            if hatch is not None or holes:
                raise RecipeError("\"hatch\" and \"holes\" need a closed shape (\"closed\": true)")
        if not outline and hatch is None:
            raise RecipeError("\"outline\": false leaves nothing to draw without a \"hatch\"")
        attribs = self._attribs(s)
        made = []
        if outline:
            made += [self._add_loop(lp, attribs) for lp in [loop] + holes]
        if hatch is not None:
            made.append(self._hatch([loop] + holes, hatch))
        return made

    def _hole_loops(self, holes) -> list:
        if holes is None:
            return []
        if not isinstance(holes, list):
            raise RecipeError("\"holes\" must be a list of shapes, e.g. "
                              "[{\"op\": \"circle\", \"center\": [0, 0], \"diameter\": 10}]")
        loops = []
        for k, h in enumerate(holes, start=1):
            try:
                if not isinstance(h, dict) or h.get("op") not in _HOLE_OPS:
                    raise RecipeError(f"each hole is a shape with \"op\": {', '.join(sorted(_HOLE_OPS))}")
                op = h["op"]
                allowed = (_FIELDS[op] - _STYLE - _COPY - _CLOSED - {"center_mark"}) | {"op"}
                bad = set(h) - allowed
                if bad:
                    raise RecipeError(f"unknown field(s) {', '.join(sorted(bad))}")
                if op == "circle":
                    loops.append(("circle", _xy(h, "center"), _radius(h)))
                elif op == "rect":
                    loops.append(("poly", _rect_points(h), True))
                elif op == "slot":
                    loops.append(("poly", _slot_points(h), True))
                elif op == "polygon":
                    loops.append(("poly", _polygon_points(h), True))
                else:
                    if h.get("closed") is False:
                        raise RecipeError("a hole must be closed")
                    pts = _path(h.get("points"), "points", True)
                    if "corner_radius" in h:
                        pts = _round_corners(pts, True, _positive(h, "corner_radius"))
                    loops.append(("poly", pts, True))
            except RecipeError as exc:
                raise RecipeError(f"hole {k}: {exc}") from None
        return loops

    def _add_loop(self, loop, attribs: dict):
        kind = loop[0]
        if kind == "circle":
            return self.msp.add_circle(loop[1], loop[2], dxfattribs=attribs)
        if kind == "ellipse":
            return self.msp.add_ellipse(loop[1], major_axis=loop[2], ratio=loop[3],
                                        dxfattribs=attribs)
        return self.msp.add_lwpolyline(loop[1], format="xyb", close=loop[2], dxfattribs=attribs)

    def _hatch(self, loops: list, spec):
        from ezdxf.tools.pattern import ISO_PATTERN

        if isinstance(spec, str):
            spec = {"pattern": spec}
        if not isinstance(spec, dict):
            raise RecipeError("\"hatch\" must be \"solid\", a pattern name such as \"ANSI31\", or "
                              "{\"pattern\", \"scale\", \"angle\", \"color\", \"layer\"}")
        bad = set(spec) - {"pattern", "scale", "angle", "color", "layer"}
        if bad:
            raise RecipeError(f"unknown hatch field(s) {', '.join(sorted(bad))}")
        pattern = str(spec.get("pattern", "solid")).strip().upper()
        if pattern != "SOLID" and pattern not in ISO_PATTERN:
            raise RecipeError(f"unknown hatch pattern {spec.get('pattern')!r}; try SOLID, ANSI31 "
                              "(general section), ANSI37 (crosshatch), AR-CONC (concrete), "
                              "AR-SAND, EARTH, BRICK, GRAVEL, DOTS or STEEL")
        layer = spec.get("layer", "HATCH")
        attribs = {"layer": self._layer(str(layer))}
        if "color" in spec:
            attribs.update(_color(spec["color"], "hatch color"))
        hatch = self.msp.add_hatch(dxfattribs=attribs)
        if pattern == "SOLID":
            hatch.set_solid_fill(color=attribs.get("color", 256), style=0)
            if "true_color" in attribs:
                hatch.rgb = _rgb(attribs["true_color"])
        else:
            scale = _number(spec, "scale", default=1.0)
            if scale <= 0:
                raise RecipeError("hatch \"scale\" must be more than zero")
            if not 0.25 <= scale <= 4:
                self.warnings.append(
                    f"{self.label}: hatch \"scale\" {scale:g} spaces the hatch lines {scale:g} times "
                    "the usual distance apart — the spacing is already set from the drawing's scale, "
                    "so leave \"scale\" out unless the user wants it denser or sparser.")
            # Scaled to the drawing at the end, like text; the recipe's scale multiplies that.
            hatch.set_pattern_fill(pattern, scale=1.0, angle=_number(spec, "angle", default=0.0))
            self.hatches.append((hatch, pattern, scale, _number(spec, "angle", default=0.0)))
        for loop in loops:
            kind = loop[0]
            if kind == "poly":
                hatch.paths.add_polyline_path(loop[1], is_closed=True)
            else:
                path = hatch.paths.add_edge_path()
                if kind == "circle":
                    path.add_arc(loop[1], loop[2], 0, 360)
                else:
                    path.add_ellipse(loop[1], major_axis=loop[2], ratio=loop[3])
        return hatch

    # ── pattern and mirror ────────────────────────────────────────────────────

    def _copies(self, made: list, s: dict) -> list:
        from ezdxf.math import Matrix44

        transforms: list[tuple[Any, bool]] = []
        pattern = s.get("pattern")
        if pattern is not None:
            transforms += [(m, False) for m in _pattern_matrices(pattern)[1:]]
        mirror = s.get("mirror")
        if mirror is not None:
            if not isinstance(mirror, dict) or len(mirror) != 1 or not ({"x", "y"} & set(mirror)):
                raise RecipeError("\"mirror\" must be {\"x\": value} (across the vertical line "
                                  "x = value) or {\"y\": value} (across the horizontal line)")
            axis, at = next(iter(mirror.items()))
            at = _number(mirror, axis)
            if axis == "x":
                m = Matrix44.chain(Matrix44.translate(-at, 0, 0), Matrix44.scale(-1, 1, 1),
                                   Matrix44.translate(at, 0, 0))
            else:
                m = Matrix44.chain(Matrix44.translate(0, -at, 0), Matrix44.scale(1, -1, 1),
                                   Matrix44.translate(0, at, 0))
            # Mirror the original and every patterned copy.
            transforms += [(m, True)] + [(Matrix44.chain(t, m), True) for t, _ in transforms]
        if not transforms:
            return made
        if len(made) * (len(transforms) + 1) > MAX_COPIES:
            raise RecipeError(f"this step would draw {len(made) * (len(transforms) + 1)} entities; "
                              f"the limit is {MAX_COPIES}")
        out = list(made)
        for m, mirrored in transforms:
            for e in made:
                out.append(self._transformed(e, m, mirrored))
        return out

    def _transformed(self, e, m, mirrored: bool):
        from ezdxf import upright

        copy = e.copy()
        self.msp.add_entity(copy)
        if mirrored and copy.dxftype() in ("TEXT", "MTEXT"):
            # Keep text readable: move it, don't flip it.
            for key in ("insert", "align_point"):
                if copy.dxf.hasattr(key):
                    copy.dxf.set(key, m.transform(copy.dxf.get(key)))
        else:
            copy.transform(m)
            if mirrored:
                try:
                    upright.upright(copy)
                except Exception:
                    pass
        if e in self.auto_text:
            self.auto_text.append(copy)
        for hatch, pattern, scale, angle in list(self.hatches):
            if hatch is e:
                self.hatches.append((copy, pattern, scale, angle))
        return copy

    # ── the end: sizes from the scale, dimensions, leaders, the sheet ─────────

    def finish(self) -> None:
        geometry = [e for i in sorted(self.made) for e in self.made[i]
                    if e.dxftype() not in ("TEXT", "MTEXT")]
        box = _extents(geometry)
        if box is None:
            texts = [e for i in sorted(self.made) for e in self.made[i]]
            pts = [tuple(e.dxf.insert)[:2] for e in texts if e.dxf.hasattr("insert")]
            for _, s in self.dimensions + self.leaders:
                for key in ("from", "to", "center"):
                    if key in s:
                        pts.append(_xy(s, key))
            if not pts:
                raise RecipeError("The drawing has nothing in it to measure")
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            box = (min(xs), min(ys), max(xs), max(ys))
        span = max(box[2] - box[0], box[3] - box[1], MIN_SIZE)

        if self.sheet is not None:
            f = self._sheet_scale(box)        # drawing units per paper millimetre
        else:
            f = None
        if self.text_height is None:
            self.text_height = (_TEXT_ON_PAPER * f) if f else _nice(span / 40)
        if f is None:
            f = self.text_height / _TEXT_ON_PAPER
        th = self.text_height

        for e in self.auto_text:
            if e.dxftype() == "MTEXT":
                e.dxf.char_height = th
            else:
                e.dxf.height = th
        dashed = self._pattern("DASHED")
        self.doc.header["$LTSCALE"] = _DASH_ON_PAPER * f / (dashed[0] if dashed else 1.27)
        self.doc.header["$TEXTSIZE"] = th
        for hatch, pattern, scale, angle in self.hatches:
            hatch.set_pattern_fill(pattern, scale=f * scale * _HATCH_ON_PAPER / 3.175, angle=angle)
        for height in self.explicit_text:
            if height < span / 400:
                self.warnings.append(f"Text {height:g} {self.units} high is too small to read on a "
                                     f"drawing {span:.4g} {self.units} across.")
            elif height > span / 3:
                self.warnings.append(f"Text {height:g} {self.units} high is very large for a drawing "
                                     f"{span:.4g} {self.units} across.")

        self._dimstyle(th)
        for i, s in self.dimensions:
            try:
                self.made[i] = [self._dimension(s, th)]
            except RecipeError as exc:
                raise RecipeError(f"{_label(i, s)}: {exc}", step=i) from None
            except Exception as exc:
                raise RecipeError(f"{_label(i, s)}: couldn't draw this dimension ({exc})",
                                  step=i) from None
        for i, s in self.leaders:
            self.made[i] = self._leader(s, th)

        if self.sheet is not None:
            i, s = self.sheet
            self.made[i] = self._draw_sheet(s, f)

        everything = [e for i in sorted(self.made) for e in self.made[i]]
        self.extents = _extents(everything)
        self._far_away()
        self._crowded_text(th)
        self.doc.header["$DIMSTYLE"] = "CADVERT"
        try:
            from ezdxf import zoom
            zoom.extents(self.msp, factor=1.05)
        except Exception:
            pass

    def _dimstyle(self, th: float) -> None:
        decimals = {"mm": 2, "cm": 2, "m": 3, "in": 3, "ft": 2}[self.units]
        self.doc.dimstyles.new("CADVERT", dxfattribs={
            "dimtxt": th, "dimasz": th * 0.8, "dimexo": th * 0.3, "dimexe": th * 0.5,
            "dimgap": th * 0.25, "dimcen": 0, "dimtad": 1, "dimtih": 0, "dimtoh": 0,
            "dimdec": decimals, "dimzin": 8, "dimdsep": ord("."), "dimlunit": 2,
            "dimclrd": 256, "dimclre": 256, "dimclrt": 256, "dimtxsty": "Standard",
            "dimatfit": 3, "dimtmove": 0, "dimscale": 1,
        })

    def _dimension(self, s: dict, th: float):
        attribs = self._attribs(s, "DIMENSIONS")
        kind = s.get("type", "linear")
        override = {}
        if "text" in s:
            override["text"] = _text(s, "text")
        if kind in ("linear", "horizontal", "vertical", "aligned"):
            a, b = _xy(s, "from"), _xy(s, "to")
            if _dist(a, b) < MIN_SIZE:
                raise RecipeError("\"from\" and \"to\" are the same point")
            off = _number(s, "offset", default=th * 2.5)
            if kind == "linear":
                kind = ("horizontal" if abs(a[1] - b[1]) < 1e-9 else
                        "vertical" if abs(a[0] - b[0]) < 1e-9 else "aligned")
            if kind == "horizontal":
                y = (max(a[1], b[1]) if off >= 0 else min(a[1], b[1])) + off
                dim = self.msp.add_linear_dim(base=(a[0], y), p1=a, p2=b, angle=0,
                                              dimstyle="CADVERT", dxfattribs=attribs, **override)
            elif kind == "vertical":
                x = (max(a[0], b[0]) if off >= 0 else min(a[0], b[0])) + off
                dim = self.msp.add_linear_dim(base=(x, a[1]), p1=a, p2=b, angle=90,
                                              dimstyle="CADVERT", dxfattribs=attribs, **override)
            else:
                dim = self.msp.add_aligned_dim(p1=a, p2=b, distance=off, dimstyle="CADVERT",
                                               dxfattribs=attribs, **override)
        elif kind in ("radius", "diameter"):
            c, r = _xy(s, "center"), _radius(s)
            angle = _number(s, "angle", default=45.0)
            add = self.msp.add_radius_dim if kind == "radius" else self.msp.add_diameter_dim
            dim = add(center=c, radius=r, angle=angle, dimstyle="CADVERT", dxfattribs=attribs,
                      **override)
        elif kind == "angular":
            c, p1, p2 = _xy(s, "center"), _xy(s, "from"), _xy(s, "to")
            a1 = math.atan2(p1[1] - c[1], p1[0] - c[0])
            a2 = math.atan2(p2[1] - c[1], p2[0] - c[0])
            sweep = (a2 - a1) % (2 * math.pi)
            if sweep < 1e-9:
                raise RecipeError("\"from\" and \"to\" lie in the same direction from the center")
            reach = min(_dist(c, p1), _dist(c, p2))
            r = _number(s, "offset", default=reach * 0.7) if "offset" in s else reach * 0.7
            if r <= 0:
                raise RecipeError("\"offset\" (the dimension arc's radius) must be more than zero")
            mid = a1 + sweep / 2
            base = (c[0] + r * math.cos(mid), c[1] + r * math.sin(mid))
            dim = self.msp.add_angular_dim_3p(base=base, center=c, p1=p1, p2=p2,
                                              dimstyle="CADVERT", dxfattribs=attribs, **override)
        else:
            raise RecipeError("\"type\" must be linear, horizontal, vertical, aligned, radius, "
                              "diameter or angular")
        dim.render()
        return dim.dimension

    def _leader(self, s: dict, th: float) -> list:
        attribs = self._attribs(s, "DIMENSIONS")
        pts = [_vec2(p, f"points[{k}]") for k, p in enumerate(s["points"])]
        made = []
        for a, b in zip(pts, pts[1:]):
            made.append(self.msp.add_line(a, b, dxfattribs=attribs))
        # A filled arrowhead at the first point, pointing at it.
        (x0, y0), (x1, y1) = pts[0], pts[1]
        ang = math.atan2(y1 - y0, x1 - x0)
        size = th * 0.8
        left = (x0 + size * math.cos(ang + 0.2), y0 + size * math.sin(ang + 0.2))
        right = (x0 + size * math.cos(ang - 0.2), y0 + size * math.sin(ang - 0.2))
        made.append(self.msp.add_solid([(x0, y0), left, right], dxfattribs=attribs))
        text = _text(s, "text")
        (xa, _), (xb, yb) = pts[-2], pts[-1]
        rightwards = xb >= xa
        at = (xb + (th * 0.5 if rightwards else -th * 0.5), yb)
        height = _positive(s, "height") if "height" in s else th
        text_attribs = dict(attribs)
        made.append(self._add_text(text, at, height, "middle_left" if rightwards else "middle_right",
                                   0.0, text_attribs))
        if "height" not in s and made[-1] in self.auto_text:
            self.auto_text.remove(made[-1])
            if made[-1].dxftype() == "MTEXT":
                made[-1].dxf.char_height = th
            else:
                made[-1].dxf.height = th
        return made

    def _sheet_scale(self, box) -> float:
        """Drawing units per paper millimetre, from the sheet's scale or the best one that fits."""
        _, s = self.sheet
        w, h = _sheet_size(s)
        avail_w = w - 2 * _MARGIN - 10
        avail_h = h - 2 * _MARGIN - _TITLE_H - 10
        span_w = max(box[2] - box[0], MIN_SIZE) * self.mm_per_unit
        span_h = max(box[3] - box[1], MIN_SIZE) * self.mm_per_unit
        if "scale" in s:
            paper, real = _scale(s["scale"])
        else:
            # Leave room around the geometry for dimensions and notes.
            for paper, real in _SCALES:
                if span_w * 1.3 * paper / real <= avail_w and span_h * 1.3 * paper / real <= avail_h:
                    break
            else:
                raise RecipeError(f"the drawing is too big for a {_sheet_name(s)} sheet at any "
                                  "standard scale; give \"scale\" yourself")
        self.scale_label = f"{paper}:{real}"
        self.sheet_label = _sheet_name(s)
        return real / paper / self.mm_per_unit

    def _draw_sheet(self, s: dict, f: float) -> list:
        """The paper's edge, a border and a title block, in drawing units, around the drawing."""
        w, h = _sheet_size(s)
        content = [e for i in sorted(self.made) for e in self.made[i]]
        box = _extents(content) or (0.0, 0.0, 0.0, 0.0)
        # Centre the drawing in the space above the title block.
        inner_w = w - 2 * _MARGIN
        inner_h = h - 2 * _MARGIN - _TITLE_H
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        x0 = cx - (inner_w / 2 + _MARGIN) * f
        y0 = cy - (inner_h / 2 + _MARGIN + _TITLE_H) * f

        def P(u, v):     # paper millimetres from the paper's corner → drawing units
            return (x0 + u * f, y0 + v * f)

        border = {"layer": self._layer("BORDER")}
        thin = {"layer": self._layer("BORDER"), "lineweight": 13}
        title = {"layer": self._layer("TITLE")}
        made = [
            self.msp.add_lwpolyline([P(0, 0), P(w, 0), P(w, h), P(0, h)], close=True, dxfattribs=thin),
            self.msp.add_lwpolyline([P(_MARGIN, _MARGIN), P(w - _MARGIN, _MARGIN),
                                     P(w - _MARGIN, h - _MARGIN), P(_MARGIN, h - _MARGIN)],
                                    close=True, dxfattribs=border),
        ]
        bx, by = w - _MARGIN - _TITLE_W, _MARGIN          # title block's lower-left, paper mm
        rows = [11.0, 11.0, 14.0]                           # bottom to top
        made.append(self.msp.add_lwpolyline([P(bx, by), P(bx + _TITLE_W, by),
                                             P(bx + _TITLE_W, by + _TITLE_H), P(bx, by + _TITLE_H)],
                                            close=True, dxfattribs=border))
        y = by
        for rh in rows[:-1]:
            y += rh
            made.append(self.msp.add_line(P(bx, y), P(bx + _TITLE_W, y), dxfattribs=thin))

        scale = self.scale_label or ""
        sheet = _sheet_name(s)
        cells = [  # (row, x offset, width, label, value, value height)
            (0, 0, 90, "COMPANY", s.get("company", ""), 3.0),
            (0, 90, 65, "DRAWING NO.", s.get("number", ""), 3.0),
            (0, 155, 25, "REV", s.get("revision", ""), 3.0),
            (1, 0, 50, "DRAWN BY", s.get("drawn_by", ""), 3.0),
            (1, 50, 40, "DATE", s.get("date", ""), 3.0),
            (1, 90, 30, "SCALE", scale, 3.0),
            (1, 120, 30, "SHEET", sheet.split()[0].replace("_", " "), 3.0),
            (1, 150, 30, "UNITS", self.units, 3.0),
        ]
        if s.get("material"):
            cells += [(2, 0, 120, "TITLE", s.get("title", ""), 5.0),
                      (2, 120, 60, "MATERIAL", s["material"], 3.0)]
        else:
            cells += [(2, 0, 180, "TITLE", s.get("title", ""), 5.0)]
        row_y = [by, by + rows[0], by + rows[0] + rows[1]]
        for row, dx, cw, label, value, vh in cells:
            if dx > 0:
                made.append(self.msp.add_line(P(bx + dx, row_y[row]), P(bx + dx, row_y[row] + rows[row]),
                                              dxfattribs=thin))
            top = row_y[row] + rows[row]
            made.append(self._sheet_text(label, P(bx + dx + 1.5, top - 1.5), 1.8 * f, "top_left", title))
            value = _clean(str(value))
            if value:
                fits = max(4, int((cw - 3) / (vh * 0.62)))
                made.append(self._sheet_text(value[:fits], P(bx + dx + 1.5, row_y[row] + 2.0),
                                             vh * f, "left", title))
        return made

    def _sheet_text(self, text: str, at, height: float, align: str, attribs: dict):
        from ezdxf.enums import TextEntityAlignment
        e = self.msp.add_text(text, height=height, dxfattribs=attribs)
        e.set_placement(at, align=TextEntityAlignment[_ALIGN[align]])
        return e

    def _far_away(self) -> None:
        """Warn about a step drawn well away from everything else — usually a coordinate typo."""
        sheet_step = self.sheet[0] if self.sheet else None
        boxes = [(i, _extents(self.made[i])) for i in sorted(self.made) if i != sheet_step]
        boxes = [(i, b) for i, b in boxes if b is not None]
        if len(boxes) < 3:
            return
        for k, (i, b) in enumerate(boxes):
            rest = _union([bb for j, (_, bb) in enumerate(boxes) if j != k])
            size = max(rest[2] - rest[0], rest[3] - rest[1], MIN_SIZE)
            gap = max(rest[0] - b[2], b[0] - rest[2], rest[1] - b[3], b[1] - rest[3], 0.0)
            if gap > size:
                self.warnings.append(f"{_label(i, self.ops[i])} is {gap:.4g} {self.units} away from "
                                     f"the rest of the drawing, which is {size:.4g} across — check "
                                     "its coordinates.")

    def _crowded_text(self, th: float) -> None:
        """Warn about labels printed over one another — the model can't see the drawing."""
        sheet_step = self.sheet[0] if self.sheet else None
        labels = []
        for i in sorted(self.made):
            if i == sheet_step:
                continue
            for e in self.made[i]:
                for t in ([e] if e.dxftype() in ("TEXT", "MTEXT") else _dimension_texts(self.doc, e)):
                    box = _text_box(t)
                    if box is not None:
                        labels.append((i, _plain(t), box))
        clash = []
        pad = th * 0.1        # glyph boxes include some air: don't count a touch as a clash
        for k, (i, ta, a) in enumerate(labels):
            for j, tb, b in labels[k + 1:]:
                if (min(a[2], b[2]) - max(a[0], b[0]) > pad
                        and min(a[3], b[3]) - max(a[1], b[1]) > pad):
                    clash.append((i, ta, j, tb))
        for i, ta, j, tb in clash[:5]:
            where = "its own" if i == j else f"{_label(j, self.ops[j])}'s"
            self.warnings.append(f"{_label(i, self.ops[i])}: \"{ta}\" is printed over {where} "
                                 f"\"{tb}\" — move one of them.")
        if len(clash) > 5:
            self.warnings.append(f"…and {len(clash) - 5} more labels printed over each other.")

    def step_summaries(self) -> list[dict]:
        out = []
        for i in sorted(self.ops):
            box = _extents(self.made.get(i, []))
            entry = {"step": i, **self.ops[i], "entities": len(self.made.get(i, []))}
            if box is not None:
                entry["extents"] = [_round(v) for v in box]
            out.append(entry)
        return out


# ── preview and SVG ───────────────────────────────────────────────────────────

def drawing_preview(doc) -> dict:
    """The drawing flattened to lines and filled areas, in drawing coordinates, for a 2D view.

    ``strokes`` are polylines grouped by colour and lineweight (mm); ``fills`` are filled
    regions, each a list of rings filled even-odd. Colour #ffffff is the drawing's foreground
    (AutoCAD's white/black), which a viewer shows in its own text colour.

    An image in the drawing is shown as its frame. Its file is never opened: a DXF from someone
    else can name any path, and on Windows opening one on another machine signs in to it.
    """
    from ezdxf.addons.drawing import Frontend, RenderContext, config
    from ezdxf.addons.drawing.recorder import (FilledPathsRecord, PathRecord, PointsRecord,
                                               Recorder, SolidLinesRecord)

    msp = doc.modelspace()
    recorder = Recorder()
    cfg = config.Configuration(background_policy=config.BackgroundPolicy.BLACK,
                               lineweight_policy=config.LineweightPolicy.ABSOLUTE,
                               image_policy=config.ImagePolicy.RECT)
    Frontend(RenderContext(doc), recorder, config=cfg).draw_layout(msp, finalize=True)
    player = recorder.player()
    box = player.bbox()
    if not box.has_data:
        return {"units": _units_name(doc), "bounds": [0, 0, 1, 1], "strokes": [], "fills": []}
    x0, y0 = box.extmin.x, box.extmin.y
    x1, y1 = box.extmax.x, box.extmax.y
    span = max(x1 - x0, y1 - y0, MIN_SIZE)
    digits = max(0, min(8, 5 - int(math.floor(math.log10(span)))))
    tol = span / 3000

    def flat(points) -> list[float]:
        out: list[float] = []
        for p in points:
            out += [round(p.x, digits), round(p.y, digits)]
        return out

    strokes: dict[tuple[str, float], list] = {}
    fills: list[dict] = []
    for record, props in player.recordings():
        color = props.color[:7].lower()
        key = (color, round(props.lineweight, 3))
        if isinstance(record, PointsRecord):
            # One record type for three things, told apart by size (as ezdxf's own player does):
            # a point, a line (LINE entities, dimension and extension lines), or a filled polygon
            # (arrowheads, SOLIDs).
            v = list(record.points.vertices())
            if len(v) > 2:
                fills.append({"c": color, "p": [flat(v)]})
            elif len(v) == 2:
                strokes.setdefault(key, []).append(flat(v))
            elif len(v) == 1:
                strokes.setdefault(key, []).append(flat([v[0], v[0]]))   # drawn as a dot
        elif isinstance(record, SolidLinesRecord):
            v = list(record.lines.vertices())
            group = strokes.setdefault(key, [])
            for a, b in zip(v[0::2], v[1::2]):
                group.append(flat([a, b]))
        elif isinstance(record, PathRecord):
            for sub in record.path.sub_paths():
                pts = list(sub.flattening(tol))
                if len(pts) >= 2:
                    strokes.setdefault(key, []).append(flat(pts))
        elif isinstance(record, FilledPathsRecord):
            rings = []
            for path in record.paths:
                for sub in path.sub_paths():
                    pts = list(sub.flattening(tol))
                    if len(pts) >= 3:
                        rings.append(flat(pts))
            if rings:
                fills.append({"c": color, "p": rings})
    return {
        "units": _units_name(doc),
        "bounds": [round(v, digits) for v in (x0, y0, x1, y1)],
        "strokes": [{"c": c, "w": w, "p": paths} for (c, w), paths in strokes.items()],
        "fills": fills,
    }


def drawing_svg(doc, paper: tuple[float, float] | None = None) -> str:
    """The drawing as an SVG: dark lines on white. On a sheet (``paper``, in millimetres) the
    page is the paper at the drawing's scale; otherwise it is the drawing's own size, one
    unit to a millimetre, up to A0."""
    from ezdxf.addons.drawing import Frontend, RenderContext, config, layout, svg

    msp = doc.modelspace()
    backend = svg.SVGBackend()
    cfg = config.Configuration(background_policy=config.BackgroundPolicy.WHITE,
                               lineweight_policy=config.LineweightPolicy.ABSOLUTE,
                               image_policy=config.ImagePolicy.RECT)
    Frontend(RenderContext(doc), backend, config=cfg).draw_layout(msp, finalize=True)
    if paper:
        page = layout.Page(paper[0], paper[1], layout.Units.mm)
    else:
        page = layout.Page(0, 0, layout.Units.mm, margins=layout.Margins.all(5),
                           max_width=1189, max_height=1189)
    return backend.get_string(page, settings=layout.Settings(fit_page=True))


def _units_name(doc) -> str:
    code = doc.header.get("$INSUNITS", 4)
    return next((name for name, (c, _) in _UNITS.items() if c == code), "mm")


# ── shapes ────────────────────────────────────────────────────────────────────

def _rect_points(s: dict) -> list[tuple[float, float, float]]:
    w, h = _size(s)
    if "corner" in s and "center" in s:
        raise RecipeError("give \"corner\" or \"center\", not both")
    angle = math.radians(_number(s, "angle", default=0.0))
    if "center" in s:
        cx, cy = _xy(s, "center")
        x0, y0, pivot = cx - w / 2, cy - h / 2, (cx, cy)
    else:
        x0, y0 = _xy(s, "corner") if "corner" in s else (0.0, 0.0)
        pivot = (x0, y0)
    x1, y1 = x0 + w, y0 + h
    r = _number(s, "corner_radius", default=0.0)
    if r < 0 or r > min(w, h) / 2 + 1e-9:
        raise RecipeError(f"\"corner_radius\" must be between 0 and half the shorter side "
                          f"({min(w, h) / 2:g})")
    if r < MIN_SIZE:
        pts = [(x0, y0, 0.0), (x1, y0, 0.0), (x1, y1, 0.0), (x0, y1, 0.0)]
    else:
        b = math.tan(math.pi / 8)
        pts = [(x0 + r, y0, 0.0), (x1 - r, y0, b), (x1, y0 + r, 0.0), (x1, y1 - r, b),
               (x1 - r, y1, 0.0), (x0 + r, y1, b), (x0, y1 - r, 0.0), (x0, y0 + r, b)]
    return _rotate(_dedupe(pts, True), angle, pivot)


def _slot_points(s: dict) -> list[tuple[float, float, float]]:
    c = _xy(s, "center")
    length, width = _positive(s, "length"), _positive(s, "width")
    if width > length + 1e-9:
        raise RecipeError("a slot's \"width\" can't be more than its \"length\" (end to end)")
    r, half = width / 2, max(length / 2 - width / 2, 0.0)
    pts = [(c[0] - half, c[1] - r, 0.0), (c[0] + half, c[1] - r, 1.0),
           (c[0] + half, c[1] + r, 0.0), (c[0] - half, c[1] + r, 1.0)]
    return _rotate(_dedupe(pts, True), math.radians(_number(s, "angle", default=0.0)), c)


def _polygon_points(s: dict) -> list[tuple[float, float, float]]:
    c = _xy(s, "center")
    sides = s.get("sides")
    if isinstance(sides, bool) or not isinstance(sides, int) or not 3 <= sides <= 360:
        raise RecipeError("\"sides\" must be a whole number from 3 to 360")
    if "across_flats" in s and "diameter" in s:
        raise RecipeError("give \"across_flats\" or \"diameter\" (across corners), not both")
    if "across_flats" in s:
        R = _positive(s, "across_flats") / 2 / math.cos(math.pi / sides)
    else:
        R = _positive(s, "diameter") / 2
    a0 = math.radians(_number(s, "angle", default=0.0))
    return [(c[0] + R * math.cos(a0 + 2 * math.pi * k / sides),
             c[1] + R * math.sin(a0 + 2 * math.pi * k / sides), 0.0) for k in range(sides)]


def _path(raw, what: str, closed: bool) -> list[tuple[float, float, float]]:
    """Points, where an item may be {"to", "through"}: an arc from the previous point."""
    if not isinstance(raw, list) or len(raw) < 2:
        raise RecipeError(f"\"{what}\" must list at least two points")
    if len(raw) > 2000:
        raise RecipeError(f"\"{what}\" can have at most 2000 points")
    pts: list[list[float]] = []
    for k, item in enumerate(raw):
        if isinstance(item, dict):
            if not pts:
                raise RecipeError(f"{what}[0] must be a point, not an arc")
            bad = set(item) - {"to", "through"}
            if bad or "to" not in item or "through" not in item:
                raise RecipeError(f"{what}[{k}]: an arc is {{\"to\": [x, y], \"through\": [x, y]}}")
            end, mid = _vec2(item["to"], f"{what}[{k}].to"), _vec2(item["through"], f"{what}[{k}].through")
            pts[-1][2] = _bulge(tuple(pts[-1][:2]), mid, end)
            pts.append([end[0], end[1], 0.0])
        else:
            x, y = _vec2(item, f"{what}[{k}]")
            pts.append([x, y, 0.0])
    if closed and len(pts) > 2 and _dist(pts[0][:2], pts[-1][:2]) < MIN_SIZE:
        pts.pop()
    if len(pts) < (3 if closed else 2):
        raise RecipeError(f"\"{what}\" needs at least {3 if closed else 2} distinct points")
    return _dedupe([tuple(p) for p in pts], closed)


def _round_corners(pts, closed: bool, r: float):
    """Round each corner between two straight segments with an arc of radius r."""
    n = len(pts)
    out = []
    for i in range(n):
        x, y, b = pts[i]
        has_prev, has_next = closed or i > 0, closed or i < n - 1
        prev = pts[i - 1]
        if not (has_prev and has_next) or abs(b) > 1e-12 or abs(prev[2]) > 1e-12:
            out.append(pts[i])
            continue
        nxt = pts[(i + 1) % n]
        ux, uy = prev[0] - x, prev[1] - y
        vx, vy = nxt[0] - x, nxt[1] - y
        lu, lv = math.hypot(ux, uy), math.hypot(vx, vy)
        cos_phi = max(-1.0, min(1.0, (ux * vx + uy * vy) / (lu * lv)))
        phi = math.acos(cos_phi)                      # the corner's inside angle
        if phi < 1e-6 or abs(phi - math.pi) < 1e-6:
            out.append(pts[i])
            continue
        d = r / math.tan(phi / 2)
        if d > min(lu, lv) / 2 + 1e-9:
            raise RecipeError(f"\"corner_radius\" {r:g} is too big for the corner at point {i + 1}")
        turn = (x - prev[0]) * (nxt[1] - y) - (y - prev[1]) * (nxt[0] - x)
        bulge = math.copysign(math.tan((math.pi - phi) / 4), turn)
        out.append((x + ux / lu * d, y + uy / lu * d, bulge))
        out.append((x + vx / lv * d, y + vy / lv * d, 0.0))
    return _dedupe(out, closed)


def _dedupe(pts, closed: bool):
    out = []
    for p in pts:
        if out and _dist(out[-1][:2], p[:2]) < MIN_SIZE:
            out[-1] = p                               # the zero-length segment goes
        else:
            out.append(p)
    if closed and len(out) > 1 and _dist(out[0][:2], out[-1][:2]) < MIN_SIZE:
        out.pop()
    return out


def _rotate(pts, angle: float, pivot):
    if abs(angle) < 1e-12:
        return pts
    c, s = math.cos(angle), math.sin(angle)
    px, py = pivot
    return [(px + (x - px) * c - (y - py) * s, py + (x - px) * s + (y - py) * c, b)
            for x, y, b in pts]


def _arc_3p(a, m, b):
    """Center, radius and counter-clockwise start/end angles of the arc a → m → b."""
    cross = (m[0] - a[0]) * (b[1] - a[1]) - (m[1] - a[1]) * (b[0] - a[0])
    if abs(cross) < 1e-12 * max(1.0, _dist(a, b) ** 2):
        raise RecipeError("\"from\", \"through\" and \"to\" lie on a straight line")
    ax, ay = a
    bx, by = m
    cx, cy = b
    d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    ux = ((ax * ax + ay * ay) * (by - cy) + (bx * bx + by * by) * (cy - ay) + (cx * cx + cy * cy) * (ay - by)) / d
    uy = ((ax * ax + ay * ay) * (cx - bx) + (bx * bx + by * by) * (ax - cx) + (cx * cx + cy * cy) * (bx - ax)) / d
    r = math.hypot(ax - ux, ay - uy)
    t0 = math.degrees(math.atan2(ay - uy, ax - ux))
    t1 = math.degrees(math.atan2(cy - uy, cx - ux))
    if cross > 0:                                    # a → m → b runs counter-clockwise
        return (ux, uy), r, t0, t1
    return (ux, uy), r, t1, t0


def _bulge(a, m, b) -> float:
    """The DXF bulge of the arc from a through m to b."""
    (ux, uy), r, t0, t1 = _arc_3p(a, m, b)
    cross = (m[0] - a[0]) * (b[1] - a[1]) - (m[1] - a[1]) * (b[0] - a[0])
    sweep = math.radians((t1 - t0) % 360)
    return math.tan(sweep / 4) if cross > 0 else -math.tan(sweep / 4)


def _pattern_matrices(pattern) -> list:
    """The transforms a pattern names; the first is the original (identity)."""
    from ezdxf.math import Matrix44

    if not isinstance(pattern, dict):
        raise RecipeError("\"pattern\" must be an object")
    kind = pattern.get("type")
    out = []
    if kind == "linear":
        allowed = {"type", "direction", "count", "spacing", "direction2", "count2", "spacing2"}
        if set(pattern) - allowed:
            raise RecipeError(f"a linear pattern takes {', '.join(sorted(allowed - {'type'}))}")
        d1 = _unit(pattern.get("direction", [1, 0]), "pattern direction")
        n1, s1 = _copies(pattern, "count"), _number(pattern, "spacing")
        n2, s2, d2 = 1, 0.0, (0.0, 0.0)
        if "count2" in pattern or "direction2" in pattern:
            d2 = _unit(pattern.get("direction2", [0, 1]), "pattern direction2")
            n2, s2 = _copies(pattern, "count2"), _number(pattern, "spacing2")
        for a in range(n1):
            for b in range(n2):
                out.append(Matrix44.translate(d1[0] * s1 * a + d2[0] * s2 * b,
                                              d1[1] * s1 * a + d2[1] * s2 * b, 0))
    elif kind == "polar":
        allowed = {"type", "count", "center", "angle"}
        if set(pattern) - allowed:
            raise RecipeError(f"a polar pattern takes {', '.join(sorted(allowed - {'type'}))}")
        n = _copies(pattern, "count")
        cx, cy = _vec2(pattern["center"], "pattern center") if "center" in pattern else (0.0, 0.0)
        total = _number(pattern, "angle", default=360.0)
        if not 0 < abs(total) <= 360:
            raise RecipeError("pattern \"angle\" must be between 0 and 360 degrees")
        step = total / n if abs(abs(total) - 360) < 1e-9 else (total / (n - 1) if n > 1 else 0)
        for k in range(n):
            out.append(Matrix44.chain(Matrix44.translate(-cx, -cy, 0),
                                      Matrix44.z_rotate(math.radians(step * k)),
                                      Matrix44.translate(cx, cy, 0)))
    else:
        raise RecipeError("pattern \"type\" must be \"linear\" or \"polar\"")
    if len(out) > MAX_COPIES:
        raise RecipeError(f"a pattern can make at most {MAX_COPIES} copies")
    return out


# ── checks for the steps drawn at the end ─────────────────────────────────────

def _check_dimension(s: dict) -> None:
    kind = s.get("type", "linear")
    if kind in ("linear", "horizontal", "vertical", "aligned"):
        a, b = _xy(s, "from"), _xy(s, "to")
        if _dist(a, b) < MIN_SIZE:
            raise RecipeError("\"from\" and \"to\" are the same point")
        if "offset" in s:
            _number(s, "offset")
    elif kind in ("radius", "diameter"):
        _xy(s, "center")
        _radius(s)
        _number(s, "angle", default=45.0)
    elif kind == "angular":
        for key in ("center", "from", "to"):
            _xy(s, key)
    else:
        raise RecipeError("\"type\" must be linear, horizontal, vertical, aligned, radius, "
                          "diameter or angular")
    if "text" in s:
        _text(s, "text")


def _check_leader(s: dict) -> None:
    raw = s.get("points")
    if not isinstance(raw, list) or len(raw) < 2:
        raise RecipeError("\"points\" must list at least two points, starting at the arrow's tip")
    pts = [_vec2(p, f"points[{k}]") for k, p in enumerate(raw)]
    if _dist(pts[0], pts[1]) < MIN_SIZE:
        raise RecipeError("the first two points are the same")
    _text(s, "text")


def _sheet_size(s: dict) -> tuple[float, float]:
    size = str(s.get("size", "A3")).strip().upper().replace(" ", "_").replace("-", "_")
    if size not in _SHEETS:
        raise RecipeError(f"unknown sheet \"size\" {s.get('size')!r}; use one of "
                          + ", ".join(k.replace("_", " ") for k in _SHEETS))
    w, h = _SHEETS[size]
    orientation = s.get("orientation", "landscape")
    if orientation not in ("landscape", "portrait"):
        raise RecipeError("\"orientation\" must be \"landscape\" or \"portrait\"")
    if "scale" in s:
        _scale(s["scale"])
    for key in ("title", "number", "revision", "drawn_by", "date", "company", "material"):
        if key in s and not isinstance(s[key], (str, int, float)):
            raise RecipeError(f"\"{key}\" must be text")
    return (h, w) if orientation == "portrait" else (w, h)


def _sheet_name(s: dict) -> str:
    size = str(s.get("size", "A3")).strip().upper().replace(" ", "_").replace("-", "_")
    return f"{size} {s.get('orientation', 'landscape')}"


def _scale(v) -> tuple[float, float]:
    if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
        return 1, v
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*[:/]\s*(\d+(?:\.\d+)?)\s*", str(v))
    if not m or float(m.group(1)) <= 0 or float(m.group(2)) <= 0:
        raise RecipeError("\"scale\" must be like \"1:50\" (paper:real) or \"2:1\"")
    paper, real = float(m.group(1)), float(m.group(2))
    return (int(paper) if paper.is_integer() else paper), (int(real) if real.is_integer() else real)


# ── values ────────────────────────────────────────────────────────────────────

def _vec2(v, what: str) -> tuple[float, float]:
    if (not isinstance(v, (list, tuple)) or len(v) != 2
            or not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
                       for x in v)):
        raise RecipeError(f"\"{what}\" must be a point [x, y]")
    if abs(v[0]) > MAX_COORD or abs(v[1]) > MAX_COORD:
        raise RecipeError(f"\"{what}\" is beyond the {MAX_COORD:g} limit")
    return float(v[0]), float(v[1])


def _xy(d: dict, key: str) -> tuple[float, float]:
    if key not in d:
        raise RecipeError(f"\"{key}\" is required")
    return _vec2(d[key], key)


def _unit(v, what: str) -> tuple[float, float]:
    named = {"+x": (1, 0), "-x": (-1, 0), "+y": (0, 1), "-y": (0, -1)}
    if isinstance(v, str) and v in named:
        return named[v]
    x, y = _vec2(v, what)
    n = math.hypot(x, y)
    if n < 1e-12:
        raise RecipeError(f"\"{what}\" has no length")
    return x / n, y / n


def _positive(d: dict, key: str) -> float:
    v = _number(d, key)
    if v < MIN_SIZE:
        raise RecipeError(f"\"{key}\" must be more than zero")
    if v > MAX_COORD:
        raise RecipeError(f"\"{key}\" is beyond the {MAX_COORD:g} limit")
    return v


def _size(d: dict) -> tuple[float, float]:
    v = d.get("size")
    w, h = _vec2(v, "size") if v is not None else (None, None)
    if w is None:
        raise RecipeError("\"size\" is required: [width, height]")
    if w < MIN_SIZE or h < MIN_SIZE:
        raise RecipeError("both values in \"size\" must be more than zero")
    return w, h


def _radius(d: dict) -> float:
    if "diameter" in d and "radius" in d:
        raise RecipeError("give \"diameter\" or \"radius\", not both")
    if "diameter" not in d and "radius" not in d:
        raise RecipeError("\"diameter\" (or \"radius\") is required")
    return _positive(d, "radius") if "radius" in d else _positive(d, "diameter") / 2


def _copies(d: dict, key: str) -> int:
    v = d.get(key)
    if isinstance(v, bool) or not isinstance(v, int) or v < 1:
        raise RecipeError(f"\"{key}\" must be a whole number of at least 1")
    if v > MAX_COPIES:
        raise RecipeError(f"\"{key}\" can be at most {MAX_COPIES}")
    return v


def _bool(d: dict, key: str, default: bool) -> bool:
    v = d.get(key, default)
    if not isinstance(v, bool):
        raise RecipeError(f"\"{key}\" must be true or false")
    return v


def _text(d: dict, key: str) -> str:
    v = d.get(key)
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        v = f"{v:g}"
    if not isinstance(v, str) or not v.strip():
        raise RecipeError(f"\"{key}\" must be some text")
    if len(v) > MAX_TEXT:
        raise RecipeError(f"\"{key}\" can be at most {MAX_TEXT} characters")
    return _clean(v)


def _clean(v: str) -> str:
    return "".join(ch for ch in v if ch == "\n" or ch >= " ").strip()


def _color(v, what: str, layer: bool = False) -> dict:
    if isinstance(v, bool):
        raise RecipeError(f"\"{what}\" must be a colour name, an AutoCAD colour number or \"#rrggbb\"")
    if isinstance(v, int):
        if not 1 <= v <= 255:
            raise RecipeError(f"\"{what}\" as a number must be an AutoCAD colour from 1 to 255")
        return {"color": v}
    if isinstance(v, str):
        name = v.strip().lower().replace(" ", "_")
        if name in _ACI:
            if layer and _ACI[name] == 256:
                raise RecipeError("a layer can't be coloured \"bylayer\"")
            return {"color": _ACI[name]}
        if re.fullmatch(r"#[0-9a-f]{6}", name):
            return {"true_color": int(name[1:], 16)}
    raise RecipeError(f"\"{what}\" must be a colour name ({', '.join(k for k in _ACI if k != 'bylayer')}), "
                      "an AutoCAD colour number or \"#rrggbb\"")


def _rgb(value: int) -> tuple[int, int, int]:
    return (value >> 16) & 255, (value >> 8) & 255, value & 255


def _linetype(v) -> str:
    name = str(v).strip().lower().replace(" ", "_")
    if name not in _LINETYPES:
        raise RecipeError(f"unknown linetype {v!r}; use {', '.join(sorted(set(_LINETYPES) - {'solid', 'centre', 'dotted', 'dash_dot'}))}")
    return _LINETYPES[name]


def _lineweight(v) -> int:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 2.11:
        raise RecipeError("\"lineweight\" must be a pen width in millimetres, from 0 to 2.11 "
                          "(0.25 is a normal line, 0.5 a thick one)")
    return min(_LINEWEIGHTS, key=lambda w: abs(w - v * 100))


def _dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _nice(v: float) -> float:
    """The nearest of 1, 2, 2.5, 5 × a power of ten — a sensible text height."""
    if v <= 0:
        return 1.0
    k = math.floor(math.log10(v))
    return min((m * 10 ** k for m in (1, 2, 2.5, 5, 10)), key=lambda x: abs(math.log(x / v)))


def _round(v: float) -> float:
    v = round(v, 6)
    return float(f"{v:.9g}") if v else 0.0


def _extents(entities) -> tuple[float, float, float, float] | None:
    from ezdxf import bbox
    if not entities:
        return None
    box = bbox.extents(entities, fast=True)
    if not box.has_data:
        return None
    return box.extmin.x, box.extmin.y, box.extmax.x, box.extmax.y


def _plain(e) -> str:
    text = e.dxf.text if e.dxftype() == "TEXT" else e.plain_text()
    return " ".join(text.split())[:60]


def _dimension_texts(doc, e) -> list:
    if e.dxftype() != "DIMENSION":
        return []
    block = doc.blocks.get(e.dxf.get("geometry", ""))
    return list(block.query("MTEXT")) if block is not None else []


def _text_box(e) -> tuple[float, float, float, float] | None:
    """A label's box from its font's measurements (ezdxf's own box for MTEXT runs too tall)."""
    from ezdxf.math import Vec2
    from ezdxf.tools import text_size
    try:
        if e.dxftype() == "TEXT":
            return _extents([e])
        size = text_size.mtext_size(e)
        w, h = size.total_width, size.total_height
        col, row = (e.dxf.attachment_point - 1) % 3, (e.dxf.attachment_point - 1) // 3
        x0, y1 = -w * col / 2, h * row / 2          # top-left corner relative to the insert
        angle = math.radians(e.dxf.get("rotation", 0.0))
        if e.dxf.hasattr("text_direction"):
            d = e.dxf.text_direction
            angle = math.atan2(d[1], d[0])
        ins = Vec2(e.dxf.insert)
        pts = [ins + Vec2(x, y).rotate(angle) for x, y in
               ((x0, y1), (x0 + w, y1), (x0, y1 - h), (x0 + w, y1 - h))]
        return (min(p.x for p in pts), min(p.y for p in pts),
                max(p.x for p in pts), max(p.y for p in pts))
    except Exception:
        return None


def _union(boxes):
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))
