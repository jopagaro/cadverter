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
legible. What a drafter would decide — pens, rows of dimensions, where callouts go, room
between views — is in ``drafting.py``, the marks that refer to other sheets in ``marks.py``, and
the sheet with its title block, notes and tables in ``sheet.py``. ``drawing_preview`` flattens a
document into the vector JSON the app's 2D view draws; ``drawing_svg`` writes it as an SVG.

Requires ezdxf (the ``dxf`` extra).
"""

from __future__ import annotations

import io
import math
import re
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from .build import RecipeError, _label, _number
from .drafting import SIDES, Drafting, _trim, feet_and_inches, layer_look, spread
from .marks import MARKS, Marks
from .sheet import TITLE_BLOCKS, Sheet

MAX_ATTEMPTS = 30          # drawings tried to find a scale and room for everything
MAX_STEPS = 300
MAX_LINES = 20000          # points in one "lines" step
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
_TEXT_ON_PAPER = 3.5       # paper mm: notes and dimension text (3 on A3 and smaller)
_DASH_ON_PAPER = 4.0       # paper mm: one dash of a dashed line
_HATCH_ON_PAPER = 3.175    # paper mm between hatch lines (the patterns' own spacing)

_BOLD = "CADVERT-BOLD"     # the text style of titles and headings

_STYLE = {"layer", "color", "linetype", "lineweight"}
_COMMON = {"op", "id", "note"}
_COPY = {"pattern", "mirror"}
_CLOSED = {"hatch", "outline", "holes"}
_FIELDS = {
    "line":        {"from", "to"} | _STYLE | _COPY,
    "polyline":    {"points", "closed", "corner_radius"} | _CLOSED | _STYLE | _COPY,
    "lines":       {"lines", "closed"} | _STYLE | _COPY,
    "rect":        {"corner", "center", "size", "corner_radius", "angle"} | _CLOSED | _STYLE | _COPY,
    "circle":      {"center", "diameter", "radius", "center_mark", "callout"} | _CLOSED | _STYLE | _COPY,
    "arc":         {"center", "radius", "diameter", "start_angle", "end_angle", "from", "through",
                    "to"} | _STYLE | _COPY,
    "ellipse":     {"center", "size", "angle", "hatch", "outline"} | _STYLE | _COPY,
    "slot":        {"center", "length", "width", "angle"} | _CLOSED | _STYLE | _COPY,
    "polygon":     {"center", "sides", "across_flats", "diameter", "angle"} | _CLOSED | _STYLE | _COPY,
    "wall":        {"points", "thickness", "closed", "justify", "hatch", "openings"} | _STYLE | _COPY,
    "symbol":      {"name", "at", "angle", "size"} | _STYLE | _COPY,
    "stairs":      {"corner", "center", "size", "direction", "steps"} | _STYLE,
    "bolt_circle": {"center", "diameter", "count", "hole", "start_angle", "callout"} | _STYLE,
    "section_line": {"from", "to", "label", "looking", "sheet"},
    "elevation_mark": {"at", "looking", "label", "sheet", "around"},
    "detail_mark": {"center", "diameter", "radius", "size", "label", "sheet", "angle"},
    "level_mark":  {"at", "side", "text", "value"},
    "grid_line":   {"from", "to", "label", "bubble"},
    "text":        {"text", "at", "height", "align", "angle", "style"} | _STYLE | _COPY,
    "leader":      {"points", "at", "text", "height", "balloon"} | _STYLE,
    "center_mark": {"center", "size"} | _STYLE | _COPY,
    "dimension":   {"type", "from", "to", "points", "along", "side", "around", "offset", "center", "radius",
                    "diameter", "angle", "text"} | {"layer", "color"},
    "view_title":  {"text", "at", "under", "number"},
    "notes":       {"items", "title", "at"},
    "table":       {"columns", "rows", "title", "at"},
    "north_arrow": {"at", "angle"},
    "scale_bar":   {"at"},
    "cover":       {"title", "lines"},
    "sheet":       {"size", "orientation", "scale", "title", "number", "revision", "drawn_by",
                    "checked_by", "date", "company", "project", "material", "finish", "tolerances",
                    "address", "page", "title_block"},
}
_DEFAULT_LAYER = {"text": "TEXT", "wall": "WALLS"}          # everything else: OUTLINE
# Text sizes next to a drawing's normal text: whole labels, and the lines of a "label".
_TEXT_STYLES = {"normal": 1.0, "title": 1.5, "label": 1.0, "note": 0.75}
# Drawn once the rest is placed, because they go in what the sheet has left.
_AFTER_FRAME = ("cover", "notes", "table", "north_arrow", "scale_bar")
# Steps that point at the drawing rather than being part of it: no view's size, nor what is
# measured, goes by them.
_POINTERS = {"section_line", "detail_mark"}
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
    ratio: float | None = None                 # the same as a number: 50
    fits: bool = True                          # everything lies inside the frame
    fill: float = 1.0                          # how much of the sheet's room it takes, across or up
    sheet: str | None = None                   # "A3 landscape"
    paper: tuple[float, float] | None = None   # the sheet's width and height in millimetres
    sheet_box: tuple[float, float, float, float] | None = None   # where the paper lies, in drawing units
    entity_count: int = 0
    moved: list[str] = field(default_factory=list)    # how views were moved apart to make room


def build_drawing(recipe: dict, max_steps: int = MAX_STEPS, building: bool = False) -> DrawingResult:
    """Draw what a recipe describes. Raises RecipeError naming the step that failed. Sheets worked
    out from a building take more steps than anyone would write, so there the limit is higher.
    ``building`` says it is one of a set of plans, dimensioned as they are whatever is on it."""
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
    if len(steps) > max_steps:
        raise RecipeError(f"A recipe can have at most {max_steps} steps")
    units = str(recipe.get("units", "mm")).strip().lower()
    if units not in _UNITS:
        raise RecipeError(f"\"units\" must be one of {', '.join(_UNITS)}")
    name = str(recipe.get("name") or "Drawing").strip()[:80] or "Drawing"
    text_height = None
    if recipe.get("text_height") is not None:
        text_height = _positive(recipe, "text_height")

    first, room = 0, ([], [])
    for _ in range(MAX_ATTEMPTS):
        d = _draw({**recipe, "steps": spread(steps, room)}, name, units, text_height, first, building)
        # Dimensions, callouts and titles take room too: views that crowd each other move apart,
        # and what doesn't fit the sheet goes to the next scale.
        more = d.more_room(room, d.paper_unit)
        if more:
            room = more
        elif d.overflow and d.scale_index is not None:
            first = d.scale_index + 1
        else:
            break
    if any(room):
        d.moved = [f"everything {'right of x' if axis == 0 else 'above y'} = {where:.4g} by {much:.4g}"
                   for axis in (0, 1) for where, much in room[axis]]
    return DrawingResult(doc=d.doc, name=name, units=units, warnings=d.warnings,
                         steps=d.step_summaries(), extents=d.extents, scale=d.scale_label, ratio=d.ratio, fits=d.fits, fill=d.fill,
                         sheet=d.sheet_label, paper=_sheet_size(d.sheet[1]) if d.sheet else None, sheet_box=d.sheet_box,
                         entity_count=len(d.doc.modelspace()), moved=d.moved)


def _draw(recipe: dict, name: str, units: str, text_height: float | None, first_scale: int,
          building: bool = False) -> _Drawing:
    """One attempt at a recipe, on a sheet at the first scale it could fit, from ``first_scale``."""
    import ezdxf

    code, mm_per_unit = _UNITS[units]
    doc = ezdxf.new("R2018", setup=["linetypes"], units=code)
    doc.header["$MEASUREMENT"] = 0 if units in ("in", "ft") else 1
    doc.header["$PROJECTNAME"] = name
    # CAD programs draw the default style with a stick font.
    doc.styles.get("Standard").dxf.font = "arial.ttf"
    doc.styles.add(_BOLD, font=_bold_font())
    d = _Drawing(doc, units, mm_per_unit, text_height)
    d.name, d.first_scale = name, first_scale
    d.architectural |= building
    d.declare_layers(recipe.get("layers"))

    for i, step in enumerate(recipe["steps"], start=1):
        label = _label(i, step)
        try:
            if not isinstance(step, dict):
                raise RecipeError("each step must be an object with an \"op\"")
            op = step.get("op")
            if not isinstance(op, str) or op not in _FIELDS:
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
    return d


def write_dxf(doc, path) -> None:
    with _as_cad_expects(doc):
        doc.saveas(str(path))


def dxf_bytes(doc) -> bytes:
    """The drawing as the contents of a DXF file."""
    out = io.StringIO()
    with _as_cad_expects(doc):
        doc.write(out)
    return doc.encode(out.getvalue())


@contextmanager
def _as_cad_expects(doc):
    """While it is saved, a drawing's bold text is in the font CAD programs know by this file name."""
    bold = doc.styles.get(_BOLD) if _BOLD in doc.styles else None
    here = bold.dxf.font if bold is not None else ""
    if bold is not None:
        bold.dxf.font = "arialbd.ttf"
        bold.set_extended_font_data("Arial", bold=True)
    try:
        yield
    finally:
        if bold is not None:
            bold.dxf.font = here
            bold.discard_extended_font_data()


def _bold_font() -> str:
    """The file that bold Arial, or the next best thing, is in on this computer."""
    from ezdxf.fonts import fonts

    names = ("arialbd.ttf", "Arial Bold.ttf", "LiberationSans-Bold.ttf", "DejaVuSansCondensed-Bold.ttf", "DejaVuSans-Bold.ttf")
    return next((name for name in names if fonts.font_manager.has_font(name)), "arial.ttf")


class _Drawing(Drafting, Marks, Sheet):
    def __init__(self, doc, units: str, mm_per_unit: float, text_height: float | None):
        self.doc = doc
        self.msp = doc.modelspace()
        self.units = units
        self.mm_per_unit = mm_per_unit
        self.text_height = text_height        # None: worked out at the end
        self.warnings: list[str] = []
        self.made: dict[int, list] = {}       # step → entities it drew
        self.ops: dict[int, dict] = {}
        self.auto_text: list[tuple] = []      # (text, share of the normal height), sized at the end
        self.explicit_text: list[float] = []          # heights the recipe gave
        self.hatches: list[tuple] = []                # (hatch, pattern, scale, angle), sized at the end
        self.dimensions: list[tuple[int, dict]] = []
        self.leaders: list[tuple[int, dict]] = []
        self.sheet: tuple[int, dict] | None = None
        self.extents = None
        self.scale_label = None
        self.sheet_label = None
        self.name = "Drawing"
        self.step = 0                         # the step being drawn
        self.first_scale = 0                  # where in the list of scales to start
        self.scale_index: int | None = None   # the one used, unless the recipe named it
        self.overflow = False                 # the sheet was too small for everything, with air round it
        self.fits = True                      # everything is inside the frame
        self.fill = 1.0                       # how much of the room on the sheet it takes
        self.architectural = units in ("m", "ft")
        self.wall_units: list[tuple[int, int]] = []   # (step, entities in each copy of its wall)
        self.nudges: list[tuple] = []         # (text, the way to move it, in text heights)
        self.center_marks: list[tuple] = []   # (line, radius of the circle it marks)
        self.callouts: list[tuple] = []       # (step, point, radius, text, in a ring or not) to find room for
        self.late: list[tuple] = []           # (step, op, its fields), sized to the drawing
        self.details: list[tuple] = []        # (step, centre, radius, its fields) of ringed details
        self.ground: list[tuple] = []         # boxes of the lines drawn for the ground
        self.marked: list[tuple] = []         # boxes of the bubbles and heights round the views
        self.view_boxes: list[tuple] = []
        self.rows: dict[int, tuple] = {}      # dimension step → (side, view, row)
        self.row_counts: dict[str, int] = {}
        self.sheet_box = None                 # the paper, and the frame on it, in drawing units
        self.frame = None
        self.scale_bar_at = None              # its lower left corner on the sheet
        self.layout = None                    # where everything on the sheet goes, in paper millimetres
        self.on_sheet = None                  # paper millimetres → drawing units
        self.words_only = False               # a sheet of tables and notes, without a drawing
        self.on_paper = _TEXT_ON_PAPER        # the height of the drawing's text there
        self.text_widths: dict[tuple, float] = {}     # (text, bold) → its width at height 1
        self.ratio: float | None = None
        self.paper_unit = 1.0                 # drawing units per paper millimetre
        self.runs: dict[int, tuple] = {}      # walls: their points, whether a ring, and the cuts in them
        self.axes: list = []                  # centre lines
        self.tagged = False                   # doors or windows have tags
        self.beside: list[tuple] = []         # (point, box): annotation, and what it belongs to
        self.titled: set[tuple] = set()       # the views with a title
        self.moved: list[str] = []
        self.obstacles = None                 # what new labels keep clear of, once all else is drawn
        self.taken: list[tuple] = []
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
        spec = {**layer_look(name), **spec}       # what the recipe leaves out is what's usual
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
            self._make_layer(name, {})
        return name

    def _attribs(self, s: dict, default_layer: str = "OUTLINE") -> dict:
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
        self.step = i
        self.ops[i] = {"op": op, **({"id": s["id"]} if s.get("id") else {})}
        self.label = _label(i, s)
        if op == "dimension":
            _check_dimension(s)
            self.dimensions.append((i, s))
            return
        if op == "leader":
            _check_leader(s)
            if "points" in s:
                self.leaders.append((i, s))
            else:
                self.callouts.append((i, _xy(s, "at"), 0.0, _text(s, "text"), s.get("balloon")))
            return
        if op == "sheet":
            if self.sheet is not None:
                raise RecipeError(f"a drawing has one sheet; step {self.sheet[0]} already added it")
            _sheet_size(s)            # check it now, draw it at the end
            self.sheet = (i, s)
            return

        made = getattr(self, f"_op_{op}")(s)
        if op == "wall":
            self.wall_units.append((i, len(made)))
        self.made[i] = self._copies(made, s)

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

    def _op_lines(self, s: dict) -> list:
        """Many lines of one kind in one step: boards, tiles, joists."""
        raw, closed = s.get("lines"), _bool(s, "closed", False)
        if not isinstance(raw, list) or not raw:
            raise RecipeError("\"lines\" must list lines, each a list of points: [[[0, 0], [100, 0]], [[0, 50], [100, 50]]]")
        if sum(len(one) for one in raw if isinstance(one, list)) > MAX_LINES:
            raise RecipeError(f"one step can draw lines with at most {MAX_LINES} points in all")
        attribs = self._attribs(s)
        return [self._add_loop(("poly", _path(one, f"lines[{k}]", closed), closed), attribs) for k, one in enumerate(raw)]

    def _op_rect(self, s: dict) -> list:
        return self._closed_shape(s, ("poly", _rect_points(s), True))

    def _op_circle(self, s: dict) -> list:
        c, r = _xy(s, "center"), _radius(s)
        made = self._closed_shape(s, ("circle", c, r))
        if _bool(s, "center_mark", False):
            made += self._center_mark(c, 2 * r, {"layer": self._layer("CENTER")})
        callout = s.get("callout", False)
        if callout is not False:
            if callout is True:
                n = len(_pattern_matrices(s["pattern"])) if "pattern" in s else 1
                n *= 2 if "mirror" in s else 1
                callout = f"{n}x Ø<>" if n > 1 else "Ø<>"
            text = _text({"callout": callout}, "callout")
            if "<>" not in text and not any(ch.isdigit() for ch in text):
                text = f"Ø<> {text}"
            self.callouts.append((self.step, c, r, text.replace("<>", _trim(2 * r)), False))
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
        sides = {"center": (t / 2, -t / 2), "left": (0.0, t), "right": (0.0, -t)}.get(str(justify))
        if sides is None:
            raise RecipeError("\"justify\" must be \"center\", \"left\" or \"right\"")
        attribs = self._attribs(s, "WALLS")
        self.architectural = True
        openings = s.get("openings") or []
        jambs: list = []
        cuts: list = []
        if openings:
            pieces, jambs = self.wall_chunks(pts, sides, closed, openings)
            cuts = [self._opening_cut(o, pts, len(pts) if closed else len(pts) - 1, t)[:3] for o in openings]
            loops = [("poly", [(x, y, 0.0) for x, y in piece], True) for piece in pieces]
        else:
            one, two = ([tuple(v)[:2] for v in offset_vertices_2d(pts, off, closed=closed)] for off in sides)
            if closed:
                loops = [("poly", [(x, y, 0.0) for x, y in one], True),
                         ("poly", [(x, y, 0.0) for x, y in two], True)]
            else:
                loops = [("poly", [(x, y, 0.0) for x, y in one + two[::-1]], True)]
        self.runs[self.step] = ([tuple(p)[:2] for p in pts], closed, cuts)
        made = [self._add_loop(loop, attribs) for loop in loops]
        hatch = s.get("hatch", {"pattern": "solid", "color": 253})
        if hatch not in (None, False, "none"):
            made.append(self._hatch(loops, hatch))
        for opening, one, two in jambs:
            made += self.draw_opening(opening, one, two)
        return made

    def _op_text(self, s: dict) -> list:
        text = _text(s, "text")
        at = _xy(s, "at")
        align = s.get("align", "left")
        if not isinstance(align, str) or align not in _ALIGN:
            raise RecipeError(f"\"align\" must be one of {', '.join(_ALIGN)}")
        angle = _number(s, "angle", default=0.0)
        height = _positive(s, "height") if "height" in s else None
        style = s.get("style", "normal")
        if not isinstance(style, str) or style not in _TEXT_STYLES:
            raise RecipeError(f"\"style\" must be one of {', '.join(_TEXT_STYLES)}")
        attribs = self._attribs(s, "TEXT")
        if attribs["layer"].upper() == "OPENING TAGS":
            self.tagged = True
        return [self._add_text(text, at, height, align, angle, attribs, _TEXT_STYLES[style], style == "label")]

    def _add_text(self, text: str, at, height, align: str, angle: float, attribs: dict, factor: float = 1.0,
                  heading: bool = False):
        """Text at a height of its own, or (None) sized at the end. With ``heading``, the first
        line is larger than the rest: a room's name over its size."""
        from ezdxf.enums import TextEntityAlignment

        h = height or 1.0
        if "\n" in text:
            content = text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")
            lines = content.split("\n")
            if heading:
                content = "\\P".join([f"{{\\H1.3x;{lines[0]}}}", *(f"{{\\H0.85x;{ln}}}" for ln in lines[1:])])
                # Viewers that work out the width themselves miss the larger size, and wrap it.
                attribs = {**attribs, "width": h * 1.15 * max(
                    self._text_width(ln, 1.3 if k == 0 else 0.85) for k, ln in enumerate(text.split("\n")))}
            entity = self.msp.add_mtext(content.replace("\n", "\\P"), dxfattribs={
                **attribs, "char_height": h, "insert": at, "attachment_point": _ATTACH[align],
                "rotation": angle})
        else:
            entity = self.msp.add_text(text, height=h, rotation=angle, dxfattribs=attribs)
            entity.set_placement(at, align=TextEntityAlignment[_ALIGN[align]])
        if height is None:
            self.auto_text.append((entity, factor))
        else:
            self.explicit_text.append(height)
        return entity

    def _op_center_mark(self, s: dict) -> list:
        return self._center_mark(_xy(s, "center"), _positive(s, "size"), self._attribs(s, "CENTER"))

    def _center_mark(self, c, size: float, attribs: dict) -> list:
        reach = size / 2                    # and a little past it, once the scale is known
        lines = [self.msp.add_line((c[0] - reach, c[1]), (c[0] + reach, c[1]), dxfattribs=attribs),
                 self.msp.add_line((c[0], c[1] - reach), (c[0], c[1] + reach), dxfattribs=attribs)]
        self.center_marks += [(line, reach) for line in lines]
        return lines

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
        hatch = self.msp.add_hatch(color=attribs.get("color", 256), dxfattribs=attribs)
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
            hatch.set_pattern_fill(pattern, color=hatch.dxf.color, scale=1.0, angle=_number(spec, "angle", default=0.0))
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
        for text, factor in list(self.auto_text):
            if text is e:
                self.auto_text.append((copy, factor))
        for line, radius in list(self.center_marks):
            if line is e:
                self.center_marks.append((copy, radius))
        for text, way in list(self.nudges):
            if text is e:
                turned = m.transform_direction((*way, 0))
                self.nudges.append((copy, (turned.x, turned.y)))
        for hatch, pattern, scale, angle in list(self.hatches):
            if hatch is e:
                self.hatches.append((copy, pattern, scale, angle))
        return copy

    # ── the end: sizes from the scale, dimensions, leaders, the sheet ─────────

    def finish(self) -> None:
        self.join_walls()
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
                self.words_only = self.sheet is not None and any(op in ("table", "notes", "cover") for _, op, _ in self.late)
                if not self.words_only:
                    raise RecipeError("The drawing has nothing in it to measure")
                pts = [(0.0, 0.0)]
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            box = (min(xs), min(ys), max(xs), max(ys))
        span = max(box[2] - box[0], box[3] - box[1], MIN_SIZE)
        # Centre lines reach past the shape they belong to; dimensions line up on the shape.
        def axis(e) -> bool:
            return bool(re.search(r"CENT(ER|RE)|AXIS|AXES|PCD", e.dxf.layer.upper()))

        self.axes = [e for e in geometry if e.dxftype() == "LINE" and axis(e)]
        pointers = {id(e) for i, op in self.ops.items() if op["op"] in _POINTERS for e in self.made.get(i, [])}
        ground = [e for e in geometry if re.search(r"\bGROUND\b|\bGRADE\b", e.dxf.layer.upper())
                  and (e.dxftype() in ("LINE", "ARC") or e.dxftype() == "LWPOLYLINE" and not e.closed)]
        self.ground = [b for b in (_extents([e]) for e in ground) if b]
        pointers |= {id(e) for e in ground}          # it runs on past the building that is measured
        solid = [e for e in geometry if not axis(e) and id(e) not in pointers] or geometry
        self.view_boxes = self.views(solid, span) or [box]
        self.plan_dimensions(self.view_boxes)

        f = None                                  # drawing units per paper mm
        if self.sheet is not None:
            if max(_sheet_size(self.sheet[1])) <= 432:
                self.on_paper = 3.0
            f = self._sheet_scale(box)
        on_paper = self.on_paper
        if self.text_height is None:
            self.text_height = (on_paper * f) if f else _nice(span / 36)
        if f is None:
            f = self.text_height / on_paper
        self.paper_unit = f
        th = self.text_height

        for line, radius in self.center_marks:    # a little past the circle, whatever its size
            (ax, ay, _), (bx, by, _) = line.dxf.start, line.dxf.end
            k = (radius + min(max(radius * 0.4, 1.5 * f), 4 * f)) / math.hypot(bx - ax, by - ay)
            cx, cy = (ax + bx) / 2, (ay + by) / 2
            line.dxf.start, line.dxf.end = (cx + (ax - bx) * k, cy + (ay - by) * k), (cx + (bx - ax) * k, cy + (by - ay) * k)
        for e, factor in self.auto_text:
            e.dxf.set("char_height" if e.dxftype() == "MTEXT" else "height", th * factor)
            if e.dxf.hasattr("width") and e.dxftype() == "MTEXT":
                e.dxf.width *= th * factor                 # it was set for text of height 1
        for e, (dx, dy) in self.nudges:
            for key in ("insert", "align_point"):
                if e.dxf.hasattr(key):
                    p = e.dxf.get(key)
                    e.dxf.set(key, (p[0] + dx * th, p[1] + dy * th))
        dashed = self._pattern("DASHED")
        self.doc.header["$LTSCALE"] = _DASH_ON_PAPER * f / (dashed[0] if dashed else 1.27)
        self.doc.header["$TEXTSIZE"] = th
        for hatch, pattern, scale, angle in self.hatches:
            # A drawing in inches gets its patterns from a table in inches.
            own = 3.175 if self.doc.header["$MEASUREMENT"] else 0.125
            hatch.set_pattern_fill(pattern, color=hatch.dxf.color, scale=f * scale * _HATCH_ON_PAPER / own, angle=angle)
        for height in self.explicit_text:
            if height < span / 400:
                self.warnings.append(f"Text {height:g} {self.units} high is too small to read on a "
                                     f"drawing {span:.4g} {self.units} across.")
            elif height > span / 3:
                self.warnings.append(f"Text {height:g} {self.units} high is very large for a drawing "
                                     f"{span:.4g} {self.units} across.")

        self._dimstyle(th)
        self._late([job for job in self.late if job[1] == "section_line" and "sheet" not in job[2]], th, f)
        round_ones = []
        for i, s in self.dimensions:
            if s.get("type") in ("radius", "diameter"):
                round_ones.append((i, s))         # these look for room once the others are in place
            else:
                self.made[i] = self._guarded(i, s, lambda i=i, s=s: self._dimension(i, s, th, f))
                if s.get("type") != "angular":
                    box, pts = _extents(self.made[i]), self._measured(s)
                    self.beside.append(((sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)), box))
        if any(op in MARKS for _, op, _ in self.late):
            self.place_marks(th, f)
        for i, s in self.leaders:
            self.made[i] = self._leader(s, th)
        for i, s in round_ones:
            self.made[i] = self._guarded(i, s, lambda i=i, s=s: self._dimension(i, s, th, f))
        self.place_details(th)
        self.place_callouts(th, f)
        self.clear_numbers(th)
        self._late([job for job in self.late if job[1] == "view_title"
                    or job[1] in _AFTER_FRAME and "at" in job[2]], th, f)

        after = [job for job in self.late if job[1] in _AFTER_FRAME and "at" not in job[2]]
        if self.sheet is not None:
            i, s = self.sheet
            self.made[i] = self._guarded(i, s, lambda: self._draw_sheet(s, f, th))
        self._late(after, th, f)
        self.clear_hatches(th)

        self.extents = _extents(self._everything())
        self._far_away()
        self._crowded_text(th)
        self.doc.header["$DIMSTYLE"] = "CADVERT"
        try:
            from ezdxf import zoom
            x0, y0, x1, y1 = _union([self.extents, *([self.sheet_box] if self.sheet_box else [])])
            px, py = (x1 - x0) * .025, (y1 - y0) * .025
            zoom.window(self.msp, (x0 - px, y0 - py), (x1 + px, y1 + py))
        except Exception:
            pass

    @staticmethod
    def _guarded(i: int, s: dict, draw):
        try:
            return draw()
        except RecipeError as exc:
            raise RecipeError(f"{_label(i, s)}: {exc}", step=i) from None
        except Exception as exc:
            raise RecipeError(f"{_label(i, s)}: couldn't draw this ({exc})", step=i) from None

    def _late(self, jobs: list, th: float, f: float) -> None:
        for i, op, s in jobs:
            drawn = self._guarded(i, s, lambda op=op, s=s: getattr(self, f"_late_{op}")(s, th, f))
            self.made[i] = self.made.get(i, []) + drawn

    def _dimstyle(self, th: float) -> None:
        decimals = {"mm": 2, "cm": 2, "m": 3, "in": 3, "ft": 2}[self.units]
        common = {
            "dimtxt": th, "dimasz": th * 0.95, "dimexo": th * 0.4, "dimexe": th * 0.5,
            "dimgap": th * 0.3, "dimcen": 0, "dimtad": 1, "dimtih": 0, "dimtoh": 0,
            "dimdec": decimals, "dimzin": 8, "dimdsep": ord("."), "dimlunit": 2,
            "dimclrd": 256, "dimclre": 256, "dimclrt": 256, "dimtxsty": "Standard",
            "dimatfit": 3, "dimtmove": 0, "dimscale": 1,
        }
        self.doc.dimstyles.new("CADVERT", dxfattribs=common)
        # Buildings and land are dimensioned with ticks instead of arrows.
        ticks = self.doc.dimstyles.new("CADVERT-TICKS", dxfattribs={**common, "dimasz": th * 0.75, "dimdle": th * 0.4})
        ticks.set_arrows(blk="ARCHTICK", blk1="ARCHTICK", blk2="ARCHTICK")
        # Round ones read level, at the end of a leader.
        self.doc.dimstyles.new("CADVERT-ROUND", dxfattribs={**common, "dimtoh": 1, "dimtih": 1, "dimtad": 0, "dimtmove": 1,
                                                                    "dimtofl": 0})

    def _dimension(self, i: int, s: dict, th: float, f: float) -> list:
        attribs = self._attribs(s, "DIMENSIONS")
        kind = s.get("type", "linear")
        text = _text(s, "text") if "text" in s else None
        style = "CADVERT-TICKS" if self.architectural else "CADVERT"

        def words(measured: float) -> dict:
            """The text to print, when it isn't just the number."""
            shown = text
            if self.units == "ft" and kind not in ("angular", "radius", "diameter"):
                shown = (text or "<>").replace("<>", feet_and_inches(measured))
            # Nobody builds a wall to a tenth of a millimetre.
            whole = self.architectural and self.units == "mm" and measured >= 100
            return {**({} if shown is None else {"text": shown}), **({"override": {"dimdec": 0}} if whole else {})}

        if kind in ("linear", "horizontal", "vertical", "aligned", "chain"):
            points = self._measured(s)
            if i in self.rows:
                side, at = self.row_offset(i, f)
                kind = "horizontal" if side in ("top", "bottom") else "vertical"
            elif kind == "chain":
                raise RecipeError("a chain places itself: leave \"offset\" out")
            else:
                a, b = points
                off = _number(s, "offset", default=th * 2.5)
                if kind == "linear":
                    kind = ("horizontal" if abs(a[1] - b[1]) < 1e-9 else
                            "vertical" if abs(a[0] - b[0]) < 1e-9 else "aligned")
                if kind == "aligned":
                    dim = self.msp.add_aligned_dim(p1=a, p2=b, distance=off, dimstyle=style, dxfattribs=attribs,
                                                   **words(_dist(a, b)))
                    dim.render()
                    return [dim.dimension]
                k = 1 if kind == "horizontal" else 0
                at = (max(a[k], b[k]) if off >= 0 else min(a[k], b[k])) + off
            made = []
            k = 0 if kind == "horizontal" else 1
            points = sorted(points, key=lambda p: p[k]) if len(points) > 2 else points
            for a, b in zip(points, points[1:]):
                if abs(a[k] - b[k]) < MIN_SIZE:
                    if len(points) > 2:
                        continue
                    raise RecipeError(f"there is nothing to measure {'across' if k == 0 else 'up'} between the two points")
                measured = abs(a[k] - b[k])
                dim = self.msp.add_linear_dim(base=(a[0], at) if k == 0 else (at, a[1]), p1=a, p2=b, angle=90 * k,
                                              dimstyle=style, dxfattribs=attribs, **words(measured))
                dim.render()
                made.append(dim.dimension)
            return made
        if kind in ("radius", "diameter"):
            c, r = _xy(s, "center"), _radius(s)
            if text is not None:          # the R or Ø comes with the measured number
                text = re.sub(r"(?:%%[cC]|[Ø⌀∅øR])\s*(?=<>)", "", text)
            add = self.msp.add_radius_dim if kind == "radius" else self.msp.add_diameter_dim
            mark, size = ("R", r) if kind == "radius" else ("Ø", 2 * r)
            shown = (text or "<>").replace("<>", mark + _trim(size))
            spot = self.find_room(c, r, shown, th, _number(s, "angle") if "angle" in s else None)
            dim = add(center=c, radius=r, location=spot.elbow, dimstyle="CADVERT-ROUND", dxfattribs=attribs, **words(r))
            dim.render()
            self._settle(dim.dimension, spot, th)
            self.obstacles.add([dim.dimension])
            self.beside.append((c, _union([spot.box, (*spot.elbow, *spot.elbow)])))
            return [dim.dimension]
        if kind != "angular":
            raise RecipeError(f"\"type\" must be one of {', '.join(_DIMENSIONS)}")
        c, p1, p2 = _xy(s, "center"), _xy(s, "from"), _xy(s, "to")
        a1 = math.atan2(p1[1] - c[1], p1[0] - c[0])
        a2 = math.atan2(p2[1] - c[1], p2[0] - c[0])
        sweep = (a2 - a1) % (2 * math.pi)
        if sweep < 1e-9:
            raise RecipeError("\"from\" and \"to\" lie in the same direction from the center")
        reach = min(_dist(c, p1), _dist(c, p2))
        r = _number(s, "offset") if "offset" in s else reach * 0.7
        if r <= 0:
            raise RecipeError("\"offset\" (the dimension arc's radius) must be more than zero")
        mid = a1 + sweep / 2
        dim = self.msp.add_angular_dim_3p(base=(c[0] + r * math.cos(mid), c[1] + r * math.sin(mid)), center=c, p1=p1,
                                          p2=p2, dimstyle="CADVERT", dxfattribs=attribs, **words(0.0))
        dim.render()
        return [dim.dimension]

    def _leader(self, s: dict, th: float) -> list:
        attribs = self._attribs(s, "DIMENSIONS")
        pts = [_vec2(p, f"points[{k}]") for k, p in enumerate(s["points"])]
        made = []
        for a, b in zip(pts, pts[1:]):
            made.append(self.msp.add_line(a, b, dxfattribs=attribs))
        # A filled arrowhead at the first point, pointing at it.
        (x0, y0), (x1, y1) = pts[0], pts[1]
        ang = math.atan2(y1 - y0, x1 - x0)
        size = th * 0.95
        left = (x0 + size * math.cos(ang + 0.2), y0 + size * math.sin(ang + 0.2))
        right = (x0 + size * math.cos(ang - 0.2), y0 + size * math.sin(ang - 0.2))
        made.append(self.msp.add_solid([(x0, y0), left, right], dxfattribs=attribs))
        text = _text(s, "text")
        (xa, _), (xb, yb) = pts[-2], pts[-1]
        rightwards = xb >= xa
        at = (xb + (th * 0.5 if rightwards else -th * 0.5), yb)
        height = _positive(s, "height") if "height" in s else th
        made.append(self._add_text(text, at, height, "middle_left" if rightwards else "middle_right",
                                   0.0, dict(attribs)))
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

    def _labels(self) -> list[tuple[int, str, tuple]]:
        """Every text on the drawing (not the sheet's own), with its step and its box."""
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
        return labels

    def _crowded_text(self, th: float) -> None:
        """Warn about labels printed over one another — the model can't see the drawing."""
        labels = self._labels()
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
    (AutoCAD's white/black), which a viewer shows in its own text colour. ``texts`` are the words
    among the fills: [text, x and y of its lower left corner, width, height, angle].

    An image in the drawing is shown as its frame. Its file is never opened: a DXF from someone
    else can name any path, and on Windows opening one on another machine signs in to it.
    """
    from ezdxf.addons.drawing import Frontend, config
    from ezdxf.addons.drawing.recorder import (FilledPathsRecord, PathRecord, PointsRecord,
                                               Recorder, SolidLinesRecord)

    msp = doc.modelspace()
    recorder = Recorder()
    cfg = config.Configuration(background_policy=config.BackgroundPolicy.BLACK,
                               lineweight_policy=config.LineweightPolicy.ABSOLUTE,
                               image_policy=config.ImagePolicy.RECT)
    frontend = Frontend(_render_context(doc), recorder, config=cfg)
    words = _note_texts(frontend)
    frontend.draw_layout(msp, finalize=True)
    player = recorder.player()
    box = player.bbox()
    if not box.has_data:
        return {"units": _units_name(doc), "bounds": [0, 0, 1, 1], "strokes": [], "fills": [], "texts": []}
    x0, y0 = box.extmin.x, box.extmin.y
    x1, y1 = box.extmax.x, box.extmax.y
    span = max(x1 - x0, y1 - y0, MIN_SIZE)
    digits = max(0, min(8, 5 - int(math.floor(math.log10(span)))))
    fine, tol = span / 50000, span / 3000      # for lines, whose corners show in print, and for letters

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
                pts = list(sub.flattening(fine))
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
        "texts": [[text, *(round(v, digits) for v in (x, y, w, h)), round(angle, 2)] for text, x, y, w, h, angle in words],
    }


def _note_texts(frontend) -> list[tuple]:
    """Have a frontend, which turns text into outlines, write down every text it draws and where."""
    from ezdxf.addons.drawing.pipeline import prepare_string_for_rendering

    found: list[tuple] = []
    pipeline = frontend.pipeline
    draw = pipeline.draw_text

    def noting(text, transform, properties, cap_height, dxftype="TEXT") -> None:
        draw(text, transform, properties, cap_height, dxftype)
        # A byte that isn't a letter in the file's encoding is half a character to ezdxf: no file can hold it.
        words = prepare_string_for_rendering(text, dxftype).strip().encode("utf-8", "replace").decode("utf-8")
        if words:
            wide = pipeline.text_engine.get_text_line_width(words, properties.font or pipeline.default_font_face, cap_height)
            a, b, up = (transform.transform(p) for p in ((0, 0, 0), (wide, 0, 0), (0, cap_height, 0)))
            found.append((words, a.x, a.y, math.hypot(b.x - a.x, b.y - a.y), math.hypot(up.x - a.x, up.y - a.y),
                          math.degrees(math.atan2(b.y - a.y, b.x - a.x))))

    pipeline.draw_text = noting
    return found


def drawing_svg(doc, paper: tuple[float, float] | None = None) -> str:
    """The drawing as an SVG: dark lines on white. On a sheet (``paper``, in millimetres) the
    page is the paper at the drawing's scale; otherwise it is the drawing's own size, one
    unit to a millimetre, up to A0."""
    from ezdxf.addons.drawing import Frontend, config, layout, svg

    msp = doc.modelspace()
    backend = svg.SVGBackend()
    cfg = config.Configuration(background_policy=config.BackgroundPolicy.WHITE,
                               lineweight_policy=config.LineweightPolicy.ABSOLUTE,
                               image_policy=config.ImagePolicy.RECT)
    Frontend(_render_context(doc), backend, config=cfg).draw_layout(msp, finalize=True)
    if paper:
        page = layout.Page(paper[0], paper[1], layout.Units.mm)
    else:
        page = layout.Page(0, 0, layout.Units.mm, margins=layout.Margins.all(5),
                           max_width=1189, max_height=1189)
    return backend.get_string(page, settings=layout.Settings(fit_page=True))


def _render_context(doc):
    """What ezdxf draws a document with. A text style names the file of its font, and the same font
    is in another file on another system ("arialbd.ttf", "Arial Bold.ttf"): where the file isn't
    there, go by the family and the weight the style also gives."""
    from ezdxf.addons.drawing import RenderContext
    from ezdxf.fonts import fonts

    context = RenderContext(doc)
    for style in doc.styles:
        family, italic, bold = style.get_extended_font_data()
        if family and not fonts.font_manager.has_font(style.dxf.font):
            face = fonts.find_best_match(family=family, style="Bold" if bold else "Regular", weight=700 if bold else 400,
                                         italic=italic)
            if face is not None:
                context.fonts[style.dxf.name.lower()] = face
    return context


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

_DIMENSIONS = ("linear", "horizontal", "vertical", "aligned", "chain", "radius", "diameter", "angular")


def _check_dimension(s: dict) -> None:
    kind = s.get("type", "linear")
    if kind not in _DIMENSIONS:
        raise RecipeError(f"\"type\" must be one of {', '.join(_DIMENSIONS)}")
    if "side" in s:
        if SIDES.get(str(s["side"]).lower()) is None:
            raise RecipeError("\"side\" must be \"top\", \"bottom\", \"left\" or \"right\"")
        if "offset" in s:
            raise RecipeError("give \"side\" (the dimension finds its own row) or \"offset\", not both")
        if kind in ("aligned", "radius", "diameter", "angular"):
            raise RecipeError(f"{kind} dimensions don't take a \"side\"")
    if "along" in s:
        if kind not in ("linear", "chain"):
            raise RecipeError("only a chain runs \"along\" a wall")
        if not isinstance(s["along"], str) or "side" not in s:
            raise RecipeError("a chain \"along\" a wall needs that wall's \"id\" and the \"side\" to measure")
        if {"points", "from", "to"} & set(s):
            raise RecipeError("a chain \"along\" a wall finds its own points: leave yours out")
    elif kind == "chain":
        raw = s.get("points")
        if not isinstance(raw, list) or len(raw) < 2:
            raise RecipeError("a chain needs \"points\", measured one to the next, or \"along\": a wall's \"id\"")
        for k, p in enumerate(raw):
            _vec2(p, f"points[{k}]")
    elif kind in ("linear", "horizontal", "vertical", "aligned"):
        a, b = _xy(s, "from"), _xy(s, "to")
        if _dist(a, b) < MIN_SIZE:
            raise RecipeError("\"from\" and \"to\" are the same point")
        if "offset" in s:
            _number(s, "offset")
    elif kind in ("radius", "diameter"):
        _xy(s, "center")
        _radius(s)
        _number(s, "angle", default=45.0)
    else:
        for key in ("center", "from", "to"):
            _xy(s, key)
    if "text" in s:
        _text(s, "text")


def _check_leader(s: dict) -> None:
    if s.get("balloon"):
        if "points" in s:
            raise RecipeError("a \"balloon\" finds its own place: give \"at\", the point on the part, not \"points\"")
        if len(_text(s, "text")) > 4:
            raise RecipeError("a \"balloon\" holds an item number: 4 characters at most")
    if "at" in s and "points" not in s:
        _xy(s, "at")
        _text(s, "text")
        return
    raw = s.get("points")
    if not isinstance(raw, list) or len(raw) < 2:
        raise RecipeError("give \"at\" (the arrow's tip; the text finds its own place) or \"points\", at "
                          "least two, starting at the arrow's tip")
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
    if s.get("title_block", "corner") not in TITLE_BLOCKS:
        raise RecipeError("\"title_block\" must be \"corner\", or \"strip\" for one down the right-hand side")
    for key in _FIELDS["sheet"] - {"size", "orientation", "scale"}:
        if key in s and not isinstance(s[key], (str, int, float)):
            raise RecipeError(f"\"{key}\" must be text")
    return (h, w) if orientation == "portrait" else (w, h)


def _sheet_name(s: dict) -> str:
    size = str(s.get("size", "A3")).strip().upper().replace(" ", "_").replace("-", "_")
    return f"{size} {s.get('orientation', 'landscape')}"


def _scale(v) -> tuple[float, float]:
    if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
        return 1, v
    feet = re.fullmatch(r"\s*(?:(\d+)[\s-]+)?(\d+)(?:/(\d+))?\s*(?:\"|''|in)\s*=\s*(\d+)\s*(?:'|ft)(?:\s*-?\s*0\s*(?:\"|'')?)?\s*", str(v))
    if feet and int(feet.group(3) or 1) and int(feet.group(4)):         # 1/4" = 1'-0"
        inches = int(feet.group(1) or 0) + int(feet.group(2)) / int(feet.group(3) or 1)
        real = int(feet.group(4)) * 12 / inches if inches else 0
        if real:
            return 1, int(real) if real.is_integer() else real
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*[:/]\s*(\d+(?:\.\d+)?)\s*", str(v))
    if not m or float(m.group(1)) <= 0 or float(m.group(2)) <= 0:
        raise RecipeError("\"scale\" must be like \"1:50\" (paper:real), \"2:1\" or \"1/4\\\" = 1'-0\\\"\"")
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
    """The nearest of 1, 1.5, 2, 2.5, 3, 4, 5 × a power of ten — a sensible text height."""
    if v <= 0:
        return 1.0
    k = math.floor(math.log10(v))
    return min((m * 10 ** k for m in (1, 1.5, 2, 2.5, 3, 4, 5, 10)), key=lambda x: abs(math.log(x / v)))


def _round(v: float) -> float:
    v = round(v, 6)
    return float(f"{v:.9g}") if v else 0.0


def _extents(entities) -> tuple[float, float, float, float] | None:
    from ezdxf import bbox

    boxes, rest = [], []
    for e in entities:
        box = _text_box(e) if e.dxftype() == "MTEXT" else _simple_box(e)
        if box:
            boxes.append(box)
        elif e.dxftype() != "MTEXT":
            rest.append(e)
    if rest:
        box = bbox.extents(rest, fast=True)
        if box.has_data:
            boxes.append((box.extmin.x, box.extmin.y, box.extmax.x, box.extmax.y))
    return _union(boxes) if boxes else None


def _simple_box(e) -> tuple[float, float, float, float] | None:
    """The box of what most drawings are mostly made of. ezdxf's way round takes fifty times as long."""
    kind = e.dxftype()
    if kind == "LINE":
        (ax, ay, _), (bx, by, _) = e.dxf.start, e.dxf.end
        return min(ax, bx), min(ay, by), max(ax, bx), max(ay, by)
    if kind == "CIRCLE":
        (x, y, _), r = e.dxf.center, e.dxf.radius
        return x - r, y - r, x + r, y + r
    if kind == "LWPOLYLINE" and not e.has_arc and len(e):
        xs, ys = zip(*e.get_points("xy"))
        return float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))      # numpy's are slow to add up
    if kind == "DIMENSION" and e.doc is not None and e.dxf.get("geometry") in e.doc.blocks:
        boxes = []
        for part in e.doc.blocks.get(e.dxf.geometry):
            if part.dxftype() != "POINT":                      # what it measures: not drawn
                box = _insert_box(part) if part.dxftype() == "INSERT" else _extents([part])
                if box:
                    boxes.append(box)
        return _union(boxes) if boxes else None
    return None


def _insert_box(e) -> tuple[float, float, float, float] | None:
    """The box of an arrowhead or a tick: its block's, put where it stands."""
    from ezdxf import bbox

    block = e.doc.blocks.get(e.dxf.name)
    box = bbox.extents(block, fast=True) if block is not None else None
    if box is None or not box.has_data:
        return None
    pts = [e.matrix44().transform((x, y, 0)) for x in (box.extmin.x, box.extmax.x) for y in (box.extmin.y, box.extmax.y)]
    return min(p.x for p in pts), min(p.y for p in pts), max(p.x for p in pts), max(p.y for p in pts)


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
