"""Assemble: several parts put together, from a recipe — how CADVERT makes assemblies.

A recipe defines each distinct part once and then places it any number of times::

    {
      "name": "Cover plate",
      "parts": {
        "base":  {"steps": [{"op": "box", "size": [80, 50, 12]},
                            {"op": "hole", "id": "bolts", "diameter": 5, "depth": 10,
                             "at": [[-30, 0, 12], [30, 0, 12]]}]},
        "cover": {"steps": [{"op": "box", "size": [80, 50, 4]},
                            {"op": "hole", "id": "bolts", "diameter": 6.6, "at": [[-30, 0, 4], [30, 0, 4]]}]},
        "screw": {"standard": "socket_head_screw", "size": "M6", "length": 12}
      },
      "place": [
        {"part": "base"},
        {"part": "cover", "to": "base.top"},
        {"part": "screw", "to": "cover.bolts"}
      ]
    }

A part is a ``build_part`` recipe, a catalogue part (``"standard"``, see hardware.py), or a
sub-assembly: a ``"place"`` list of its own. Placing by coordinates is where such recipes go
wrong, so a part can be put *to* a point of another: the points a recipe names, every hole step
with an ``"id"``, and the middles of a part's sides.

How two points meet is one rule. Every point has an axis that points out of its part, the way
you would look at it, and the two axes are brought face to face. A part that says nothing is put
down by its own origin, which counts as facing down: so it stands on the target with its +Z along
the target's axis — a screw's head up out of its hole, a lid the right way up on its box. The turn
is the shortest there is, seen from the part being put to, so a lid follows a box that is turned.
And a part whose end fits in the hole it is put to can't rest on the rim: it goes in until
something stops it, as a pin or a post would (``_connect``, ``_slide``).

A thread goes into its mate, and a gear's teeth into its neighbour's, at some turns only.
``"spin": "fit"`` finds the one that fits (``_Layout._fitted``), from what threads.py and gears.py
note about how they wound what they made; mating.py does the sums.

The finished assembly is checked the way a fitter would: parts that run into each other, float
free or lie on top of one another come back as warnings (``_Fitter``).
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field, replace

import numpy as np

from .assembly import _is_placeholder_name, fill_colors
from .build import (_PLANES, MAX_COPIES, UNIT_MM, RecipeError, _count, _direction, _length, _number, _plane,
                    _points, _radius, _vec)

MAX_PARTS = 100              # distinct parts
MAX_PLACED = 500             # placed copies, counting what is inside sub-assemblies
CHECK_SECONDS = 20.0         # how long the checks may take before they stop and say so
TOUCHING = 0.5               # mm; parts closer than this hold each other, as a pin in its clearance hole does
PRESS_FIT = 0.05             # mm; an overlap no thicker than this is a fit, not a mistake
_BITE = 0.65                  # how deep a thread is, as a share of its pitch
_THREADED = {"thread", "threaded_rod"}                                  # steps that make a thread
_NOTED = _THREADED | {"gear", "rack", "hole", "keyway", "circlip_groove"}     # steps that note what they make
_PATTERNED = {"threaded_rod", "gear", "rack"}                           # … before their pattern copies it
_BORES = {"cylinder": "height", "threaded_rod": "length"}               # what else makes a hole: its depth

_PART_FIELDS = {"name", "color", "material", "points", "note"}
_RECIPE_FIELDS = {"steps", "units", "params", "shapes"}
_PLACE_FIELDS = {"part", "id", "note", "repeat", "at", "axis", "x_axis", "spin", "rotate", "to", "from", "flip",
                 "offset", "pattern", "mirror"}
_SIDES = {"top": (2, 1), "bottom": (2, -1), "right": (0, 1), "left": (0, -1), "back": (1, 1), "front": (1, -1)}
_STANDARD_COLORS = {"socket_head_screw": "#5b6067", "hex_bolt": "#8f969d", "hex_nut": "#a3a9ae", "washer": "#b4b9bd",
                    "ball_bearing": "#c6cbd0", "countersunk_screw": "#5b6067", "button_head_screw": "#5b6067",
                    "pan_head_screw": "#8f969d",
                    "set_screw": "#4a4f55", "threaded_rod": "#8f969d", "lock_nut": "#a3a9ae", "spring_washer": "#7d848b",
                    "circlip": "#3f444a", "key": "#8f969d", "dowel_pin": "#c6cbd0", "heat_set_insert": "#c9a24b",
                    "stepper_motor": "#3a3d42"}
_STANDARD_COLOR = "#9aa0a6"
_MM = {"mm": 1.0, "in": 25.4}
_X, _Z = np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])


@dataclass
class _Spot:
    """A point parts can be put to: where it is, and which way it faces (out of the part)."""

    at: np.ndarray
    axis: np.ndarray
    hole: float | None = None    # the radius of the hole this is the rim of
    deep: float = 0.0            # … how far it is to the other end
    blind: bool = False          # … and whether that is a bottom
    frame: bool = False          # the part's origin or centre: no side of it, so it has no "out"
    along: np.ndarray | None = None  # which way something long lies in it: a key in its keyway
    sunk: tuple | None = None    # … how deep its counterbore was asked for, and how much of that is below
                                 # the surface all round: on a curved one, less


@dataclass
class _Part:
    """One distinct part or sub-assembly, in its own coordinates (millimetres)."""

    key: str
    name: str
    color: str = ""
    material: str = ""
    shape: object = None
    children: list["_Copy"] = field(default_factory=list)     # a sub-assembly's contents
    points: dict[str, list[_Spot]] = field(default_factory=dict)
    holes: dict[str, list[dict]] = field(default_factory=dict)  # worked out when one is asked for
    standard: dict = field(default_factory=dict)   # what was asked of the catalogue
    size: float = 0.0             # a catalogue fastener's thread diameter
    pitch: float = 0.0
    plain: object = None          # the shape without modelled threads, for measuring and the checks
    features: list = field(default_factory=list)   # its modelled threads and gear teeth, as they were noted
    screw: tuple[float, float] | None = None        # a plain fastener's thread: (radius, depth)
    remake: object = None         # makes the shape with its threads the other hand
    cache: dict = field(default_factory=dict)


@dataclass
class _Copy:
    """One placed copy. *matrix* places the part; *frame* places its named points, and differs
    only for a mirrored copy, where the points swap sides with it."""

    part: _Part
    matrix: np.ndarray
    frame: np.ndarray
    id: str = ""
    on: str = ""
    spin: "_Spin | None" = None
    fitted: str = ""             # what its turn was worked out to fit, if it was
    rank: tuple = ()             # how late it was placed: of two, the later is the one to turn
    inside: tuple = ()           # the sub-assemblies it is in, placed, the outermost first


@dataclass(frozen=True)
class _Spin:
    """How far a placement's "spin" turns its copy, in degrees, and the line it turns about."""

    degrees: float
    axis: np.ndarray
    through: np.ndarray

    def moved(self, m: np.ndarray) -> "_Spin | None":
        if np.linalg.det(m[:3, :3]) < 0:
            return None
        return replace(self, axis=m[:3, :3] @ self.axis, through=m[:3, :3] @ self.through + m[:3, 3])

    def to_turn(self, fit) -> float | None:
        """The "spin" that does what a mating.Fit asks for; None if that is about another line."""
        off = fit.at - self.through
        if fit.slide is not None or np.linalg.norm(np.cross(self.axis, fit.axis)) > 1e-5 \
                or np.linalg.norm(np.cross(off, self.axis)) > 0.02:
            return None
        angle = self.degrees + fit.turn * (1 if self.axis @ fit.axis > 0 else -1)
        return angle - 360 * round(angle / 360)


@dataclass
class AssemblyResult:
    """What was built. Everything but the shape and the document is plain JSON data."""

    shape: object                       # TopoDS_Compound, millimetres
    name: str
    warnings: list[str] = field(default_factory=list)
    parts: list[dict] = field(default_factory=list)        # {name, quantity, color, material}
    components: list[dict] = field(default_factory=list)   # one short entry per placed copy
    document: object = field(default=None, repr=False)     # the XDE document write() saves

    def write(self, path) -> None:
        """Write the assembly as STEP: its tree, with every part's name, colour and material,
        and each distinct part once, however often it is used."""
        from .export import document_bytes
        with open(path, "wb") as f:
            f.write(document_bytes(self.document, self.name, "CADVERT"))


# ── Entry point ──────────────────────────────────────────────────────────────

def build_assembly(recipe: dict) -> AssemblyResult:
    """Build the assembly a recipe describes. Raises RecipeError naming the part or the
    placement that is wrong."""
    from .formula import FormulaError, read_params
    if not isinstance(recipe, dict):
        raise RecipeError("The recipe must be a JSON object with \"parts\" and \"place\"")
    unknown = set(recipe) - {"name", "units", "params", "shapes", "parts", "place", "note"}
    if unknown:
        raise RecipeError(f"unknown field(s) {', '.join(sorted(map(str, unknown)))}; an assembly has name, units, "
                          "params, shapes, parts and place")
    raw = recipe.get("parts")
    if not isinstance(raw, dict) or not raw:
        raise RecipeError("\"parts\" must be an object naming each distinct part, e.g. {\"base\": {\"steps\": […]}}")
    if len(raw) > MAX_PARTS:
        raise RecipeError(f"An assembly can have at most {MAX_PARTS} distinct parts; place one part more than once "
                          "instead of defining it again")
    units = _units(recipe.get("units", "mm"))
    try:
        names = read_params(recipe.get("params"))
    except FormulaError as exc:
        raise RecipeError(str(exc)) from None
    unit = UNIT_MM.set(_MM[units])
    try:
        return _assemble(recipe, raw, units, names)
    finally:
        UNIT_MM.reset(unit)


def _assemble(recipe: dict, raw: dict, units: str, names: dict) -> AssemblyResult:
    from .named import read
    from .worker import doing

    warnings: list[str] = []
    name = _clean(recipe.get("name")) or "New assembly"
    if _is_placeholder_name(name):
        name = "New assembly"
    shop = _Shop(raw, units, names, name, warnings)
    shop.shapes = read(recipe.get("shapes"))
    root = _Part("", name, children=shop.lay_out(recipe.get("place")))
    copies = list(_leaves(root))
    if len(copies) > MAX_PLACED:
        raise RecipeError(f"This would place {len(copies)} parts; the limit is {MAX_PLACED}")
    for key in raw:
        if key not in shop.parts:
            warnings.append(f"Part {key!r} is defined but never placed, so it is not in the assembly.")
    shop.dress(copies)
    warnings += _Fitter(copies, units).report()
    doing("putting the assembly together")

    document, shape = _document(root)
    return AssemblyResult(shape=shape, name=name, warnings=warnings, parts=_tally(copies),
                          components=[_entry(c, units) for c in copies], document=document)


def _units(value) -> str:
    units = str(value).strip().lower()
    if units not in _MM:
        raise RecipeError("\"units\" must be \"mm\" or \"in\"")
    return units


def _clean(text) -> str:
    """A name as one short line of printable text."""
    if not isinstance(text, str):
        return ""
    return "".join(c if c.isprintable() else " " for c in " ".join(text.split()))[:80].strip()


def _tally(copies: list[_Copy]) -> list[dict]:
    rows: dict[str, dict] = {}
    for c in copies:
        row = rows.setdefault(c.part.name, {"name": c.part.name, "quantity": 0, "color": c.part.color,
                                            "material": c.part.material})
        row["quantity"] += 1
    return [{k: v for k, v in r.items() if v} for r in rows.values()]


def _entry(c: _Copy, units: str) -> dict:
    """Where one copy ended up, for the model to read, in the recipe's units."""
    axis = c.matrix[:3, 2]
    k = int(np.argmax(np.abs(axis)))
    out = {"name": c.part.name, "id": c.id, "at": [round(float(v), 4) + 0.0 for v in c.matrix[:3, 3] / _MM[units]],
           "axis": ("+" if axis[k] > 0 else "-") + "xyz"[k] if abs(axis[k]) > 0.99999
           else [round(float(v), 4) + 0.0 for v in axis],
           "on": c.on, "spin": round(float(c.spin.degrees), 2) if c.spin and c.fitted else None}
    return {k: v for k, v in out.items() if v}


def _leaves(part: _Part, matrix=None, inside: tuple = ()):
    """Every placed part, with sub-assemblies opened up."""
    for c in part.children:
        m = c.matrix if matrix is None else matrix @ c.matrix
        spin = c.spin if matrix is None or c.spin is None else c.spin.moved(matrix)
        placed = _Copy(c.part, m, m, c.id, c.on, spin, c.fitted, c.rank, inside)
        if c.part.children:
            yield from _leaves(c.part, m, inside + (placed,))
        else:
            yield placed


def _to_turn(a: _Copy, b: _Copy) -> tuple[_Copy, _Copy]:
    """Two parts of an assembly, the one to leave first and then the one to turn until they fit: the
    one placed later, or the whole sub-assembly it is in if the other isn't in that too."""
    pairs = zip(a.inside + (a,), b.inside + (b,))
    a, b = next(((x, y) for x, y in pairs if x.rank != y.rank), (a, b))
    return (a, b) if a.rank < b.rank else (b, a)


# ── Parts ────────────────────────────────────────────────────────────────────

class _Shop:
    """Makes each part of a recipe the first time it is placed, and works out where copies go."""

    def __init__(self, raw: dict, units: str, names: dict, assembly: str, warnings: list[str]):
        for key in raw:
            _check_key(key, "a part's name")
        self.raw, self.units, self.names = raw, units, names
        self.assembly, self.warnings = assembly, warnings
        self.parts: dict[str, _Part] = {}
        self.making: list[str] = []

    def part(self, key: str) -> _Part:
        if key in self.parts:
            return self.parts[key]
        if key not in self.raw:
            raise RecipeError(f"there is no part {key!r}; the parts are {', '.join(self.raw)}")
        if key in self.making:
            raise RecipeError(f"{' → '.join([*self.making, key])}: a sub-assembly can't contain itself")
        self.making.append(key)
        try:
            made = self._make(key, self.raw[key])
        except RecipeError as exc:
            raise RecipeError(f"Part {key!r}: {exc}", step=exc.step) from None
        self.making.pop()
        self.parts[key] = made
        return made

    def _make(self, key: str, spec) -> _Part:
        from .formula import FormulaError, read_params, resolve
        if not isinstance(spec, dict):
            raise RecipeError("a part is an object with \"steps\", \"standard\" or \"place\"")
        kinds = [k for k in ("steps", "standard", "place") if k in spec]
        if len(kinds) != 1:
            raise RecipeError("give a part \"steps\" (made here), \"standard\" (a catalogue part) or \"place\" "
                              f"(a sub-assembly){', only one of them' if kinds else ''}")
        kind = kinds[0]
        part = _Part(key, "", _read_color(spec.get("color")), _clean(spec.get("material")))
        names, units = self.names, self.units
        try:
            if kind == "steps":
                _refuse_unknown(spec, _PART_FIELDS | _RECIPE_FIELDS, "a part made here")
                part.name = self._name(key, spec)
                units = _units(spec.get("units", units))
                self._build(part, {**{k: spec[k] for k in _RECIPE_FIELDS if k in spec}, "units": units})
                names = {**names, **read_params(spec.get("params"), names)}
            elif kind == "standard":
                self._fetch(part, resolve({k: v for k, v in spec.items() if k not in _PART_FIELDS}, names), spec)
            else:
                _refuse_unknown(spec, _PART_FIELDS | {"place"}, "a sub-assembly")
                part.name = self._name(key, spec)
                part.children = self.lay_out(spec["place"])
            part.points |= _read_points(spec.get("points"), names, _MM[units])
        except FormulaError as exc:
            raise RecipeError(str(exc)) from None
        return part

    def _name(self, key: str, spec: dict) -> str:
        name = _clean(spec.get("name")) or key.replace("_", " ").strip()
        name = name[:1].upper() + name[1:]
        if _is_placeholder_name(name):           # "Part 1" would be taken for no name at all
            name = f"{name} of {self.assembly}"[:80]
        if any(p.name == name for p in self.parts.values()):
            name = f"{name} ({key})"
        return name

    def _build(self, part: _Part, recipe: dict) -> None:
        from .build import build_part
        from .gears import Seat
        from .named import read
        from .threads import left_plain, noting
        recipe = {**recipe, "name": part.name, "shapes": read(recipe.get("shapes"), self.shapes)}
        with noting() as notes:
            built = build_part(recipe, names=self.names)
        self.warnings += [f"{part.name}: {w}" for w in built.warnings]
        part.shape = part.plain = built.shape
        part.holes = _hole_steps(recipe, self.names)
        if any(s.get("op") in _THREADED or s.get("thread") is not None for s in recipe["steps"]):
            with left_plain():
                part.plain = build_part(recipe, names=self.names).shape
            part.remake = lambda: build_part(_other_hand(recipe), names=self.names).shape
        for f in _noted(recipe, notes, self.names):
            if not isinstance(f, Seat):
                part.features.append(_as_left(part, f))
            elif isinstance(name := f.step.get("id"), str) and "." not in name:
                part.points.setdefault(name, []).append(_Spot(f.at, f.axis, along=f.along))

    def _fetch(self, part: _Part, spec: dict, raw: dict) -> None:
        """A catalogue part. Its sizes are millimetres whatever the assembly's units; a length is
        a number like any other, so in an inch assembly it is inches."""
        from .hardware import STANDARD, standard_name, standard_part
        from .threads import noting, thread_size
        from .worker import doing
        if not isinstance(spec["standard"], str):
            raise RecipeError("\"standard\" must name a catalogue part, e.g. \"socket_head_screw\"")
        part.name = _clean(raw.get("name")) or standard_name(spec)
        if any(p.name == part.name and p.standard != spec for p in self.parts.values()):
            part.name = f"{part.name} ({part.key})"
        part.standard = dict(spec)
        doing(part.name)
        length = spec.get("length")
        if self.units == "in" and isinstance(length, (int, float)) and not isinstance(length, bool):
            spec = {**spec, "length": length * 25.4}
        unit = UNIT_MM.set(1.0)
        try:
            with noting() as part.features:
                part.shape = part.plain = standard_part(spec)
            if spec.get("threads"):
                part.plain = standard_part({**spec, "threads": False})
        finally:
            UNIT_MM.reset(unit)
        if "threads" in STANDARD[spec["standard"]]:
            size, pitch = thread_size(spec["size"])
            if "length" in spec:
                part.size, part.pitch, part.screw = size, pitch, (size / 2, _BITE * pitch)
        part.color = part.color or _STANDARD_COLORS.get(spec["standard"], _STANDARD_COLOR)
        part.material = part.material or "Steel"

    def dress(self, copies: list[_Copy]) -> None:
        """Give the parts with no colour of their own one each from the palette, and a mirrored
        part the same as the one it mirrors."""
        colors = {c.part.key: c.part.color for c in copies}
        colors = dict(zip(colors, fill_colors(list(colors.values()))))
        for c in copies:
            c.part.color = colors[c.part.key]

    def lay_out(self, place) -> list[_Copy]:
        return _Layout(self, place).copies()


def _check_key(key, what: str) -> None:
    if not isinstance(key, str) or not re.fullmatch(r"[^\W\d][\w \-]*", key):
        raise RecipeError(f"{key!r} can't be {what}: start with a letter and use letters, digits, spaces, - and _")


def _refuse_unknown(spec: dict, allowed: set, what: str) -> None:
    unknown = set(spec) - allowed
    if unknown:
        raise RecipeError(f"unknown field(s) {', '.join(sorted(map(str, unknown)))}; {what} takes "
                          f"{', '.join(sorted(allowed))}")


def _read_color(value) -> str:
    if value in (None, ""):
        return ""
    text = value.strip().lower().replace(" ", "") if isinstance(value, str) else ""
    if re.fullmatch(r"#[0-9a-f]{3}", text):
        text = "#" + "".join(c * 2 for c in text[1:])
    if re.fullmatch(r"#[0-9a-f]{6}", text):
        return text
    try:
        from PIL import ImageColor
        return "#%02x%02x%02x" % ImageColor.getrgb(text)[:3]
    except (ImportError, ValueError):
        raise RecipeError(f"\"color\" must look like \"#8aa0b4\", not {value!r}") from None


# ── Points on a part ─────────────────────────────────────────────────────────

def _read_points(raw, names: dict, scale: float) -> dict[str, list[_Spot]]:
    """The points a recipe names on a part: each one place, or a list of them."""
    from .formula import instances
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise RecipeError("\"points\" must be an object, e.g. {\"seat\": {\"at\": [0, 0, 12], \"axis\": \"+z\"}}")
    out = {}
    for name, spec in raw.items():
        _check_key(name, "a point's name")
        spec = {"at": spec} if isinstance(spec, list) else spec
        if not isinstance(spec, dict) or set(spec) - {"at", "axis", "repeat", "note"} or "at" not in spec:
            raise RecipeError(f"point {name!r} must be {{\"at\": [x, y, z], \"axis\": \"+z\"}}, where the axis points "
                              "out of the part")
        out[name] = [_Spot(p * scale, _direction(s.get("axis", "+z"), f"{name} axis"))
                     for s in instances(spec, names) for p in _points(s["at"], f"{name} at")]
    return out


def _spots(part: _Part, name: str, which: str) -> list[_Spot] | None:
    """The points called *name* on a part, or None. *which* is the end of a hole asked for, or
    "" for where a part put to it goes."""
    key = f"{name}.{which}"
    if key in part.cache:
        return part.cache[key]
    found = None
    if name in part.points:
        found = None if which else part.points[name]
    elif name in part.holes:
        found = [s for h in part.holes[name] if (s := _hole_spot(part, h, which)) is not None]
        if not found:
            raise RecipeError(f"{name!r} on {part.key!r} has no {which!r}: " +
                              ("only a hole that goes right through has a far end"
                               if which == "far" else "the hole goes right through"))
    elif which:
        found = None
    elif name in _SIDES:
        k, sign = _SIDES[name]
        lo, hi = _box(part)
        at, axis = (lo + hi) / 2, np.zeros(3)
        at[k], axis[k] = (hi if sign > 0 else lo)[k], sign
        found = [_Spot(at, axis)]
    elif name == "center":
        lo, hi = _box(part)
        found = [_Spot((lo + hi) / 2, _Z, frame=True)]
    elif name == "origin":
        found = [_Spot(np.zeros(3), _Z, frame=True)]
    elif part.standard and name in ("tip", "head"):
        found = _spots(part, "bottom" if name == "tip" else "top", "")
    if found is not None:
        part.cache[key] = found
    return found


def _point_names(part: _Part) -> str:
    own = [f"{n} ({len(p)})" if len(p) > 1 else n for n, p in {**part.points, **part.holes}.items()]
    own += [f"{n}.…" for n in dict.fromkeys(c.id or c.part.key for c in part.children)]
    return ", ".join([*own, *_SIDES, "center", "origin"])


def _hole_steps(recipe: dict, names: dict) -> dict[str, list[dict]]:
    """Every hole drilled by a step with an "id": where it starts, which way it goes, how deep.

    A cylinder or thread cut away counts too, since that is how a bore is often written. The steps
    have been built by now, so they are known to be sound.
    """
    from .formula import instances, read_params
    names = {**names, **read_params(recipe.get("params"), names)}
    scale = _MM[recipe["units"]]
    out: dict[str, list[dict]] = {}
    for step in recipe["steps"]:
        op, name = step.get("op"), step.get("id")
        if op == "mirror" and out:
            for s in instances(step, names):
                _mirror_holes(out, s, scale)
        if not isinstance(name, str) or "." in name or not (
                op == "hole" or (op in _BORES and step.get("mode") == "cut")):
            continue
        for s in instances(step, names):
            out.setdefault(name, []).extend(_holes_of(s, op, scale))
    return out


def _holes_of(s: dict, op: str, scale: float) -> list[dict]:
    if op == "hole":
        from .hardware import screw_hole
        s = screw_hole(s, scale)
        starts, way = _points(s.get("at"), "at"), _direction(s.get("direction", "-z"), "direction")
        depth = _length(s, "depth") if s.get("depth") is not None else None
        seat = s["counterbore"]["depth"] if s.get("counterbore") else 0.0
    else:
        starts, way = _points(s.get("base", [0, 0, 0]), "base"), _direction(s.get("axis", "+z"), "axis")
        depth, seat = _length(s, _BORES[op]), 0.0
    radius = _hole_radius(s, scale)
    mouth = (s.get("counterbore") or s.get("countersink") or {}).get("diameter", 0.0) / 2 * scale
    out = []
    for m in _pattern(s.get("pattern"), 1.0):
        for p in starts:
            out.append({"at": (m[:3, :3] @ p + m[:3, 3]) * scale, "way": m[:3, :3] @ way, "radius": radius,
                        "mouth": max(radius, mouth),
                        "depth": None if depth is None else depth * scale, "seat": float(seat) * scale,
                        "cut": op in _BORES})
    if (flip := s.get("mirror")) is not None:
        _mirror_holes({"": out}, {"plane": flip} if isinstance(flip, str) else flip, scale)
    return out


def _hole_radius(s: dict, scale: float) -> float:
    """A hole's radius in millimetres; a tapped one's is its thread's."""
    size = s.get("thread", s.get("size"))
    if size is not None:
        from .threads import thread_size
        return thread_size(size)[0] / 2
    return _radius(s) * scale


def _noted(recipe: dict, notes: list, names: dict) -> list:
    """Every thread, gear, rack and seat in a part, from what its steps noted as they made them:
    copied by the step's own pattern, and by the mirror steps that came after it."""
    from .formula import instances, read_params
    names = {**names, **read_params(recipe.get("params"), names)}
    scale = _MM[recipe["units"]]
    out, left = [], list(notes)
    for step in recipe["steps"]:
        op = step.get("op")
        if op == "mirror" and out:
            for s in instances(step, names):
                plane, offset = _plane(s)
                out += [f.moved(_reflection(np.array(_PLANES[plane][2]), offset * scale)) for f in out]
        elif op in _NOTED and left:
            for s in instances(step, names):
                while left and left[0].step == s:
                    f = left.pop(0)
                    out += [f.moved(m) for m in _pattern(s.get("pattern") if op in _PATTERNED else None, scale)]
    return out


def _as_left(part: _Part, f):
    """A noted thread, cut short to what later steps have left of the round face it is on."""
    if not _is_thread(f):
        return f
    inverse, found = np.linalg.inv(f.frame), []
    for tube in _round_walls(part):
        if tube.inside == f.internal and abs(tube.radius - f.bore) < 0.2 * f.thread.pitch and _on_axis(f, tube):
            found.append(sorted(float((inverse @ [*(tube.origin + x * tube.axis), 1])[2]) for x in (0.0, tube.length)))
    if not found:                               # something cuts into its side: as far as the part goes
        corners = np.array(np.meshgrid(*zip(*_box(part)))).reshape(3, -1).T
        heights = (corners - f.frame[:3, 3]) @ f.frame[:3, 2]
        found = [(float(heights.min()), float(heights.max()))]
    low, high = max(f.low, min(x for x, _ in found)), min(f.high, max(y for _, y in found))
    return replace(f, low=low, high=max(low, high))


def _on_axis(f, tube) -> bool:
    axis = f.frame[:3, 2]
    off = tube.origin - f.frame[:3, 3]
    return abs(abs(axis @ tube.axis) - 1) < 1e-6 and np.linalg.norm(off - (off @ axis) * axis) < 1e-3


def _other_hand(recipe: dict) -> dict:
    """The recipe with its threads wound the other way, so that they come out right in a mirror."""
    turned = {"left": "right"}
    return {**recipe, "steps": [{**s, "hand": turned.get(s.get("hand"), "left")}
                                if s.get("op") in _THREADED or s.get("thread") is not None else s
                                for s in recipe["steps"]]}


def _mirror_holes(holes: dict[str, list[dict]], step: dict, scale: float) -> None:
    """A mirror step doubles the part, and with it the holes made so far."""
    plane, offset = _plane(step)
    m = _reflection(np.array(_PLANES[plane][2]), offset * scale)
    for group in holes.values():
        for h in list(group):
            at = m[:3, :3] @ h["at"] + m[:3, 3]
            if not any(np.linalg.norm(at - g["at"]) < 1e-6 for g in group):
                group.append({**h, "at": at, "way": m[:3, :3] @ h["way"]})


def _hole_spot(part: _Part, h: dict, which: str) -> _Spot | None:
    """One end of a hole, measured on the finished part: "" where a fastener's head sits (the
    floor of a counterbore, else the surface), "entry" the surface, "bottom" or "far" the other
    end, "middle" halfway."""
    if "entry" not in h:
        _measure_hole(part, h)
    at, way, r = h["at"], h["way"], h["radius"]
    blind = h["far"] is None
    end = h["bottom"] if blind else h["far"]
    if which in ("", "entry"):
        start = h["seat"] if h["seat"] and not which else h["entry"]
        return _Spot(at + way * start, -way, r, end - start, blind, sunk=None if which else h.get("sunk"))
    if which == "middle":
        return _Spot(at + way * (h["entry"] + end) / 2, -way)
    if which == "bottom" and blind:
        return _Spot(at + way * end, -way)
    if which == "far" and not blind:
        return _Spot(at + way * end, way, r, end - h["entry"])
    return None


def _measure_hole(part: _Part, h: dict) -> None:
    """Find where the hole opens and ends on the part's surface, by lines just outside it and
    parallel to it."""
    at, way, depth = h["at"], h["way"], h["depth"]
    side = _turn(_Z, way)[:3, 0]
    rings: dict[tuple, list] = {}

    def ring(radius: float, count: int) -> list:
        if (radius, count) not in rings:
            first = 20 if count == 4 else 0       # four lines askew, or a round post would look flat to them
            hits = [_crossings(part, at + _spin(way, first + 360 / count * k)[:3, :3] @ side * radius, way, depth)
                    for k in range(count)]
            rings[radius, count] = [hit for hit in hits if hit]
        return rings[radius, count]

    def rim(r: float, end: int, pick) -> float | None:
        # Four lines that agree are on a flat face. Both close by, for a thin wall round the hole,
        # and a little further out, past a chamfer: whichever is the more exposed. On a curved or
        # sloping face it is the most exposed place of the rim.
        found = []
        for radius in (r + 0.05, r * 1.25 + 0.3):
            at_face = [hit[end] for hit in ring(radius, 4)]
            if len(at_face) == 4 and max(at_face) - min(at_face) < 1e-3:
                found.append(pick(at_face))
            elif not found:
                found += [hit[end] for hit in ring(r + 0.05, 8)]
        return pick(found) if found else None

    if h["cut"]:
        hits = ring(h["radius"] * 1.25 + 0.3, 4) or ring(h["radius"] + 0.05, 8)
        inside = hits and all(first < -1e-3 for first, _ in hits)
        if hits and (inside or way[2] > 1e-3) and all(0 < last < depth + 1e-3 for _, last in hits):
            # A cut that starts inside the part opens at its other end, and one right through it at
            # the upper end: it was written as a shape, not as a hole drilled from its base.
            h.update(at=at + way * depth, way=-way, cut=False)
            _measure_hole(part, h)
            return
    entry, far = rim(h["mouth"], 0, min), rim(h["radius"], 1, max)
    h["entry"] = max(0.0, entry or 0.0)
    if h["seat"]:
        h["sunk"] = h["seat"], h["seat"] - max([0.0] + [first for first, _ in ring(h["mouth"] + 0.05, 8)])
    through = far is not None and (depth is None or far <= depth + 1e-3)
    h["far"] = far if through else None
    h["bottom"] = None if through else (depth if depth is not None else 0.0)


def _crossings(part: _Part, start, way, depth: float | None) -> tuple[float, float] | None:
    """Where a line from *start* first enters the part, and where it leaves it for good, or for
    the hollow that a hole *depth* deep comes out in."""
    from OCP.gp import gp_Lin
    from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
    from .build import _gdir, _pnt
    if "lines" not in part.cache:
        part.cache["lines"] = IntCurvesFace_ShapeIntersector()
        part.cache["lines"].Load(part.plain, 1e-6)
    finder = part.cache["lines"]
    finder.Perform(gp_Lin(_pnt(start), _gdir(way)), -1e5, 1e5)
    hits = sorted({round(finder.WParameter(k), 5) for k in range(1, finder.NbPnt() + 1)})
    if len(hits) < 2:
        return None
    passed = [h for h in hits if depth is not None and h <= depth + 1e-3]
    in_a_hollow = len(passed) % 2 == 0 and passed and passed[-1] > 1e-3
    return hits[0], passed[-1] if in_a_hollow else hits[-1]


def _box(part: _Part) -> tuple[np.ndarray, np.ndarray]:
    """A part's true bounding box in its own coordinates."""
    if "box" not in part.cache:
        ends = [_ends(_placed(c.part.plain, c.matrix), _is_plain(c.part))
                for c in ([_Copy(part, np.eye(4), np.eye(4))] if not part.children else _leaves(part))]
        low, high = np.min([e[0] for e in ends], axis=0), np.max([e[1] for e in ends], axis=0)
        part.cache["box"] = np.round(low, 6) + 0.0, np.round(high, 6) + 0.0
    return part.cache["box"]


def _ends(shape, plain: bool) -> tuple[np.ndarray, np.ndarray]:
    """The lowest and highest corner of a shape, exactly."""
    if not plain:
        from .utils import extent
        ends = extent(shape)                # only measures the freeform faces that may reach furthest
        if ends:
            return np.array([ends[k][0] for k in "XYZ"]), np.array([ends[k][1] for k in "XYZ"])
    # For plain faces this is quick, and extent() makes a rounded edge of a cylinder too wide.
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box, False, False)
    if box.IsVoid():
        raise RecipeError("a part came out with no size at all: check its dimensions")
    return np.array(box.Get()[:3]), np.array(box.Get()[3:])


def _mesh(part: _Part) -> tuple[np.ndarray, np.ndarray]:
    """A part's surface as points and triangles, in its own coordinates."""
    if "mesh" not in part.cache:
        if part.children:
            pieces = [(pts @ c.matrix[:3, :3].T + c.matrix[:3, 3], tris)
                      for c in part.children for pts, tris in [_mesh(c.part)]]
        else:
            pieces = _surface(part)
        starts = np.cumsum([0] + [len(pts) for pts, _ in pieces])
        part.cache["mesh"] = (np.concatenate([pts for pts, _ in pieces]),
                              np.concatenate([tris + k for (_, tris), k in zip(pieces, starts)]))
    return part.cache["mesh"]


def _surface(part: _Part) -> list[tuple[np.ndarray, np.ndarray]]:
    """The points and triangles of each face."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    from .viewmesh import _face_triangles
    copy = BRepBuilderAPI_Copy(part.plain, False, False).Shape()     # the part itself stays unmeshed
    lo, hi = _box(part)
    BRepMesh_IncrementalMesh(copy, max(float(np.linalg.norm(hi - lo)) * 0.002, 1e-3), False, 0.4, True)
    out, it = [], TopExp_Explorer(copy, TopAbs_FACE)
    while it.More():
        out.append(_face_triangles(TopoDS.Face_s(it.Current()), False)[:2])
        it.Next()
    return out


# ── Placements ───────────────────────────────────────────────────────────────

class _Layout:
    """One "place" list. A placement may be put to a point of any other, in any order, so each
    is worked out when first needed."""

    def __init__(self, shop: _Shop, place):
        if not isinstance(place, list) or not place:
            raise RecipeError("\"place\" must list where each part goes, e.g. [{\"part\": \"base\"}, "
                              "{\"part\": \"lid\", \"to\": \"base.top\"}]")
        if len(place) > MAX_COPIES:
            raise RecipeError(f"\"place\" can list at most {MAX_COPIES} placements")
        self.shop, self.place = shop, place
        self.done: dict[int, list[_Copy]] = {}
        self.doing: list[int] = []
        self.ids: dict[str, int] = {}
        for i, p in enumerate(place):
            self._screen(i, p)

    def _screen(self, i: int, p) -> None:
        if not isinstance(p, dict) or not isinstance(p.get("part"), str):
            raise RecipeError(f"{self._called(i)}: each placement must be an object with a \"part\"")
        try:
            _refuse_unknown(p, _PLACE_FIELDS, "a placement")
            if p["part"] not in self.shop.raw:
                raise RecipeError(f"there is no part {p['part']!r}; the parts are {', '.join(self.shop.raw)}")
            name = p.get("id")
            if name is not None:
                _check_key(name, "an \"id\"")
                if name in self.ids:
                    raise RecipeError(f"the id {name!r} is used twice")
                if name in self.shop.raw and name != p["part"]:
                    raise RecipeError(f"the id {name!r} is also the name of another part; use a different id")
                self.ids[name] = i
        except RecipeError as exc:
            raise RecipeError(f"{self._called(i)}: {exc}") from None

    def _called(self, i: int) -> str:
        p = self.place[i]
        what = (p.get("id") or p.get("part")) if isinstance(p, dict) else None
        return f"Placement {i + 1}" + (f" ({what})" if what else "")

    def _needs(self, i: int) -> set[int]:
        """The placements that may have to be worked out before this one, going by their names."""
        found, todo = set(), [i]
        while todo:
            to = self.place[todo.pop()].get("to")
            names = {_split(ref)[0] for ref in (to if isinstance(to, list) else [to]) if isinstance(ref, str)}
            more = {j for j, p in enumerate(self.place) if p["part"] in names or p.get("id") in names} - found
            found |= more
            todo += more
        return found

    def copies(self) -> list[_Copy]:
        out: dict[tuple, _Copy] = {}
        for i in range(len(self.place)):
            before = len(out)
            placed = self.copies_of(i)
            for c in placed:
                out.setdefault((id(c.part), (np.round(c.matrix, 5) + 0.0).tobytes()), c)
            if left := before + len(placed) - len(out):
                self.shop.warnings.append(f"{self._called(i)}: {left} of its {len(placed)} would sit exactly where "
                                          f"there is another {placed[0].part.name} already, and "
                                          f"{'was' if left == 1 else 'were'} left out.")
        return list(out.values())

    def copies_of(self, i: int) -> list[_Copy]:
        from .formula import FormulaError, instances
        if i in self.done:
            return self.done[i]
        if i in self.doing:
            loop = self.doing[self.doing.index(i):] + [i]
            raise RecipeError(f"{' → '.join(self._called(j) for j in loop)}: these are placed on each other in a "
                              "circle; give one of them an \"at\"")
        self.doing.append(i)
        label = self._called(i)
        try:
            part = self.shop.part(self.place[i]["part"])
        except RecipeError:
            raise
        try:
            out: list[_Copy] = []
            for p in instances(self.place[i], self.shop.names):
                out += self._place(i, p, part, out)
                if len(out) > MAX_PLACED:
                    raise RecipeError(f"this places {len(out)} copies; the limit is {MAX_PLACED}")
        except (FormulaError, RecipeError) as exc:
            if self.doing[-1] != i:          # the fault is in a placement this one depends on
                raise
            raise RecipeError(f"{label}: {exc}") from None
        self.doing.pop()
        for k, c in enumerate(out):
            c.rank = len(self.done), k
        self.done[i] = out
        return out

    def _place(self, i: int, p: dict, part: _Part, before: list[_Copy]) -> list[_Copy]:
        scale = _MM[self.shop.units]
        asked = isinstance(p.get("spin"), str)
        if asked:
            if p["spin"].strip().lower() != "fit":
                raise RecipeError("\"spin\" is a number of degrees, or \"fit\" to turn the part until its thread or "
                                  "its teeth fit")
            p = {k: v for k, v in p.items() if k != "spin"}
        if "to" in p:
            if "at" in p:
                raise RecipeError("give \"at\" (a position) or \"to\" (a point of another part), not both; \"offset\" "
                                  "moves a part away from the point it is put to")
            placed = self._put_to(i, p, part, scale)
        else:
            extra = {"flip", "offset"} & set(p)
            if extra:
                raise RecipeError(f"\"{sorted(extra)[0]}\" goes with \"to\"; with \"at\", use \"axis\" and the "
                                  "position")
            turn = _orientation(p)
            start = self._from(part, p["from"])[-1] if "from" in p else [_Spot(np.zeros(3), _Z)]
            if len(start) > 1:
                raise RecipeError(_which(p["from"], part, len(start)))
            placed = []
            for at in _points(p.get("at", [0, 0, 0]), "at"):
                m = turn.copy()
                m[:3, 3] = at * scale - turn[:3, :3] @ start[0].at
                placed.append((m, "", turn[:3, 2], at * scale))
        free = not {"x_axis", "rotate"} & set(p)
        out = [_Copy(part, _exact(m @ t), _exact(m @ t), p.get("id") or "", on,
                     _Spin(_number(p, "spin", 0.0), axis, at).moved(m) if free and axis is not None else None)
               for m in _pattern(p.get("pattern"), scale) for t, on, axis, at in placed]
        if "mirror" in p:
            out += [_mirrored_copy(c, _mirror_plane(p["mirror"], scale)) for c in out]
        if asked and placed[0][2] is None:
            raise RecipeError("with several points on several, the points decide how the part is turned; leave out "
                              "\"spin\"")
        # A catalogue screw with real threads goes in the way any screw does, without being told, and
        # so does a stud or another part that looks the same however it is turned.
        if asked or (part.features and not {"spin", "x_axis", "rotate"} & set(p)
                     and (part.standard or _is_round(part))):
            for k, c in enumerate(out):
                out[k] = self._fitted(i, c, before + out[:k], asked)
        return out

    def _fitted(self, i: int, c: _Copy, before: list[_Copy], asked: bool) -> _Copy:
        """The copy turned about its own axis until its thread, or its gear's teeth, fit those of a part
        placed already; a rack is moved along itself instead. If nothing fits it is an error when
        it was *asked* for."""
        from .mating import fit, miss
        own = [(leaf, f) for leaf in _leaves(_Part("", "", children=[c])) for f in leaf.part.features]
        if not own and asked:
            raise RecipeError("\"spin\": \"fit\" turns a part until its thread or its gear teeth fit their mate, and "
                              f"{c.part.name} has neither" +
                              (": give it \"threads\": true" if c.part.size else ""))
        mates = [(leaf, f) for other in self._placed_before(i) + before
                 for leaf in _leaves(_Part("", "", children=[other])) for f in leaf.part.features]
        own, mates = ([(leaf, f.moved(leaf.matrix)) for leaf, f in some] for some in (own, mates))
        found = [(x, leaf) for leaf, a in mates for _, b in own if (x := fit(a, b)) is not None]
        usable = [(x, leaf) for x, leaf in found if x.fits]
        if usable:
            # The one it is best placed for, where it meets several: a gear between two others.
            best, leaf = min(usable, key=lambda u: bool(u[0].problem) and u[0].problem != "out of step")
            return _turned_to(c, best, leaf.part.name)
        if not asked:
            return c
        if found:
            x, leaf = found[0]
            raise RecipeError(f"\"spin\": \"fit\" can't make it fit {leaf.part.name}: " +
                              ("the threads are too tight for each other; give one a \"clearance\", such as 0.15"
                               if x.problem == "too tight" else x.problem))
        near = min((m for leaf, a in mates for _, b in own if (m := miss(a, b, leaf.part.name)) is not None),
                   key=lambda m: m[0], default=None)
        raise RecipeError("\"spin\": \"fit\" found nothing to fit it to: no thread it sits in or on, and no gear or "
                          "rack it meshes with" + (f". Nearest is {near[1]}" if near else
                                              ", among the parts placed before it. Place it after its mate"))

    def _placed_before(self, i: int) -> list[_Copy]:
        """Every copy that doesn't depend on placement *i*: what it can be fitted to."""
        out = []
        for j in range(len(self.place)):
            if j in self.done or (j < i and j not in self.doing and not self._needs(j) & set(self.doing)):
                out += self.copies_of(j)
        return out

    def _put_to(self, i: int, p: dict, part: _Part, scale: float) -> list[tuple]:
        """[(matrix, what it is on, the axis a "spin" is about, a point on that)]"""
        targets = [t for ref in (p["to"] if isinstance(p["to"], list) else [p["to"]]) for t in self._targets(i, ref)]
        if not targets:
            raise RecipeError("\"to\" names no point; give one like \"base.top\"")
        offset = p.get("offset", 0)
        offset = _vec(offset, 3, "offset") * scale if isinstance(offset, list) else _number(p, "offset", 0.0) * scale
        start = _best_end(self._from(part, p.get("from")), targets[0][0], targets[0][1], p)
        if len(start) > 1:
            if len(targets) != len(start) or len({id(t[0]) for t in targets}) > 1:
                raise RecipeError(_which(p["from"], part, len(start)))
            copy, spot, on = targets[0]
            return [(_shifted(_match(start, [s for _, s, _ in targets], copy, p), copy, spot, offset), on, None, None)]
        out, proud = [], []
        for copy, spot, on in targets:
            m = _shifted(_connect(part, start[0], copy, spot, p), copy, spot, offset)
            out.append((m, on, m[:3, 2] if _directed(p) else spot.axis, m[:3, :3] @ start[0].at + m[:3, 3]))
            proud.append(_head_above(part, m, spot))
        if max(proud) > 0.1:
            more, n = max(proud) / scale, sum(x > 0.1 for x in proud)
            self.shop.warnings.append(
                f"{self._called(i)}: the head of {part.name} sticks out of its counterbore by up to {more:.2g} "
                f"{self.shop.units}" + (f", at {n} of {len(proud)} holes" if len(proud) > 1 else "") +
                ", as the surface curves away there or the hole starts outside it. To hide the head, make the "
                f"counterbore at least {math.ceil(more * 10) / 10:g} {self.shop.units} deeper.")
        return out

    def _from(self, part: _Part, name) -> list[list[_Spot]]:
        """The points of the part being placed that meet the target. A hole has two ends that
        could; unless the recipe says which, both are offered."""
        if name is None:
            # A bearing is centred on its origin, and it is its side that sits against something.
            name = "bottom" if part.standard.get("standard") == "ball_bearing" else "origin"
        if not isinstance(name, str):
            raise RecipeError("\"from\" must name a point on the part, e.g. \"bottom\"")
        pieces = _split(name)
        if pieces[0] == part.key and len(pieces) > 1:
            pieces = pieces[1:]
        inside = _opened(_Copy(part, np.eye(4), np.eye(4)), pieces)
        if inside[0][0].part is not part:
            if len(inside) > 1:
                raise RecipeError(f"{name!r}: there are {len(inside)} of those in {part.key!r}; say which, e.g. "
                                  f"\"{pieces[0]}.1.{'.'.join(pieces[1:])}\"")
            [(c, inner)] = inside
            return [[_moved(s, c.frame) for s in spots] for spots in self._from(c.part, ".".join(inner))]
        if pieces[0] in part.holes and not {"entry", "far", "bottom", "middle"} & set(pieces):
            ends = ["far", "entry"] if all(_hole_spot(part, h, "far") for h in part.holes[pieces[0]]) else ["entry"]
            return [_find(part, [*pieces, end], name) for end in ends]
        found = _find(part, pieces, name)
        if pieces[0] in part.holes and "middle" in pieces:       # faces both ways
            return [[replace(s, axis=-s.axis) for s in found], found]
        return [found]

    def _targets(self, i: int, ref) -> list[tuple[_Copy, _Spot, str]]:
        """Every point *ref* names: ``part.point``, on each copy of the part there is."""
        if not isinstance(ref, str) or not ref.strip():
            raise RecipeError("\"to\" names a point of another part, e.g. \"base.top\"")
        pieces = _split(ref)
        name, rest = pieces[0], pieces[1:]
        if name in self.ids:
            if self.ids[name] == i:
                raise RecipeError(f"{ref!r} is this placement itself")
            copies = self.copies_of(self.ids[name])
        elif name in self.shop.raw:
            # In a stack of plate, spacer, plate the spacer stands on the first plate only: later
            # copies count unless they are put on this one themselves, or are the same part.
            users = [j for j, p in enumerate(self.place) if p["part"] == name and (
                j < i or j > i and self.place[i]["part"] != name and i not in self._needs(j))]
            if not users and any(p["part"] == name for j, p in enumerate(self.place) if j != i) \
                    and self.place[i]["part"] != name:
                raise RecipeError(f"{name!r} and {self.place[i]['part']!r} are each put on the other, in a circle; "
                                  "give one of them an \"at\"")
            if not users:
                raise RecipeError(f"{name!r} isn't placed{' before this' if self.place[i]['part'] == name else ''}, "
                                  "so nothing can be put to it")
            copies = [c for j in users for c in self.copies_of(j)]
        else:
            known = [*self.ids, *(k for k in self.shop.raw if k not in self.ids)]
            raise RecipeError(f"{ref!r}: there is no part or id called {name!r}; there is {', '.join(known)}")
        if rest and rest[0].isdigit():
            copies = _nth(copies, rest.pop(0), f"cop{'y' if len(copies) == 1 else 'ies'} of {name!r}")
        out = []
        for whole in copies:
            for c, inner in _opened(whole, rest):
                spots = _find(c.part, inner, ref) if inner else [_Spot(np.zeros(3), _Z, frame=True)]
                out += [(c, _moved(s, c.frame), ref) for s in spots]
        return out


def _opened(whole: _Copy, pieces: list[str]) -> list[tuple[_Copy, list[str]]]:
    """Follows a name into a sub-assembly: ``leaf.holes`` of a hinge is ``holes`` of the leaf in it,
    which comes back as a copy placed where it is, with what is left of the name."""
    part = whole.part
    if not part.children or len(pieces) < 2 or pieces[0] in part.points:
        return [(whole, pieces)]
    found = ([c for c in part.children if c.id == pieces[0]]
             or [c for c in part.children if c.part.key == pieces[0]])
    rest = pieces[1:]
    if not found:
        return [(whole, pieces)]
    if len(rest) > 1 and rest[0].isdigit():
        found = _nth(found, rest.pop(0), f"of {pieces[0]!r} in {part.key!r}")
    return [inner for c in found for inner in _opened(
        replace(c, matrix=whole.matrix @ c.matrix, frame=whole.frame @ c.frame), rest)]


def _moved(spot: _Spot, frame: np.ndarray) -> _Spot:
    return replace(spot, at=frame[:3, :3] @ spot.at + frame[:3, 3], axis=frame[:3, :3] @ spot.axis,
                   along=None if spot.along is None else frame[:3, :3] @ spot.along)


def _split(ref: str) -> list[str]:
    return [piece.strip() for piece in re.sub(r"\[(\d+)\]", r".\1", ref).split(".")]


def _nth(items: list, number: str, what: str) -> list:
    n = int(number)
    if not 1 <= n <= len(items):
        raise RecipeError(f"there is no number {n}: there {'is' if len(items) == 1 else 'are'} {len(items)} {what}, "
                          "counted from 1")
    return [items[n - 1]]


def _which(name, part: _Part, count: int) -> str:
    return (f"{name!r} on {part.key!r} is {count} points, and what they go to isn't the same number of points on one "
            f"part; say which, e.g. \"{name}.1\"")


def _find(part: _Part, pieces: list[str], ref: str) -> list[_Spot]:
    """The points of *part* that ``name``, ``name.2``, ``name.far`` or ``name.2.far`` names."""
    name, rest = pieces[0], pieces[1:]
    number = rest.pop(0) if rest and rest[0].isdigit() else None
    which = rest.pop(0) if rest and rest[0] in ("entry", "far", "bottom", "middle") else ""
    if number is None and rest and rest[0].isdigit():
        number = rest.pop(0)
    spots = None if rest else _spots(part, name, which)
    if spots is None:
        raise RecipeError(f"{ref!r}: {part.key!r} has no such point. It has {_point_names(part)}; a hole also has "
                          "\".entry\", \".far\" or \".bottom\", and \".middle\"")
    return spots if number is None else _nth(spots, number, f"points called {name!r}")


def _directed(p: dict) -> bool:
    """Whether a placement says itself which way the part points."""
    return "axis" in p or "rotate" in p


def _orientation(p: dict) -> np.ndarray:
    """How a placement turns its part: which way its +Z points and then a turn about that, or
    three turns about X, Y and Z."""
    if "rotate" in p:
        if {"axis", "x_axis", "spin"} & set(p):
            raise RecipeError("\"rotate\" says it all; leave out \"axis\", \"x_axis\" and \"spin\"")
        rx, ry, rz = _vec(p["rotate"], 3, "rotate")
        return _spin(np.array([0, 0, 1.0]), rz) @ _spin(np.array([0, 1.0, 0]), ry) @ _spin(_X, rx)
    turn = _turn(_Z, _direction(p.get("axis", "+z"), "axis"))
    return _twist(p, turn[:3, 2], turn) @ turn


def _twist(p: dict, axis: np.ndarray, turn: np.ndarray) -> np.ndarray:
    """The turn about *axis* that "spin" (degrees) or "x_axis" (where the part's +X goes) asks for."""
    if "spin" in p and "x_axis" in p:
        raise RecipeError("give \"spin\" or \"x_axis\", not both")
    if "x_axis" not in p:
        return _spin(axis, _number(p, "spin", 0.0))
    want = _direction(p["x_axis"], "x_axis")
    want = want - (want @ axis) * axis
    have = turn[:3, 0] - (turn[:3, 0] @ axis) * axis
    if np.linalg.norm(want) < 1e-6 or np.linalg.norm(have) < 1e-6:
        raise RecipeError("\"x_axis\" must be square to the axis the part is placed along; use \"spin\" instead")
    return _spin(axis, math.degrees(math.atan2(axis @ np.cross(have, want), have @ want)))


def _best_end(ends: list[list[_Spot]], copy: _Copy, spot: _Spot, p: dict) -> list[_Spot]:
    """Which end of the part's holes meets the target: the one that needs the part turned least,
    so a lid lined up by its screw holes stays the right way up. Between equals it is the far
    end, since screws go in from the other."""
    axis = copy.matrix[:3, :3].T @ spot.axis
    turn = _orientation(p)[:3, :3] if _directed(p) else np.eye(3)
    return min(ends, key=lambda e: round(float((turn @ e[0].axis) @ axis), 6))


def _connect(part: _Part, start: _Spot, copy: _Copy, spot: _Spot, p: dict) -> np.ndarray:
    """The placement that brings *start* on the part to *spot* on *copy*.

    Both axes point out of their parts and are set face to face, by the shortest turn as seen
    from *copy*: a lid turns with its box. An origin or centre has no side, so there the part's
    +Z simply follows the target's axis. ``flip`` turns the part end for end.
    """
    home = _rigid(copy.matrix[:3, :3], np.zeros(3))
    axis = home[:3, :3].T @ spot.axis
    if _directed(p):
        if "flip" in p:
            raise RecipeError("\"flip\" turns over the default direction; with \"axis\" or \"rotate\" give the "
                              "direction you want")
        return _at(home @ _orientation(p), start.at, spot.at)
    if p.get("flip") not in (None, True, False):
        raise RecipeError("\"flip\" must be true or false")
    facing = -_Z if start.frame else start.axis
    turn = _turn(facing, axis if p.get("flip") else -axis)
    if spot.along is not None and "x_axis" not in p:        # a key lies along its keyway
        turn = _twist({"x_axis": (home[:3, :3].T @ spot.along).tolist()}, axis, turn) @ turn
    down = _slide(part, start.at, -facing, spot) if spot.hole and not p.get("flip") else 0.0
    return _at(home @ _twist(p, axis, turn) @ turn, start.at, spot.at - spot.axis * down)


def _head_above(part: _Part, m: np.ndarray, spot: _Spot) -> float:
    """How far a screw's head stands out of a counterbore that was made deep enough to hide it."""
    from .build import _bounds
    if spot.sunk is None or not part.standard or not part.size:
        return 0.0
    head = float(_bounds(part.plain)[1][2])
    deep, hidden = spot.sunk
    if head < 0.1 or deep < head - 0.05:        # no head above its seat; or never meant to be hidden
        return 0.0
    top = m[:3, :3] @ np.array([0.0, 0.0, head]) + m[:3, 3]
    return float((top - spot.at) @ spot.axis) - hidden


def _slide(part: _Part, at: np.ndarray, up: np.ndarray, spot: _Spot) -> float:
    """How far a part put to a hole goes into it, end first: a pin, a post, a bearing.

    Until a shoulder or a head wider than the hole meets the rim, or the end meets the bottom.
    What slips right through a hole open at both ends is left flush: with the surface, or, if it
    is longer than the hole, with the far side. Zero for a part wider than the hole, and for one
    that reaches past the point it is placed by already, like a screw placed by its head.
    """
    key = f"slide {at.tolist()} {up.tolist()} {spot.hole}"
    if key not in part.cache:
        points, triangles = _mesh(part)
        height = (points - at) @ up
        out = np.linalg.norm(points - at - np.outer(height, up), axis=1) - spot.hole - PRESS_FIT
        stops = [height[out > 0]]
        for i, j in ((0, 1), (1, 2), (2, 0)):
            a, b = triangles[:, i], triangles[:, j]
            crosses = (out[a] > 0) != (out[b] > 0)
            a, b = a[crosses], b[crosses]
            stops.append(height[a] + (height[b] - height[a]) * out[a] / (out[a] - out[b]))
        stops = np.concatenate(stops)
        part.cache[key] = (float(height.min()), float(height.max()), float(stops.min()) if len(stops) else None)
    low, high, stop = part.cache[key]
    if low < -0.01:
        return 0.0
    if spot.blind:
        return spot.deep if stop is None else min(spot.deep, max(stop, 0.0))
    return max(stop, 0.0) if stop is not None else min(spot.deep, high)


def _match(start: list[_Spot], targets: list[_Spot], copy: _Copy, p: dict) -> np.ndarray:
    """The placement that puts several points on as many: a flange's holes on its mate's.

    Of the turns that bring every point onto one of the targets, the smallest is taken."""
    if {"spin", "x_axis", "axis", "rotate"} & set(p):
        raise RecipeError("with several points on several, the points decide how the part is turned; leave out "
                          "\"axis\", \"spin\", \"x_axis\" and \"rotate\"")
    first = _connect(None, start[0], copy, _Spot(targets[0].at, targets[0].axis), p)
    here = np.array([first[:3, :3] @ s.at + first[:3, 3] for s in start])
    there = np.array([t.at for t in targets])
    axis = targets[0].axis
    a, b = here - here.mean(axis=0), there - there.mean(axis=0)
    k = int(np.argmax(np.linalg.norm(a, axis=1)))
    best = None
    for q in b:
        angle = math.degrees(math.atan2(axis @ np.cross(a[k], q), a[k] @ q - (a[k] @ axis) * (q @ axis)))
        turned = a @ _spin(axis, angle)[:3, :3].T
        gap = max(float(np.linalg.norm(b - t, axis=1).min()) for t in turned)
        if gap < 0.05 and (best is None or abs(angle) < abs(best) - 1e-6):
            best = angle
    if best is None:
        raise RecipeError(f"the {len(start)} points of {p['from']!r} don't line up with those of {p['to']!r}: their "
                          "spacing differs")
    out = _spin(axis, best) @ first
    out[:3, 3] += there.mean(axis=0) - (out[:3, :3] @ np.mean([s.at for s in start], axis=0) + out[:3, 3])
    return out


def _turned_to(c: _Copy, fit, name: str) -> _Copy:
    """A copy moved the way a mating.Fit says, and what it now fits."""
    if fit.slide is not None:
        move = _rigid(np.eye(3), fit.slide)
        spin = c.spin and c.spin.moved(move)
    else:
        move = _at(_spin(fit.axis, fit.turn), fit.at, fit.at)
        angle = c.spin and c.spin.to_turn(fit)
        spin = None if angle is None else replace(c.spin, degrees=angle)
    return replace(c, matrix=_exact(move @ c.matrix), frame=_exact(move @ c.frame), spin=spin, fitted=name)


def _shifted(m: np.ndarray, copy: _Copy, spot: _Spot, offset) -> np.ndarray:
    """A connected part moved off its target: along the target's axis, or by [x, y, z] in the
    directions of the part it is put to."""
    out = m.copy()
    out[:3, 3] += copy.matrix[:3, :3] @ offset if isinstance(offset, np.ndarray) else spot.axis * offset
    return out


# ── Patterns and mirrors of placements ───────────────────────────────────────

def _pattern(pattern, scale: float) -> list[np.ndarray]:
    """Where each copy of a pattern goes: the same patterns a part's steps take."""
    if pattern is None:
        return [np.eye(4)]
    kinds = {"linear": {"type", "direction", "count", "spacing", "direction2", "count2", "spacing2"},
             "polar": {"type", "count", "axis", "center", "angle"}}
    if not isinstance(pattern, dict) or not isinstance(pattern.get("type"), str) or pattern["type"] not in kinds:
        raise RecipeError("\"pattern\" must be an object whose \"type\" is \"linear\" or \"polar\"")
    _refuse_unknown(pattern, kinds[pattern["type"]], f"a {pattern['type']} pattern")
    if pattern["type"] == "linear":
        rows = [("", "+x")] + ([("2", "+y")] if {"count2", "direction2"} & set(pattern) else [])
        runs = [(_direction(pattern.get(f"direction{n}", d), f"pattern direction{n}"), _count(pattern, f"count{n}"),
                 _number(pattern, f"spacing{n}") * scale) for n, d in rows]
        steps = [np.zeros(3)]
        for way, count, spacing in runs:
            steps = [s + way * spacing * k for s in steps for k in range(count)]
        out = [_rigid(np.eye(3), s) for s in steps]
    else:
        count = _count(pattern, "count")
        axis = _direction(pattern.get("axis", "+z"), "pattern axis")
        center = _vec(pattern["center"], 3, "pattern center") * scale if "center" in pattern else np.zeros(3)
        total = _number(pattern, "angle", 360.0)
        if not 0 < abs(total) <= 360:
            raise RecipeError("pattern \"angle\" must be between 0 and 360 degrees")
        step = total / count if abs(abs(total) - 360) < 1e-9 else total / max(count - 1, 1)
        out = [_at(_spin(axis, step * k), center, center) for k in range(count)]
    if len(out) > MAX_COPIES:
        raise RecipeError(f"this pattern makes {len(out)} copies; the limit is {MAX_COPIES}")
    return out


def _mirror_plane(value, scale: float) -> np.ndarray:
    spec = {"plane": value} if isinstance(value, str) else value
    if not isinstance(spec, dict) or set(spec) - {"plane", "offset"} or "plane" not in spec:
        raise RecipeError("\"mirror\" is the plane to copy across: \"YZ\", or {\"plane\": \"YZ\", \"offset\": 0}")
    plane, offset = _plane(spec)
    return _reflection(np.array(_PLANES[plane][2]), offset * scale)


def _mirrored_copy(c: _Copy, across: np.ndarray) -> _Copy:
    part, own = _handed(c.part)
    return _Copy(part, _exact(across @ c.matrix @ own), across @ c.frame, c.id, c.on)


def _handed(part: _Part) -> tuple[_Part, np.ndarray]:
    """The part to use for a mirror image of *part*, and the reflection that makes it so.

    A part with a plane of symmetry is its own mirror image, so the same part is used, turned; a
    left-hand bracket needs a right-hand one made for it.
    """
    if "handed" in part.cache:
        return part.cache["handed"]
    if part.standard:                             # a mirrored screw would have a left-hand thread
        out = part, np.diag([1.0, -1.0, 1.0, 1.0])
    elif part.children:
        flip = _reflection(_X, 0.0)
        out = _twin(part), flip
        for c in part.children:
            child, own = _handed(c.part)
            out[0].children.append(_Copy(child, _exact(flip @ c.matrix @ own), flip @ c.frame, c.id, c.on))
    else:
        own = _symmetry(part)
        if own is not None:
            out = part, own
        else:
            flip = _reflection(_X, 0.0)
            twin = _twin(part)
            # Its threads were made the other hand first, so that the mirror puts them right again.
            twin.features = [f.moved(flip) if not _is_thread(f) else replace(f, frame=flip @ f.frame @ np.diag(
                [1.0, -1.0, 1.0, 1.0])) for f in part.features]
            twin.plain = _reflected(part.plain)
            twin.shape = _reflected(part.remake()) if part.remake else twin.plain
            out = twin, flip
    if out[0] is not part:
        out[0].cache["handed"] = part, out[1]
    part.cache["handed"] = out
    return out


def _twin(part: _Part) -> _Part:
    """A part for the mirror image of another. Its points are looked up on the original and
    mirrored with the copy."""
    return _Part(part.key, f"{part.name[:69]} (mirrored)", part.color, part.material, points=part.points,
                 holes=part.holes, screw=part.screw)


def _is_thread(f) -> bool:
    from .threads import Wound
    return isinstance(f, Wound)


def _symmetry(part: _Part) -> np.ndarray | None:
    """A reflection that leaves the part as it is, through its middle and square to X, Y or Z.

    Points on its surface rule most reflections out quickly; then the two must fill one space."""
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.TopAbs import TopAbs_ON, TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    from .build import _pnt

    solids, it = [], TopExp_Explorer(part.plain, TopAbs_SOLID)
    while it.More():
        solids.append(BRepClass3d_SolidClassifier(it.Current()))
        it.Next()

    def on_surface(p) -> bool:
        for s in solids:
            s.Perform(_pnt(p), 1e-3)
            if s.State() == TopAbs_ON:
                return True
        return False

    samples = [pts[k] for pts, _ in _surface(part) if len(pts) for k in {0, len(pts) // 3, len(pts) // 2, len(pts) - 1}]
    lo, hi = _box(part)
    for normal in np.eye(3):
        offset = float((lo + hi) @ normal / 2)
        m = _reflection(normal, offset)
        if all(on_surface(m[:3, :3] @ p + m[:3, 3]) for p in samples):
            shared, _, _ = _common(part.plain, _reflected(part.plain, normal, offset), 0.0)
            if abs(shared - _size(part)) < 1e-5 * _size(part):
                return m
    return None


def _reflected(shape, normal=_X, offset: float = 0.0):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Trsf
    from .build import _ax2
    t = gp_Trsf()
    t.SetMirror(_ax2(normal * offset, normal))
    return BRepBuilderAPI_Transform(shape, t, True).Shape()


# ── Turning and moving ───────────────────────────────────────────────────────

def _rigid(turn, shift) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = turn, shift
    return m


def _at(turn: np.ndarray, point, target) -> np.ndarray:
    """*turn* followed by the move that brings *point* to *target*."""
    return _rigid(turn[:3, :3], np.asarray(target) - turn[:3, :3] @ point)


def _turn(a, b) -> np.ndarray:
    """The shortest turn that takes direction *a* to *b*; half a turn is made about X (or about
    Z, for a direction along X)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    c = float(a @ b)
    if c > 1 - 1e-12:
        return np.eye(4)
    if c < -1 + 1e-12:
        about = _X if abs(a[0]) < 0.9 else _Z
        about = about - (about @ a) * a
        about = about / np.linalg.norm(about)
        return _rigid(2 * np.outer(about, about) - np.eye(3), np.zeros(3))
    x, y, z = np.cross(a, b)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return _rigid(np.eye(3) + k + k @ k / (1 + c), np.zeros(3))


def _spin(axis, degrees: float) -> np.ndarray:
    """A turn about an axis through the origin, right-handed."""
    s, c = math.sin(math.radians(degrees)), math.cos(math.radians(degrees))
    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return _rigid(np.eye(3) + s * k + (1 - c) * (k @ k), np.zeros(3))


def _reflection(normal: np.ndarray, offset: float) -> np.ndarray:
    return _rigid(np.eye(3) - 2 * np.outer(normal, normal), 2 * offset * normal)


def _exact(m: np.ndarray) -> np.ndarray:
    """A placement without the dust of floating point: a right angle is exactly one."""
    out = m.copy()
    turn = out[:3, :3]
    turn[np.abs(turn) < 1e-12] = 0.0
    turn[np.abs(np.abs(turn) - 1) < 1e-12] = np.round(turn[np.abs(np.abs(turn) - 1) < 1e-12])
    out[:3, 3] = np.round(out[:3, 3], 9) + 0.0
    return out


def _location(m: np.ndarray):
    from OCP.gp import gp_Trsf
    from OCP.TopLoc import TopLoc_Location
    if np.array_equal(m, np.eye(4)):
        return TopLoc_Location()
    t = gp_Trsf()
    t.SetValues(*(float(v) for v in m[:3].ravel()))
    return TopLoc_Location(t)


def _placed(shape, m: np.ndarray):
    return shape.Moved(_location(m))


# ── The document: a tree of named, coloured parts ────────────────────────────

def _document(root: _Part):
    """The assembly as an XDE document, the form STEP is written from, and its shape."""
    from OCP.Quantity import Quantity_Color, Quantity_TOC_sRGB
    from OCP.TCollection import TCollection_ExtendedString, TCollection_HAsciiString
    from OCP.TDataStd import TDataStd_Name
    from OCP.TDocStd import TDocStd_Document
    from OCP.XCAFDoc import XCAFDoc_ColorSurf, XCAFDoc_DocumentTool

    doc = TDocStd_Document(TCollection_ExtendedString("cadvert"))
    shapes = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    colors = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())
    materials = XCAFDoc_DocumentTool.MaterialTool_s(doc.Main())
    labels: dict[int, object] = {}

    def call(label, name: str) -> None:
        TDataStd_Name.Set_s(label, TCollection_ExtendedString(name, True))

    def add(part: _Part):
        if id(part) in labels:
            return labels[id(part)]
        if part.children:
            label = shapes.NewShape()
            total: dict[str, int] = {}
            for c in part.children:
                title = c.id or c.part.name
                total[title] = total.get(title, 0) + 1
            seen: dict[str, int] = {}
            for c in part.children:
                title = c.id or c.part.name
                seen[title] = seen.get(title, 0) + 1
                call(shapes.AddComponent(label, add(c.part), _location(c.matrix)),
                     f"{title} {seen[title]}" if total[title] > 1 else title)
        else:
            label = shapes.AddShape(part.shape, False)
            r, g, b = (v / 255 for v in bytes.fromhex(part.color[1:]))
            colors.SetColor(label, Quantity_Color(r, g, b, Quantity_TOC_sRGB), XCAFDoc_ColorSurf)
            if part.material:
                text = [TCollection_HAsciiString(t) for t in (part.material, "", "density measure",
                                                              "POSITIVE_RATIO_MEASURE")]
                materials.SetMaterial(label, text[0], text[1], 0.0, text[2], text[3])
        call(label, part.name)
        labels[id(part)] = label
        return label

    top = add(root)
    shapes.UpdateAssemblies()
    return doc, shapes.GetShape_s(top)


# ── Checks ───────────────────────────────────────────────────────────────────

class _Fitter:
    """What a fitter would say about the finished assembly.

    Looks at every pair of parts near each other: how much they overlap, and whether they
    touch (clash.py has the sums). A pair seen before, in the same relative position, isn't worked
    out again."""

    def __init__(self, copies: list[_Copy], units: str = "mm"):
        self.copies, self.units = copies, units
        self.ends = time.monotonic() + CHECK_SECONDS
        boxes = [_turned_box(c.matrix, *_box(c.part)) for c in copies]
        self.lo, self.hi = np.array([b[0] for b in boxes]), np.array([b[1] for b in boxes])
        self.known: dict[tuple, object] = {}
        self.group = list(range(len(copies)))        # union-find over parts that touch
        self.skipped: set[tuple[int, int]] = set()

    def _root(self, i: int) -> int:
        while self.group[i] != i:
            self.group[i] = self.group[self.group[i]]
            i = self.group[i]
        return i

    def _join(self, i: int, j: int) -> None:
        self.group[self._root(i)] = self._root(j)

    def _pairs(self):
        for i in range(len(self.copies) - 1):
            lo, hi = self.lo[i] - TOUCHING, self.hi[i] + TOUCHING
            near = np.all((self.lo[i + 1:] <= hi) & (self.hi[i + 1:] >= lo), axis=1)
            for j in np.nonzero(near)[0] + i + 1:
                yield i, int(j)

    def report(self) -> list[str]:
        # The simplest parts first: the most pairs get looked at before time is up, and once a
        # screw is known to hold its nut neither needs measuring against the plate as well.
        effort = [len(_faces(c.part)) for c in self.copies]
        pairs = sorted(self._pairs(), key=lambda p: effort[p[0]] * effort[p[1]])
        clashes: dict[tuple[int, int], list] = {}
        misfits: dict[tuple, list] = {}
        for i, j in pairs:
            mates = self._mates(i, j)
            if mates:
                self._join(i, j)
            for first, second, x in mates:
                if x.problem:
                    misfits.setdefault((id(self.copies[first].part), id(self.copies[second].part), x.problem), []) \
                        .append((x.volume, first, second, x))
            if any(x.problem and not x.volume or not x.fits for *_, x in mates):
                continue                        # said already, and better than by how much they overlap
            volume, where, size = self._overlap(i, j, _core if not any(x.teeth for *_, x in mates) else _toothless)
            if not volume:
                volume, where, size = self._tight(i, j)
            if volume:
                clashes.setdefault((id(self.copies[i].part), id(self.copies[j].part)), []).append(
                    (volume, i, j, where, size))
                self._join(i, j)
        for i, j in pairs:
            if self._root(i) != self._root(j) and self._touch(i, j):
                self._join(i, j)
        out = [self._misfit_text(found) for found in misfits.values()]
        out += [self._clash_text(found) for found in clashes.values()]
        out += self._loose()
        if self.skipped:
            names = list(dict.fromkeys(f"{self._called(i)} with {self._called(j)}" for i, j in sorted(self.skipped)))
            out.append(f"The assembly is large, so not every part was checked against its neighbours: "
                       f"{len(self.skipped)} of {len(pairs)} pairs were left out ({'; '.join(names[:8])}"
                       + (f"; and {len(names) - 8} more" if len(names) > 8 else "") + ").")
        return out

    def _known(self, what: str, i: int, j: int, work, unseen):
        """*work()*, unless the same two parts were in the same position to each other before, or
        there is no time left: then *unseen*."""
        from .worker import doing
        a, b = self.copies[i], self.copies[j]
        between = np.linalg.inv(a.matrix) @ b.matrix
        key = (what, id(a.part), id(b.part), (np.round(between, 4) + 0.0).tobytes())
        if key not in self.known:
            if time.monotonic() > self.ends:
                self.skipped.add((i, j))
                return unseen
            doing(f"checking how {a.part.name} and {b.part.name} fit together")
            self.known[key] = work()
        return self.known[key]

    # ── one pair ──

    def _mates(self, i: int, j: int) -> list[tuple]:
        """(the one to leave, the one to turn, how that fits) for each thread of one part that is in or
        on a thread of the other, and each gear that meshes with one; see mating.py."""
        from .mating import fit
        if not self.copies[i].part.features or not self.copies[j].part.features:
            return []
        a, b = self.copies[i], self.copies[j]
        turned = _to_turn(a, b)[1]
        if a is turned or turned in a.inside:
            i, j, a, b = j, i, b, a
        between = _exact(np.linalg.inv(a.matrix) @ b.matrix)
        key = ("mate", id(a.part), id(b.part), (np.round(between, 4) + 0.0).tobytes())
        if key not in self.known:
            self.known[key] = [x for f in a.part.features for g in b.part.features
                               if (x := fit(f, g.moved(between))) is not None]
        return [(i, j, x.moved(a.matrix)) for x in self.known[key]]

    def _overlap(self, i: int, j: int, seen) -> tuple[float, np.ndarray | None, np.ndarray | None]:
        """(volume shared, where its middle is, its size), or zero. *seen* gives what of a part counts."""
        if np.any(self.lo[i] > self.hi[j] - 1e-4) or np.any(self.lo[j] > self.hi[i] - 1e-4):
            return 0.0, None, None
        a = self.copies[i]
        volume, lo, hi = self._known("overlap", i, j, lambda: self._shared(i, j, seen), (0.0, None, None))
        if not volume:
            return 0.0, None, None
        middle = a.matrix[:3, :3] @ ((lo + hi) / 2) + a.matrix[:3, 3]
        return volume, middle, np.abs(a.matrix[:3, :3]) @ (hi - lo)

    def _shared(self, i: int, j: int, seen) -> tuple[float, np.ndarray | None, np.ndarray | None]:
        """(volume shared, the box that is in), in the first part's own coordinates."""
        from .clash import shared
        a, b = self.copies[i], self.copies[j]
        between = _exact(np.linalg.inv(a.matrix) @ b.matrix)
        least = 1e-4 * min(_size(a.part), _size(b.part))
        one, other = _skin(a.part, seen), _skin(b.part, seen)

        def exactly():
            return _common(seen(a.part), _placed(seen(b.part), between), least)
        if not one.closed or not other.closed:
            return exactly()
        (lo, hi), (low, high) = _box(a.part), _turned_box(between, *_box(b.part))
        found = shared(one, other.moved(between), np.maximum(lo, low), np.minimum(hi, high), PRESS_FIT)
        if found is None or found[0] < least:
            return 0.0, None, None
        if len(_faces(a.part)) + len(_faces(b.part)) < 80 and _is_plain(a.part) and _is_plain(b.part):
            volume, low, high = exactly()       # quick for these, and good for the third digit
            if 0.5 < volume / found[0] < 2:
                rough = np.max(found[2] - found[1]) * 0.02 + 0.1
                same = max(np.abs(low - found[1]).max(), np.abs(high - found[2]).max()) < rough
                return volume, *((low, high) if same else found[1:])
        return found

    def _tight(self, i: int, j: int) -> tuple[float, np.ndarray | None, np.ndarray | None]:
        """The same for a screw in a hole too big to be tapped for it and too small to let it past,
        which :func:`_core` leaves out because a thread may bite into what it is screwed into."""
        for i, j in ((i, j), (j, i)):
            screw, plate = self.copies[i], self.copies[j]
            if plate.part.size or plate.part.standard:
                continue
            between = np.linalg.inv(plate.matrix) @ screw.matrix
            for tube, depth, _ in _threaded_tubes(screw.part):
                axis, start = between[:3, :3] @ tube.axis, between[:3, :3] @ tube.origin + between[:3, 3]
                for hole in _round_walls(plate.part):
                    # The tap drill is the thread's diameter less its pitch; tables round it a little.
                    if not (hole.inside and tube.radius - depth / _BITE / 2 + 0.04 < hole.radius < tube.radius - 0.01):
                        continue
                    off = start - hole.origin
                    if abs(abs(axis @ hole.axis) - 1) > 1e-6 or np.linalg.norm(np.cross(off, hole.axis)) > 0.05:
                        continue
                    if any(_is_thread(f) and f.internal and _on_axis(f, hole) for f in plate.part.features):
                        continue                # it has a thread of its own; mating.py compares them
                    ends = sorted((float(off @ hole.axis), float((off + tube.length * axis) @ hole.axis)))
                    low, high = max(0.0, ends[0]), min(hole.length, ends[1])
                    if high - low > 0.1:
                        wide = 2 * tube.radius
                        middle = hole.origin + (low + high) / 2 * hole.axis
                        return (math.pi * (tube.radius ** 2 - hole.radius ** 2) * (high - low),
                                plate.matrix[:3, :3] @ middle + plate.matrix[:3, 3],
                                wide + (high - low - wide) * np.abs(plate.matrix[:3, :3] @ hole.axis))
        return 0.0, None, None

    def _touch(self, i: int, j: int) -> bool:
        return self._known("touch", i, j, lambda: self._near(i, j), True)     # not seen: nothing to say

    def _near(self, i: int, j: int) -> bool:
        from .clash import near
        a, b = self.copies[i], self.copies[j]
        between = _exact(np.linalg.inv(a.matrix) @ b.matrix)
        (lo, hi), (low, high) = _box(a.part), _turned_box(between, *_box(b.part))
        return near(_skin(a.part, _whole), _skin(b.part, _whole).moved(between), np.maximum(lo, low) - TOUCHING,
                    np.minimum(hi, high) + TOUCHING, TOUCHING)

    # ── what to say ──

    def _called(self, i: int) -> str:
        return _called(self.copies[i])

    def _misfit_text(self, found: list) -> str:
        """What is wrong between two threads, or two gears, and the turn that puts it right."""
        volume, i, j, x = max(found, key=lambda f: f[0])
        mm, unit = _MM[self.units], self.units
        c = _to_turn(self.copies[i], self.copies[j])[1]
        who, it = f"{self._called(i)} and {self._called(j)}", _called(c)
        many = f" in {len(found)} places" if len(found) > 1 else ""
        shared = f" by {volume / mm ** 3:.3g} {unit}³" if volume else ""
        if x.problem == "too tight":
            return (f"{who}: their threads are too tight for each other at any turn, and run into each other{shared}"
                    f"{many}. Give one of them a \"clearance\", such as 0.15 mm.")
        if x.problem != "out of step":
            return f"{who}{many}: {x.problem}." if x.volume == 0 else \
                f"{who}{many}: their threads don't go together: {x.problem}."
        what = "threads" if volume else "teeth"
        text = f"{who}: their {what} are out of step and run into each other{shared}{many}."
        if c.fitted:
            return (f"{text} {it} is turned to fit {c.fitted}, and can't fit both as they stand: "
                    f"move or turn one of the others.")
        if x.slide is not None:
            step = ", ".join(f"{v / mm:.4g}" for v in np.round(x.slide, 4) + 0.0)
            return f"{text} Move {it} by [{step}], or give its placement \"spin\": \"fit\"."
        angle = c.spin.to_turn(x) if c.spin and not many else None
        how = f"Turn {it} by \"spin\": {round(angle, 2):g}, or use \"spin\": \"fit\"." if angle is not None else \
            f"Give {it} \"spin\": \"fit\", which turns it until it fits."
        return f"{text} {how}"

    def _clash_text(self, found: list) -> str:
        volume, i, j, where, size = max(found, key=lambda f: f[0])
        a, b = self.copies[i], self.copies[j]
        mm, unit = _MM[self.units], self.units
        at = ", ".join(f"{v:.4g}" for v in np.round(where / mm, 3) + 0.0)
        spread = " x ".join(f"{v / mm:.3g}" for v in size)
        text = f"{self._called(i)} and {self._called(j)} run into each other"
        if len(found) > 1:
            text += f" in {len(found)} places, the worst"
        text += f" by {volume / mm ** 3:.3g} {unit}³, around [{at}] ({spread} {unit})."
        screw = next((c.part for c in (a, b) if c.part.size), None)
        if screw is not None and not (a.part.standard and b.part.standard):
            other = (b if screw is a.part else a).part
            size = screw.standard["size"]
            return (f"{text} If it belongs there, give {other.name} a hole for it, or check the hole: to let it pass, a "
                    f"\"diameter\" of more than {screw.size / mm:.4g} {unit}; to be screwed into, \"thread\": "
                    f"\"{size}\", and deep enough.")
        return f"{text} Move one of them, or make room for it."

    def _loose(self) -> list[str]:
        """Parts, or groups of them, that nothing holds."""
        groups: dict[int, list[int]] = {}
        for i in range(len(self.copies)):
            groups.setdefault(self._root(i), []).append(i)
        if len(groups) < 2:
            return []
        main = max(groups.values(), key=lambda g: sum(float(np.prod(self.hi[i] - self.lo[i])) for i in g))
        size = float(np.max(self.hi[main].max(axis=0) - self.lo[main].min(axis=0)))
        mm, unit = _MM[self.units], self.units
        said: dict[tuple, list[float]] = {}
        for g in groups.values():
            if g is main:
                continue
            gaps = np.maximum(0, np.maximum(self.lo[g][:, None] - self.hi[main][None], self.lo[main][None]
                                            - self.hi[g][:, None]))
            gaps = np.linalg.norm(gaps, axis=2)
            nearest = self._called(main[int(np.argmin(gaps.min(axis=0)))])
            said.setdefault((self._listing(g), nearest), []).append(float(gaps.min()))
        out = []
        for (who, nearest), gaps in said.items():
            many = f"{len(gaps)} of them" if len(gaps) > 1 else ""
            who += f" ({many})" if many else ""
            if min(gaps) > 2 * size:
                out.append(f"{who}: {min(gaps) / mm:.4g} {unit} from the rest of the assembly. Check the position.")
            else:
                out.append(f"{who}: touching nothing that holds {'them' if many else 'it'}. The nearest part is "
                           f"{nearest}"
                           + (f", {min(gaps) / mm:.3g} {unit} away." if min(gaps) > 0.005 else "."))
        return out[:8] + ([f"… and {len(out) - 8} more parts or groups touch nothing."] if len(out) > 8 else [])

    def _listing(self, group: list[int]) -> str:
        from collections import Counter
        if len(group) == 1:
            return self._called(group[0])
        names = Counter(self.copies[i].part.name for i in group)
        shown = [f"{n} x {name}" if n > 1 else name for name, n in names.most_common(4)]
        return ", ".join(shown) + (f" and {len(names) - 4} more" if len(names) > 4 else "")


def _called(c: _Copy) -> str:
    return c.part.name + (f" '{c.id}'" if c.id and c.id.lower() != c.part.key.lower() else "")


def _is_round(part: _Part) -> bool:
    """Whether a threaded part looks the same, its threads aside, however it is turned about them."""
    if "round" not in part.cache:
        from OCP.BRepAdaptor import BRepAdaptor_Surface
        from OCP.GeomAbs import (GeomAbs_Cone, GeomAbs_Cylinder, GeomAbs_Plane, GeomAbs_Sphere,
                                 GeomAbs_SurfaceOfRevolution, GeomAbs_Torus)
        from .threads import _xyz
        frames = [f.frame for f in part.features if _is_thread(f)]

        def round_(face) -> bool:
            surface = BRepAdaptor_Surface(face, False)
            kind = surface.GetType()
            if kind == GeomAbs_Plane:
                return abs(abs(_xyz(surface.Plane().Axis().Direction()) @ axis) - 1) < 1e-6
            if kind == GeomAbs_Sphere:
                return bool(np.linalg.norm(np.cross(_xyz(surface.Sphere().Location()) - at, axis)) < 1e-3)
            line = {GeomAbs_Cylinder: lambda: surface.Cylinder().Axis(), GeomAbs_Cone: lambda: surface.Cone().Axis(),
                    GeomAbs_Torus: lambda: surface.Torus().Axis(),
                    GeomAbs_SurfaceOfRevolution: surface.AxeOfRevolution}.get(kind)
            return line is not None and (
                abs(abs(_xyz(line().Direction()) @ axis) - 1) < 1e-6
                and bool(np.linalg.norm(np.cross(_xyz(line().Location()) - at, axis)) < 1e-3))
        if frames:
            at, axis = frames[0][:3, 3], frames[0][:3, 2]
        part.cache["round"] = bool(frames) and all(round_(f) for f in _faces(part))
    return part.cache["round"]


def _round_walls(part: _Part) -> list:
    if "tubes" not in part.cache:
        from .threads import _tubes
        part.cache["tubes"] = _tubes(part.plain)
    return part.cache["tubes"]


def _threaded_tubes(part: _Part) -> list[tuple]:
    """What carries an outside thread, as (tube, depth of the thread, how far the thread carries on
    past either end of it, over a chamfer)."""
    if "threaded" not in part.cache:
        from .threads import _Tube
        walls, found = [t for t in _round_walls(part) if not t.inside], []
        if part.screw and not part.features:        # a plain one: how far its thread goes isn't known
            radius, depth = part.screw
            found = [(t, depth, (2 * depth, 2 * depth)) for t in walls if abs(t.radius - radius) < 1e-3]
        else:
            for f in part.features:
                if not _is_thread(f) or f.internal or f.high - f.low < 1e-6:
                    continue
                axis = f.frame[:3, 2]
                tube = _Tube(None, (f.frame @ [0, 0, f.low, 1])[:3], axis, f.bore, f.high - f.low, (), False)
                # No further where the cylinder goes on without a thread, which has to stay clear; but a
                # catalogue screw may have the little run-out a real one has under its head.
                ends = [] if part.standard else [
                    float(end @ axis) for t in walls if abs(t.radius - f.bore) < 1e-3 and _on_axis(f, t)
                    for end in (t.origin, t.origin + t.length * t.axis)]
                low, high = tube.origin @ axis, tube.origin @ axis + tube.length
                depth = f.bore - f.strips[0][0][0]
                found.append((tube, depth, (2 * depth if not ends or low < min(ends) + 0.01 else 0.0,
                                            2 * depth if not ends or high > max(ends) - 0.01 else 0.0)))
        part.cache["threaded"] = found
    return part.cache["threaded"]


def _core(part: _Part):
    """The part as the overlap check sees it: without its outside threads, which are meant to bite
    into what it is screwed into."""
    if "core" not in part.cache:
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
        from .build import _ax2, _boolean

        def round_(tube, radius, before, after):
            return BRepPrimAPI_MakeCylinder(_ax2(tube.origin - before * tube.axis, tube.axis), radius,
                                            tube.length + before + after).Shape()

        rings = [_boolean("cut", round_(tube, tube.radius + 0.1, *past), [round_(tube, tube.radius - depth, 99, 99)])
                 for tube, depth, past in _threaded_tubes(part)]
        part.cache["core"] = _boolean("cut", part.plain, rings) if rings else part.plain
    return part.cache["core"]


def _toothless(part: _Part):
    """The part without its gear teeth: what must still stay clear of a gear that meshes with it.
    Whether the teeth fit is worked out in mating.py, far quicker than from their shapes."""
    if "toothless" not in part.cache:
        from .build import _boolean
        from .gears import tooth_space
        spaces = [tooth_space(f) for f in part.features if not _is_thread(f)]
        part.cache["toothless"] = _boolean("cut", _core(part), spaces) if spaces else _core(part)
    return part.cache["toothless"]


def _turned_box(m: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The box around a moved box: a little generous for one turned off the axes."""
    at = m[:3, :3] @ ((lo + hi) / 2) + m[:3, 3]
    reach = np.abs(m[:3, :3]) @ ((hi - lo) / 2)
    return at - reach, at + reach


def _faces(part: _Part) -> list:
    if "faces" not in part.cache:
        from .utils import faces_of
        part.cache["faces"] = list(faces_of(part.plain))
    return part.cache["faces"]


def _is_plain(part: _Part) -> bool:
    """Whether all its faces are of the kinds the kernel works out quickly."""
    if "is plain" not in part.cache:
        from .utils import _kind
        part.cache["is plain"] = all(_kind(f) == "plain" for f in _faces(part))
    return part.cache["is plain"]


def _whole(part: _Part):
    return part.plain


def _skin(part: _Part, seen):
    """The surface of what *seen* gives of a part, as clash.py takes it: as fine triangles."""
    key = f"skin {seen.__name__}"
    if key not in part.cache:
        from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
        from OCP.BRepMesh import BRepMesh_IncrementalMesh
        from OCP.TopAbs import TopAbs_REVERSED
        from .clash import FINE, Surface
        from .utils import faces_of
        from .viewmesh import _face_triangles
        if seen is not _whole and seen(part) is part.plain:
            return _skin(part, _whole)
        copy = BRepBuilderAPI_Copy(seen(part), False, False).Shape()
        BRepMesh_IncrementalMesh(copy, FINE, False, 0.4, True)
        corners = [np.empty((0, 3, 3))]
        for face in faces_of(copy):
            points, triangles = _face_triangles(face, reversed_=face.Orientation() == TopAbs_REVERSED)[:2]
            corners.append(points[triangles])
        part.cache[key] = Surface(np.concatenate(corners))
    return part.cache[key]


def _size(part: _Part) -> float:
    if "volume" not in part.cache:
        from .build import _volume
        part.cache["volume"] = _volume(part.plain)
    return part.cache["volume"]


def _common(a, b, least: float) -> tuple[float, np.ndarray | None, np.ndarray | None]:
    """The volume two shapes share and its box, leaving out the film of a press fit and anything
    under *least* mm³."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    from .build import _bounds, _volume
    from .utils import surface_area

    op = BRepAlgoAPI_Common(a, b)
    if not op.IsDone() or op.Shape().IsNull():
        return 0.0, None, None
    total, lo, hi = 0.0, np.full(3, np.inf), np.full(3, -np.inf)
    it = TopExp_Explorer(op.Shape(), TopAbs_SOLID)
    while it.More():
        piece = it.Current()
        volume = _volume(piece)
        # Twice the volume over the surface is the thickness of a thin piece.
        if volume > 1e-3 and 2 * volume / max(surface_area(piece), 1e-9) > PRESS_FIT:
            total += volume
            low, high = _bounds(piece)
            lo, hi = np.minimum(lo, low), np.maximum(hi, high)
        it.Next()
    return (total, lo, hi) if total > least else (0.0, None, None)
