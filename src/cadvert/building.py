"""A building from one description, and everything worked out from it.

The ``"building"`` of a plan set says what stands where — levels with walls, openings, rooms and
stairs, a roof, a foundation, a site::

    {"levels": [{"name": "Ground", "height": 2400,
                 "walls": [{"type": "exterior", "points": [[0, 0], [8000, 0], [8000, 6000], [0, 6000]]},
                           {"type": "interior", "points": [[5000, 0], [5000, 6000]]}],
                 "openings": [{"type": "door", "at": [2500, 0]}, {"type": "window", "at": [0, 3000]},
                              {"type": "door", "at": [5000, 1500]}],
                 "rooms": [{"name": "Living", "at": [2500, 3000]}, {"name": "Bedroom", "at": [6500, 3000]}]}],
     "roof": {"type": "gable", "pitch": 35}}

``read_building`` checks it and works out the rest: which rooms the walls enclose and their areas,
which way doors open, how many steps a stair takes, the shape of the roof. ``building_shape`` is the
solid. Plans, elevations and sections (``plans.py``) are all drawn from these, so they agree: an
elevation is a view of the solid and a section a cut through it, not a second description.

Inside, everything is in millimetres, with the ground floor's finished level at zero, X and Y as
on the plan and Z up. Plans are drawn in the recipe's units.
"""

from __future__ import annotations

import math
import re
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from .build import RecipeError

UNITS = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "in": 25.4, "ft": 304.8}
MAX_LEVELS, MAX_WALLS, MAX_OPENINGS, MAX_ROOMS, MAX_FURNITURE = 12, 200, 200, 120, 300
MAX_SPAN = 500_000.0       # mm; a building half a kilometre long is a typo
JOIN = 150.0               # a wall that stops this close to another is run on to meet it
_NEAR = 250.0              # how far off a wall's centre a point "on" it may be, beyond half its thickness

DOORS = ("door", "double_door", "sliding_door", "garage_door")
OPENINGS = (*DOORS, "window", "opening")
DOOR_STYLES = ("panel", "glazed", "flush")
WINDOW_STYLES = ("casement", "fixed", "hung", "sliding")
ROOFS = ("gable", "hip", "shed", "flat")
FOUNDATIONS = ("strip", "slab", "crawl", "basement", "pier")
STAIRS = ("straight", "L", "U")
FIXTURES = ("light", "downlight", "wall_light", "switch", "socket", "data", "tv", "cooker", "fan", "smoke_alarm",
            "heat_alarm", "panel", "outdoor_light")
_FIXTURE_WORDS = {"receptacle": "socket", "outlet": "socket", "smoke_detector": "smoke_alarm", "heat_detector": "heat_alarm",
                  "distribution_board": "panel", "consumer_unit": "panel", "range": "cooker", "exterior_light": "outdoor_light"}
VIEWS = {
    "floor_plan":      {"level"},
    "elevations":      {"sides"},
    "elevation":       {"side"},
    "section":         {"axis", "at", "looking", "label"},
    "roof_plan":       set(),
    "foundation_plan": set(),
    "electrical_plan": {"level"},
    "schedules":       {"of"},
    "site_plan":       set(),
}
SHEET_FIELDS = {"view", "number", "title", "size", "orientation", "scale", "note", "notes", "id"}

# What is left out of a recipe: (metric, feet and inches), both in millimetres.
_USUAL = {
    "height": (2400, 2438.4), "exterior": (300, 165.1), "interior": (100, 114.3), "ground_slab": (150, 101.6),
    "slab": (300, 304.8), "ceiling": (200, 254),
    "door": (900, 914.4), "inner_door": (800, 812.8), "double_door": (1500, 1828.8), "sliding_door": (2100, 1828.8),
    "garage_door": (2700, 2743.2), "window": (1200, 914.4), "opening": (1200, 1219.2),
    "head": (2100, 2032), "garage_head": (2100, 2133.6), "window_height": (1200, 1219.2),
    "roof": (250, 254), "overhang": (400, 406.4), "parapet": (400, 457.2),
    "footing": (600, 508), "footing_depth": (225, 254), "below": (900, 914.4), "slab_below": (450, 457.2),
    "above_ground": (150, 152.4), "timber_above": (200, 203.2), "headroom": (2100, 2133.6), "crawl_above": (450, 457.2), "pier": (450, 406.4), "pier_spacing": (2400, 2438.4),
    "going": (250, 254), "riser": (190, 196.85), "stair": (900, 914.4), "porch_height": (2300, 2438.4), "porch_pad": (450, 457.2), "porch_over": (150, 152.4),
}
BEDROOM = re.compile(r"\bBED|MASTER|GUEST|NURSERY|\bBUNK", re.I)
PASSAGE = re.compile(r"HALL|CORRIDOR|LANDING|LOBBY|PASSAGE|ENTRY|ENTRANCE|FOYER|VESTIBULE|CIRCULATION", re.I)
WET = re.compile(r"BATH|SHOWER|\bWC\b|\bW\.C|TOILET|ENSUITE|EN.SUITE|POWDER|RESTROOM|WASHROOM|LAV|WET ROOM", re.I)


# ── what a building is made of ───────────────────────────────────────────────

@dataclass
class Wall:
    kind: str                               # "exterior" | "interior"
    points: list                            # its reference line, as the recipe or the joints give it
    closed: bool
    thickness: float
    justify: str                            # which side of the points it lies on, walking along them
    construction: str
    bearing: bool
    id: str = ""

    @property
    def segments(self) -> list[tuple]:
        return list(zip(self.points, self.points[1:] + (self.points[:1] if self.closed else [])))

    @property
    def shifts(self) -> tuple[float, float]:
        """How far the left-hand and right-hand faces are from the points, + to the left."""
        t = self.thickness
        return {"center": (t / 2, -t / 2), "left": (t, 0.0), "right": (0.0, -t)}[self.justify]

    def outline(self) -> tuple[list, list]:
        """The wall seen from above: its outer loop, and its inner one if it is a ring."""
        left, right = (offset_line(self.points, s, self.closed) for s in self.shifts)
        if self.closed:
            return (left, right) if abs(loop_area(left)) > abs(loop_area(right)) else (right, left)
        return left + right[::-1], []


@dataclass
class Opening:
    kind: str
    wall: Wall
    segment: int
    start: float                            # along the segment
    width: float
    height: float
    sill: float                             # above its level's floor
    level: Level
    style: str
    panes: int
    mark: str = ""
    note: str = ""
    hinge: str = "start"                    # "start" | "end" of the segment
    swing: str = "left"                     # the side it opens to, walking along the wall
    out: int = 0                            # which side is outdoors: 1 left, -1 right, 0 neither
    rooms: tuple = ()                       # the rooms on its left and right, where there are any

    @property
    def along(self) -> tuple[float, float]:
        (ax, ay), (bx, by) = self.wall.segments[self.segment]
        n = math.hypot(bx - ax, by - ay)
        return (bx - ax) / n, (by - ay) / n

    def at(self, s: float, across: float = 0.5) -> tuple[float, float]:
        """A point ``s`` along the opening; ``across`` runs from the left face (0) to the right (1)."""
        (ax, ay), _ = self.wall.segments[self.segment]
        ux, uy = self.along
        left, right = self.wall.shifts
        off = left + (right - left) * across
        return ax + ux * (self.start + s) - uy * off, ay + uy * (self.start + s) + ux * off

    @property
    def middle(self) -> tuple[float, float]:
        return self.at(self.width / 2)

    @property
    def head(self) -> float:
        return self.sill + self.height


@dataclass
class Room:
    name: str
    at: tuple[float, float]
    level: Level
    number: str = ""
    region: list = field(default_factory=list)      # loops: the outer one, then holes
    area: float = 0.0
    size: tuple[float, float] | None = None         # across and up the page, if it is a rectangle
    finishes: dict = field(default_factory=dict)
    shared: bool = False                            # part of an open space with other rooms in it


@dataclass
class Stair:
    level: Level
    corner: tuple[float, float]
    size: tuple[float, float]
    direction: str                          # the way you start to climb
    shape: str
    turn: str
    width: float
    risers: int
    rise: float
    going: float
    treads: list = field(default_factory=list)      # (polygon, height above the level), landings included
    path: list = field(default_factory=list)        # the line you walk, from the foot to the head


@dataclass
class Level:
    name: str
    height: float                           # floor to ceiling
    slab: float                             # thickness of its own floor
    storey: float | None = None
    open: bool = False                      # no flat ceiling: its rooms go up to the roof, and "height" is where that starts
    elevation: float = 0.0                  # its finished floor
    top: float = 0.0                        # where its walls stop: the underside of what is above
    below_ground: bool = False
    walls: list[Wall] = field(default_factory=list)
    openings: list[Opening] = field(default_factory=list)
    rooms: list[Room] = field(default_factory=list)
    furniture: list[dict] = field(default_factory=list)
    stairs: list[Stair] = field(default_factory=list)
    electrical: list[dict] = field(default_factory=list)
    automatic: bool = True                  # place the fixtures an electrician would expect; "electrical" then changes them
    index: int = 0
    footprint: Any = None                   # flat faces (OpenCascade) at z = 0
    outer: Any = None
    inner: Any = None
    regions: list = field(default_factory=list)     # what the walls enclose: lists of loops

    def walls_of(self, kind: str) -> list[Wall]:
        return [w for w in self.walls if w.kind == kind]


@dataclass
class Roof:
    kind: str
    level: Level
    pitch: float                            # degrees
    overhang: float
    thickness: float
    ridge: str | None
    falls: str | None
    parapet: float
    vaulted: bool
    outline: list
    finish: str = ""
    trusses: bool = False
    under: Any = None                       # the space below its underside, as a solid
    slopes: list | None = None              # that space's upper faces, once worked out
    shape: Any = None
    wings: list = field(default_factory=list)


@dataclass
class Porch:
    name: str
    corner: tuple[float, float]
    size: tuple[float, float]
    level: Level
    roof: bool
    height: float
    steps: str | None
    drop: float
    pitch: float = 8.0                      # of its roof, in degrees
    finish: str = ""


@dataclass
class Foundation:
    kind: str
    above_ground: float                     # the ground floor over the ground outside
    depth: float                            # the underside of the footings below that ground
    width: float
    thickness: float
    wall: float
    spacing: float
    note: str = ""
    clear: float = 0.0                      # how far above the ground timber walls have to start; 0 for masonry


@dataclass
class Building:
    name: str
    units: str
    levels: list[Level]
    roofs: list[Roof] = field(default_factory=list)
    foundation: Foundation | None = None
    porches: list[Porch] = field(default_factory=list)
    constructions: dict = field(default_factory=dict)
    site: dict | None = None
    north: float = 0.0
    sections: list[dict] = field(default_factory=list)
    elevation_sheets: dict = field(default_factory=dict)     # side → its sheet's number
    warnings: list[str] = field(default_factory=list)
    made: dict = field(default_factory=dict)                 # solids, once worked out

    @property
    def k(self) -> float:
        """Millimetres per drawing unit."""
        return UNITS[self.units]

    @property
    def imperial(self) -> bool:
        return self.units in ("in", "ft")

    @property
    def ground(self) -> float:
        return -self.foundation.above_ground

    @property
    def ground_floor(self) -> Level:
        return next(level for level in self.levels if not level.below_ground)

    def level(self, name) -> Level:
        if name is None:
            return self.ground_floor
        wanted = str(name).strip().lower()
        for level in self.levels:
            if level.name.lower() == wanted:
                return level
        near = [level for level in self.levels if wanted in level.name.lower() or level.name.lower() in wanted]
        if len(near) == 1 and wanted:
            return near[0]
        raise RecipeError(f"there is no level {name!r}; the levels are {', '.join(level.name for level in self.levels)}")

    def usual(self, what: str) -> float:
        return _USUAL[what][self.imperial]


# ── reading: values with units, and errors that say where ────────────────────

@contextmanager
def _in(where: str):
    """Errors inside say where in the recipe they are."""
    try:
        yield
    except RecipeError as exc:
        raise RecipeError(f"{where}: {exc}") from None


_IMPERIAL = re.compile(r"""^(-)?\s*(?:(\d+(?:\.\d+)?)\s*(?:'|′|ft|feet|foot))?\s*-?\s*
                           (?:(\d+(?:\.\d+)?)?(?:\s*-?\s*(\d+)\s*/\s*(\d+))?\s*(?:"|″|''|in|inch|inches))?$""", re.X | re.I)


class _Read:
    """Lengths in the recipe's units → millimetres."""

    def __init__(self, units: str):
        self.k = UNITS[units]
        self.units = units
        self.imperial = units in ("in", "ft")

    def usual(self, what: str) -> float:
        return _USUAL[what][self.imperial]

    def value(self, v, what: str) -> float:
        if isinstance(v, str):
            text = v.strip()
            plain = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*(mm|cm|m)?", text)
            if plain:
                return float(plain.group(1)) * (UNITS[plain.group(2)] if plain.group(2) else self.k)
            m = _IMPERIAL.match(text) if text else None
            if m and (m.group(2) or m.group(3) or m.group(4)):
                inches = float(m.group(2) or 0) * 12 + float(m.group(3) or 0)
                inches += float(m.group(4)) / float(m.group(5)) if m.group(4) and float(m.group(5)) else 0.0
                return (-1 if m.group(1) else 1) * inches * 25.4
            raise RecipeError(f"\"{what}\" must be a length in {self.units}, or text with its own unit such as \"350mm\" "
                              f"or \"12'-6\\\"\", not {v!r}")
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise RecipeError(f"\"{what}\" must be a length in {self.units}")
        return float(v) * self.k

    def length(self, d: dict, key: str, usual: float | None = None, least: float = 1.0, most: float = MAX_SPAN) -> float:
        if d.get(key) is None:
            if usual is None:
                raise RecipeError(f"\"{key}\" is required")
            return float(usual)
        v = self.value(d[key], key)
        if v < least - 1e-9:
            raise RecipeError(f"\"{key}\" must be " + ("more than zero" if least <= 1 else f"at least {self.show(least)}"))
        if v > most:
            raise RecipeError(f"\"{key}\" is {self.show(v)}, more than the {self.show(most)} there can be: give it in {self.units}")
        return v

    def point(self, v, what: str) -> tuple[float, float]:
        if not isinstance(v, (list, tuple)) or len(v) != 2:
            raise RecipeError(f"\"{what}\" must be a point [x, y]")
        p = self.value(v[0], what), self.value(v[1], what)
        if max(map(abs, p)) > MAX_SPAN * 10:
            raise RecipeError(f"\"{what}\" is {self.show(max(map(abs, p)))} away: give it in {self.units}")
        return p

    def points(self, v, what: str, least: int = 2) -> list[tuple[float, float]]:
        if not isinstance(v, list) or len(v) < least:
            raise RecipeError(f"\"{what}\" must list at least {least} points [x, y]")
        if len(v) > 500:
            raise RecipeError(f"\"{what}\" can have at most 500 points")
        return [self.point(p, f"{what}[{k}]") for k, p in enumerate(v)]

    def pair(self, d: dict, key: str) -> tuple[float, float]:
        w, h = self.point(d.get(key), key)
        if w <= 0 or h <= 0:
            raise RecipeError(f"both values in \"{key}\" must be more than zero")
        return w, h

    def show(self, mm: float) -> str:
        return show(mm, self.units)


def show(mm: float, units: str) -> str:
    """A length as people write it in those units."""
    if units in ("in", "ft"):
        from .drafting import feet_and_inches
        return feet_and_inches(mm / 304.8)
    if units == "m":
        return f"{mm / 1000:.2f} m"
    return f"{mm:.0f} mm"


def _only(d, allowed: set, what: str) -> dict:
    if not isinstance(d, dict):
        raise RecipeError(f"{what} must be an object")
    bad = set(map(str, d)) - allowed - {"note", "id"}
    if bad:
        raise RecipeError(f"unknown field(s) {', '.join(sorted(bad))}; {what} has {', '.join(sorted(allowed))}")
    return d


def _items(d: dict, key: str, most: int) -> list:
    v = d.get(key)
    if v is None:
        return []
    if not isinstance(v, list):
        raise RecipeError(f"\"{key}\" must be a list")
    if len(v) > most:
        raise RecipeError(f"\"{key}\" can have at most {most} items")
    return v


def _choice(d: dict, key: str, options, usual: str) -> str:
    v = d.get(key, usual)
    match = next((o for o in options if isinstance(v, str) and o.lower() == v.strip().lower().replace(" ", "_").replace("-", "_")), None)
    if match is None:
        raise RecipeError(f"\"{key}\" must be one of {', '.join(options)}, not {v!r}")
    return match


def _words(d: dict, key: str, usual: str = "", most: int = 120) -> str:
    v = d.get(key, usual)
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        v = f"{v:g}"
    if not isinstance(v, str):
        raise RecipeError(f"\"{key}\" must be text")
    return " ".join(v.split())[:most]


def _whole(d: dict, key: str, usual: int, least: int, most: int) -> int:
    v = d.get(key, usual)
    if isinstance(v, bool) or not isinstance(v, int) or not least <= v <= most:
        raise RecipeError(f"\"{key}\" must be a whole number from {least} to {most}")
    return v


def _yes(d: dict, key: str, usual: bool) -> bool:
    v = d.get(key, usual)
    if not isinstance(v, bool):
        raise RecipeError(f"\"{key}\" must be true or false")
    return v


_WAYS = {"up": (0, 1), "down": (0, -1), "left": (-1, 0), "right": (1, 0)}
_WAY_NAMES = {"top": "up", "+y": "up", "back": "up", "rear": "up", "bottom": "down", "-y": "down", "front": "down",
              "-x": "left", "+x": "right"}


def _way(v, what: str) -> str:
    """A side of the page: up, down, left or right."""
    name = str(v).strip().lower()
    name = _WAY_NAMES.get(name, name)
    if name not in _WAYS:
        raise RecipeError(f"\"{what}\" must be \"up\", \"down\", \"left\" or \"right\" on the plan, not {v!r}")
    return name


# ── the recipe ───────────────────────────────────────────────────────────────

_TOP = {"name", "north", "levels", "constructions", "roof", "foundation", "porches", "site", "sections", "params"}
_LEVEL = {"name", "height", "storey", "slab", "ceiling", "knee_wall", "same_as", "walls", "openings", "rooms", "furniture", "stairs", "electrical"}
_WALL = {"type", "points", "closed", "thickness", "line", "construction", "bearing", "same_as", "openings"}
_OPENING = {"type", "at", "width", "height", "sill", "hinge", "swing", "style", "panes", "mark"}
_ROOM = {"name", "at", "outline", "floor", "walls", "ceiling", "number"}
_FURNITURE = {"name", "at", "angle", "size", "corner"}
_STAIR = {"corner", "size", "direction", "shape", "turn", "width", "risers"}
_FIXTURE = {"type", "at", "room", "count", "from", "remove"}
_ROOF = {"type", "pitch", "overhang", "ridge", "falls", "thickness", "parapet", "vaulted", "over", "outline", "finish", "trusses"}
_FOUNDATION = {"type", "above_ground", "depth", "width", "thickness", "wall", "spacing"}
_PORCH = {"name", "corner", "size", "roof", "height", "steps", "level", "pitch", "finish"}
_CONSTRUCTION = {"layers", "finish", "thickness"}
_SITE = {"boundary", "setbacks", "road", "driveway", "paths", "trees"}
_SECTION = {"label", "axis", "at", "looking"}


def read_building(raw, units: str = "mm") -> Building:
    """Check a building's description and work out the rest. Raises RecipeError saying what is
    wrong and where; what can be drawn but a plan checker would query goes in ``.warnings``."""
    from .formula import FormulaError, read_params, resolve

    units = str(units or "mm").strip().lower()
    if units not in UNITS:
        raise RecipeError(f"\"units\" must be one of {', '.join(UNITS)}")
    with _in("Building"):
        _only(raw, _TOP, "a building")
        try:
            names = read_params(raw.get("params"))
            raw = resolve({k: v for k, v in raw.items() if k != "params"}, names)
        except FormulaError as exc:
            raise RecipeError(str(exc)) from None
        read = _Read(units)
        levels = _items(raw, "levels", MAX_LEVELS)
        if not levels:
            raise RecipeError("\"levels\" is required: a list of floors from the lowest up, each with walls, openings and rooms")
        b = Building(name=_words(raw, "name", "Building", 80), units=units, levels=[])
        north = raw.get("north", 0)
        if isinstance(north, bool) or not isinstance(north, (int, float)) or not math.isfinite(north):
            raise RecipeError("\"north\" must be an angle in degrees, counter-clockwise from straight up the page")
        b.north = float(north) % 360
    with _in("Constructions"):
        b.constructions = _constructions(raw.get("constructions"), read)
    _read_levels(b, levels, read)
    with _in("Foundation"):
        _read_foundation(b, raw.get("foundation"), read)
    _stack(b)
    for level, spec in zip(b.levels, b.made.pop("specs")):
        _read_openings(b, level, spec, read)
        _read_rooms(b, level, spec, read)
        _read_furniture(b, level, spec, read)
        _read_stairs(b, level, spec, read)
        with _in(f"Level {level.name!r}, electrical"):
            level.automatic, level.electrical = _read_fixtures(b, level, spec.get("electrical"), read)
    _settle_doors(b)
    _give_marks(b)
    _read_roofs(b, raw.get("roof"), read)
    _high_openings(b)
    for k, p in enumerate(_items(raw, "porches", 12), start=1):
        with _in(f"Porch {k}"):
            b.porches.append(_read_porch(b, p, read))
    with _in("Site"):
        b.site = _read_site(raw.get("site"), read)
    for k, s in enumerate(_items(raw, "sections", 8), start=1):
        with _in(f"Section {k}"):
            b.sections.append(read_section(b, _only(s, _SECTION, "a section"), chr(64 + k)))
    b.warnings += _checks(b)
    return b


_PARTS_CALLED = ((r"(external|exterior|outside|outer)(_walls?)?", "exterior"), (r"(internal|interior|inside|inner|partition)(_walls?)?|partitions", "interior"),
                 (r"(ground|ground_bearing)(_floor|_slab)?|slab", "ground_floor"), (r"((upper|suspended|intermediate|first)_)?floors?", "floor"), (r"roofs?", "roof"))


def _part_called(name) -> str:
    """A build-up by the name the drawings look for: "Ground floor" is ground_floor, "partitions" are interior."""
    low = re.sub(r"[\s-]+", "_", str(name).strip().lower())
    return next((part for pattern, part in _PARTS_CALLED if re.fullmatch(pattern, low)), low)


def _constructions(raw, read: _Read) -> dict:
    """Build-ups by name: {"exterior": {"layers": [["Brick", 102], …], "finish": "brick"}, "roof": "Tiles on battens, …"}."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise RecipeError("\"constructions\" must be an object: {\"exterior\": {\"layers\": [[\"Brick\", 102], [\"Insulation\", 100]]}}")
    out = {}
    for name, spec in raw.items():
        with _in(repr(str(name))):
            if isinstance(spec, (list, str)):
                spec = {"layers": spec if isinstance(spec, list) else [spec]}
            _only(spec, _CONSTRUCTION, "a construction")
            layers = []
            for k, layer in enumerate(_items(spec, "layers", 15)):
                if isinstance(layer, str):
                    layer = [layer, None]
                if not isinstance(layer, list) or len(layer) != 2 or not isinstance(layer[0], str) or not layer[0].strip():
                    raise RecipeError(f"layers[{k}] must be [\"its material\", its thickness], or only its description as text")
                thick = read.value(layer[1], f"layers[{k}] thickness") if layer[1] is not None else 0.0
                if not 0 <= thick < 2000:
                    raise RecipeError(f"layers[{k}]: {read.show(thick)} isn't a thickness a layer can have")
                layers.append((" ".join(layer[0].split())[:160], thick))
            total = sum(t for _, t in layers) if all(t for _, t in layers) else 0.0      # words alone don't add up
            if "thickness" in spec:
                total = read.length(spec, "thickness", most=2000)
            out[_part_called(name)] = {"layers": layers, "finish": _words(spec, "finish"), "thickness": total}
    return out


def outer_finish(b: Building, part: str) -> str:
    """What the walls or the roof are covered with: their "finish", else the first thing in their build-up."""
    spec = b.constructions.get(part) or {"finish": "", "layers": []}
    return spec["finish"] or (spec["layers"][0][0].split(",")[0] if spec["layers"] else "")


def _read_levels(b: Building, raw: list, read: _Read) -> None:
    """The floors and their walls; what stands in the walls is read once they are in place."""
    specs: list[dict] = []
    for k, spec in enumerate(raw):
        where = f"Level {spec['name']!r}" if isinstance(spec, dict) and isinstance(spec.get("name"), str) else f"Level {k + 1}"
        with _in(where):
            _only(spec, _LEVEL, "a level")
            name = _words(spec, "name", ("Ground" if k == 0 else f"Level {k + 1}"), 40) or f"Level {k + 1}"
            if any(level.name.lower() == name.lower() for level in b.levels):
                raise RecipeError("two levels have this name")
            if "same_as" in spec:
                like = specs[b.levels.index(_earlier(b, spec["same_as"]))]
                spec = {**{key: v for key, v in like.items() if key not in ("name", "stairs", "electrical")}, **spec}
            under_roof = _choice(spec, "ceiling", ("flat", "open"), "open" if "knee_wall" in spec else "flat") == "open"
            if "knee_wall" in spec and not under_roof:
                raise RecipeError("\"knee_wall\" is for a ceiling that follows the roof: give \"ceiling\": \"open\" with it, or \"height\" instead")
            made_up = (b.constructions.get("floor") or {}).get("thickness") if k else None
            level = Level(name=name, index=k, open=under_roof,
                          height=read.length(spec, "knee_wall" if "knee_wall" in spec else "height", read.usual("height"),
                                             least=300 if under_roof else 1500, most=30000),
                          slab=read.length(spec, "slab", made_up or read.usual("ground_slab" if k == 0 else "slab"), least=20, most=2000))
            if spec.get("storey") is not None:
                level.storey = read.length(spec, "storey", least=1500, most=30000)
            spec = {**spec, "openings": list(_items(spec, "openings", MAX_OPENINGS))}
            _read_walls(b, level, spec, read)
            b.levels.append(level)
            specs.append(spec)
    b.made["specs"] = specs


def _earlier(b: Building, name) -> Level:
    if not b.levels:
        raise RecipeError("\"same_as\" names a level given before this one, and this is the first")
    return b.level(name)


def _read_walls(b: Building, level: Level, spec: dict, read: _Read) -> None:
    raw = spec.get("walls")
    if isinstance(raw, str):                                    # "same as Ground"
        raw = [{"same_as": re.sub(r"^\s*same\s+as\s+", "", raw, flags=re.I)}]
    if not isinstance(raw, list) or not raw:
        raise RecipeError("\"walls\" must be a list, e.g. [{\"type\": \"exterior\", \"points\": [[0, 0], [8000, 0], "
                          "[8000, 6000], [0, 6000]]}], or \"same as Ground\"")
    if len(raw) > MAX_WALLS:
        raise RecipeError(f"a level can have at most {MAX_WALLS} walls")
    for k, w in enumerate(raw, start=1):
        with _in(f"wall {k}" + (f" ({w['id']})" if isinstance(w, dict) and w.get("id") else "")):
            _only(w, _WALL, "a wall")
            if "same_as" in w:
                like = _earlier(b, w["same_as"])
                kinds = (_choice(w, "type", ("exterior", "interior"), "exterior"),) if "type" in w else ("exterior", "interior")
                level.walls += [Wall(**{**other.__dict__, "points": list(other.points)}) for other in like.walls if other.kind in kinds]
                continue
            kind = _choice(w, "type", ("exterior", "interior"), "interior")
            spec["openings"] += _items(w, "openings", MAX_OPENINGS)
            points = _tidy_line(read.points(w.get("points"), "points"))
            ring = len(points) >= 3 and math.dist(points[0], points[-1]) < 1.0
            if ring:
                points.pop()
            closed = _yes(w, "closed", ring or (kind == "exterior" and len(points) >= 3))
            if len(points) < (3 if closed else 2):
                raise RecipeError("its points are all the same" if len(points) < 2 else "a closed wall needs at least three corners")
            build = _part_called(_words(w, "construction", kind))
            if build not in b.constructions and "construction" in w:
                raise RecipeError(f"there is no construction {w['construction']!r}; \"constructions\" has "
                                  + (", ".join(b.constructions) or "none"))
            usual = (b.constructions.get(build) or {}).get("thickness") or read.usual(kind)
            thick = read.length(w, "thickness", usual, least=20, most=2000)
            if closed and loop_area(points) < 0:
                points = points[:1] + points[:0:-1]              # counter-clockwise, so the rooms are on the left
            if closed and _crosses_itself(points):
                raise RecipeError("the wall crosses itself: list its corners in order, going round")
            if closed and abs(loop_area(points)) < 1e5:
                raise RecipeError("the wall encloses nothing")
            line = _choice(w, "line", ("outside", "center", "inside"),
                           "outside" if kind == "exterior" and len(points) > 2 else "center")
            turn = loop_area(points) if len(points) > 2 else 0.0
            inward = "left" if turn >= 0 else "right"            # where the rooms are, walking along
            justify = {"center": "center", "outside": inward, "inside": {"left": "right", "right": "left"}[inward]}[line]
            for run, shut in (_beside_others(level, points, closed) if kind == "exterior" else [(points, closed)]):
                level.walls.append(Wall(kind, run, shut, thick, justify, build, _yes(w, "bearing", False), _words(w, "id")))
    if not level.walls_of("exterior"):
        raise RecipeError("it has no exterior walls: give the outline as a wall with \"type\": \"exterior\"")
    if len(level.walls) > MAX_WALLS:
        raise RecipeError(f"a level can have at most {MAX_WALLS} walls")
    _meet(level, b, read)


def _beside_others(level: Level, points: list, closed: bool) -> list[tuple[list, bool]]:
    """A ring drawn against an earlier one shares its wall: the stretches that lie along it go,
    so a garage given as a rectangle beside the house doesn't get a second wall there."""
    others = [(a, b) for w in level.walls_of("exterior") for a, b in w.segments]
    if not closed or not others:
        return [(points, closed)]
    pieces: list[tuple] = []                  # what is left of each side, in order
    for a, b in zip(points, points[1:] + points[:1]):
        length = math.dist(a, b)
        ux, uy = (b[0] - a[0]) / length, (b[1] - a[1]) / length
        cuts = []
        for c, d in others:
            if max(abs(-uy * (p[0] - a[0]) + ux * (p[1] - a[1])) for p in (c, d)) > 2.0:
                continue
            s = sorted(ux * (p[0] - a[0]) + uy * (p[1] - a[1]) for p in (c, d))
            lo, hi = max(s[0], 0.0), min(s[1], length)
            if hi - lo > 1.0:
                cuts.append((lo, hi))
        at = 0.0
        for lo, hi in sorted(cuts) + [(length, length)]:
            if lo - at > 1.0:
                pieces.append(((a[0] + ux * at, a[1] + uy * at), (a[0] + ux * lo, a[1] + uy * lo)))
            at = max(at, hi)
    runs: list[list] = []
    for a, b in pieces:
        if runs and math.dist(runs[-1][-1], a) < 1.0:
            runs[-1].append(b)
        else:
            runs.append([a, b])
    if len(runs) > 1 and math.dist(runs[-1][-1], runs[0][0]) < 1.0:
        runs[0] = runs.pop()[:-1] + runs[0]
    if len(runs) == 1 and len(runs[0]) == len(points) + 1:
        return [(points, True)]
    if not runs:
        raise RecipeError("this outline is the same as one given before")
    return [(run, False) for run in runs]


def _meet(level: Level, b: Building, read: _Read) -> None:
    """Run the ends of walls that stop just short of another on to it; note those that stop well short."""
    for wall in level.walls:
        if wall.closed:
            continue
        for end in (0, -1):
            tip, before = wall.points[end], wall.points[1 if end == 0 else -2]
            ux, uy = _unit(before, tip)
            best = None
            for other in level.walls:
                for c, d in ((_mid(other, seg)) for seg in other.segments if not (other is wall and tip in seg)):
                    away = _from_segment(tip, c, d)
                    if away <= other.thickness / 2 + 1.0:
                        best = (0.0, 0.0)
                        break
                    hit = _ray(tip, (ux, uy), c, d)
                    if hit is not None and (best is None or hit - other.thickness / 2 < best[0]):
                        best = (hit - other.thickness / 2, hit)
                if best == (0.0, 0.0):
                    break
            if best is None or best[1] == 0.0:
                if best is None and wall.kind == "interior":
                    b.warnings.append(f"{level.name}: an interior wall ends at {_at(tip, read)} without meeting another wall.")
                continue
            if best[0] <= JOIN:
                wall.points[end] = (tip[0] + ux * best[1], tip[1] + uy * best[1])
            elif best[0] < 700 and wall.kind == "interior":
                b.warnings.append(f"{level.name}: an interior wall ends at {_at(tip, read)}, {read.show(best[0])} short of the "
                                  "next wall — end it on that wall, or give the gap as an opening.")


def _at(p, read_or_units) -> str:
    k = read_or_units.k if hasattr(read_or_units, "k") else UNITS[read_or_units]
    return f"[{p[0] / k:.5g}, {p[1] / k:.5g}]"


_FRAMED = re.compile(r"STUD|FRAM|LUMBER|\b2\s*X\s*\d|\bLOGS?\b|\bCLT\b|\bSIPS?\b|\bOSB\b|PLYWOOD|SHEATH|GLULAM")
_MASONRY = re.compile(r"BRICK|BLOCK|STONE|CONCRETE|\bCMU\b|\bICF\b|MASONRY")


def _framed(b: Building) -> bool:
    """Whether the outside walls are timber: by what their layers are called, else thin walls in feet and inches."""
    build = b.constructions.get("exterior") or {"layers": []}
    layers = " ".join(name for name, _ in build["layers"]).upper()
    if layers:
        return bool(_FRAMED.search(layers)) or bool(re.search(r"TIMBER|WOOD", layers)) and not _MASONRY.search(layers)
    return b.imperial and max(w.thickness for w in b.levels[0].walls_of("exterior")) < 250


def _read_foundation(b: Building, raw, read: _Read) -> None:
    raw = _only({} if raw is None else {"type": raw} if isinstance(raw, str) else raw, _FOUNDATION, "a foundation")
    cellar = bool(re.search(r"BASEMENT|CELLAR|LOWER GROUND", b.levels[0].name, re.I)) and len(b.levels) > 1
    kind = _choice(raw, "type", FOUNDATIONS, "basement" if cellar else "strip")
    if kind == "basement" and len(b.levels) < 2:
        raise RecipeError("a basement is a level too: give it first in \"levels\", with its walls, then the ground floor")
    b.levels[0].below_ground = kind == "basement"
    raised = kind in ("crawl", "pier")
    below = b.levels[0]
    if raised and "slab" not in b.made["specs"][0]:
        below.slab = (b.constructions.get("ground_floor") or {}).get("thickness") or read.usual("slab")
    clear = read.usual("timber_above") if kind in ("strip", "slab") and _framed(b) else 0.0
    usual = read.usual("crawl_above") if raised else clear or read.usual("above_ground")
    b.foundation = Foundation(
        kind=kind,
        above_ground=read.length(raw, "above_ground", usual, least=0, most=5000),
        depth=read.length(raw, "depth", read.usual("slab_below" if kind == "slab" else "below"), least=50, most=10000),
        width=read.length(raw, "width", read.usual("pier" if kind == "pier" else "footing"), least=100, most=5000),
        thickness=read.length(raw, "thickness", read.usual("footing_depth"), least=50, most=3000),
        wall=read.length(raw, "wall", max(w.thickness for w in below.walls_of("exterior")), least=50, most=2000),
        spacing=read.length(raw, "spacing", read.usual("pier_spacing"), least=500, most=20000),
        note=_words(raw, "note"), clear=clear)
    if clear and b.foundation.above_ground < clear - 1:
        b.warnings.append(f"The ground floor is only {read.show(b.foundation.above_ground)} above the ground outside, too low for timber walls: they are drawn "
                          f"on a curb {read.show(clear - b.foundation.above_ground)} high. With \"above_ground\" {read.show(clear)} or more they stand on the slab.")


def wall_foot(b: Building, level: Level) -> float:
    """Where a level's outside walls start. Timber stands on the slab, or on a curb that keeps it clear
    of the ground; masonry goes on down to the wall of the foundation."""
    if level.index or not b.foundation.clear:
        return level.elevation - level.slab
    return max(level.elevation, b.ground + b.foundation.clear)


def _stack(b: Building) -> None:
    """Heights of the floors, from the thickness of what lies between them, and their flat shapes."""
    ground = 1 if b.levels[0].below_ground else 0
    if ground >= len(b.levels):
        ground = 0
    rises = []
    for level, above in zip(b.levels, b.levels[1:]):
        rise = level.height + above.slab
        if level.storey is not None:
            if level.storey < rise - 1:
                raise RecipeError(f"Level {level.name!r}: its storey, {show(level.storey, b.units)} floor to floor, is less than its "
                                  f"height plus the floor above ({show(rise, b.units)})")
            rise = level.storey
        rises.append(rise)
    b.levels[ground].elevation = 0.0
    for k in range(ground + 1, len(b.levels)):
        b.levels[k].elevation = b.levels[k - 1].elevation + rises[k - 1]
    for k in range(ground - 1, -1, -1):
        b.levels[k].elevation = b.levels[k + 1].elevation - rises[k]
    for k, level in enumerate(b.levels):
        above = b.levels[k + 1] if k + 1 < len(b.levels) else None
        level.top = above.elevation - above.slab if above else level.elevation + max(level.height, level.storey or 0.0)
        faces = []
        for wall in level.walls_of("exterior"):
            run = wall.points if wall.justify != "center" else offset_line(wall.points, _away(wall), wall.closed)
            if len(run) > 2:
                faces.append(flat(run))
        if not faces:
            raise RecipeError(f"Level {level.name!r}: its exterior walls don't enclose anything")
        level.footprint = united(faces)
        level.outer = united([flat(*w.outline()) for w in level.walls_of("exterior")])
        inner = [flat(*w.outline()) for w in level.walls_of("interior")]
        level.inner = without(united(inner), [level.outer]) if inner else None
        rooms = without(level.footprint, [level.outer] + ([level.inner] if inner else []))
        level.regions = [r for r in loops_of(rooms) if loop_area(r[0]) > 2e4]
        if not level.regions:
            raise RecipeError(f"Level {level.name!r}: its exterior walls don't go all the way round, so they enclose no room — "
                              "give the whole outline as one closed wall")


def _away(wall: Wall) -> float:
    """From a centre line to the outside face."""
    return wall.thickness / 2 * (-1 if loop_area(wall.points) >= 0 else 1)


def _read_openings(b: Building, level: Level, spec: dict, read: _Read) -> None:
    for k, raw in enumerate(spec["openings"], start=1):
        tag = f" ({raw['mark']})" if isinstance(raw, dict) and isinstance(raw.get("mark"), str) else ""
        with _in(f"Level {level.name!r}, opening {k}{tag}"):
            _only(raw, _OPENING, "an opening")
            kind = _choice(raw, "type", OPENINGS, "window")
            spot = read.point(raw.get("at"), "at") if "at" in raw else None
            if spot is None:
                raise RecipeError("\"at\" is required: a point [x, y] on the wall, the middle of the opening")
            wall, segment, middle = _wall_at(level, spot, read)
            usual = read.usual("inner_door" if kind == "door" and wall.kind == "interior" else kind)
            width = read.length(raw, "width", usual, least=100, most=30000)
            head = read.usual("garage_head" if kind == "garage_door" else "head")
            if kind == "window":
                if raw.get("height") is None and raw.get("sill") is not None:
                    sill = read.length(raw, "sill", least=0)
                    height = head - sill if head - sill >= 300 else read.usual("window_height")
                else:
                    height = read.length(raw, "height", read.usual("window_height"), least=100, most=20000)
                    sill = read.length(raw, "sill", max(head - height, 0.0), least=0)
            else:
                height = read.length(raw, "height", head, least=500, most=20000)
                sill = read.length(raw, "sill", 0.0, least=0)
            (ax, ay), (bx, by) = wall.segments[segment]
            length = math.hypot(bx - ax, by - ay)
            if middle - width / 2 < -1.0 or middle + width / 2 > length + 1.0:
                raise RecipeError(f"it is {read.show(width)} wide and {read.show(max(min(middle, length - middle), 0.0))} from the end of its "
                                  f"wall, which is {read.show(length)} long: move it along or make it narrower (\"at\" is its middle)")
            style = _choice(raw, "style", WINDOW_STYLES if kind == "window" else DOOR_STYLES,
                            "casement" if kind == "window" else "glazed" if kind == "sliding_door" else "panel" if wall.kind == "exterior" else "flush")
            usual_panes = max(1, min(8, round(width / (750 if kind == "window" else 1000)))) if style != "hung" else 1
            panes = _whole(raw, "panes", usual_panes if kind in ("window", "sliding_door") else 1, 1, 12)
            o = Opening(kind, wall, segment, middle - width / 2, width, height, sill, level, style, max(panes, 2 if kind == "sliding_door" else 1),
                        mark=_words(raw, "mark", "", 8), note=_words(raw, "note"))
            for other in level.openings:
                if other.wall is wall and other.segment == segment and other.start < o.start + o.width - 1 and o.start < other.start + other.width - 1:
                    raise RecipeError(f"it overlaps the {other.kind.replace('_', ' ')} at {_at(other.middle, read)} in the same wall")
            o.hinge, o.swing = str(raw.get("hinge", "")), str(raw.get("swing", ""))      # settled once there are rooms
            level.openings.append(o)
            if o.head > level.top - level.elevation + 1.0:       # in a gable it may: that is known once there is a roof
                b.made.setdefault("high", []).append((f"Level {level.name!r}, opening {k}{tag}", o))


def _high_openings(b: Building) -> None:
    """Openings higher than the walls are in a gable, or in a partition that goes up to an open roof,
    or they can't be."""
    for where, o in b.made.pop("high", []):
        level = o.level
        rises = o.wall.kind == "exterior" or any(r.level is level and r.vaulted for r in b.roofs)
        above = b.levels[level.index + 1].footprint if level.index + 1 < len(b.levels) else None
        ends = [o.at(s, across) for s in (0, o.width) for across in (0.0, 1.0)]
        covered = above is not None and any(inside(o.at(s), [lp for loops in loops_of(above) for lp in loops]) for s in (0, o.width))
        roofs = [] if covered else [_roof_height(b, level, p) for p in ends]
        if rises and roofs and None not in roofs and min(roofs) > o.head - 1:
            continue
        with _in(where):
            high = None if not roofs or None in roofs else max(min(roofs), level.top - level.elevation)
            raise RecipeError(f"its top is {show(o.head, b.units)} above the floor, higher than the wall ({show(level.top - level.elevation, b.units)})"
                              + (f"; the roof is {show(high, b.units)} up at the lower of its jambs: lower it, or move it to the middle of a gable"
                                 if high and high > level.top - level.elevation + 1 and rises else ""))


def _roof_height(b: Building, level: Level, p) -> float | None:
    """How far the underside of the roof over a level is above its floor at a point; None where there is no roof."""
    heights = []
    for r in b.roofs:
        if r.level is level and r.kind != "flat":
            for loops, n in _undersides(r):
                if inside(p, [[(q[0], q[1]) for q in lp] for lp in loops]):
                    q = loops[0][0]
                    heights.append(q[2] - ((p[0] - q[0]) * n[0] + (p[1] - q[1]) * n[1]) / n[2] - level.elevation)
    return max(heights, default=None)


def _undersides(r: Roof) -> list:
    """The slopes of the space under a roof."""
    if r.slopes is None:
        r.slopes = [(loops, n) for loops, n in faces_of(r.under) if n[2] > 0.05]
    return r.slopes


def headroom(b: Building, level: Level, p) -> float:
    """From the floor to the ceiling at a point: the flat one, or an open roof's underside."""
    high = _roof_height(b, level, p) if any(r.level is level and r.vaulted for r in b.roofs) else None
    return high if high is not None else level.height


def _wall_at(level: Level, spot, read: _Read) -> tuple[Wall, int, float]:
    """The wall a point is on: the wall, which stretch of it, and how far along."""
    best = None
    for wall in level.walls:
        for k, seg in enumerate(wall.segments):
            c, d = _mid(wall, seg)
            away = _from_segment(spot, c, d)
            if best is None or away - wall.thickness / 2 < best[0] - 1e-6:
                ux, uy = _unit(seg[0], seg[1])
                best = (away - wall.thickness / 2, wall, k, ux * (spot[0] - seg[0][0]) + uy * (spot[1] - seg[0][1]), away)
    if best[0] > _NEAR:
        _, wall, k, _, away = best
        a, c = wall.segments[k]
        raise RecipeError(f"{_at(spot, read)} isn't on a wall: the nearest, from {_at(a, read)} to {_at(c, read)}, is {read.show(away)} away")
    return best[1], best[2], best[3]


def _read_rooms(b: Building, level: Level, spec: dict, read: _Read) -> None:
    raw = _items(spec, "rooms", MAX_ROOMS)
    found: dict[int, list[Room]] = {}
    for k, r in enumerate(raw, start=1):
        with _in(f"Level {level.name!r}, room {k}" + (f" ({r['name']})" if isinstance(r, dict) and r.get("name") else "")):
            _only(r, _ROOM, "a room")
            name = _words(r, "name", "", 40)
            if not name:
                raise RecipeError("\"name\" is required")
            outline = read.points(r["outline"], "outline", 3) if "outline" in r else None
            if outline is None and "at" not in r:
                raise RecipeError("\"at\" is required: any point [x, y] inside the room")
            at = read.point(r["at"], "at") if "at" in r else _centre(outline)
            region = _region_at(level, at)
            if region is None:
                raise RecipeError(f"{_at(at, read)} isn't inside any room: give a point well inside its walls")
            room = Room(name.upper(), at, level, number=_words(r, "number", "", 8),
                        finishes={key: _words(r, key) for key in ("floor", "walls", "ceiling") if r.get(key)})
            if outline is not None:
                part = loops_of(shared(flat(level.regions[region][0], level.regions[region][1:]), flat(outline)))
                if part:
                    room.region = max(part, key=lambda loops: loop_area(loops[0]))
            found.setdefault(region, []).append(room)
            level.rooms.append(room)
    for index, rooms in found.items():
        region = level.regions[index]
        rest = [r for r in rooms if not r.region]
        given = [r for r in rooms if r.region]
        if given and rest:
            left = loops_of(without(flat(region[0], region[1:]), [flat(r.region[0], r.region[1:]) for r in given]))
            region = max(left, key=lambda loops: loop_area(loops[0])) if left else region
        for room in rest:
            room.region = region
            room.shared = len(rest) > 1
    for n, room in enumerate(level.rooms, start=1):
        floor = level.index + (0 if b.levels[0].below_ground else 1)
        room.number = room.number or f"{floor}{n:02d}"
        room.area = sum(abs(loop_area(lp)) * (1 if k == 0 else -1) for k, lp in enumerate(room.region))
        room.size = _rectangle(room.region) if not room.shared else None


def _region_at(level: Level, p) -> int | None:
    return next((k for k, loops in enumerate(level.regions) if inside(p, loops)), None)


def _rectangle(loops: list) -> tuple[float, float] | None:
    """Across and up, when a room is a rectangle square to the page."""
    if len(loops) != 1 or len(loops[0]) != 4:
        return None
    xs, ys = {round(p[0]) for p in loops[0]}, {round(p[1]) for p in loops[0]}
    return (max(xs) - min(xs), max(ys) - min(ys)) if len(xs) == 2 and len(ys) == 2 else None


def _read_furniture(b: Building, level: Level, spec: dict, read: _Read) -> None:
    from .drafting import SYMBOLS

    for k, f in enumerate(_items(spec, "furniture", MAX_FURNITURE), start=1):
        with _in(f"Level {level.name!r}, furniture {k}" + (f" ({f['name']})" if isinstance(f, dict) and f.get("name") else "")):
            _only(f, _FURNITURE, "a piece of furniture")
            name = _words(f, "name", "", 40)
            symbol = name.lower().replace(" ", "_").replace("-", "_")
            if symbol in SYMBOLS and "at" in f:
                w, d = read.pair(f, "size") if "size" in f else SYMBOLS[symbol][:2]
                at = read.point(f["at"], "at")
                if "angle" in f:
                    angle = f["angle"]
                    if isinstance(angle, bool) or not isinstance(angle, (int, float)) or not math.isfinite(angle):
                        raise RecipeError("\"angle\" must be a number of degrees")
                else:
                    at, angle = _against(level, at)
                item = {"symbol": symbol, "at": at, "size": (float(w), float(d)), "angle": float(angle)}
                a = math.radians(item["angle"])
                item["box"] = [(at[0] + u * math.cos(a) + v * math.sin(a), at[1] + u * math.sin(a) - v * math.cos(a))
                               for u, v in ((-w / 2, 0), (w / 2, 0), (w / 2, d), (-w / 2, d))]
            elif "corner" in f and "size" in f:
                (x, y), (w, d) = read.point(f["corner"], "corner"), read.pair(f, "size")
                item = {"symbol": None, "name": name.upper(), "box": [(x, y), (x + w, y), (x + w, y + d), (x, y + d)]}
            else:
                raise RecipeError(f"give a symbol's \"name\" and \"at\" ({', '.join(SYMBOLS)}), or for anything else "
                                  "(\"Worktop\", \"Island\") its \"name\", \"corner\" and \"size\"")
            level.furniture.append(item)


def _against(level: Level, at) -> tuple[tuple[float, float], float]:
    """Something placed at a wall stands with its back to it; elsewhere it faces down the page."""
    region = _region_at(level, at)
    loops = level.regions[region] if region is not None else [lp for r in level.regions for lp in r]
    best = None
    for loop in loops:
        for a, b in zip(loop, loop[1:] + loop[:1]):
            away = _from_segment(at, a, b)
            if math.dist(a, b) > 100 and (best is None or away < best[0] - 1e-6):
                best = (away, a, b)
    if best is None or best[0] > 250:
        return at, 0.0
    _, a, b = best
    ux, uy = _unit(a, b)
    s = ux * (at[0] - a[0]) + uy * (at[1] - a[1])
    foot = (a[0] + ux * s, a[1] + uy * s)
    # The room is to the left of its loop's outer edges and of a hole's, as they are drawn.
    return foot, (math.degrees(math.atan2(uy, ux)) + 180.0) % 360


def _read_stairs(b: Building, level: Level, spec: dict, read: _Read) -> None:
    for k, raw in enumerate(_items(spec, "stairs", 6), start=1):
        with _in(f"Level {level.name!r}, stair {k}"):
            _only(raw, _STAIR, "a stair")
            if level.index + 1 >= len(b.levels):
                raise RecipeError("there is no level above for it to reach: give a stair on the level it starts from")
            above = b.levels[level.index + 1]
            climb = above.elevation - level.elevation
            shape = _choice(raw, "shape", STAIRS, "straight")
            way = _way(raw.get("direction", "up"), "direction")
            turn = _choice(raw, "turn", ("left", "right"), "left")
            risers = _whole(raw, "risers", math.ceil(climb / read.usual("riser") - 1e-6), 2, 60)
            width = read.length(raw, "width", read.usual("stair"), least=400, most=10000)
            corner = read.point(raw.get("corner"), "corner")
            upright = way in ("up", "down")
            if "size" in raw:
                size = read.pair(raw, "size")
            else:
                going = read.usual("going")
                treads = risers - 1
                if shape == "straight":
                    run, across = treads * going, width
                elif shape == "L":
                    run, across = (treads - 1 - (treads - 1) // 2) * going + width, (treads - 1) // 2 * going + width
                else:
                    run, across = math.ceil((treads - 1) / 2) * going + width, 2 * width + 100
                size = (across, run) if upright else (run, across)
            s = Stair(level, corner, size, way, shape, turn, width, risers, climb / risers, 0.0)
            _lay_stair(s, read, "width" in raw)
            level.stairs.append(s)


def _lay_stair(s: Stair, read: _Read, width_given: bool) -> None:
    """The treads and landings, in a frame where you set off up the page from the lower edge."""
    upright = s.direction in ("up", "down")
    across, run = s.size if upright else s.size[::-1]
    treads = s.risers - 1
    if s.shape == "straight":
        s.width = across
        s.going = min(run / treads, 320.0)
        boxes = [((0, k * s.going, across, (k + 1) * s.going), k + 1) for k in range(treads)]
        path = [(across / 2, 0.0), (across / 2, treads * s.going)]
    elif s.shape == "L":
        s.width = min(s.width, across / 2, run / 2) if not width_given else s.width
        w = s.width
        first, second = run - w, across - w                      # the lengths left for the two flights
        if min(first, second) < 150:
            raise RecipeError(f"its two flights don't fit in {read.show(across)} by {read.show(run)} with a landing {read.show(w)} square")
        a = max(1, min(treads - 2, round((treads - 1) * first / (first + second))))
        c = treads - 1 - a
        s.going = min(first / a, second / c, 320.0)
        g = s.going
        boxes = [((0, first - (a - k) * g, w, first - (a - k - 1) * g), k + 1) for k in range(a)]
        boxes += [((0, first, w, run), a + 1)]
        boxes += [((w + k * g, first, w + (k + 1) * g, run), a + 2 + k) for k in range(c)]
        path = [(w / 2, first - a * g), (w / 2, first + w / 2), (w + c * g, first + w / 2)]
    else:
        s.width = min(s.width, across / 2) if width_given else (across - min(100.0, across * 0.05)) / 2
        w = s.width
        landing = min(w, run * 0.45)
        a = math.ceil((treads - 1) / 2)
        c = treads - 1 - a
        s.going = min((run - landing) / a, 320.0)
        g, foot = s.going, run - landing - a * s.going
        boxes = [((0, foot + k * g, w, foot + (k + 1) * g), k + 1) for k in range(a)]
        boxes += [((0, run - landing, across, run), a + 1)]
        boxes += [((across - w, run - landing - (k + 1) * g, across, run - landing - k * g), a + 2 + k) for k in range(c)]
        middle = run - landing / 2
        path = [(w / 2, foot), (w / 2, middle), (across - w / 2, middle), (across - w / 2, run - landing - c * g)]
    if s.going < 120:
        raise RecipeError(f"{s.risers} steps don't fit in {read.show(run)}: its treads would be {read.show(s.going)} deep — make it longer")
    if s.shape != "straight" and s.turn == "left":               # laid out above turning to the right
        boxes = [((across - x1, y0, across - x0, y1), n) for (x0, y0, x1, y1), n in boxes]
        path = [(across - x, y) for x, y in path]

    x0, y0 = s.corner
    w, h = s.size

    def place(x: float, y: float) -> tuple[float, float]:
        return {"up": (x0 + x, y0 + y), "down": (x0 + w - x, y0 + h - y),
                "right": (x0 + y, y0 + h - x), "left": (x0 + w - y, y0 + x)}[s.direction]

    s.treads = [([place(a, c), place(b, c), place(b, d), place(a, d)], n * s.rise) for (a, c, b, d), n in boxes]
    s.treads = [(poly if loop_area(poly) > 0 else poly[::-1], z) for poly, z in s.treads]
    s.path = [place(x, y) for x, y in path]


def _read_fixtures(b: Building, level: Level, raw, read: _Read) -> tuple[bool, list[dict]]:
    """Lights, switches and sockets: whether they are placed by rule, and those given. A list is all
    there is, unless it has "auto" in it: then its items add to what is placed by rule, or change it."""
    if raw is None or raw == "auto":
        return True, []
    if not isinstance(raw, list):
        raise RecipeError("\"electrical\" must be a list of fixtures; leave it out to have them placed, or put \"auto\" first in the list "
                          "to change some of those placed")
    if len(raw) > 400:
        raise RecipeError("\"electrical\" can have at most 400 fixtures")
    auto, out = "auto" in raw, []
    for k, f in enumerate(raw, start=1):
        if f == "auto":
            continue
        with _in(f"fixture {k}"):
            _only(f, _FIXTURE, "a fixture")
            word = re.sub(r"[\s-]+", "_", str(f.get("type", "light")).strip().lower())
            item: dict = {"type": _choice({"type": _FIXTURE_WORDS.get(word, word)}, "type", FIXTURES, "light"), "remove": _yes(f, "remove", False)}
            if not auto and ("from" in f or item["remove"]):
                raise RecipeError("\"from\" and \"remove\" change what is placed by rule: put \"auto\" first in the list to have that")
            if "from" in f:
                item["from"] = read.point(f["from"], "from")
            if "at" in f:
                item["at"] = read.point(f["at"], "at")
            elif "from" in f or item["remove"] and "room" not in f:
                raise RecipeError("give \"at\": where it goes" + (", or with \"remove\" which one, by a point near it" if item["remove"] else ""))
            else:
                name = _words(f, "room").upper()
                item["room"] = next((r for r in level.rooms if r.name == name), None)
                if item["room"] is None:
                    raise RecipeError(f"give \"at\", or a \"room\" of this level ({', '.join(r.name for r in level.rooms) or 'it has none'})")
                item["count"] = 0 if item["remove"] else _whole(f, "count", 1, 0, 40)
            out.append(item)
    return auto, out


def _read_porch(b: Building, raw, read: _Read) -> Porch:
    _only(raw, _PORCH, "a porch")
    level = b.level(raw.get("level"))
    roof = _yes(raw, "roof", False)
    steps = _way(raw["steps"], "steps") if raw.get("steps") is not None else None
    height = read.length(raw, "height", min(read.usual("porch_height"), level.top - level.elevation - 100), least=1500, most=20000)
    pitch = _pitch(raw.get("pitch"), _slope(2) if b.imperial else 8.0)
    main = outer_finish(b, "roof")
    finish = _words(raw, "finish", main if main and not _too_flat(main, pitch) else "sheet metal" if main else "")
    if not roof and ("pitch" in raw or "finish" in raw):
        raise RecipeError("\"pitch\" and \"finish\" are of its roof: give \"roof\": true too")
    porch = Porch(_words(raw, "name", "Porch" if roof else "Deck", 30).upper(), read.point(raw.get("corner"), "corner"),
                  read.pair(raw, "size"), level, roof, height, steps, 20.0, pitch, finish)
    under = under_eaves(b, porch)
    if roof and "height" not in raw and under is not None and under >= 2000:
        porch.height = min(height, under)
    return porch


def under_eaves(b: Building, p: Porch) -> float | None:
    """How high the roof of a porch can start and still pass below the eaves it stands under; None if
    there are none on that side."""
    falls, found = porch_falls(b, p), None
    deep = p.size[1] if falls in ("up", "down") else p.size[0]
    for r in b.roofs:
        ends = r.kind == "gable" and r.ridge != ("x" if falls in ("up", "down") else "y") or r.kind == "shed" and r.falls != falls
        if r.level is not p.level or ends:
            continue
        over = r.overhang if r.kind != "flat" else 0.0
        eaves = r.level.top - p.level.elevation - over * math.tan(math.radians(r.pitch))
        fits = eaves - PORCH_ROOF - (deep + b.usual("porch_over") - over) * math.tan(math.radians(p.pitch))
        step = 50.8 if b.imperial else 50.0
        found = min(found if found is not None else 1e9, step * math.floor(fits / step))
    return found


def _read_site(raw, read: _Read) -> dict | None:
    if raw is None:
        return None
    _only(raw, _SITE, "a site")
    out: dict = {"boundary": None, "setbacks": None, "road": None, "driveway": [], "paths": [], "trees": []}
    if "boundary" in raw:
        pts = _tidy_line(read.points(raw["boundary"], "boundary", 3))
        if math.dist(pts[0], pts[-1]) < 1:
            pts.pop()
        if _crosses_itself(pts) or abs(loop_area(pts)) < 1e6:
            raise RecipeError("\"boundary\" must list the plot's corners in order, going round")
        out["boundary"] = pts if loop_area(pts) > 0 else pts[::-1]
    if "setbacks" in raw:
        v = raw["setbacks"]
        sides = {}
        if isinstance(v, dict):
            if set(v) - {"front", "rear", "side"}:
                raise RecipeError("\"setbacks\" is one distance, or {\"front\", \"rear\", \"side\"}")
            sides = {key: read.length(v, key, 0.0, least=0) for key in ("front", "rear", "side")}
        else:
            d = read.length({"setbacks": v}, "setbacks", least=0)
            sides = dict.fromkeys(("front", "rear", "side"), d)
        out["setbacks"] = sides
    if "road" in raw:
        road = _only(raw["road"] if isinstance(raw["road"], dict) else {"name": raw["road"]}, {"name", "side", "width"}, "a road")
        out["road"] = {"name": _words(road, "name", "ROAD").upper(), "side": _way(road.get("side", "down"), "side"),
                       "width": read.length(road, "width", 6000, least=1000, most=100000)}
    for key in ("driveway", "paths"):
        v = raw.get(key)
        if v is not None:
            many = v if isinstance(v, list) and v and isinstance(v[0], list) and v[0] and isinstance(v[0][0], list) else [v]
            out[key] = [read.points(p, key, 3) for p in many]
            if any(_crosses_itself(p) or abs(loop_area(p)) < 1e4 for p in out[key]):
                raise RecipeError(f"\"{key}\" must list the corners of its shape in order, going round (or be a list of such shapes)")
    for k, t in enumerate(_items(raw, "trees", 200)):
        if isinstance(t, dict):
            _only(t, {"at", "size", "name"}, "a tree")
            out["trees"].append((read.point(t.get("at"), "at"), read.length(t, "size", 4000, least=300, most=40000)))
        else:
            out["trees"].append((read.point(t, f"trees[{k}]"), 4000.0))
    return out


def read_section(b: Building, raw: dict, label: str) -> dict:
    """Where a section is cut: the line x = at or y = at, and which way it looks."""
    read = _Read(b.units)
    axis = str(raw.get("axis", "")).strip().lower() or None
    if axis not in (None, "x", "y"):
        raise RecipeError("\"axis\" must be \"x\" (cut along the line x = \"at\", up the plan) or \"y\" (along y = \"at\", across it)")
    if raw.get("at") is None:
        axis, at = _good_cut(b, axis)
    else:
        axis = axis or "x"
        at = read.value(raw["at"], "at")
    x0, y0, x1, y1 = box_of(b)
    lo, hi = (x0, x1) if axis == "x" else (y0, y1)
    if not lo < at < hi:
        raise RecipeError(f"{axis} = {at / b.k:g} misses the building, which lies between {lo / b.k:g} and {hi / b.k:g}")
    looking = _way(raw["looking"], "looking") if "looking" in raw else ("left" if axis == "x" else "up")
    if looking not in (("left", "right") if axis == "x" else ("up", "down")):
        raise RecipeError(f"a cut along {axis} = … looks " + ("left or right" if axis == "x" else "up or down"))
    return {"axis": axis, "at": at, "looking": looking, "label": _words(raw, "label", label, 3).upper() or label, "sheet": None}


def _good_cut(b: Building, axis: str | None) -> tuple[str, float]:
    """Where a section tells the most: across the ridge, through the stairs and openings, and not
    along the inside of a wall."""
    x0, y0, x1, y1 = box_of(b)
    if axis is None:
        ridge = b.roofs[0].ridge if b.roofs else None
        axis = ridge if ridge in ("x", "y") else ("x" if x1 - x0 >= y1 - y0 else "y")
    k = 0 if axis == "x" else 1
    lo, hi = (x0, x1) if k == 0 else (y0, y1)
    best = None
    for n in range(8, 93):
        at = lo + (hi - lo) * n / 100
        score = -abs(n - 50) / 25.0 - (1.5 if abs(n - 50) < 5 else 0)   # the overall size is written in the middle
        for level in b.levels:
            for wall in level.walls:
                for c, d in (_mid(wall, seg) for seg in wall.segments):
                    if abs(c[k] - d[k]) < 1 and abs(c[k] - at) < wall.thickness / 2 + 150:
                        score -= 10
                    elif abs(c[k] - d[k]) < 1 and wall.bearing and abs(c[k] - at) < b.foundation.width * 0.4:
                        score -= 2                               # it would run along the footing
            for o in level.openings:
                if abs(o.along[k]) > 0.9 and abs(o.middle[k] - at) < o.width / 2 - 100:
                    score += 1.0 if o.wall.kind == "exterior" else 0.4
                    if o.wall.kind == "exterior" and abs(o.middle[k] - at) < 350:
                        score -= 0.6                             # its own size and mark are written there
            for s in level.stairs:
                xs = [p[k] for poly, _ in s.treads for p in poly]
                flight = (s.direction in ("left", "right")) == (k == 1)
                if min(xs) + 100 < at < max(xs) - 100:
                    score += 9.5 - abs(at - (min(xs) + max(xs)) / 2) / (max(xs) - min(xs)) if flight else 0.5
        if best is None or score > best[0] + 1e-9:
            best = (score, at)
    step = 50.0 if not b.imperial else 76.2
    return axis, round(best[1] / step) * step


# ── doors: which way they open; marks ────────────────────────────────────────

def _settle_doors(b: Building) -> None:
    """The rooms on either side of each opening, which way a door swings and where it hangs."""
    for level in b.levels:
        for o in level.openings:
            sides = []
            for across, sign in ((0.0, 1), (1.0, -1)):
                x, y = o.at(o.width / 2, across)
                ux, uy = o.along
                sides.append(_region_at(level, (x - uy * 60 * sign, y + ux * 60 * sign)))
            x, y = o.at(o.width / 2, 0.5)
            ux, uy = o.along
            reach = o.wall.thickness / 2 + 60
            outside = [not inside((x - uy * reach * s, y + ux * reach * s), [lp for r in loops_of(level.footprint) for lp in r]) for s in (1, -1)]
            o.out = 1 if outside[0] and not outside[1] else -1 if outside[1] and not outside[0] else 0
            o.rooms = tuple(_room_of(level, region, o.at(o.width / 2, a), o.along, s) for region, a, s in zip(sides, (0.0, 1.0), (1, -1)))
            with _in(f"Level {level.name!r}, {o.kind.replace('_', ' ')} at {_at(o.middle, b.units)}"):
                o.swing = _swing(o, level, sides)
                o.hinge = _hinge(o, level)


def _room_of(level: Level, region: int | None, face, along, sign: int) -> Room | None:
    """The room on one side of an opening: in an open space, the named part it opens from."""
    if region is None:
        return None
    x, y = face[0] - along[1] * 300 * sign, face[1] + along[0] * 300 * sign
    here = [r for r in level.rooms if r.region and inside((x, y), r.region)]
    here = here or [r for r in level.rooms if inside(r.at, level.regions[region])]
    return min(here, key=lambda r: math.dist(r.at, (x, y)), default=None)


def _swing(o: Opening, level: Level, sides: list) -> str:
    wanted = o.swing.strip()
    low = wanted.lower()
    if wanted:
        if low in ("in", "out"):
            if o.out:
                return "left" if (o.out == 1) == (low == "out") else "right"
            low = ""                             # between rooms: the usual side for "in"
        elif low in _WAYS or low in _WAY_NAMES:
            x, y = _WAYS[_WAY_NAMES.get(low, low)]
            off = -o.along[1] * x + o.along[0] * y
            if abs(off) < 0.3:
                raise RecipeError("its \"swing\" is along the wall: a door here opens "
                                  + ("\"left\" or \"right\"" if abs(o.along[1]) > 0.7 else "\"up\" or \"down\""))
            return "left" if off > 0 else "right"
        else:
            for side, room in zip(("left", "right"), o.rooms):
                if room is not None and room.name.lower() == low:
                    return side
            raise RecipeError(f"\"swing\" is \"in\" or \"out\", \"up\", \"down\", \"left\" or \"right\" on the plan, or the room it opens "
                              f"into ({' or '.join(r.name for r in o.rooms if r) or 'none here'}), not {wanted!r}")
    if o.kind == "garage_door" or o.out:
        return "right" if o.out == 1 else "left"                 # into the building
    # Between rooms a door opens into the room, not the passage; out of a cupboard.
    areas = [abs(loop_area(level.regions[r][0])) if r is not None else 0.0 for r in sides]
    passage = [bool(r and PASSAGE.search(r.name)) for r in o.rooms]
    into = 0 if passage[1] and not passage[0] else 1 if passage[0] and not passage[1] else int(areas[1] < areas[0])
    if areas[into] < 2.2e6 and areas[1 - into] > areas[into]:
        into = 1 - into
    return ("left", "right")[into]


def _hinge(o: Opening, level: Level) -> str:
    wanted = o.hinge.strip().lower()
    if wanted in ("start", "end"):
        return wanted
    if wanted:
        x, y = _WAYS[_way(wanted, "hinge")]
        off = o.along[0] * x + o.along[1] * y
        if abs(off) < 0.3:
            raise RecipeError("its \"hinge\" is across the wall: give the jamb it hangs on, "
                              + ("\"up\" or \"down\"" if abs(o.along[1]) > 0.7 else "\"left\" or \"right\""))
        return "end" if off > 0 else "start"
    # It hangs on the side nearer a corner of the room it opens into, to stand against that wall.
    side = 1 if o.swing == "left" else -1
    x, y = o.at(o.width / 2, 0.0 if side == 1 else 1.0)
    x, y = x - o.along[1] * 120 * side, y + o.along[0] * 120 * side
    region = _region_at(level, (x, y))
    edges = [(a, b) for lp in (level.regions[region] if region is not None else []) for a, b in zip(lp, lp[1:] + lp[:1])]

    def room_along(way: int) -> float:
        hits = [_ray((x, y), (o.along[0] * way, o.along[1] * way), a, b) for a, b in edges]
        return min((h for h in hits if h is not None), default=1e9)

    return "end" if room_along(1) < room_along(-1) - 1 else "start"


def _give_marks(b: Building) -> None:
    """D1, D2, W1 …: one mark for each size and kind, so the schedule counts them."""
    used = {o.mark for level in b.levels for o in level.openings if o.mark}
    seen: dict[tuple, str] = {}
    count = {"D": 0, "W": 0}
    for level in b.levels:
        for o in level.openings:
            if o.kind == "opening" or o.mark:
                continue
            key = (o.kind, round(o.width), round(o.height), round(o.sill), o.style, o.panes, o.note, o.wall.kind if o.kind != "window" else "")
            if key not in seen:
                letter = "W" if o.kind == "window" else "D"
                while True:
                    count[letter] += 1
                    if f"{letter}{count[letter]}" not in used:
                        break
                seen[key] = f"{letter}{count[letter]}"
            o.mark = seen[key]


# ── roofs ────────────────────────────────────────────────────────────────────

def _read_roofs(b: Building, raw, read: _Read) -> None:
    specs = raw if isinstance(raw, list) else [raw if raw is not None else {}]
    if isinstance(raw, str):
        specs = [{"type": raw}]
    bare = {level.index: _uncovered(b, level) for level in b.levels if not level.below_ground}
    given: dict[int, tuple[Level, dict, list[Roof]]] = {}
    # Those with an outline first, wherever they come in the list: the others cover what is left.
    for k, spec in sorted(enumerate(specs, start=1), key=lambda item: not (isinstance(item[1], dict) and "outline" in item[1])):
        with _in(f"Roof {k}" if len(specs) > 1 else "Roof"):
            _only(spec, _ROOF, "a roof")
            outline = None
            if "outline" in spec:
                outline = read.points(spec["outline"], "outline", 3)
                outline = outline if loop_area(outline) > 0 else outline[::-1]
                if loop_area(outline) < 1e5 or _crosses_itself(outline):
                    raise RecipeError("\"outline\" must list the corners of what it covers in order, going round")
            try:
                level = b.level(spec["over"]) if "over" in spec else _level_under(b, outline) if outline else b.levels[-1]
            except RecipeError as exc:
                raise RecipeError(f"\"over\" names a level, and {exc}. For a roof over part of a level give its \"outline\"") from None
            if outline:
                outlines = [outline]
                bare[level.index] = [loops[0] for left in bare.get(level.index) or [] for loops in loops_of(without(flat(left), [flat(outline)]))
                                     if abs(loop_area(loops[0])) > 1e6 and _widest(loops[0]) > 400]
            else:
                outlines = bare.get(level.index) or []
                if not outlines:
                    raise RecipeError(f"{level.name} is covered by the level above, or by another roof: there is nothing to put it on")
                bare[level.index] = []
            given[k] = (level, spec, [_one_roof(b, level, outline, spec, read) for outline in outlines])
    b.roofs = [roof for k in sorted(given) for roof in given[k][2]]
    for level in b.levels:
        # Parts of a lower floor with nothing above, such as a garage: the same kind of roof.
        for outline in bare.get(level.index) or []:
            with _in(f"Roof over part of {level.name}"):
                like = given[min(given)][1] if given else {}
                like = {key: v for key, v in like.items() if key not in ("ridge", "falls", "outline", "over", "vaulted", "trusses")}
                b.roofs.append(_one_roof(b, level, outline, like, read))
    for roof in b.roofs:
        with _in(f"Roof over {roof.level.name}"):
            _shape_roof(b, roof)
    _part_roofs(b.roofs)


def _level_under(b: Building, outline: list) -> Level:
    """The level a roof given only by its outline stands on: the highest with its walls under most of it."""
    stories = [level for level in b.levels if not level.below_ground]
    under = {level.index: area_of(shared(flat(outline), level.footprint)) / loop_area(outline) for level in stories}
    return next((level for level in reversed(stories) if under[level.index] > 0.5), max(stories, key=lambda level: (under[level.index], level.index)))


def _part_roofs(roofs: list[Roof]) -> None:
    """Roofs side by side over one level meet where their outlines do: neither hangs over the other."""
    from .build import _boolean

    for r in roofs:
        for other in roofs:
            if other is r or other.level is not r.level:
                continue
            reach = max(r.overhang, other.overhang) + 1
            theirs = united([flat(other.outline), *(flat(strip) for strip in _past_joints(other.outline, r.outline, reach))])
            for loops in loops_of(without(theirs, [flat(r.outline)])):
                r.shape = _boolean("cut", r.shape, [prism(flat(loops[0], loops[1:]), r.level.elevation, r.level.top + 60000)])


def _past_joints(outline: list, beside: list, reach: float) -> list[list]:
    """Where two outlines share an edge, the strip along it on the first one's side, run on past both ends."""
    strips = []
    for a, c in zip(outline, outline[1:] + outline[:1]):
        u = _unit(a, c)
        for p, q in zip(beside, beside[1:] + beside[:1]):
            off = [abs(-(v[0] - a[0]) * u[1] + (v[1] - a[1]) * u[0]) for v in (p, q)]
            s0, s1 = sorted((v[0] - a[0]) * u[0] + (v[1] - a[1]) * u[1] for v in (p, q))
            s0, s1 = max(s0, 0.0), min(s1, math.dist(a, c))
            if max(off) < 5 and s1 - s0 > 100:
                along = [(a[0] + u[0] * s, a[1] + u[1] * s) for s in (s0 - reach, s1 + reach)]
                strips.append(along + [(x - u[1] * reach, y + u[0] * reach) for x, y in reversed(along)])
    return strips


def _uncovered(b: Building, level: Level) -> list[list]:
    """The outlines of the parts of a level with no floor above."""
    above = b.levels[level.index + 1] if level.index + 1 < len(b.levels) else None
    left = without(level.footprint, [above.footprint]) if above else level.footprint
    return [loops[0] for loops in loops_of(left) if abs(loop_area(loops[0])) > 1e6 and _widest(loops[0]) > 400]


def _widest(loop: list) -> float:
    """Roughly how wide a shape is: a strip's width."""
    around = sum(math.dist(a, b) for a, b in zip(loop, loop[1:] + loop[:1]))
    return 2 * abs(loop_area(loop)) / around


def _one_roof(b: Building, level: Level, outline: list, spec: dict, read: _Read) -> Roof:
    kind = _choice(spec, "type", ROOFS, "gable")
    usual = {"gable": 35.0, "hip": 30.0, "shed": 10.0, "flat": 1.0}
    if b.imperial:
        usual = {"gable": _slope(6), "hip": _slope(6), "shed": _slope(2), "flat": _slope(0.25)}
    pitch = _pitch(spec.get("pitch"), usual[kind])
    over = read.length(spec, "overhang", 0.0 if kind == "flat" else read.usual("overhang"), least=0, most=5000)
    ridge = spec.get("ridge")
    if ridge is not None:
        ridge = {"x": "x", "y": "y", "left-right": "x", "up-down": "y"}.get(str(ridge).strip().lower())
        if ridge is None:
            raise RecipeError("\"ridge\" must be \"x\" (it runs across the plan) or \"y\" (up the plan)")
    falls = _way(spec["falls"], "falls") if spec.get("falls") is not None else None
    build = b.constructions.get("roof") or {}
    vaulted = _yes(spec, "vaulted", level.open) and kind != "flat"
    trusses = _yes(spec, "trusses", False)
    if trusses and (vaulted or kind != "gable"):
        raise RecipeError("\"trusses\" hold up a gable roof" + (" over a flat ceiling: leave them out, or the open ceiling" if vaulted else ", not a " + kind + " one"))
    return Roof(kind, level, pitch, over, read.length(spec, "thickness", build.get("thickness") or read.usual("roof"), least=30, most=2000),
                ridge, falls, read.length(spec, "parapet", read.usual("parapet") if kind == "flat" and not over else 0.0, least=0, most=5000),
                vaulted, outline, finish=_words(spec, "finish", outer_finish(b, "roof")), trusses=trusses)


def _pitch(steep, usual: float) -> float:
    """A slope in degrees: given so, or as rise in 12."""
    if steep is None:
        return usual
    if isinstance(steep, str) and re.fullmatch(r"\s*\d+(\.\d+)?\s*(:|/|in)\s*12\s*", steep):
        pitch = _slope(float(re.match(r"\s*(\d+(?:\.\d+)?)", steep).group(1)))
    elif isinstance(steep, (int, float)) and not isinstance(steep, bool):
        pitch = float(steep)
    else:
        raise RecipeError("\"pitch\" must be degrees, such as 35, or rise in 12, such as \"6:12\"")
    if not 0.5 <= pitch <= 70:
        raise RecipeError(f"a \"pitch\" of {pitch:g} degrees can't be built: use 0.5 to 70")
    return pitch


def _too_flat(finish: str, pitch: float) -> float | None:
    """The least slope a roof covering keeps the rain out at, if this is less."""
    least = next((deg for pattern, deg in ((r"THATCH", 45), (r"TILE|SLATE", 15), (r"SHINGLE|SHAKE", 9.4)) if re.search(pattern, finish, re.I)), 0.0)
    return least if pitch < least else None


def _slope(rise: float) -> float:
    return math.degrees(math.atan2(rise, 12))


def _shape_roof(b: Building, r: Roof) -> None:
    """A roof as solids. ``under`` is the space below its underside: walls are run up into it, and the
    roof itself is that space lifted by the roof's thickness, less the space."""
    from .build import _boolean, _translate

    level, plate = r.level, r.level.top
    above = b.levels[level.index + 1] if level.index + 1 < len(b.levels) else None
    high = above and prism(above.footprint, above.elevation - above.slab - 1, above.elevation + 60000)
    if r.kind == "flat":
        edge = offset_line(r.outline, -r.overhang, True) if r.overhang else r.outline
        r.under = prism(flat(edge), plate - 10, plate)
        body = flat(edge)
        if r.parapet:
            walls = united([flat(*w.outline()) for w in level.walls_of("exterior")])
            body = without(flat(r.outline), [walls])
        r.shape = prism(body, plate, plate + r.thickness)
    else:
        steep = math.tan(math.radians(r.pitch))
        turn, outline = _squared(r.outline)
        low = plate - r.overhang * steep - 400
        if r.kind == "shed":
            solid = _shed(r, b, outline, turn, plate, low, steep)
        else:
            solid = _wings(r, b, outline, turn, plate, low, steep)
        r.under = turned(solid, turn)
        lift = r.thickness / math.cos(math.radians(r.pitch))
        r.shape = _boolean("cut", _translate(r.under, (0, 0, lift)), [r.under])
    if high is not None:
        ends = _past_the_wall(r, above.footprint)
        r.shape = _boolean("cut", r.shape, [high] + ([prism(united(ends), plate - 5000, plate + 60000)] if ends else []))
    if not faces_of(r.shape):
        raise RecipeError("nothing is left of it outside the walls of the level above: check its \"outline\" and \"over\"")


def _past_the_wall(r: Roof, above) -> list:
    """Where the eaves at the ends of a roof against a higher wall would run on along the wall's side:
    the roof stops in line with the wall it leans on."""
    out, over = [], r.overhang + 1
    walls = [edge for loops in loops_of(above) for lp in loops for edge in zip(lp, lp[1:] + lp[:1])]
    for a, c in zip(r.outline, r.outline[1:] + r.outline[:1]):
        (ux, uy), length = _unit(a, c), math.dist(a, c)
        for p, q in walls:
            (s0, t0), (s1, t1) = ((-uy * (v[0] - a[0]) + ux * (v[1] - a[1]), ux * (v[0] - a[0]) + uy * (v[1] - a[1])) for v in (p, q))
            lo, hi = max(min(t0, t1), 0.0), min(max(t0, t1), length)
            if max(abs(s0), abs(s1)) > 5 or hi - lo < 50 or t1 > t0:   # the wall's side runs the other way
                continue
            for end, way in ((lo, -1), (hi, 1)):
                if over > 1 and abs(end - (0.0 if way < 0 else length)) < 5:
                    out.append(flat([(a[0] + ux * t + uy * d, a[1] + uy * t - ux * d) for t, d in
                                          ((end, 0.0), (end + way * over, 0.0), (end + way * over, over), (end, over))]))
    return out


def _squared(outline: list) -> tuple[float, list]:
    """An outline turned so that its longest side runs along X, and by how much."""
    a, c = max(zip(outline, outline[1:] + outline[:1]), key=lambda s: math.dist(*s))
    turn = math.degrees(math.atan2(c[1] - a[1], c[0] - a[0])) % 90
    if min(turn, 90 - turn) < 0.05:
        return 0.0, outline
    return turn, [_turn(p, -turn) for p in outline]


def _turn(p, degrees: float) -> tuple[float, float]:
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return p[0] * c - p[1] * s, p[0] * s + p[1] * c


def _rectangles(outline: list) -> list[tuple] | None:
    """The largest rectangles (x0, y0, x1, y1) inside a shape with square corners; None if it has others."""
    for a, c in zip(outline, outline[1:] + outline[:1]):
        if min(abs(a[0] - c[0]), abs(a[1] - c[1])) > 2.0:
            return None
    xs, ys = _steps(p[0] for p in outline), _steps(p[1] for p in outline)
    full = [[inside(((x0 + x1) / 2, (y0 + y1) / 2), [outline]) for y0, y1 in zip(ys, ys[1:])] for x0, x1 in zip(xs, xs[1:])]
    found = []
    for i0 in range(len(xs) - 1):
        for j0 in range(len(ys) - 1):
            reach = len(ys) - 1
            for i1 in range(i0, len(xs) - 1):
                j1 = j0
                while j1 < reach and full[i1][j1]:
                    j1 += 1
                reach = j1
                if reach == j0:
                    break
                found.append((i0, j0, i1 + 1, reach))
    best = [r for r in found if not any(r != o and o[0] <= r[0] and o[1] <= r[1] and o[2] >= r[2] and o[3] >= r[3] for o in found)]
    return [(xs[a], ys[c], xs[d], ys[e]) for a, c, d, e in best]


def _steps(values) -> list[float]:
    out: list[float] = []
    for v in sorted(values):
        if not out or v - out[-1] > 2.0:
            out.append(v)
    return out


def _wings(r: Roof, b: Building, outline: list, turn: float, plate: float, low: float, steep: float):
    """A gable or hip roof: one over each wing, run together."""
    rects = _rectangles(outline)
    over = r.overhang
    if rects is None:
        if r.kind == "hip" and _convex(outline):
            return _tent(outline, over, plate, low, steep)
        raise RecipeError(f"a {r.kind} roof needs an outline with square corners: give the roof in parts, each with its own "
                          "\"outline\" [[x, y], …], or use \"flat\"")
    solids = []
    if r.kind == "hip":
        from .build import _boolean
        for x0, y0, x1, y1 in rects:
            # Against a higher wall there is no slope: the ridge runs on into the wall.
            blocked = _blocked(b, r, (x0, y0, x1, y1), turn)
            box = (x0 - over, y0 - over, x1 + over, y1 + over)
            far = x1 - x0 + y1 - y0
            long = (box[0] - far * ("left" in blocked), box[1], box[2] + far * ("right" in blocked), box[3])
            deep = (box[0], box[1] - far * ("down" in blocked), box[2], box[3] + far * ("up" in blocked))
            solids.append(_boolean("intersect", _lopsided(deep, box, "x", plate - over * steep, low, steep, blocked & {"up", "down"}),
                                   [_lopsided(long, box, "y", plate - over * steep, low, steep, blocked & {"left", "right"})]))
            r.wings.append(((x0, y0, x1, y1), "x" if x1 - x0 >= y1 - y0 else "y"))
        r.ridge = r.ridge or max(r.wings, key=lambda w: min(w[0][2] - w[0][0], w[0][3] - w[0][1]))[1]
        return united(solids)

    def span(rect) -> tuple:
        w, d = rect[2] - rect[0], rect[3] - rect[1]
        return (min(w, d), max(w, d))

    ridge = r.ridge
    if ridge and turn:
        ridge = ridge if turn < 45 else {"x": "y", "y": "x"}[ridge]
    main = max(rects, key=lambda q: (span(q)[0] if ridge is None else (q[3] - q[1] if ridge == "x" else q[2] - q[0]), span(q)[1]))
    if ridge is None:
        ridge = "x" if main[2] - main[0] >= main[3] - main[1] else "y"
        free = _free_side(b, r, main, turn)
        ridge = free or ridge
    r.ridge = r.ridge or ridge
    wings, covered = [(main, ridge, (True, True))], [main]
    rest = [q for q in rects if q != main]
    middle = ((main[0] + main[2]) / 2, (main[1] + main[3]) / 2)
    while rest:
        left = {q: loops_of(without(flat(_corners(q)), [flat(_corners(c)) for c in covered])) for q in rest}
        q = max(rest, key=lambda q: sum(abs(loop_area(lp[0])) for lp in left[q]))
        if sum(abs(loop_area(lp[0])) for lp in left[q]) < 1e5:
            break
        rest.remove(q)
        xs, ys = [p[0] for lp in left[q] for p in lp[0]], [p[1] for lp in left[q] for p in lp[0]]
        # It runs out from the main roof, and its ridge runs back into it as far as the ridge there.
        runs = "y" if min(ys) >= main[3] - 2 or max(ys) <= main[1] + 2 else "x"
        k = 0 if runs == "x" else 1
        lo, hi = list(q), [True, True]
        stop = middle[k] if runs != ridge else None
        first, last = (min(xs), max(xs)) if k == 0 else (min(ys), max(ys))
        if first >= main[k + 2] - 2:
            lo[k], hi[0] = (stop if stop is not None else main[k + 2] - 1), False
        elif last <= main[k] + 2:
            lo[k + 2], hi[1] = (stop if stop is not None else main[k] + 1), False
        wings.append((tuple(lo), runs, tuple(hi)))
        covered.append(q)
    for (x0, y0, x1, y1), runs, free_ends in wings:
        e0, e1 = (over if free else 0.0 for free in free_ends)
        box = (x0 - e0, y0 - over, x1 + e1, y1 + over) if runs == "x" else (x0 - over, y0 - e0, x1 + over, y1 + e1)
        solids.append(_gable(box, runs, plate - over * steep, low, steep))
        r.wings.append(((x0, y0, x1, y1), runs))
    return united(solids)


def _blocked(b: Building, r: Roof, rect, turn: float) -> set[str]:
    """The sides of a rectangle that stand against the walls of the level above."""
    above = b.levels[r.level.index + 1] if r.level.index + 1 < len(b.levels) else None
    if above is None:
        return set()
    walls = [lp for loops in loops_of(above.footprint) for lp in loops]
    x0, y0, x1, y1 = rect
    spots = {"left": [(x0 - 50, y0 + (y1 - y0) * t) for t in (.1, .5, .9)], "right": [(x1 + 50, y0 + (y1 - y0) * t) for t in (.1, .5, .9)],
             "down": [(x0 + (x1 - x0) * t, y0 - 50) for t in (.1, .5, .9)], "up": [(x0 + (x1 - x0) * t, y1 + 50) for t in (.1, .5, .9)]}
    return {side for side, points in spots.items() if all(inside(_turn(p, turn), walls) for p in points)}


def _free_side(b: Building, r: Roof, rect, turn: float) -> str | None:
    """Beside a higher wall, the ridge runs straight out from it."""
    blocked = _blocked(b, r, rect, turn)
    across, up = blocked & {"left", "right"}, blocked & {"up", "down"}
    return None if bool(across) == bool(up) else "x" if across else "y"


def _lopsided(wide, box, runs: str, eaves: float, low: float, steep: float, blocked: set):
    """The space under a pair of slopes, or under one running up to a wall, over a box."""
    x0, y0, x1, y1 = box
    if not blocked:
        return _gable(box, runs, eaves, low, steep)
    a, c = (wide[1], wide[3]) if runs == "x" else (wide[0], wide[2])
    top = eaves + (c - a) / 2 * steep
    lo, hi = (y0, y1) if runs == "x" else (x0, x1)

    def height(v: float) -> float:
        return min(eaves + (v - a) * steep, eaves + (c - v) * steep, top)

    stops = sorted({lo, hi, *([(a + c) / 2] if lo < (a + c) / 2 < hi else [])})
    profile = [(lo, low), (hi, low)] + [(v, height(v)) for v in reversed(stops)]
    if runs == "x":
        return _swept([(x0, y, z) for y, z in profile], (x1 - x0, 0, 0))
    return _swept([(x, y0, z) for x, z in profile], (0, y1 - y0, 0))


def _corners(q) -> list:
    return [(q[0], q[1]), (q[2], q[1]), (q[2], q[3]), (q[0], q[3])]


def _gable(box, runs: str, eaves: float, low: float, steep: float):
    """The space under two slopes meeting over the middle of a box."""
    x0, y0, x1, y1 = box
    half = (y1 - y0 if runs == "x" else x1 - x0) / 2
    top = eaves + half * steep
    a, c = (y0, y1) if runs == "x" else (x0, x1)
    end, length = (x0, x1 - x0) if runs == "x" else (y0, y1 - y0)
    profile = [(a, low), (c, low), (c, eaves), ((a + c) / 2, top), (a, eaves)]
    if runs == "x":
        return _swept([(end, y, z) for y, z in profile], (length, 0, 0))
    return _swept([(x, end, z) for x, z in profile], (0, length, 0))


def _shed(r: Roof, b: Building, outline: list, turn: float, plate: float, low: float, steep: float):
    """One slope, falling to one side: away from a higher wall beside it, else down the page."""
    from .build import _boolean

    falls = r.falls
    if falls is None:
        falls = _away_from_wall(b, r) or "down"
        r.falls = falls
    if turn:
        order = ["right", "up", "left", "down"]
        falls = falls if turn < 45 else order[order.index(falls) - 1]
    edge = offset_line(outline, -r.overhang, True) if r.overhang else outline
    xs, ys = [p[0] for p in edge], [p[1] for p in edge]
    x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
    w, d = x1 - x0, y1 - y0
    near = plate - r.overhang * steep
    if falls in ("left", "right"):
        h0, h1 = (near, near + w * steep) if falls == "left" else (near + w * steep, near)
        wedge = _swept([(x0, y0, low), (x1, y0, low), (x1, y0, h1), (x0, y0, h0)], (0, d, 0))
    else:
        h0, h1 = (near, near + d * steep) if falls == "down" else (near + d * steep, near)
        wedge = _swept([(x0, y0, low), (x0, y1, low), (x0, y1, h1), (x0, y0, h0)], (w, 0, 0))
    r.ridge = r.ridge or ("y" if falls in ("left", "right") else "x")
    return wedge if len(edge) == 4 and abs(abs(loop_area(edge)) - w * d) < 1e3 else _boolean("intersect", wedge, [prism(flat(edge), low, near + (w + d) * steep + 10)])


def _away_from_wall(b: Building, r: Roof) -> str | None:
    above = b.levels[r.level.index + 1] if r.level.index + 1 < len(b.levels) else None
    if above is None:
        return None
    walls = [lp for loops in loops_of(above.footprint) for lp in loops]
    touch = dict.fromkeys(_WAYS, 0.0)
    for a, c in zip(r.outline, r.outline[1:] + r.outline[:1]):
        ux, uy = _unit(a, c)
        mx, my = (a[0] + c[0]) / 2, (a[1] + c[1]) / 2
        if inside((mx + uy * 50, my - ux * 50), walls):          # the wall is on the outside of this side
            way = max(_WAYS, key=lambda w: -uy * _WAYS[w][0] + ux * _WAYS[w][1])
            touch[way] += math.dist(a, c)
    return max(touch, key=touch.get) if max(touch.values()) > 0 else None


def _tent(outline: list, over: float, plate: float, low: float, steep: float):
    """A hip roof over any convex outline: a slope rising from each side."""
    from .build import _boolean

    edge = offset_line(outline, -over, True) if over else outline
    x0, y0, x1, y1 = _bounds2(edge)
    far = x1 - x0 + y1 - y0
    solid = prism(flat(edge), low, plate + far * steep + 1000)
    for a, c in zip(outline, outline[1:] + outline[:1]):
        ux, uy = _unit(a, c)

        def at(inwards: float, z: float) -> tuple[float, float, float]:
            return a[0] - ux * far - uy * inwards, a[1] - uy * far + ux * inwards, z

        out = over * 3 + 1000
        under = _swept([at(-out, low - out * steep - 1000), at(far, low - out * steep - 1000), at(far, plate + far * steep), at(-out, plate - out * steep)],
                       (ux * 3 * far, uy * 3 * far, 0))
        solid = _boolean("intersect", solid, [under])
    return solid


# ── the solids ───────────────────────────────────────────────────────────────

# what each part is → its colour in a 3D view
PARTS = {"Walls": "#e8e2d6", "Interior walls": "#f3efe8", "Floors": "#cbb89a", "Ceilings": "#f0f0ee", "Roof": "#7a5548",
         "Foundation": "#a8a8a4", "Stairs": "#b58e63", "Porch": "#b9a58a", "Frames": "#ffffff", "Glass": "#9cc3d5",
         "Doors": "#8a5a3c"}


def building_parts(b: Building) -> list[tuple[str, str, Any]]:
    """The building as solids: (what it is, its colour, its shape), for a 3D view or a STEP file."""
    if "parts" not in b.made:
        model = solids(b)
        parts = {"Walls": model["walls"], "Interior walls": model["inner"], "Floors": model["floors"], "Ceilings": model["ceilings"],
                 "Roof": [r.shape for r in b.roofs] + model["caps"], "Foundation": model["foundation"], "Stairs": model["stairs"],
                 "Porch": model["porches"]}
        for name in ("Frames", "Glass", "Doors"):
            parts[name] = []
        for level in b.levels:
            for o in level.openings:
                for name, loops, near, far in joinery(o):
                    parts[name].append(_slab_in_wall(o, loops, near, far))
        b.made["parts"] = [(name, PARTS[name], compound(shapes)) for name, shapes in parts.items() if shapes]
    return b.made["parts"]


def building_shape(b: Building):
    """The whole building as one shape, in millimetres: the ground floor at z = 0."""
    return compound([shape for _, _, shape in building_parts(b)])


def solids(b: Building) -> dict[str, list]:
    """The structure, kind by kind. Walls that stand on one another are one piece."""
    if "solids" not in b.made:
        b.made["solids"] = _solids(b)
    return b.made["solids"]


def _solids(b: Building) -> dict[str, list]:
    from .build import _boolean

    ground = b.ground
    outer, inner, caps = [], [], []
    for level in b.levels:
        above = b.levels[level.index + 1] if level.index + 1 < len(b.levels) else None
        body = [prism(level.outer, wall_foot(b, level), level.top)]
        rooms = [prism(level.inner, level.elevation, level.top)] if level.inner is not None else []
        for r in (r for r in b.roofs if r.level is level):
            part = flat(r.outline)
            edge = shared(level.outer, part)
            if r.kind == "flat":
                if r.parapet:
                    ring = without(edge, [above.footprint]) if above else edge
                    body.append(prism(ring, level.top, level.top + r.thickness + r.parapet))
                    caps += [prism(flat(*_coping(lp)), level.top + r.thickness + r.parapet, level.top + r.thickness + r.parapet + 50.8)
                             for lp in loops_of(ring)]
                continue
            tall = level.top + 60000
            body.append(_boolean("intersect", prism(edge, level.top - 1, tall), [r.under]))
            if r.vaulted and level.inner is not None:
                rooms.append(_boolean("intersect", prism(shared(level.inner, part), level.top - 1, tall), [r.under]))
        holes = {"exterior": [], "interior": []}
        for o in level.openings:
            z0, z1 = level.elevation + o.sill, level.elevation + o.head
            holes[o.wall.kind].append(prism(flat([_past(o, s, side) for s, side in ((0, 1), (0, -1), (1, -1), (1, 1))]), z0, z1))
        walls = united(body)
        outer.append(_boolean("cut", walls, holes["exterior"] + holes["interior"]) if level.openings else walls)
        if rooms:
            whole = united(rooms)
            inner.append(_boolean("cut", whole, holes["interior"] + holes["exterior"]) if level.openings else whole)
    floors, ceilings, stairs = [], [], []
    for level in b.levels:
        wells = [flat(_corners((*s.corner, s.corner[0] + s.size[0], s.corner[1] + s.size[1])))
                 for s in (b.levels[level.index - 1].stairs if level.index else [])]
        plate = without(level.footprint, [level.outer] + wells)
        if level.index == 0 and b.foundation.clear:              # the wall of the foundation comes up beside it
            plate = without(plate, _rings(b))
        raised = level.index == 0 and b.foundation.kind in ("crawl", "pier")
        if level.index or raised or b.foundation.kind != "slab":
            floors.append(prism(plate, level.elevation - level.slab, level.elevation))
        clear = level.elevation + level.height
        if level.top - clear > 30:                               # a ceiling hung below the floor above
            ceilings.append(prism(without(level.footprint, [level.outer] + [flat(_corners((*s.corner, s.corner[0] + s.size[0], s.corner[1] + s.size[1]))) for s in level.stairs]), clear, clear + 20))
        for r in b.roofs:
            if r.level is level and r.kind != "flat" and not r.vaulted:
                over = without(shared(flat(r.outline), level.footprint), [level.outer])
                slab = prism(over, level.top, level.top + b.usual("ceiling"))
                ceilings.append(_boolean("intersect", slab, [r.under]))
        stairs += [_stair_solid(s) for s in level.stairs]
    return {"walls": [united(outer)], "inner": inner, "floors": floors, "ceilings": ceilings, "stairs": stairs, "caps": caps,
            "foundation": _foundation_solids(b, ground), "porches": _porch_solids(b, ground)}


def _past(o: Opening, end: int, side: int, thick: float = 0.0) -> tuple[float, float]:
    """A corner of the hole for an opening, a little outside the wall's face so it goes right through
    (or through one ``thick`` in its place, below)."""
    x, y = o.at(o.width * end, 0.0 if side == 1 else 1.0)
    out = 5 + max(thick - o.wall.thickness, 0.0)
    return x - o.along[1] * out * side, y + o.along[0] * out * side


def _coping(loops: list) -> tuple[list, list]:
    """The cap on a parapet, a little wider than the wall."""
    outer = offset_line(loops[0], -40, True)
    return (outer, offset_line(loops[1], 40 if loop_area(loops[1]) > 0 else -40, True)) if len(loops) > 1 else (outer, [])


def _stair_solid(s: Stair):
    """The flights as a slab that slopes along with the steps, and the landings flat."""
    floor, parts = s.level.elevation, []
    waist = 150 * math.hypot(1, s.rise / s.going)                # upright, through the inner corner of a step
    for n, (poly, z) in enumerate(s.treads):
        x0, y0, x1, y1 = _bounds2(poly)
        k = next((k for k, deep in enumerate((x1 - x0, y1 - y0)) if abs(deep - s.going) < 1), None)
        if k is None:                                            # a landing
            parts.append(prism(flat(poly), floor + max(z - waist, 0.0), floor + z))
            continue
        one, two = (s.treads[n - 1][0], poly) if n else (poly, s.treads[1][0])
        ahead = _centre(two)[k] > _centre(one)[k]
        front, back = ((x0, y0)[k], (x1, y1)[k])[:: 1 if ahead else -1]
        low, high = z - s.rise - waist, z - waist
        under = [(back, high), (front, low)]
        if high <= 0:
            under = [(back, 0.0), (front, 0.0)]
        elif low < 0:
            under = [(back, high), (back + (front - back) * high / (high - low), 0.0), (front, 0.0)]
        side = [(front, z), (back, z)] + [p for p in under if p[1] < z - 1e-6]
        start, along = (y0, (0.0, y1 - y0, 0.0)) if k == 0 else (x0, (x1 - x0, 0.0, 0.0))
        parts.append(_swept([(v, start, floor + h) if k == 0 else (start, v, floor + h) for v, h in side], along))
    return united(parts)


def footings(b: Building) -> list[tuple[list, float]]:
    """Footings in plan: (loops, the z of their underside)."""
    f, level = b.foundation, b.levels[0]
    under = b.ground - f.depth if not level.below_ground else level.elevation - level.slab - f.thickness
    if f.kind == "pier":
        out = []
        for x, y in pier_spots(b):
            h = f.width / 2
            out.append(([[(x - h, y - h), (x + h, y - h), (x + h, y + h), (x - h, y + h)]], under))
        return out
    runs = [(w, f.width) for w in level.walls_of("exterior")] + [(w, inner_footing(b)) for w in level.walls_of("interior") if w.bearing]
    strips = []
    for w, width in runs:
        extra = max(width - w.thickness, 0.0) / 2
        left, right = w.shifts
        wide = Wall(w.kind, w.points, w.closed, w.thickness, w.justify, "", False)
        a, c = (offset_line(wide.points, s, w.closed) for s in (left + extra, right - extra))
        if w.closed:
            a, c = (a, c) if abs(loop_area(a)) > abs(loop_area(c)) else (c, a)
            strips.append(flat(a, [c] if min(_widest(c) / 2, 1e9) > extra else []))
        else:
            strips.append(flat(a + c[::-1]))
    return [(loops, under) for loops in loops_of(united(strips))]


def inner_footing(b: Building) -> float:
    """The width of a footing under an inside wall: three quarters of the others', up to the next size one is made."""
    step = 50.8 if b.imperial else 50.0
    return min(math.ceil(b.foundation.width * 0.75 / step - 1e-6) * step, b.foundation.width)


def pier_spots(b: Building) -> list[tuple[float, float]]:
    """Piers under a raised floor: at the corners, flush with the walls, and at most ``spacing`` apart."""
    f, out = b.foundation, []
    for loops in loops_of(b.levels[0].footprint):
        for x0, y0, x1, y1 in (_rectangles(loops[0]) or [_bounds2(loops[0])]):
            xs, ys = (_spread(a + pier_half(b), c - pier_half(b), f.spacing, 12.7 if b.imperial else 10.0) for a, c in ((x0, x1), (y0, y1)))
            out += [(x, y) for x in xs for y in ys if all(math.dist((x, y), p) > f.width * 1.2 for p in out)]
    return out


def pier_half(b: Building) -> float:
    return b.foundation.width * 0.3


def _spread(a: float, c: float, most: float, whole: float = 1.0) -> list[float]:
    """Places from a to c at most ``most`` apart, those between in whole steps: numbers people can set out."""
    n = max(1, math.ceil((c - a) / most - 1e-6))
    return [a + (round((c - a) * k / n / whole) * whole if 0 < k < n else (c - a) * k / n) for k in range(n + 1)]


def _foundation_solids(b: Building, ground: float) -> list:
    f, level = b.foundation, b.levels[0]
    base = level.elevation - level.slab                          # the underside of the ground floor
    out = [prism(flat(loops[0], loops[1:]), z, z + f.thickness) for loops, z in footings(b)]
    under = ground - f.depth + f.thickness
    for pad in (_corners((x - h, y - h, x + h, y + h)) for p in b.porches for x, y in porch_pads(b, p) for h in [b.usual("porch_pad") / 2]):
        out += [prism(flat(pad), under - f.thickness, under), prism(flat([((x + 2 * q) / 3, (y + 2 * r) / 3) for x, y in pad for q, r in [_centre(pad)]]), under, ground)]
    if f.kind == "pier":
        h = pier_half(b)
        out += [prism(flat([(x - h, y - h), (x + h, y - h), (x + h, y + h), (x - h, y + h)]), under, base) for x, y in pier_spots(b)]
    elif f.kind == "slab":                                       # floor and thickened edge in one pour
        floor = level.footprint if f.clear else without(level.footprint, [level.outer])
        out = out[len(footings(b)):] + [united([prism(floor, base, level.elevation), *[prism(flat(loops[0], loops[1:]), ground - f.depth, base) for loops, _ in footings(b)]])]
        if wall_foot(b, level) > level.elevation + 1:
            out.append(_below_doors(b, prism(level.outer, level.elevation, wall_foot(b, level))))
    elif f.kind != "basement":
        rings = _rings(b) + [flat(*w.outline()) for w in level.walls_of("interior") if w.bearing]
        stem = [prism(united(rings), under, base)] if under < base - 1 else []
        if f.clear:
            stem.append(_below_doors(b, prism(united(_rings(b)), base, wall_foot(b, level))))
        if stem:
            out.append(united(stem))
    return out


def _rings(b: Building) -> list:
    """The walls of the foundation under the outside walls, in plan."""
    return [flat(*_foundation_wall(w, b.foundation.wall)) for w in b.levels[0].walls_of("exterior")]


def _below_doors(b: Building, curb):
    """A curb without the parts a door stands in: there it is level with the floor, so that you can walk in."""
    from .build import _boolean

    level = b.levels[0]
    ways = [o for o in level.openings if o.wall.kind == "exterior" and level.elevation + o.sill < wall_foot(b, level)]
    holes = [prism(flat([_past(o, s, side, b.foundation.wall) for s, side in ((0, 1), (0, -1), (1, -1), (1, 1))]), level.elevation + o.sill, level.elevation + 5000) for o in ways]
    return _boolean("cut", curb, holes) if holes else curb


def _foundation_wall(w: Wall, thick: float) -> tuple[list, list]:
    """The wall below ground, its outside face in line with the one above."""
    same = Wall(w.kind, w.points, w.closed, w.thickness if w.justify == "center" else thick, w.justify, "", False)
    return same.outline()


PORCH_ROOF = 150.0                                              # how thick the roof of a porch is


def _porch_solids(b: Building, ground: float) -> list:
    from .build import _boolean

    out = []
    for p in b.porches:
        x0, y0 = p.corner
        x1, y1 = x0 + p.size[0], y0 + p.size[1]
        top = p.level.elevation - p.drop
        area = without(flat(_corners((x0, y0, x1, y1))), [p.level.footprint])
        bottom = ground if p.level is b.ground_floor else top - 200
        if deck_posts(b, p):                                     # boards on joists, on posts
            out.append(prism(area, top - 200, top))
            out += [prism(flat(_corners((x - 50, y - 50, x + 50, y + 50))), ground, top - 200) for x, y in deck_posts(b, p)]
        else:
            out.append(prism(area, min(bottom, top - 50), top))
        for poly, z0, z1 in porch_steps(b, p):
            out.append(prism(flat(poly), z0, z1))
        if not p.roof:
            continue
        for x, y in porch_posts(b, p):
            out.append(prism(flat(_corners((x - 60, y - 60, x + 60, y + 60))), top, p.level.elevation + p.height))
        falls = porch_falls(b, p)
        steep, over, thick = math.tan(math.radians(p.pitch)), b.usual("porch_over"), PORCH_ROOF
        a0, b0, a1, b1 = x0 - over, y0 - over, x1 + over, y1 + over
        eaves = p.level.elevation + p.height
        if falls in ("up", "down"):
            h0, h1 = (0, (b1 - b0) * steep) if falls == "down" else ((b1 - b0) * steep, 0)
            slab = _swept([(a0, b0, eaves + h0), (a0, b1, eaves + h1), (a0, b1, eaves + h1 + thick), (a0, b0, eaves + h0 + thick)], (a1 - a0, 0, 0))
        else:
            h0, h1 = (0, (a1 - a0) * steep) if falls == "left" else ((a1 - a0) * steep, 0)
            slab = _swept([(a0, b0, eaves + h0), (a1, b0, eaves + h1), (a1, b0, eaves + h1 + thick), (a0, b0, eaves + h0 + thick)], (0, b1 - b0, 0))
        above = [level for level in b.levels if level.index >= p.level.index]
        out.append(_boolean("cut", slab, [prism(level.footprint, level.elevation - level.slab - 1, level.top + 20000) for level in above]
                            + [r.shape for r in b.roofs]))
    return out


def deck_posts(b: Building, p: Porch) -> list[tuple[float, float]]:
    """The posts of a timber deck; a porch by any other name on solid foundations is solid itself."""
    climb = porch_climb(b, p)
    if climb < 300 or p.level is b.ground_floor and b.foundation.kind != "pier" and not re.search(r"DECK|BALCONY|VERANDA", p.name):
        return []
    x0, y0 = p.corner
    xs, ys = (_spread(a + 60, a + d - 60, 2400, 10.0) for a, d in ((x0, p.size[0]), (y0, p.size[1])))
    against = [lp for loops in loops_of(p.level.footprint) for lp in loops]
    spots = [(x, y) for x in xs for y in ys]
    return [q for q in spots if not any(_from_segment(q, c, d) < 200 for lp in against for c, d in zip(lp, lp[1:] + lp[:1]))]


def porch_falls(b: Building, p: Porch) -> str:
    """Away from the side that stands against the building."""
    x0, y0 = p.corner
    x1, y1 = x0 + p.size[0], y0 + p.size[1]
    loops = [lp for r in loops_of(p.level.footprint) for lp in r]
    sides = {"down": [(x0 + (x1 - x0) * t, y1 + 60) for t in (.2, .5, .8)], "up": [(x0 + (x1 - x0) * t, y0 - 60) for t in (.2, .5, .8)],
             "left": [(x1 + 60, y0 + (y1 - y0) * t) for t in (.2, .5, .8)], "right": [(x0 - 60, y0 + (y1 - y0) * t) for t in (.2, .5, .8)]}
    return max(sides, key=lambda s: sum(inside(q, loops) for q in sides[s]))


def porch_posts(b: Building, p: Porch) -> list[tuple[float, float]]:
    x0, y0 = p.corner
    x1, y1 = x0 + p.size[0], y0 + p.size[1]
    inset = 90.0
    falls = porch_falls(b, p)
    if falls in ("up", "down"):
        y = y0 + inset if falls == "down" else y1 - inset
        return [(x, y) for x in _spread(x0 + inset, x1 - inset, 3000)]
    x = x0 + inset if falls == "left" else x1 - inset
    return [(x, y) for y in _spread(y0 + inset, y1 - inset, 3000)]


def porch_pads(b: Building, p: Porch) -> list[tuple[float, float]]:
    """Where the posts of a porch's roof need a footing of their own: not on a deck, whose posts have theirs."""
    return porch_posts(b, p) if p.roof and p.level is b.ground_floor and not deck_posts(b, p) else []


def porch_climb(b: Building, p: Porch) -> float:
    """How far a porch on the ground floor is above the ground."""
    return p.level.elevation - p.drop - b.ground


def porch_steps(b: Building, p: Porch) -> list[tuple[list, float, float]]:
    """Steps from the ground to a porch, in the middle of one side: (outline, bottom, top)."""
    top = p.level.elevation - p.drop
    climb = porch_climb(b, p)
    if p.steps is None or p.level is not b.ground_floor or climb < 50:
        return []
    n = max(1, math.ceil(climb / 180 - 1e-6))
    x0, y0 = p.corner
    x1, y1 = x0 + p.size[0], y0 + p.size[1]
    wide = min(1500.0, (x1 - x0 if p.steps in ("up", "down") else y1 - y0))
    out = []
    for k in range(1, n):
        a, c, z = (k - 1) * 280.0, k * 280.0, top - climb * k / n
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        box = {"down": (mx - wide / 2, y0 - c, mx + wide / 2, y0 - a), "up": (mx - wide / 2, y1 + a, mx + wide / 2, y1 + c),
               "left": (x0 - c, my - wide / 2, x0 - a, my + wide / 2), "right": (x1 + a, my - wide / 2, x1 + c, my + wide / 2)}[p.steps]
        out.append((_corners(box), b.ground, z))
    return out


# ── what stands in the openings ──────────────────────────────────────────────

def panes(o: Opening) -> list[tuple[float, float, float, float]]:
    """The glass or the leaves of an opening: (s0, z0, s1, z1) from its lower corner."""
    frame = 55.0 if o.kind == "window" else 45.0
    w, h = o.width, o.height
    if o.kind == "window" and o.style == "hung":
        out = []
        each = (w - frame * (o.panes + 1)) / o.panes
        for k in range(o.panes):
            s = frame + k * (each + frame)
            out += [(s, frame, s + each, h / 2), (s, h / 2, s + each, h - frame)]
        return out
    foot = frame if o.kind == "window" else 0.0
    n = o.panes if o.kind in ("window", "sliding_door") else 2 if o.kind == "double_door" else 1
    gap = frame if o.kind == "window" else 0.0
    each = (w - 2 * frame - gap * (n - 1)) / n
    return [(frame + k * (each + gap), foot, frame + k * (each + gap) + each, h - frame) for k in range(n)]


def joinery(o: Opening) -> list[tuple[str, list, float, float]]:
    """The frame, glass and leaves of an opening: (part, loops of (s, z), and how deep they start
    and end behind the outside face)."""
    if o.kind == "opening":
        return []
    t = o.wall.thickness
    near = min(t * 0.3, 100.0)
    w, h = o.width, o.height
    holes = [[(a, c), (d, c), (d, e), (a, e)] for a, c, d, e in panes(o)]
    out = [("Frames", [[(0, 0), (w, 0), (w, h), (0, h)]] + holes, near, near + min(70.0, t * 0.5))] if o.kind == "window" else [
        ("Frames", [[(0, 0), (45, 0), (45, h - 45), (w - 45, h - 45), (w - 45, 0), (w, 0), (w, h), (0, h)]], near, near + min(70.0, t * 0.5))]
    part = "Glass" if o.kind == "window" or o.style == "glazed" else "Doors"
    out += [(part, [hole], near + 15, near + 35) for hole in holes]
    return out


def _slab_in_wall(o: Opening, loops: list, near: float, far: float):
    """A flat piece standing in an opening, between two depths behind the outside face."""
    from .build import _boolean

    z = o.level.elevation + o.sill
    across = (lambda d: d / o.wall.thickness) if o.out != -1 else (lambda d: 1 - d / o.wall.thickness)
    x0, y0 = o.at(0, across(near))
    x1, y1 = o.at(0, across(far))
    pieces = [_swept([(*o.at(s, across(near)), z + h) for s, h in loop], (x1 - x0, y1 - y0, 0)) for loop in loops]
    return _boolean("cut", pieces[0], pieces[1:]) if len(pieces) > 1 else pieces[0]


# ── what a plan checker would ask about ──────────────────────────────────────

def _checks(b: Building) -> list[str]:
    out: list[str] = []
    u = b.units

    def say(level: Level, text: str) -> None:
        out.append(f"{level.name}: {text}")

    for level in b.levels:
        for room in level.rooms:
            mine = [o for o in level.openings if room in o.rooms]
            stairs = [s for s in level.stairs + (b.levels[level.index - 1].stairs if level.index else [])
                      if room.region and inside(_middle(s), room.region)]
            if not room.shared and not any(o.kind != "window" for o in mine) and not stairs:
                say(level, f"{room.name} has no door.")
            if BEDROOM.search(room.name) and not re.search(r"BATH|WARDROBE|CLOSET", room.name) and not level.below_ground:
                least, area, sill = (508, 0.53e6, 1118) if b.imperial else (450, 0.33e6, 1100)
                windows = [o for o in mine if o.out and o.kind in ("window", "sliding_door", "door", "double_door")]
                if not any(o.width >= least and o.height >= 600 and o.width * o.height >= area and o.sill <= sill for o in windows):
                    say(level, f"{room.name} has no window big and low enough to escape through ("
                        + ("5.7 sq ft, 20 in wide, sill at most 44 in" if b.imperial else "0.33 m², 450 mm wide, sill at most 1100 mm") + ").")
            if PASSAGE.search(room.name) and room.size and min(room.size) < (914 if b.imperial else 900) - 1:
                say(level, f"{room.name} is only {show(min(room.size), u)} wide.")
        for k, region in enumerate(level.regions):
            area = abs(loop_area(region[0]))
            if level.rooms and area > 0.5e6 and not any(inside(r.at, region) for r in level.rooms):
                say(level, f"the room round {_at(_deep(region), u)} ({area_text(area, b)}) has no name.")
        for o in level.openings:
            what = f"{o.kind.replace('_', ' ')} {o.mark or 'at ' + _at(o.middle, u)}"
            if o.kind == "door" and o.width < (700 if o.wall.kind == "interior" else 800) - 1:
                say(level, f"{what} is only {show(o.width, u)} wide.")
            if o.kind == "window" and o.wall.kind == "exterior" and not o.out:
                say(level, f"{what} at {_at(o.middle, u)} looks into the building, not outside.")
            near, far = o.at(0), o.at(o.width)
            for other in level.walls:
                for k, seg in enumerate(other.segments):
                    if other is o.wall and k == o.segment:
                        continue
                    c, d = _mid(other, seg)
                    hit = _between(near, far, c, d)
                    if hit is not None and 1 < hit * o.width < o.width - 1 or min(_from_segment(p, c, d) for p in (near, far)) < other.thickness / 2 - 5:
                        say(level, f"{what} at {_at(o.middle, u)} runs into the wall that meets it there.")
                        break
                else:
                    continue
                break
        for s in level.stairs:
            slope = math.degrees(math.atan2(s.rise, s.going))
            most, least = (197, 254) if b.imperial else (220, 220)
            if s.rise > most + 0.6 or s.going < least - 0.6 or slope > 42.5:
                need = math.ceil((s.risers - 1) * max(least, b.usual("going")))
                say(level, f"the stair is too steep: {s.risers} risers of {show(s.rise, u)} and treads {show(s.going, u)} deep "
                    f"({slope:.0f}°); allow a run of {show(need, u)} or more.")
            if s.width < 700:
                say(level, f"the stair is only {show(s.width, u)} wide.")
            x0, y0 = s.corner
            spot = flat(_corners((x0, y0, x0 + s.size[0], y0 + s.size[1])))
            above = b.levels[level.index + 1]
            if area_of(without(spot, [above.footprint])) > 1e4:
                say(level, f"the stair comes up outside {above.name}'s walls.")
            for lv, walls in ((level, level.inner), (above, above.inner)):
                if walls is not None and area_of(shared(spot, walls)) > 3e4:
                    say(lv, f"a wall stands in the stair at {_at(s.corner, u)}.")
        out += _low_ceilings(b, level) + _stair_doors(b, level) + _furniture_checks(b, level)
    out += _roof_checks(b) + _porch_checks(b)
    if not any(level.stairs for level in b.levels[:-1]) and len(b.levels) > 1:
        out.append("There is no stair between the levels.")
    out += _support(b)
    for o in b.ground_floor.openings:
        if o.out and o.kind in ("door", "double_door", "sliding_door") and b.foundation.above_ground > 225:
            x, y = o.at(o.width / 2, 0.0 if o.out == 1 else 1.0)
            x, y = x - o.along[1] * 200 * o.out, y + o.along[0] * 200 * o.out
            if not any(p.corner[0] <= x <= p.corner[0] + p.size[0] and p.corner[1] <= y <= p.corner[1] + p.size[1] for p in b.porches):
                say(b.ground_floor, f"door {o.mark} is {show(b.foundation.above_ground, u)} above the ground outside: give it a porch with steps.")
    if not any(o.out and o.kind in DOORS for o in b.ground_floor.openings):
        out.append(f"{b.ground_floor.name}: there is no door to the outside.")
    return out


def _low_ceilings(b: Building, level: Level) -> list[str]:
    """Rooms people can't stand up in; stores are let off."""
    out, least = [], b.usual("headroom")
    for room in level.rooms:
        if not room.region or re.search(r"STOR|CLOSET|CUPBOARD|LINEN|PANTRY|CRAWL|VOID|EAVES", room.name):
            continue
        x0, y0, x1, y1 = _bounds2(room.region[0])
        spots = [(x0 + (x1 - x0) * (i + .5) / 12, y0 + (y1 - y0) * (j + .5) / 12) for i in range(12) for j in range(12)]
        high = [headroom(b, level, p) for p in spots if inside(p, room.region)] or [level.height]
        if max(high) < least - 1:
            out.append(f"{level.name}: {room.name} is at most {show(max(high), b.units)} high: a room needs {show(least, b.units)}.")
        elif sum(h >= least - 1 for h in high) < len(high) / 2:
            out.append(f"{level.name}: less than half of {room.name} is {show(least, b.units)} high or more under the roof.")
    return out


def _roof_checks(b: Building) -> list[str]:
    """Roofs that lie over one another, stand on nothing, or are too flat for what covers them; openings above a ceiling."""
    out, u = [], b.units
    most = 0.5e6                                                 # mm²; less is how a join was drawn
    for k, r in enumerate(b.roofs):
        past = [loops for loops in loops_of(without(flat(r.outline), [r.level.footprint])) if abs(loop_area(loops[0])) > most]
        if past:
            area = area_text(sum(abs(loop_area(lp[0])) for lp in past), b)
            where = _at(_deep(past[0]), u)
            if max(_widest(lp[0]) for lp in past) < 1000:
                out.append(f"The {r.kind} roof's \"outline\" reaches {area} past the walls of {r.level.name}, round {where}: outline the walls, its \"overhang\" is added to that.")
            else:
                out.append(f"{area} of the {r.kind} roof at the height of {r.level.name} has no wall of {r.level.name} under it, round {where}: it floats. Give it \"over\" "
                           "the level it stands on, and an \"outline\" inside that level's walls; over a porch, give the porch \"roof\": true.")
        for other in b.roofs[:k]:
            both = shared(flat(r.outline), flat(other.outline)) if other.level is r.level else None
            if both is not None and area_of(both) > most:
                out.append(f"Two roofs, {other.kind} and {r.kind}, cover the same {area_text(area_of(both), b)} of {r.level.name}, round "
                           f"{_at(_deep(loops_of(both)[0]), u)}: give each an \"outline\" of its own part.")
        if least := _too_flat(r.finish, r.pitch):
            out.append(f"The roof over {r.level.name} is {r.pitch:.3g}°, too flat for {r.finish.lower()}, which needs {least:g}° or more: make it steeper, or give "
                       "it another \"finish\", such as sheet metal.")
    for level in b.levels:
        if level.open and not any(r.level is level and r.vaulted for r in b.roofs):
            out.append(f"{level.name}: its ceiling can't be \"open\": it has no sloping roof over it.")
        for o in level.openings:
            if o.head > level.top - level.elevation + 1 and not any(r.level is level and r.vaulted for r in b.roofs):
                out.append(f"{level.name}: {_named(o)} at {_at(o.middle, u)} goes up past the flat ceiling at {show(level.height, u)}: give the level \"ceiling\": \"open\" for rooms "
                           "that go up to the roof, or lower it.")
    return out


def _porch_checks(b: Building) -> list[str]:
    out, u = [], b.units
    for p in b.porches:
        x0, y0 = p.corner
        x1, y1 = x0 + p.size[0], y0 + p.size[1]
        if p.steps and p.level is b.ground_floor:
            if porch_climb(b, p) < 50:
                out.append(f"{p.name} is level with the ground outside, so it needs no \"steps\".")
            elif _WAYS[p.steps] == tuple(-v for v in _WAYS[porch_falls(b, p)]):
                out.append(f"{p.name}: its \"steps\" go {p.steps}, into the building: they go down {porch_falls(b, p)} from it.")
        if not p.roof:
            continue
        if least := _too_flat(p.finish, p.pitch):
            out.append(f"The roof of {p.name} is {p.pitch:.3g}°, too flat for {p.finish.lower()}, which needs {least:g}° or more.")
        deep = p.size[1] if porch_falls(b, p) in ("up", "down") else p.size[0]
        top = p.level.elevation + p.height + (deep + b.usual("porch_over")) * math.tan(math.radians(p.pitch)) + PORCH_ROOF
        under = under_eaves(b, p)
        if under is not None and p.height > under + 1 and under >= 2000:
            out.append(f"The roof of {p.name} runs into the eaves above it: with a \"height\" of {show(under, u)} or less it passes below them.")
        for level in b.levels[p.level.index:]:
            for o in level.openings:
                x, y = o.middle
                if o.kind == "window" and o.out and level.elevation + o.sill < top - 1 < level.elevation + o.head + 5000 and x0 - 400 < x < x1 + 400 and y0 - 400 < y < y1 + 400 \
                        and level.elevation + o.head > top - deep * math.tan(math.radians(p.pitch)) and level is not p.level:
                    out.append(f"{level.name}: the roof of {p.name} runs up in front of {_named(o)} at {_at(o.middle, u)}: make its \"pitch\" or \"height\" less.")
    return out


def _named(o: Opening) -> str:
    return f"{o.kind.replace('_', ' ')} {o.mark}" if o.mark else "the opening"


def doorways(level: Level) -> list[tuple[Opening, list]]:
    """The floor on either side of each door that has to be free to walk through it."""
    out = []
    for o in level.openings:
        for side, across in ((1, 0.0), (-1, 1.0)) if o.kind != "window" else ():
            a, c = o.at(o.width * .1, across), o.at(o.width * .9, across)
            n = (-o.along[1] * 400 * side, o.along[0] * 400 * side)
            out.append((o, [a, c, (c[0] + n[0], c[1] + n[1]), (a[0] + n[0], a[1] + n[1])]))
    return out


def _stair_doors(b: Building, level: Level) -> list[str]:
    """Doors that open on to a stair, or have one standing across them. You can pass under its high end."""
    shapes = [(s, poly) for s in level.stairs for poly, z in s.treads if z < 1500]
    shapes += [(s, _corners((*s.corner, s.corner[0] + s.size[0], s.corner[1] + s.size[1]))) for s in (b.levels[level.index - 1].stairs if level.index else [])]
    out, told = [], set()
    for zones, what in ((door_sweeps(level), "opens on to the stair"), (doorways(level), "has the stair across it")):
        for o, zone in zones:
            for s, poly in shapes:
                # One at the foot or the head, in line with the flight, is how you reach it.
                straight = any(math.dist(o.middle, p) < o.width / 2 + 500 and abs((p[0] - q[0]) * o.along[0] + (p[1] - q[1]) * o.along[1]) < 0.3 * math.dist(p, q)
                               for p, q in ((s.path[0], s.path[1]), (s.path[-1], s.path[-2])))
                if id(o) not in told and _overlapping(zone, poly) and not (straight and what.startswith("has")):
                    told.add(id(o))
                    out.append(f"{level.name}: {_named(o)} at {_at(o.middle, b.units)} {what}: move one of them.")
    return out


def door_sweeps(level: Level) -> list[tuple[Opening, list]]:
    """The floor each door needs to open, as a convex shape."""
    sweeps = []
    for o in level.openings:
        if o.kind in ("door", "double_door"):
            side = 1 if o.swing == "left" else -1
            reach = o.width if o.kind == "door" else o.width / 2
            a, c = o.at(0, 0.0 if side == 1 else 1.0), o.at(o.width, 0.0 if side == 1 else 1.0)
            n = (-o.along[1] * reach * side, o.along[0] * reach * side)
            hinge, tip = (a, c) if o.hinge == "start" else (c, a)
            if o.kind == "double_door":
                sweeps.append((o, [a, c, (c[0] + n[0] * .8, c[1] + n[1] * .8), (a[0] + n[0] * .8, a[1] + n[1] * .8)]))
            else:
                # The quarter circle the leaf sweeps, as a few straight sides.
                u = ((tip[0] - hinge[0]), (tip[1] - hinge[1]))
                sweeps.append((o, [hinge] + [(hinge[0] + u[0] * math.cos(t) + n[0] * math.sin(t), hinge[1] + u[1] * math.cos(t) + n[1] * math.sin(t))
                                             for t in (0, .39, .79, 1.18, 1.57)]))
    return sweeps


def _furniture_checks(b: Building, level: Level) -> list[str]:
    out: list[str] = []
    placed: list[dict] = []
    sweeps, ways = door_sweeps(level), doorways(level)
    wells = [_corners((*s.corner, s.corner[0] + s.size[0], s.corner[1] + s.size[1])) for s in (b.levels[level.index - 1].stairs if level.index else [])]
    wells += [poly for s in level.stairs for poly, z in s.treads if z < 1000]
    for f in level.furniture:
        name = (f["symbol"] or f["name"]).replace("_", " ").lower()
        middle = _centre(f["box"])
        region = _region_at(level, middle)
        if f["symbol"] in ("tree", "shrub") or region is None and f["symbol"] == "car":
            continue
        if region is None:
            out.append(f"{level.name}: the {name} at {_at(middle, b.units)} isn't inside a room.")
            continue
        inset = [tuple(m + (p - m) * 0.9 for p, m in zip(q, middle)) for q in f["box"]]
        hit = set()
        if not all(inside(q, level.regions[region]) for q in inset):
            out.append(f"{level.name}: the {name} at {_at(middle, b.units)} runs into a wall.")
        for o, sweep in sweeps:
            if _overlapping(inset, sweep):
                hit.add(id(o))
                out.append(f"{level.name}: {_named(o)} at {_at(o.middle, b.units)} opens into the {name} at {_at(middle, b.units)}.")
        for o, way in ways:
            if id(o) not in hit and _overlapping(inset, way) and not (f["symbol"] in ("chair", "car") and (f["symbol"] == "chair" or o.kind == "garage_door")):
                hit.add(id(o))
                out.append(f"{level.name}: the {name} at {_at(middle, b.units)} stands across {_named(o)} at {_at(o.middle, b.units)}.")
        if any(_overlapping(inset, well) for well in wells):
            out.append(f"{level.name}: the {name} at {_at(middle, b.units)} stands in the stair.")
        for other in placed:
            if _overlapping([tuple(m + (p - m) * 0.8 for p, m in zip(q, middle)) for q in f["box"]], other["box"]):
                out.append(f"{level.name}: the {name} at {_at(middle, b.units)} stands on the {other['symbol'].replace('_', ' ')}.")
        if f["symbol"] and f["symbol"] != "chair":
            placed.append(f)
    return out


def _support(b: Building) -> list[str]:
    """Upper walls with nothing under them."""
    out = []
    for level, above in zip(b.levels, b.levels[1:]):
        over = [loops for loops in loops_of(without(above.footprint, [level.footprint])) if abs(loop_area(loops[0])) > 1e5]
        if over:
            out.append(f"{above.name}: {area_text(sum(abs(loop_area(lp[0])) for lp in over), b)} of it stands out past {level.name}, round "
                       f"{_at(_deep(over[0]), b.units)}, with nothing beneath.")
        below = [_mid(w, seg) + (w.thickness,) for w in level.walls for seg in w.segments]
        for wall in above.walls_of("exterior"):
            for seg in wall.segments:
                c, d = _mid(wall, seg)
                spots = [(c[0] + (d[0] - c[0]) * t, c[1] + (d[1] - c[1]) * t) for t in (.1, .3, .5, .7, .9)]
                bare = [p for p in spots if inside(p, [lp for r in loops_of(level.footprint) for lp in r])
                        and min(_from_segment(p, x, y) - t / 2 for x, y, t in below) > 200]
                if len(bare) >= 3:
                    out.append(f"{above.name}: the outside wall from {_at(c, b.units)} to {_at(d, b.units)} stands over a room of {level.name}, "
                               "not on a wall: it needs a beam.")
    return out


# ── flat shapes ──────────────────────────────────────────────────────────────
# Outlines are lists of (x, y); joining, cutting and measuring them is left to OpenCascade, as faces at z = 0.

def flat(loop: list, holes=()):
    """A face from an outline and the outlines of its holes."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
    from OCP.gp import gp_Dir, gp_Pln, gp_Pnt

    if holes and isinstance(holes[0], tuple):                    # one hole, as Wall.outline gives it
        holes = [holes]

    def wire(points: list):
        points = _tidy_line(points)
        if len(points) < 3:
            raise RecipeError("an outline has no area")
        mk = BRepBuilderAPI_MakePolygon()
        for p in points:
            mk.Add(gp_Pnt(float(p[0]), float(p[1]), 0.0))
        mk.Close()
        if not mk.IsDone():
            raise RecipeError("an outline has no area")
        return mk.Wire()

    mk = BRepBuilderAPI_MakeFace(gp_Pln(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), wire(loop if loop_area(loop) > 0 else loop[::-1]), True)
    for hole in holes or ():
        if hole:
            mk.Add(wire(hole if loop_area(hole) < 0 else hole[::-1]))
    return mk.Face()


def united(shapes: list):
    from .build import _boolean
    return _boolean("add", shapes[0], shapes[1:]) if len(shapes) > 1 else shapes[0]


def without(shape, others: list):
    from .build import _boolean
    return _boolean("cut", shape, others) if others else shape


def shared(a, b):
    from .build import _boolean
    return _boolean("intersect", a, [b])


def loops_of(shape) -> list[list]:
    """Each flat face as its loops of (x, y): the outer one counter-clockwise, then its holes."""
    return [[[(p[0], p[1]) for p in loop] for loop in loops] for loops, _ in faces_of(shape)]


def faces_of(shape) -> list[tuple[list, tuple]]:
    """The flat faces of a shape: their loops of (x, y, z), the outer one first, and the way they face."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepTools import BRepTools, BRepTools_WireExplorer
    from OCP.TopAbs import TopAbs_FACE, TopAbs_WIRE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    out = []
    ex = TopExp_Explorer(shape, TopAbs_FACE)
    while ex.More():
        face = TopoDS.Face_s(ex.Current())
        outer = BRepTools.OuterWire_s(face)
        loops = []
        wires = TopExp_Explorer(face, TopAbs_WIRE)
        while wires.More():
            wire = TopoDS.Wire_s(wires.Current())
            points = []
            walk = BRepTools_WireExplorer(wire, face)
            while walk.More():
                p = BRep_Tool.Pnt_s(walk.CurrentVertex())
                points.append((p.X(), p.Y(), p.Z()))
                walk.Next()
            if len(points) > 2:
                loops.insert(0, points) if wire.IsSame(outer) else loops.append(points)
            wires.Next()
        if loops:
            n = _newell(loops[0])
            if n is not None:
                out.append((loops, n))
        ex.Next()
    return out


def _newell(loop: list) -> tuple | None:
    """The unit normal of a loop: it faces you when the loop runs counter-clockwise."""
    x = y = z = 0.0
    for a, b in zip(loop, loop[1:] + loop[:1]):
        x += (a[1] - b[1]) * (a[2] + b[2])
        y += (a[2] - b[2]) * (a[0] + b[0])
        z += (a[0] - b[0]) * (a[1] + b[1])
    n = math.sqrt(x * x + y * y + z * z)
    return (x / n, y / n, z / n) if n > 1e-6 else None


def area_of(shape) -> float:
    return sum(abs(loop_area(lp)) * (1 if k == 0 else -1) for loops in loops_of(shape) for k, lp in enumerate(loops))


def prism(face, z0: float, z1: float):
    """A flat shape as a solid between two heights."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism

    from .build import _gvec, _translate

    return BRepPrimAPI_MakePrism(_translate(face, (0, 0, z0)), _gvec((0, 0, z1 - z0))).Shape()


def _face3(points: list):
    from .build import _polygon_face
    return _polygon_face(points)


def _swept(points: list, along: tuple):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism

    from .build import _gvec

    return BRepPrimAPI_MakePrism(_face3(points), _gvec(along)).Shape()


def turned(shape, degrees: float):
    """A shape turned about the origin, as seen from above."""
    if not degrees:
        return shape
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf
    t = gp_Trsf()
    t.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), math.radians(degrees))
    return BRepBuilderAPI_Transform(shape, t, True).Shape()


def compound(shapes: list):
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Compound
    out, builder = TopoDS_Compound(), BRep_Builder()
    builder.MakeCompound(out)
    for s in shapes:
        builder.Add(out, s)
    return out


# ── plane geometry ───────────────────────────────────────────────────────────

def loop_area(loop: list) -> float:
    """Counter-clockwise loops have a positive area."""
    return sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(loop, loop[1:] + loop[:1])) / 2


def offset_line(points: list, d: float, closed: bool) -> list:
    """A line moved ``d`` to its left, its corners mitred."""
    if abs(d) < 1e-9:
        return list(points)
    n = len(points)
    out = []
    for k, p in enumerate(points):
        before = _unit(points[k - 1], p) if closed or k > 0 else None
        after = _unit(p, points[(k + 1) % n]) if closed or k < n - 1 else None
        u, v = before or after, after or before
        a, b = (-u[1], u[0]), (-v[1], v[0])
        m = 1 + a[0] * b[0] + a[1] * b[1]
        if m < 0.02:                                             # it doubles back: end it square
            out += [(p[0] + a[0] * d, p[1] + a[1] * d), (p[0] + b[0] * d, p[1] + b[1] * d)]
            continue
        out.append((p[0] + (a[0] + b[0]) * d / m, p[1] + (a[1] + b[1]) * d / m))
    return out


def inside(p, loops: list) -> bool:
    """Whether a point lies in a shape given by its outline and holes."""
    x, y = p[0], p[1]
    odd = False
    for loop in loops:
        for a, b in zip(loop, loop[1:] + loop[:1]):
            if (a[1] > y) != (b[1] > y) and x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0]:
                odd = not odd
    return odd


def box_of(b: Building) -> tuple[float, float, float, float]:
    """The box round the walls of every level."""
    points = [p for level in b.levels for loops in loops_of(level.footprint) for p in loops[0]]
    return _bounds2(points)


def _bounds2(points) -> tuple[float, float, float, float]:
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def area_text(mm2: float, b: Building) -> str:
    return f"{mm2 / 92903.04:.0f} SF" if b.imperial else f"{mm2 / 1e6:.1f} m²"


def _unit(a, b) -> tuple[float, float]:
    n = math.dist(a, b) or 1.0
    return (b[0] - a[0]) / n, (b[1] - a[1]) / n


def _mid(wall: Wall, seg) -> tuple:
    """The centre line of one stretch of wall."""
    a, b = seg
    ux, uy = _unit(a, b)
    off = sum(wall.shifts) / 2
    return (a[0] - uy * off, a[1] + ux * off), (b[0] - uy * off, b[1] + ux * off)


def _from_segment(p, a, b) -> float:
    length = math.dist(a, b)
    if length < 1e-9:
        return math.dist(p, a)
    t = min(max(((p[0] - a[0]) * (b[0] - a[0]) + (p[1] - a[1]) * (b[1] - a[1])) / length ** 2, 0.0), 1.0)
    return math.dist(p, (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))


def _ray(p, u, a, b) -> float | None:
    """How far from ``p`` along ``u`` the line a→b is met, if it is."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    det = u[0] * dy - u[1] * dx
    if abs(det) < 1e-9:
        return None
    t = ((a[0] - p[0]) * dy - (a[1] - p[1]) * dx) / det
    s = ((a[0] - p[0]) * u[1] - (a[1] - p[1]) * u[0]) / det
    return t if t > 0 and -1e-6 <= s <= 1 + 1e-6 else None


def _between(p, q, a, b) -> float | None:
    """Where the line p→q crosses a→b, as a fraction of p→q."""
    n = math.dist(p, q)
    t = _ray(p, _unit(p, q), a, b)
    return t / n if t is not None and t <= n else None


def _tidy_line(points: list) -> list:
    """Without repeated points."""
    out: list = []
    for p in points:
        if not out or math.dist(out[-1], p) > 0.5:
            out.append(p)
    return out


def _crosses_itself(loop: list) -> bool:
    n = len(loop)
    sides = list(zip(loop, loop[1:] + loop[:1]))
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            t = _between(*sides[i], *sides[j])
            if t is not None:
                return True
    return False


def _convex(loop: list) -> bool:
    turns = [(b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
             for a, b, c in zip(loop, loop[1:] + loop[:1], loop[2:] + loop[:2])]
    return all(t > -1 for t in turns)


def _overlapping(a: list, b: list) -> bool:
    """Whether two convex shapes share any area."""
    for one, two in ((a, b), (b, a)):
        for p, q in zip(one, one[1:] + one[:1]):
            n = (q[1] - p[1], p[0] - q[0])
            s = [n[0] * r[0] + n[1] * r[1] for r in one]
            t = [n[0] * r[0] + n[1] * r[1] for r in two]
            if max(s) <= min(t) + 1 or max(t) <= min(s) + 1:
                return False
    return True


def _centre(points: list) -> tuple[float, float]:
    return sum(p[0] for p in points) / len(points), sum(p[1] for p in points) / len(points)


def _middle(s: Stair) -> tuple[float, float]:
    return s.corner[0] + s.size[0] / 2, s.corner[1] + s.size[1] / 2


def _deep(loops: list) -> tuple[float, float]:
    """A point well inside a shape."""
    x0, y0, x1, y1 = _bounds2(loops[0])
    edges = [(a, b) for lp in loops for a, b in zip(lp, lp[1:] + lp[:1])]
    best = None
    for i in range(1, 20):
        for j in range(1, 20):
            p = (x0 + (x1 - x0) * i / 20, y0 + (y1 - y0) * j / 20)
            if inside(p, loops):
                d = min(_from_segment(p, a, b) for a, b in edges)
                if best is None or d > best[0] + 1:
                    best = (d, p)
    return best[1] if best else _centre(loops[0])


# ── the drawings ─────────────────────────────────────────────────────────────

def plan_sheets(b: Building, sheets: list[dict]) -> None:
    """Note which sheet each section and elevation is on, so the plans can point to them."""
    letters = iter("ABCDEFGHJKLMNPQRSTUVWXYZ")
    found = []
    for sheet in sheets:
        if not isinstance(sheet, dict):
            continue
        if sheet.get("view") == "section":
            spec = {key: sheet[key] for key in ("axis", "at", "looking", "label") if sheet.get(key) is not None}
            cut = read_section(b, spec, next(letters))
            cut["sheet"] = sheet.get("number")
            found.append(cut)
        elif sheet.get("view") == "elevations":
            sides = sheet.get("sides")
            for side in (sides if isinstance(sides, list) else _WAYS):
                b.elevation_sheets[side_of(b, side)] = sheet.get("number")
        elif sheet.get("view") == "elevation":
            b.elevation_sheets[side_of(b, sheet.get("side", "front"))] = sheet.get("number")
    if found:
        b.sections = found


_COMPASS = ("north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west")


def compass(b: Building, way: str) -> str:
    """The point of the compass a side of the plan faces."""
    x, y = _WAYS[way]
    bearing = (90 + b.north - math.degrees(math.atan2(y, x))) % 360
    return _COMPASS[round(bearing / 45) % 8]


def side_of(b: Building, name) -> str:
    """The side of the plan an elevation's name means: "south", "front", "left" …"""
    low = str(name).strip().lower().replace(" ", "-")
    if low in _WAYS or low in _WAY_NAMES:
        return _WAY_NAMES.get(low, low)
    for way in _WAYS:
        if compass(b, way) == low.replace("northeast", "north-east").replace("northwest", "north-west").replace(
                "southeast", "south-east").replace("southwest", "south-west"):
            return way
    raise RecipeError(f"\"side\" must be front, back, left, right or {', '.join(compass(b, w) for w in _WAYS)}, not {name!r}")


@dataclass
class ViewSteps:
    steps: list[dict]                       # make_drawing steps, in the building's units
    title: str
    scale_hint: str | None = None           # a standard scale that fits, such as "1:100"
    warnings: list[str] = field(default_factory=list)


def view_steps(b: Building, sheet: dict) -> ViewSteps:
    """The drawing steps of one view of the building, without the sheet itself."""
    from . import plans

    if not isinstance(sheet, dict):
        raise RecipeError("a sheet must be an object with a \"view\"")
    view = sheet.get("view")
    if view not in VIEWS:
        raise RecipeError(f"unknown view {view!r}; a building has {', '.join(VIEWS)}")
    bad = set(sheet) - VIEWS[view] - SHEET_FIELDS
    if bad:
        raise RecipeError(f"unknown field(s) {', '.join(sorted(bad))}; {view} takes {', '.join(sorted(VIEWS[view])) or 'none of its own'}")
    return plans.draw_view(b, view, sheet)
