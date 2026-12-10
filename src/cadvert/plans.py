"""The sheets of a building: floor plans, elevations, sections, schedules and the rest, as drawing steps.

Every view is worked out from the one model in ``building.py``: a plan shows its walls, an elevation
is the solid seen from a side, a section is the solid cut. What comes out are steps of the recipe
``draw.py`` draws, so a plan set gets the same pens, dimensions and marks as any other drawing.

Lengths here are millimetres on the building; ``_Sheet`` turns them into the drawing's units, and
knows the scale, so that what must read the same on paper — labels, symbols, gaps — can be sized.
"""

from __future__ import annotations

import math
import re
from functools import lru_cache

import numpy as np

from .build import RecipeError
from .building import (_WAYS, DOORS, PASSAGE, WET, _from_segment, _overlapping, Building, Level, Opening, Room, Roof, ViewSteps, Wall,
                       _bounds2, _centre, _corners, _deep, _mid, _rectangles, _unit, area_of, area_text, compass,
                       deck_posts, door_sweeps, faces_of, flat, footings, headroom, inner_footing, inside, joinery, loop_area, loops_of, outer_finish,
                       panes, pier_half, pier_spots, porch_climb, porch_falls, porch_pads, porch_posts, porch_steps, read_section, show,
                       shared, side_of, solids, under_eaves, united, wall_foot, without)
from .sightlines import EDGE, FINE, OUTLINE, PROFILE, Face, Scene, View, beyond, chained, visible_lines

# Scales a plan is drawn at, largest first: real sizes to one on paper.
_METRIC = (10, 20, 25, 50, 75, 100, 200, 250, 500, 1000, 2500, 5000)
_IMPERIAL = (12, 16, 24, 32, 48, 64, 96, 192, 480, 1200, 2400, 6000)
_SURVEY = (96, 120, 240, 360, 480, 600, 1200, 2400, 6000)         # 1" = 10', 20' …: land, in feet
_GAP = (58.0, 24.0)        # paper mm between the views on a sheet, across and up
_LEVELS = 50.0             # and what the heights beside a view take
_TILT = -0.02              # degrees a hatch is turned by: lines exactly upright are sorted wrongly by the preview's hatcher


def draw_view(b: Building, view: str, sheet: dict) -> ViewSteps:
    s = _Sheet(b, sheet)
    title = {"floor_plan": _floor_plan, "elevations": _elevations, "elevation": _elevation, "section": _section, "roof_plan": _roof_plan,
             "foundation_plan": _foundation_plan, "electrical_plan": _electrical_plan, "schedules": _schedules, "site_plan": _site_plan}[view](s)
    return ViewSteps(s.steps, title, s.scale, s.warnings)


class _Sheet:
    """The steps of one sheet, and the sizes that go with its paper and scale."""

    def __init__(self, b: Building, sheet: dict):
        from .draw import _scale, _sheet_size

        self.b, self.sheet = b, sheet
        self.steps: list[dict] = []
        self.warnings: list[str] = []
        self.paper = _sheet_size({k: v for k, v in sheet.items() if k in ("size", "orientation")})
        self.text = 3.0 if max(self.paper) <= 432 else 3.5           # as draw.py sizes its text
        self.ratio, self.scale = 100.0, None
        self.fixed = None
        if sheet.get("scale") is not None:
            paper, real = _scale(sheet["scale"])
            self.fixed = real / paper
            self.scale = str(sheet["scale"])
            self.ratio = self.fixed

    @property
    def mm(self) -> float:
        """One paper millimetre, on the building."""
        return self.ratio

    @property
    def letter(self) -> float:
        """The height of ordinary text, on the building."""
        return self.text * self.ratio

    def fit(self, across: float, up: float, beside: float = 0.0, below: float = 0.0, least: float = 20, scales: tuple = ()) -> None:
        """Choose the largest scale at which a drawing fits: its size on the building, and the
        paper millimetres its dimensions and marks need besides. Only a first guess: what the notes
        and the title block leave is known once the sheet is drawn."""
        if self.fixed is not None:
            return
        wide, tall = self.paper[0] - 30 - beside, self.paper[1] - 45 - below
        scales = [r for r in scales or (_IMPERIAL if self.b.imperial else _METRIC) if r >= least]
        self.ratio = float(next((r for r in scales if across / r <= wide and up / r <= tall), scales[-1]))
        self.scale = f"1:{self.ratio:g}"


    def at(self, p) -> list[float]:
        return [round(float(p[0]) / self.b.k, 6), round(float(p[1]) / self.b.k, 6)]

    def size(self, v: float) -> float:
        return round(v / self.b.k, 6)

    def add(self, op: str, **fields) -> None:
        self.steps.append({"op": op, **fields})

    def lines(self, runs: list, layer: str, closed: bool = False, **style) -> None:
        runs = [r for r in runs if len(r) >= (3 if closed else 2)]
        if runs:
            self.add("lines", lines=[[p if isinstance(p, dict) else self.at(p) for p in run] for run in runs], closed=closed, layer=layer, **style)

    def area(self, loops: list, layer: str, hatch=None, outline: bool = True, **style) -> None:
        """A shape with holes, filled or hatched."""
        fields: dict = {"points": [self.at(p) for p in loops[0]], "closed": True, "layer": layer, **style}
        if len(loops) > 1:
            fields["holes"] = [{"op": "polyline", "points": [self.at(p) for p in lp]} for lp in loops[1:]]
        if hatch is not None:
            fields["hatch"] = hatch
        if not outline:
            fields["outline"] = False
        self.add("polyline", **fields)

    def words(self, text: str, at, size: float = 1.0, align: str = "middle_center", **more) -> None:
        self.add("text", text=text, at=self.at(at), height=self.size(self.letter * size), align=align, **more)

    def long(self, v: float) -> str:
        return show(v, self.b.units)

    def whole(self, v: float) -> float:
        """A height worked out from a slope, to the millimetre or the eighth of an inch, as it is built."""
        step = 25.4 / 8 if self.b.imperial else 1.0
        return round(v / step) * step

    def notes(self, items: list[str], title: str | None = None) -> None:
        """This view's notes and the sheet's own, in one list."""
        given = self.sheet.get("notes")
        items = items + [str(n) for n in (given if isinstance(given, list) else [given] if given else [])]
        if self.b.imperial:
            items = [re.sub(r"CENTRE", "CENTER", n) for n in items]
        if items:
            self.add("notes", items=items[:30], **({"title": title} if title else {}))

    def height(self, z: float) -> str:
        """A level, as it is written: +2.700, or +9'-0"."""
        if self.b.imperial:
            return ("" if abs(z) < 1 else "+" if z > 0 else "-") + show(abs(z), "ft")
        return "±0.000" if abs(z) < 0.5 else f"{z / 1000:+.3f}"


@lru_cache(maxsize=4096)
def _wide(text: str) -> float:
    """How wide a text is, for a height of 1."""
    from ezdxf.fonts import fonts
    return _font(fonts).text_width(text)


@lru_cache(maxsize=1)
def _font(fonts):
    return fonts.make_font("arial.ttf", 1.0)


# ── floor plans ──────────────────────────────────────────────────────────────

def _floor_plan(s: _Sheet) -> str:
    b = s.b
    level = b.level(s.sheet.get("level"))
    chains, located = _outside_chains(b, level)
    box = _plan_box(b, level)
    reach = {side: 3.0 + (11 + 8.5 * (n - 1) + 5 if n else 0) for side in ("bottom", "left", "top", "right") for n in [len(chains[side])]}
    marks = 14.0 if b.elevation_sheets else 0.0
    cuts = _cuts_on(b, level)
    skew = [loops[0] for loops in loops_of(level.footprint)]
    marks += 14.0 if _slanted(skew) else 0.0
    s.fit(box[2] - box[0], box[3] - box[1], reach["left"] + reach["right"] + 2 * marks + (28 if any(c["axis"] == "y" for c in cuts) else 0),
          reach["top"] + reach["bottom"] + 2 * marks + (28 if any(c["axis"] == "x" for c in cuts) else 0))
    _walls(s, level)
    taken = _stairs(s, level)
    guards = _guards(b, level)
    _draw_guards(s, guards)
    taken += [_grown(_bounds2(g[:2]), 80) for g in guards]
    taken += _tags(s, level, taken)
    _underfoot(s, level, taken + _outside_lines(b, level, chains))
    _furniture(s, level)
    # The names first, where there is most room; the sizes inside rooms find their way round them.
    inner = _dimension_rooms(s, level, located, taken + _room_labels(s, level, taken))
    _roof_over(s, level)
    for step in (step for side in chains.values() for step in side):
        s.add("dimension", **{key: [s.at(p) for p in v] if key == "points" else s.at(v) if key in ("from", "to") else v for key, v in step.items()})
    _dimension_slanted(s, skew, _eaves(b, level), [o for o in level.openings if o.wall.kind == "exterior"])
    _section_lines(s, cuts, box)
    for n, way in enumerate(_ORDER, start=1):
        if b.elevation_sheets.get(way):
            s.add("elevation_mark", looking={"down": "up", "up": "down", "left": "right", "right": "left"}[way], label=str(n),
                  sheet=str(b.elevation_sheets[way]))
    s.add("north_arrow", angle=round(b.north, 3))
    s.add("scale_bar")
    _plan_notes(s, level, bool(inner), bool(guards))
    return f"{_called(level)} PLAN"


def _plan_box(b: Building, level: Level) -> tuple[float, float, float, float]:
    """Everything a floor plan shows: walls, porches and steps, doors that open out, and the roof over it."""
    points = [p for loops in loops_of(level.footprint) for p in loops[0]]
    for p in b.porches:
        if p.level is level:
            points += [p.corner, (p.corner[0] + p.size[0], p.corner[1] + p.size[1])] + [q for poly, _, _ in porch_steps(b, p) for q in poly]
    points += [p for _, shape in door_sweeps(level) for p in shape]
    roofs = [r for r in b.roofs if r.level is level and r.kind != "flat" or r.level.index == level.index - 1 and not r.level.below_ground]
    points += [p for r in roofs for loops in _shadow(r) for p in loops[0]]
    return _bounds2(points)


def _outside_lines(b: Building, level: Level, chains: dict) -> list[tuple]:
    """Thin boxes round the lines that run past the outside of a plan: up to the dimensions, and
    the roof's edge. Names out there stand clear of them."""
    boxes = []
    for side, steps in chains.items():
        (nx, ny), far = {"bottom": (0, -1), "top": (0, 1), "left": (-1, 0), "right": (1, 0)}[side], 1e5
        for x, y in (p for step in steps for p in step.get("points", [])):
            boxes.append(_grown(_bounds2([(x, y), (x + nx * far, y + ny * far)]), 20))
    for ring in _roof_edges_over(b, level):
        boxes += [_grown(_bounds2(pair), 20) for pair in zip(ring, ring[1:] + ring[:1])]
    return boxes


def _cuts_on(b: Building, level: Level) -> list[dict]:
    """The sections marked on a plan; one by default, so a lone plan still says where."""
    return b.sections or ([read_section(b, {}, "A")] if level is b.ground_floor else [])


def _section_lines(s: _Sheet, cuts: list, box) -> None:
    x0, y0, x1, y1 = box
    past = 1.0 * s.mm
    for cut in cuts:
        ends = ((cut["at"], y0 - past), (cut["at"], y1 + past)) if cut["axis"] == "x" else ((x0 - past, cut["at"]), (x1 + past, cut["at"]))
        s.add("section_line", **{"from": s.at(ends[0]), "to": s.at(ends[1])}, label=cut["label"], looking=cut["looking"],
              **({"sheet": str(cut["sheet"])} if cut["sheet"] else {}))


def _called(level: Level) -> str:
    name = level.name.upper()
    return name if re.search(r"FLOOR|LEVEL|BASEMENT|LOFT|ATTIC|MEZZANINE|STOR(E?Y|IES)|ROOF", name) else f"{name} FLOOR"


def _plan_notes(s: _Sheet, level: Level, inner: bool, guards: bool) -> None:
    out = [f"FINISHED FLOOR LEVEL {s.height(level.elevation)}.",
           "DIMENSIONS ROUND THE PLAN ARE TO THE FACES OF OUTSIDE WALLS AND OF OPENINGS" + (
               f", AND TO THE CENTRES OF INSIDE WALLS{_in_line(s.b, level)}." if level.walls_of("interior") else ".")]
    if inner:
        out.append("DIMENSIONS INSIDE ROOMS ARE BETWEEN THE FACES OF WALLS.")
    if any(o.mark for o in level.openings):
        out.append("FOR DOORS (D) AND WINDOWS (W) SEE THE SCHEDULES.")
    if guards:
        out.append(_GUARD_NOTE[s.b.imperial])
    s.notes(out)


_GUARD_NOTE = ("GUARDS (DOUBLE LINE) 1100 MM HIGH AT THE OPEN EDGES OF STAIRS AND LANDINGS; HANDRAILS 900 MM ABOVE THE NOSINGS.",
               "GUARDS (DOUBLE LINE) 36\" HIGH AT THE OPEN EDGES OF STAIRS AND LANDINGS; HANDRAILS 34\" TO 38\" ABOVE THE NOSINGS.")


def _in_line(b: Building, level: Level) -> str:
    """What to say where an inside wall is measured to its face, not its centre."""
    for wall in level.walls_of("interior"):
        for c, d in (_mid(wall, seg) for seg in wall.segments):
            if any(abs(c[k] - d[k]) < 1 and _measured_to(b, wall, c[k], k) != c[k] for k in (0, 1)):
                return ", OR TO THE FACE OF ONE IN LINE WITH AN OUTSIDE WALL ABOVE OR BESIDE IT"
    return ""


def _walls(s: _Sheet, level: Level) -> None:
    for n, wall in enumerate(level.walls):
        openings = [{"type": o.kind, "segment": o.segment + 1, "at": s.size(o.start + o.width / 2), "width": s.size(o.width),
                     "hinge": o.hinge, "swing": o.swing} for o in level.openings if o.wall is wall]
        s.add("wall", points=[s.at(p) for p in wall.points], thickness=s.size(wall.thickness), justify=wall.justify, id=f"wall {n + 1}",
              **({"closed": True} if wall.closed else {}), **({"openings": openings} if openings else {}))


def _tags(s: _Sheet, level: Level, taken: list) -> list[tuple]:
    """The marks of doors and windows, keyed to the schedules: outside the building for what is in
    an outside wall, else on the side of the wall with nothing in the way. Their boxes are
    returned, for other labels to keep clear of."""
    h = s.letter * 0.8
    busy = _things(s, level) + taken
    swept = _swept(level)
    walls = _wall_boxes(level)
    out: list[tuple] = []
    for o in level.openings:
        if not o.mark:
            continue
        w = _wide(o.mark) * h
        across = abs(o.along[0]) > 0.7
        half = (h if across else w) / 2 + 1.4 * s.mm
        sides = [(-half / o.wall.thickness, 1), (1 + half / o.wall.thickness, -1)]       # off its left face, off its right
        if o.out:
            sides = sides[:1] if o.out == 1 else sides[1:]
        elif o.swing == "left":
            sides = sides[::-1]
        if o.out and o.kind in ("door", "double_door") and (o.swing == "left") == (o.out == 1):
            sides = sides + [(-half / o.wall.thickness, 1) if o.out != 1 else (1 + half / o.wall.thickness, -1)]        # it opens out
        spots = [o.at(o.width * t, side) for side, _ in sides for t in (.5, .35, .65, .2, .8, 0, 1)]
        spots += [o.at(o.width / 2, side * 1.9 if side < 0 else 1 + (side - 1) * 1.9) for side, _ in sides]

        def cost(p) -> float:
            box = (p[0] - w / 2 - h * .2, p[1] - h * .7, p[0] + w / 2 + h * .2, p[1] + h * .7)
            return 3 * any(_touch(box, q) for q in busy + walls) + sum(_touch(box, q) for q in swept) / 6 + 4 * any(_touch(box, q) for q in out)

        x, y = min(spots, key=cost)
        s.words(o.mark, (x, y), 0.8, layer="OPENING TAGS")
        out.append((x - w / 2 - h * .3, y - h * .8, x + w / 2 + h * .3, y + h * .8))
    return out


def _things(s: _Sheet, level: Level) -> list[tuple]:
    """The boxes of what stands on a floor."""
    return [_takes(f) for f in level.furniture] + [_stair_box(st) for st in _stairs_on(s.b, level)]


def _takes(f: dict) -> tuple[float, float, float, float]:
    """The floor a piece of furniture takes, with the chairs its symbol draws in front of a desk or
    round a table."""
    from .drafting import SYMBOLS

    if not f["symbol"]:
        return _bounds2(f["box"])
    vs = [v for part in SYMBOLS[f["symbol"]][3] if part[0] == "r" for v in (part[2], part[4])]
    (ax, ay), (bx, by), _, (dx, dy) = f["box"]                    # two corners at its back, then round its front
    far = [(v * (dx - ax), v * (dy - ay)) for v in (min([0, *vs]), max([1, *vs]))]
    return _bounds2([(x + u, y + v) for x, y in ((ax, ay), (bx, by)) for u, v in far])


def _swept(level: Level) -> list[tuple]:
    """The floor its doors need to open, as narrow boxes: a quarter circle's own box is a third too big."""
    boxes = []
    for _, shape in door_sweeps(level):
        x0, _, x1, _ = _bounds2(shape)
        for k in range(6):
            lo, hi = x0 + (x1 - x0) * k / 6, x0 + (x1 - x0) * (k + 1) / 6
            ys = [y for x, y in shape if lo <= x <= hi]
            for (ax, ay), (cx, cy) in zip(shape, shape[1:] + shape[:1]):
                ys += [ay + (cy - ay) * (x - ax) / (cx - ax) for x in (lo, hi) if min(ax, cx) < x < max(ax, cx)]
            boxes.append((lo, min(ys), hi, max(ys)))
    return boxes


def _wall_boxes(level: Level) -> list[tuple]:
    """Each straight stretch of wall as a box; the few that aren't square to the page are left out."""
    boxes = []
    for wall in level.walls:
        for c, d in (_mid(wall, seg) for seg in wall.segments):
            if min(abs(c[0] - d[0]), abs(c[1] - d[1])) < 1:
                boxes.append(_grown(_bounds2([c, d]), wall.thickness / 2 - 5))
    return boxes


def _stairs_on(b: Building, level: Level) -> list:
    """The stairs drawn on a plan: those going up from it, and those that arrive."""
    return level.stairs + (b.levels[level.index - 1].stairs if level.index else [])


def _stair_box(stair) -> tuple[float, float, float, float]:
    return (*stair.corner, stair.corner[0] + stair.size[0], stair.corner[1] + stair.size[1])


def _underfoot(s: _Sheet, level: Level, taken: list) -> None:
    """Porches, decks and their steps; over an upper floor, the roofs below it."""
    b = s.b
    for p in b.porches:
        if p.level is not level:
            continue
        box = _corners((*p.corner, p.corner[0] + p.size[0], p.corner[1] + p.size[1]))
        area = without(flat(box), [level.footprint])
        for loops in loops_of(area):
            s.area(loops, "PAVING", outline=True, lineweight=0.25)
        steps = [poly for poly, _, _ in porch_steps(b, p)]
        s.lines(steps, "STAIRS", closed=True)
        edges = _porch_sizes(s, p, taken)
        posts = [_corners((x - 60, y - 60, x + 60, y + 60)) for x, y in porch_posts(b, p)] if p.roof else []
        s.lines(posts, "WALLS", closed=True)
        if steps:
            (ax, ay), (dx, dy) = _centre(_corners(_bounds2([q for poly in steps for q in poly]))), _WAYS[p.steps]
            reach = len(steps) * 140 + 120
            _way_up(s, [(ax + dx * reach, ay + dy * reach), (ax - dx * reach, ay - dy * reach)], "UP", beside=True)
        elif p.steps and p.level is b.ground_floor and porch_climb(b, p) >= 50:
            # One step: the edge itself.
            (ax, ay), (dx, dy) = _centre(box), _WAYS[p.steps]
            ax, ay = ax + dx * p.size[0] / 2, ay + dy * p.size[1] / 2
            _way_up(s, [(ax + dx * 7 * s.mm, ay + dy * 7 * s.mm), (ax - dx * 5 * s.mm, ay - dy * 5 * s.mm)], "UP 1R", beside=True)
            edges.append(_grown((ax, ay, ax, ay), 5 * s.mm))
        spots = [_bounds2(post) for post in posts] + edges + ([_grown(_bounds2([q for poly in steps for q in poly]), 200)] if steps else [])
        for loops in loops_of(area):
            _label(s, loops, [p.name, area_text(area_of(area), b)], _centre(box), 0.8, taken + spots)
            break
    if not level.index or b.levels[level.index - 1].below_ground:
        return
    for p in b.porches:
        if p.roof and p.level.index == level.index - 1:
            for loops in loops_of(without(flat(_porch_cover(b, p)), [level.footprint])):
                s.lines([loops[0]], "ROOF BELOW", closed=True, lineweight=0.13, color=7)
                _label(s, loops, [f"ROOF OF {p.name} BELOW", _pitch_text(b, p.pitch)], _centre(loops[0]), 0.65, taken)
    for r in b.roofs:
        if r.level.index != level.index - 1:
            continue
        # The floor itself, held up over the roof, hides what runs in under it.
        lid = [Face([[(*p, 1e5) for p in lp] for lp in loops], (0, 0, 1), "cut") for loops in loops_of(level.footprint)]
        slopes = [Face(loops, n, "roof") for loops, n in faces_of(r.shape)]
        lines = [line for line in visible_lines(Scene(slopes + lid, _DOWN)) if line.kind != "cut"]
        s.lines(chained(lines), "ROOF BELOW", lineweight=0.13, color=7)
        tops = [without(flat([(p[0], p[1]) for p in f.loops[0]]), [level.footprint]) for f in slopes if f.normal[2] > 0.05]
        shapes = [loops for top in tops for loops in loops_of(top)]
        if shapes:
            big = max(shapes, key=lambda loops: abs(loop_area(loops[0])))
            _label(s, big, ["ROOF BELOW"], _deep(big), 0.75, taken)


def _porch_cover(b: Building, p) -> list:
    """The outline of a porch's roof."""
    return _corners(_grown((*p.corner, p.corner[0] + p.size[0], p.corner[1] + p.size[1]), b.usual("porch_over")))


def _porch_sizes(s: _Sheet, p, taken: list) -> list[tuple]:
    """How far a porch comes out from the building, beside it where least is in the way; how wide it
    is and where it stands are with the dimensions of that side. Gives the boxes it takes."""
    way = porch_falls(s.b, p)
    k = 1 if way in ("up", "down") else 0
    lo, hi = p.corner[k], p.corner[k] + p.size[k]
    h, boxes = s.letter, []
    text = _wide(s.long(hi - lo).replace(" mm", "")) * h
    for out, side in ((-1, p.corner[1 - k]), (1, p.corner[1 - k] + p.size[1 - k])):
        v = side + out * 6 * s.mm
        middle = (lo + hi) / 2
        # The number is left of an upright line, and over a level one.
        box = (v - h * 1.7, middle - text / 2, v, middle + text / 2) if k else (middle - text / 2, v, middle + text / 2, v + h * 1.7)
        boxes.append((sum(_touch(box, q) for q in taken), v, _bounds2([box[:2], box[2:], (v, lo) if k else (lo, v), (v, hi) if k else (hi, v)])))
    _, v, box = min(boxes, key=lambda item: item[0])
    ends = [(v, lo), (v, hi)] if k else [(lo, v), (hi, v)]
    s.add("dimension", type="vertical" if k else "horizontal", offset=0.0, **{"from": s.at(ends[0]), "to": s.at(ends[1])})
    return [box]


_DOWN = View((1, 0, 0), (0, 1, 0), (0, 0, -1))


def _way_up(s: _Sheet, path: list, text: str, beside: bool = False) -> tuple:
    """The line up a stair, with an arrow at the top and its name at the start. Gives the name's box."""
    (ax, ay), (bx, by) = path[0], path[1]
    ux, uy = _unit((ax, ay), (bx, by))
    s.lines([path], "STAIRS", lineweight=0.18)
    tx, ty = _unit(path[-2], path[-1])
    tip, head = path[-1], 2.2 * s.mm
    s.area([[tip, (tip[0] - tx * head - ty * head * .3, tip[1] - ty * head + tx * head * .3),
             (tip[0] - tx * head + ty * head * .3, tip[1] - ty * head - tx * head * .3)]], "STAIRS", {"pattern": "solid", "color": 7}, lineweight=0.13)
    h = s.letter * 0.7
    w = _wide(text) * h
    if beside:
        x, y = ax + abs(uy) * (w / 2 + h * .6) - ux * 0, ay + abs(ux) * h
    else:
        x, y = ax - ux * (w / 2 + h * .6), ay - uy * h * 1.1
    s.words(text, (x, y), 0.7)
    return (x - w / 2 - h * .3, y - h * .8, x + w / 2 + h * .3, y + h * .8)


def _grown(box, d: float) -> tuple[float, float, float, float]:
    return box[0] - d, box[1] - d, box[2] + d, box[3] + d


def _roof_over(s: _Sheet, level: Level) -> None:
    s.lines(_roof_edges_over(s.b, level), "ROOF OVER", closed=True, linetype="dashed", lineweight=0.13, color=8)


def _eaves(b: Building, level: Level) -> float:
    return max([r.overhang for r in b.roofs if r.level is level], default=0.0)


def _roof_edges_over(b: Building, level: Level) -> list[list]:
    """The outline of the roof that stands on a level, where it reaches past the walls."""
    return [loops[0] for r in b.roofs if r.level is level and (r.overhang or r.kind != "flat")
            for loops in loops_of(without(united([flat(lp[0]) for lp in _shadow(r)]), [level.footprint]))]


def _shadow(r: Roof) -> list:
    """A roof's outline in plan."""
    tops = [flat([(p[0], p[1]) for p in loops[0]]) for loops, n in faces_of(r.shape) if n[2] > 0.05]
    return loops_of(united(tops)) if tops else [[r.outline]]


def _stairs(s: _Sheet, level: Level) -> list[tuple]:
    """Stairs up from this level, cut at chest height, and the whole of those that arrive at it.
    Gives the boxes of their names."""
    b, boxes = s.b, []
    for stair in level.stairs:
        whole = [poly for poly, _ in stair.treads]
        cut = _cut_at(stair)
        s.lines(whole[:cut], "STAIRS", closed=True)
        s.lines(whole[cut:], "STAIRS", closed=True, linetype="dashed", lineweight=0.13)
        _break_line(s, whole[min(cut, len(whole) - 1)], stair)
        boxes.append(_way_up(s, stair.path, f"UP {stair.risers}R"))
    for stair in _stairs_on(b, level)[len(level.stairs):]:
        if any(_touch(_grown(_stair_box(t), -200), _stair_box(stair)) for t in level.stairs):
            continue                                             # its own flight up is drawn over it
        s.lines([poly for poly, _ in stair.treads], "STAIRS", closed=True)
        s.lines([_corners(_stair_box(stair))], "STAIRS", closed=True, lineweight=0.35)
        boxes.append(_way_up(s, stair.path[::-1], f"DN {stair.risers}R"))
    return boxes


def _break_line(s: _Sheet, tread: list, stair) -> None:
    """The zigzag across a flight where the plan cuts it."""
    x0, y0, x1, y1 = _bounds2(tread)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    if stair.direction in ("up", "down") and stair.shape == "straight" or x1 - x0 >= y1 - y0:
        a, c, j = (x0 - 60, cy - 90), (x1 + 60, cy + 90), (25, 130)
    else:
        a, c, j = (cx - 90, y0 - 60), (cx + 90, y1 + 60), (130, 25)
    s.lines([[a, (cx - j[0], cy - j[1] * .2), (cx + j[0] * .2, cy + j[1]), (cx - j[0] * .2, cy - j[1]), (cx + j[0], cy + j[1] * .2), c]],
            "STAIRS", lineweight=0.25)


def _furniture(s: _Sheet, level: Level) -> None:
    for f in level.furniture:
        if f["symbol"]:
            s.add("symbol", name=f["symbol"], at=s.at(f["at"]), angle=round(f["angle"], 3), size=s.at(f["size"]))
            continue
        s.lines([f["box"]], "FIXTURES", closed=True)
        x0, y0, x1, y1 = _bounds2(f["box"])
        if f["name"] and not any(g["symbol"] and _touch(_bounds2(g["box"]), (x0, y0, x1, y1)) for g in level.furniture):
            h = min(s.letter * 0.6, min(x1 - x0, y1 - y0) * 0.5)
            along = max(x1 - x0, y1 - y0)
            h = min(h, along * 0.9 / _wide(f["name"]))
            if h > s.letter * 0.4:
                s.add("text", text=f["name"], at=s.at(_centre(f["box"])), height=s.size(h), align="middle_center",
                      angle=0 if x1 - x0 >= y1 - y0 else 90, layer="TEXT")


def _touch(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _room_labels(s: _Sheet, level: Level, taken: list) -> list[tuple]:
    """Every room's name, number, area and size, where there is room for them. Gives the boxes they take."""
    b, boxes = s.b, []
    around, swept = _things(s, level) + taken, _swept(level)
    for room in level.rooms:
        rows = [room.name, f"{room.number}   {area_text(room.area, b)}" if not room.shared else room.number]
        if room.size:
            rows.append(_by(room.size, b))
        boxes.append(_label(s, room.region, rows, room.at, 0.85, around, swept))
    return boxes


def _guards(b: Building, level: Level) -> list[tuple]:
    """The open edges of the stairs on a plan, where you could fall: (from, to, the way out from the
    stair). There is none along a wall, or where you step on and off."""
    rooms = level.regions
    out = []
    for stair in _stairs_on(b, level):
        up = stair in level.stairs
        treads = [poly for poly, _ in stair.treads]
        shape = [loops[0] for loops in loops_of(united([flat(poly) for poly in treads[:_cut_at(stair)]]))] if up else [_corners(_stair_box(stair))]
        steps = [stair.path[0], stair.path[-1]] if up else [stair.path[-1], *(t.path[0] for t in level.stairs if _touch(_stair_box(t), _stair_box(stair)))]
        for a, c in (edge for lp in shape for edge in zip(lp, lp[1:] + lp[:1])):
            ux, uy = _unit(a, c)
            nx, ny = uy, -ux                                     # outlines go round counter-clockwise
            length, run = math.dist(a, c), []
            for v in [*np.arange(0.0, length, 40.0).tolist(), length]:
                x, y = a[0] + ux * v, a[1] + uy * v
                # Nothing but floor for a hand's breadth beyond it: no wall, and not the other flight.
                free = all(any(inside((x + nx * d, y + ny * d), loops) for loops in rooms) for d in (30, 70, 110, 150)) \
                    and not any(inside((x + nx * 150, y + ny * 150), [poly]) for poly in treads)
                on = any(abs(-uy * (p[0] - x) + ux * (p[1] - y)) < 30 and abs(ux * (p[0] - x) + uy * (p[1] - y)) < stair.width / 2 for p in steps)
                if free and not on:
                    run.append((x, y))
                if (not free or on or v == length) and run:
                    if math.dist(run[0], run[-1]) > 250:
                        out.append((run[0], run[-1], (nx, ny)))
                    run = []
    return out


def _draw_guards(s: _Sheet, guards: list) -> None:
    s.lines([[(p[0] + n[0] * off, p[1] + n[1] * off) for p in (a, c)] for a, c, n in guards for off in (25, 75)], "GUARDS", lineweight=0.25, color=7)


def _cut_at(stair) -> int:
    """How many of its treads are below the cut of the plan it starts on."""
    return max(1, round(len(stair.treads) * 0.55))


def _by(size, b: Building) -> str:
    if b.imperial:
        return f"{show(size[0], 'ft')} x {show(size[1], 'ft')}"
    return f"{size[0] / 1000:.2f} x {size[1] / 1000:.2f} m"


def _label(s: _Sheet, region: list, rows: list[str], want, size: float = 1.0, around: list = (), swept: list = (), must: bool = True) -> tuple | None:
    """A label in a room where there is space for it: well clear of what stands there, or closer,
    smaller, or with less on it, if need be. Gives the box it takes; None if it needn't be there
    and doesn't fit."""
    tries = [(rows, size, swept), (rows, size, swept), (rows, size * .85, swept)]
    split = [*rows[0].rsplit(" ", 1), rows[1]] if " " in rows[0] and len(rows) > 1 else None
    if len(rows) > 2:
        tries += [(rows, size * 0.75, swept), (rows, size * 0.66, swept), (rows[:2], size * 0.85, swept)]
    stacked = [rows[0], *re.split(r" {2,}", rows[1])] if len(rows) > 1 and "  " in rows[1] else None
    tries += [(rows[:2], size * 0.72, swept)] + ([(split, size * 0.95, swept)] if split else []) + [(rows[:2], size * 0.6, swept)]
    tries += ([(stacked, size * 0.72, swept), (stacked, size * 0.6, swept)] if stacked else []) + [(rows[:1], size * 0.72, swept), (rows[:1], size * 0.6, swept)]
    tries += [(rows[:2], size * 0.72, ()), (rows[:1], size * 0.72, ()), (rows[:1], size * 0.6, ())]
    for k, (shown, f, sweeps) in enumerate(tries):
        h = s.letter * f
        clear = 3.4 if k == 0 else 1.2
        one, lead = len(shown) == 1, 1.0 if shown in (stacked, split) else 1.3     # the first line is the larger
        sizes = [1.0 if shown is split and k == 1 else 0.85 for k in range(1, len(shown))]
        w = _wide(shown[0]) * h if one else max(_wide(r) * size for r, size in zip(shown, (lead, *sizes))) * h
        tall = h * (lead + 1.45 * (len(shown) - 1))
        parts, aside = [(w + h * clear, tall + h * clear, 0.0, 0.0)], 0.0
        if not one:
            rest, under = h * (.85 + 1.45 * (len(shown) - 2)), max(_wide(r) * size for r, size in zip(shown[1:], sizes)) * h
            parts = [(_wide(shown[0]) * lead * h + h * clear, h * (lead + clear), 0.0, (tall - h * lead) / 2),
                     (under + h * clear, rest + h * clear, 0.0, (rest - tall) / 2)]
        spot = _room_for(region, parts, want, [*around, *sweeps])
        if not spot and shown is stacked:                        # what is below the name at either end of it
            for aside in ((w - under) / 2, (under - w) / 2):
                spot = spot or _room_for(region, [parts[0], (*parts[1][:2], aside, parts[1][3])], want, [*around, *sweeps])
                if spot:
                    break
        if spot:
            break
    else:
        if not must:
            return None
        spot = _deep(region) if region else want
    if one:
        s.words(shown[0], spot, f)
    elif lead == 1:
        for k, (row, big) in enumerate(zip(shown, (1.0, *sizes))):
            s.words(row, (spot[0] + (aside if k else 0), spot[1] + tall / 2 - h * (.5 if k == 0 else 1.0 + 1.45 * k - .425)), f * big)
    else:
        s.words("\n".join(shown), spot, f, style="label")
    return (spot[0] - w / 2 - h * .3, spot[1] - tall / 2 - h * .3, spot[0] + w / 2 + h * .3, spot[1] + tall / 2 + h * .3)


def _room_for(region: list, parts: list, want, taken: list):
    """The nearest place to ``want`` where something made of boxes, each (width, height, how far across
    and up its middle is), fits in a shape clear of what stands there."""
    if not region:
        return None
    x0, y0, x1, y1 = _bounds2(region[0])
    # Spread over the room, and right beside each thing in it: gaps that only just do are found too.
    near = [box for box in taken if box[0] < x1 and x0 < box[2] and box[1] < y1 and y0 < box[3]]
    lo = (x0 + max(w / 2 - on for w, _, on, _ in parts), y0 + max(h / 2 - up for _, h, _, up in parts))
    hi = (x1 - max(w / 2 + on for w, _, on, _ in parts), y1 - max(h / 2 + up for _, h, _, up in parts))
    if lo[0] > hi[0] or lo[1] > hi[1]:
        return None
    beside = ([v for w, _, on, _ in parts for box in near[:40] for v in (box[0] - w / 2 - on - 1, box[2] + w / 2 - on + 1)],
              [v for _, h, _, up in parts for box in near[:40] for v in (box[1] - h / 2 - up - 1, box[3] + h / 2 - up + 1)])
    xs, ys = (np.unique(np.clip(np.concatenate([np.linspace(lo[k], hi[k], 28), [want[k]], beside[k]]), lo[k], hi[k])) for k in (0, 1))
    cx, cy = (v.ravel() for v in np.meshgrid(xs, ys))
    ok = np.ones(len(cx), bool)
    for w, h, on, up in parts:
        for a0, b0, a1, b1 in near:
            ok &= ~((cx + on - w / 2 < a1) & (cx + on + w / 2 > a0) & (cy + up - h / 2 < b1) & (cy + up + h / 2 > b0))
        for loop in region:
            for (ax, ay), (bx, by) in zip(loop, loop[1:] + loop[:1]):     # no edge passes through it
                ok &= ~_passes(ax, ay, bx, by, cx + on - w / 2, cy + up - h / 2, cx + on + w / 2, cy + up + h / 2)
    spots = sorted((math.dist((x, y), want), x, y) for x, y in zip(cx[ok].tolist(), cy[ok].tolist()))
    return next(((x, y) for _, x, y in spots if inside((x, y), region)), None)


def _passes(ax: float, ay: float, bx: float, by: float, x0, y0, x1, y1):
    """Which boxes the line a→b goes through."""
    t0, t1 = np.zeros(np.shape(x0)), np.ones(np.shape(x0))
    for a, d, lo, hi in ((ax, bx - ax, x0, x1), (ay, by - ay, y0, y1)):
        if abs(d) < 1e-9:
            t1 = np.where((a > lo) & (a < hi), t1, -1.0)
        else:
            p, q = (lo - a) / d, (hi - a) / d
            t0, t1 = np.maximum(t0, np.minimum(p, q)), np.minimum(t1, np.maximum(p, q))
    return t0 < t1 - 1e-9


# ── dimensions round a plan ──────────────────────────────────────────────────

def _facing(loops: list, side: str) -> list[tuple[float, float, float]]:
    """The front of a shape seen from a side: (from, to, where its face is), left to right or up."""
    k = 0 if side in ("top", "bottom") else 1
    sign = {"top": 1, "bottom": -1, "left": -1, "right": 1}[side]
    faces = []
    for loop in loops:
        for p, q in zip(loop, loop[1:] + loop[:1]):
            if abs(p[1 - k] - q[1 - k]) > 1.0 or abs(p[k] - q[k]) < 1.0:
                continue
            out = (q[1] - p[1]) if k == 1 else (p[0] - q[0])      # which way its outside is, going round counter-clockwise
            if out * sign > 0:
                faces.append((min(p[k], q[k]), max(p[k], q[k]), p[1 - k]))
    marks = sorted({v for f in faces for v in f[:2]})
    out = []
    for lo, hi in zip(marks, marks[1:]):
        here = [f[2] for f in faces if f[0] < hi - 0.5 and f[1] > lo + 0.5]
        if here:
            face = max(here, key=lambda v: v * sign)
            if out and abs(out[-1][2] - face) < 1 and abs(out[-1][1] - lo) < 1:
                out[-1] = (out[-1][0], hi, face)
            else:
                out.append((lo, hi, face))
    return out


def _slanted(loops: list) -> list[tuple]:
    """The edges of a shape that aren't square to the page: no size beside the plan can show them."""
    edges, seen = [], set()
    for loop in loops:
        for a, c in zip(loop, loop[1:] + loop[:1]):
            long = math.dist(a, c)
            way = round(math.degrees(math.atan2(c[1] - a[1], c[0] - a[0])) % 180)
            if long > 500 and min(abs(a[0] - c[0]), abs(a[1] - c[1])) > 2:
                edges.append((a, c, (round(long), way) in seen))
                seen.add((round(long), way))
    return edges


def _dimension_slanted(s: _Sheet, loops: list, beyond: float = 0.0, openings: list = ()) -> None:
    """Sizes along the walls that aren't square to the page: the openings in each, then its length.
    Two alike across from each other need it once. ``beyond`` is how far out the roof's edge is."""
    for a, c, again in _slanted(loops):
        ux, uy = (c[0] - a[0]) / math.dist(a, c), (c[1] - a[1]) / math.dist(a, c)
        stops = [0.0, math.dist(a, c)]
        for o in openings:
            for t in (0.0, o.width):
                x, y = o.at(t, 0.5)
                if abs(-(x - a[0]) * uy + (y - a[1]) * ux) < o.wall.thickness * 0.6:
                    stops.append((x - a[0]) * ux + (y - a[1]) * uy)
        out, stops = beyond + 7 * s.mm, sorted(stops)
        rows = [list(zip(stops, stops[1:]))] if len(stops) > 2 else []
        for row in rows + ([] if again else [[(0.0, math.dist(a, c))]]):
            for t0, t1 in row:
                p, q, far = (a[0] + ux * t0, a[1] + uy * t0), (a[0] + ux * t1, a[1] + uy * t1), -out
                if q[0] < p[0]:                                  # measured rightwards, or its number stands on its head
                    p, q, far = q, p, out
                s.add("dimension", type="aligned", **{"from": s.at(p), "to": s.at(q)}, offset=s.size(far))
            out += 8 * s.mm


def _fronts(b: Building) -> tuple[set, set]:
    """Where the outside faces of the building stand, on any level: the lines x = and y = it is set out from."""
    if "fronts" not in b.made:
        out: tuple[set, set] = (set(), set())
        for level in b.levels:
            for loops in loops_of(level.footprint):
                for lp in loops:
                    for a, c in zip(lp, lp[1:] + lp[:1]):
                        for k in (0, 1):
                            if abs(a[k] - c[k]) < 1 < abs(a[1 - k] - c[1 - k]):
                                out[k].add(a[k])
        b.made["fronts"] = out
    return b.made["fronts"]


def _measured_to(b: Building, wall: Wall, at: float, k: int) -> float:
    """The line an inside wall is measured to: its centre, unless a face of it is in line with an
    outside face of the building, above it or beside it. Then that is the line it is built to, and a
    size to its centre would be one nobody sets out."""
    faces = (at - wall.thickness / 2, at + wall.thickness / 2)
    return next((front for face in faces for front in _fronts(b)[k] if abs(front - face) < 5), at)


def _outside_chains(b: Building, level: Level) -> tuple[dict[str, list[dict]], set]:
    """The dimensions round a plan, side by side: the openings, the inside walls that reach that
    side and the porches beyond it, then the whole. Also which inside walls that locates, as (0 or 1,
    where they stand)."""
    outline = [lp for loops in loops_of(level.footprint) for lp in loops[:1]]
    thick = max(w.thickness for w in level.walls_of("exterior"))
    walls = [(*_mid(w, seg), w) for w in level.walls_of("interior") for seg in w.segments]
    out: dict[str, list[dict]] = {side: [] for side in ("bottom", "left", "top", "right")}
    located: set = set()
    for side, steps in out.items():
        k = 0 if side in ("top", "bottom") else 1
        front = _facing(outline, side)
        if not front:
            continue
        lo, hi = front[0][0], front[-1][1]
        main = side in ("bottom", "left")

        def point(v: float, face: float) -> tuple[float, float]:
            return (v, face) if k == 0 else (face, v)

        stops = {}
        for a, c, face in front:
            stops.setdefault(round(a), (a, face))
            stops.setdefault(round(c), (c, face))
        has = False
        for o in level.openings:
            if o.wall.kind != "exterior" or not o.out or abs(o.along[k]) < 0.99:
                continue
            ends = sorted((o.at(0, 0.0 if o.out == 1 else 1.0), o.at(o.width, 0.0 if o.out == 1 else 1.0)), key=lambda p: p[k])
            if any(a - 1 < ends[0][k] and ends[1][k] < c + 1 and abs(face - ends[0][1 - k]) < 5 for a, c, face in front):
                has = True
                stops.update({round(p[k]): (p[k], p[1 - k]) for p in ends})
        if has or len(front) > 1:
            steps.append({"type": "chain", "side": side, "points": [point(*stops[v]) for v in sorted(stops)]})
        inner = {}
        for c, d, wall in walls:
            if abs(c[k] - d[k]) > 1 or not lo < c[k] < hi or (k, round(c[k] / 5)) in located:
                continue
            face = next((f for a, e, f in front if a <= c[k] <= e), None)
            if face is not None and min(abs(c[1 - k] - face), abs(d[1 - k] - face)) < thick + 60:
                inner[round(c[k] / 5)] = (_measured_to(b, wall, c[k], k), face)
        located |= {(k, key) for key in inner}
        if inner:
            # With the corners where the front steps back: they are lines to set out from too.
            for v, face in [(v, f) for a, c, f in front for v in (a, c)]:
                if all(abs(v - other) > 5 for other, _ in inner.values()):
                    inner[round(v / 5)] = (v, face)
            steps.append({"type": "chain", "side": side, "points": [point(*at) for at in sorted(inner.values())]})
        porches = [p for p in b.porches if p.level is level and porch_falls(b, p) == {"bottom": "down", "top": "up", "left": "left", "right": "right"}[side]]
        if porches:
            edges = {}
            for p in porches:
                far = p.corner[1 - k] + (p.size[1 - k] if side in ("top", "right") else 0)
                edges.update({round(v): (v, far) for v in (p.corner[k], p.corner[k] + p.size[k])})
            ends = [at for at in ((lo, front[0][2]), (hi, front[-1][2])) if all(abs(at[0] - v) > 5 for v in edges)]
            if not main or len(edges) + len(ends) > 2:           # else it is as wide as the whole, which is there below
                steps.append({"type": "chain", "side": side, "points": [point(*at) for at in sorted([*edges.values(), *ends])]})
        if main:
            steps.append({"type": "horizontal" if k == 0 else "vertical", "side": side, "from": point(lo, front[0][2]), "to": point(hi, front[-1][2])})
    return out, located


def _dimension_rooms(s: _Sheet, level: Level, located: set, taken: list) -> list[tuple]:
    """Inside the plan: across a room from each wall that the dimensions outside don't place, near
    the side of the room, where its name doesn't go. Gives the boxes they take."""
    busy, swept = _things(s, level) + taken, _swept(level)
    h, boxes, walls = s.letter, [], _wall_boxes(level)
    done = set(located)
    tight = [room.region for room in level.rooms if room.area < 5e6 and room.region]

    def small(x: float, y: float) -> bool:
        return any(inside((x, y), region) for region in tight)

    # The faces of walls that nothing places yet: a size from one to another says little.
    loose: tuple[list, list] = ([], [])
    for wall in level.walls_of("interior"):
        for c, d in (_mid(wall, seg) for seg in wall.segments):
            for k in (0, 1):
                if abs(c[k] - d[k]) < 1 and (k, round(c[k] / 5)) not in located:
                    loose[k].extend((c[k] - wall.thickness / 2, c[k] + wall.thickness / 2))
    for wall in level.walls_of("interior"):
        for seg in wall.segments:
            c, d = _mid(wall, seg)
            k = 0 if abs(c[0] - d[0]) < 1 else 1
            key = (k, round(c[k] / 5))
            if abs(c[k] - d[k]) > 1 or key in done:
                continue
            best = None
            lo, hi = sorted((c[1 - k], d[1 - k]))
            for side in (-1, 1):
                face = c[k] + side * wall.thickness / 2
                for v in np.linspace(lo, hi, 32)[1:-1].tolist():
                    far = _across(level, (face + side * 20, v) if k == 0 else (v, face + side * 20), k, side)
                    a, e = sorted((face, far if far is not None else face))
                    text = _wide(s.long(e - a).replace(" mm", "")) * h
                    if e - a < text + 2 * h:
                        continue
                    middle = (a + e) / 2
                    number = (middle - text / 2, v, middle + text / 2, v + h * 1.7)              # over the line,
                    line = (a, v - h * .3, e, v + h * .3)
                    if k == 1:                                                                   # or left of it
                        number, line = (v - h * 1.7, number[0], v, number[2]), (line[1], a, line[3], e)
                    cost = 4 * sum(_touch(number, q) for q in busy + boxes) + 3 * any(_touch(number, q) for q in walls) + 3 * sum(_touch(line, q) for q in busy + boxes)
                    cost += 2 * any(_touch(number, q) for q in swept) + any(_touch(line, q) for q in swept)
                    if small(middle, v) if k == 0 else small(v, middle):
                        cost += 2.5                              # its name gives its size, and fills it
                    cost += 1.5 * any(abs((far if far is not None else face) - f) < 5 for f in loose[k] if abs(f - face) > 5)
                    cost += (e - a) / 2e4 + abs(min(v - lo, hi - v) - 4 * h) / (hi - lo)
                    if best is None or cost < best[0]:
                        best = (cost, (a, v) if k == 0 else (v, a), (e, v) if k == 0 else (v, e), number, line)
            if best is None or best[0] >= 3:
                continue
            done.add(key)
            boxes += best[3:]
            s.add("dimension", type="horizontal" if k == 0 else "vertical", offset=0.0, **{"from": s.at(best[1]), "to": s.at(best[2])})
    return boxes


def _across(level: Level, p, k: int, side: int) -> float | None:
    """How far a room reaches from a point beside its wall, along x or y: where the next face is."""
    for loops in level.regions:
        if inside(p, loops):
            hits = []
            for lp in loops:
                for a, c in zip(lp, lp[1:] + lp[:1]):
                    if (a[1 - k] > p[1 - k]) != (c[1 - k] > p[1 - k]):
                        v = a[k] + (c[k] - a[k]) * (p[1 - k] - a[1 - k]) / (c[1 - k] - a[1 - k])
                        if (v - p[k]) * side > 0:
                            hits.append(v)
            return min(hits, key=lambda v: abs(v - p[k])) if hits else None
    return None


# ── the building as faces ────────────────────────────────────────────────────

def _faces(b: Building) -> dict[str, list[Face]]:
    """The structure's faces by kind, once for all the views."""
    if "faces" not in b.made:
        model = solids(b)
        kinds = {"walls": model["walls"], "inner": model["inner"], "floors": model["floors"], "ceilings": model["ceilings"],
                 "roof": [r.shape for r in b.roofs], "caps": model["caps"], "foundation": model["foundation"], "stairs": model["stairs"],
                 "porch": model["porches"]}
        b.made["faces"] = {kind: [Face(loops, n, kind) for shape in shapes for loops, n in faces_of(shape)] for kind, shapes in kinds.items()}
    return b.made["faces"]


def _view_from(way: str) -> View:
    """Standing outside a side of the plan, looking at the building."""
    x, y = _WAYS[way]
    return View((-y, x, 0), (0, 0, 1), (-x, -y, 0))


def _infill(o: Opening, view: View) -> list[Face]:
    """What stands in an opening, as flat faces towards the viewer: the leaf, its glass and panels."""
    ux, uy = o.along
    toward = -(view.ahead[0] * -uy + view.ahead[1] * ux)              # + when you see its left-hand face
    if abs(toward) < 0.3:
        return []
    sign = 1 if toward > 0 else -1
    n = (-uy * sign, ux * sign, 0.0)
    t = o.wall.thickness
    z = o.level.elevation + o.sill

    def face(loop: list, deep: float, kind: str) -> Face:
        """A flat shape ``deep`` behind the wall's face on the viewer's side."""
        across = deep / t if sign == 1 else 1 - deep / t
        points = [(*o.at(a, across), z + c) for a, c in loop]
        return Face([points if sign == -1 else points[::-1]], n, kind)

    def box(a: float, c: float, d: float, e: float) -> list:
        return [(a, c), (d, c), (d, e), (a, e)]

    w, h = o.width, o.height
    from_outside = not o.out or (sign == 1) == (o.out == 1)
    deep = min(t * 0.3, 100.0)
    deep = deep if from_outside else t - deep - 40
    out = [face(box(0, 0, w, h), t - 1 if o.kind == "opening" else deep, "panel")]
    if o.kind == "opening":
        return out
    for a, c, d, e in panes(o):
        out.append(face(box(a, c, d, e), deep - 2, "pane"))
        wide, tall = d - a, e - c
        if o.kind == "window" and o.style != "fixed" or o.style == "glazed":
            edge = 40 if o.kind == "window" else 110
            if min(wide, tall) > edge * 3:
                out.append(face(box(a + edge, c + edge * (1 if o.kind == "window" else 2), d - edge, e - edge), deep - 4, "pane"))
        elif o.kind == "garage_door":
            # Four sections that fold over the track, each with its row of panels.
            across = max(2, round(wide / 650))
            for k in range(4):
                foot = c + tall * k / 4
                out.append(face(box(a + 6, foot + 6, d - 6, foot + tall / 4 - 6), deep - 4, "pane"))
                for q in range(across):
                    x0 = a + wide * q / across
                    out.append(face(box(x0 + 70, foot + 80, x0 + wide / across - 70, foot + tall / 4 - 80), deep - 6, "pane"))
        elif o.style == "panel" and o.kind != "window":
            for q in range(2):
                for low, high in ((0.1, 0.42), (0.5, 0.93)):
                    out.append(face(box(a + wide * (.14 + .4 * q), c + tall * low, a + wide * (.46 + .4 * q), c + tall * high), deep - 4, "pane"))
        if o.kind in ("door", "double_door"):
            # The handle is on the side away from the hinge.
            start = (o.hinge == "start") if o.kind == "door" else a < w / 2 - 10
            x = d - 75 if start else a + 75
            out.append(face(box(x - 12, 950, x + 12, 1090), deep - 6, "pane"))
    if o.kind == "window" and from_outside and o.sill > 0:
        out.append(Face([[(p[0], p[1], q) for p, q in _sill(o, sign, z)]], n, "pane"))
    return out


def _sill(o: Opening, sign: int, z: float) -> list:
    """The sill below a window, standing out from the wall."""
    across = -40 / o.wall.thickness if sign == 1 else 1 + 40 / o.wall.thickness
    a, c = o.at(-50, across), o.at(o.width + 50, across)
    return [(a, z - 60), (c, z - 60), (c, z), (a, z)]


# ── elevations ───────────────────────────────────────────────────────────────

_HATCHES = [                 # what a finish is called → how it is drawn on a wall, and on a roof
    (r"BRICK", {"pattern": "BRICK", "scale": 0.3}, {"pattern": "LINE", "scale": 0.6}),
    (r"VERTICAL|UPRIGHT|BATTEN|STANDING.?SEAM|CORRUGATED|\bMETAL|ZINC|STEEL SHEET|PROFILED|SHEET METAL", {"pattern": "LINE", "scale": 0.8, "angle": 90},
     {"pattern": "LINE", "scale": 1.6, "angle": 90}),
    (r"STONE|RUBBLE|FLINT", {"pattern": "GRAVEL1", "scale": 0.5}, {"pattern": "LINE", "scale": 0.6}),
    (r"BLOCK|CMU", {"pattern": "BRICK", "scale": 0.6}, {"pattern": "LINE", "scale": 0.6}),
    (r"BOARD|CLAD|SIDING|TIMBER|WOOD|SHIPLAP|\bLOGS?\b|LARCH|CEDAR|SHAKE", {"pattern": "LINE", "scale": 0.5}, {"pattern": "LINE", "scale": 0.6}),
    (r"TILE|SLATE|SHINGLE", {"pattern": "LINE", "scale": 0.4}, {"pattern": "LINE", "scale": 0.6}),
]
_CONCRETE = {"pattern": "CONCRETE2", "scale": 0.5, "angle": _TILT}


def _finish(b: Building, part: str) -> tuple[str, dict | None]:
    """What covers the walls or the roof, and its hatch."""
    name = outer_finish(b, part)
    for words, wall, roof in _HATCHES:
        if re.search(words, name.upper()):
            hatch = roof if part == "roof" else wall
            return name.upper(), {**hatch, "angle": hatch.get("angle", 0) + _TILT, "color": 9}
    return name.upper(), None


def _elevation_lines(b: Building, way: str) -> dict:
    """One side of the building as it is seen: its lines, what covers it, and its size."""
    key = f"elevation {way}"
    if key in b.made:
        return b.made[key]
    view = _view_from(way)
    parts = _faces(b)
    above = [f for kind in ("walls", "roof", "caps", "foundation", "porch") for f in parts[kind]]
    above = beyond(above, (0, 0, 1), b.ground)
    for level in b.levels:
        for o in level.openings:
            if o.wall.kind == "exterior" and o.out and o.level.elevation + o.head > b.ground:
                n = (-o.along[1] * o.out, o.along[0] * o.out)
                if n[0] * view.ahead[0] + n[1] * view.ahead[1] < -0.3:
                    above += _infill(o, view)
    scene = Scene(above, view)
    lines = [line for line in visible_lines(scene) if max(line.a[1], line.b[1]) > b.ground + 1 or abs(line.a[1] - line.b[1]) > 1]
    us = [v for line in lines for v in (line.a[0], line.b[0])]
    found = {"lines": lines, "covered": {part: _covered(b, scene, part) for part in ("exterior", "roof")},
             "box": (min(us), b.ground, max(us), max(v for line in lines for v in (line.a[1], line.b[1]))),
             "levels": _levels_seen(b, [p[1] for line in lines for p in (line.a, line.b)])}
    b.made[key] = found
    return found


def _covered(b: Building, scene: Scene, part: str) -> list:
    """What can be seen of the walls, or of the roof, as shapes with holes: for their hatch."""
    kind = "roof" if part == "roof" else "walls"
    if _finish(b, part)[1] is None:
        return []
    out = []
    for k, face in enumerate(scene.faces):
        if face.kind != kind or (abs(face.normal[2]) > 0.05 if kind == "walls" else face.normal[2] < 0.1):
            continue
        mine = _page(scene.flat[k])
        if abs(loop_area(mine[0])) < 4e4:
            continue
        box = _bounds2(mine[0])
        hiding = [_nearer(scene, j, k, box) for j in range(len(scene.faces)) if j != k and scene.faces[j].kind != "pane"]
        out += [loops for loops in loops_of(without(flat(mine[0], mine[1:]), [h for h in hiding if h is not None])) if abs(loop_area(loops[0])) > 4e4]
    return out


def _page(loops: list) -> list:
    return [[(p[0], p[1]) for p in lp.tolist()] for lp in loops]


def _nearer(scene: Scene, j: int, k: int, box):
    """The part of face j that stands in front of face k, on the page."""
    x0, y0, x1, y1 = box
    p = scene.flat[j][0]
    x0, y0, x1, y1 = max(x0, p[:, 0].min()), max(y0, p[:, 1].min()), min(x1, p[:, 0].max()), min(y1, p[:, 1].max())
    if x1 - x0 < 1 or y1 - y0 < 1:
        return None
    a, c, d = (u - v for u, v in zip(scene.planes[j], scene.planes[k]))         # how much further away it is
    d += 3.0
    further = [a * x + c * y + d for x in (x0, x1) for y in (y0, y1)]
    if min(further) >= 0:
        return None
    loops = _page(scene.flat[j])
    shape = flat(loops[0], loops[1:])
    if max(further) < 0:
        return shape
    g = math.hypot(a, c)                                         # they cut through one another: only its near side
    nx, ny, far = a / g, c / g, 1e6
    x, y = -d / g * nx, -d / g * ny
    return shared(shape, flat([(x - ny * far, y + nx * far), (x + ny * far, y - nx * far), (x + (ny - nx) * far, y - (nx + ny) * far),
                               (x - (ny + nx) * far, y + (nx - ny) * far)]))


def _levels_seen(b: Building, heights) -> list[tuple[str, float]]:
    """The heights worth marking beside an elevation or a section. Lower roofs count where
    ``heights``, those of what the view shows, has them."""
    out = [("GROUND", b.ground)] if b.ground < -1 else []
    out += [(_called(level), level.elevation) for level in b.levels if not level.below_ground]
    top = b.levels[-1]
    step = 25.4 / 8 if b.imperial else 1.0
    ridge = step * round(max(p[2] for f in _faces(b)["roof"] + _faces(b)["caps"] for p in f.loops[0]) / step)
    flat_top = [r for r in b.roofs if r.level is top and r.kind == "flat"]
    if flat_top:
        out += [("ROOF", top.top + flat_top[0].thickness)] + ([("PARAPET", ridge)] if flat_top[0].parapet else [])
    else:
        out += [("EAVES", top.top), ("RIDGE" if any(r.kind != "shed" for r in b.roofs if r.level is top) else "TOP OF ROOF", ridge)]
    heights = np.asarray(heights, float)
    for r in b.roofs:
        if r.level is top or r.level.below_ground:
            continue
        high = max(p[2] for loops, _ in faces_of(r.shape) for p in loops[0])
        if not (np.abs(heights - high) < 2).any():
            continue
        lower = [("LOWER ROOF", r.level.top + r.thickness)] if r.kind == "flat" else [
            ("LOWER EAVES", r.level.top), ("TOP OF LOWER ROOF" if r.kind == "shed" else "LOWER RIDGE", step * round(high / step))]
        out += [(name, z) for name, z in lower if all(abs(z - other) > 1 for _, other in out)]
    return sorted(out, key=lambda item: item[1])


def _floor_zones(b: Building) -> list[tuple[float, float]]:
    """What lies between the ceiling of one floor and the next: (its underside, its top)."""
    return [(level.elevation + level.height, above.elevation) for level, above in zip(b.levels, b.levels[1:])]


def _draw_elevation(s: _Sheet, way: str, at: tuple[float, float], full: bool) -> str:
    """One elevation with its ground line at a place on the sheet. ``full``: on a sheet of its own."""
    b = s.b
    seen = _elevation_lines(b, way)
    dx, dy = at[0] - seen["box"][0], at[1] - b.ground
    x0, x1 = at[0], at[0] + seen["box"][2] - seen["box"][0]

    def move(p) -> tuple[float, float]:
        return p[0] + dx, p[1] + dy

    for part in ("roof", "exterior"):
        _, hatch = _finish(b, part)
        for loops in seen["covered"][part]:
            s.area([[move(p) for p in lp] for lp in loops], "SIDING" if part == "exterior" else "ROOFING", hatch, outline=False)
    for pen, layer, weight in ((OUTLINE, "ELEVATION OUTLINE", 0.5), (PROFILE, "ELEVATION PROFILE", 0.35), (EDGE, "ELEVATION", 0.25),
                               (FINE, "ELEVATION DETAIL", 0.13)):
        runs = chained([line for line in seen["lines"] if line.pen == pen])
        s.lines([[move(p) for p in run] for run in runs], layer, lineweight=weight, color=7)
    reach = 10 * s.mm
    s.lines([[(x0 - reach, at[1]), (x1 + reach, at[1])]], "GROUND")
    title = f"{compass(b, way).upper()} ELEVATION"
    for name, z in seen["levels"]:
        s.add("level_mark", at=s.at((x1, z + dy)), text=name, value=s.size(z), side="right")
    if full:
        _heights(s, [z for _, z in seen["levels"]] + [z for zone in _floor_zones(b) if zone[0] > 1 for z in zone], x0, dy)
    return title


def _heights(s: _Sheet, levels: list[float], x: float, dy: float = 0.0, deepest: float | None = None) -> None:
    """Up the left-hand side: from level to level, then the whole above the ground, and how deep the
    foundations go."""
    zs = sorted({round(z, 2) for z in levels})
    whole, least = (zs[0], zs[-1]), 5 * s.mm
    if len(zs) > 2 and zs[1] - zs[0] < least:
        zs = zs[1:]                                              # the step up from the ground: the marks give it
    zs = _spaced(zs, least, [tuple(round(z, 2) for z in zone) for zone in _floor_zones(s.b)])
    if len(zs) > 2 or len(zs) == 2 and zs[0] != whole[0]:
        s.add("dimension", type="chain", side="left", points=[s.at((x, z + dy)) for z in zs])
    if deepest is not None and whole[0] - deepest > least:
        s.add("dimension", type="vertical", side="left", **{"from": s.at((x, deepest + dy)), "to": s.at((x, whole[0] + dy))})
    s.add("dimension", type="vertical", side="left", **{"from": s.at((x, whole[0] + dy)), "to": s.at((x, whole[1] + dy))})


def _spaced(zs: list[float], least: float, zones: list) -> list[float]:
    """Heights without those too close to the one before for a number to fit between; the marks beside
    the view give those. A floor keeps its own size however thin: what is clear under it is worth knowing."""
    kept = {z for zone in zones for z in zone}
    out = zs[:1]
    for z in zs[1:]:
        if z - out[-1] >= least or z == zs[-1] or z in kept:
            while len(out) > 1 and z - out[-1] < least and out[-1] not in kept:
                out.pop()
            out.append(z)
    return out


def _finishes(b: Building) -> list[str]:
    """What the walls and the roofs are covered with, as notes."""
    walls = _finish(b, "exterior")[0]
    return ([f"WALLS: {walls}."] if walls else []) + _roof_finishes(b)


def _roof_finishes(b: Building) -> list[str]:
    """What each roof is covered with: the main one, then those that differ."""
    parts: dict[str, list[str]] = {}
    for name, finish, _, _ in _roofs_named(b):
        if finish:
            parts.setdefault(finish.upper(), []).append(name)
    if len(parts) == 1:
        return [f"ROOF: {next(iter(parts))}."]
    return [f"ROOF: {'; '.join(f'{finish} ON {_listed(names)}' for finish, names in parts.items())}."] if parts else []


def _roofs_named(b: Building) -> list[tuple[str, str, float, float]]:
    """Every roof: (its name, its finish, its pitch, its overhang), the main one first."""
    size = {id(r): area_of(flat(r.outline)) for r in b.roofs}
    main = max(b.roofs, key=lambda r: (r.level.index, size[id(r)]), default=None)
    out = []
    for r in sorted(b.roofs, key=lambda r: r is not main):
        under = [room.name for room in r.level.rooms if room.region and inside(_deep(room.region), [r.outline])]
        name = "MAIN ROOF" if r is main else under[0] if len(under) == 1 else "LOWER ROOF" if r.level is not main.level else "WING"
        out.append((name, r.finish, r.pitch, r.overhang))
    return list(dict.fromkeys(out + [(p.name, p.finish, p.pitch, b.usual("porch_over")) for p in b.porches if p.roof]))


def _listed(names: list[str]) -> str:
    names = list(dict.fromkeys(names))
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} AND {names[-1]}"


_ORDER = ("down", "right", "up", "left")                          # front, then round the building


def _elevations(s: _Sheet) -> str:
    b = s.b
    given = s.sheet.get("sides")
    if given is not None and (not isinstance(given, list) or not given):
        raise RecipeError("\"sides\" must be a list such as [\"front\", \"left\"]; leave it out for all four")
    ways = [side_of(b, w) for w in given] if given else list(_ORDER)
    boxes = [_elevation_lines(b, w)["box"] for w in ways]
    sizes = [(c[2] - c[0], c[3] - c[1]) for c in boxes]
    # Two abreast, or all in one column when that gives a larger scale: long low buildings on wide paper.
    plans = [[list(range(k, min(k + n, len(ways)))) for k in range(0, len(ways), n)] for n in (2, 1)]

    def room(rows: list) -> tuple[list[float], list[float]]:
        wide = [max(sizes[r[c]][0] for r in rows if c < len(r)) for c in range(max(map(len, rows)))]
        return wide, [max(sizes[k][1] for k in r) for r in rows]

    def needs(rows: list) -> tuple[float, float, float, float]:
        wide, tall = room(rows)
        return sum(wide), sum(tall), (len(wide) - 1) * _GAP[0] + _LEVELS, len(rows) * _GAP[1]

    def ratio(rows: list) -> float:
        w, h, beside, below = needs(rows)
        return max(w / max(s.paper[0] - 30 - beside, 1), h / max(s.paper[1] - 45 - below, 1))

    rows = min(plans, key=ratio)
    s.fit(*needs(rows))
    wide, tall = room(rows)
    # Views closer than this to one another are taken for one when dimensions and titles are placed.
    apart = 0.06 * max(sum(wide) + _GAP[0] * s.mm * len(wide), sum(tall) + _GAP[1] * s.mm * len(tall))
    gx, gy = max(_GAP[0] * s.mm, apart), max(_GAP[1] * s.mm, apart)
    y = 0.0
    for r, high in zip(reversed(rows), reversed(tall)):
        x = 0.0
        for k, across in zip(r, wide):
            title = _draw_elevation(s, ways[k], (x, y), False)
            s.add("view_title", text=title, number=str(_ORDER.index(ways[k]) + 1), under=s.at((x + sizes[k][0] / 2, y + sizes[k][1] * .3)))
            x += across + gx
        y += high + gy
    s.add("scale_bar")
    s.notes(_finishes(b))
    return "ELEVATIONS" if len(ways) > 1 else title


def _elevation(s: _Sheet) -> str:
    way = side_of(s.b, s.sheet.get("side", "front"))
    box = _elevation_lines(s.b, way)["box"]
    s.fit(box[2] - box[0], box[3] - box[1], beside=_LEVELS + 22)
    title = _draw_elevation(s, way, (0.0, s.b.ground), True)
    s.add("scale_bar")
    s.notes(_finishes(s.b))
    return title


# ── sections ─────────────────────────────────────────────────────────────────

def _section(s: _Sheet) -> str:
    b = s.b
    asked = {key: s.sheet[key] for key in ("axis", "at", "looking", "label") if s.sheet.get(key) is not None}
    known = next((c for c in b.sections if asked.get("label", c["label"]) == c["label"]), None)
    if "at" not in asked and known and asked.get("axis", known["axis"]) == known["axis"]:
        cut = {**known, **({"looking": asked["looking"]} if "looking" in asked else {})}
    else:
        cut = read_section(b, asked, "A")
        same = next((c for c in b.sections if c["axis"] == cut["axis"] and abs(c["at"] - cut["at"]) < 1), None)
        cut["label"] = asked.get("label") or (same["label"] if same else cut["label"])
    x, y = _WAYS[cut["looking"]]
    view = View((y, -x, 0), (0, 0, 1), (x, y, 0))                   # looking that way, right is to your right
    plane = (x, y, 0)
    at = cut["at"] * (x + y)
    parts = _faces(b)
    solid = {kind: _slice(b, kind, cut, view) for kind in ("walls", "inner", "floors", "ceilings", "roof", "caps", "foundation", "stairs", "porch")}
    walls = [lp for loops in loops_of(united([flat(q[0], q[1:]) for q in solid["walls"] + solid["inner"]])) for lp in [loops]] if solid["walls"] or solid["inner"] else []
    seen = [f for faces in parts.values() for f in faces]
    low = min(b.ground, b.levels[0].elevation if b.levels[0].below_ground else b.ground)
    behind = beyond(beyond(seen, plane, at + 0.5), (0, 0, 1), low)
    for level in b.levels:
        for o in level.openings:
            behind += beyond(_infill(o, view), plane, at + 1.0)
    # What is cut hides what is behind it.
    for kind, shapes in solid.items():
        for loops in shapes:
            p = np.array(view.right) * 1.0
            behind.append(Face([[tuple(p * q[0] + np.array(plane) * (at + 0.4) + np.array((0, 0, q[1]))) for q in lp] for lp in loops],
                               tuple(-v for v in plane), "cut"))
    lines = [line for line in visible_lines(Scene(behind, view)) if line.kind != "cut"]
    points = [p for shapes in solid.values() for loops in shapes for p in loops[0]] + [p for line in lines for p in (line.a, line.b)]
    u0, v0, u1, v1 = _bounds2(points)
    s.fit(u1 - u0, v1 - v0, beside=_LEVELS + 22 + 20, below=20)
    s.lines(chained([line for line in lines if line.pen == FINE]), "BEYOND DETAIL", lineweight=0.13, color=8)
    s.lines(chained([line for line in lines if line.pen != FINE]), "BEYOND", lineweight=0.18, color=7)
    _earth(s, solid["foundation"], cut, view, (u0, v0, u1, v1))
    if b.foundation.kind == "pier":                              # standing in the ground further back, so dashed
        deep = beyond(beyond(parts["foundation"], plane, at + 0.5), (0, 0, -1), -b.ground)
        below = [line for line in visible_lines(Scene(deep, view)) if min(line.a[1], line.b[1]) < b.ground - 1]
        s.lines(chained(below), "FOOTING", lineweight=0.18)
    layered, lines_, soft = _layers(b, cut, view, walls, solid)
    soft = [flat(shape) for shape in soft]
    for kind, shapes, fill in (("FOUNDATION CUT", solid["foundation"], _CONCRETE), ("FLOOR CUT", solid["floors"], {"pattern": "solid", "color": 253}),
                               ("CEILING CUT", solid["ceilings"], {"pattern": "solid", "color": 254}), ("STAIR CUT", solid["stairs"], {"pattern": "solid", "color": 253}),
                               ("PORCH CUT", solid["porch"], {"pattern": "solid", "color": 254}), ("WALL CUT", walls, {"pattern": "solid", "color": 252}),
                               ("ROOF CUT", solid["roof"] + solid["caps"], {"pattern": "solid", "color": 253})):
        if kind == "FLOOR CUT" and b.foundation.kind == "strip" and not b.levels[0].below_ground:
            ground = [q for q in shapes if max(p[1] for p in q[0]) < 1]
            for loops in ground:                                  # a floor on the ground is concrete too
                s.area(loops, "FOUNDATION CUT", _CONCRETE, color=7, lineweight=0.35, linetype="continuous")
            shapes = [q for q in shapes if q not in ground]
        for loops in shapes:
            style = {"color": 7, "lineweight": 0.5 if kind != "CEILING CUT" else 0.25, "linetype": "continuous"}
            if soft and kind in ("WALL CUT", "ROOF CUT"):        # insulation is left white
                for rest in loops_of(without(flat(loops[0], loops[1:]), soft)):
                    s.area(rest, kind, fill, outline=False)
                s.area(loops, kind, None, **style)
            else:
                s.area(loops, kind, fill, **style)
    s.lines(lines_, "LAYERS", lineweight=0.09, color=7)
    _cut_openings(s, cut, view)
    rails = _section_guards(s, cut, view, [loops for kind in ("walls", "inner", "floors", "ceilings", "roof") for loops in solid[kind]])
    webs = _trusses(s, cut, view)
    ground = [(u0 - 12 * s.mm, b.ground), (u1 + 12 * s.mm, b.ground)]
    feet = sorted((min(p[0] for p in q[0]), max(p[0] for p in q[0])) for q in walls if min(p[1] for p in q[0]) < b.ground_floor.elevation + 1) or [(u0, u1)]
    s.lines([[ground[0], (feet[0][0], b.ground)], [(feet[-1][1], b.ground), ground[1]]], "GROUND")
    drawn = [(*line.a, *line.b) for line in lines]
    drawn += [(*p, *q) for shapes in (walls, *solid.values()) for loops in shapes for lp in loops for p, q in zip(lp, lp[1:] + lp[:1])]
    drawn += [(*p, *q) for run in rails + webs for p, q in zip(run, run[1:])]
    drawn = np.array(drawn)
    names = _section_rooms(s, cut, view, drawn)
    _section_marks(s, cut, view, walls, (u0, v0, u1, v1), [p[1] for p in points])
    written = set()
    for at, text in layered:
        if text.startswith(("GROUND FLOOR", "FLOOR")):           # in a room, where there is space for it
            points = _into_a_room(s, cut, view, text, at, solid["floors"], drawn, names)
            if points:
                s.add("leader", points=[s.at(p) for p in points], text=text)
            elif text.startswith("GROUND"):
                continue                                         # it is with the notes
        if not text.startswith(("GROUND FLOOR", "FLOOR")) or not points:
            s.add("leader", at=s.at(at), text=text)
        written.add(text.split("\n")[0])
    s.add("scale_bar")
    s.notes(_build_ups(s, written) + ([_GUARD_NOTE[b.imperial].replace(" (DOUBLE LINE)", "")] if rails else []), "CONSTRUCTION")
    return f"SECTION {cut['label']}-{cut['label']}"


def _slice(b: Building, kind: str, cut: dict, view: View) -> list:
    """What the cutting plane goes through, on the page: shapes with holes."""
    model = solids(b)
    return _cut_through({"roof": [r.shape for r in b.roofs], "porch": model["porches"]}.get(kind) or model.get(kind) or [], cut, view)


def _cut_through(shapes: list, cut: dict, view: View) -> list:
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common

    from .building import _face3

    if not shapes:
        return []
    big, at = 1e6, cut["at"]
    corners = [(at, -big, -big), (at, big, -big), (at, big, big), (at, -big, big)] if cut["axis"] == "x" else [
        (-big, at, -big), (big, at, -big), (big, at, big), (-big, at, big)]
    out = []
    plane = _face3(corners)
    for shape in shapes:
        for loops, _ in faces_of(BRepAlgoAPI_Common(plane, shape).Shape()):
            page = [[(float(p[0]), float(p[1])) for p in view.flat(lp)] for lp in loops]
            page = [lp if (loop_area(lp) > 0) == (k == 0) else lp[::-1] for k, lp in enumerate(page)]
            if abs(loop_area(page[0])) > 50:
                out.append(page)
    return out


def _earth(s: _Sheet, foundation: list, cut: dict, view: View, box) -> None:
    """The ground, shown by a band of hatch under its surface."""
    b = s.b
    level = b.levels[0]
    u0, _, u1, _ = box
    deep = 4.5 * s.mm
    spans = _crossed(level.footprint, cut, view)
    inner = b.ground if b.foundation.kind in ("crawl", "pier") else level.elevation - level.slab
    bands = []
    at = u0 - 12 * s.mm
    for lo, hi in spans:
        bands += [(at, lo, b.ground), (lo, hi, inner)]
        at = hi
    bands.append((at, u1 + 12 * s.mm, b.ground))
    shape = united([flat(_corners((lo, top - deep, hi, top))) for lo, hi, top in bands if hi - lo > 1])
    if level.below_ground:
        walls = [flat(q[0], q[1:]) for q in _slice(b, "walls", cut, view)]
        sides = [flat(_corners((lo - deep, inner - deep, lo, b.ground))) for lo, _ in spans] + [flat(_corners((hi, inner - deep, hi + deep, b.ground))) for _, hi in spans]
        shape = without(united([shape, *sides]), walls)
    if foundation:
        shape = without(shape, [flat(q[0], q[1:]) for q in foundation])
    porch = [flat(q[0], q[1:]) for q in _slice(b, "porch", cut, view)]
    if porch:
        shape = without(shape, porch)
    for loops in loops_of(shape):
        s.area(loops, "EARTH", {"pattern": "EARTH", "scale": 0.45, "angle": _TILT, "color": 8}, outline=False)


def _crossed(face, cut: dict, view: View) -> list[tuple[float, float]]:
    """Where the cutting line runs through a flat shape: stretches across the page."""
    k = 0 if cut["axis"] == "x" else 1
    out = []
    for loops in loops_of(face):
        hits = []
        for loop in loops:
            for p, q in zip(loop, loop[1:] + loop[:1]):
                if (p[k] > cut["at"]) != (q[k] > cut["at"]):
                    t = (cut["at"] - p[k]) / (q[k] - p[k])
                    x, y = p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t
                    hits.append(x * view.right[0] + y * view.right[1])
        hits.sort()
        out += list(zip(hits[0::2], hits[1::2]))
    return sorted(out)


def _cut_openings(s: _Sheet, cut: dict, view: View) -> None:
    """Frames and glass where the cut goes through a window or a door."""
    k = 0 if cut["axis"] == "x" else 1
    frames, glass = [], []
    for level in s.b.levels:
        for o in level.openings:
            if abs(o.along[k]) < 0.7:
                continue
            along = (cut["at"] - o.at(0)[k]) / o.along[k]
            if not 0 < along < o.width:
                continue
            z = level.elevation + o.sill

            def across(deep: float) -> float:
                part = deep / o.wall.thickness if o.out != -1 else 1 - deep / o.wall.thickness
                x, y = o.at(along, part)
                return x * view.right[0] + y * view.right[1]

            for part, loops, near, far in joinery(o):
                hits = sorted(p[1] + (q[1] - p[1]) * (along - p[0]) / (q[0] - p[0]) for lp in loops for p, q in zip(lp, lp[1:] + lp[:1])
                              if (p[0] > along) != (q[0] > along))
                a, c = sorted((across(near), across(far)))
                (frames if part == "Frames" else glass).extend(_corners((a, z + lo, c, z + hi)) for lo, hi in zip(hits[0::2], hits[1::2]))
    for box in frames:
        s.area([box], "WINDOWS", {"pattern": "solid", "color": 7}, lineweight=0.18)
    s.lines(glass, "WINDOWS", closed=True, lineweight=0.18)


def _within(loops: list, p, d) -> list[tuple[float, float]]:
    """The stretches of the line p + t·d inside a shape with holes."""
    hits = []
    for lp in loops:
        for a, c in zip(lp, lp[1:] + lp[:1]):
            s0, s1 = ((q[0] - p[0]) * d[1] - (q[1] - p[1]) * d[0] for q in (a, c))
            if (s0 > 0) != (s1 > 0):
                t = s0 / (s0 - s1)
                x, y = a[0] + (c[0] - a[0]) * t, a[1] + (c[1] - a[1]) * t
                hits.append((x - p[0]) * d[0] + (y - p[1]) * d[1])
    hits.sort()
    return list(zip(hits[0::2], hits[1::2]))


_SOFT = re.compile(r"INSUL|BATT|WOOL|\bEPS\b|\bXPS\b|\bPIR\b|\bPUR\b|FOAM|CELLULOSE|\bR-?\d\d|CAVITY")


def _depths(b: Building, build: str, thick: float) -> list[tuple[str, float, float]]:
    """The layers of a build-up as (material, from, to), counted from its outside or its top; none
    when they aren't all given with their thickness, or don't add up to what is drawn."""
    layers = (b.constructions.get(build) or {"layers": []})["layers"]
    total = sum(t for _, t in layers)
    # Along its ridge a sloping roof is cut upright through: every layer is thicker by as much.
    seen = [thick] + [thick * math.cos(math.radians(r.pitch)) for r in b.roofs if build == "roof"]
    if not layers or not all(t for _, t in layers) or all(abs(total - t) > 0.1 * t for t in seen):
        return []
    out, at = [], 0.0
    for name, t in layers:
        out.append((name.upper(), at * thick / total, (at + t) * thick / total))
        at += t
    return out


def _layers(b: Building, cut: dict, view: View, walls: list, solid: dict) -> tuple[list, list, list]:
    """The layers of the walls, floors and roofs that are cut: a place on each kind and what it is
    made of, to be written beside it once; the lines between layers; and the shapes of insulation."""
    k = 0 if cut["axis"] == "x" else 1
    lines: list[list] = []
    soft: list[list] = []
    named: dict[str, list] = {}
    lowest = "floor" if b.foundation.kind in ("pier", "crawl") and "ground_floor" not in b.constructions else "ground_floor"
    for level in b.levels:
        above = [lp for q in b.levels[level.index + 1:level.index + 2] for loops in loops_of(q.footprint) for lp in loops]
        for wall in level.walls:
            for seg, (c, d) in ((seg, _mid(wall, seg)) for seg in wall.segments):
                if (c[k] > cut["at"]) == (d[k] > cut["at"]) or abs(d[k] - c[k]) < 0.7 * math.dist(c, d):
                    continue
                t = (cut["at"] - c[k]) / (d[k] - c[k])
                x, y = c[0] + (d[0] - c[0]) * t, c[1] + (d[1] - c[1]) * t
                middle = x * view.right[0] + y * view.right[1]
                ux, uy = _unit(c, d)
                half = wall.thickness / 2 + 60
                side = -uy * view.right[0] + ux * view.right[1]  # which way on the page the left of the wall is
                foot = [lp for loops in loops_of(level.footprint) for lp in loops]
                if wall.kind == "exterior" and inside((x - uy * half, y + ux * half), foot):
                    side = -side                                 # the rooms are on the left: its outside is on the right
                side = 1 if side > 0 else -1
                z0 = wall_foot(b, level) if wall.kind == "exterior" else level.elevation
                z1 = level.top if inside((x, y), above) or wall.kind == "interior" else level.top + 60000
                key = "OUTSIDE WALL" if wall.kind == "exterior" else "INSIDE WALL"
                for n, (name, d0, d1) in enumerate(_depths(b, wall.construction, wall.thickness)):
                    a, e = (middle + side * (wall.thickness / 2 - v) for v in (d0, d1))
                    for loops in walls:
                        spans = [(max(lo - 1e5, z0), min(hi - 1e5, z1)) for lo, hi in _within(loops, ((a + e) / 2, -1e5), (0, 1))]
                        for lo, hi in ((lo, hi) for lo, hi in spans if hi - lo > 5):
                            if _SOFT.search(name):
                                soft.append(_corners((min(a, e), lo, max(a, e), hi)))
                            if n:
                                tops = [(hi0 - 1e5) for lo0, hi0 in _within(loops, (a, -1e5), (0, 1)) if lo0 - 1e5 < hi - 1 and hi0 - 1e5 > lo + 1]
                                lines.append([(a, lo), (a, min(max(tops, default=hi), z1))])
                            if hi - lo > 600 and (key not in named or wall.kind == "exterior" and middle > named[key][0][0] and level is b.ground_floor):
                                named[key] = [(middle, lo + min((hi - lo) * .6, 1500)), wall.construction]
    for kind, build, key in (("floors", "floor", "FLOOR"), ("roof", "roof", "ROOF")):
        for loops in solid[kind]:
            for a, c in zip(loops[0], loops[0][1:] + loops[0][:1]):
                length = math.dist(a, c)
                ux, uy = (c[0] - a[0]) / max(length, 1e-9), (c[1] - a[1]) / max(length, 1e-9)
                if length < 600 or ux > -0.3:                    # going round counter-clockwise, its top runs to the left
                    continue
                ground = kind == "floors" and max(a[1], c[1]) < 1
                below = _within(loops, ((a[0] + c[0]) / 2, (a[1] + c[1]) / 2), (-uy, ux))
                thick = next((hi - lo for lo, hi in below if hi > 1 > lo - 1), 0.0)
                for n, (name, d0, d1) in enumerate(_depths(b, lowest if ground else build, thick) if thick else []):
                    for v in [d0] if n else []:
                        x, y = a[0] - uy * v, a[1] + ux * v
                        run = [(min(max(x + ux * t, min(a[0], c[0])), max(a[0], c[0])), t) for pair in _within(loops, (x, y), (ux, uy)) for t in pair]
                        lines += [[(p[0], y + (p[0] - x) * uy / ux), (q[0], y + (q[0] - x) * uy / ux)] for p, q in zip(run[0::2], run[1::2]) if abs(p[0] - q[0]) > 5]
                    if _SOFT.search(name) and kind == "roof":
                        past = thick * 2 if abs(uy) > .01 else 0.0       # on down to the edge of the eaves, which is cut upright
                        p, q = ((e[0] + ux * t, e[1] + uy * t) for e, t in ((a, -past if a[1] < c[1] else 0.0), (c, past if c[1] < a[1] else 0.0)))
                        band = [(p[0] - uy * d0, p[1] + ux * d0), (q[0] - uy * d0, q[1] + ux * d0), (q[0] - uy * d1, q[1] + ux * d1), (p[0] - uy * d1, p[1] + ux * d1)]
                        soft += [q[0] for q in loops_of(shared(flat(band), flat(loops[0], loops[1:])))]
                called = "GROUND FLOOR" if ground else key
                if length > named.get(called, [0, "", 0])[-1]:
                    named[called] = [((a[0] * .7 + c[0] * .3 - uy * thick * .5), (a[1] * .7 + c[1] * .3 + ux * thick * .5)), lowest if ground else build, length]
    out = []
    for key, spec in named.items():
        build = b.constructions.get(spec[1])
        if build and build["layers"]:
            out.append((spec[0], "\n".join([key, *_layer_words(b, build)])))
    return out, lines, soft


def _layer_words(b: Building, build: dict) -> list[str]:
    return [name.upper() + (f" {_thin(t, b)}" if t else "") for name, t in build["layers"]]


_RAIL, _GUARD = (900.0, 863.6), (1100.0, 914.4)                   # over the nosings of a flight, and round the edge of a floor


def _section_guards(s: _Sheet, cut: dict, view: View, shapes: list) -> list[list]:
    """Handrails up the flights the section shows, and the guards at the open edges of the floor they
    come up to, but for what is behind the ``shapes`` cut through. Gives the lines."""
    b = s.b
    k = 0 if cut["axis"] == "x" else 1
    ahead = view.ahead[k]
    runs: list[list] = []

    def page(p) -> float:
        return p[0] * view.right[0] + p[1] * view.right[1]

    def seen(level: Level, p) -> bool:
        """Whether nothing but open room lies between the cut and a point beyond it."""
        away = (p[k] - cut["at"]) * ahead
        if away < -1:
            return False
        steps = max(12, math.ceil(away / 45))                    # close enough that no partition falls between two
        spots = [(cut["at"] + (p[0] - cut["at"]) * t, p[1]) if k == 0 else (p[0], cut["at"] + (p[1] - cut["at"]) * t) for t in (np.arange(1, steps) / steps).tolist()]
        return away < 100 or all(any(inside(q, loops) for loops in level.regions) for q in spots)

    def draw(lines: list, hidden: list) -> None:
        runs.extend(piece for run in lines for piece in _not_behind(run, hidden))

    def rail(a, c) -> list:
        return [[(a[0], a[1] - off), (c[0], c[1] - off)] for off in (0.0, 50.0)]

    for level in b.levels:
        for stair in level.stairs:
            for a, c in zip(stair.path, stair.path[1:]):
                ux, uy = _unit(a, c)
                flight = [(poly, z) for poly, z in stair.treads if abs(-uy * (_centre(poly)[0] - a[0]) + ux * (_centre(poly)[1] - a[1])) < 5
                          and abs(max(ux * p[0] + uy * p[1] for p in poly) - min(ux * p[0] + uy * p[1] for p in poly) - stair.going) < 2]
                if len(flight) < 2 or abs(ux * view.right[0] + uy * view.right[1]) < 0.7:
                    continue
                depth = [p[k] * ahead for poly, _ in flight for p in poly]
                middle = _centre([_centre(poly) for poly, _ in flight])
                if max(depth) < cut["at"] * ahead + 1:
                    continue
                if min(depth) <= cut["at"] * ahead:
                    middle = (cut["at"], middle[1]) if k == 0 else (middle[0], cut["at"])
                behind = [[_corners((-1e7, lv.elevation - lv.slab, 1e7, lv.top))] for lv in b.levels[level.index:level.index + 2] if not seen(lv, middle)]
                flight.sort(key=lambda item: item[1])
                noses = [min((ux * p[0] + uy * p[1], p) for p in poly)[1] for poly, _ in (flight[0], flight[-1])]
                last = (noses[1][0] + ux * stair.going, noses[1][1] + uy * stair.going)
                z = level.elevation + _RAIL[b.imperial]
                foot, head = (page(noses[0]), z + flight[0][1]), (page(last), z + flight[-1][1] + stair.rise)
                draw(rail(foot, head) + [[foot, (foot[0], foot[1] - _RAIL[b.imperial] - stair.rise)], [head, (head[0], head[1] - _RAIL[b.imperial])]],
                     shapes + behind)
        if not level.index:
            continue
        for a, c, n in _guards(b, level) if b.levels[level.index - 1].stairs else []:
            if any(math.dist(m, a) < 1 for st in level.stairs for m in st.path):
                continue
            z, high = level.elevation, _GUARD[b.imperial]
            if (a[k] > cut["at"]) != (c[k] > cut["at"]) and abs(a[k] - c[k]) > 100:
                t = (cut["at"] - a[k]) / (c[k] - a[k])
                u = page((a[0] + (c[0] - a[0]) * t, a[1] + (c[1] - a[1]) * t))
                out = n[0] * view.right[0] + n[1] * view.right[1]
                runs.append([(u, z), (u, z + high), (u + out * 50, z + high), (u + out * 50, z)])
            elif abs(a[k] - c[k]) < 1 and seen(level, _centre([a, c])):
                ends = sorted((page(a), page(c)))
                draw(rail((ends[0], z + high), (ends[1], z + high))
                     + [[(ends[0], z + 100), (ends[1], z + 100)], [(ends[0], z), (ends[0], z + high)], [(ends[1], z), (ends[1], z + high)]], shapes)
    s.lines(runs, "GUARDS", lineweight=0.18, color=7)
    return runs


def _not_behind(run: list, shapes: list) -> list[list]:
    """The pieces of a straight line on the page that no shape in front of it covers."""
    (x0, y0), (x1, y1) = run
    dx, dy = x1 - x0, y1 - y0
    ts = {0.0, 1.0}
    for loops in shapes:
        for lp in loops:
            for (ax, ay), (bx, by) in zip(lp, lp[1:] + lp[:1]):
                turn = dx * (by - ay) - dy * (bx - ax)
                if abs(turn) < 1e-9:
                    continue
                t = ((ax - x0) * (by - ay) - (ay - y0) * (bx - ax)) / turn
                w = ((ax - x0) * dy - (ay - y0) * dx) / turn
                if 0 < t < 1 and 0 <= w <= 1:
                    ts.add(t)
    out: list[list] = []
    marks = sorted(ts)
    for t0, t1 in zip(marks, marks[1:]):
        if (t1 - t0) * math.hypot(dx, dy) < 1:
            continue
        m = (t0 + t1) / 2
        if not any(inside((x0 + dx * m, y0 + dy * m), loops) for loops in shapes):
            p, q = ((x0 + dx * t, y0 + dy * t) for t in (t0, t1))
            if out and math.dist(out[-1][1], p) < 2:
                out[-1][1] = q
            else:
                out.append([p, q])
    return out


def _trusses(s: _Sheet, cut: dict, view: View) -> list[list]:
    """The web of the trusses that hold up a gable roof, where the cut goes across its ridge."""
    b, out = s.b, []
    for r in b.roofs:
        if not r.trusses or r.ridge != cut["axis"]:
            continue
        for lo, hi in _crossed(flat(r.outline), cut, view):
            top = max((q[1] for loops in _cut_through([r.under], cut, view) for q in loops[0] if lo - 1 < q[0] < hi + 1), default=r.level.top)
            z, apex = r.level.top, ((lo + hi) / 2, top)
            for x0, x1 in ((lo, 1), (hi, -1)):
                third, quarter = (x0 + x1 * (hi - lo) / 3, z + 60), (x0 + x1 * (hi - lo) / 4, (z + top) / 2)
                out += [[quarter, third], [third, apex]]
        if out:
            s.add("leader", at=s.at(_centre(out[-1])), text="ROOF TRUSSES TO THEIR MAKER'S DESIGN")
    for a, c in out:
        ux, uy = _unit(a, c)
        s.area([[(a[0] - uy * 45, a[1] + ux * 45), (c[0] - uy * 45, c[1] + ux * 45), (c[0] + uy * 45, c[1] - ux * 45), (a[0] + uy * 45, a[1] - ux * 45)]],
               "TRUSSES", {"pattern": "solid", "color": 254}, color=7, lineweight=0.18)
    return out


def _into_a_room(s: _Sheet, cut: dict, view: View, text: str, at, floors: list, ends, names: list) -> list | None:
    """A pointer to a floor from a text in the room over or under it: its tip, its bend and its end.
    None if there is nowhere it covers nothing."""
    h, rows = s.letter, text.split("\n")
    w, tall = max(_wide(row) for row in rows) * h, h * (1 + 1.7 * (len(rows) - 1))
    leaves, best = _leaves_seen(s.b, cut, view), None
    for level in s.b.levels:
        if not level.elevation - level.slab - 1 < at[1] < level.top + 1000:
            continue
        for room in level.rooms:
            for lo, hi in _crossed(flat(room.region[0], room.region[1:]), cut, view) if room.region else []:
                low, high = level.elevation + tall / 2 + h * 1.4, level.top - tall / 2 - h * 1.4
                if hi - lo < w + h * 5 or high < low:
                    continue
                for y in np.linspace(low, high, 10).tolist():
                    for x in np.linspace(lo + h * 3.5, hi - w - h, 24).tolist():
                        box = (x - h * 3, y - tall / 2 - h * .8, x + w + h * .6, y + tall / 2 + h * .8)
                        tip = (x - h * 2.5, at[1])
                        cost = abs(y - at[1]) + abs(x - at[0]) * .2
                        if best and cost >= best[0] or not any(inside(tip, loops) for loops in floors):
                            continue
                        path = (tip[0] - h * .3, min(at[1] + h, y), x, max(at[1] - h, y)) if y < at[1] else (tip[0] - h * .3, level.elevation + h * .3, x, y)
                        if not _struck(ends, box) and not any(_touch(q, other) for q in (box, path) for other in leaves + names):
                            best = (cost, [tip, (x - h * 1.6, y), (x - h * .5, y)])
    return best[1] if best else None


def _section_rooms(s: _Sheet, cut: dict, view: View, ends) -> list[tuple]:
    """The names of the rooms the cut goes through, where they cover least. Gives their boxes."""
    leaves, names = _leaves_seen(s.b, cut, view), []
    for level in s.b.levels:
        for room in level.rooms:
            spans = _crossed(flat(room.region[0], room.region[1:]), cut, view) if room.region else []
            if not spans:
                continue
            lo, hi = max(spans, key=lambda v: v[1] - v[0])
            h = min(s.letter * 0.85, (hi - lo) * 0.9 / _wide(room.name))
            if h < s.letter * 0.45:
                continue
            best = None
            for size in (h, h * .8, h * .65):
                w = _wide(room.name) * size
                if size < s.letter * 0.45:
                    break
                for up in np.linspace(level.elevation + size * 1.2, level.elevation + level.height - size * 1.2, 15).tolist():
                    for x in np.linspace(lo + w / 2 + size * .4, hi - w / 2 - size * .4, 15).tolist():
                        box = (x - w / 2 - size * .4, up - size * .9, x + w / 2 + size * .4, up + size * .9)
                        struck = _struck(ends, box) + sum(_touch(box, leaf) for leaf in leaves)
                        cost = struck + abs(up - level.elevation - level.height * .5) / level.height + abs(x - (lo + hi) / 2) / (hi - lo) * .6 + (h - size) / h
                        if best is None or cost < best[0]:
                            best = (cost, x, up, size)
                if best[0] < 1.5:
                    break
            if best:
                _, x, up, size = best
                s.words(room.name, (x, up), size / s.letter)
                names.append((x - _wide(room.name) * size / 2, up - size * .6, x + _wide(room.name) * size / 2, up + size * .6))
    return names


def _leaves_seen(b: Building, cut: dict, view: View) -> list[tuple]:
    """The doors and windows beyond the cut that face it, as boxes on the page."""
    k, ahead = 0 if cut["axis"] == "x" else 1, view.ahead[0 if cut["axis"] == "x" else 1]
    out = []
    for level in b.levels:
        for o in level.openings:
            if o.kind != "opening" and abs(o.along[k]) < 0.3 and (o.middle[k] - cut["at"]) * ahead > 0:
                u = sorted(p[0] * view.right[0] + p[1] * view.right[1] for p in (o.at(0), o.at(o.width)))
                out.append((u[0], level.elevation + o.sill, u[1], level.elevation + o.head))
    return out


def _struck(ends, box) -> int:
    """How many of some lines, as rows of x, y, x, y, pass through a box."""
    ax, ay, bx, by = ends.T
    t0, t1 = np.zeros(len(ends)), np.ones(len(ends))
    for a, d, lo, hi in ((ax, bx - ax, box[0], box[2]), (ay, by - ay, box[1], box[3])):
        still = np.abs(d) < 1e-9
        with np.errstate(divide="ignore", invalid="ignore"):
            p, q = (lo - a) / d, (hi - a) / d
        t0 = np.where(still, t0, np.maximum(t0, np.minimum(p, q)))
        t1 = np.where(still, np.where((a > lo) & (a < hi), t1, -1.0), np.minimum(t1, np.maximum(p, q)))
    return int((t0 < t1 - 1e-9).sum())


def _section_marks(s: _Sheet, cut: dict, view: View, walls: list, box, heights: list) -> None:
    b = s.b
    u0, _, u1, _ = box
    levels = _levels_seen(b, heights)
    if b.levels[0].below_ground:
        levels.insert(0, (_called(b.levels[0]), b.levels[0].elevation))
    for name, z in levels:
        s.add("level_mark", at=s.at((u1, z)), text=name, value=s.size(z), side="right")
    floors = [z for level in b.levels for z in (level.elevation, level.elevation + level.height)]
    left = min(p[0] for q in walls for p in q[0]) if walls else u0
    _heights(s, [*(z for _, z in levels), *floors], left, deepest=min(z for _, z in footings(b)))
    # Across the bottom: the outside walls and the centres of the ones between.
    level = b.ground_floor
    k = 0 if cut["axis"] == "x" else 1
    spans = _crossed(level.footprint, cut, view)
    if spans:
        lo, hi = spans[0][0], spans[-1][1]
        inner = set()
        for wall in level.walls_of("interior"):
            for seg in wall.segments:
                c, d = _mid(wall, seg)
                if min(c[k], d[k]) - 60 < cut["at"] < max(c[k], d[k]) + 60 and abs(c[1 - k] - d[1 - k]) < 1:
                    inner.add(round(_measured_to(b, wall, c[1 - k], 1 - k) * view.right[1 - k], 1))
        base = b.ground - b.foundation.depth
        if inner:
            s.add("dimension", type="chain", side="bottom", points=[s.at((u, base)) for u in [lo, *sorted(v for v in inner if lo < v < hi), hi]])
        s.add("dimension", **{"from": s.at((lo, base)), "to": s.at((hi, base))}, type="horizontal", side="bottom")
    _pitch_marks(s, cut, view)


def _pitch_text(b: Building, pitch: float) -> str:
    return f"{12 * math.tan(math.radians(pitch)):.2g}:12" if b.imperial else f"{pitch:.3g}°"


def _pitch_marks(s: _Sheet, cut: dict, view: View) -> None:
    """The little triangle on a slope that gives its pitch."""
    b = s.b
    done = set()
    for r in b.roofs:
        if r.kind == "flat" or (r.level.index, r.pitch) in done:
            continue
        n_best = None
        for loops, n in faces_of(r.shape):
            tilt = n[0] * view.right[0] + n[1] * view.right[1]
            if n[2] < 0.1 or abs(tilt) < 0.05 or abs(n[0] * view.ahead[0] + n[1] * view.ahead[1]) > 0.05:
                continue
            hit = _crossed(flat([(p[0], p[1]) for p in loops[0]]), cut, view)
            for lo, hi in hit:
                if n_best is None or hi - lo > n_best[0]:
                    p = loops[0][0]
                    u = lo + (hi - lo) * 0.5
                    away = (u - (p[0] * view.right[0] + p[1] * view.right[1])) * tilt
                    n_best = (hi - lo, u, p[2] - away / n[2], tilt)
        if n_best is None:
            continue
        done.add((r.level.index, r.pitch))
        _, u, v, tilt = n_best
        steep = math.tan(math.radians(r.pitch))
        run = 9 * s.mm
        side = 1 if tilt > 0 else -1                             # the way it falls
        v += 5 * s.mm
        a, c = (u - side * run / 2, v + steep * run / 2), (u + side * run / 2, v - steep * run / 2)
        corner = (c[0], a[1])
        s.lines([[a, c, corner]], "SYMBOLS", closed=True, lineweight=0.18, color=7)
        if b.imperial:
            s.words("12", ((a[0] + corner[0]) / 2, a[1] + s.letter * .65), 0.7)
            s.words(f"{12 * steep:.2g}", (corner[0] + side * s.letter * .75, (c[1] + corner[1]) / 2), 0.7)
        else:
            s.words(f"{r.pitch:.3g}°", ((a[0] + corner[0]) / 2, a[1] + s.letter * .7), 0.8)


def _build_ups(s: _Sheet, shown: set) -> list[str]:
    """What walls, floors and roofs are made of, layer by layer, as notes: those not written beside them."""
    b = s.b
    names = {"exterior": "OUTSIDE WALLS", "interior": "INSIDE WALLS", "roof": "ROOF", "floor": "FLOORS", "ground_floor": "GROUND FLOOR"}
    out = []
    for key, spec in b.constructions.items():
        if not spec["layers"] or names.get(key, "").rstrip("S") in shown:
            continue
        parts = _layer_words(b, spec)
        total = f" ({_thin(spec['thickness'], b)})" if spec["thickness"] else ""
        out.append(f"{names.get(key, key.replace('_', ' ').upper())}{total}: {', '.join(parts)}.")
    f = b.foundation
    what = {"strip": "STRIP FOOTINGS", "slab": "CONCRETE SLAB WITH THICKENED EDGES", "crawl": "STRIP FOOTINGS, CRAWL SPACE ABOVE", "basement": "BASEMENT WALL FOOTINGS",
            "pier": "PAD FOOTINGS AND PIERS"}[f.kind]
    size = f"{_thin(f.width, b)} x {_thin(f.thickness, b)}"
    out.append(f"FOUNDATIONS: {what} {size}, UNDERSIDE {_thin(f.depth, b)} BELOW GROUND." if f.kind != "basement" else f"FOUNDATIONS: {what} {size}.")
    return out


def _thin(v: float, b: Building) -> str:
    """A thickness: 102, or 7 5/8"."""
    if not b.imperial:
        return f"{v:.4g}"
    eighths = round(v / 25.4 * 8)
    whole, part = divmod(eighths, 8)
    g = math.gcd(part, 8) if part else 1
    return (f"{whole}" if whole or not part else "") + (f"{' ' if whole else ''}{part // g}/{8 // g}" if part else "") + "\""


# ── roof plan ────────────────────────────────────────────────────────────────

def _roof_plan(s: _Sheet) -> str:
    b = s.b
    stories = [level for level in b.levels if not level.below_ground]
    roofs = united([flat(lp[0]) for r in b.roofs for lp in (_shadow(r) if not r.parapet else loops_of(r.level.footprint))])
    edge = [loops[0] for loops in loops_of(roofs)]
    walls = [loops[0] for loops in loops_of(united([level.footprint for level in stories]))]
    covered = [_bounds2(_porch_cover(b, p)) for p in b.porches if p.roof]
    box = _grown(_bounds2([p for lp in edge + walls + [_corners(c) for c in covered] for p in lp]), _GUTTER)
    marks = 28 if b.sections else 0
    s.fit(box[2] - box[0], box[3] - box[1], beside=26 + (marks if any(c["axis"] == "y" for c in b.sections) else 0),
          below=26 + (marks if any(c["axis"] == "x" for c in b.sections) else 0))
    parts = _faces(b)
    covers = [f for kind in ("roof", "caps", "walls", "porch") for f in parts[kind]]
    covers = [f for f in covers if f.kind != "porch" or max(p[2] for p in f.loops[0]) > b.ground_floor.elevation + 1500]
    lines = visible_lines(Scene(covers, _DOWN))
    for pens, weight in (((OUTLINE,), 0.5), ((PROFILE, EDGE), 0.3), ((FINE,), 0.18)):
        s.lines(chained([line for line in lines if line.pen in pens]), "ROOF LINES", lineweight=weight, color=7)
    if any(r.overhang for r in b.roofs):
        under = [level.footprint for level in stories if any(r.level is level for r in b.roofs)]
        s.lines([lp for foot in under for loops in loops_of(foot) for lp in loops[:1]], "HIDDEN WALLS", closed=True, linetype="hidden", lineweight=0.18)
    for r in b.roofs:
        _roof_labels(s, r)
        _gutters(s, _eaves_of(r), _shadow(r), [level.footprint for level in b.levels[r.level.index + 1:]]
                 + [flat(loops[0]) for q in b.roofs if q.level.index > r.level.index for loops in _shadow(q)]
                 + [flat(_porch_cover(b, p)) for p in b.porches if p.roof and (p.level.index > r.level.index or p.level is r.level
                                                                                and p.height > (under_eaves(b, p) or 1e9) + 1)])
    for p, c in zip((p for p in b.porches if p.roof), covered):
        way = _WAYS[porch_falls(b, p)]
        shown = loops_of(without(flat(_corners(c)), [roofs]))
        if shown:
            _fall(s, _centre(shown[0][0]), (float(way[0]), float(way[1])), min(min(p.size) * 0.5, 14 * s.mm), _pitch_text(b, p.pitch), 0.65)
            (x0, y0), (x1, y1) = _corners(c)[0], _corners(c)[2]
            edge_ = {"down": ((x0, y0), (x1, y0)), "up": ((x0, y1), (x1, y1)), "left": ((x0, y0), (x0, y1)), "right": ((x1, y0), (x1, y1))}[porch_falls(b, p)]
            _gutters(s, [edge_], [[_corners(c)]], [])
    _dimension_roof(s, edge, walls)
    _dimension_slanted(s, edge, _GUTTER)
    _section_lines(s, b.sections, box)
    s.add("north_arrow", angle=round(b.north, 3))
    s.add("scale_bar")
    main = b.roofs[0]
    notes = _roof_finishes(b) + _roof_slopes(s)
    if any(r.kind != "flat" for r in b.roofs) or covered:
        notes.append("GUTTERS ALONG THE EAVES (DOUBLE LINE) TO " + ("DOWNSPOUTS (DS)." if b.imperial else "DOWNPIPES (DP)."))
    if any(r.kind == "flat" for r in b.roofs):
        notes.append("FLAT ROOFS FALL TO ROOF DRAINS (RD)" + (", WITH OVERFLOWS THROUGH THE PARAPET." if main.parapet else "."))
    s.notes(notes)
    return "ROOF PLAN"


_GUTTER = 110.0            # mm


def _roof_slopes(s: _Sheet) -> list[str]:
    """Every slope there is and how far the eaves hang over, as notes."""
    b = s.b
    out = []
    for what, values in (("PITCH", [(name, _pitch_text(b, pitch)) for name, _, pitch, _ in _roofs_named(b)]),
                         ("EAVES OVERHANG", [(name, _thin(over, b) if b.imperial else s.long(over).upper()) for name, _, _, over in _roofs_named(b) if over])):
        parts: dict[str, list[str]] = {}
        for name, value in values:
            parts.setdefault(value, []).append(name)
        if len(parts) == 1:
            out.append(f"{what} {next(iter(parts))}.")
        elif parts:
            out.append(f"{what}: {', '.join(f'{_listed(names)} {value}' for value, names in parts.items())}.")
    return out


def _eaves_of(r: Roof) -> list[tuple]:
    return [(a[:2], c[:2]) for what, a, c in _roof_edges(r) if what == "eaves"]


def _gutters(s: _Sheet, eaves: list, ring: list, above: list) -> None:
    """Gutters along the eaves of one roof, with the downpipes: one at each end of a long run, and at
    least one on every gutter. ``above``: what hides parts of them."""
    ends = [p for e in eaves for p in e]
    strips, pipes = [], []
    for a, c in eaves:
        ux, uy = _unit(a, c)
        m = _centre([a, c])
        out = (-uy, ux) if not any(inside((m[0] - uy * 20, m[1] + ux * 20), loops) for loops in ring) else (uy, -ux)
        # On round the corner where another gutter meets it.
        d0, d1 = (_GUTTER if ends.count(p) > 1 else 0.0 for p in (a, c))
        p, q = (a[0] - ux * d0, a[1] - uy * d0), (c[0] + ux * d1, c[1] + uy * d1)
        strips.append(flat([p, q, (q[0] + out[0] * _GUTTER, q[1] + out[1] * _GUTTER), (p[0] + out[0] * _GUTTER, p[1] + out[1] * _GUTTER)]))
        length = math.dist(a, c)
        places = [((a[0] + ux * v + out[0] * _GUTTER / 2, a[1] + uy * v + out[1] * _GUTTER / 2), out) for v in
                  [length - min(350, length / 4), min(350, length / 4), *(length * t for t in (.9, .1, .8, .2, .7, .3, .6, .4, .5))]]
        pipes.append((length, places))
    if not strips:
        return
    left = loops_of(without(united(strips), above + [flat(lp[0]) for lp in ring]))
    s.lines([lp for loops in left for lp in loops], "GUTTERS", closed=True, lineweight=0.18, color=7)
    name, put = "DS" if s.b.imperial else "DP", []
    for loops in left:
        here = [(p, out) for length, places in sorted(pipes, key=lambda item: -item[0]) for p, out in (places[:2] if length > 2500 else []) if inside(p, loops)]
        here = here or [(p, out) for _, places in pipes for p, out in places if inside(p, loops)][:1]
        for (x, y), out in here:
            if any(math.dist((x, y), q) < 5000 and inside(q, loops) for q in put):
                continue                                         # the one round the corner does
            put.append((x, y))
            s.add("circle", center=s.at((x, y)), radius=s.size(max(40.0, 0.7 * s.mm)), layer="GUTTERS", color=7, hatch={"pattern": "solid", "color": 7})
            clear = max(40.0, 0.7 * s.mm) + 0.8 * s.mm
            s.words(name, (x + out[0] * (clear + _wide(name) * s.letter * .33), y + out[1] * (clear + s.letter * .33)), 0.65)


def _fall(s: _Sheet, at, way, length: float, text: str, size: float = 0.75) -> None:
    """An arrow down a slope, its pitch beside it."""
    half = length / 2
    tail, tip = (at[0] - way[0] * half, at[1] - way[1] * half), (at[0] + way[0] * half, at[1] + way[1] * half)
    head = min(3 * s.mm, length * 0.25)
    wings = [(tip[0] - way[0] * head + way[1] * head * d, tip[1] - way[1] * head - way[0] * head * d) for d in (0.3, -0.3)]
    s.lines([[tail, tip]], "SYMBOLS", lineweight=0.25, color=7)
    s.area([[tip, *wings]], "SYMBOLS", {"pattern": "solid", "color": 7}, lineweight=0.13)
    off = s.letter * size * 1.1
    if abs(way[1]) > abs(way[0]):
        s.words(text, (at[0] + off * .7, at[1]), size, "middle_left")
    else:
        s.words(text, (at[0], at[1] + off), size)


def _roof_edges(r: Roof) -> list[tuple[str, tuple, tuple]]:
    """Ridges, hips, valleys and eaves: (which, end, end)."""
    owners: dict[tuple, list] = {}
    for loops, n in faces_of(r.shape):
        for loop in loops:
            for p, q in zip(loop, loop[1:] + loop[:1]):
                a, c = tuple(round(v) for v in p), tuple(round(v) for v in q)
                if a != c:
                    owners.setdefault((min(a, c), max(a, c)), []).append((loop, n))
    out = []
    for (a, c), faces_ in owners.items():
        up = [(loop, n) for loop, n in faces_ if n[2] > 0.05]
        level = abs(a[2] - c[2]) < 2
        if len(up) == 2:
            (_, n1), (loop, n2) = up
            middle = [sum(p[k] for p in loop) / len(loop) - a[k] for k in range(3)]
            if abs(sum(x * y for x, y in zip(n1, n2))) > 0.9999:
                continue
            convex = sum(x * y for x, y in zip(n1, middle)) < 0
            out.append(("ridge" if level and convex else "hip" if convex else "valley", a, c))
        elif len(up) == 1 and level:
            low = min(p[2] for p in up[0][0])
            if a[2] - low < 3 and up[0][1][2] < 0.9999:
                out.append(("eaves", a, c))
    return out


def _roof_labels(s: _Sheet, r: Roof) -> None:
    b = s.b
    if r.kind == "flat":
        x0, y0, x1, y1 = _bounds2(r.outline)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        drains = [(x0 + (x1 - x0) * t, cy) for t in ((.25, .75) if x1 - x0 > 9000 else (.5,))]
        for x, y in drains:
            ring = 1.6 * s.mm
            s.add("circle", center=s.at((x, y)), radius=s.size(ring), layer="SYMBOLS", color=7)
            s.words("RD", (x + ring * 2.4, y - ring * 1.6), 0.65, "middle_left")
            for way in ((0, -1), (0, 1)):
                reach = (y1 - y0) / 2
                _fall(s, (x, cy - way[1] * reach * 0.55), (0.0, float(way[1])), reach * 0.45, f"1:{1 / max(math.tan(math.radians(r.pitch)), 1e-3):.0f}" if not b.imperial
                      else f"{_thin(304.8 * math.tan(math.radians(r.pitch)), b)} PER FT", 0.65)
        s.words("FLAT ROOF", (cx, cy + (0 if len(drains) > 1 else (y1 - y0) * .1)), 1.0)
        if r.parapet:
            s.words(f"PARAPET {s.height(next(z for name, z in _levels_seen(b, []) if name == 'PARAPET') if r.level is b.levels[-1] else r.level.top + r.thickness + r.parapet)}",
                    (cx, cy - s.letter * 1.6), 0.75)
        return
    arrows: list[tuple] = []
    for loops, n in faces_of(r.shape):
        if n[2] < 0.05 or n[2] > 0.9999:
            continue
        ring = [(p[0], p[1]) for p in loops[0]]
        if abs(loop_area(ring)) < 1.5e6:
            continue
        flat_n = math.hypot(n[0], n[1])
        way = (n[0] / flat_n, n[1] / flat_n)
        spot = _deep([ring])
        x0, y0, x1, y1 = _bounds2(ring)
        if abs(way[0]) < 0.01 and inside(((x0 + x1) / 2, spot[1]), [ring]):
            spot = ((x0 + x1) / 2, spot[1])
        elif abs(way[1]) < 0.01 and inside((spot[0], (y0 + y1) / 2), [ring]):
            spot = (spot[0], (y0 + y1) / 2)
        span = (y1 - y0) if abs(way[1]) > abs(way[0]) else (x1 - x0)
        clear = min(d for a, c in zip(ring, ring[1:] + ring[:1]) for w in (way, (-way[0], -way[1])) for d in [_hit(spot, w, a, c)] if d is not None and d > 0)
        long = min(span * 0.5, 22 * s.mm, clear * 1.7)
        _fall(s, spot, way, long, _pitch_text(b, r.pitch))
        arrows.append(_grown((*spot, *spot), long / 2 + s.letter))
    edges = _roof_edges(r)
    over = [loops[0] for level in b.levels[r.level.index + 1:] for loops in loops_of(level.footprint)]
    over += [loops[0] for q in b.roofs if q.level.index > r.level.index for loops in _shadow(q)]
    for what in ("ridge", "hip", "valley"):
        mine = sorted((e for e in edges if e[0] == what), key=lambda e: -math.dist(e[1], e[2]))
        mine = [e for e in mine if math.dist(e[1][:2], e[2][:2]) > _wide(what.upper()) * s.letter * 0.8]
        tries = []
        for _, a, c in mine:
            angle = math.degrees(math.atan2(c[1] - a[1], c[0] - a[0]))
            angle = angle - 180 if angle > 90.5 else angle + 180 if angle < -89.5 else angle
            up = (-math.sin(math.radians(angle)) * s.letter * 0.65, math.cos(math.radians(angle)) * s.letter * 0.65)

            def along(t: float) -> tuple[float, float]:
                return a[0] + (c[0] - a[0]) * t, a[1] + (c[1] - a[1]) * t

            # Not under a higher roof, nor on the arrows down the slopes.
            free = [t for t in np.linspace(0, 1, 41).tolist() if not any(inside(along(t), [ring]) for ring in over)] or [0.0, 1.0]
            for share in (.3, .5, .7) if what == "ridge" else (.5, .3, .7):
                x, y = along(free[0] + (free[-1] - free[0]) * share)
                tries.append((sum(_touch(_grown((x, y, x, y), s.letter), q) for q in arrows), len(tries), (x + up[0], y + up[1]), angle, a[2]))
        # Each ridge has its height; one hip and one valley say what the others are.
        for k in range(min(len(mine), 2) if what == "ridge" else min(len(mine), 1)):
            _, _, p, angle, z = min(tries[3 * k:3 * k + 3] if what == "ridge" else tries)
            s.words(f"RIDGE {s.height(s.whole(z))}" if what == "ridge" else what.upper(), p, 0.65, angle=round(angle, 2))


def _dimension_roof(s: _Sheet, roofs: list, walls: list) -> None:
    """The edge of the roof, the walls below and the whole, on two sides."""
    for side in ("bottom", "left"):
        k = 0 if side == "bottom" else 1
        front = _facing(roofs, side)
        below = _facing(walls, side)
        if not front:
            continue

        def point(v: float, face: float) -> list[float]:
            return s.at((v, face) if k == 0 else (face, v))

        stops = {round(v): (v, face) for lo, hi, face in front for v in (lo, hi)}
        for lo, hi, _ in below:
            for v in (lo, hi):
                if all(abs(v - key) > 5 for key in stops):
                    stops[round(v)] = (v, min(front, key=lambda f: 0 if f[0] <= v <= f[1] else min(abs(f[0] - v), abs(f[1] - v)))[2])
        if len(stops) > 2:
            s.add("dimension", type="chain", side=side, points=[point(*stops[v]) for v in sorted(stops)])
        s.add("dimension", **{"from": point(front[0][0], front[0][2]), "to": point(front[-1][1], front[-1][2])}, side=side,
              type="horizontal" if k == 0 else "vertical")


# ── foundation plan ──────────────────────────────────────────────────────────

def _foundation_plan(s: _Sheet) -> str:
    from .building import _foundation_wall

    b = s.b
    f, level = b.foundation, b.levels[0]
    feet = footings(b)
    x0, y0, x1, y1 = _bounds2([p for loops, _ in feet for p in loops[0]] + [p for loops in loops_of(level.footprint) for p in loops[0]])
    decks = [q for p in b.porches for q in deck_posts(b, p)] + [q for p in b.porches if p.level is level for q in (p.corner, (p.corner[0] + p.size[0], p.corner[1] + p.size[1]))]
    x0, y0, x1, y1 = _bounds2([(x0, y0), (x1, y1), *decks])
    marks = 28 if b.sections else 0
    s.fit(x1 - x0, y1 - y0, beside=40 + (marks if any(c["axis"] == "y" for c in b.sections) else 0),
          below=26 + (marks if any(c["axis"] == "x" for c in b.sections) else 0))
    s.lines([lp for loops, _ in feet for lp in loops], "FOOTING", closed=True)
    _deck_posts(s)
    inner = loops_of(without(level.footprint, [level.outer, *(flat(loops[0], loops[1:]) for loops, _ in feet)] if f.kind != "pier" else [level.outer]))
    if f.kind == "pier":
        spots = pier_spots(b)
        h = pier_half(b)
        for x, y in spots:
            s.area([_corners((x - h, y - h, x + h, y + h))], "PIERS", {"pattern": "solid", "color": 252}, color=7, lineweight=0.35)
        s.lines([lp for loops in loops_of(level.footprint) for lp in loops], "FLOOR EDGE", closed=True, lineweight=0.25, color=7)
        s.add("leader", at=s.at((spots[0][0] + f.width / 2, spots[0][1])), text=f"{len(spots)} PIERS ON PADS {_thin(f.width, b)} x {_thin(f.width, b)} x {_thin(f.thickness, b)} DEEP")
    else:
        runs = [[lp for lp in (_foundation_wall(w, f.wall) if w.kind == "exterior" and f.kind != "slab" else w.outline()) if lp]
                for w in level.walls if w.kind == "exterior" or w.bearing]
        gaps = _gaps_below(b) if f.kind != "basement" else []
        for loops in loops_of(without(united([flat(q[0], q[1:]) for q in runs]), [flat(q) for q in gaps])):
            s.area(loops, "FOUNDATION WALLS", {"pattern": "solid", "color": 253}, color=7, lineweight=0.5, linetype="continuous")
        s.lines(gaps, "FOUNDATION WALLS", closed=True, lineweight=0.18, color=7, linetype="continuous")
        main = max(feet, key=lambda q: abs(loop_area(q[0][0])))[0]
        # On the edge that faces right, a third of the way up it.
        a, c = max(zip(main[0], main[0][1:] + main[0][:1]), key=lambda e: min(e[1][1] - e[0][1], 2000) + (e[0][0] + e[1][0]) / 2)
        s.add("leader", at=s.at((a[0] + (c[0] - a[0]) * 0.35, a[1] + (c[1] - a[1]) * 0.35)), text=f"{'THICKENED EDGE' if f.kind == 'slab' else 'FOOTING'} {_thin(f.width, b)} WIDE x "
              f"{_thin(f.thickness if f.kind != 'slab' else f.depth, b)} {'BELOW GROUND' if f.kind == 'slab' else 'DEEP'}")
        _inner_footing_name(s, level)
    _porch_bases(s)
    inner.sort(key=lambda loops: -abs(loop_area(loops[0])))
    what = {"slab": "CONCRETE SLAB", "strip": "GROUND-BEARING SLAB", "basement": "BASEMENT SLAB", "crawl": "CRAWL SPACE", "pier": "RAISED FLOOR"}[f.kind]
    largest = abs(loop_area(inner[0][0])) if inner else 0
    for k, loops in enumerate(inner[:40]):
        if k and (abs(loop_area(loops[0])) < 1e6 or f.kind == "pier" and abs(loop_area(loops[0])) < largest * 0.5):
            continue
        rows = [what] + ([f"{_thin(level.slab, b)} THICK"] if f.kind != "crawl" else [f"{show(b.foundation.above_ground - level.slab, b.units).upper()} CLEAR BELOW FLOOR"]
                         if b.foundation.above_ground > level.slab else [])
        middle = _centre(_corners(_bounds2(loops[0])))
        # A bay too narrow for the words goes without them.
        pads = [(x - f.width / 2, y - f.width / 2, x + f.width / 2, y + f.width / 2) for x, y in (pier_spots(b) if f.kind == "pier" else [])]
        spot = middle if inside(middle, loops) else _deep(loops)
        if not _label(s, loops, rows + [f"TOP {s.height(level.elevation)}"], spot, 0.8, pads, must=k == 0) and "SLAB" in what:
            _label(s, loops, ["SLAB", *rows[1:]], spot, 0.7, must=False)
    _dimension_foundation(s, level, feet)
    _dimension_slanted(s, [loops[0] for loops in loops_of(level.footprint)], f.width / 2)
    _section_lines(s, b.sections, (x0, y0, x1, y1))
    s.add("north_arrow", angle=round(b.north, 3))
    s.add("scale_bar")
    under = min(z for _, z in feet)
    notes = [f"UNDERSIDE OF FOOTINGS {s.height(under)}" + ("" if f.kind == "basement" else f", {s.long(f.depth).upper()} BELOW FINISHED GROUND") + ".",
             f"FINISHED GROUND {s.height(b.ground)}. FLOOR LEVEL {s.height(b.ground_floor.elevation)}.",
             "FOOTING SIZES AND DEPTHS TO BE CONFIRMED FOR THE SOIL FOUND ON SITE."]
    if f.kind != "pier":
        bearing = any(w.bearing for w in level.walls_of("interior"))
        notes.append("DIMENSIONS ARE TO THE OUTSIDE FACES OF THE WALLS" + (f" AND THE CENTRES OF INSIDE ONES{_in_line(b, level)}." if bearing else "."))
        if f.kind != "basement" and _gaps_below(b):
            notes.append(f"WHERE THE WALL IS SHOWN OPEN, AT THE {'OVERHEAD DOORS' if b.imperial else 'GARAGE DOORS'}"
                         f"{' AND OTHER WAYS IN' if any(o.kind != 'garage_door' for o in _ways_below(b)) else ''}, IT STOPS LOWER AND THE FLOOR RUNS OUT OVER IT.")
    posts = [p.name for p in b.porches if p.level is level and p.roof and not deck_posts(b, p) and porch_pads(b, p)]
    if posts:
        notes.append(f"ROOF POSTS OF {_listed(posts)} ON PADS {_thin(b.usual('porch_pad'), b)} SQUARE x {_thin(f.thickness, b)} DEEP.")
    if f.kind == "pier":
        notes.insert(1, f"THE OUTER PIERS STAND FLUSH WITH THE OUTSIDE OF THE WALLS: THEIR CENTRES ARE {_thin(pier_half(b), b)} IN FROM IT.")
    s.notes(notes + ([f.note.upper()] if f.note else []))
    return "FOUNDATION PLAN"


def _ways_below(b: Building) -> list[Opening]:
    """The doors the wall of the foundation is lowered for: those a car drives in by, and any that stands in a curb."""
    level = b.levels[0]
    curb = wall_foot(b, level) > level.elevation + 1
    return [o for o in level.openings if o.out and (o.kind == "garage_door" or curb and o.kind in DOORS + ("opening",))]


def _gaps_below(b: Building) -> list[list]:
    return [[o.at(v, across) for v, across in ((0, 0.0), (o.width, 0.0), (o.width, 1.0), (0, 1.0))] for o in _ways_below(b)]


def _inner_footing_name(s: _Sheet, level: Level) -> None:
    """The size of the footings under the inside walls, pointed to once."""
    b = s.b
    wide = inner_footing(b)
    runs = [(w, *_mid(w, seg)) for w in level.walls_of("interior") if w.bearing for seg in w.segments]
    if not runs or b.foundation.kind == "slab" or wide > b.foundation.width - 1:
        return
    w, c, d = max(runs, key=lambda run: math.dist(*run[1:]))
    ux, uy = _unit(c, d)
    off = max(wide, w.thickness) / 2
    s.add("leader", at=s.at((c[0] + (d[0] - c[0]) * .3 + uy * off, c[1] + (d[1] - c[1]) * .3 - ux * off)),
          text=f"INSIDE FOOTING {_thin(wide, b)} WIDE x {_thin(b.foundation.thickness, b)} DEEP")


def _porch_bases(s: _Sheet) -> None:
    """The slab of each porch or terrace, and the pads under the posts of its roof, with their places."""
    b = s.b
    level = b.levels[0]
    half = b.usual("porch_pad") / 2
    for p in b.porches:
        if p.level is not level or deck_posts(b, p):
            continue
        box = _corners((*p.corner, p.corner[0] + p.size[0], p.corner[1] + p.size[1]))
        pads = porch_pads(b, p)
        for loops in loops_of(without(flat(box), [level.footprint])):
            s.area(loops, "PORCH SLAB", lineweight=0.25, color=7)
            _label(s, loops, [f"{p.name} SLAB", f"TOP {s.height(level.elevation - p.drop)}"], _centre(box), 0.7,
                   [_grown((*q, *q), half) for q in pads], must=False)
        if not pads:
            continue
        s.lines([_corners(_grown((*q, *q), half)) for q in pads], "FOOTING", closed=True)
        for q in pads:
            s.area([_corners(_grown((*q, *q), 60))], "PIERS", {"pattern": "solid", "color": 252}, color=7, lineweight=0.25)
        way = porch_falls(b, p)
        k = 0 if way in ("up", "down") else 1
        row = sorted(pads, key=lambda q: q[k])
        front = _facing([lp for loops in loops_of(level.footprint) for lp in loops[:1]], {"down": "bottom", "up": "top", "left": "left", "right": "right"}[way])
        if not front:
            continue
        corner = (front[0][0], front[0][2]) if k == 0 else (front[0][2], front[0][0])
        s.add("dimension", type="chain", side={"down": "bottom", "up": "top", "left": "left", "right": "right"}[way], points=[s.at(q) for q in [corner, *row]])
        wall = min((f for f in front if f[0] - 1 <= row[-1][k] <= f[1] + 1), key=lambda f: f[0], default=front[-1])[2]
        last = row[-1]
        base = (last[0], wall) if k == 0 else (wall, last[1])
        if math.dist(base, last) > 300:
            # Stood off past the pad, on the side away from the others.
            s.add("dimension", type="vertical" if k == 0 else "horizontal", **{"from": s.at(base), "to": s.at(last)},
                  offset=s.size(half + 5 * s.mm))


def _deck_posts(s: _Sheet) -> None:
    """The posts of each deck on their pads, how far apart they are and how far from the building."""
    b = s.b
    for p in b.porches:
        posts = deck_posts(b, p)
        if not posts:
            continue
        s.lines([_corners(_grown((*q, *q), 150)) for q in posts], "FOOTING", closed=True)
        for q in posts:
            s.area([_corners(_grown((*q, *q), 50))], "PIERS", {"pattern": "solid", "color": 252}, color=7, lineweight=0.25)
        k = 0 if porch_falls(b, p) in ("up", "down") else 1       # the way the rows run
        row = sorted(q for q in posts if abs(q[1 - k] - posts[0][1 - k]) < 1)
        gaps = {s.long(v[k] - u[k]).replace(" mm", "") for u, v in zip(row, row[1:])}
        apart = f" AT {gaps.pop().upper()} CENTRES" if len(gaps) == 1 else ""
        text = f"{p.name}: {len(posts)} POSTS{apart} ON PADS {_thin(300, b)} SQUARE"
        s.add("leader", at=s.at((row[-1][0] + 150 * (1 - k), row[-1][1] + 150 * k)), text=re.sub("CENTRE", "CENTER", text) if b.imperial else text)


def _dimension_foundation(s: _Sheet, level: Level, feet: list) -> None:
    b = s.b
    if b.foundation.kind == "pier":
        spots = pier_spots(b)
        x0, y0, x1, y1 = _bounds2([p for loops in loops_of(level.footprint) for p in loops[0]])
        xs, ys = sorted({round(p[0], 1) for p in spots}), sorted({round(p[1], 1) for p in spots})
        s.add("dimension", type="chain", side="bottom", points=[s.at((x, min(p[1] for p in spots if abs(p[0] - x) < 1))) for x in xs])
        s.add("dimension", type="chain", side="left", points=[s.at((min(p[0] for p in spots if abs(p[1] - y) < 1), y)) for y in ys])
        s.add("dimension", **{"from": s.at((x0, y0)), "to": s.at((x1, y0))}, side="bottom")
        s.add("dimension", **{"from": s.at((x0, y0)), "to": s.at((x0, y1))}, side="left")
        for p in b.porches:                                      # how far out the posts of a deck stand
            way, posts = porch_falls(b, p), deck_posts(b, p)
            if posts:
                k = 1 if way in ("up", "down") else 0
                far = max(posts, key=lambda q: (q[k] if way in ("up", "right") else -q[k], q[1 - k]))
                wall = {"down": y0, "up": y1, "left": x0, "right": x1}[way]
                s.add("dimension", side="right" if k else "bottom", type="vertical" if k else "horizontal",
                      **{"from": s.at((x1, wall) if k else (wall, y0)), "to": s.at(far)})
        return
    outline = [lp for loops in loops_of(level.footprint) for lp in loops[:1]]
    walls = [w for w in level.walls_of("interior") if w.bearing]
    for side in ("bottom", "left", "top", "right"):
        k = 0 if side in ("top", "bottom") else 1
        front = _facing(outline, side)
        main = side in ("bottom", "left")
        if not front or not main and len(front) < 2:
            continue

        def point(v: float, face: float) -> list[float]:
            return s.at((v, face) if k == 0 else (face, v))

        stops = {round(v): (v, face) for lo, hi, face in front for v in (lo, hi)}
        lo, hi = front[0][0], front[-1][1]
        if main:
            for w in walls:
                for seg in w.segments:
                    c, d = _mid(w, seg)
                    v = _measured_to(b, w, c[k], k)
                    if abs(c[k] - d[k]) < 1 and lo < v < hi and all(abs(v - other) > 5 for other, _ in stops.values()):
                        stops[round(v)] = (v, front[0][2])
        if len(stops) > 2:
            s.add("dimension", type="chain", side=side, points=[point(*stops[v]) for v in sorted(stops)])
        if main:
            s.add("dimension", **{"from": point(lo, front[0][2]), "to": point(hi, front[-1][2])}, side=side, type="horizontal" if k == 0 else "vertical")


# ── electrical plan ──────────────────────────────────────────────────────────

_FIXTURE_NAMES = {"light": "CEILING LIGHT", "downlight": "RECESSED DOWNLIGHT", "wall_light": "WALL LIGHT", "switch": "LIGHT SWITCH",
                  "socket": "DOUBLE SOCKET", "data": "DATA / TELEPHONE OUTLET", "tv": "TV OUTLET", "cooker": "COOKER OUTLET", "fan": "EXTRACT FAN",
                  "smoke_alarm": "SMOKE ALARM", "heat_alarm": "HEAT ALARM", "panel": "DISTRIBUTION BOARD", "outdoor_light": "OUTDOOR LIGHT"}


def _electrical_plan(s: _Sheet) -> str:
    b = s.b
    level = b.level(s.sheet.get("level"))
    fixtures, circuits = _fixtures(b, level, s.warnings)
    kinds = [k for k in _FIXTURE_NAMES if any(f[0] == k for f in fixtures)]
    x0, y0, x1, y1 = _bounds2([p for loops in loops_of(level.footprint) for p in loops[0]])
    legend = 14 + 80                                              # paper mm: its gap and its width
    s.fit(x1 - x0, y1 - y0, beside=legend + 6, below=8)
    _walls(s, level)
    boxes = _stairs(s, level)
    wires = [_bow(a, c, level) for a, c in circuits]
    _room_labels_quiet(s, level, fixtures, wires, boxes)
    s.lines(wires, "WIRING", lineweight=0.13)
    lines, fills, letters = [], [], []
    for kind, at, way in fixtures:
        _fixture(s, kind, at, way, lines, fills, letters)
    s.lines(lines, "ELECTRICAL", lineweight=0.3, color=7)
    for shape in fills:
        s.area([shape], "ELECTRICAL", {"pattern": "solid", "color": 7}, lineweight=0.13, color=7)
    for text, at, size in letters:
        s.words(text, at, size)
    # The legend: every symbol used, its name and how many there are.
    left, top = x1 + 14 * s.mm, y1
    row = 8.5 * s.mm
    lines, fills, letters = [], [], []
    s.words("LEGEND", (left, top - row * .4), 1.0, "middle_left")
    for n, kind in enumerate(kinds, start=1):
        y = top - row * (n + .5)
        _fixture(s, kind, (left + 4.5 * s.mm, y - (2.6 if kind in ("cooker", "tv") else 1.5 if kind in _ON_WALL else 0) * s.mm), (0.0, 1.0), lines, fills, letters)
        count = sum(f[0] == kind for f in fixtures)
        s.words(f"{_fixture_name(b, kind)}  ({count})", (left + 12 * s.mm, y), 0.8, "middle_left")
    s.lines(lines, "ELECTRICAL", lineweight=0.3, color=7)
    for shape in fills:
        s.area([shape], "ELECTRICAL", {"pattern": "solid", "color": 7}, lineweight=0.13, color=7)
    for text, at, size in letters:
        s.words(text, at, size)
    s.lines([_corners((left - 3 * s.mm, top - row * (len(kinds) + 1.2), left + 79 * s.mm, top + 1.5 * s.mm))], "SYMBOLS", closed=True, lineweight=0.35, color=7)
    s.add("north_arrow", angle=round(b.north, 3))
    s.add("scale_bar")
    s.notes(["RECEPTACLES 15 IN AND SWITCHES 48 IN ABOVE THE FLOOR UNLESS NOTED." if b.imperial else
             "SOCKETS 450 MM AND SWITCHES 1200 MM ABOVE THE FLOOR UNLESS NOTED; OVER WORKTOPS, 150 MM ABOVE THEM.",
             f"POSITIONS ARE INDICATIVE. CIRCUITS, PROTECTION AND {'GROUNDING' if b.imperial else 'EARTHING'} BY THE ELECTRICIAN, TO THE LOCAL CODE."])
    return f"{_called(level)} ELECTRICAL PLAN"


def _fixture_name(b: Building, kind: str) -> str:
    us = {"socket": "DUPLEX RECEPTACLE", "cooker": "RANGE RECEPTACLE", "panel": "ELECTRICAL PANEL", "fan": "EXHAUST FAN"}
    return us.get(kind, _FIXTURE_NAMES[kind]) if b.imperial else _FIXTURE_NAMES[kind]


def _room_labels_quiet(s: _Sheet, level: Level, fixtures: list, wires: list, boxes: list) -> None:
    """Names only, small, clear of the lights and their wires."""
    r = 3.2 * s.mm
    taken = [_grown((*p, *p), r) for _, p, _ in fixtures] + [_stair_box(st) for st in _stairs_on(s.b, level)] + boxes
    taken += [_bounds2(pair) for run in wires for pair in zip(run, run[1:])]
    swept = _swept(level)
    for room in level.rooms:
        x, y = _deep(room.region) if room.region else room.at
        _label(s, room.region, [room.name], (x, y - 6 * s.mm), 0.75, taken, swept)


_ON_WALL = {"switch", "socket", "data", "tv", "cooker", "wall_light", "panel", "outdoor_light"}


def _circle(x: float, y: float, r: float, s: _Sheet) -> list:
    return [(x + r, y), {"to": s.at((x - r, y)), "through": s.at((x, y + r))}, {"to": s.at((x + r, y)), "through": s.at((x, y - r))}]


def _fixture(s: _Sheet, kind: str, at, way, lines: list, fills: list, letters: list) -> None:
    """One symbol. On a wall ``at`` is its face and ``way`` points into the room."""
    m = s.mm
    (x, y), (wx, wy) = at, way
    tx, ty = -wy, wx                                              # along the wall

    def P(along: float, out: float) -> tuple[float, float]:
        return x + (tx * along + wx * out) * m, y + (ty * along + wy * out) * m

    if kind in ("light", "downlight"):
        r = (1.9 if kind == "light" else 1.3) * m
        lines.append(_circle(x, y, r, s))
        d = r * (0.7071 if kind == "light" else 0.0)
        if kind == "light":
            lines += [[(x - d, y - d), (x + d, y + d)], [(x - d, y + d), (x + d, y - d)]]
        else:
            fills.append(_corners((x - r * .35, y - r * .35, x + r * .35, y + r * .35)))
    elif kind in ("wall_light", "outdoor_light"):
        c = P(0, 1.7)
        lines += [_circle(*c, 1.7 * m, s), [P(-1.2, 0.5), P(1.2, 2.9)], [P(-1.2, 2.9), P(1.2, 0.5)]]
        if kind == "outdoor_light":
            lines.append([P(-2.2, 0), P(2.2, 0)])
    elif kind == "switch":
        fills.append([P(.75 * math.cos(t * math.pi / 4), .75 + .75 * math.sin(t * math.pi / 4)) for t in range(8)])
        lines.append([P(0, .75), P(2.1, 2.9), P(2.9, 2.2)])
    elif kind in ("socket", "cooker"):
        lines.append([P(-1.7, 1.9), {"to": s.at(P(1.7, 1.9)), "through": s.at(P(0, .2))}, P(-1.7, 1.9)])
        lines += [[P(0, 0), P(0, .2)], [P(-.6, 1.9), P(-.6, 3.0)], [P(.6, 1.9), P(.6, 3.0)]]
        if kind == "cooker":
            letters.append(("C", P(0, 4.4), 0.6))
    elif kind in ("data", "tv"):
        lines.append([P(-1.6, 0), P(1.6, 0), P(0, 2.6), P(-1.6, 0)])
        if kind == "tv":
            letters.append(("TV", P(0, 4.2), 0.6))
        else:
            fills.append([P(-1.6, 0), P(1.6, 0), P(0, 2.6)])
    elif kind == "panel":
        fills.append([P(-3, 0), P(3, 0), P(3, 1.1), P(-3, 1.1)])
        lines.append([P(-3, 0), P(3, 0), P(3, 2.2), P(-3, 2.2), P(-3, 0)])
    else:
        lines.append(_circle(x, y, 2.1 * m, s))
        letters.append(({"fan": "F", "smoke_alarm": "S", "heat_alarm": "H"}[kind], (x, y), 0.75))


def _bow(a, c, level: Level) -> list:
    """A switch's wire on the plan: a shallow curve, so it isn't taken for a wall, to the side where
    it stays in the room."""
    mx, my = (a[0] + c[0]) / 2, (a[1] + c[1]) / 2
    dx, dy = c[0] - a[0], c[1] - a[1]
    curves = []
    for lean in (0.14, -0.14, 0.05):
        bend = (mx - dy * lean, my + dx * lean)
        # The same curve as short straight lines: an arc through points nearly in line can't be drawn.
        curves.append([((1 - t) ** 2 * a[0] + 2 * t * (1 - t) * (2 * bend[0] - mx) + t * t * c[0],
                        (1 - t) ** 2 * a[1] + 2 * t * (1 - t) * (2 * bend[1] - my) + t * t * c[1]) for t in [k / 12 for k in range(13)]])
    return min(curves, key=lambda run: sum(not any(inside(p, loops) for loops in level.regions) for p in run[1:-1]))


def _fixtures(b: Building, level: Level, warnings: list | None = None) -> tuple[list[tuple], list[tuple]]:
    """(kind, place, the way it faces) for every fixture, and the wires from switches to lights."""
    out, warnings = _placed(b, level) if level.automatic else [], warnings if warnings is not None else []
    rule = list(out)
    for f in level.electrical:
        _change(b, level, out, rule, f, warnings)
    circuits: list[tuple] = []
    for room in level.rooms:
        lights = [p for kind, p, way in out if kind in ("light", "downlight", "wall_light") and room.region
                  and inside((p[0] + way[0] * 60, p[1] + way[1] * 60) if kind == "wall_light" else p, room.region)]
        switches = [(p[0] + way[0] * 60, p[1] + way[1] * 60) for kind, p, way in out if kind == "switch"]
        switches = [p for p in switches if room.region and inside(p, room.region)]
        if lights and switches:
            chain = _in_turn(lights, switches[0])
            circuits += list(zip([switches[0], *chain], chain))
            circuits += [(p, min(chain, key=lambda q: math.dist(p, q))) for p in switches[1:]]
        elif lights:
            warnings.append(f"{level.name}: the lights in {room.name} have no switch: give it one with {{\"type\": \"switch\", \"at\": [x, y]}}, beside its door.")
    return out, circuits


def _placed(b: Building, level: Level) -> list[tuple]:
    """What an electrician would expect to find on a level."""
    out: list[tuple] = []
    for room in level.rooms:
        out += _usual_fixtures(b, level, room)
    out += [("outdoor_light", p, way) for p, way in _outside_doors(level)]
    panel = _panel_place(b, level, out) if level is b.ground_floor else None
    return out + ([("panel", *panel)] if panel else [])


def _change(b: Building, level: Level, out: list, rule: list, f: dict, warnings: list) -> None:
    """One item of a level's "electrical" worked into the fixtures there are. ``rule``: those that
    were placed by rule, which make way for one that is given its place."""
    kind = f["type"]
    if "from" in f or f["remove"] and "at" in f:
        near = f.get("from", f.get("at"))
        mine = [q for q in out if q[0] == kind]
        if not mine:
            warnings.append(f"{level.name}: there is no {kind.replace('_', ' ')} here to {'remove' if f['remove'] else 'move'}.")
            return
        least = min(math.dist(q[1], near) for q in mine)         # of two back to back on a wall, the one on the side it goes to
        here = _side_of_wall(level, f["at"])
        out.remove(min((q for q in mine if math.dist(q[1], near) < least + 400),
                       key=lambda q: (here is None or _side_of_wall(level, (q[1][0] + q[2][0] * 60, q[1][1] + q[2][1] * 60)) != here, math.dist(q[1], near))))
        if f["remove"]:
            return
    if "at" in f:
        if kind == "panel":                                      # there is one: this is its place
            out[:] = [q for q in out if q[0] != "panel"]
        at, way = _to_wall(level, f["at"], kind == "outdoor_light") if kind in _ON_WALL else (f["at"], (0.0, 1.0))
        out[:] = [q for q in out if math.dist(q[1], at) > 300 or not any(q is r for r in rule)] + [(kind, at, way)]
        return
    room, n = f["room"], f["count"]
    if level.automatic:                                          # so many in this room, in place of those by rule
        out[:] = [q for q in out if q[0] != kind or not (room.region and inside((q[1][0] + q[2][0] * 60, q[1][1] + q[2][1] * 60), room.region))]
    if not n or not room.region:
        return
    if kind == "switch":
        places = _by_door(b, level, room, n)
    elif kind in _ON_WALL:
        places = _round_room(b, level, room, n)
    else:
        places = [(p, (0.0, 1.0)) for p in _over_room(_ceiling(b, level, room), n)]
    out += [(kind, p, way) for p, way in places]


def _side_of_wall(level: Level, p) -> int | None:
    """Which of the spaces between a level's walls a point is in, or on the edge of."""
    tries = [p, *((p[0] + dx, p[1] + dy) for dx, dy in ((60, 0), (-60, 0), (0, 60), (0, -60)))]
    found = [next((k for k, loops in enumerate(level.regions) if inside(q, loops)), None) for q in tries]
    return found[0] if found[0] is not None else next((k for k in found if k is not None), None)


def _panel_place(b: Building, level: Level, out: list) -> tuple | None:
    """Where the panel goes: on a wall with the floor in front of it free for a person to work at it."""
    deep, wide = (914.4, 762.0) if b.imperial else (1000.0, 800.0)
    rooms = sorted((r for r in level.rooms if r.region and not WET.search(r.name)), key=lambda r: (
        next((k for k, pattern in enumerate((r"UTILITY|PLANT|MECH|ELECTR", r"GARAGE|STOR|STOCK|WORKSHOP|SHOP", r"HALL|ENTRY|LOBBY|CORRIDOR", r"KITCHEN"))
              if re.search(pattern, r.name)), 9), r.area))
    taken = [p for _, p, _ in out]
    stood = [f["box"] for f in level.furniture if f["symbol"] != "chair"] + [_corners(_stair_box(st)) for st in _stairs_on(b, level)]
    stood += [shape for _, shape in door_sweeps(level)]
    windows = [o for o in level.openings if o.kind == "window"]
    for room in rooms:
        best = None
        for (x, y), (nx, ny) in _round_room(b, level, room, 60):
            front = [(x - ny * a + nx * d, y + nx * a + ny * d) for a, d in ((-wide / 2, 20), (wide / 2, 20), (wide / 2, deep), (-wide / 2, deep))]
            if not all(inside(q, room.region) for q in front) or any(_overlapping(front, box) for box in stood):
                continue
            if any(math.dist((x, y), o.middle) < o.width / 2 + o.wall.thickness + 300 for o in windows):
                continue
            free = min([math.dist((x, y), p) for p in taken] + [1500.0])
            if free > 350 and (best is None or free > best[0]):
                best = (free, (x, y), (nx, ny))
        if best:
            return best[1:]
    return None


def _in_turn(lights: list, start) -> list:
    """Lights in the order their wire takes: up one row and down the next, whichever way is shortest."""
    ways = []
    for k in (0, 1):
        rows: dict[int, list] = {}
        for p in lights:
            rows.setdefault(round(p[1 - k] / 50), []).append(p)
        for flip in (1, -1):
            order = [sorted(rows[v], key=lambda p, n=n: p[k] * flip * (-1) ** n) for n, v in enumerate(sorted(rows))]
            ways += [sum(order, []), sum(order, [])[::-1]]
    return min(ways, key=lambda way: sum(math.dist(p, q) for p, q in zip([start, *way], way)))


def _usual_fixtures(b: Building, level: Level, room: Room) -> list[tuple]:
    """Lights, switches and sockets where an electrician would expect them."""
    if not room.region:
        return []
    m2, name = room.area / 1e6, room.name
    wet, passage = bool(WET.search(name)), bool(PASSAGE.search(name))
    kitchen = bool(re.search(r"KITCHEN", name))
    store = bool(re.search(r"PANTRY|STOR|DRESSING|GARAGE|STOCK|PLANT|UTILITY|LAUNDRY", name))
    cupboard = bool(re.search(r"CLOSET|CUPBOARD|WARDROBE|LINEN|COATS", name)) and m2 < 5
    ceiling = _ceiling(b, level, room)
    busy = [_centre(shape) for _, shape in door_sweeps(level)]
    out: list[tuple] = []
    if kitchen or wet and m2 > 3:
        out += [("downlight", p, (0.0, 1.0)) for p in _over_room(ceiling, max(2, min(16, round(m2 / 3))))]
    else:
        out += [("light", p, (0.0, 1.0)) for p in _over_room(ceiling, max(1, min(24, round(m2 / (9 if passage else 16)))))]
    out += [("switch", p, way) for p, way in _by_door(b, level, room, 4 if passage or m2 > 14 else 2)]
    around = sum(math.dist(p, q) for p, q in zip(room.region[0], room.region[0][1:] + room.region[0][:1]))
    if wet or cupboard:
        count = 1 if wet and b.imperial and m2 > 2 else 0
    elif b.imperial:
        count = max(1, min(30, math.ceil(around / 3657.6)))       # none further than 6 ft from any part of the wall
    else:
        count = (1 if m2 < 6 else 2) if passage or store else 6 if kitchen else max(2, min(16, round(around / 3600)))
    hob = next((f for f in level.furniture if f["symbol"] == "hob" and inside(_centre(f["box"]), room.region)), None)
    if kitchen:
        if hob:                                                  # beside it, not behind it
            turn = math.radians(hob["angle"])
            reach = math.dist(*hob["box"][:2]) / 2 + 200
            x, y = _centre(hob["box"])
            spots = [(x + side * reach * math.cos(turn), y + side * reach * math.sin(turn)) for side in (1, -1)]
            out.append(("cooker", *_to_wall(level, next((p for p in spots if inside(p, room.region)), (x, y)))))
    out += [("socket", p, way) for p, way in _clear_of(_round_room(b, level, room, count), _round_room(b, level, room, 80), out, [_to_wall(level, hob["at"])[0]] if hob else [])]
    if re.search(r"LIVING|LOUNGE|FAMILY|SITTING|BED 1|MASTER", name):
        tv = next((f for f in level.furniture if f["symbol"] == "tv_unit" and inside(_centre(f["box"]), room.region)), None)
        out += [("tv", *_to_wall(level, tv["at"]))] if tv else []
    if re.search(r"OFFICE|STUDY|MANAGER", name):
        out += [("data", p, way) for p, way in _round_room(b, level, room, 1, shift=0.31)]
    if wet or kitchen or re.search(r"UTILITY|LAUNDRY", name):
        out.append(("fan", _centre(hob["box"]) if hob else _spare(ceiling, busy + [p for _, p, _ in out]), (0.0, 1.0)))
    if passage or re.search(r"LIVING|SALES", name) and not any(PASSAGE.search(r.name) for r in level.rooms):
        out.append(("smoke_alarm", _spare(ceiling, busy + [p for _, p, _ in out]), (0.0, 1.0)))
    elif "GARAGE" in name or kitchen and not b.imperial:         # fumes and steam would set the other kind off
        out.append(("heat_alarm", _spare(ceiling, busy + [p for _, p, _ in out]), (0.0, 1.0)))
    return out


def _clear_of(places: list, others: list, out: list, hob: list) -> list:
    """Places on the walls, each moved along a little if a switch or another outlet is there, or a hob."""
    taken = [p for kind, p, _ in out if kind in _ON_WALL] + hob
    found = []
    for p, way in places:
        near = sorted(others, key=lambda spot: math.dist(spot[0], p) + 2000 * (spot[1] != way))
        best = next((spot for spot in [(p, way), *near] if all(math.dist(spot[0], q) > 400 for q in taken)), None)
        if best:
            found.append(best)
            taken.append(best[0])
    return found


def _ceiling(b: Building, level: Level, room: Room) -> list:
    """The part of a room with no stairs in it."""
    shapes = loops_of(without(flat(room.region[0], room.region[1:]), [flat(_corners(_stair_box(st))) for st in _stairs_on(b, level)]))
    return max(shapes, key=lambda loops: abs(loop_area(loops[0])), default=room.region)


def _over_room(region: list, n: int) -> list[tuple[float, float]]:
    """``n`` places spread evenly over a ceiling."""
    x0, y0, x1, y1 = _bounds2(region[0])
    if n == 1:
        c = _centre(_corners((x0, y0, x1, y1)))
        return [c if _room_for(region, [(600, 600, 0.0, 0.0)], c, []) == c else _deep(region)]
    w, h = x1 - x0, y1 - y0
    columns = max(1, min(n, round(math.sqrt(n * w / h))))
    rows = math.ceil(n / columns)
    spots = [(x0 + w * (i + .5) / columns, y0 + h * (j + .5) / rows) for j in range(rows) for i in range(columns)]
    return [p for p in spots if inside(p, region) and _to_edge(p, region) > 250] or [_deep(region)]


def _to_edge(p, region: list) -> float:
    """How far a point is from the nearest side of a shape."""
    return min(_from_segment(p, a, c) for loop in region for a, c in zip(loop, loop[1:] + loop[:1]))


def _spare(region: list, taken: list) -> tuple[float, float]:
    """A place on a ceiling away from what is there."""
    x0, y0, x1, y1 = _bounds2(region[0])
    spots = [(x0 + (x1 - x0) * i / 24, y0 + (y1 - y0) * j / 24) for i in range(1, 24) for j in range(1, 24)]
    spots = [p for p in spots if inside(p, region)] or [_deep(region)]
    return max(spots, key=lambda p: min([math.dist(p, q) for q in taken] + [_to_edge(p, region) * 1.5]))


def _on_wall(level: Level, p, way) -> bool:
    """Whether there is a wall behind a place at the edge of a room. Where a room is open to the
    next, or ends at a line the recipe drew, there is none."""
    return not any(inside((p[0] - way[0] * 40, p[1] - way[1] * 40), loops) for loops in level.regions)


def _gaps(level: Level, loop: list, wells: list) -> list[tuple]:
    """The stretches of a room's walls between doors, and not behind an open one, or behind or over a
    stair: (start, direction, length, the way into the room)."""
    out = []
    wells = wells + [_bounds2(shape) for _, shape in door_sweeps(level)]
    for a, c in zip(loop, loop[1:] + loop[:1]):
        length = math.dist(a, c)
        if length < 400:
            continue
        ux, uy = _unit(a, c)
        taken = []
        for o in level.openings:
            if o.kind == "window" and o.sill > 600:
                continue
            p, q = o.at(0), o.at(o.width)
            off = max(abs(-uy * (r[0] - a[0]) + ux * (r[1] - a[1])) for r in (p, q))
            if off < o.wall.thickness / 2 + 30:
                ends = sorted(ux * (r[0] - a[0]) + uy * (r[1] - a[1]) for r in (p, q))
                taken.append((ends[0] - 350, ends[1] + 350))
        for v in np.arange(25.0, length, 50.0).tolist():
            p, inward = (a[0] + ux * v, a[1] + uy * v), (-uy, ux)
            probe = (p[0] + inward[0] * 120, p[1] + inward[1] * 120)
            if not _on_wall(level, p, inward) or any(w[0] < probe[0] < w[2] and w[1] < probe[1] < w[3] for w in wells):
                taken.append((v - 150, v + 150))
        at = 250.0
        for lo, hi in sorted(taken) + [(length - 250, length)]:
            lo = min(lo, length - 250)                           # a door further along the same wall
            if lo - at > 150:
                out.append(((a[0] + ux * at, a[1] + uy * at), (ux, uy), lo - at, (-uy, ux)))
            at = max(at, hi)
    return out


def _round_room(b: Building, level: Level, room: Room, n: int, shift: float = 0.5) -> list[tuple]:
    """``n`` places spread along a room's walls, clear of its doors and stairs."""
    gaps = _gaps(level, room.region[0], [_stair_box(st) for st in _stairs_on(b, level)]) if room.region and n else []
    total = sum(g[2] for g in gaps)
    out = []
    for k in range(n if total else 0):
        s = total * (k + shift) / n
        for (x, y), (ux, uy), length, way in gaps:
            if s <= length:
                out.append(((x + ux * s, y + uy * s), way))
                break
            s -= length
    return out


_SIDE_ROOM = re.compile(WET.pattern + r"|CLOSET|STOR|CUPBOARD|LINEN|PANTRY|WARDROBE|DRESSING|UTILITY|LAUNDRY|PLANT", re.I)


def _by_door(b: Building, level: Level, room: Room, n: int) -> list[tuple]:
    """Where the lights of a room are switched: beside each way in, on the handle's side, and at the
    foot and the head of a stair; at most ``n`` places, none for a door near another's."""
    wells = [_stair_box(st) for st in _stairs_on(b, level)]

    def beyond_it(o: Opening) -> Room | None:
        return next((r for r in o.rooms if r and r is not room), None)

    def dead_end(other: Room | None) -> bool:
        """A room off this one, that you can't come from."""
        return other is not None and not PASSAGE.search(other.name) and (
            bool(_SIDE_ROOM.search(other.name)) or sum(other in o.rooms for o in level.openings if o.kind not in ("window", "garage_door")) < 2)

    doors = [o for o in level.openings if o.kind != "window" and o.kind != "garage_door" and room in o.rooms]
    ways_in = [o for o in doors if o.out or not dead_end(beyond_it(o))] or doors
    ways_in.sort(key=lambda o: (o.kind == "sliding_door", o.kind == "opening", not o.out if PASSAGE.search(room.name) else
                                not (o.out or beyond_it(o) and PASSAGE.search(beyond_it(o).name))))
    out: list[tuple] = []

    def add(p, way) -> None:
        if len(out) < n and all(math.dist(p, q) > 1500 for q, _ in out):
            out.append((p, way))

    def beside(o: Opening) -> None:
        side = 1 if o.rooms[0] is room else -1
        way = (-o.along[1] * side, o.along[0] * side)
        across = 0.0 if side == 1 else 1.0
        order = (o.width + 200, -200, o.width + 450, -450)
        for along in order if o.hinge == "start" else [o.width - v for v in order]:
            p = o.at(along, across)
            probe = (p[0] + way[0] * 60, p[1] + way[1] * 60)
            if inside(probe, room.region) and _on_wall(level, p, way) and not any(w[0] < probe[0] < w[2] and w[1] < probe[1] < w[3] for w in wells):
                return add(p, way)

    passage = bool(PASSAGE.search(room.name))
    for o in ways_in[:1] if passage else ways_in:
        beside(o)
    spots = None
    for stair in _stairs_on(b, level):
        end = stair.path[0] if stair in level.stairs else stair.path[-1]
        before = stair.path[1] if stair in level.stairs else stair.path[-2]
        ux, uy = _unit(before, end)
        reach = (end[0] + ux * 300, end[1] + uy * 300)
        if room.region and inside(reach, room.region):
            spots = spots if spots is not None else _round_room(b, level, room, 120)
            near = min(spots, key=lambda spot: math.dist(spot[0], reach), default=None)
            if near and math.dist(near[0], reach) < 3000:
                add(*near)
    for o in sorted(ways_in[1:], key=lambda o: -min([math.dist(o.middle, q) for q, _ in out] + [1e9])) if passage else []:
        beside(o)
    return out or _round_room(b, level, room, 1)


def _outside_doors(level: Level) -> list[tuple]:
    out = []
    for o in level.openings:
        if o.out and o.kind in DOORS and o.kind != "garage_door":
            p = o.at(o.width + 350, 0.0 if o.out == 1 else 1.0)
            out.append((p, (-o.along[1] * o.out, o.along[0] * o.out)))
    return out


def _to_wall(level: Level, at, outdoors: bool = False) -> tuple[tuple, tuple]:
    """The nearest face of a wall, and the way out from it: into the room, or away from the building."""
    best = None
    for loops in [[lp[::-1] for lp in loops] for loops in loops_of(level.footprint)] if outdoors else level.regions:
        for loop in loops:
            for a, c in zip(loop, loop[1:] + loop[:1]):
                ux, uy = _unit(a, c)
                t = min(max(ux * (at[0] - a[0]) + uy * (at[1] - a[1]), 0.0), math.dist(a, c))
                p = (a[0] + ux * t, a[1] + uy * t)
                if best is None or math.dist(p, at) < best[0]:
                    best = (math.dist(p, at), p, (-uy, ux))
    return best[1], best[2]


# ── schedules ────────────────────────────────────────────────────────────────

def _schedules(s: _Sheet) -> str:
    b = s.b
    of = s.sheet.get("of")
    of = [of] if isinstance(of, str) else of
    if of is not None and (not isinstance(of, list) or not of or set(map(str, of)) - {"doors", "windows", "rooms"}):
        raise RecipeError("\"of\" must be a list of \"doors\", \"windows\" and \"rooms\"; leave it out for all three")
    of = of or ["doors", "windows", "rooms"]
    marks: dict[str, list[Opening]] = {}
    for level in b.levels:
        for o in level.openings:
            if o.mark:
                marks.setdefault(o.mark, []).append(o)
    order = sorted(marks, key=lambda m: (m[:1] != "D", [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", m)]))
    doors = [m for m in order if marks[m][0].kind != "window"]
    windows = [m for m in order if marks[m][0].kind == "window"]
    drawn = []
    if "doors" in of and doors:
        drawn += doors
        _table(s, "DOOR SCHEDULE", ["MARK", "QTY", "TYPE", "WIDTH", "HEIGHT", "WHERE", "NOTES"],
               [[m, str(len(marks[m])), _kind(o), s.long(o.width), s.long(o.height), _where(marks[m]), o.note.upper()] for m in doors for o in marks[m][:1]])
    if "windows" in of and windows:
        drawn += windows
        _table(s, "WINDOW SCHEDULE", ["MARK", "QTY", "TYPE", "WIDTH", "HEIGHT", "SILL", "HEAD", "WHERE", "NOTES"],
               [[m, str(len(marks[m])), _kind(o), s.long(o.width), s.long(o.height), s.long(o.sill), s.long(o.head), _where(marks[m]), o.note.upper()]
                for m in windows for o in marks[m][:1]])
    rooms = [(level, r) for level in b.levels for r in level.rooms]
    if "rooms" in of and rooms:
        given = any(r.finishes for _, r in rooms)
        rows = []
        for level, r in rooms:
            row = [r.number, r.name, level.name.upper(), area_text(r.area, b) if not r.shared else "OPEN PLAN", _ceiling_height(s, level, r)]
            rows.append(row + ([r.finishes.get(key, "").upper() for key in ("floor", "walls", "ceiling")] if given else []))
        for p in b.porches:
            rows.append(["—", f"{p.name}, {'COVERED' if p.roof else 'OPEN'}", p.level.name.upper(), area_text(_porch_area(p), b), s.long(p.height) if p.roof else ""]
                        + ([""] * 3 if given else []))
        s.add("table", title="ROOM FINISHES" if given else "ROOMS",
              columns=["NO.", "ROOM", "LEVEL", "AREA", "CEILING HT"] + (["FLOOR", "WALLS", "CEILING"] if given else []), rows=rows[:60])
        if len(rows) > 60:
            s.warnings.append(f"The room schedule shows the first 60 of {len(rows)} rooms: put the rest on another sheet.")
    if not s.steps:
        raise RecipeError("there is nothing to schedule: the building has no " + " or ".join(of))
    if drawn:
        _types(s, [(m, marks[m][0], len(marks[m])) for m in drawn])
        s.notes(["SIZES ARE OF THE OPENINGS IN THE WALLS. DOORS AND WINDOWS ARE SEEN FROM OUTSIDE."])
    else:
        s.notes([])
    return "SCHEDULES" if len(of) > 1 else f"{of[0][:-1].upper()} SCHEDULE"


def _ceiling_height(s: _Sheet, level: Level, room: Room) -> str:
    """Its ceiling's height; under an open roof, from its lowest to its highest."""
    if not room.region or not any(r.level is level and r.vaulted for r in s.b.roofs):
        return s.long(level.height)
    x0, y0, x1, y1 = _bounds2(room.region[0])
    spots = [(x0 + (x1 - x0) * i / 24, y0 + (y1 - y0) * j / 24) for i in range(25) for j in range(25)]
    high = [headroom(s.b, level, (min(max(x, x0 + 1), x1 - 1), min(max(y, y0 + 1), y1 - 1))) for x, y in spots if inside((min(max(x, x0 + 1), x1 - 1), min(max(y, y0 + 1), y1 - 1)), room.region)]
    low, top = (25.4 * round(v / 25.4) if s.b.imperial else 10 * round(v / 10) for v in (min(high, default=level.height), max(high, default=level.height)))
    return s.long(low) if top - low < 30 else f"{s.long(low)} TO {s.long(top)}"


def _porch_area(p) -> float:
    return area_of(without(flat(_corners((*p.corner, p.corner[0] + p.size[0], p.corner[1] + p.size[1]))), [p.level.footprint]))


def _kind(o: Opening) -> str:
    what = o.kind.replace("_", " ").upper()
    if o.kind == "window":
        return f"{o.style.upper()} WINDOW" + (f", {o.panes} LIGHTS" if o.panes > 1 else "")
    return f"{what}, {o.style.upper()}" if o.kind in ("door", "double_door") else what


def _where(openings: list[Opening]) -> str:
    """The rooms a kind of door or window is in. A door off a passage is called after the room it gives on to."""
    names: list[str] = []
    for o in sorted(openings, key=lambda o: min([r.number for r in o.rooms if r and not PASSAGE.search(r.name)] or ["~"])):
        rooms = [r.name for r in o.rooms if r]
        if len(rooms) == 2 and o.kind != "window":
            rooms.sort(key=lambda n: bool(PASSAGE.search(n)))
            name = rooms[0] if PASSAGE.search(rooms[1]) else f"{rooms[0]} TO {rooms[1]}"
        else:
            name = rooms[0] if rooms else ""
        if name:
            names.append(name)
    return ", ".join(name + (f" ({names.count(name)})" if names.count(name) > 1 else "") for name in dict.fromkeys(names))


def _table(s: _Sheet, title: str, columns: list[str], rows: list[list[str]]) -> None:
    """A table without the columns that have nothing in them."""
    keep = [k for k in range(len(columns)) if any(row[k] for row in rows)]
    s.add("table", title=title, columns=[columns[k] for k in keep], rows=[[row[k] for k in keep] for row in rows])


def _types(s: _Sheet, types: list[tuple[str, Opening, int]]) -> None:
    """Each kind of door and window drawn to scale with its size, left of the tables."""
    # On half the sheet, in rows; the tables need the other half.
    room = (s.paper[0] * 0.40, s.paper[1] - 70)

    def rows_at(ratio: float) -> list[list]:
        rows, x = [[]], 0.0
        for item in types:
            w = item[1].width / ratio + 22
            if rows[-1] and x + w > room[0]:
                rows.append([])
                x = 0.0
            rows[-1].append(item)
            x += w
        return rows

    def tall(ratio: float) -> float:
        return sum(max(i[1].height for i in row) / ratio + 30 for row in rows_at(ratio))

    if s.fixed is None:
        scales = [r for r in (_IMPERIAL if s.b.imperial else _METRIC) if r >= 20]
        widest = max(o.width for _, o, _ in types)
        s.ratio = float(next((r for r in scales if tall(r) <= room[1] and widest / r + 22 <= room[0]), scales[-1]))
        s.scale = f"1:{s.ratio:g}"
    y = 0.0
    for row in rows_at(s.ratio):
        high = max(o.height for _, o, _ in row)
        y -= high + 8 * s.mm
        x = 0.0
        for mark, o, count in row:
            outline, detail = _leaf(o, x, y)
            s.add("rect", corner=s.at((x, y)), size=[s.size(o.width), s.size(o.height)], id=f"type {mark}", layer="DOORS" if o.kind != "window" else "WINDOWS", lineweight=0.5)
            s.lines(outline, "WINDOWS", closed=True, lineweight=0.25)
            s.lines(detail, "WINDOWS", closed=True, lineweight=0.13)
            s.add("dimension", **{"from": s.at((x, y)), "to": s.at((x + o.width, y))}, side="bottom", around=f"type {mark}")
            s.add("dimension", **{"from": s.at((x, y)), "to": s.at((x, y + o.height))}, side="left", around=f"type {mark}")
            s.words(mark + (f" ({count})" if count > 1 else ""), (x + o.width / 2, y + o.height + 3.5 * s.mm), 1.1)
            x += o.width + 22 * s.mm
        y -= 18 * s.mm


def _leaf(o: Opening, x: float, y: float) -> tuple[list, list]:
    """The panes and panels of an opening seen square on, from outside."""
    view = View((1, 0, 0), (0, 0, 1), (0, 1, 0))
    lone = Opening(o.kind, _flat_wall(o), 0, 0.0, o.width, o.height, 0.0, _Nowhere, o.style, o.panes, hinge=o.hinge, out=-1)
    big, small = [], []
    for face in _infill(lone, view)[1:]:
        loop = [(p[0] + x, p[2] + y) for p in face.loops[0]]
        if min(p[1] for p in loop) < y - 1:
            continue                                             # the sill is the wall's
        (big if any(abs((max(p[0] for p in loop) - min(p[0] for p in loop)) - (d - a)) < 1 and abs((max(p[1] for p in loop) - min(p[1] for p in loop)) - (e - c)) < 1
                    for a, c, d, e in panes(o)) else small).append(loop)
    return big, small


class _Nowhere:
    elevation = 0.0


def _flat_wall(o: Opening):
    return Wall("exterior", [(0.0, 0.0), (o.width, 0.0)], False, 200.0, "center", "", False)


# ── site plan ────────────────────────────────────────────────────────────────

def _site_plan(s: _Sheet) -> str:
    b = s.b
    site = b.site or {"boundary": None, "setbacks": None, "road": None, "driveway": [], "paths": [], "trees": []}
    plot = site["boundary"]
    if not plot:
        s.warnings.append("The building has no \"site\" with a \"boundary\": the site plan shows only the building.")
    stories = [level.footprint for level in b.levels if not level.below_ground]
    built = united(stories)
    outline = loops_of(built)
    points = list(plot or []) + [p for shape in site["driveway"] + site["paths"] for p in shape] + [p for loops in outline for p in loops[0]]
    points += [(x + d * r / 2, y + d * r / 2) for (x, y), r in site["trees"] for d in (-1, 1)]
    box = x0, y0, x1, y1 = _bounds2(points)
    s.fit(x1 - x0, y1 - y0, beside=70, below=24, least=96, scales=_SURVEY if b.imperial else ())
    if plot:
        s.lines([plot], "PROPERTY", closed=True)
        _plot_sizes(s, plot)
    allowed = _set_back(plot, site) if plot and site["setbacks"] and any(site["setbacks"].values()) else []
    s.lines([lp for loops in allowed for lp in loops], "SETBACK", closed=True)
    for level in b.levels if allowed else []:
        out = area_of(without(level.footprint, [flat(loops[0], loops[1:]) for loops in allowed]))
        if out > 1e4:
            s.warnings.append(f"{level.name} reaches {area_text(out, b)} over the setback line.")
            break
    paved = site["driveway"] + site["paths"]
    for shape in paved:
        for loops in loops_of(without(flat(shape), stories)):
            s.area(loops, "PAVING", {"pattern": "DOTS", "scale": 1.5, "angle": _TILT, "color": 9}, lineweight=0.25)
    decks = [_corners((*p.corner, p.corner[0] + p.size[0], p.corner[1] + p.size[1])) for p in b.porches]
    for loops in (loops for deck in decks for loops in loops_of(without(flat(deck), stories))):
        s.area(loops, "DECK", lineweight=0.25)
    big = max(outline, key=lambda loops: abs(loop_area(loops[0])))
    rows = [b.name.upper() if b.name != "Building" else "BUILDING", f"FLOOR LEVEL {s.height(0.0)}"]
    middle = _centre(_corners(_bounds2(big[0])))
    _label(s, big, rows, middle if inside(middle, big) else _deep(big), 0.9)
    for loops in outline:
        s.area(loops, "BUILDING", {"pattern": "ANSI31", "color": 9}, lineweight=0.6)
    over = [loops[0] for loops in loops_of(united([flat(lp[0]) for r in b.roofs if r.overhang for lp in _shadow(r)]))] if any(r.overhang for r in b.roofs) else []
    s.lines(over, "ROOF OVER", closed=True, linetype="dashed", lineweight=0.13, color=8)
    taken = [_bounds2([p for loops in outline for p in loops[0]])]
    for (x, y), size in site["trees"]:
        s.add("symbol", name="tree" if size >= 1500 else "shrub", at=s.at((x, y)), size=s.at((size, size)))
        taken.append((x - size / 2, y - size / 2, x + size / 2, y + size / 2))
    taken += _entrances(s)
    if plot:
        taken += _to_boundary(s, plot, outline, taken + [_bounds2(shape) for shape in paved])
    for p, deck in zip(b.porches, decks):
        shown = loops_of(without(flat(deck), stories + [flat(ring) for ring in over]))
        if shown and _room_for(shown[0], [(_wide(p.name) * s.letter * .7, s.letter, 0.0, 0.0)], _centre(shown[0][0]), taken):
            taken.append(_label(s, shown[0], [p.name], _centre(shown[0][0]), 0.65, taken))
    for shape in site["driveway"]:
        taken.append(_drive_name(s, shape, [lp for loops in allowed for lp in loops] + over, taken))
    if allowed:
        _setback_name(s, allowed, taken + [_bounds2(shape) for shape in paved])
    if site["road"]:
        _road(s, site["road"], plot, box)
    if plot:
        ground = sum(abs(loop_area(q[0])) for q in outline)
        porches = sum(_porch_area(p) for p in b.porches if p.roof and p.level is b.ground_floor)
        s.add("table", title="AREAS", columns=["", "AREA"], rows=[
            ["SITE", area_text(abs(loop_area(plot)), b)], ["BUILDING FOOTPRINT", area_text(ground, b)],
            *([["COVERED PORCHES AND TERRACES", area_text(porches, b)]] if porches else []),
            ["FLOOR AREA, ALL LEVELS", area_text(sum(area_of(level.footprint) for level in b.levels), b)],
            ["COVERAGE", f"{100 * (ground + porches) / abs(loop_area(plot)):.1f} %"]])
    s.add("north_arrow", angle=round(b.north, 3))
    s.add("scale_bar")
    s.notes(["BOUNDARIES ARE TO BE CONFIRMED BY A SURVEY BEFORE SETTING OUT.", f"FINISHED GROUND {s.height(b.ground)} AT THE BUILDING."])
    return "SITE PLAN"


def _drive_name(s: _Sheet, shape: list, lines: list, taken: list) -> tuple:
    """The word on a driveway, along it and clear of lines that cross it. Gives its box."""
    x, y, wide, tall = _drive_box(shape)
    word = "DRIVEWAY"
    h = min(s.letter * 0.75, min(wide, tall) * 0.5, max(wide, tall) * 0.8 / _wide(word))
    if h < s.letter * 0.4:
        return (x, y, x, y)
    long = _wide(word) * h
    half = (long / 2, h * .8) if wide >= tall else (h * .8, long / 2)

    def boxed(t: float) -> tuple:
        cx, cy = (x + (wide - long) * t, y) if wide >= tall else (x, y + (tall - long) * t)
        return cx - half[0] - h * .3, cy - half[1] - h * .3, cx + half[0] + h * .3, cy + half[1] + h * .3

    def cost(box) -> float:
        struck = sum(bool(_passes(*a, *c, *box)) for lp in lines for a, c in zip(lp, lp[1:] + lp[:1]))
        return struck + sum(_touch(box, q) for q in taken)

    box = min((boxed(t) for t in (0, -.15, .15, -.3, .3, -.4, .4)), key=cost)
    s.add("text", text=word, at=s.at(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)), height=s.size(h), align="middle_center",
          angle=0 if wide >= tall else 90)
    return box


def _setback_name(s: _Sheet, allowed: list, taken: list) -> None:
    """The setback line named once, just inside it, where there is room."""
    h = s.letter * 0.65
    w = _wide("SETBACK LINE") * h
    ring = max(allowed, key=lambda loops: abs(loop_area(loops[0])))[0]
    best = None
    for a, c in zip(ring, ring[1:] + ring[:1]):
        if abs(a[1] - c[1]) > 1 or math.dist(a, c) < w * 1.3:
            continue
        (x0, x1), sign = sorted((a[0], c[0])), 1 if c[0] > a[0] else -1           # the plot goes round counter-clockwise
        for t in (.5, .3, .7, .15, .85):
            x, y = x0 + w * .6 + (x1 - x0 - w * 1.2) * t, a[1] + sign * h * 1.1
            box = (x - w / 2 - h * .5, y - h * .8, x + w / 2 + h * .5, y + h * .8)
            cost = sum(_touch(box, q) for q in taken) + abs(t - .5) * .2
            if best is None or cost < best[0]:
                best = (cost, x, y)
    if best:
        s.words("SETBACK LINE", best[1:], 0.65)


def _drive_box(shape: list) -> tuple[float, float, float, float]:
    """The middle and the size of the widest rectangle in a drive, for its name."""
    rects = _rectangles(shape if loop_area(shape) > 0 else shape[::-1]) or [_bounds2(shape)]
    x0, y0, x1, y1 = max(rects, key=lambda r: (r[2] - r[0]) * (r[3] - r[1]))
    return (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0


def _plot_sizes(s: _Sheet, plot: list) -> None:
    """The length of each side of the plot, along it outside."""
    for a, c in zip(plot, plot[1:] + plot[:1]):
        if math.dist(a, c) < 12 * s.mm:
            continue
        ux, uy = _unit(a, c)
        angle = math.degrees(math.atan2(uy, ux))
        flip = angle > 90.5 or angle < -89.5
        off = s.letter * 1.1
        at = ((a[0] + c[0]) / 2 + uy * off, (a[1] + c[1]) / 2 - ux * off)
        s.words(_site_length(s, math.dist(a, c)), at, 0.85, angle=round(angle + (180 if flip else 0), 3))


def _site_length(s: _Sheet, v: float) -> str:
    return show(v, "ft") if s.b.imperial else f"{v / 1000:.2f} m"


def _set_back(plot: list, site: dict) -> list:
    """Where building is allowed: the plot less its setbacks. The front is the side on the road."""
    sides = site["setbacks"]
    front = _WAYS[site["road"]["side"]] if site["road"] else (0, -1)
    strips = []
    for a, c in zip(plot, plot[1:] + plot[:1]):
        ux, uy = _unit(a, c)
        facing = uy * front[0] - ux * front[1]                    # its outside, against the road's side
        d = sides["front"] if facing > 0.7 else sides["rear"] if facing < -0.7 else sides["side"]
        if d:
            p, q = (a[0] - ux * d * 3, a[1] - uy * d * 3), (c[0] + ux * d * 3, c[1] + uy * d * 3)
            strips.append(flat([p, q, (q[0] - uy * d, q[1] + ux * d), (p[0] - uy * d, p[1] + ux * d)]))
    return loops_of(without(flat(plot), strips))


def _entrances(s: _Sheet) -> list[tuple]:
    """A black arrowhead at the way in. Gives its box."""
    b, boxes = s.b, []
    doors = [o for o in b.ground_floor.openings if o.out and o.kind in ("door", "double_door")]
    doors.sort(key=lambda o: (not any(r and PASSAGE.search(r.name) for r in o.rooms), -o.width))
    for o in doors[:1]:
        n = (-o.along[1] * o.out, o.along[0] * o.out)
        x, y = o.at(o.width / 2, 0.0 if o.out == 1 else 1.0)
        m = s.mm
        x, y = x + n[0] * m, y + n[1] * m
        s.area([[(x, y), (x + n[0] * 3.4 * m - n[1] * 1.7 * m, y + n[1] * 3.4 * m + n[0] * 1.7 * m), (x + n[0] * 3.4 * m + n[1] * 1.7 * m, y + n[1] * 3.4 * m - n[0] * 1.7 * m)]],
               "SYMBOLS", {"pattern": "solid", "color": 7}, color=7)
        boxes.append(_grown(_bounds2([(x, y), (x + n[0] * 3.4 * m, y + n[1] * 3.4 * m)]), 2.5 * m))
    return boxes


def _road(s: _Sheet, road: dict, plot: list | None, box) -> None:
    """The road's edges along its side of the plot, and its name."""
    x0, y0, x1, y1 = _bounds2(plot) if plot else box
    gap, wide = 7 * s.mm, min(road["width"], 14 * s.mm)
    along = {"down": ((x0, y0 - gap), (x1, y0 - gap), (0, -1)), "up": ((x0, y1 + gap), (x1, y1 + gap), (0, 1)),
             "left": ((x0 - gap, y0), (x0 - gap, y1), (-1, 0)), "right": ((x1 + gap, y0), (x1 + gap, y1), (1, 0))}[road["side"]]
    a, c, n = along
    far = [(p[0] + n[0] * wide, p[1] + n[1] * wide) for p in (a, c)]
    s.lines([[a, c], far], "ROAD")
    s.lines([[((a[0] + far[0][0]) / 2, (a[1] + far[0][1]) / 2), ((c[0] + far[1][0]) / 2, (c[1] + far[1][1]) / 2)]], "ROAD", linetype="dashed", lineweight=0.13)
    s.words(road["name"], ((a[0] + far[1][0]) / 2, (a[1] + far[1][1]) / 2 + (s.letter * 1.1 if n[0] == 0 else 0)), 0.9, angle=0 if n[0] == 0 else 90)


def _to_boundary(s: _Sheet, plot: list, outline: list, taken: list) -> list[tuple]:
    """From each side of the building to the boundary, where least is in the way. Gives the boxes
    of the numbers."""
    h, boxes = s.letter, []
    ring = [lp for loops in outline for lp in loops[:1]]
    for side, way in (("bottom", "down"), ("top", "up"), ("left", "left"), ("right", "right")):
        (nx, ny), k = _WAYS[way], 0 if side in ("top", "bottom") else 1
        front = _facing(ring, side)
        if not front:
            continue
        sign = nx + ny
        furthest = max(f[2] * sign for f in front)
        best = None
        for lo, hi, face in front:
            if face * sign < furthest - 1:
                continue
            for t in (.5, .3, .7, .12, .88, 0, 1):
                v = lo + (hi - lo) * t
                p = (v, face) if k == 0 else (face, v)
                reach = min((d for a, c in zip(plot, plot[1:] + plot[:1]) for d in [_hit(p, (nx, ny), a, c)] if d is not None and d > 100), default=None)
                if reach is None:
                    continue
                q = (p[0] + nx * reach, p[1] + ny * reach)
                text = _wide(_site_length(s, reach)) * h
                m = _centre([p, q])
                box = (m[0] - h * 1.6, m[1] - text / 2, m[0], m[1] + text / 2) if k == 0 else (m[0] - text / 2, m[1], m[0] + text / 2, m[1] + h * 1.6)
                line = _grown(_bounds2([(p[0] + nx * 200, p[1] + ny * 200), q]), 1)
                cost = 3 * sum(_touch(box, o) for o in taken + boxes) + sum(_touch(line, o) for o in taken + boxes) + abs(t - .5) * .5
                if best is None or cost < best[0]:
                    best = (cost, p, q, box)
        if best:
            boxes += [best[3], _grown(_bounds2(best[1:3]), h * .2)]
            a, c = sorted(best[1:3])                             # read from the left, or from the foot of the page
            s.add("dimension", type="aligned", **{"from": s.at(a), "to": s.at(c)}, offset=0.0, text=_site_length(s, math.dist(a, c)))
    return boxes


def _hit(p, way, a, c) -> float | None:
    """How far from p along a way the line a→c is crossed."""
    dx, dy = c[0] - a[0], c[1] - a[1]
    det = way[0] * dy - way[1] * dx
    if abs(det) < 1e-6:
        return None
    t = ((a[0] - p[0]) * dy - (a[1] - p[1]) * dx) / det
    u = ((a[0] - p[0]) * way[1] - (a[1] - p[1]) * way[0]) / det
    return t if 0 <= u <= 1 else None
