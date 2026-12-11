"""Flowing shapes: freeform bodies, lofts, sweeps, curved profiles, surfaces and lettering.

Everything here is described by a few numbers with an obvious meaning, because whoever writes
the recipe works blind:

* ``freeform`` — a body drawn the way a designer draws one, by its silhouettes: how high its top
  runs along it, how wide it is, how square its sections are. A mouse, a car, a hull, a bottle.
* ``loft`` — a solid through a few profiles: a duct from round to square, a propeller blade.
* ``sweep`` — a profile carried along a path: pipes, hooks, handles, trim.
* ``twisted_extrude`` — an extrusion that tapers, twists, swells or ends in a crowned top.
* ``surface`` — the block under a curved surface, to crown a top or press a dish into one.
* ``text`` — lettering; ``emboss`` — a shape pressed into or raised from a surface, following
  its curves; ``groove`` — a line all round where a plane crosses the part.

The geometry itself is in ``skin``; this module reads recipes, and puts what went wrong in words
a recipe's author can act on.
"""

from __future__ import annotations

import math

import numpy as np

from . import skin as _skin
from .build import (MAX_LENGTH, MIN_LENGTH, _PLANES, RecipeError, _boolean, _combined, _direction, _is_valid, _length,
                    _np, _number, _plane, _pnt, _profile_face, _radius, _solids, _vec,
                    _volume)

_WALLED = {"wall", "inside", "open"}
_THICK = ("use a thinner wall, a bigger profile, or rounder corners (a rounded corner needs a radius bigger than "
          "the wall; a sharp one is fine)")
SOLIDS: dict[str, set] = {
    "freeform": {"axis", "span", "top", "bottom", "height", "front", "back", "depth", "width", "center",
                 "left", "right", "shape", "waist", "crest", "flat", "start", "end"} | _WALLED,
    "loft":     {"sections", "smooth", "square_ends", "start", "end"} | _WALLED,
    "sweep":    {"profile", "path", "helix", "bend", "smooth", "scale", "twist", "up", "start", "end"}
                | _WALLED,
    "twisted_extrude": {"plane", "offset", "profile", "distance", "taper", "scale", "twist", "crown"}
                       | _WALLED,
    "surface":  {"plane", "center", "size", "heights", "points", "along", "across", "side", "base"},
    "text":     {"text", "at", "direction", "up", "size", "depth", "align", "reach"},
}
EDITS: dict[str, set] = {
    "groove": {"plane", "offset", "width", "depth", "within"},
    "emboss": {"from", "profile", "text", "size", "at", "line", "depth", "height"},
}
PROFILES: dict[str, set] = {
    "spline":       {"type", "points", "holes"},
    "ellipse":      {"type", "size", "center", "angle", "holes"},
    "superellipse": {"type", "size", "exponent", "center", "angle", "holes"},
    "airfoil":      {"type", "naca", "chord", "center", "angle", "trailing_edge", "holes"},
}

_MAX_SECTIONS = 60
_MAX_POINTS = 400
_TURN = math.radians(15)            # how far a sweep may turn or twist between two of its sections


class NoRoom(RecipeError):
    """A body too small to have a wall and something left inside it."""


def moved(op: str, s: dict, by: float):
    """The body a step makes, *by* smaller all round, or bigger if it is negative."""
    body = {"freeform": _Freeform, "loft": _Loft}[op](s)
    try:
        return _skin.solid(body.inside(by, set()).skin())
    except _skin.SkinError as exc:
        raise RecipeError(str(exc)) from None


def make(op: str, s: dict):
    build = {"freeform": _freeform, "loft": _loft, "sweep": _sweep, "twisted_extrude": _twisted_extrude,
             "surface": _surface, "text": _text}[op]
    try:
        return build(s)
    except _skin.SkinError as exc:
        raise RecipeError(str(exc)) from None


def edit(op: str, s: dict, body, warnings: list[str], label: str):
    try:
        return {"groove": _groove, "emboss": _emboss}[op](body, s, warnings, label)
    except _skin.SkinError as exc:
        raise RecipeError(str(exc)) from None


# ── Values that change along a body ──────────────────────────────────────────

class _Curve:
    """A value along a body: a number, or a smooth curve through [position, value] points that
    never overshoots them."""

    def __init__(self, raw, what: str, low: float | None = None, high: float | None = None):
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            raw = [[0.0, raw]]
            self.fixed = True
        else:
            self.fixed = False
        if not isinstance(raw, list) or not raw or not all(isinstance(p, (list, tuple)) for p in raw):
            raise RecipeError(f"\"{what}\" is a number, or a list of [position, value] points along the body")
        if len(raw) > _MAX_POINTS:
            raise RecipeError(f"\"{what}\" can have at most {_MAX_POINTS} points")
        pts = np.array([_vec(p, 2, f"{what}[{k}]") for k, p in enumerate(raw)])
        pts = pts[np.argsort(pts[:, 0], kind="stable")]
        if len(pts) > 1 and np.min(np.diff(pts[:, 0])) < MIN_LENGTH:
            raise RecipeError(f"\"{what}\" has two values at the same position")
        for low_high, bad, word in ((low, pts[:, 1].min(), "less"), (high, pts[:, 1].max(), "more")):
            if low_high is not None and (bad < low_high if word == "less" else bad > low_high):
                raise RecipeError(f"\"{what}\" can't be {word} than {low_high:g}")
        self.x, self.y = pts[:, 0], pts[:, 1]
        self.m = np.zeros(1)
        self._slopes()

    def _slopes(self):
        self.m = _skin.slopes(self.x, self.y) if len(self.x) > 1 else np.zeros(1)

    def fit(self, a: float, b: float) -> None:
        """Carry a curve that stops short of the body's ends on at the same value."""
        if self.fixed:
            return
        x, y = self.x, self.y
        if x[0] > a + MIN_LENGTH:
            x, y = np.append(a, x), np.append(y[0], y)
        if x[-1] < b - MIN_LENGTH:
            x, y = np.append(x, b), np.append(y, y[-1])
        self.x, self.y = x, y
        self._slopes()

    def __call__(self, x) -> np.ndarray:
        return _skin.follow(self.x, self.y, self.m, np.asarray(x, float))


# ── Ends ─────────────────────────────────────────────────────────────────────

def _end(s: dict, key: str, edges: bool = False) -> tuple[str, float | None]:
    """How a body ends: ("flat" | "round" | "point" | "edge", its length or radius or None)."""
    v = s.get(key, "flat")
    kinds = {"flat", "round", "point"}
    if isinstance(v, str) and v in kinds:
        return v, None
    allowed = ("round", "point", "edge") if edges else ("round", "point")
    if isinstance(v, dict) and len(v) == 1 and next(iter(v)) in allowed:
        kind = next(iter(v))
        return kind, _length(v, kind)
    raise RecipeError(f"\"{key}\" is \"flat\", \"round\" or \"point\", or gives the length that closes it, "
                      "e.g. {\"round\": 12}"
                      + (", or {\"edge\": 3} for a flat end with its edge rounded" if edges else ""))


def _hollow(s: dict, outer: _skin.Skin, inner: _skin.Skin, opened: set):
    """The body between two skins, or only the space inside it."""
    if "inside" in s:
        return _skin.solid(inner)
    return _skin.solid(outer, inner, "start" in opened, "end" in opened)


def _wall(s: dict, default: tuple, known: tuple) -> tuple[float, set]:
    """The wall's thickness (0 for a solid body) and which sides are left open. "inside" is the
    same wall, for a step that makes the space inside it and not the wall itself: to cut out once
    the flanges, arms and bosses are on, so that none of them is left poking into it."""
    if "wall" not in s and "inside" not in s:
        if "open" in s:
            raise RecipeError("\"open\" is for a hollow body; give \"wall\" (its thickness) as well")
        return 0.0, set()
    if "wall" in s and "inside" in s:
        raise RecipeError("give \"wall\" for a hollow body, or \"inside\" for the space inside one, not both")
    wall = _length(s, "wall" if "wall" in s else "inside")
    v = s.get("open", list(default))
    v = [v] if isinstance(v, str) else v
    if not isinstance(v, list) or any(x not in known for x in v):
        raise RecipeError(f"\"open\" lists the sides left open: {', '.join(known)} (or [] for none)")
    return wall, set(v)


# ── Freeform bodies ──────────────────────────────────────────────────────────

_QUARTER = 9                        # steps round a quarter of a section
_EASED = 6                          # steps round a flat side's rounded edge,
_MOST = 0.7                         # and how much of the side it can take up
_CUT = 0.6                          # how much of its lower quarter a section keeps above a flat bottom


def _freeform(s: dict):
    """A body given by its silhouettes along an axis (see _Freeform)."""
    body = _Freeform(s)
    wall, opened = _wall(s, (), ("start", "end", *body.sides))
    for side in opened - {"start", "end"}:
        if side not in body.flat:
            raise RecipeError(f"only a flat side can be open; add \"flat\": \"{side}\"")
    return _made(s, body, wall, opened)


def _made(s: dict, body: "_Body", wall: float, opened: set):
    """The solid: the body itself, with a wall, or only the space inside one."""
    for key in {"start", "end"} & opened:
        if body.ends[key][0] != "flat":
            raise RecipeError(f"only a flat end can be open; set \"{key}\" to \"flat\"")
    outer = body.outside()
    outer.check(lambda row, point: body.where(outer.along[row], point))
    if not wall:
        return _skin.solid(outer.skin())
    inner = body.inside(wall, opened)
    through = opened - {"start", "end"}
    if not through:
        return _hollow(s, outer.skin(), inner.skin(), opened)
    # A side left open is cut through, so that its rim is one flat face.
    whole, space = _skin.solid(outer.skin()), _skin.solid(inner.skin())
    if body.lipped(through, wall):
        from .build import _select_faces
        from .named import opened as run_out
        ways = {"bottom": "-z", "top": "+z", "front": "-y", "back": "+y"}
        try:
            space = run_out(space, _select_faces(whole, [ways[x] for x in through]), wall)
        except RecipeError:
            raise RecipeError(f"an open side with an edge rounded by more than {0.6 * wall:.4g} mm has to be level all "
                              "along; round it by less") from None
    return space if "inside" in s else _combined("cut", whole, [space])


class _Rows:
    """Sections ready to be skinned, in the recipe's own axes."""

    def __init__(self, rows, along, tangents=None, corners=None, around=None):
        self.rows, self.along, self.tangents = rows, along, tangents
        self.corners, self.around = corners, around

    def skin(self) -> _skin.Skin:
        return _skin.skin(self.rows, self.along, self.tangents, self.corners, around=self.around)

    def check(self, where) -> None:
        """Refuse a skin that passes through itself; *where* puts a row and a point in words."""
        hit = _skin.crossing(self.rows, self.along, self.tangents, self.corners)
        if hit:
            raise RecipeError(f"the surface passes through itself {where(*hit)}")


class _Body:
    """A body given by its sections along a line: what a freeform body and a loft have in common.

    Inside, x runs along the body from a to b, y across it and z up it. A section is a closed run
    of (y, z) points, anticlockwise and in step with the others. Each kind of body brings

    * ``_sections(x)``, its outline at any x, and ``_corners()``, the columns where it has a corner;
    * ``_room(x, wall, through)``, the outline of the space inside there;
    * ``_placed(points)``, where (x, y, z) is in the recipe's own axes;
    * the ``stations`` it was drawn at, how its ``ends`` close, and which of its ``sides`` are ``flat``.
    """

    smooth = True
    sides = down, up = "bottom", "top"
    ease: dict = {}

    def _floor(self, loops: np.ndarray) -> np.ndarray:
        """The point of each section an end closes on to."""
        lo, hi = loops.min(axis=1), loops.max(axis=1)
        z = lo[:, 1] if self.down in self.flat else hi[:, 1] if self.up in self.flat else (lo + hi)[:, 1] / 2
        return np.column_stack([(lo[:, 0] + hi[:, 0]) / 2, z])

    def _rows(self, sections, a: float, b: float, stations, ends: dict, ease: dict, place=None) -> "_Rows":
        """The sections from a to b with both ends put on, and the edges of flat sides rounded by
        *ease*.

        *sections* gives the outline at any x, and *place* puts points in the recipe's own axes.
        One parameter runs the whole length: it moves as x does along the sides and as the angle
        round an end, so an end flows out of the sides.
        """
        place = place or self._placed
        (k0, r0), (k1, r1) = ends["start"], ends["end"]
        p, q = a + r0, b - r1
        x = np.unique(np.concatenate([[p, q], stations[(stations > p + 1e-9) & (stations < q - 1e-9)]]))
        x = np.concatenate([x[:1], *[np.linspace(i, j, max(1, math.ceil((j - i) / self.step - 1e-9)) + 1)[1:]
                                     for i, j in zip(x[:-1], x[1:])]])
        turn = {"round": math.pi / 2, "edge": math.pi / 2, "point": 1.0}
        if r0:
            more = 5 + 2 * np.count_nonzero(stations[stations > a + 1e-9] < p)
            x = np.concatenate([p - r0 * np.linspace(turn[k0], 0, more)[:-1], x])
        if r1:
            more = 5 + 2 * np.count_nonzero(stations[stations > q] < b - 1e-9)
            x = np.concatenate([x, q + r1 * np.linspace(0, turn[k1], more)[1:]])

        biggest = sections(np.clip(x, self.a, self.b))
        shares = {side: min(radius / self._reach(biggest, side), _MOST) for side, radius in ease.items()}

        def eased(loops):
            for side, share in shares.items():
                loops = np.array([_round_start(q, share) for q in self._begun(loops, side)])
                loops = np.array([_round_start(q, share)[::-1] for q in loops[:, ::-1]])
                loops = self._begun(loops, side, back=True)
            return loops

        def at(w):
            where, scale = w.copy(), np.ones((len(w), 2))
            inset, domed = np.zeros(len(w)), np.zeros(len(w), bool)
            for (kind, r), past, joint, way in ((ends["start"], w < p, p, -1), (ends["end"], w > q, q, 1)):
                if not r or not np.any(past):
                    continue
                t = (w[past] - joint) * way / r
                where[past] = joint + way * r * (t if kind == "point" else np.sin(t))
                if kind == "edge":
                    inset[past] = r * (1 - np.cos(t))
                else:
                    scale[past] = (1 - t**2 if kind == "point" else np.cos(t))[:, None]
                    domed[past] = kind == "round"
            loops = eased(sections(np.clip(where, self.a, self.b)))
            floor = self._floor(loops)
            reach = np.ptp(loops, axis=1) / [2, 1 if self.flat else 2]
            scale = scale - inset[:, None] / np.maximum(reach, MIN_LENGTH)
            loops = loops - floor[:, None]
            for k in np.flatnonzero(domed):
                loops[k] *= (scale[k, :1] + (1 - scale[k, :1]) * _to_ellipse(loops[k]))[:, None]
            loops = floor[:, None] + loops * scale[:, None]
            return np.dstack([np.broadcast_to(where[:, None], loops.shape[:2]), loops])

        corners = self._corners(ease)
        if not self.smooth:
            return _Rows(place(at(x)), x, None, corners)
        d = 1e-5 * (self.b - self.a)
        back, on = np.full(len(x), d), np.full(len(x), d)
        back[0] = d if k0 in ("round", "edge") and r0 else 0      # an end's own curve carries on past it
        on[-1] = d if k1 in ("round", "edge") and r1 else 0
        tangents = (place(at(x + on)) - place(at(x - back))) / (back + on)[:, None, None]
        return _Rows(place(at(x)), x, tangents, corners)

    def _reach(self, loops: np.ndarray, side: str) -> float:
        """The longest way, in any of the sections, from a flat side's corner to the widest point."""
        run = self._begun(loops, side)[:, :_QUARTER + 1]
        return float(np.linalg.norm(np.diff(run, axis=1), axis=2).sum(axis=1).max())

    def _begun(self, loops: np.ndarray, side: str, back: bool = False) -> np.ndarray:
        """Sections turned round to begin at a flat side's corner, or *back* again."""
        half = 0 if side == self.down else (loops.shape[1] + 1) // 2            # points up the right side
        return np.roll(loops, half if back else -half, axis=1)

    def outside(self, place=None) -> "_Rows":
        sections = self._sections(self.stations)
        for side, radius in self.ease.items():
            most = _MOST * self._reach(sections, side)
            if radius > most:
                raise RecipeError(f"a {radius:g} mm radius is too big for the edge of the flat {side}: the side is "
                                  f"only {most / _MOST:.4g} mm from there to its widest, so {0.99 * most:.2g} mm is "
                                  "about the most")
        return self._rows(self._sections, self.a, self.b, self.stations, self.ends, self.ease, place)

    # The space inside --------------------------------------------------------------

    def inside(self, wall: float, opened: set) -> "_Rows":
        """The inside of a body with walls *wall* thick; a body bigger all round if it is negative.

        Each section is moved in all round by the wall (a little more where the body slopes), so
        unlike an offset surface it can't fold over itself where the body curves tightly.
        """
        through = opened & set(self.sides)
        if self.lipped(through, wall):
            through = set()
        # An open end stops flush with the body's own; a cutter goes a little past it.
        past = wall if opened & set(self.sides) else 0.0
        first, last = (self._begins(key, wall, opened) for key in ("start", "end"))
        a = self.a - past if "start" in opened else self.a + first[0]
        b = self.b + past if "end" in opened else self.b - last[0]
        x = self._stops(a, b)
        loops = [self._room(p, wall, through) for p in x]
        # The longest stretch with room in it; a hollow ends where the body gets too thin.
        ok = np.array([p is not None for p in loops])
        runs = np.split(np.arange(len(x)), np.flatnonzero(np.diff(ok)) + 1)
        best = max((r for r in runs if ok[r[0]]), key=len, default=[])
        if len(best) < 2 or x[best[-1]] - x[best[0]] < wall:
            raise NoRoom(f"there is no room inside for {wall:g} mm walls; use a thinner wall")
        for key, k, edge in (("start", best[0], 0), ("end", best[-1], len(x) - 1)):
            if key in opened and k != edge:
                raise RecipeError(f"the {key} is too small to be left open with {wall:g} mm walls")
        ends = {"start": first[1] if best[0] == 0 else ("flat", 0.0),
                "end": last[1] if best[-1] == len(x) - 1 else ("flat", 0.0)}
        x, loops = x[best], np.array([loops[k] for k in best])
        sections = _through(x, loops, self.smooth)
        total = ends["start"][1] + ends["end"][1]
        if total > 0.98 * (x[-1] - x[0]):
            ends = {key: (kind, r * 0.98 * (x[-1] - x[0]) / total) for key, (kind, r) in ends.items()}
        ease = {side: r - wall for side, r in self.ease.items() if r > 1.2 * wall}
        return self._rows(sections, x[0], x[-1], x, ends, ease)

    def lipped(self, through: set, wall: float) -> bool:
        """Whether an open side's rounded edge takes up more than the wall there, so that the inside
        keeps its floor, and is run out through that: straight down, and not along the rounding."""
        return any(self.ease.get(side, 0) > 0.6 * wall for side in through)

    def _stops(self, a: float, b: float) -> np.ndarray:
        """Where to work out the space inside: at the body's own sections and between them."""
        step = (self.b - self.a) / 14
        x = self.stations[(self.stations > a + step / 20) & (self.stations < b - step / 20)]
        x = np.unique(np.concatenate([[a], x, [b]]))
        if not self.smooth:
            return x
        more = np.arange(a + step, b - step / 2, step)
        return np.sort(np.concatenate([x, more[np.abs(more[:, None] - x).min(axis=1) > step / 4]]))

    def _begins(self, key: str, wall: float, opened: set) -> tuple[float, tuple[str, float]]:
        """How far in from an end the hollow begins, and how the hollow itself ends there."""
        kind, r = self.ends[key]
        if wall < 0:                                         # a bigger body: its ends are, too
            return wall, (kind, r - wall if kind != "flat" else 0.0)
        if kind == "edge":
            return wall, (kind, r - wall) if r > 1.5 * wall else ("flat", 0.0)
        if kind not in ("round", "point"):
            return wall, ("flat", 0.0)
        # The hollow's own tip has to stay a wall's thickness from every point round the end.
        rows = self.outside(lambda own: own)
        near = rows.along[:5] if key == "start" else rows.along[-5:]
        skin = _skin.follow(rows.along, rows.rows, rows.tangents, np.linspace(near[0], near[-1], 61)).reshape(-1, 3)
        deep, way = wall, 1 if key == "start" else -1
        tip = self.a if key == "start" else self.b
        for _ in range(3):
            loop = self._room(tip + way * deep, wall, set())
            if loop is None:
                break
            off = np.sum((skin[:, 1:] - self._floor(loop[None])[0])**2, axis=1)
            close = off < (0.98 * wall)**2
            reach = (skin[close, 0] - tip) * way + np.sqrt(wall**2 - off[close])
            deep = max(wall, reach.max(initial=0.0))
        if r > 1.5 * deep:
            return deep, (kind, r - deep)
        return max(r, wall), ("flat", 0.0)


class _Freeform(_Body):
    """Reads a freeform step and works out its sections.

    Inside, x runs along the body, y across it and z up it, whichever way it lies. A section is
    four quarters joined at its highest, lowest and widest points, each a quarter of a
    superellipse, so those four points are exactly where the silhouettes say.
    """

    def __init__(self, s: dict):
        axis = str(s.get("axis", "x")).strip().lower().lstrip("+")
        if axis not in ("x", "y", "z"):
            raise RecipeError("\"axis\" is the way the body runs: \"x\", \"y\" or \"z\"")
        standing = axis == "z"
        self.axis = axis
        self.order = {"x": [0, 1, 2], "y": [1, 0, 2], "z": [1, 2, 0]}[axis]    # x, y, z ← ours
        down, up, size = ("front", "back", "depth") if standing else ("bottom", "top", "height")
        wrong = ({"top", "bottom", "height"} if standing else {"front", "back", "depth"}) & set(s)
        if wrong:
            raise RecipeError(f"a body along {axis} is described by \"{down}\", \"{up}\" or \"{size}\", "
                              f"not {', '.join(sorted(wrong))}")
        self.sides = self.down, self.up = down, up
        self.size_name = size
        self._read_curves(s)
        flat = s.get("flat", [])
        flat = [flat] if isinstance(flat, str) else flat
        if not isinstance(flat, (list, dict)) or any(f not in self.sides for f in flat):
            raise RecipeError(f"\"flat\" is \"{down}\" or \"{up}\", both in a list, or with the radius of its edge: "
                              f"{{\"{down}\": 3}}")
        self.ease = {side: _length(flat, side) for side in flat} if isinstance(flat, dict) else {}
        waist = self.curves["waist"].y
        # With the widest line right at the bottom there is nothing below it: the sides come
        # straight down on to a flat face. (And the same at the top.)
        self.square = {down: bool(np.all(waist == 0)), up: bool(np.all(waist == 1))}
        self.flat = set(flat) | {side for side in self.sides if self.square[side]}
        self.ends = {key: _end(s, key, edges=True) for key in ("start", "end")}
        self._measure()
        self.step = (self.b - self.a) / 14

    def _read_curves(self, s: dict) -> None:
        down, up, size = self.down, self.up, self.size_name
        if size in s and up in s and down in s:
            raise RecipeError(f"give two of \"{up}\", \"{down}\" and \"{size}\"; the third follows")
        if self.axis == "z" and "width" in s and not {down, up, size} & set(s):
            s = {"shape": 2, **s, size: s["width"]}                 # as deep as it is wide: round
        edges = {"left", "right"} & set(s)
        if edges and (len(edges) == 1 or {"width", "center"} & set(s)):
            raise RecipeError("\"left\" and \"right\" go together, instead of \"width\" and \"center\": how far the "
                              "body reaches to each side of its axis")
        if not edges and "width" not in s or (size not in s and up not in s):
            needs = "\"width\"" if self.axis == "z" else f"\"width\" and \"{up}\" (or \"{size}\")"
            raise RecipeError(f"a freeform body along {self.axis} needs {needs}, each a number or [position, value] "
                              "points along it")
        self.curves = curves = {"waist": _Curve(s.get("waist", 0.5), "waist", 0, 1)}
        for key, low in (("width", 0), (size, 0), (up, None), (down, None), ("center", None), ("crest", None),
                         ("left", None), ("right", None)):
            if key in s:
                curves[key] = _Curve(s[key], key, low)
        shape = s.get("shape", 2.3)
        if not isinstance(shape, dict):
            shape = {down: shape, up: shape}
        elif not shape or set(shape) - {down, up}:
            raise RecipeError(f"\"shape\" can be given for each side as {{\"{up}\": …, \"{down}\": …}}")
        for side in self.sides:
            curves["shape " + side] = _Curve(shape.get(side, 2.3), "shape", 1, 20)

        drawn = [c for c in curves.values() if not c.fixed]
        if "span" in s:
            a, b = _vec(s["span"], 2, "span")
        elif drawn:
            a, b = min(c.x[0] for c in drawn), max(c.x[-1] for c in drawn)
        else:
            raise RecipeError("say where the body starts and ends along its axis: \"span\": [from, to]")
        if b - a < 10 * MIN_LENGTH:
            raise RecipeError("the body has no length: \"span\", or the points' positions, must run from a "
                              "lower to a higher number")
        for c in drawn:
            c.fit(a, b)
        self.a, self.b = float(a), float(b)
        x = np.unique(np.concatenate([[a, b], *[c.x for c in drawn]]))
        self.stations = x[(x >= a) & (x <= b)]

    # What the silhouettes say ------------------------------------------------------

    def _values(self, x: np.ndarray) -> dict:
        """Every measure of the sections at each x."""
        c, up, down, size = self.curves, self.up, self.down, self.size_name
        zero = np.zeros_like(x)
        if size in c:
            h = c[size](x)
            lo = c[up](x) - h if up in c else c[down](x) if down in c else -h / 2 if up == "back" else zero
            hi = lo + h
        else:
            lo, hi = c[down](x) if down in c else zero, c[up](x)
        waist = np.clip(c["waist"](x), 0 if self.square[down] else 0.02, 1 if self.square[up] else 0.98)
        if "left" in c:
            # Looking along the body: its left is +y when it runs along x, -x when along y or up.
            left, right = c["left"](x), c["right"](x)
            half, y = (left + right) / 2, (left - right) / 2 * (1 if self.axis == "x" else -1)
        else:
            half, y = c["width"](x) / 2, c["center"](x) if "center" in c else zero
        return {"half": half, "lo": lo, "hi": hi, "waist": lo + waist * (hi - lo), "y": y,
                "crest": c["crest"](x) if "crest" in c else zero,
                down: c["shape " + down](x), up: c["shape " + up](x)}

    def _measure(self) -> None:
        """Check the silhouettes make a body, and settle how long each end is."""
        x = np.unique(np.concatenate([np.linspace(self.a, self.b, 200), self.stations]))
        v = self._values(x)
        wide, high = 2 * v["half"], v["hi"] - v["lo"]
        if np.any(high < -1e-9):
            raise RecipeError(f"\"{self.up}\" is below \"{self.down}\" at {self.axis} = {x[np.argmin(high)]:.4g}")
        if np.any(np.abs(v["crest"]) > 0.95 * v["half"] + 1e-9):
            raise RecipeError("\"crest\" moves the highest line off the body; keep it within half the width")
        big = max(wide.max(), high.max())
        tiny = max(1e-3 * big, MIN_LENGTH)
        if min(wide.max(), high.max()) < tiny:
            raise RecipeError(f"the body has no {'width' if wide.max() < tiny else self.size_name}")
        thin = (wide < tiny) | (high < tiny)
        if np.any(thin[1:-1]):
            raise RecipeError(f"the body pinches to nothing at {self.axis} = {x[1:-1][thin[1:-1]][0]:.4g}; "
                              "it can only close at its ends")
        room = self.b - self.a
        self.wedge = set()              # ends closed to a line: "upright", like a bow, or "level"
        for key, k in (("start", 0), ("end", -1)):
            kind, size = self.ends[key]
            w, h = wide[k], high[k]
            if thin[k]:
                if kind != "flat":
                    raise RecipeError(f"the body already closes at its {key}, where its size goes to zero; "
                                      f"leave \"{key}\" out, or keep some width and height there to round off")
                self.ends[key] = ("closed", 0.0)
                if w >= tiny or h >= tiny:
                    self.wedge.add("level" if w >= tiny else "upright")
                continue
            if kind != "flat" and size is None:
                size = min(min(w, h) / (2 if kind == "round" else 1), 0.45 * room)
            if kind == "edge" and size > 0.49 * min(w, 2 * h if self.flat else h):
                raise RecipeError(f"a {size:g} mm edge is too big for the {w:.4g} × {h:.4g} mm {key}; use a "
                                  f"smaller one, or \"{key}\": \"round\"")
            self.ends[key] = (kind, size or 0.0)
        used = self.ends["start"][1] + self.ends["end"][1]
        if used > room + 1e-9:
            raise RecipeError(f"the two ends take {used:.4g} mm, more than the body's {room:.4g} mm length; "
                              "make them shorter")
        sharpest = min(self.curves["shape " + side].y.min() for side in self.sides)
        # A crease along the top and the keel, where the sections have a corner there or where the
        # body closes to an upright line, like a bow.
        self.creased = "upright" in self.wedge or sharpest < 1.6
        if len(self.wedge) == 2:
            raise RecipeError("one end closes to an upright line and the other to a level one; give one of them "
                              "some width or height")

    # Sections ----------------------------------------------------------------------

    def _sections(self, x: np.ndarray, steps: int = _QUARTER) -> np.ndarray:
        """The outline at each x, as (M, N, 2) points from the bottom up the right side, over
        the top and down the left."""
        v = self._values(x)
        out = []
        for k in range(len(x)):
            y, mid = v["y"][k], v["waist"][k]
            halves = []
            for side in (1, -1):
                widest = y + side * v["half"][k]
                parts = []
                for name, level, tip in ((self.down, v["lo"][k], y), (self.up, v["hi"][k], y + v["crest"][k])):
                    if self.square[name]:
                        parts.append(np.array([[widest, mid]]))
                        continue
                    cut = _CUT if name in self.flat else 1.0
                    q = _quarter(float(v[name][k]), cut, steps)
                    parts.append(np.column_stack([tip + (widest - tip) * q[:, 0],
                                                  mid + (level - mid) * q[:, 1] / cut]))
                halves.append(np.concatenate([parts[0][::-1], parts[1][1:]]))
            right, left = halves[0], halves[1][::-1]
            left = left if self.up in self.flat else left[1:]
            out.append(np.concatenate([right, left if self.down in self.flat else left[:-1]]))
        return np.array(out)

    def _corners(self, ease=()) -> list[int]:
        rise = _QUARTER + _EASED * (self.down in ease)          # from the bottom up to the widest point
        half = _QUARTER * sum(not q for q in self.square.values()) + 1 + _EASED * len(ease)  # points up one side
        total = 2 * half - (self.up not in self.flat) - (self.down not in self.flat)
        out = []
        if self.up in self.flat:
            out += [half - 1, half]
        elif self.creased:
            out.append(half - 1)
        if self.down in self.flat:
            out += [0, total - 1]
        elif self.creased or self.up in self.flat:
            out.append(0)
        if "level" in self.wedge and not any(self.square.values()):
            out += [rise, total - rise - (self.down in self.flat)]
        return sorted(out)

    def _placed(self, points: np.ndarray) -> np.ndarray:
        return points[..., self.order]

    def where(self, _, point: np.ndarray) -> str:
        at = point["xyz".index(self.axis)]
        return (f"near {self.axis} = {at:.4g}; the silhouettes change too fast there for the size of the body — "
                "spread the change over more length, or make the end shorter")

    def _room(self, x: float, wall: float, through: set):
        """The outline of the space inside at x, in step with the outside's, or None."""
        steps = 5 * _QUARTER
        x = min(max(x, self.a), self.b)
        d = 0.5 * abs(wall)                       # wide enough not to see the curves' own joints
        lo, hi = max(x - d, self.a), min(x + d, self.b)
        before, loop, after = self._sections(np.array([lo, x, hi]), steps)
        pace = (after - before) / (hi - lo)
        bend = np.zeros_like(pace)
        if lo < x < hi:
            bend = 2 * ((after - loop) / (hi - x) - (loop - before) / (x - lo)) / (hi - lo)
        top = steps * sum(not q for q in self.square.values())      # the last point up the right side
        floors = []
        for side, pick, sign in ((self.down, 0, 1), (self.up, top, -1)):
            if side in self.flat:
                move = -0.1 * wall if side in through else wall * math.hypot(1, pace[pick, 1])
                floors.append((0.0, -sign, -sign * (loop[pick, 1] + sign * move)))
        return _skin.inset(loop, pace, bend, wall, floors, (loop[0, 0] if self.down not in self.flat else 0,
                                                            loop[top, 0] if self.up not in self.flat else 0),
                           _QUARTER * sum(not q for q in self.square.values()) + 1)


def _round_start(run: np.ndarray, share: float) -> np.ndarray:
    """A section's points from one corner of its flat side round to the other, with the first of
    the two rounded: _EASED more points, the rest of its quarter moved up to make room.

    The radius is a *share* of the quarter's length, so the points keep their spacing from one
    section to the next and the surface through them stays smooth right to a closed end.
    """
    corner, across = run[0], run[-1] - run[0]
    side = run[:_QUARTER + 1]
    reach = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(side, axis=0), axis=1))])
    width = np.linalg.norm(across)
    if np.min(np.diff(reach)) < 1e-12:                               # the point of a closed end
        return np.concatenate([np.repeat(run[:1], _EASED, axis=0), run])
    across = across / max(width, 1e-9)
    slopes = _skin.slopes(reach, side, hold=False)
    angle = math.acos(min(max(float(slopes[0] @ across) / np.linalg.norm(slopes[0]), -1.0), 1.0))
    back = min(share / math.tan(angle / 2), 0.8) * reach[-1]         # from the corner to where the side starts,
    inward = min(back, 0.4 * width)                                  # and to where the flat does
    end = _skin.follow(reach, side, slopes, np.array([back, 1.001 * back]))
    way = (end[1] - end[0]) / np.linalg.norm(end[1] - end[0])
    pull = 1 - 4 / 3 * math.tan((math.pi - angle) / 4) * math.tan(angle / 2)
    t = np.linspace(0, 1, _EASED + 1)[:, None]
    bend = ((1 - t)**3 * (corner + across * inward) + 3 * t * (1 - t)**2 * (corner + across * inward * pull)
            + 3 * t**2 * (1 - t) * (end[0] - way * back * (1 - pull)) + t**3 * end[0])
    rest = _skin.follow(reach, side, slopes, back + (reach[-1] - back) * reach[1:] / reach[-1])
    return np.concatenate([bend, rest, run[_QUARTER + 1:]])


def _quarter(n: float, cut: float = 1.0, steps: int = _QUARTER) -> np.ndarray:
    """Points round a quarter of the superellipse |x|ⁿ + |y|ⁿ = 1, from (1, 0) up to y = *cut*.

    Spaced half by distance and half by how much the curve turns, so the corner of a nearly
    square one gets its share.
    """
    half = 0.5 ** (1 / n)                        # where x = y
    end = 0.0 if cut >= 1 else (1 - cut**n) ** (1 / n)
    up = np.linspace(0, min(half, cut), 60)
    pts = np.column_stack([(1 - up**n) ** (1 / n), up])
    if cut > half:
        x = half + (end - half) * np.linspace(0, 1, 60)[1:]
        pts = np.concatenate([pts, np.column_stack([x, (1 - x**n) ** (1 / n)])])
    return _skin.respace(pts, steps + 1)


# ── Outlines of profiles ─────────────────────────────────────────────────────

def _faces(shape) -> list:
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    faces, ex = [], TopExp_Explorer(shape, TopAbs_FACE)
    while ex.More():
        faces.append(TopoDS.Face_s(ex.Current()))
        ex.Next()
    return faces


class _Outline:
    """A profile's outline as a closed run of points in the profile's own plane (u, v), which can
    be read at any distance round it."""

    def __init__(self, points: np.ndarray, kinds: list, joints: list[int]):
        self.points = points                                    # (K, 2), anticlockwise, not repeated
        self.kinds, self.joints = kinds, joints                 # an edge's kind, and where each starts
        step = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
        self.reach = np.concatenate([[0.0], np.cumsum(step)])
        self.length = float(self.reach[-1])

    @classmethod
    def of(cls, profile, what: str = "profile") -> "_Outline":
        """The outline of a profile, drawn on XY."""
        if isinstance(profile, dict) and profile.get("holes"):
            raise RecipeError(f"the {what} can't have holes here; use \"wall\" for a hollow one, or cut the "
                              "hole out with another step")
        return cls.round(_faces(_profile_face(profile, "XY", 0.0))[0], np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))

    @classmethod
    def round(cls, face, u, v) -> "_Outline":
        """The outside of a flat face, along its axes."""
        from OCP.BRepAdaptor import BRepAdaptor_Curve
        from OCP.BRepTools import BRepTools, BRepTools_WireExplorer
        from OCP.GeomAbs import GeomAbs_Circle, GeomAbs_Line
        from OCP.TopAbs import TopAbs_REVERSED

        ex = BRepTools_WireExplorer(BRepTools.OuterWire_s(face), face)
        runs, kinds = [], []
        while ex.More():
            edge = ex.Current()
            c = BRepAdaptor_Curve(edge)
            line = c.GetType() == GeomAbs_Line
            t = np.linspace(c.FirstParameter(), c.LastParameter(), 2 if line else 181)
            pts = np.array([_np(c.Value(float(x))) for x in t]) @ np.column_stack([u, v])
            runs.append(pts[::-1] if edge.Orientation() == TopAbs_REVERSED else pts)
            kinds.append("line" if line else "arc" if c.GetType() == GeomAbs_Circle else "curve")
            ex.Next()
        if not runs:
            raise RecipeError("the profile has no outline")
        points = np.concatenate([r[:-1] for r in runs])
        x, y = points[:, 0], points[:, 1]
        if float(x @ np.roll(y, -1) - y @ np.roll(x, -1)) < 0:
            runs, kinds = [r[::-1] for r in runs[::-1]], kinds[::-1]
            points = np.concatenate([r[:-1] for r in runs])
        return cls(points, kinds, list(np.cumsum([0] + [len(r) - 1 for r in runs[:-1]])))

    def moved(self, turn: np.ndarray, shift) -> "_Outline":
        """The outline turned (and perhaps turned over) and shifted; still anticlockwise."""
        pts = self.points @ turn.T + shift
        if np.linalg.det(turn) > 0:
            return _Outline(pts, self.kinds, self.joints)
        n = len(pts)
        ends = [(j, (self.joints[k + 1] if k + 1 < len(self.joints) else n)) for k, j in enumerate(self.joints)]
        order = [(n - b) % n for _, b in ends][::-1]
        return _Outline(np.roll(pts[::-1], 1, axis=0), self.kinds[::-1], order)

    @property
    def middle(self) -> np.ndarray:
        """The centre of its area."""
        p, q = self.points, np.roll(self.points, -1, axis=0)
        cross = p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]
        if abs(cross.sum()) < 1e-9:
            return p.mean(axis=0)
        return ((p + q) * cross[:, None]).sum(axis=0) / (3 * cross.sum())

    @property
    def half(self) -> np.ndarray:
        return np.ptp(self.points, axis=0) / 2

    def at(self, distance) -> np.ndarray:
        """Points at distances round the outline, on its curves and not on the chords between the
        points kept of them: an end has to meet a true circle of the same size."""
        d = np.mod(np.asarray(distance, float), self.length)
        closed = np.concatenate([self.points, self.points[:1]])
        n = len(self.points)
        k = np.clip(np.searchsorted(self.reach, d, side="right") - 1, 0, n - 1)
        # Each is read off the cubic through the four nearest points of the same edge.
        starts = np.array([0, *self.joints[1:], n])
        edge = np.searchsorted(starts, k, side="right") - 1
        count = np.minimum(starts[edge + 1] - starts[edge], 3) + 1
        first = np.clip(k - 1, starts[edge], starts[edge + 1] + 1 - count)
        node = first[:, None] + np.minimum(np.arange(4), count[:, None] - 1)
        x = self.reach[node]
        out = np.zeros((len(d), 2))
        for i in range(4):
            share = (i < count).astype(float)
            for j in range(4):
                if j != i:
                    use = (i < count) & (j < count)
                    share[use] *= (d[use] - x[use, j]) / (x[use, i] - x[use, j])
            out += share[:, None] * closed[node[:, i]]
        return out

    def _turns(self) -> tuple[np.ndarray, list[int]]:
        """How much the outline turns at each of its points, and which of its joints are corners."""
        step = np.roll(self.points, -1, axis=0) - self.points
        before = np.roll(step, 1, axis=0)
        turn = np.arctan2(before[:, 0] * step[:, 1] - before[:, 1] * step[:, 0], (before * step).sum(axis=1))
        corners = []
        for k, j in enumerate(self.joints):
            # Between chords, so a curve's own bend is in it: half of what it does a point further on.
            bend = turn[j - 1] if self.kinds[k - 1] != "line" else 0.0
            bend += turn[(j + 1) % len(turn)] if self.kinds[k] != "line" else 0.0
            if abs(turn[j] - bend / 2) > math.radians(6):
                corners.append(j)
        return turn, corners

    def corners(self) -> list[float]:
        """Distances round the outline at which it turns a corner."""
        return [float(self.reach[j]) for j in self._turns()[1]]

    def turning(self) -> np.ndarray:
        """How much the outline has turned by each of its points (corners, and the ends of straight
        sides, apart)."""
        turn, apart = self._turns()
        turn = np.abs(turn)
        turn[apart + [j for k, j in enumerate(self.joints) if "line" in (self.kinds[k], self.kinds[k - 1])]] = 0
        return np.concatenate([np.cumsum(turn) - turn / 2, [turn.sum() + turn[0] / 2]])


def _in_step(outlines: list[_Outline]) -> tuple[list[np.ndarray], list[int]]:
    """The outlines as points in step with one another, and the columns where sides meet.

    Outlines with the same sides are matched side by side, so a flat side stays flat. Otherwise
    corner meets corner; a round section facing a square one is divided where its corners point.
    Each outline is matched with the one before it the way round that moves its points least, so
    a run of them never twists unless they are turned on purpose.
    """
    same = len(outlines[0].joints) > 1 and all(
        _same_sides(a, b) for a, b in zip(outlines[:-1], outlines[1:]))
    marks = [[o.reach[j] for j in o.joints] if same else o.corners() for o in outlines]
    most = max(len(m) for m in marks)
    if most == 0:
        starts = [0.0]
        for a, b in zip(outlines[:-1], outlines[1:]):
            starts.append(_best_start(a, starts[-1], b))
        splits = [[s] for s in starts]
    else:
        splits = _matched_corners(outlines, marks, most)
        if most == 1:
            splits = [[s[0], s[0] + o.length / 2] for s, o in zip(splits, outlines)]
    sides = len(splits[0]) if most else 1
    columns: list[list[np.ndarray]] = [[] for _ in outlines]
    corners, at = [], 0
    for j in range(sides):
        spans = []
        for o, split in zip(outlines, splits):
            a = split[j]
            b = split[j + 1] if j + 1 < sides else split[0] + o.length
            spans.append((a, b + (o.length if b <= a + 1e-12 else 0)))
        read = [_read(o, *span) for o, span in zip(outlines, spans)]
        shares = _close_enough(read, [2 * o.half.max() for o in outlines], _columns(read, not most), not most)
        corners.append(at)
        at += len(shares) - 1
        for k, (_, at_share) in enumerate(read):
            columns[k].append(at_share(shares[:-1]))
    return [np.concatenate(c) for c in columns], corners if most else []


def _same_sides(a: _Outline, b: _Outline) -> bool:
    n = len(a.kinds)
    return n == len(b.kinds) and any(a.kinds == b.kinds[k:] + b.kinds[:k] for k in range(n))


def _best_start(a: _Outline, start: float, b: _Outline) -> float:
    """Where on smooth outline *b* to start, so its points lie nearest *a*'s."""
    share = np.linspace(0, 1, 72, endpoint=False)
    p = (a.at(start + share * a.length) - a.middle) / a.half.max()
    best = min(range(72), key=lambda k: float(
        (((b.at((share + k / 72) * b.length) - b.middle) / b.half.max() - p) ** 2).sum()))
    return best / 72 * b.length


def _matched_corners(outlines, marks, most) -> list[list[float]]:
    """Each outline divided at *most* places, in step with the first that has that many."""
    if most > 16 and any(len(m) != most for m in marks):
        raise RecipeError(f"the sections have different numbers of corners ({min(map(len, marks))} and {most}); "
                          "give them the same number, or make the simpler one a smooth curve")
    first = next(k for k, m in enumerate(marks) if len(m) == most)
    out: list = [None] * len(outlines)
    out[first] = list(marks[first])
    for order in (range(first + 1, len(outlines)), range(first - 1, -1, -1)):
        previous = first
        for k in order:
            out[k] = _match(outlines[previous], out[previous], outlines[k], marks[k], most)
            previous = k
    return out


def _match(a: _Outline, split: list[float], b: _Outline, marks: list[float], most: int) -> list[float]:
    from itertools import combinations

    def placed(o, d):
        return (o.at(d) - o.middle) / o.half

    goal = placed(a, split)
    if not marks:
        # Nothing to hold on to: divided in the directions the other's corners point.
        rim = (b.points - b.middle) / b.half
        rim = rim / np.linalg.norm(rim, axis=1, keepdims=True)
        way = goal / np.linalg.norm(goal, axis=1, keepdims=True)
        marks = [_aimed(b, rim, w) for w in way]
        spread = np.mod(np.diff(marks + marks[:1]), b.length)
        if spread.sum() > 1.5 * b.length or spread.min() < 1e-3 * b.length:      # not in order
            gaps = np.mod(np.diff(np.append(split, split[0] + a.length)), a.length * (1 + 1e-12)) / a.length
            marks = [marks[0] + b.length * float(g) for g in np.concatenate([[0], np.cumsum(gaps)[:-1]])]
        return _rising(marks, b.length)
    here = placed(b, marks)
    n = len(marks)
    best = None
    for slots in combinations(range(most), n):
        for k in range(n):
            turned = np.roll(np.arange(n), -k)
            cost = float(((goal[list(slots)] - here[turned]) ** 2).sum())
            if best is None or cost < best[0] - 1e-9:
                best = (cost, slots, turned)
    _, slots, turned = best
    out: list = [None] * most
    for s, j in zip(slots, turned):
        out[s] = marks[j]
    # The corners it doesn't have fall part of the way along its sides, as they do on the other's.
    for i, s in enumerate(slots):
        after = slots[(i + 1) % n]
        gap = (after - s) % most or most
        whole = (split[after] - split[s]) % a.length or a.length
        mine = (out[after] - out[s]) % b.length or b.length
        for step in range(1, gap):
            share = ((split[(s + step) % most] - split[s]) % a.length) / whole
            out[(s + step) % most] = out[s] + mine * share
    return _rising(out, b.length)


def _aimed(o: _Outline, rim: np.ndarray, way: np.ndarray) -> float:
    """Distance round an outline to where it lies in a direction from its middle."""
    k = int(np.argmax(rim @ way))
    best = o.reach[k]
    # Between this point and its neighbours, where the direction is met exactly.
    for j in (k - 1, k):
        p, q = rim[j % len(rim)], rim[(j + 1) % len(rim)]
        u, v = p[0] * way[1] - p[1] * way[0], q[0] * way[1] - q[1] * way[0]
        if u * v <= 0 and u != v:
            size = o.reach[j % len(rim) + 1] - o.reach[j % len(rim)]
            best = o.reach[j % len(rim)] + size * u / (u - v)
    return float(best)


def _rising(marks: list[float], length: float) -> list[float]:
    out = [marks[0] % length]
    for m in marks[1:]:
        step = (m - out[-1]) % length
        out.append(out[-1] + step)
    return out


def _read(o: _Outline, a: float, b: float):
    """How to read a side of an outline, as a function of the share of it gone by: half by distance
    and half by how much it turns. A tight corner then falls at the same share of the side in every
    section that has one, however long the sides beside it are, and the surface runs along it
    instead of rippling across it."""
    grid = np.linspace(0, 1, 721)
    laps, rest = np.divmod(a + (b - a) * grid, o.length)
    turn = o.turning()
    turned = np.interp(rest, o.reach, turn) + laps * (turn[-1] - turn[0])
    turned = turned - turned[0]
    share = grid + turned / max(turned[-1], 1.0)
    share = share / share[-1]
    return float(turned[-1]), lambda t: o.at(a + (b - a) * np.interp(t, share, grid))


def _columns(sides, closed: bool) -> np.ndarray:
    """Shares of a side at which to read each section's: enough of them for how much they turn."""
    most = max(turned for turned, _ in sides)
    if most < 1e-3:
        return np.array([0.0, 1.0])
    count = math.ceil(most / math.radians(6.5 if closed else 7.5))
    return np.linspace(0, 1, int(np.clip(count, 48 if closed else 6, 96 if closed else 64)) + 1)


_STRAY = 1e-5                       # how far a section may stray from its profile, for its size
_MAX_COLUMNS = 200                  # ... as long as that takes no more points than this on a side


def _close_enough(sides, sizes, shares: np.ndarray, closed: bool) -> np.ndarray:
    """More shares where a curve through the points there would leave one of the outlines, which it
    does beside a place where an arc meets a straight."""
    if len(shares) == 2:
        return shares
    for _ in range(8):
        new = (shares[1:] + shares[:-1]) / 2
        rows = np.array([np.column_stack([read(shares), 0 * shares]) for _, read in sides])
        off = np.zeros(len(new))
        for (_, read), size, run in zip(sides, sizes, _skin.between(rows, closed)):
            on = read(new)
            way = read(np.minimum(new + 1e-4, 1)) - read(new - 1e-4)
            way = way / np.maximum(np.linalg.norm(way, axis=1), 1e-300)[:, None]
            gap = run[:, :2] - on
            off = np.maximum(off, np.abs(gap[:, 0] * way[:, 1] - gap[:, 1] * way[:, 0]) / size)
        add = off > _STRAY
        if not np.any(add) or len(shares) + np.count_nonzero(add) > _MAX_COLUMNS:
            break
        shares = np.sort(np.concatenate([shares, new[add]]))
    return shares


def _moved_in(points: np.ndarray, corners: list[int], depth) -> np.ndarray | None:
    """An outline's points moved in by *depth* (a number, or one per point), each corner to where
    its two sides then meet. None where that folds the outline over itself."""
    n = len(points)
    depth = np.broadcast_to(np.asarray(depth, float), (n,))
    after, before = np.roll(points, -1, axis=0) - points, points - np.roll(points, 1, axis=0)

    def out(step):
        return np.column_stack([step[:, 1], -step[:, 0]]) / np.maximum(np.linalg.norm(step, axis=1), 1e-300)[:, None]

    a, b = out(before), out(after)
    corner = np.zeros(n, bool)
    corner[corners] = True
    mean = a + b
    mean /= np.maximum(np.linalg.norm(mean, axis=1), 1e-9)[:, None]
    # At a corner both sides move in, so the corner itself moves further.
    stretch = np.where(corner, 1 / np.maximum((mean * b).sum(axis=1), 0.1), 1.0)
    moved = points - mean * (depth * stretch)[:, None]
    for c, end in zip(corners, corners[1:] + corners[:1]):
        side = np.arange(c, end + (n if end <= c else 0) + 1)
        if len(side) > 2:
            moved[side[1:-1] % n] = _side_between(points[side % n], moved[side % n], depth[side % n], out)
    back = ((np.roll(moved, -1, axis=0) - moved) * after).sum(axis=1)
    if np.any(back <= 0):
        return None
    x, y = moved[:, 0], moved[:, 1]
    return moved if float(x @ np.roll(y, -1) - y @ np.roll(x, -1)) > 0 else None


def _room_within(loop: np.ndarray, corners: list[int], depth: np.ndarray) -> np.ndarray | None:
    """The outline of what is left when an outline is moved in by *depth* (one per point), in step
    with it and so with the insides of its neighbours; None when nothing is.

    Where the outline turns more tightly than it moves in, the sides cross before they get to
    where they were going, and what is past the crossing is left out.
    """
    starts = corners or [0]
    counts = [((b - a) % len(loop) or len(loop)) for a, b in zip(starts, starts[1:] + starts[:1])]
    run, columns, deep = _moved_sides(loop, starts, counts, depth, bool(corners))
    # Walk round from the points furthest from the outline, for it may have come apart.
    step = np.roll(loop, -1, axis=0) - loop
    size = np.maximum((step**2).sum(axis=1), 1e-300)
    off = run[:, None] - loop[None]
    t = np.clip((off * step).sum(axis=2) / size, 0, 1)
    spare = np.linalg.norm(off - step * t[:, :, None], axis=2).min(axis=1) - np.abs(deep)
    spare[deep == 0] = -math.inf                # (a corner put in)
    crossings = _crossings(run)
    best, most, seen = None, 0.0, np.zeros(len(run), bool)
    for tried in range(60):                     # the little folds at its corners can come first
        k = int(np.argmax(np.where(seen, -math.inf, spare)))
        if seen[k] or spare[k] < -0.1 * abs(deep[k]) or (best and tried >= 4):
            break
        line, at, passed = _walked(run, columns, crossings, k, len(loop))
        seen[k], seen[passed] = True, True
        if line is not None:
            x, y = line.T
            area = float(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2
            if area > most and np.ptp(line, axis=0).min() > 0.3 * float(np.abs(depth).min()):
                best, most = (line, at), area
    return _shared_out(*best, starts, counts, loop, float(np.abs(depth).min())) if best else None


def _run_out(room: np.ndarray, side: int, wall: float, past: float) -> np.ndarray:
    """The room with its floor taken out: the two ends of that straight side (the column it begins
    at is *side*) carried on down through the wall and *past* it, the way the walls beside it run,
    but never in under the body where its edge is rounded."""
    n, room = len(room), room.copy()
    a, b = side, (side + 1) % n
    along = room[b] - room[a]
    along = along / max(np.linalg.norm(along), 1e-12)
    down = np.array([along[1], -along[0]])
    for c, on, out in ((a, -1, -1), (b, 1, 1)):
        far = next((j for j in range(1, n // 4) if np.linalg.norm(room[(c + on * j) % n] - room[c]) > 0.3 * wall), 1)
        way = room[c] - room[(c + on * far) % n]
        lean = np.clip(out * float(way @ along) / max(float(way @ down), 1e-9), 0, 1)
        room[c] = room[c] + (down + along * out * lean) * (wall + past)
    return room


def _moved_sides(loop, starts, counts, depth, sharp: bool):
    """The sides of an outline read finely and moved in, joined end to end into one run that may
    cross itself: its points, the column each came from, and how far in it went."""
    more = max(2, round(300 / len(loop)))
    sides = []
    for a, count in zip(starts, counts):
        pick = np.arange(a, a + count + 1) % len(loop)
        side = loop[pick]
        reach = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(side, axis=0), axis=1))])
        column = np.linspace(0, count, count * more + 1)
        fine = np.interp(column, np.arange(count + 1), reach)
        bends = _skin.slopes(reach, side, hold=False, round_again=not sharp)
        here = _skin.follow(reach, side, bends, fine)
        way = _skin.follow(reach, side, bends, np.minimum(fine + 1e-4 * reach[-1], reach[-1]))
        way = way - _skin.follow(reach, side, bends, np.maximum(fine - 1e-4 * reach[-1], 0))
        way /= np.linalg.norm(way, axis=1)[:, None]
        d = np.interp(fine, reach, depth[pick])
        sides.append((here - np.column_stack([way[:, 1], -way[:, 0]]) * d[:, None], way, a + column, d))
    if not sharp:
        p, _, column, d = sides[0]
        return p[:-1], column[:-1], d[:-1]
    run, columns, deep = [], [], []
    for (p, way, column, d), (q, way2, _, d2) in zip(sides, sides[1:] + sides[:1]):
        run.append(p), columns.append(column), deep.append(d)
        # The corner is where the two sides meet; one that stops short of it is carried on to it.
        a, b, u, v = p[-1], q[0], way[-1], way2[0]
        across = float(u[0] * v[1] - u[1] * v[0])
        if abs(across) < 0.02:
            continue
        on = float((b - a)[0] * v[1] - (b - a)[1] * v[0]) / across
        back = float((b - a)[0] * u[1] - (b - a)[1] * u[0]) / across             # how far on from q[0] they meet
        most = 10 * max(abs(d[-1]), abs(d2[0]))
        if on > most or back < -most or (on < 0 and back > 0):
            continue
        nudge = 1e-3 * max(abs(d[-1]), abs(d2[0]))
        corner = a + u * on
        if on < 0:
            corner = corner - v * nudge
        elif back > 0:
            corner = corner + u * nudge
        run.append(corner[None]), columns.append(column[-1:]), deep.append(np.zeros(1))
    return np.concatenate(run), np.concatenate(columns), np.concatenate(deep)


def _crossings(run: np.ndarray) -> dict:
    """Where a closed run of points crosses itself: for each step of it that does, how far along
    that step, the step it crosses and how far along that one, in order."""
    step = np.roll(run, -1, axis=0) - run
    gap = run[None] - run[:, None]
    across = step[:, None, 0] * step[None, :, 1] - step[:, None, 1] * step[None, :, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (gap[..., 0] * step[None, :, 1] - gap[..., 1] * step[None, :, 0]) / across
        u = (gap[..., 0] * step[:, None, 1] - gap[..., 1] * step[:, None, 0]) / across
    n = len(run)
    beside = np.abs(np.arange(n)[:, None] - np.arange(n))
    hit = (beside > 1) & (beside < n - 1) & (t >= 0) & (t < 1) & (u >= 0) & (u < 1)
    out: dict = {}
    for i, j in zip(*np.nonzero(hit)):
        out.setdefault(int(i), []).append((float(t[i, j]), int(j), float(u[i, j])))
    return {i: sorted(v) for i, v in out.items()}


def _walked(run, columns, crossings: dict, first: int, n: int):
    """Round the inside of a run from one of its points, changing over wherever it crosses itself.
    Returns the points, the column each is at (two for a crossing, so it comes twice) and the
    steps passed; no points if it didn't come back to where it began."""
    step = np.roll(run, -1, axis=0) - run
    line, at, passed = [run[first]], [columns[first]], [first]
    i, t = first, 0.0

    def column(i, t):
        a, b = columns[i], columns[(i + 1) % len(run)]
        return a + (b + (n if b < a - n / 2 else 0) - a) * t

    for _ in range(2 * len(run)):
        ahead = next((c for c in crossings.get(i, ()) if c[0] > t + 1e-12), None)
        if ahead:
            p = run[i] + step[i] * ahead[0]
            line += [p, p]
            at += [column(i, ahead[0]), column(*ahead[1:])]
            i, t = ahead[1], ahead[2]
        else:
            i, t = (i + 1) % len(run), 0.0
            if i == first:
                return np.array(line), np.array(at), passed
            line.append(run[i]), at.append(columns[i])
        passed.append(i)
    return None, None, passed


def _shared_out(line, at, starts: list[int], counts: list[int], loop: np.ndarray, depth: float) -> np.ndarray:
    """A closed run of points read once for every column of the outline it came from. Where columns
    have gone, the ones beside them are spread out to make good; a side that has gone altogether
    keeps a sliver where it was."""
    n = len(loop)
    reach = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(np.vstack([line, line[:1]]), axis=0), axis=1))])
    whole = float(reach[-1])
    # Counted on from the first point without going back, once round.
    on = np.maximum.accumulate(np.concatenate([[0.0], np.cumsum((np.diff(at) + n / 2) % n - n / 2)]))
    on, where = np.append(np.minimum(on, n), n) + at[0], reach
    place = np.arange(starts[0], starts[0] + n + 1, dtype=float)
    laps = np.floor((place - at[0]) / n)
    place = np.interp(place - laps * n, on, where) + laps * whole
    edges = np.array([a - starts[0] for a in starts] + [n])
    size = np.diff(place[edges])
    least = 0.004 * whole
    begin = place[edges[:-1]].copy()
    if len(starts) > 1 and size.min() < least:
        gone = size < least
        size = np.where(gone, least, size)
        size *= whole / size.sum()
        begin = begin[0] - (least / 2 if gone[0] else 0) + np.concatenate([[0], np.cumsum(size[:-1])])
    outer = np.linalg.norm(np.roll(loop, -1, axis=0) - loop, axis=1)
    closed = np.vstack([line, line[:1]])
    out = []
    for a, count, start, long in zip(starts, counts, begin, size):
        k = a - starts[0]
        step = np.diff(place[k:k + count + 1])
        # Never so close that a corner between two of them is sharper than a surface should turn.
        apart = np.maximum(0.5 * outer[np.arange(a, a + count) % n], 0.12 * depth)
        step = np.maximum(step, np.minimum(apart, 0.8 * long / count))
        d = start + np.concatenate([[0], np.cumsum(step)[:-1]]) * long / step.sum()
        out.append(np.column_stack([np.interp(d % whole, reach, closed[:, i]) for i in (0, 1)]))
    return np.roll(np.concatenate(out), starts[0], axis=0)


def _side_between(side: np.ndarray, moved: np.ndarray, depth: np.ndarray, out) -> np.ndarray:
    """The points inside a side that has moved in, spread again over what its corners leave of it:
    near a corner they would otherwise pass it."""
    reach = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(side, axis=0), axis=1))])
    run = moved.copy()
    ends = out(np.array([side[1] - side[0], side[-1] - side[-2]]))
    cut = [0.0, reach[-1]]
    for j, (at, then, way) in enumerate(((0, 1, 1), (-1, -2, -1))):
        own = side[at] - ends[j] * depth[at]                # where this side alone would go
        step = side[then] - side[at]
        step = step / np.linalg.norm(step)
        short = float((moved[at] - own) @ step)
        if short > 1e-9:                                    # the corner is further along it
            run[at] = own
            cut[j] += way * short
    if cut == [0.0, reach[-1]] or cut[1] - cut[0] < 1e-6 * reach[-1]:
        return moved[1:-1]
    at = cut[0] + (cut[1] - cut[0]) * reach[1:-1] / reach[-1]
    return _skin.follow(reach, run, _skin.slopes(reach, run, hold=False), at)


def _parallel(o: _Outline, depth: float) -> list[_Outline]:
    """The outline moved in by *depth* (out, if negative), without what would fold over: several
    outlines if it comes apart, none if nothing is that deep. Unlike _moved_in they aren't in
    step with the one they came from."""
    d = np.unique(np.concatenate([np.linspace(0, o.length, 721)[:-1], o.reach[o.joints]]))
    pts = o.at(d)
    step = np.roll(pts, -1, axis=0) - pts
    size = np.linalg.norm(step, axis=1)
    pts, step, size = pts[size > 1e-9], step[size > 1e-9], size[size > 1e-9]
    after = np.column_stack([step[:, 1], -step[:, 0]]) / size[:, None]
    before = np.roll(after, 1, axis=0)
    # One moved point per point, or two where a corner leaves them apart.
    mean = after + before
    mean /= np.maximum(np.linalg.norm(mean, axis=1), 1e-9)[:, None]
    corner = (after * before).sum(axis=1) < math.cos(math.radians(6))
    run, out = [], []
    for k in range(len(pts)):
        for way in (before[k], after[k]) if corner[k] else (mean[k],):
            run.append(pts[k] - depth * way)
            out.append(way)
    run, out = np.array(run), np.array(out)
    off = run[:, None] - pts[None]
    t = np.clip((off * step).sum(axis=2) / size**2, 0, 1)
    gap = np.linalg.norm(off - step * t[:, :, None], axis=2).min(axis=1)
    keep = gap > abs(depth) * (1 - 1e-3) - 1e-6
    # What is left is in runs; each goes on with the one that starts where it ends.
    if np.all(keep):
        runs = [np.arange(len(run))]
    else:
        turned = np.roll(np.arange(len(run)), -int(np.argmin(keep)))
        runs = [r for r in np.split(turned, np.flatnonzero(np.diff(keep[turned].astype(int))) + 1) if keep[r[0]]]
    if not runs:
        return []
    starts, ends = run[[r[0] for r in runs]], run[[r[-1] for r in runs]]
    then = np.argmin(np.linalg.norm(ends[:, None] - starts[None], axis=2), axis=1)
    if len(set(then.tolist())) < len(runs):
        then = np.roll(np.arange(len(runs)), -1)
    loops, left = [], set(range(len(runs)))
    while left:
        k, pieces = min(left), []
        while k in left:
            left.remove(k)
            pieces.append(runs[k])
            k = int(then[k])
        if loop := _joined_up(run, out, np.concatenate(pieces), abs(depth), o.length / 720):
            loops.append(loop)
    return loops


def _joined_up(run, out, order, depth: float, step: float) -> _Outline | None:
    """One closed outline through the kept points, with the corners between them put back."""
    kept = []
    for j, k in enumerate(order):
        then = order[(j + 1) % len(order)]
        jump = run[then] - run[k]
        if np.linalg.norm(jump) < 1e-6:
            continue
        kept.append(run[k])
        a, b = out[k], out[then]
        if abs(a[0] * b[1] - a[1] * b[0]) > 0.1:
            t = np.linalg.solve(np.array([a, b]), [a @ run[k], b @ run[then]])
            # The corner between them, if it lies ahead of one and behind the other.
            ahead, behind = (t - run[k]) @ [-a[1], a[0]], (run[then] - t) @ [-b[1], b[0]]
            if min(ahead, behind) > 1e-3 * depth and ahead < 3 * depth:
                kept.append(t)
    pts = np.array(kept)
    if len(pts) < 4:
        return None
    pts = pts[np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1) > 0.1 * step]
    x, y = pts.T
    if float(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2 < 4 * step**2:
        return None
    way = np.roll(pts, -1, axis=0) - pts
    before = np.roll(way, 1, axis=0)
    turn = np.abs(np.arctan2(before[:, 0] * way[:, 1] - before[:, 1] * way[:, 0], (before * way).sum(axis=1)))
    joints = np.flatnonzero(turn > math.radians(20)).tolist()
    return _Outline(pts, ["curve"] * len(joints), joints)


# ── Placing profiles in space ────────────────────────────────────────────────

def _upright(normal: np.ndarray, up=None) -> tuple[np.ndarray, np.ndarray]:
    """The directions a profile's two axes point in, on a plane facing *normal*.

    The second points up (+Z, or +Y on a level plane) and the first towards +X (or +Y when the
    plane faces along X), which is also how "XY", "XZ" and "YZ" are drawn on.
    """
    if up is None:
        up = np.array([0.0, 0.0, 1.0]) if abs(normal[2]) < 0.999 else np.array([0.0, 1.0, 0.0])
    v = up - normal * float(up @ normal)
    if np.linalg.norm(v) < 1e-6:
        raise RecipeError("\"up\" points along the path; choose a direction across it")
    v = v / np.linalg.norm(v)
    u = np.cross(v, normal)
    lead = u[0] if abs(u[0]) > 1e-6 else u[1]
    return (u if lead > 0 else -u), v


def _turned(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s], [s, c]])


def _to_ellipse(loop: np.ndarray) -> np.ndarray:
    """How far each point of a section (about its middle) goes in to lie on an ellipse as wide
    and as high. A dome's sections close towards one; those of a square body would otherwise
    meet at its tip in creases, like a vault."""
    reach = np.maximum(np.abs(loop).max(axis=0), 1e-12)
    return 1 / np.maximum(np.linalg.norm(loop / reach, axis=1), 1.0)


def _domed(rows, along, speeds, at_end: int, kind: str, size: float, middle, way, axes):
    """Rows with a dome (or a point) *size* long added past one end. The sides carry on the way
    they were going, so a blade or a horn that narrows goes on narrowing."""
    if size < MIN_LENGTH:
        return rows, along, speeds
    row, here = rows[-1 if at_end else 0], along[-1 if at_end else 0]
    across = row - middle
    out = way if at_end else -way
    lean = speeds[-1 if at_end else 0]
    lean = (lean / np.maximum(np.abs(lean @ way), 0.2)[:, None] - way) * (1 if at_end else -1)
    drift = lean.mean(axis=0)
    lean = lean - drift
    closing = float(np.max(-(lean * across).sum(axis=1) / np.maximum((across**2).sum(axis=1), 1e-12))) * size
    lean = lean * min(1.0, 0.8 / max(closing, 1e-9))                     # not through the middle
    turn = np.linspace(0, math.pi / 2 if kind == "round" else 1.0, 5)[1:, None, None]
    if kind == "round":
        d, d_slope = size * np.sin(turn), np.cos(turn)
        soft = _to_ellipse(across @ np.array(axes).T)[:, None]
        k, k_slope = np.cos(turn), -np.sin(turn) / size
        k, k_slope = k * (k + (1 - k) * soft), k_slope * (2 * k * (1 - soft) + soft)
    else:
        d, k, k_slope, d_slope = size * turn, 1 - turn**2, -2 * turn / size, 1.0
    cap = middle + (out + drift) * d + (across + lean * d) * k
    speed = (out + drift) * d_slope + lean * d_slope * k + (across + lean * d) * k_slope
    w = size * turn[:, 0, 0]
    if at_end:
        return (np.concatenate([rows, cap]), np.append(along, here + w), np.concatenate([speeds, speed]))
    return (np.concatenate([cap[::-1], rows]), np.concatenate([here - w[::-1], along]),
            np.concatenate([-speed[::-1], speeds]))


# ── Lofts ────────────────────────────────────────────────────────────────────

_SECTION = {"plane", "offset", "at", "normal", "up", "profile", "angle", "scale", "point"}


class _Section:
    """One section of a loft: an outline and where it stands, or a single point."""

    def __init__(self, raw, k: int, last):
        if not isinstance(raw, dict) or not raw:
            raise RecipeError(f"section {k} must be an object with a \"profile\" and where it is: "
                              "\"plane\" and \"offset\", or \"at\" and \"normal\"")
        if unknown := set(raw) - _SECTION:
            raise RecipeError(f"section {k} has unknown field(s) {', '.join(sorted(unknown))}; a section takes "
                              f"{', '.join(sorted(_SECTION))}")
        self.outline = None
        if "point" in raw:
            if len(raw) > 1:
                raise RecipeError(f"section {k} is a \"point\", so it takes nothing else")
            self.centre = _vec(raw["point"], 3, "point")
            return
        if "at" in raw or "normal" in raw:
            if "plane" in raw or "offset" in raw:
                raise RecipeError(f"section {k}: give \"plane\" and \"offset\", or \"at\" and \"normal\"")
            self.origin = _vec(raw.get("at", [0, 0, 0]), 3, "at")
            self.normal = _direction(raw.get("normal"), "normal")
            self.u, self.v = _upright(self.normal, _direction(raw["up"], "up") if "up" in raw else None)
        else:
            plane, offset = _plane(raw)
            self.u, self.v, self.normal = (np.array(a) for a in _PLANES[plane])
            self.origin = self.normal * offset
        profile = raw.get("profile", last)
        if profile is None:
            raise RecipeError(f"section {k} needs a \"profile\"")
        self.profile = profile
        outline = _Outline.of(profile, f"profile of section {k}")
        turn = _turned(math.radians(_number(raw, "angle", 0.0))) * (_length(raw, "scale") if "scale" in raw else 1.0)
        middle = np.zeros(2)                  # turned and scaled about the plane's own origin
        self.outline = outline.moved(turn, middle - turn @ middle)
        self.centre = self.origin + self.u * self.outline.middle[0] + self.v * self.outline.middle[1]


def _loft(s: dict):
    body = _Loft(s)
    wall, opened = _wall(s, tuple(key for key in ("start", "end") if body.ends[key][0] == "flat"),
                         ("start", "end", "bottom"))
    if "bottom" in opened and not body.flat:
        raise RecipeError("\"bottom\" can only be left open when every section has a straight side along its bottom")
    return _made(s, body, wall, opened)


def _even(along: np.ndarray, rows: np.ndarray, first=None, last=None) -> np.ndarray:
    """Slopes for curves through every row of an (M, N, k) array, the points of a row held back
    together: a body that stays the same for a while stays exactly the same, and one that swells
    and shrinks does it without the ripples that holding back each point by itself would leave."""
    m = _skin.slopes(along, rows, first, last, hold=False)
    if len(rows) < 3:
        return m
    d = np.sqrt((np.diff(rows, axis=0)**2).mean(axis=1)) / np.diff(along)[:, None]
    least = np.minimum(np.concatenate([d[:1], d]), np.concatenate([d, d[-1:]]))
    size = np.sqrt((m**2).mean(axis=1))
    held = m * np.minimum(1.0, 3 * least / np.maximum(size, 1e-12))[:, None]
    held[0], held[-1] = m[0] if first is not None else held[0], m[-1] if last is not None else held[-1]
    return _unfolded(along, rows, held) if rows.shape[1] > 2 else held


def _unfolded(along: np.ndarray, rows: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Slopes eased wherever the sections between two rows would double back on themselves, as they
    can where points lie close together at a tight corner in one row and far apart in the next."""
    ahead = np.roll(rows, -1, axis=1) - rows
    for _ in range(12):
        bad = np.zeros(len(rows) - 1, bool)
        for t in (0.2, 0.4, 0.6, 0.8):
            mid = _skin.follow(along, rows, m, along[:-1] * (1 - t) + along[1:] * t)
            meant = ahead[:-1] * (1 - t) + ahead[1:] * t
            on = ((np.roll(mid, -1, axis=1) - mid) * meant).sum(axis=2)
            bad |= np.any(on < 0.2 * (meant**2).sum(axis=2), axis=1)
        if not np.any(bad):
            break
        m = m * np.where(np.append(bad, False) | np.append(False, bad), 0.6, 1.0)[:, None, None]
    return m


def _through(x: np.ndarray, loops: np.ndarray, smooth: bool):
    """The sections between the ones at *x*, as a function of where."""
    if smooth:
        slopes = _even(x, loops)
        return lambda at: _skin.follow(x, loops, slopes, at)

    def straight(at):
        k = np.clip(np.searchsorted(x, at, side="right") - 1, 0, len(x) - 2)
        t = ((np.clip(at, x[0], x[-1]) - x[k]) / (x[k + 1] - x[k]))[:, None, None]
        return loops[k] * (1 - t) + loops[k + 1] * t
    return straight


class _Loft(_Body):
    """Sections brought into step, on axes carried from one to the next without twisting."""

    def __init__(self, s: dict):
        raw = s.get("sections")
        if not isinstance(raw, list) or len(raw) < 2:
            raise RecipeError("a loft needs \"sections\": two or more, each a \"profile\" and where it is")
        if len(raw) > _MAX_SECTIONS:
            raise RecipeError(f"a loft can have at most {_MAX_SECTIONS} sections")
        sections, last = [], None
        for k, r in enumerate(raw, start=1):
            sections.append(_Section(r, k, last))
            last = sections[-1].profile if sections[-1].outline else last
        if any(x.outline is None for x in sections[1:-1]) or not any(x.outline for x in sections):
            raise RecipeError("only the first or the last section can be a \"point\"")
        self.smooth, square = s.get("smooth", True), s.get("square_ends", False)
        if not isinstance(self.smooth, bool) or not isinstance(square, bool):
            raise RecipeError("\"smooth\" and \"square_ends\" must be true or false")
        self.sections = sections
        self._frames()
        shaped = [x for x in sections if x.outline]
        loops, self.corners = _in_step([x.outline.moved(x.to_carried, np.zeros(2)) for x in shaped])
        loops = dict(zip(map(id, shaped), loops))
        n = len(next(iter(loops.values())))
        loops = np.array([loops.get(id(x), np.zeros((n, 2))) for x in sections])        # in the carried axes
        self._line(loops, square)
        self._check_order(loops)
        self.a, self.b = 0.0, float(self.stations[-1])
        self._floors(loops)
        self._ends(s, loops)

    def _frames(self) -> None:
        """Which way the loft runs through each section, and a pair of axes carried along with it
        without twisting, for comparing one section's outline with the next."""
        sections = self.sections
        n = len(sections)
        for k, x in enumerate(sections):
            travel = sections[min(k + 1, n - 1)].centre - sections[max(k - 1, 0)].centre
            size = np.linalg.norm(travel)
            if size < MIN_LENGTH:
                raise RecipeError(f"section {k + 1} is in the same place as the one beside it; move them apart")
            if x.outline is None:
                x.way, x.foot = travel / size, x.centre
                continue
            lean = float(travel @ x.normal) / size
            if abs(lean) < 0.03:
                raise RecipeError(f"section {k + 1} lies edge-on to the way the loft runs; its plane should face "
                                  "along the loft, towards the next section")
            x.way = x.normal * math.copysign(1, lean)
            x.foot = x.origin
        shaped = [x for x in sections if x.outline]
        for x, beside in ((sections[0], shaped[0]), (sections[-1], shaped[-1])):
            if x.outline is None:                        # a point has no way of its own: the nearest section's
                x.way = beside.way
        a = shaped[0].u
        for x in sections:
            a = a - x.way * float(a @ x.way)
            if np.linalg.norm(a) < 1e-6:
                a = _upright(x.way)[0]
            a = a / np.linalg.norm(a)
            x.a, x.b = a, np.cross(x.way, a)
            if x.outline:
                x.to_carried = np.array([[x.u @ x.a, x.v @ x.a], [x.u @ x.b, x.v @ x.b]])

    def _line(self, loops: np.ndarray, square: bool) -> None:
        """The line the sections are strung along, and how each of their points runs along it."""
        sections = self.sections
        ways, across = np.array([x.way for x in sections]), np.array([x.a for x in sections])
        feet = np.array([x.foot for x in sections])
        if np.allclose(ways, ways[0], atol=1e-9):
            # All facing one way: a straight line, and the sections drawn to one side of it or the other.
            along = (feet - feet[0]) @ ways[0]
            loops += ((feet - feet[0]) @ np.array([sections[0].a, sections[0].b]).T)[:, None]
            feet, self.step = feet[0] + along[:, None] * ways[0], math.inf
        else:
            centres = np.array([x.centre for x in sections])
            step = np.diff(centres, axis=0)
            along = np.concatenate([[0.0], np.cumsum(((step * ways[:-1]).sum(axis=1)
                                                      + (step * ways[1:]).sum(axis=1)) / 2)])
            turned = np.arccos(np.clip((ways[:-1] * ways[1:]).sum(axis=1), -1, 1)).max()
            self.step = float(np.diff(along).min()) / max(1, math.ceil(turned / _TURN)) if along[-1] > 0 else 1.0
        if np.diff(along).min() < MIN_LENGTH:
            k = int(np.argmin(np.diff(along)))
            raise RecipeError(f"section {k + 2} isn't beyond section {k + 1}, the way they face; give them in the "
                              "order the loft runs through them, with some distance between them")
        self.stations = along
        self._feet = (feet, _even(along, feet[:, None], *((ways[0], ways[-1]) if square else ()))[:, 0]
                      if self.smooth else None)
        self._axes = (ways, across)
        still = np.zeros_like(loops[0])
        slopes = _even(along, loops, *((still, still) if square else ())) if self.smooth else None
        self._sections = (_through(along, loops, False) if slopes is None else
                          lambda x: _skin.follow(along, loops, slopes, x))

    def _placed(self, points: np.ndarray) -> np.ndarray:
        x = points[:, 0, 0]
        at = np.clip(x, self.a, self.b)
        feet, slopes = self._feet
        ways, across = self._axes
        k = np.clip(np.searchsorted(self.stations, at, side="right") - 1, 0, len(feet) - 2)
        t = ((at - self.stations[k]) / (self.stations[k + 1] - self.stations[k]))[:, None]
        way = ways[k] * (1 - t) + ways[k + 1] * t
        way /= np.linalg.norm(way, axis=1)[:, None]
        a = across[k] * (1 - t) + across[k + 1] * t
        a -= way * (a * way).sum(axis=1)[:, None]
        a /= np.linalg.norm(a, axis=1)[:, None]
        foot = feet[k] * (1 - t) + feet[k + 1] * t if slopes is None else _skin.follow(self.stations, feet, slopes, at)
        foot = foot + way * (x - at)[:, None]
        return foot[:, None] + points[..., 1:2] * a[:, None] + points[..., 2:] * np.cross(way, a)[:, None]

    def _check_order(self, loops: np.ndarray) -> None:
        """Sections that cut through one another fold the skin; say which."""
        self.a, self.b = 0.0, float(self.stations[-1])
        rows = self._placed(np.dstack([np.broadcast_to(self.stations[:, None], loops.shape[:2]), loops]))
        for k, (x, y) in enumerate(zip(self.sections[:-1], self.sections[1:])):
            step = rows[k + 1] - rows[k]
            if min((step @ x.way).min(), (step @ y.way).min()) < -1e-6:
                raise RecipeError(f"sections {k + 1} and {k + 2} cut through each other; move them further apart, "
                                  "tilt them less, or make them smaller")

    def _floors(self, loops: np.ndarray) -> None:
        """Find the side, if any, that is a straight line along the bottom of every section."""
        self.flat, self.floor = set(), None
        n = loops.shape[1]
        for k, c in enumerate(self.corners):
            if (self.corners[(k + 1) % len(self.corners)] - c) % n != 1:
                continue
            side = [(x, q[(c + 1) % n] - q[c]) for x, q in zip(self.sections, loops) if x.outline]
            down = [(d[1] * x.a[2] - d[0] * x.b[2]) / max(np.linalg.norm(d), 1e-12) for x, d in side]
            if max(down) < -0.9:
                self.flat, self.floor = {"bottom"}, k

    def _ends(self, s: dict, loops: np.ndarray) -> None:
        """How long each end is. They lie within the loft's length, as a freeform body's do."""
        self.ends = {}
        for key, j in (("start", 0), ("end", -1)):
            kind, size = _end(s, key, edges=True)
            if kind != "flat":
                if self.sections[j].outline is None:
                    raise RecipeError(f"the loft already ends in a point; leave \"{key}\" out")
                if not self.smooth:
                    raise RecipeError("a loft with \"smooth\": false has flat ends")
                w, h = np.ptp(loops[j], axis=0)
                if size is None:
                    size = min(min(w, h) / (2 if kind == "round" else 1), 0.45 * self.b)
                if kind == "edge" and size > 0.49 * min(w, 2 * h if self.flat else h):
                    raise RecipeError(f"a {size:g} mm edge is too big for the {w:.4g} × {h:.4g} mm {key}")
            self.ends[key] = (kind, size or 0.0)
        used = self.ends["start"][1] + self.ends["end"][1]
        if used > self.b:
            raise RecipeError(f"the two ends take {used:.4g} mm, more than the {self.b:.4g} mm from the first section "
                              "to the last, and they lie within it; make them shorter")

    def _corners(self, ease=()) -> list[int]:
        return self.corners

    def _floor(self, loops: np.ndarray) -> np.ndarray:
        """The point of each section an end closes on to: the middle of its flat bottom, or of it all."""
        if self.floor is None:
            return np.array([_Outline(q, [], []).middle for q in loops])
        c = self.corners[self.floor]
        p, q = loops[:, c], loops[:, (c + 1) % loops.shape[1]]
        middle = (loops[..., 0].min(axis=1) + loops[..., 0].max(axis=1)) / 2
        t = np.clip((middle - p[:, 0]) / np.where(np.abs(q - p)[:, 0] > 1e-9, (q - p)[:, 0], 1.0), 0.2, 0.8)
        return p + (q - p) * t[:, None]

    def where(self, x: float, point: np.ndarray) -> str:
        for key, past in (("start", x < self.a + self.ends["start"][1]), ("end", x > self.b - self.ends["end"][1])):
            if past:
                return (f"in its {'rounded' if self.ends[key][0] != 'point' else 'pointed'} {key}, near "
                        f"[{', '.join(f'{v:.4g}' for v in point)}]; make \"{key}\" shorter, or the sections it takes "
                        "in more alike")
        k = int(np.clip(np.searchsorted(self.stations, x, side="right"), 1, len(self.sections) - 1))
        return (f"between sections {k} and {k + 1}, near [{', '.join(f'{v:.4g}' for v in point)}]; the sections "
                "are too close for how much they tilt or change — move them apart, or use fewer")

    def _room(self, x: float, wall: float, through: set):
        """The outline of the space inside at x, or None."""
        x = min(max(x, self.a), self.b)
        d = 1e-3 * self.b
        lo, hi = max(x - d, self.a), min(x + d, self.b)
        before, loop, after = self._sections(np.array([lo, x, hi]))
        if np.ptp(loop, axis=0).min() < wall:
            return None
        step = np.roll(loop, -1, axis=0) - np.roll(loop, 1, axis=0)
        normal = np.column_stack([step[:, 1], -step[:, 0]])
        normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-300)[:, None]
        # Measured square to the skin, so further in where the loft flares or narrows.
        flare = [(p * normal).sum(axis=1) / g for p, g in ((loop - before, x - lo), (after - loop, hi - x)) if g > 0]
        depth = wall * np.hypot(1, np.clip(np.abs(flare).max(axis=0), 0, 3))
        room = _room_within(loop, self.corners, depth)
        return room if room is None or not through else _run_out(room, self.corners[self.floor], wall, 0.1 * wall)


# ── Sweeps ───────────────────────────────────────────────────────────────────

class _Run:
    """One piece of a path: a line, an arc or a smooth curve, read by distance along it."""

    def __init__(self, kind: str, length: float, at, radius: float = math.inf, axis=None, centre=None,
                 frame=None):
        self.kind, self.length, self.at = kind, length, at          # at(s) → points, directions, curvature
        self.radius, self.axis, self.centre, self.frame = radius, axis, centre, frame


def _line_run(a, b) -> _Run:
    size = float(np.linalg.norm(b - a))
    way = (b - a) / size
    return _Run("line", size, lambda s: (a + np.outer(s, way), np.tile(way, (len(s), 1)), np.zeros((len(s), 3))))


def _arc_run(centre, start, axis, angle: float) -> _Run:
    """An arc from *start* about *centre*, turning right-handed about *axis* by *angle*."""
    r0 = start - centre
    radius = float(np.linalg.norm(r0))
    side = np.cross(axis, r0)

    def at(s):
        t = np.asarray(s)[:, None] / radius
        out = r0 * np.cos(t) + side * np.sin(t)
        return centre + out, (side * np.cos(t) - r0 * np.sin(t)) / radius, -out / radius**2
    return _Run("arc", radius * angle, at, radius, axis, centre)


def _smooth_run(points: np.ndarray, closed: bool) -> _Run:
    step = np.linalg.norm(np.diff(points, axis=0), axis=1)
    t = np.concatenate([[0.0], np.cumsum(np.sqrt(step))])            # even turns where points are uneven
    m = _skin.slopes(t, points, hold=False, round_again=closed)
    fine = np.unique(np.concatenate([np.linspace(a, b, 41) for a, b in zip(t[:-1], t[1:])]))
    reach = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(_skin.follow(t, points, m, fine), axis=0),
                                                            axis=1))])

    def at(s):
        w = np.interp(s, reach, fine)
        k = np.clip(np.searchsorted(t, w, side="right") - 1, 0, len(t) - 2)
        h = (t[k + 1] - t[k])[:, None]
        q = ((w - t[k])[:, None]) / h
        a, b, ma, mb = points[k], points[k + 1], m[k] * h, m[k + 1] * h
        d1 = ((6 * q**2 - 6 * q) * (a - b) + (3 * q**2 - 4 * q + 1) * ma + (3 * q**2 - 2 * q) * mb) / h
        d2 = ((12 * q - 6) * (a - b) + (6 * q - 4) * ma + (6 * q - 2) * mb) / h**2
        pace = np.linalg.norm(d1, axis=1)[:, None]
        way = d1 / pace
        return _skin.follow(t, points, m, w), way, (d2 - way * (d2 * way).sum(axis=1)[:, None]) / pace**2
    run = _Run("curve", float(reach[-1]), at)
    run.joints = np.interp(t, fine, reach)
    return run


def _helix_runs(h) -> list[_Run]:
    """A helix, one run per turn. Its frame leans with it: first axis out from the helix's own
    axis, second along it, so a section keeps its attitude all the way up."""
    fields = {"diameter", "pitch", "turns", "height", "base", "axis", "hand", "end_diameter", "start_angle"}
    if not isinstance(h, dict) or set(h) - fields:
        raise RecipeError(f"\"helix\" is an object with {', '.join(sorted(fields))}")
    r0 = _length(h, "diameter") / 2
    r1 = _length(h, "end_diameter") / 2 if "end_diameter" in h else r0
    pitch = _length(h, "pitch")
    if ("turns" in h) == ("height" in h):
        raise RecipeError("a helix takes \"turns\" or \"height\" (one of them)")
    turns = _length(h, "turns") if "turns" in h else _length(h, "height") / pitch
    if turns > 60:
        raise RecipeError(f"a helix can have at most 60 turns, not {turns:.4g}")
    if h.get("hand", "right") not in ("right", "left"):
        raise RecipeError("\"hand\" is \"right\" or \"left\"")
    hand = 1 if h.get("hand", "right") == "right" else -1
    base = _vec(h["base"], 3, "base") if "base" in h else np.zeros(3)
    axis = _direction(h.get("axis", "+z"), "axis")
    x = _upright(axis)[0]
    y = np.cross(axis, x)
    phase = math.radians(_number(h, "start_angle", 0.0))
    total = 2 * math.pi * turns
    grow = (r1 - r0) / total

    def place(t):
        r, a = (r0 + grow * t)[:, None], (phase + hand * t)[:, None]
        out = x * np.cos(a) + y * np.sin(a)
        round_ = hand * (y * np.cos(a) - x * np.sin(a))
        point = base + out * r + axis * (pitch * t / (2 * math.pi))[:, None]
        d1 = out * grow + round_ * r + axis * pitch / (2 * math.pi)
        d2 = 2 * round_ * grow - out * r
        pace = np.linalg.norm(d1, axis=1)[:, None]
        way = d1 / pace
        return point, way, (d2 - way * (d2 * way).sum(axis=1)[:, None]) / pace**2, out

    fine = np.linspace(0, total, int(60 * turns) + 60)
    pace = np.linalg.norm(np.diff(place(fine)[0], axis=0), axis=1)
    reach = np.concatenate([[0.0], np.cumsum(pace)])
    runs = []
    pieces = max(1, math.ceil(turns - 1e-9))
    for k in range(pieces):
        lo, hi = np.interp([total * k / pieces, total * (k + 1) / pieces], fine, reach)

        def at(s, lo=lo):
            return place(np.interp(np.asarray(s) + lo, reach, fine))[:3]

        def frame(s, lo=lo):
            _, way, _, out = place(np.interp(np.asarray(s) + lo, reach, fine))
            u = out - way * (out * way).sum(axis=1)[:, None]
            u /= np.linalg.norm(u, axis=1)[:, None]
            v = np.cross(way, u)
            return u, v * np.sign((v @ axis)[:1])
        runs.append(_Run("helix", float(hi - lo), at, frame=frame))
    return runs


def _path(s: dict) -> tuple[list[_Run], bool, bool]:
    """The runs of a sweep's path, whether it has sharp corners, and whether it closes."""
    if ("path" in s) == ("helix" in s):
        raise RecipeError("a sweep follows a \"path\" (a list of [x, y, z] points) or a \"helix\"")
    if "helix" in s:
        if extra := {"bend", "smooth"} & set(s):
            raise RecipeError(f"\"{extra.pop()}\" is for a \"path\", not a helix")
        return _helix_runs(s["helix"]), False, False
    raw = s["path"]
    if not isinstance(raw, list) or len(raw) < 2:
        raise RecipeError("\"path\" is a list of two or more [x, y, z] points")
    if len(raw) > _MAX_POINTS:
        raise RecipeError(f"\"path\" can have at most {_MAX_POINTS} points")
    smooth = s.get("smooth", False)
    if not isinstance(smooth, bool):
        raise RecipeError("\"smooth\" must be true or false")
    bend = _length(s, "bend") if "bend" in s else 0.0
    points, through = [], []
    for k, item in enumerate(raw, start=1):
        if isinstance(item, dict):
            if set(item) != {"to", "through"} or k == 1:
                raise RecipeError(f"path point {k}: an arc from the point before is "
                                  "{\"to\": [x, y, z], \"through\": [x, y, z]}")
            points.append(_vec(item["to"], 3, f"path[{k - 1}].to"))
            through.append(_vec(item["through"], 3, f"path[{k - 1}].through"))
        else:
            points.append(_vec(item, 3, f"path[{k - 1}]"))
            through.append(None)
        if k > 1 and np.linalg.norm(points[-1] - points[-2]) < MIN_LENGTH:
            raise RecipeError(f"path points {k - 1} and {k} are the same")
    closed = len(points) > 3 and bool(np.linalg.norm(points[-1] - points[0]) < MIN_LENGTH)
    if smooth:
        if any(t is not None for t in through) or bend:
            raise RecipeError("a \"smooth\" path runs through plain [x, y, z] points, with no arcs or \"bend\"")
        if len(points) == 2:
            return [_line_run(*points)], False, False
        return [_smooth_run(np.array(points), closed)], False, closed
    return (*_bent(points, through, bend, closed), closed)


def _bent(points, through, bend: float, closed: bool) -> tuple[list[_Run], bool]:
    """Straight runs and arcs, with every corner between straight runs turned at radius *bend*."""
    runs = [_line_run(a, b) if t is None else _arc_through(a, t, b, k)
            for k, (a, t, b) in enumerate(zip(points[:-1], through[1:], points[1:]), start=1)]
    cut = np.zeros((len(runs), 2))                 # taken off each run by the bends at its ends
    bends, sharp = {}, False
    for k in range(len(runs) if closed else len(runs) - 1):
        a, b = runs[k], runs[(k + 1) % len(runs)]
        p, d1, _ = a.at(np.array([a.length]))
        d2 = b.at(np.array([0.0]))[1]
        d1, d2, p = d1[0], d2[0], p[0]
        turn = math.atan2(float(np.linalg.norm(np.cross(d1, d2))), float(d1 @ d2))
        if turn < 1e-4:
            continue
        name = f"point {(k + 1) % len(runs) + 1}"
        if a.kind != "line" or b.kind != "line":
            raise RecipeError(f"the path has a sharp corner at {name}, beside an arc; make the arc leave and "
                              "arrive in line with the straight runs")
        if turn > math.radians(175):
            raise RecipeError(f"the path turns straight back on itself at {name}")
        if not bend:
            sharp = True
            continue
        back = bend * math.tan(turn / 2)
        cut[k, 1], cut[(k + 1) % len(runs), 0] = back, back
        axis = np.cross(d1, d2)
        axis /= np.linalg.norm(axis)
        start = p - d1 * back
        bends[k] = _arc_run(start + np.cross(axis, d1) * bend, start, axis, turn)
    out = []
    for k, run in enumerate(runs):
        left = run.length - cut[k].sum()
        if left < -1e-6:
            raise RecipeError(f"the run from point {k + 1} to point {k + 2} is {run.length:.4g} mm long, too short "
                              f"for the bends at its ends, which take {cut[k].sum():.4g} mm of it; use a smaller "
                              "\"bend\" or move the points apart")
        if run.kind == "line" and cut[k].any():
            a, _, _ = run.at(np.array([cut[k, 0], run.length - cut[k, 1]]))
            run = _line_run(*a) if left > 1e-6 else None
        out += [r for r in (run, bends.get(k)) if r is not None]
    return out, sharp


def _arc_through(a, mid, b, k: int) -> _Run:
    p, q = mid - a, b - a
    axis = np.cross(p, q)
    if np.linalg.norm(axis) < 1e-9 * max(np.linalg.norm(p), np.linalg.norm(q)) ** 2 + 1e-12:
        raise RecipeError(f"the arc from path point {k} to {k + 1} has its three points on a straight line")
    area = float(axis @ axis)
    centre = a + (np.cross(axis, p) * float(q @ q) + np.cross(q, axis) * float(p @ p)) / (2 * area)
    axis = axis / math.sqrt(area)
    r0, r1 = a - centre, b - centre
    angle = math.atan2(float(np.cross(r0, r1) @ axis), float(r0 @ r1)) % (2 * math.pi)
    return _arc_run(centre, a, axis, angle)


def _share(raw, what: str, low=None) -> list[_Curve]:
    """One or two values that change along a sweep, by how far along it they are (0 to 1)."""
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        raw = [[0, 1 if what == "scale" else 0], [1, raw]]
    if not isinstance(raw, list) or not raw or not all(isinstance(p, (list, tuple)) for p in raw):
        raise RecipeError(f"\"{what}\" is the value at the end, or a list of [how far along from 0 to 1, value]")
    sizes = {len(p) for p in raw}
    if sizes not in ({2}, {3}) or (what == "twist" and sizes == {3}):
        raise RecipeError(f"each point of \"{what}\" is [how far along from 0 to 1, value]"
                          + (", or [how far, width scale, height scale]" if what == "scale" else ""))
    curves = []
    for j in range(1, sizes.pop()):
        c = _Curve([[p[0], p[j]] for p in raw], what, low)
        if c.x.min() < 0 or c.x.max() > 1:
            raise RecipeError(f"positions in \"{what}\" run from 0 (the start) to 1 (the end)")
        c.fit(0.0, 1.0)
        curves.append(c)
    return curves


class _Sweep:
    """An outline carried along runs, perhaps growing and turning as it goes."""

    def __init__(self, outline: _Outline, runs, u, v, scale=None, twist=None, taper: float = 0.0):
        (self.loop,), self.corners = _in_step([outline])
        self.runs, self.scale, self.twist, self.taper = runs, scale or [], twist, taper
        self.total = sum(r.length for r in runs)
        self.u, self.v = u, v
        self.plain = not self.scale and twist is None and not taper
        self._frames()

    def _frames(self) -> None:
        """Where the sections go, close enough together to follow the bends and the twist, and
        the axes they are drawn on there, carried along without turning."""
        self.stations = []
        u, v, done = self.u, self.v, 0.0
        for run in self.runs:
            s = self._stations(run, done)
            fine = np.unique(np.concatenate([np.linspace(a, b, 9) for a, b in zip(s[:-1], s[1:])]))
            c, way, curve = run.at(fine)
            if run.frame:
                us, vs = run.frame(fine)
            else:
                us, vs = [u], [v]
                for k in range(len(fine) - 1):
                    u, v = _carried(c[k], way[k], c[k + 1], way[k + 1], u, v)
                    us.append(u), vs.append(v)
                us, vs = np.array(us), np.array(vs)
            pick = np.searchsorted(fine, s)
            self.stations.append((done + s, c[pick], way[pick], curve[pick], us[pick], vs[pick], run))
            done += run.length

    def _stations(self, run, done) -> np.ndarray:
        base = getattr(run, "joints", np.array([0.0, run.length]))
        fine = np.linspace(0, run.length, 400)
        need = np.linalg.norm(run.at(fine)[2], axis=1) if run.kind != "line" else np.zeros(400)
        if self.twist:
            t = (done + fine) / self.total
            need = need + np.abs(np.gradient(np.radians(self.twist(t)), fine))
        turned = np.concatenate([[0], np.cumsum((need[1:] + need[:-1]) / 2 * np.diff(fine))]) / _TURN
        if self.scale:
            turned = turned + fine / self.total * 12
        count = max(1, math.ceil(turned[-1] - 1e-9), len(base) - 1)
        spread = turned + fine / run.length * 1e-3 * max(turned[-1], 1)
        return np.interp(np.linspace(0, spread[-1], count + 1), spread, fine)

    def loops(self, share, wall: float = 0.0) -> np.ndarray:
        """The outline at each share of the way along, in its own axes."""
        out = []
        for t in np.atleast_1d(share):
            p = self.loop
            if self.taper:
                p = _moved_in(p, self.corners, self.taper * t)
                if p is None:
                    raise RecipeError(f"the taper moves the sides in by {self.taper * t:.3g} mm, more than the "
                                      "shape's narrowest part or tightest rounded corner allows; use a smaller "
                                      "angle or a shorter distance, or leave the corners sharp and round them "
                                      "with a fillet afterwards")
            if self.scale:
                p = p * [float(c(t)) for c in (self.scale * 2)[:2]]
            if wall:
                p = _moved_in(p, self.corners, wall)
                if p is None:
                    raise RecipeError(f"a {wall:g} mm wall is too thick for the profile"
                                      + (" where it is smallest" if self.scale or self.taper else "")
                                      + f"; {_THICK}")
            if self.twist:
                p = p @ _turned(math.radians(float(self.twist(t)))).T
            out.append(p)
        return np.array(out)

    def rows(self, wall: float = 0.0, skip=(0.0, 0.0), ends=None) -> list["_Rows"]:
        """The sections of each run. *skip* leaves out a length at each end; *ends* dome them."""
        around, out = None, []
        last = len(self.stations) - 1
        for j, (s, c, way, curve, u, v, run) in enumerate(self.stations):
            if j == 0 and skip[0] or j == last and skip[1]:
                s, c, way, curve, u, v = self._cut(j, skip)
            q = self.loops(s / self.total, wall)
            d = 1e-5 * self.total
            lo, hi = np.maximum(s - d, 0), np.minimum(s + d, self.total)
            pace = (np.zeros_like(q) if self.plain else
                    (self.loops(hi / self.total, wall) - self.loops(lo / self.total, wall)) / (hi - lo)[:, None, None])
            frame = np.stack([u, v], axis=1)
            offset = q @ frame
            lean = (offset @ curve[:, :, None])[:, :, 0]
            if not wall and lean.max() > 0.98:
                k = int(np.argmax(lean.max(axis=1)))
                tight = 1 / np.linalg.norm(curve[k])
                at = ", ".join(f"{x:.4g}" for x in c[k])
                raise RecipeError(f"the path turns with a radius of {tight:.4g} mm near [{at}], tighter than the "
                                  f"{lean.max() * tight:.4g} mm the profile reaches towards the inside of the bend; "
                                  "use a larger bend or a smaller profile")
            rows = c[:, None] + offset
            if run.frame:
                # An attitude held by the helix turns a little about the path, so by difference.
                at = s - self._start(j)
                a, b = np.maximum(at - d, 0), np.minimum(at + d, run.length)
                before, after = (run.at(x)[0][:, None] + q @ np.stack(run.frame(x), axis=1) for x in (a, b))
                speeds = (after - before) / (b - a)[:, None, None] + pace @ frame
            else:
                speeds = way[:, None] * (1 - lean)[:, :, None] + pace @ frame
            along = s
            if ends:
                for at_end, edge in ((0, 0), (1, last)):
                    kind, size = ends[at_end]
                    if j == edge and kind != "flat":
                        k = -1 if at_end else 0
                        size = size or float(np.min(np.ptp(self.loops([1.0 if at_end else 0.0])[0], axis=0))) / (
                            2 if kind == "round" else 1)
                        middle = c[k] + _Outline(q[k], [], []).middle @ frame[k]
                        rows, along, speeds = _domed(rows, along, speeds, at_end, kind, size - wall, middle, way[k],
                                                      frame[k])
            around = around or _skin.steps_around(self.loop[None] @ np.eye(2, 3), self.corners)
            out.append(_Rows(rows, along, speeds, self.corners, around))
        return out

    def _start(self, j: int) -> float:
        return float(sum(r.length for r in self.runs[:j]))

    def _cut(self, j: int, skip):
        s, c, way, curve, u, v, run = self.stations[j]
        lo = s[0] + (skip[0] if j == 0 else 0)
        hi = s[-1] - (skip[1] if j == len(self.stations) - 1 else 0)
        if hi - lo < MIN_LENGTH:
            raise RecipeError("an end of the path is too short for a closed end as thick as the wall")
        at = np.unique(np.concatenate([[lo], s[(s > lo + 1e-6) & (s < hi - 1e-6)], [hi]]))
        here = at - self._start(j)
        c2, way2, curve2 = run.at(here)
        if run.frame:
            return at, c2, way2, curve2, *run.frame(here)
        near = np.clip(np.searchsorted(s, at), 0, len(s) - 1)
        pairs = [_carried(c[k], way[k], p, w, u[k], v[k]) for k, p, w in zip(near, c2, way2)]
        return at, c2, way2, curve2, np.array([a for a, _ in pairs]), np.array([b for _, b in pairs])


def _carried(p0, t0, p1, t1, u, v):
    """The axes of a section carried to the next without turning about the path (the double
    reflection method)."""
    step = p1 - p0
    size = float(step @ step)
    if size < 1e-18:
        return u, v
    out = []
    ahead = t0 - step * (2 / size * float(step @ t0))
    back = t1 - ahead
    by = float(back @ back)
    for a in (u, v):
        b = a - step * (2 / size * float(step @ a))
        if by > 1e-24:
            b = b - back * (2 / by * float(back @ b))
        b = b - t1 * float(b @ t1)
        out.append(b / np.linalg.norm(b))
    return out


def _sweep(s: dict):
    runs, sharp, closed = _path(s)
    start = runs[0].at(np.array([0.0]))[1][0]
    if runs[0].frame:
        u, v = (a[0] for a in runs[0].frame(np.array([0.0])))
        if "up" in s:
            raise RecipeError("a helix sets which way is up by itself; leave \"up\" out")
    else:
        u, v = _upright(start, _direction(s["up"], "up") if "up" in s else None)
    ends = [_end(s, "start"), _end(s, "end")]
    if closed and (ends != [("flat", None)] * 2 or "open" in s):
        raise RecipeError("this path closes on itself, so it has no ends")
    flat = [key for key, e in zip(("start", "end"), ends) if e[0] == "flat"]
    wall, opened = _wall(s, tuple(flat), ("start", "end"))
    if opened - set(flat):
        raise RecipeError("only a flat end can be open")
    scale = _share(s["scale"], "scale", 0.01) if "scale" in s else None
    twist = _share(s["twist"], "twist")[0] if "twist" in s else None
    if sharp:
        if scale or twist or ends != [("flat", None)] * 2 or (wall and opened != {"start", "end"} and not closed):
            raise RecipeError("a path with sharp corners can only carry a plain profile with flat ends; give it a "
                              "\"bend\", or \"smooth\": true")
        return _mitred(s, runs, u, v, wall, closed)
    profile = s.get("profile")
    outline = _Outline.of(profile)
    sweep = _Sweep(outline, runs, u, v, scale, twist)
    if closed:
        twist = _close_up(sweep, u, v)
        if twist:
            if sweep.twist or scale:
                raise RecipeError("a closed path can't have a \"twist\" or a \"scale\"")
            sweep = _Sweep(outline, runs, u, v, None, _share(twist, "twist")[0])
    rows = sweep.rows(ends=ends)
    _Rows(np.concatenate([r.rows if k == 0 else r.rows[1:] for k, r in enumerate(rows)]),
          np.arange(sum(len(r.rows) for r in rows) - len(rows) + 1.0), None, sweep.corners).check(
        lambda _, p: f"near [{', '.join(f'{x:.4g}' for x in p)}]: two parts of the path are closer together than the "
                     "profile is wide; spread them out, or use a smaller profile")
    if sweep.plain and all(r.kind in ("line", "arc") for r in runs) and _exact_ends(ends, profile, wall):
        return _exact_sweep(s, runs, u, v, wall, opened, ends, closed)
    outer = _joined(rows)
    if closed:
        outer.start = outer.end = None
    if not wall:
        return _skin.solid(outer)
    skip = tuple(wall if key not in opened and e[0] == "flat" and not closed else 0.0
                 for key, e in zip(("start", "end"), ends))
    inner = _joined(sweep.rows(wall, skip, ends))
    if closed:
        inner.start = inner.end = None
    return _hollow(s, outer, inner, set() if closed else opened)


def _joined(rows: list["_Rows"]) -> _skin.Skin:
    skins = [r.skin() for r in rows]
    return _skin.Skin([f for k in skins for f in k.faces], skins[0].start, skins[-1].end)


def _close_up(sweep: _Sweep, u, v) -> float:
    """How far (degrees) a section has turned by the time a closed path is back at its start."""
    end = sweep.stations[-1][4][-1]
    return -math.degrees(math.atan2(float(end @ v), float(end @ u))) if float(end @ u) < 1 - 1e-12 else 0.0


def _mitred(s, runs, u, v, wall, closed):
    """Straight runs meeting at sharp corners, each corner cut on the slant half way round it."""
    (loop,), corners = _in_step([_Outline.of(s.get("profile"))])
    loops = [loop]
    if wall:
        inner = _moved_in(loop, corners, wall)
        if inner is None:
            raise RecipeError(f"a {wall:g} mm wall is too thick for the profile; {_THICK}")
        loops.append(inner)
    ways = [r.at(np.zeros(1))[1][0] for r in runs]
    starts = [r.at(np.zeros(1))[0][0] for r in runs] + [runs[-1].at(np.array([runs[-1].length]))[0][0]]
    n = len(runs)
    solids = []
    frames = [(u, v)]
    for a, b in zip(ways[:-1], ways[1:]):
        frames.append(_carried(np.zeros(3), a, a + b, b, *frames[-1]))
    if closed:
        end = _carried(np.zeros(3), ways[-1], ways[-1] + ways[0], ways[0], *frames[-1])
        if float(np.dot(end[0], u)) < 1 - 1e-9:
            raise RecipeError("this closed path isn't flat, so the profile doesn't meet itself where it closes; give "
                              "it \"smooth\": true or a \"bend\"")
    for q in loops:
        rows = []
        for k in range(n + 1):
            j = min(k, n - 1)
            row = starts[k] + q @ np.array(frames[j])
            if 0 < k < n or closed:
                before, after = ways[k - 1], ways[k % n]
                if k == n:
                    row = starts[k] + q @ np.array(frames[0])
                plane = (before + after) / np.linalg.norm(before + after)
                row = row - np.outer((row - starts[k]) @ plane / (after @ plane), after)
            rows.append(row)
        rows = np.array(rows)
        for k in range(n):
            if ((rows[k + 1] - rows[k]) @ ways[k]).min() < 1e-6:
                raise RecipeError(f"the run from path point {k + 1} to {k + 2} is too short for the profile to turn "
                                  "its corners; make it longer or the profile smaller")
        solids.append(_Rows(rows, np.arange(n + 1.0), None, corners))
    solids[0].check(lambda _, p: f"near [{', '.join(f'{x:.4g}' for x in p)}]; two runs of the path are too close")
    skins = [r.skin() for r in solids]
    if closed:
        for k in skins:
            k.start = k.end = None
    return _hollow(s, *skins, set() if closed else {"start", "end"}) if wall else _skin.solid(skins[0])


def _exact_ends(ends, profile, wall) -> bool:
    """Whether the ends of a plain sweep can be made of flats and spheres."""
    if all(kind == "flat" for kind, _ in ends):
        return True
    return profile.get("type") == "circle" and not wall and all(
        kind == "flat" or (kind == "round" and size is None) for kind, size in ends)


def _exact_sweep(s, runs, u, v, wall, opened, ends, closed):
    """A plain profile along lines and arcs, from true planes, cylinders and tori, which other
    steps (and whoever opens the STEP file) can recognise."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeSphere

    from .build import _ax2
    profile = s["profile"]
    flat = _profile_face(profile, "XY", 0.0)
    if wall:
        hole = _thinner(profile, wall)
        if "inside" not in s and not closed and opened == {"start", "end"}:
            from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
            cut = BRepAlgoAPI_Cut(flat, hole)
            if not cut.IsDone():
                raise RecipeError(f"couldn't give the profile a {wall:g} mm wall")
            return _carry(cut.Shape(), runs, u, v, closed)
        short = (0.0 if key in opened or closed else wall for key in ("start", "end"))
        space = _carry(hole, *_shortened(runs, u, v, *short), closed)
        return space if "inside" in s else _boolean("cut", _carry(flat, runs, u, v, closed), [space])
    shape, caps = _carry(flat, runs, u, v, closed), []
    for at_end, (kind, _) in enumerate(ends):
        if kind == "round":
            run = runs[-1 if at_end else 0]
            c, way, _ = run.at(np.array([run.length if at_end else 0.0]))
            caps.append(BRepPrimAPI_MakeSphere(_ax2(c[0], way[0] * (1 if at_end else -1)), _radius(profile), 0.0,
                                               math.pi / 2).Shape())
    return _boolean("add", shape, caps) if caps else shape


def _carry(flat, runs, u, v, closed: bool):
    """The solid a flat shape drawn on XY leaves behind it along lines and arcs."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism, BRepPrimAPI_MakeRevol
    from OCP.gp import gp_Ax1, gp_Ax3, gp_Trsf
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    from .build import _gdir, _gvec
    start, way, _ = (a[0] for a in runs[0].at(np.zeros(1)))
    if float(np.cross(u, v) @ way) < 0:                  # drawn from behind, so turned over first
        mirror = gp_Trsf()
        mirror.SetMirror(gp_Ax1(_pnt([0, 0, 0]), _gdir([0, 1, 0])))
        flat = BRepBuilderAPI_Transform(flat, mirror, True).Shape()
        u = -u
    place = gp_Trsf()
    place.SetTransformation(gp_Ax3(_pnt(start), _gdir(np.cross(u, v)), _gdir(u)), gp_Ax3())
    face = BRepBuilderAPI_Transform(flat, place, True).Shape()
    first = end = _faces(face)[0]
    sides = []
    for run in runs:
        if run.kind == "line":
            mk = BRepPrimAPI_MakePrism(end, _gvec(run.at(np.zeros(1))[1][0] * run.length))
        else:
            mk = BRepPrimAPI_MakeRevol(end, gp_Ax1(_pnt(run.centre), _gdir(run.axis)), run.length / run.radius)
        if not mk.IsDone() or mk.LastShape().IsNull():
            raise RecipeError("couldn't carry the profile along the path")
        ex = TopExp_Explorer(end, TopAbs_EDGE)
        while ex.More():
            made = mk.Generated(ex.Current())
            if made.Size():
                sides.append(TopoDS.Face_s(made.First()))
            ex.Next()
        # (OpenCascade gives the end as the start moved; moved for good, it stands by itself.)
        moved = mk.LastShape().Location().Transformation()
        end = TopoDS.Face_s(BRepBuilderAPI_Transform(mk.LastShape().Located(TopLoc_Location()), moved, True).Shape())
    return _skin.enclose([sides if closed else [*sides, first, end]])


def _thinner(profile: dict, wall: float):
    """The profile moved in by the wall, as a face on XY."""
    if profile.get("type") == "circle" and _radius(profile) > wall + MIN_LENGTH:
        return _profile_face({k: v for k, v in profile.items() if k not in ("radius", "diameter")}
                             | {"radius": _radius(profile) - wall}, "XY", 0.0)
    (loop,), corners = _in_step([_Outline.of(profile)])
    moved = _moved_in(loop, corners, wall)
    if moved is None:
        raise RecipeError(f"a {wall:g} mm wall is too thick for the profile; {_THICK}")
    return _face_of(moved, corners)


def _face_of(loop: np.ndarray, corners: list[int]):
    """The flat face inside a closed run of (u, v) points, on XY."""
    return _skin.flat(np.column_stack([loop, np.zeros(len(loop))]), corners)


def _shortened(runs, u, v, start: float, end: float):
    """The runs with a length left off each end, and the axes the profile has where they now
    start."""
    runs = list(runs)
    if min(runs[0].length - start, runs[-1].length - end) < MIN_LENGTH or (
            len(runs) == 1 and runs[0].length - start - end < MIN_LENGTH):
        raise RecipeError("an end of the path is too short for a closed end as thick as the wall")
    if end:
        r = runs[-1]
        runs[-1] = _Run(r.kind, r.length - end, r.at, r.radius, r.axis, r.centre)
    if start:
        r = runs[0]
        (p0, p1), (t0, t1), _ = r.at(np.array([0.0, start]))
        u, v = _carried(p0, t0, p1, t1, u, v)
        runs[0] = _Run(r.kind, r.length - start, lambda s: r.at(np.asarray(s) + start), r.radius, r.axis, r.centre)
    return runs, u, v


# ── Extrusions that change as they go ────────────────────────────────────────

def _twisted_extrude(s: dict):
    plane, offset = _plane(s)
    distance = _number(s, "distance")
    if not MIN_LENGTH <= abs(distance) <= MAX_LENGTH:
        raise RecipeError(f"\"distance\" must be between {MIN_LENGTH:g} and {MAX_LENGTH:g} mm either way, not zero")
    profile = s.get("profile")
    if not isinstance(profile, dict):
        raise RecipeError("\"profile\" must be an object with a \"type\"")
    taper = _number(s, "taper", 0.0)
    if abs(taper) > 60:
        raise RecipeError("\"taper\" is the sides' lean in degrees, up to 60 (a few degrees is usual)")
    scale = _share(s["scale"], "scale", 0.001) if "scale" in s else None
    twist = _share(s["twist"], "twist")[0] if "twist" in s else None
    if twist is not None and np.abs(np.diff(twist.y)).sum() > 3600:
        raise RecipeError("\"twist\" is in degrees, ten turns at most")
    crown = _number(s, "crown", 0.0)
    wall, opened = _wall(s, ("end",), ("start", "end"))
    if crown and wall:
        raise RecipeError("a crowned top has to be solid; leave out \"wall\" or \"crown\"")
    if crown < 0 and -crown >= abs(distance):
        raise RecipeError("the top is dished deeper than the part is tall")

    u, v, n = (np.array(a) for a in _PLANES[plane])
    way = n * math.copysign(1, distance)
    height = abs(distance) + max(crown, 0.0)
    lean = math.tan(math.radians(taper)) * height
    run = _line_run(n * offset, n * offset + way * height)

    def column(p, lean, scale=scale, twist=twist):
        return _Sweep(_Outline.of(p), [run], u, v, scale, twist, lean)

    outer = column({k: x for k, x in profile.items() if k != "holes"}, lean)
    rows = outer.rows()[0]
    rows.check(lambda _, p: "as it twists; use less twist, or a rounder profile")
    inner = None
    if wall:
        skip = tuple(0.0 if key in opened else wall for key in ("start", "end"))
        inner = outer.rows(wall, skip)[0].skin()
    shape = _hollow(s, rows.skin(), inner, opened) if wall else _skin.solid(rows.skin())
    tools = []
    for hole in profile.get("holes") or []:
        if not isinstance(hole, dict):
            raise RecipeError("profile \"holes\" must be a list of profiles")
        tools.append(_skin.solid(column(hole, -lean).rows()[0].skin()))      # a hole widens as the part narrows
    if crown:
        top = outer.loops([abs(distance) / height])[0]
        tools.append(_above_crown(top, n * offset + way * abs(distance), u, v, way, crown))
    return _boolean("cut", shape, tools) if tools else shape


def _above_crown(loop, origin, u, v, way, crown: float):
    """What to cut off above a crowned top: level along the outline's edge, *crown* higher in
    the middle."""
    lo, hi = loop.min(axis=0), loop.max(axis=0)
    middle, half = (lo + hi) / 2, (hi - lo) / 2
    x, y = loop[:, 0], loop[:, 1]
    area = abs(float(x @ np.roll(y, -1) - y @ np.roll(x, -1))) / 2
    # A dome over a round outline, a pillow over a square one; both are level at its edge.
    square = min(max((area / (4 * half[0] * half[1]) - math.pi / 4) / (1 - math.pi / 4), 0.0), 1.0)
    p = np.linspace(-1.2, 1.2, 13)
    a, b = np.meshgrid(p, p, indexing="ij")
    height = crown * (1 - a**2 - b**2 + square * a**2 * b**2)
    return _block(middle[0] + half[0] * p, middle[1] + half[1] * p, height,
                  float(height.max()) + abs(crown) + half.max(), origin, u, v, way)


# ── Surfaces ─────────────────────────────────────────────────────────────────

def _block(x, y, heights, level: float, origin, u, v, way):
    """The block between a surface over a grid and a flat face at *level* (above or below it)."""
    n = len(y)
    rows = []
    for k, at in enumerate(x):
        top = np.column_stack([np.full(n, at), y, heights[k]])
        foot = np.array([[at, y[-1], level], [at, y[0], level]])
        rows.append(np.concatenate([top, foot]))
    rows = np.array(rows)
    place = np.array([u, v, way])
    speeds = _skin.slopes(x, rows, hold=False) @ place if len(x) > 2 else None
    return _skin.solid(_skin.skin(origin + rows @ place, np.asarray(x, float), speeds, [0, n - 1, n, n + 1]))


def _surface(s: dict):
    plane, _ = _plane(s)
    u, v, way = (np.array(a) for a in _PLANES[plane])
    x, y, z = _heights(s)
    lo, hi = float(z.min()), float(z.max())
    side = s.get("side", "below")
    if side not in ("below", "above"):
        raise RecipeError("\"side\" is \"below\" (the block under the surface) or \"above\"")
    deep = max(np.ptp(x), np.ptp(y))
    below = side == "below"
    base = _number(s, "base") if "base" in s else lo - deep if below else hi + deep
    if (below and base >= lo - MIN_LENGTH) or (not below and base <= hi + MIN_LENGTH):
        raise RecipeError(f"\"base\" is the block's flat face; it must be {'below' if below else 'above'} the whole "
                          f"surface, which runs from {lo:.4g} to {hi:.4g}")
    return _block(x, y, z, base, np.zeros(3), u, v, way)


def _heights(s: dict):
    """The surface as a grid: positions along each axis and the height at each crossing."""
    given = [k for k in ("heights", "points", "along") if k in s] or ["across"] * ("across" in s)
    if len(given) != 1:
        raise RecipeError("describe the surface one way: \"heights\" (a grid) with \"size\", \"points\" "
                          "([x, y, height], on a grid), or curves \"along\" and \"across\"")
    if given[0] == "points":
        raw = s["points"]
        if not isinstance(raw, list) or not raw or not all(isinstance(p, (list, tuple)) for p in raw):
            raise RecipeError("\"points\" is a list of [x, y, height] on a grid")
        if len(raw) > 2500:
            raise RecipeError("\"points\" can have at most 2500 points")
        pts = np.array([_vec(p, 3, f"points[{k}]") for k, p in enumerate(raw)])
        x, i = np.unique(np.round(pts[:, 0], 6), return_inverse=True)
        y, j = np.unique(np.round(pts[:, 1], 6), return_inverse=True)
        if len(x) * len(y) != len(pts) or len(set(zip(i.tolist(), j.tolist()))) != len(pts):
            raise RecipeError(f"\"points\" must lie on a grid, one for every pairing of x and y: these have {len(x)} "
                              f"x values and {len(y)} y values but {len(pts)} points")
        z = np.empty((len(x), len(y)))
        z[i, j] = pts[:, 2]
    elif given[0] == "heights":
        raw = s["heights"]
        if (not isinstance(raw, list) or len(raw) < 2 or not all(isinstance(r, list) and len(r) == len(raw[0]) >= 2
                                                                 for r in raw)):
            raise RecipeError("\"heights\" is a grid: two or more rows of the same number of heights, the first row "
                              "along the side with the lowest y")
        if len(raw) * len(raw[0]) > 2500:
            raise RecipeError("\"heights\" can have at most 2500 heights")
        z = np.array([_vec(r, len(raw[0]), f"heights[{k}]") for k, r in enumerate(raw)]).T
        size = _vec(s.get("size"), 2, "size", positive=True)
        middle = _vec(s.get("center", [0, 0]), 2, "center")
        x, y = (np.linspace(c - w / 2, c + w / 2, k) for c, w, k in zip(middle, size, z.shape))
    else:
        curves = []
        for key in ("along", "across"):
            c = _Curve(s.get(key, 0), key)
            if c.fixed:
                if "size" not in s:
                    raise RecipeError(f"give \"{key}\" as [position, height] points, or say how big the surface is "
                                      "with \"size\"")
                j = 0 if key == "along" else 1
                w = _vec(s["size"], 2, "size", positive=True)[j]
                mid = _vec(s.get("center", [0, 0]), 2, "center")[j]
                c.x, c.y, c.m = np.array([mid - w / 2, mid + w / 2]), np.repeat(c.y, 2), np.zeros(2)
            elif len(c.x) < 2:
                raise RecipeError(f"\"{key}\" needs two or more points")
            curves.append(c)
        a, b = curves
        x, y = (np.unique(np.concatenate([c.x, np.linspace(c.x[0], c.x[-1], 4 * len(c.x) - 3)])) for c in curves)
        z = a(x)[:, None] + b(y)[None]
    if len(x) < 2 or len(y) < 2 or min(np.diff(x).min(), np.diff(y).min()) < MIN_LENGTH:
        raise RecipeError("the surface needs at least two different positions each way")
    return x, y, z


# ── Lettering ────────────────────────────────────────────────────────────────

# Plain bold faces that come with each system, by file name, best first.
_FONTS = ("arialbd.ttf", "Arial Bold.ttf", "segoeuib.ttf", "Helvetica.ttc", "verdanab.ttf", "Verdana Bold.ttf",
          "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf", "NotoSans-Bold.ttf", "tahomabd.ttf")
_FONT_FOLDERS = ("{WINDIR}/Fonts", "/System/Library/Fonts/Supplemental", "/Library/Fonts", "/System/Library/Fonts",
                 "/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/truetype/liberation",
                 "/usr/share/fonts/truetype/liberation2", "/usr/share/fonts/truetype/noto", "/usr/share/fonts/TTF")


def _font() -> str:
    """A bold sans font file on this computer."""
    import os
    folders = [f.replace("{WINDIR}", os.environ.get("WINDIR", "C:/Windows")) for f in _FONT_FOLDERS]
    for name in _FONTS:
        for folder in folders:
            path = os.path.join(folder, name)
            if os.path.isfile(path):
                return path
    raise RecipeError("no bold font was found on this computer to letter with; leave the text out, or cut it from "
                      "simple shapes")


def _words(s: dict) -> str:
    text = s.get("text")
    if not isinstance(text, str) or not text.strip():
        raise RecipeError("\"text\" is the words to letter")
    text = text.strip()
    if len(text) > 80 or "\n" in text:
        raise RecipeError("\"text\" is one line of at most 80 characters; use a step for each line")
    return text


def _text(s: dict):
    text = _words(s)
    size, depth = _length(s, "size"), _length(s, "depth")
    reach = _number(s, "reach", 0.0)
    if reach < 0:
        raise RecipeError("\"reach\" can't be negative")
    normal = _direction(s.get("direction", "+z"), "direction")
    if "at" not in s:
        raise RecipeError("\"at\" is required: the point on the surface the lettering is centred on")
    at = _vec(s["at"], 3, "at")
    align = s.get("align", "center")
    if align not in ("left", "center", "right"):
        raise RecipeError("\"align\" is \"left\", \"center\" or \"right\"")
    _, up = _upright(normal, _direction(s["up"], "up") if "up" in s else None)
    right = np.cross(up, normal)                     # so it reads the right way round from outside
    cutting = s.get("mode") == "cut"
    # Cut letters start a little above the surface; raised ones start on it, or below by "reach".
    low, high = (-depth, max(reach, 0.01)) if cutting else (-reach, depth)
    faces, width = _letters(text, size)
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.gp import gp_Ax3, gp_Trsf

    from .build import _gdir, _gvec
    shift = {"left": 0.0, "center": -width / 2, "right": -width}[align]
    origin = at + right * shift - up * size / 2 + normal * low
    place = gp_Trsf()
    place.SetTransformation(gp_Ax3(_pnt(origin), _gdir(normal), _gdir(right)), gp_Ax3())
    solid = BRepPrimAPI_MakePrism(BRepBuilderAPI_Transform(faces, place, True).Shape(),
                                  _gvec(normal * (high - low))).Shape()
    if solid.IsNull() or not _is_valid(solid) or _volume(solid) <= 0:
        raise RecipeError("couldn't make solid letters of this text; try plain capital letters and digits")
    return solid


def _letters(text: str, size: float):
    """The text's letters as flat shapes on XY with capitals *size* tall, and its width."""
    from fontTools.ttLib import TTFont
    from OCP.Graphic3d import Graphic3d_HorizontalTextAlignment, Graphic3d_VerticalTextAlignment
    from OCP.gp import gp_Ax3
    from OCP.NCollection import NCollection_Utf8String
    from OCP.StdPrs import StdPrs_BRepFont, StdPrs_BRepTextBuilder

    from .build import _bounds, _translate
    path = _font()
    with TTFont(path, fontNumber=0, lazy=True) as font:
        known = font.getBestCmap()
        capital = getattr(font["OS/2"], "sCapHeight", 0) or 0.716 * font["head"].unitsPerEm
        em = font["head"].unitsPerEm
        missing = sorted({c for c in text if ord(c) not in known})
    if missing:
        raise RecipeError(f"the lettering font has no {' '.join(missing)}; use plain letters, digits and signs")

    def build(words, points):
        font = StdPrs_BRepFont(NCollection_Utf8String(path), points, 0)
        shape = StdPrs_BRepTextBuilder().Perform(
            font, NCollection_Utf8String(words), gp_Ax3(), Graphic3d_HorizontalTextAlignment.Graphic3d_HTA_LEFT,
            Graphic3d_VerticalTextAlignment.Graphic3d_VTA_BOTTOM)
        if shape.IsNull():
            raise RecipeError("couldn't draw this text")
        return shape
    points = size * em / capital
    tall = _bounds(build("H", points))
    points *= size / float(tall[1][1] - tall[0][1])
    shape = build(text, points)
    (x0, _, _), (x1, _, _) = _bounds(shape)
    base = _bounds(build("H", points))[0][1]
    return _translate(shape, np.array([-x0, -base, 0.0])), float(x1 - x0)


# ── Grooves ──────────────────────────────────────────────────────────────────

def _groove(body, s: dict, warnings: list[str], label: str):
    """A groove round the outside of the part where a plane crosses it: a parting line, a shut
    line, the gap between two buttons."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.gp import gp_Pln

    from .build import _bounds, _count_solids, _gdir
    plane, offset = _plane(s)
    width, depth = _length(s, "width"), _length(s, "depth")
    u, v, n = (np.array(a) for a in _PLANES[plane])
    lo, hi = _bounds(body)
    size = float(np.linalg.norm(hi - lo)) + 1
    middle = (lo + hi) / 2
    level = gp_Pln(_pnt(middle + n * (offset - middle @ n)), _gdir(n))
    cut = BRepAlgoAPI_Common(BRepBuilderAPI_MakeFace(level, -size, size, -size, size).Face(), body)
    crossed = _faces(cut.Shape()) if cut.IsDone() else []
    if not crossed:
        raise RecipeError(f"the plane {plane} at {offset:g} doesn't cross the part, which runs from "
                          f"{float(lo @ n):.4g} to {float(hi @ n):.4g} there")
    outer, inner = [], []
    for face in crossed:
        rim = _Outline.round(face, u, v)
        outer += [_slab(o, u, v, n * offset, n * width / 2) for o in _parallel(rim, -(2 * width + depth))]
        inner += [_slab(o, u, v, n * offset, n * width) for o in _parallel(rim, depth)]
    if not outer:
        raise RecipeError("couldn't follow the part's outline there; move the groove a little")
    tools = [_boolean("cut", o, inner) if inner else o for o in outer]
    if (w := s.get("within")) is not None:
        if not isinstance(w, dict) or set(w) != {"min", "max"}:
            raise RecipeError("\"within\" is {\"min\": [x, y, z], \"max\": [x, y, z]}, the part of the outline to "
                              "groove")
        a, b = _vec(w["min"], 3, "within.min"), _vec(w["max"], 3, "within.max")
        if np.any(b - a < MIN_LENGTH):
            raise RecipeError("\"within\" needs every max to be more than its min")
        box = BRepPrimAPI_MakeBox(_pnt(a), _pnt(b)).Shape()
        tools = [t for t in (_boolean("intersect", t, [box]) for t in tools) if _count_solids(t)]
        if not tools:
            raise RecipeError("the groove's outline doesn't pass through \"within\"")
    pieces = _count_solids(body)
    out = _combined("cut", body, tools)
    if len(_faces(out)) == len(_faces(body)):
        warnings.append(f"{label} removed no material.")
    if _count_solids(out) > pieces:
        warnings.append(f"{label} cuts right through, leaving {_count_solids(out)} separate pieces.")
    return out


def _slab(o: _Outline, u, v, middle, half):
    """What is inside an outline, *half* to either side of its plane."""
    (loop,), corners = _in_step([o])
    flat = middle + loop @ np.array([u, v])
    return _skin.solid(_skin.skin(np.array([flat - half, flat + half]), np.array([0.0, 1.0]), None, corners))


# ── Embossing ────────────────────────────────────────────────────────────────

_SEEN = "\"from\" is the side it is seen from: \"+x\", \"-x\", \"+y\", \"-y\", \"+z\" or \"-z\""


def _emboss(body, s: dict, warnings: list[str], label: str):
    """Press a shape into the surface it faces, or raise it, by the same depth all over however
    the surface curves: windows, lights, screens, badges, the outline of a battery door."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism

    from .build import _count_solids, _gvec, _translate
    if ("depth" in s) == ("height" in s):
        raise RecipeError("give \"depth\" to sink the shape into the surface, or \"height\" to raise it")
    raised = "height" in s
    deep = _length(s, "height" if raised else "depth")
    sides = s.get("from")
    for side in sides if isinstance(sides, list) and sides and isinstance(sides[0], str) else [sides]:
        way = _direction(side, "from")
        j = int(np.argmax(np.abs(way)))
        if abs(way[j]) < 0.9999:
            raise RecipeError(_SEEN + " (or a list of them)")
        plane = ("YZ", "XZ", "XY")[j]
        face, spots = _embossed(s, plane, way)
        near = _first_hits(body, spots, way)
        if not near:
            raise RecipeError(f"the shape misses the part, seen from {side}: its points are "
                              f"{' and '.join(plane.lower())} positions in the part's own coordinates")
        # Only the surface met first: the prism stops short of whatever is behind it.
        spare = 0.25 * (max(near) - min(near)) + deep
        low, high = min(near) - spare, max(near) + spare + deep
        prism = BRepPrimAPI_MakePrism(_translate(face, way * low), _gvec(way * (high - low))).Shape()
        near_by = _around(body, prism, 2 * deep)
        moved = _boolean("intersect", prism, [_translate(near_by, way * (deep if raised else -deep))])
        if raised:
            body = _combined("add", body, [moved])
        else:
            tool = _boolean("cut", prism, [moved]) if _count_solids(moved) else prism
            body = _combined("cut", body, [tool])
    return body


def piece_of_skin(whole, inside, profile, side, gap: float):
    """The piece of a body's wall, the outside less the *inside*, within a profile seen from one
    side and made smaller by *gap* all round."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism

    from .build import _count_solids, _gvec, _translate
    way = _direction(side, "from")
    j = int(np.argmax(np.abs(way)))
    if abs(way[j]) < 0.9999:
        raise RecipeError(_SEEN)
    plane = ("YZ", "XZ", "XY")[j]
    u, v, _ = (np.array(a) for a in _PLANES[plane])
    face, spots = _embossed({"profile": profile}, plane, way)
    if gap:
        left = _parallel(_Outline.of(profile), gap)
        if not left:
            raise RecipeError(f"nothing is left of the profile with a {gap:g} mm gap round it")
        face = _drawn(max(left, key=lambda o: o.length), u, v)
    near = _first_hits(whole, spots, way)
    if not near:
        raise RecipeError(f"the profile misses the shape, seen from {side}: its points are "
                          f"{' and '.join(plane.lower())} positions in the part's own coordinates")
    deep = _first_hits(inside, spots, way) or near
    low = min(near + deep) - 0.5 * (max(near) - min(near)) - 1
    prism = BRepPrimAPI_MakePrism(_translate(face, way * low), _gvec(way * (max(near) + 1 + max(near) - low))).Shape()
    piece = _combined("cut", _combined("intersect", prism, [whole]), [inside])
    if _count_solids(piece) > 1:                # the far wall, where the prism reached that as well
        piece = max(_solids(piece), key=lambda b: float(_np(_middle(b)) @ way))
    return piece


def _middle(body):
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(body, props)
    return props.CentreOfMass()


def _around(body, shape, spare: float):
    """The piece of the part near a shape. Cutting this small piece first takes a moment, and then
    each of the hundred walls of some lettering meets far less surface."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox

    from .build import _bounds
    lo, hi = _bounds(shape)
    return _boolean("intersect", body, [BRepPrimAPI_MakeBox(_pnt(lo - spare), _pnt(hi + spare)).Shape()])


def _embossed(s: dict, plane: str, way):
    """The shape to emboss as flat faces on its plane through the origin, and points spread over it."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Ax3, gp_Trsf

    from .build import _gdir
    if ("profile" in s) == ("text" in s):
        raise RecipeError("give a \"profile\" to emboss, or \"text\" with its \"size\" and where it goes, \"at\"")
    u, v, _ = (np.array(a) for a in _PLANES[plane])
    if "text" in s:
        if "line" in s:
            raise RecipeError("\"line\" is for a profile's outline, not for text")
        flat, width = _letters(_words(s), _length(s, "size"))
        a, b = _vec(s.get("at", [0, 0]), 2, "at")
        _, up = _upright(way, None)
        right = np.cross(up, way)
        size = _length(s, "size")
        corner = a * u + b * v - right * width / 2 - up * size / 2
        place = gp_Trsf()
        place.SetTransformation(gp_Ax3(_pnt(corner), _gdir(way), _gdir(right)), gp_Ax3())
        grid = [(x, y) for x in np.linspace(0, width, 9) for y in (0, size / 2, size)]
        return (BRepBuilderAPI_Transform(flat, place, True).Shape(),
                [corner + right * x + up * y for x, y in grid])
    if any(k in s for k in ("size", "at")):
        raise RecipeError("\"size\" and \"at\" place text; a profile has its own \"center\"")
    profile = s["profile"]
    face = _profile_face(profile, plane, 0.0)
    o = _Outline.of({k: x for k, x in profile.items() if k != "holes"} if isinstance(profile, dict) else profile)
    rim = o.at(np.linspace(0, o.length, 49)[:-1])
    middle = (rim.min(axis=0) + rim.max(axis=0)) / 2
    spots = np.concatenate([middle + (rim - middle) * k for k in (1, 0.7, 0.35)] + [middle[None]])
    if "line" in s:
        face = _band(face, o, _length(s, "line") / 2, u, v)
        spots = rim
    return face, list(spots @ np.array([u, v]))


def _band(face, o: _Outline, half: float, u, v):
    """The flat band *half* to either side of a face's outline."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeOffset
    from OCP.BRepTools import BRepTools
    from OCP.GeomAbs import GeomAbs_Intersection
    from OCP.TopAbs import TopAbs_WIRE
    from OCP.TopoDS import TopoDS

    if "curve" not in o.kinds:  # lines and arcs stay lines and arcs, which are far quicker to cut with
        sides = []
        for away in (half, -half):
            try:
                mk = BRepOffsetAPI_MakeOffset(BRepTools.OuterWire_s(_faces(face)[0]), GeomAbs_Intersection)
                mk.Perform(away)
                wire = mk.Shape() if mk.IsDone() else None
                made = (BRepBuilderAPI_MakeFace(TopoDS.Wire_s(wire), True)
                        if wire is not None and not wire.IsNull() and wire.ShapeType() == TopAbs_WIRE else None)
            except Exception:
                made = None
            if made is not None and made.IsDone() and _is_valid(made.Face()):
                sides.append(made.Face())
        if len(sides) == 2:
            return _boolean("cut", *sides[:1], sides[1:])
    outer, inner = _parallel(o, -half), _parallel(o, half)
    if not outer or not inner:
        raise RecipeError("\"line\" is wider than the shape it goes round")
    return _boolean("cut", _drawn(outer[0], u, v), [_drawn(i, u, v) for i in inner])


def _drawn(o: _Outline, u, v):
    (loop,), corners = _in_step([o])
    return _skin.flat(loop @ np.array([u, v]), corners)


def _first_hits(body, spots, way) -> list[float]:
    """How far along *way* the part's surface lies over each spot, seen from that side."""
    from OCP.gp import gp_Lin
    from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector

    from .build import _gdir
    rays = IntCurvesFace_ShapeIntersector()
    rays.Load(body, 1e-4)
    near = []
    for p in spots:
        rays.Perform(gp_Lin(_pnt(p), _gdir(way)), -4 * MAX_LENGTH, 4 * MAX_LENGTH)
        if rays.IsDone() and rays.NbPnt():
            near.append(max(rays.WParameter(k) for k in range(1, rays.NbPnt() + 1)))
    return near


# ── Curved profiles ──────────────────────────────────────────────────────────

def outline(p: dict, kind: str, plane: str, offset: float):
    """The flat face inside a curved profile."""
    from .build import _face_from_edges
    u, v, n = (np.array(a) for a in _PLANES[plane])
    middle = _vec(p["center"], 2, "profile center") if "center" in p else np.zeros(2)
    turn = _turned(math.radians(_number(p, "angle", 0.0)))

    def to3d(points):
        pts = np.atleast_2d(points) @ turn.T + middle
        return n * offset + pts @ np.array([u, v])

    if kind == "spline":
        return _face_from_edges(_spline_edges(p, lambda q: n * offset + np.atleast_2d(q) @ np.array([u, v])))
    if kind == "ellipse":
        return _face_from_edges([_ellipse_edge(_vec(p.get("size"), 2, "size", positive=True) / 2, to3d)])
    if kind == "superellipse":
        half = _vec(p.get("size"), 2, "size", positive=True) / 2
        power = _number(p, "exponent", 4.0)
        if not 1 <= power <= 20:
            raise RecipeError("\"exponent\" is between 1 (a diamond) and 20 (nearly a rectangle): 2 is an ellipse, "
                              "4 a squircle")
        q = _quarter(power, steps=16)[:-1]
        turns = [np.array(m) for m in ([[1, 0], [0, 1]], [[-1, 0], [0, 1]], [[-1, 0], [0, -1]], [[1, 0], [0, -1]])]
        back = np.vstack([q[1:], [[0.0, 1.0]]])[::-1]              # the same quarter, the other way round
        loop = np.concatenate([(q if k % 2 == 0 else back) @ m for k, m in enumerate(turns)])
        return _skin.flat(to3d(loop * half), [0, 16, 32, 48] if power < 1.6 else None)
    return _face_from_edges(_airfoil_edges(p, to3d))


def _ellipse_edge(half, to3d):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
    from OCP.gp import gp_Ax2, gp_Circ, gp_Elips

    from .build import _gdir
    c, x, y = to3d([[0, 0], [1, 0], [0, 1]])
    x, y = x - c, y - c
    if abs(half[0] - half[1]) < MIN_LENGTH:
        return BRepBuilderAPI_MakeEdge(gp_Circ(gp_Ax2(_pnt(c), _gdir(np.cross(x, y)), _gdir(x)), float(half[0]))).Edge()
    if half[0] < half[1]:
        x, y = y, -x
    axes = gp_Ax2(_pnt(c), _gdir(np.cross(x, y)), _gdir(x))
    return BRepBuilderAPI_MakeEdge(gp_Elips(axes, float(max(half)), float(min(half)))).Edge()


def _airfoil_edges(p: dict, to3d):
    """A NACA four-digit section: nose towards -u, trailing edge (cut off square) towards +u."""
    code = p.get("naca", "2412")
    code = f"{code:04d}" if isinstance(code, int) and not isinstance(code, bool) and code >= 0 else code
    if not isinstance(code, str) or len(code) != 4 or not code.isdigit() or not 4 <= int(code[2:]) <= 40:
        raise RecipeError("\"naca\" is four digits, e.g. \"2412\": camber 2 % at 40 % of the chord, 12 % thick "
                          "(4 to 40 % thick; \"0012\" is symmetrical)")
    chord = _length(p, "chord")
    camber, at, thick = int(code[0]) / 100, int(code[1]) / 10, int(code[2:]) / 100
    blunt = (_length(p, "trailing_edge") if "trailing_edge" in p else 0.01 * chord) / chord
    if blunt > 0.8 * thick:
        raise RecipeError(f"\"trailing_edge\" is too thick for a section {thick * chord:.4g} mm thick")
    x = (1 - np.cos(np.linspace(0, math.pi, 31))) / 2
    half = 5 * thick * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    half += blunt * x / 2
    line, lean = np.zeros_like(x), np.zeros_like(x)
    if camber and at:
        front = x < at
        line = np.where(front, camber / at**2 * (2 * at * x - x**2),
                        camber / (1 - at) ** 2 * (1 - 2 * at + 2 * at * x - x**2))
        lean = np.arctan(np.where(front, 2 * camber / at**2 * (at - x), 2 * camber / (1 - at) ** 2 * (at - x)))
    upper = np.column_stack([x - half * np.sin(lean), line + half * np.cos(lean)])
    lower = np.column_stack([x + half * np.sin(lean), line - half * np.cos(lean)])
    run = np.concatenate([upper[::-1], lower[1:]]) - [0.5, 0]
    pts = to3d(run * chord)
    step = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    return [_skin.edge(pts, step), _skin.edge(pts[[-1, 0]], np.array([0.0, 1.0]))]


def _spline_edges(p: dict, to3d):
    """A closed curve through points, smooth but for its corners and straight runs."""
    raw = p.get("points")
    if not isinstance(raw, list) or len(raw) < 3:
        raise RecipeError("a spline profile needs at least 3 points; it closes by itself")
    if len(raw) > _MAX_POINTS:
        raise RecipeError(f"a spline profile can have at most {_MAX_POINTS} points")
    pts, corner, line = [], [], []
    for k, item in enumerate(raw):
        kind = None
        if isinstance(item, dict):
            if len(item) != 1 or (kind := next(iter(item))) not in ("corner", "line"):
                raise RecipeError(f"points[{k}] is [u, v], {{\"corner\": [u, v]}} for a sharp corner, or "
                                  "{\"line\": [u, v]} for a straight run from the point before")
            item = item[kind]
        pts.append(_vec(item, 2, f"points[{k}]"))
        corner.append(kind == "corner")
        line.append(kind == "line")
    if np.linalg.norm(pts[0] - pts[-1]) < MIN_LENGTH:              # closed by repeating the first point
        corner[0] |= corner.pop()
        line[0] |= line.pop()
        pts.pop()
    pts = np.array(pts)
    n = len(pts)
    size = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
    if size.min() < MIN_LENGTH:
        k = int(np.argmin(size))
        raise RecipeError(f"points {k + 1} and {(k + 1) % n + 1} of the spline are the same")
    # A run of curve lasts until a corner or a straight run; from a corner straight to the next
    # break there is nothing to curve through.
    breaks = [k for k in range(n) if corner[k] or line[k] or line[(k + 1) % n]]
    edges, net = [], []
    if not breaks:
        loop = np.vstack([pts, pts[:1]])
        runs = [(loop, None, None, True)]
    else:
        runs = []
        for a, b in zip(breaks, breaks[1:] + [breaks[0] + n]):
            run = pts[np.arange(a, b + 1) % n]
            if len(run) == 2 and (line[b % n] or corner[a % n] or corner[b % n]):
                runs.append((run, None, None, False))
                continue
            def along(i, j):
                d = pts[j % n] - pts[i % n]
                return d / np.linalg.norm(d)
            first = along(a - 1, a) if line[a % n] and not corner[a % n] else None
            last = along(b, b + 1) if line[(b + 1) % n] and not corner[b % n] else None
            runs.append((run, first, last, False))
    for run, first, last, closed in runs:
        t = np.concatenate([[0.0], np.cumsum(np.sqrt(np.linalg.norm(np.diff(run, axis=0), axis=1)))])
        pace = [None if d is None else d * float(np.linalg.norm(run[i] - run[j]) / abs(t[i] - t[j]))
                for d, i, j in ((first, 1, 0), (last, -1, -2))]
        m = _skin.slopes(t, run, *pace, hold=False, round_again=closed)
        edges.append(_skin.smooth_edge(to3d(run), t, to3d(m) - to3d([0, 0])))
        fine = np.unique(np.concatenate([np.linspace(a, b, 9) for a, b in zip(t[:-1], t[1:])]))
        net.append(_skin.follow(t, run, m, fine)[:-1])
    if at := _skin.tangled(np.concatenate(net)):
        raise RecipeError(f"the spline crosses itself near [{at[0]:.4g}, {at[1]:.4g}]; check the order of its points, "
                          "which go round the outline one way")
    return edges
