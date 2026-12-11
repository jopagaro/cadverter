"""The marks a workshop drawing speaks with: how smooth a surface is to be, how true a shape, which
face the others are measured from, where it is welded, where it is broken off, and which way its
views are laid out.

They are drawn to their standards (ISO 21920 and 1302 for surfaces, ISO 1101 and 5459 for
geometric tolerances and datums, ISO 2553 A and AWS A2.4 for welds, ISO 5456-2 for the projection),
at the size of the drawing's text. A recipe gives the point each is about; like a leader's text
they find their own place near it.
"""

from __future__ import annotations

import math
import re

from .build import RecipeError, _count, _label
from .drafting import CROSSED, SIDES, Spot, _crosses, _grown, _inside, _Obstacles, _overlap

SYMBOL_OPS = ("surface_finish", "datum", "geometric_tolerance", "weld", "centre_hole")
KEPT = ("required", "allowed", "none")
_SHAPES = ("rect", "polyline", "circle", "slot", "polygon", "ellipse", "bolt_circle", "line", "arc", "break_line", "detail")
_TOWARD = {"right": (1, 1e-4), "left": (-1, 1e-4), "top": (1e-4, 1), "bottom": (1e-4, -1)}          # a hair off square, past the ends of lines
MACHINING = ("required", "any", "none")
WELDS = ("fillet", "v", "bevel", "square", "plug")

# How each tolerated property is drawn, in a square of side 1 about the origin:
# ("l", x0, y0, x1, y1, …) a line through points, ("c", x, y, r) a circle, ("a", x, y, r, from, to)
# an arc, ("f", x0, y0, …) a filled shape.
PROPERTIES: dict[str, list[tuple]] = {
    "straightness": [("l", -.5, 0, .5, 0)],
    "flatness": [("l", -.5, -.28, .22, -.28, .5, .28, -.22, .28, -.5, -.28)],
    "circularity": [("c", 0, 0, .42)],
    "cylindricity": [("c", 0, 0, .3), ("l", -.5, -.42, -.06, .42), ("l", .06, -.42, .5, .42)],
    "line_profile": [("a", 0, -.22, .45, 0, 180)],
    "surface_profile": [("a", 0, -.22, .45, 0, 180), ("l", -.45, -.22, .45, -.22)],
    "parallelism": [("l", -.36, -.42, .04, .42), ("l", -.04, -.42, .36, .42)],
    "perpendicularity": [("l", -.45, -.4, .45, -.4), ("l", 0, -.4, 0, .45)],
    "angularity": [("l", .45, .35, -.45, -.35, .45, -.35)],
    "position": [("c", 0, 0, .3), ("l", -.5, 0, .5, 0), ("l", 0, -.5, 0, .5)],
    "concentricity": [("c", 0, 0, .24), ("c", 0, 0, .45)],
    "symmetry": [("l", -.3, .25, .3, .25), ("l", -.5, 0, .5, 0), ("l", -.3, -.25, .3, -.25)],
    "runout": [("l", -.32, -.42, .3, .34), ("f", .36, .42, .05, .22, .22, .08)],
    "total_runout": [("l", -.5, -.42, .12, -.42), ("l", -.5, -.42, -.06, .24), ("l", .12, -.42, .44, .2),
                     ("f", 0, .34, -.25, .14, -.08, .02), ("f", .5, .32, .25, .1, .44, -.02)],
}


class Symbols:
    """Mixed into draw._Drawing."""

    # ── reading them ──────────────────────────────────────────────────────────

    @staticmethod
    def _aimed(s: dict, sides: bool = True) -> dict:
        """A mark's step, once what it is about is clear: a point, or a dimension by its "id"."""
        from .draw import _text, _xy

        if isinstance(s.get("at"), str):
            s = {**{k: v for k, v in s.items() if k != "at"}, "dimension": s["at"]}
        if "dimension" not in s:
            _xy(s, "at")
        elif "at" in s:
            raise RecipeError("give \"at\", a point, or \"dimension\", the \"id\" of one, not both")
        else:
            _text(s, "dimension")
        if sides and "side" in s and str(s["side"]).lower() not in SIDES:
            raise RecipeError("\"side\" must be \"left\", \"right\", \"top\" or \"bottom\"")
        return s

    def _op_surface_finish(self, s: dict) -> list:
        s = self._aimed(s)
        _finish_words(s.get("value"))
        if s.get("machining", "required") not in MACHINING:
            raise RecipeError(f"\"machining\" must be one of {', '.join(MACHINING)}: whether the surface has to be cut")
        self.late.append((self.step, "surface_finish", s))
        return []

    def _op_datum(self, s: dict) -> list:
        from .draw import _text

        s = self._aimed(s)
        if not re.fullmatch(r"[A-Z]{1,2}", _text(s, "label")):
            raise RecipeError("a datum's \"label\" is one capital letter, such as \"A\"")
        self.late.append((self.step, "datum", s))
        return []

    def _op_geometric_tolerance(self, s: dict) -> list:
        from .draw import _bool, _text

        s = self._aimed(s)
        if s.get("property") not in PROPERTIES:
            raise RecipeError(f"\"property\" must be one of {', '.join(PROPERTIES)}")
        value = s.get("value")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            raise RecipeError("\"value\" must be the width of the tolerance zone, such as 0.05 (with \"diameter\": true for a round one)")
        _bool(s, "diameter", False)
        if s.get("modifier") not in (None, "M", "L"):
            raise RecipeError("\"modifier\" is \"M\" (at the most material) or \"L\" (at the least)")
        datums = s.get("datums", [])
        if not isinstance(datums, list) or len(datums) > 3 or not all(isinstance(d, str) and 0 < len(_text({"d": d}, "d")) <= 5 for d in datums):
            raise RecipeError("\"datums\" must list up to three datum letters, the most important first: [\"A\", \"B\"]")
        self.late.append((self.step, "geometric_tolerance", s))
        return []

    def _op_weld(self, s: dict) -> list:
        from .draw import _bool, _text, _xy

        _xy(s, "at")
        if s.get("type", "fillet") not in WELDS:
            raise RecipeError(f"a weld's \"type\" must be one of {', '.join(WELDS)}")
        _weld_sides(s)
        for key in ("size", "length", "pitch"):
            if key in s and not isinstance(s[key], str):
                _positive_number(s, key)
        if "pitch" in s and "length" not in s:
            raise RecipeError("\"pitch\" is the distance between welds of a \"length\": give that too")
        for key in ("around", "site"):
            _bool(s, key, False)
        if "tail" in s:
            _text(s, "tail")
        self.late.append((self.step, "weld", s))
        return []

    def _op_centre_hole(self, s: dict) -> list:
        from .draw import _text, _xy

        size = " ".join(_text(s, "size").split())
        if not re.fullmatch(r"[ABR]\s?\d+(\.\d+)?(\s?/\s?\d+(\.\d+)?)?", size):
            raise RecipeError("\"size\" is the form, the pilot hole and the countersink to ISO 6411: \"A2.5/5.3\"")
        if s.get("keep", "required") not in KEPT:
            raise RecipeError(f"\"keep\" must be one of {', '.join(KEPT)}: whether the centre hole stays on the finished part")
        _xy(s, "at")
        n = _count(s, "count") if "count" in s else 1
        self.late.append((self.step, "centre_hole", {**s, "size": (f"{n}x " if n > 1 else "") + f"ISO 6411-{size}"}))
        return []

    def _late_centre_hole(self, s: dict, th: float) -> list:
        """The arrowhead on the end of a shaft that says it has, or must not keep, the hole it was turned on."""
        x, y = map(float, s["at"])
        keep, view = s.get("keep", "required"), self._view_of([(x, y)], self.view_boxes)
        side = min(("right", view[2] - x), ("left", x - view[0]), ("top", view[3] - y), ("bottom", y - view[1]), key=lambda v: abs(v[1]))[0]
        self.callouts.append((self._step_of(s), (x, y), 0.0, s["size"], False, side))
        if keep == "allowed":                    # no sign then, only the size
            return []
        Q = _placed((x, y), {"right": 0, "top": 90, "left": 180, "bottom": -90}[side], th)
        line = {"layer": self._layer("DIMENSIONS"), "lineweight": 25}
        made = [self.msp.add_lwpolyline([Q(1.2, .7), Q(0, 0), Q(1.2, -.7)], dxfattribs=line)]
        if keep == "none":
            made.append(self.msp.add_line(Q(0, .9), Q(0, -.9), dxfattribs=line))
        self._look_round()
        self.obstacles.add(made, CROSSED)
        return made

    def _op_break_line(self, s: dict) -> list:
        """Where something goes on but the drawing doesn't: a thin line, with a zigzag once it is
        known how large."""
        from .draw import _dist, _xy

        a, b = _xy(s, "from"), _xy(s, "to")
        if _dist(a, b) < 1e-6:
            raise RecipeError("\"from\" and \"to\" are the same point")
        self.late.append((self.step, "break_line", s))
        return [self.msp.add_line(a, b, dxfattribs=self._break_look(s))]

    def _break_look(self, s: dict) -> dict:
        return {"lineweight": 18, **self._attribs({"layer": "BREAK", **{k: s[k] for k in ("layer", "color") if k in s}})}

    # ── drawing them ──────────────────────────────────────────────────────────

    def _late_break_line(self, s: dict, th: float, f: float) -> list:
        from .draw import _xy

        for e in self.made.pop(self._step_of(s)):
            self.msp.delete_entity(e)
        a, b = _xy(s, "from"), _xy(s, "to")
        long = math.dist(a, b)
        u, n = ((b[0] - a[0]) / long, (b[1] - a[1]) / long), (-(b[1] - a[1]) / long, (b[0] - a[0]) / long)
        past, step = 2 * f, min(1.6 * f, long / 8)

        def at(along: float, out: float) -> tuple[float, float]:
            return a[0] + u[0] * along + n[0] * out, a[1] + u[1] * along + n[1] * out

        middle, high = long / 2, min(3.2 * f, long / 4)
        points = [at(-past, 0), at(middle - step, 0), at(middle - step / 2, high), at(middle + step / 2, -high), at(middle + step, 0), at(long + past, 0)]
        return [self.msp.add_lwpolyline(points, dxfattribs=self._break_look(s))]

    def place_symbols(self, th: float) -> None:
        """Draw the marks that point at a surface, each where there is room. A datum can hang under
        the frame of a tolerance, so the frames go first."""
        for i, op, s in sorted((job for job in self.late if job[1] in SYMBOL_OPS), key=lambda job: job[1] != "geometric_tolerance"):
            self.label = _label(int(i), self.ops[i])
            self.made[i] = self.made.get(i, []) + self._guarded(i, s, lambda op=op, s=s: getattr(self, f"_late_{op}")(s, th))

    def _pointing(self, at, size: tuple[float, float], th: float, side: str | None = None, inside: float = 1.5, rise: float = 0.0) -> tuple[list, Spot]:
        """A leader to something of a size that finds its own place, outside the part; to one that
        stands ``rise`` high on the end of it."""
        spot = self.find_room(at, 0.0, "", th, size=size, inside=inside, side=side, solid=4.0, rise=rise)
        long = max(math.dist(spot.tip, spot.elbow), 1e-12)
        if inside > 1 and self._in_material(tuple(a + (b - a) * min(.4 * th / long, 1.0) for a, b in zip(spot.tip, spot.elbow))):
            self.warnings.append(f"{self.label}: its leader runs across the part, as there is no room outside it there: point at another place on "
                                 "the same surface, or leave something else out.")
        return self._led(spot, at, th, rise)

    def _led(self, spot: Spot, at, th: float, rise: float = 0.0) -> tuple[list, Spot]:
        from .draw import _union

        line = {"layer": self._layer("DIMENSIONS")}
        made = self._arrow_line(spot.tip, spot.elbow, th * 0.95, line)
        near = spot.box[0] if spot.right else spot.box[2]
        made.append(self.msp.add_line(spot.elbow, (near, spot.elbow[1]), dxfattribs=line))
        self.obstacles.add([e for e in made if e.dxftype() == "LINE"], CROSSED)
        self.beside.append((at, _union([(*spot.box[:3], spot.box[3] + rise), (*spot.elbow, *spot.elbow)])))
        return made, spot

    # ── on a dimension ────────────────────────────────────────────────────────

    def _held_by(self, s: dict) -> tuple[int, dict, object]:
        """The dimension a mark stands on: its step, its fields and itself as drawn."""
        name = s["dimension"]
        i, step = next(((i, step) for i, step in self.dimensions if self.ops[i].get("id") == name), (None, None))
        if i is None:
            known = sorted({str(self.ops[n]["id"]) for n, _ in self.dimensions if self.ops[n].get("id")})
            raise RecipeError(f"no dimension has the \"id\" {name!r}" + (f"; there is {', '.join(known[:8])}" if known else
                                                                           ": give the dimension an \"id\" and name that"))
        drawn = [e for e in self.made.get(i, []) if e.dxftype() == "DIMENSION"]
        if len(drawn) != 1 or step.get("type") == "angular":
            raise RecipeError(f"{name!r} must be one size, of a length or a diameter, not a chain or an angle")
        return i, step, drawn[0]

    @staticmethod
    def _round(s: dict) -> bool:
        return s.get("type") in ("radius", "diameter")

    def hanging(self, i: int, th: float) -> tuple[float, float]:
        """The room that what hangs under a diameter's number takes there: across, and down from it."""
        name, wide, deep = self.ops[i].get("id"), 0.0, 0.0
        for _, op, s in self.late if name else ():
            if op == "geometric_tolerance" and s.get("dimension") == name:
                wide, deep = max(wide, sum(self._frame_widths(s, th))), deep + 2.3 * th
            elif op == "datum" and s.get("dimension") == name:
                wide, deep = max(wide, 2 * th), deep + 4.8 * th
        return wide, deep

    def _under(self, i: int, dimension, th: float) -> tuple[float, float, float, float]:
        """The box under which the next thing goes that hangs from a round dimension: its number, or
        the last thing hung there."""
        return self.hung.get(i) or self._number_box(dimension)

    def _number_box(self, dimension) -> tuple[float, float, float, float]:
        from .draw import _dimension_texts, _text_box, _union

        return _union([_text_box(t) for t in _dimension_texts(self.doc, dimension)])

    def _ends(self, dimension) -> list[tuple]:
        """The two ends of a dimension line, each with the point it measures from and the way on
        out, past the end."""
        d = dimension.dxf
        a = math.radians(d.get("angle", 0.0))
        u, base = (math.cos(a), math.sin(a)), d.defpoint
        ends = []
        for p in (d.defpoint2, d.defpoint3):
            along = (p.x - base.x) * u[0] + (p.y - base.y) * u[1]
            ends.append(((base.x + u[0] * along, base.y + u[1] * along), (p.x, p.y), along))
        ends.sort(key=lambda end: end[2])
        return [(ends[0][0], ends[0][1], (-u[0], -u[1])), (ends[1][0], ends[1][1], u)]

    def _ends_toward(self, dimension, side: str | None) -> list[tuple]:
        """Those ends, only the one on a ``side`` if the recipe names one."""
        ends = self._ends(dimension)
        if side is None:
            return ends
        x, y = _TOWARD[side]
        facing = [end for end in ends if end[2][0] * x + end[2][1] * y > .5]
        return facing or ends

    def _line_on(self, dimension, size: tuple[float, float], th: float, side: str | None) -> Spot:
        """Where something of a size goes whose leader runs on in line with a dimension line: that
        says it is about the axis or the middle plane, and not about the surface."""
        self._look_round()
        w, h = size
        best = None
        for end, _, (ux, uy) in self._ends_toward(dimension, side):
            for reach in (2.5, 4, 6, 9, 13):
                elbow = (end[0] + ux * reach * th, end[1] + uy * reach * th)
                for right in ((ux > 0,) if abs(uy) < .3 else (True, False)):
                    x0 = elbow[0] + th if right else elbow[0] - th - w
                    box = (x0, elbow[1] - h / 2, x0 + w, elbow[1] + h / 2)
                    grown = _grown(box, th * .45)
                    cost = (.25 * reach + 12 * sum(1 for b in self.taken if _overlap(grown, b)) + 5 * min(self.obstacles.weight_in(grown), 4)
                            + 8 * sum(1 for b in self.taken if _crosses(end, elbow, b)) + 1.2 * self.obstacles.crossing((end[0] + ux * th * .5, end[1] + uy * th * .5), elbow)
                            + 4 * self._in_material(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)))
                    if best is None or cost < best.cost - 1e-9:
                        best = Spot(end, elbow, elbow, box, right, cost)
        self.taken.append(best.box)
        return best

    def _late_surface_finish(self, s: dict, th: float) -> list:
        words, machining = _finish_words(s.get("value")), s.get("machining", "required")
        wide, tall = self._finish_size(words, th)
        side = SIDES.get(str(s.get("side", "")).lower())
        self._look_round()
        if "dimension" in s:
            _, op, dimension = self._held_by(s)
            if self._round(op):                  # at the end of its number, as if that were the surface
                box = self._number_box(dimension)
                right = (box[0] + box[2]) / 2 > op["center"][0]
                at = (box[2] + 1.1 * th if right else box[0] - wide + .5 * th, box[1])
                self.taken.append((at[0] - .81 * th, at[1], at[0] - .81 * th + wide, at[1] + tall))
                self.beside.append((op["center"], self.taken[-1]))
                return self._finish_mark(words, at, 0, th, machining)
            stands = []                          # on one of its extension lines
            for end, start, _ in self._ends(dimension):
                stands += [(start[0] + (end[0] - start[0]) * t, start[1] + (end[1] - start[1]) * t) for t in (.5, .65, .35)]
        else:
            stands = [tuple(map(float, s["at"]))]
        for at in stands:
            lines = self.obstacles.through(at, th * .3)
            # It stands on a level edge, or against the left of an upright one, if that side is open air.
            for turned, way, level in ((0, "top", lambda a: abs((a + 90) % 180 - 90) < 3), (90, "left", lambda a: abs(a % 180 - 90) < 3)):
                off = (at[0], at[1] + th * .2) if not turned else (at[0] - th * .2, at[1])
                if side not in (None, way) or not any(level(a) for a in lines) or self._in_material(off):
                    continue
                x0, x1 = -0.81 * th, wide - 0.81 * th
                box = (at[0] + x0, at[1] + th * .1, at[0] + x1, at[1] + tall) if not turned else (at[0] - tall, at[1] + x0, at[0] - th * .1, at[1] + x1)
                if self.obstacles.in_box(box) == 0 and not any(_overlap(_grown(box, th * .3), b) for b in self.taken):
                    made = self._finish_mark(words, at, turned, th, machining)
                    self.taken.append(box)
                    self.obstacles.add(made[:1], CROSSED)
                    self.beside.append((at, box))
                    return made
        made, spot = self._pointing(stands[0], (wide + .3 * th, .4 * th), th, side, rise=tall)
        x = spot.box[0] + 1.1 * th
        made.append(self.msp.add_line((spot.box[0], spot.elbow[1]), (spot.box[2], spot.elbow[1]), dxfattribs={"layer": self._layer("DIMENSIONS")}))
        return made + self._finish_mark(words, (x, spot.elbow[1]), 0, th, machining)

    def _finish_size(self, words: str, th: float) -> tuple[float, float]:
        return (0.81 + 1.73 + .5) * th + (self._text_width(words, th * .9) if words else 0.0), 3.0 * th

    def _finish_mark(self, words: str, at, turned: float, th: float, machining: str = "required") -> list:
        """The tick that stands on a surface, its point on ``at``, with the roughness under its bar."""
        Q = _placed(at, turned, th)
        slope = math.tan(math.radians(60))
        line = {"layer": self._layer("DIMENSIONS"), "lineweight": 25}
        wide = self._text_width(words, .9) if words else 0.0
        tick = [Q(-1.4 / slope, 1.4), Q(0, 0), Q(3 / slope, 3)] + ([Q(3 / slope + wide + .5, 3)] if words else [])
        made = [self.msp.add_lwpolyline(tick, dxfattribs=line)]
        if machining == "required":
            made.append(self.msp.add_line(Q(-1.4 / slope, 1.4), Q(1.4 / slope, 1.4), dxfattribs=line))
        elif machining == "none":
            made.append(self.msp.add_circle(Q(0, .93), .46 * th, dxfattribs=line))
        if words:
            made.append(self._turned_text(words, Q(3 / slope + .1, 2.7), th * .9, "top_left", turned))
        return made

    def _late_datum(self, s: dict, th: float) -> list:
        self._look_round()
        side, under = SIDES.get(str(s.get("side", "")).lower()), None
        if "dimension" in s:
            i, op, dimension = self._held_by(s)
            if self._round(op):                  # it hangs under the number, or the frame under that
                under = self._under(i, dimension, th)
                belongs, places = op["center"], [((under[0] + 1.2 * th, under[1] - th * .15), [-90])]
            else:                                # in line with the dimension line: the axis, not the surface
                points = self._measured(op)
                belongs = tuple(sum(p[k] for p in points) / len(points) for k in (0, 1))
                places = [(end, [math.degrees(math.atan2(u[1], u[0]))]) for end, _, u in self._ends_toward(dimension, side)]
        else:
            belongs = at = tuple(map(float, s["at"]))
            ways = [a + d for a in self.obstacles.through(at, th * .3) for d in (90, -90)] or [90, -90, 0, 180]
            if side:
                x, y = _TOWARD[side]
                ways = [w for w in ways if math.cos(math.radians(w)) * x + math.sin(math.radians(w)) * y > .5] or [math.degrees(math.atan2(y, x))]
            places = [(at, ways)]
        half, best = th, None
        for stem in (1.8, 3.2, 5.0, 8.0, 12.0) if under is None else (.9,):
            for at, ways in places:
                for way in ways:
                    u = (math.cos(math.radians(way)), math.sin(math.radians(way)))
                    end = (at[0] + u[0] * (stem + .9) * th, at[1] + u[1] * (stem + .9) * th)
                    reach = half * max(abs(u[0]), abs(u[1]))
                    c = (end[0] + u[0] * reach, end[1] + u[1] * reach)
                    box = (c[0] - half, c[1] - half, c[0] + half, c[1] + half)
                    start = (at[0] + u[0] * th * .3, at[1] + u[1] * th * .3)
                    cost = stem * .3 + 12 * sum(1 for b in self.taken if _overlap(_grown(box, th * .3), b)) + 5 * min(self.obstacles.in_box(_grown(box, th * .2)), 4) + (
                        1.2 * self.obstacles.crossing(start, end)) + 4 * self._in_material(start) + 4 * self._in_material(c) + (
                        8 * sum(1 for b in self.taken if _crosses(start, end, b)) if under is None else 0)
                    if best is None or cost < best[0] - 1e-9:
                        best = (cost, at, u, end, c, box)
        _, at, u, end, c, box = best
        self.frames.append((self._step_of(s), box))
        line, n = {"layer": self._layer("DIMENSIONS"), "lineweight": 25}, (-u[1], u[0])
        base = [(at[0] + n[0] * th * .55 * side, at[1] + n[1] * th * .55 * side) for side in (1, -1)]
        tip = (at[0] + u[0] * th * .9, at[1] + u[1] * th * .9)
        made = [self.msp.add_solid([*base, tip], dxfattribs=line), self.msp.add_line(tip, end, dxfattribs=line),
                self._box(box, line), self._fitted(s["label"], c, th * 1.5, th, {"layer": self._layer("TEXT")})]
        if under is not None and i not in self.hung:
            made.append(self.msp.add_line((under[0], at[1]), (max(under[2], at[0] + th), at[1]), dxfattribs=line))
        self.taken.append(box)
        self.obstacles.add(made[1:3], CROSSED)
        self.beside.append((belongs, box))
        return made

    @staticmethod
    def _frame_words(s: dict) -> str:
        return ("Ø" if s.get("diameter") else "") + f"{s['value']:g}"

    def _frame_widths(self, s: dict, th: float) -> list[float]:
        return [2.1 * th, self._text_width(self._frame_words(s), th) + th * (.9 if not s.get("modifier") else 2.4),
                *(max(2 * th, self._text_width(d, th) + th * .9) for d in s.get("datums", []))]

    def _late_geometric_tolerance(self, s: dict, th: float) -> list:
        """A frame of boxes: what is to be true, how true, and to which faces."""
        words, widths, side = self._frame_words(s), self._frame_widths(s, th), 2 * th
        size, place = (sum(widths), side), SIDES.get(str(s.get("side", "")).lower())
        if "dimension" in s:
            i, op, dimension = self._held_by(s)
            if self._round(op):                  # right under its number
                above = self._under(i, dimension, th)
                right = (above[0] + above[2]) / 2 > op["center"][0]
                x, y = above[0] if right else above[2] - size[0], above[1] - th * .3 - side
                spot, made = Spot((x, y), (x, y), (x, y), (x, y, x + size[0], y + side), True), []
                self.hung[i] = spot.box
                self.taken.append(spot.box)
                self.beside.append((op["center"], spot.box))
            else:
                points = self._measured(op)
                middle = tuple(sum(p[k] for p in points) / len(points) for k in (0, 1))
                made, spot = self._led(self._line_on(dimension, size, th, place), middle, th)
        else:
            made, spot = self._pointing(tuple(map(float, s["at"])), size, th, place)
        self.frames.append((self._step_of(s), spot.box))
        x, y = spot.box[0], spot.box[1]
        line, text = {"layer": self._layer("DIMENSIONS"), "lineweight": 25}, {"layer": self._layer("TEXT")}
        middle = y + side / 2
        made.append(self._box(spot.box, line))
        made += self._sign(PROPERTIES[s["property"]], (x + widths[0] / 2, middle), th * 1.25, line)
        for k, wide in enumerate(widths[:-1]):
            x += wide
            made.append(self.msp.add_line((x, y), (x, y + side), dxfattribs=line))
            if k == 0:
                made.append(self._sheet_text(words, (x + th * .45, middle), th, "middle_left", text))
                if s.get("modifier"):
                    c = (x + widths[1] - th * .95, middle)
                    made += [self.msp.add_circle(c, th * .72, dxfattribs=line), self._fitted(s["modifier"], c, th, th * .85, text)]
            else:
                made.append(self._fitted(s["datums"][k - 1], (x + widths[k + 1] / 2, middle), widths[k + 1], th, text))
        return made

    def _late_weld(self, s: dict, th: float) -> list:
        """A weld's reference line. To ISO 2553 A, for a drawing in metric units, what stands on it is
        for the side the arrow points to, and what is on the dashed line beside it for the other; in
        inches, to AWS A2.4, what is below it is for the arrow's side and what is above for the other."""
        def words(*keys) -> str:
            return "-".join(f"{s[k]:g}" if isinstance(s[k], (int, float)) else str(s[k]) for k in keys if k in s)

        before, after, tail = words("size"), words("length", "pitch"), str(s.get("tail", ""))
        w0, w1, w2 = (self._text_width(t, th) + th * .3 if t else 0.0 for t in (before, after, tail))
        wide = 1.6 * th + w0 + 1.4 * th + w1 + (1.4 * th + w2 if tail else .6 * th)
        welded, place = _weld_sides(s)
        made, spot = self._pointing(tuple(map(float, s["at"])), (wide, 3.6 * th), th, place, .2)               # a weld is often in a corner with room in it
        line, text = {"layer": self._layer("DIMENSIONS"), "lineweight": 25}, {"layer": self._layer("TEXT")}
        y, way = spot.elbow[1], 1 if spot.right else -1
        near, far = (spot.box[0], spot.box[2]) if spot.right else (spot.box[2], spot.box[0])
        end = far - way * (1.0 * th + w2 if tail else 0.0)
        made.append(self.msp.add_line((near, y), (end, y), dxfattribs=line))
        if tail:
            for up in (1, -1):
                made.append(self.msp.add_line((end, y), (end + way * th * .8, y + up * th * .8), dxfattribs=line))
            made.append(self._sheet_text(tail, (end + way * th, y), th, "middle_left" if spot.right else "middle_right", text))
        # Sizes read from left to right, whichever way the line goes.
        left = min(near, end) + (1.0 * th if spot.right else .4 * th)
        c = left + w0 + .6 * th
        metric = self.units not in ("in", "ft")
        beside = .45 * th if metric and welded != "both" else 0.0             # from the line to the dashed one, below it
        if beside:
            made.append(self.msp.add_line((near + way * .2 * th, y - beside), (end, y - beside), dxfattribs={**line, "linetype": "HIDDEN", "ltscale": .5}))
        for side in (-1, 1) if welded == "both" else (1 if (welded == "arrow") == metric else -1,):
            level = y - (beside if side < 0 else 0.0)
            for shape in _WELD_SHAPES[s.get("type", "fillet")]:
                made.append(self.msp.add_lwpolyline([(c + px * th, level + side * py * th) for px, py in shape], dxfattribs=line))
            if before:
                made.append(self._sheet_text(before, (left, level + side * th * .75), th, "middle_left", text))
            if after:
                made.append(self._sheet_text(after, (c + .9 * th, level + side * th * .75), th, "middle_left", text))
        if s.get("around"):
            made.append(self.msp.add_circle(spot.elbow, th * .45, dxfattribs=line))
        if s.get("site"):
            x = spot.elbow[0]
            made += [self.msp.add_line((x, y), (x, y + 2 * th), dxfattribs=line),
                     self.msp.add_solid([(x, y + 2 * th), (x, y + 1.1 * th), (x + way * th * 1.1, y + 1.55 * th)], dxfattribs=line)]
        return made

    def _in_material(self, p) -> bool:
        """Whether a point lies in the part and not beside it or in a hole, as far as its outlines
        tell: closed ones, and those made of open lines that shut it in on every side."""
        from ezdxf.path import make_path

        if self.solids is None:
            self.solids, rest = [], []
            for i, op in self.ops.items():
                for e in self.made.get(i, []) if op["op"] in _SHAPES else ():
                    if e.dxftype() == "CIRCLE" or e.dxftype() in ("LWPOLYLINE", "ELLIPSE") and e.closed:
                        path = make_path(e)
                        self.solids.append([(v.x, v.y) for v in path.flattening(max(self.text_height, 1e-9) / 10)])
                    elif e.dxftype() != "HATCH" and not re.search(r"HIDDEN|CENT|AXIS|THREAD|PHANTOM|THIN", e.dxf.layer.upper()):
                        rest.append(e)
            self.open_lines = _Obstacles(rest)
        inside = sum(1 for loop in self.solids if _inside(p, [loop], 0.0))
        if len(self.open_lines.lines):
            view = self._view_of([p], self.view_boxes)
            away = max(view[2] - view[0], view[3] - view[1])
            if view[0] < p[0] < view[2] and view[1] < p[1] < view[3]:
                inside += all(self.open_lines.crossing(p, (p[0] + x * away, p[1] + y * away)) for x, y in _TOWARD.values())
        return inside % 2 == 1

    def _sign(self, parts: list[tuple], c, size: float, look: dict) -> list:
        made = []
        for kind, *v in parts:
            if kind == "c":
                made.append(self.msp.add_circle((c[0] + v[0] * size, c[1] + v[1] * size), v[2] * size, dxfattribs=look))
            elif kind == "a":
                made.append(self.msp.add_arc((c[0] + v[0] * size, c[1] + v[1] * size), v[2] * size, v[3], v[4], dxfattribs=look))
            else:
                points = [(c[0] + x * size, c[1] + y * size) for x, y in zip(v[::2], v[1::2])]
                made.append(self.msp.add_solid(points, dxfattribs=look) if kind == "f" else self.msp.add_lwpolyline(points, dxfattribs=look))
        return made

    def _box(self, box, look: dict):
        x0, y0, x1, y1 = box
        return self.msp.add_lwpolyline([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], close=True, dxfattribs=look)

    def _turned_text(self, text: str, at, height: float, align: str, angle: float):
        e = self._sheet_text(text, at, height, align, {"layer": self._layer("TEXT"), "rotation": angle})
        return e

    # ── in the title block ────────────────────────────────────────────────────

    def projection_of(self, s: dict) -> str | None:
        """The convention by which the views are laid out, "first" or "third" angle; None where the
        title block doesn't say. Left out, it is as the views stand, if their titles show that, and
        else what is usual with the units."""
        given = s.get("projection")
        if given not in (None, "first", "third", "none"):
            raise RecipeError("\"projection\" must be \"first\" (the view from above stands below the front view), \"third\" (above it) "
                              "or \"none\"")
        if given == "none" or self.architectural or self.words_only:
            return None
        self.projection = given or self._as_laid_out() or ("third" if self.units in ("in", "ft") else "first")
        return self.projection

    def check_projection(self) -> None:
        """Warn where the symbol in the title block and the places of the views say different things."""
        laid = self._as_laid_out()
        if laid and self.projection and laid != self.projection:
            self.warnings.append(f"The title block says {self.projection}-angle projection, but the views are laid out in {laid} angle: "
                                 f"set \"projection\": \"{laid}\" on the sheet, or move the views.")

    def _as_laid_out(self) -> str | None:
        if self.laid_out:
            return self.laid_out
        return laid_out([(s["text"], self._view_under(s)) for _, op, s in self.late if op == "view_title" and self.view_boxes])

    def finish_width(self, value: str) -> float:
        """The room a surface finish takes in a title block, in paper millimetres."""
        return 2.1 * (3.1 + self._text_width(_finish_words(value), .9))

    def title_symbol(self, cell, box, P, f: float) -> list:
        """The symbol in a box of the title block, ``box`` being the room there in paper millimetres."""
        x0, y0, x1, y1 = box
        if cell.symbol == "SURFACE FINISH":
            words = _finish_words(cell.lines[0])
            th = min((y1 - y0) / 3.0, (x1 - x0) / (3.1 + self._text_width(words, .9)))
            return self._finish_mark(words, P(x0 + .85 * th, y0), 0, th * f)
        r = (y1 - y0) / 2 - .5
        line = {"layer": self._layer("TITLE"), "lineweight": 25}
        axis = {"layer": self._layer("TITLE"), "lineweight": 13}
        y, long = (y0 + y1) / 2, 2 * r
        first = cell.lines[0] == "first"
        cone, rings = (x0 + .4, x0 + long + r + 1.9) if first else (x0 + 2 * r + 1.9, x0 + r + .4)
        # The view from the small end: in first angle it stands beyond the far end, in third beside it.
        made = [self.msp.add_lwpolyline([P(cone, y - r / 2), P(cone + long, y - r), P(cone + long, y + r), P(cone, y + r / 2)], close=True, dxfattribs=line)]
        made += [self.msp.add_circle(P(rings, y), k * r * f, dxfattribs=line) for k in (.5, 1)]
        made += [self.msp.add_line(P(cone - .5, y), P(cone + long + .5, y), dxfattribs=axis),
                 self.msp.add_line(P(rings - r - .5, y), P(rings + r + .5, y), dxfattribs=axis),
                 self.msp.add_line(P(rings, y - r - .5), P(rings, y + r + .5), dxfattribs=axis)]
        return made


_VIEWS = {"front": r"FRONT( VIEW| ELEVATION)?", "top": r"(TOP|PLAN)( VIEW)?|VIEW FROM ABOVE", "bottom": r"(BOTTOM|UNDERSIDE)( VIEW)?|VIEW FROM BELOW",
          "left": r"LEFT( SIDE| HAND)?( VIEW)?|LEFT-HAND (SIDE|END)( VIEW)?", "right": r"RIGHT( SIDE| HAND)?( VIEW)?|RIGHT-HAND (SIDE|END)( VIEW)?"}
# Half of each, for the side it is drawn on, in text heights from the reference line.
_WELD_SHAPES = {"fillet": [[(-.5, 0), (-.5, 1.1), (.6, 0)]], "v": [[(-.6, 1.1), (0, 0), (.6, 1.1)]],
                "bevel": [[(-.4, 1.1), (-.4, 0), (.6, 1.1)]], "square": [[(-.25, 0), (-.25, 1.1)], [(.25, 0), (.25, 1.1)]],
                "plug": [[(-.6, 0), (-.6, .9), (.6, .9), (.6, 0)]]}


def laid_out(views: list[tuple]) -> str | None:
    """Whether views, each a title and a box, stand as in "first" or in "third" angle projection;
    None where their titles and places don't tell."""
    known = {name: box for title, box in views for name, words in _VIEWS.items()
             if re.fullmatch(words, " ".join(str(title).upper().split()))}
    front = known.get("front")
    for name, axis, sign in (("top", 1, 1), ("bottom", 1, -1), ("right", 0, 1), ("left", 0, -1)):
        if front is None or name not in known:
            continue
        v = known[name]
        off = (v[axis] + v[axis + 2] - front[axis] - front[axis + 2]) / 2
        if abs(off) > abs(v[1 - axis] + v[3 - axis] - front[1 - axis] - front[3 - axis]) / 2:
            return "third" if off * sign > 0 else "first"
    return None


def _weld_sides(s: dict) -> tuple[str, str | None]:
    """Which side of the joint is welded, "arrow", "other" or "both", and on which side of the part
    the symbol is to stand, if the recipe says: its "side" can give either, or the two together."""
    given = s.get("side", [])
    words = [str(w).lower() for w in (given if isinstance(given, list) else str(given).replace(",", " ").split())]
    welded, placed = [w for w in words if w in ("arrow", "other", "both")], [SIDES[w] for w in words if w in SIDES]
    if len(welded) > 1 or len(placed) > 1 or len(welded) + len(placed) < len(words):
        raise RecipeError("a weld's \"side\" is \"arrow\" (where the arrow points), \"other\" or \"both\"; or where the symbol stands, "
                          "\"left\", \"right\", \"top\" or \"bottom\"; or one of each: [\"both\", \"left\"]")
    return (welded or ["arrow"])[0], (placed or [None])[0]


def _finish_words(value) -> str:
    """"Ra 1.6" for 1.6; text as it is."""
    from .draw import _clean

    if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
        return f"Ra {value:g}"
    words = " ".join(_clean(value).split()) if isinstance(value, str) else ""
    if not 0 < len(words) <= 24:
        raise RecipeError("a surface finish needs a \"value\": a roughness in micrometres (1.6 prints Ra 1.6) or a short text, \"Rz 10\"")
    return f"Ra {words}" if re.fullmatch(r"\d*\.?\d+", words) else words


def _positive_number(s: dict, key: str) -> None:
    from .draw import _positive

    _positive(s, key)


def _placed(at, turned: float, size: float):
    """Points given in multiples of a size, turned and moved to where they go."""
    a = math.radians(turned)

    def Q(x: float, y: float) -> tuple[float, float]:
        return at[0] + (x * math.cos(a) - y * math.sin(a)) * size, at[1] + (x * math.sin(a) + y * math.cos(a)) * size

    return Q
