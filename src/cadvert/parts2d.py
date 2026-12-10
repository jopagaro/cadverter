"""Bought parts and threads as a drawing shows them: screws, nuts, washers, pins, circlips and
bearings from the end, from the side and cut through, at the sizes ``hardware.py`` has for them, and
tapped holes.

Drawn the way drafters do (ISO 6410, ASME Y14.6): a thread is its outside and, thin, its bottom; from
the end the thin one is three quarters of a circle. What is never cut lengthwise in a section, such
as a screw, is drawn whole there too. In the same way as the solid parts, what goes into a hole has
the underside of its head at the point given, and what sits on a surface stands on it.
"""

from __future__ import annotations

import math
import re

from .build import RecipeError, _number

VIEWS = ("side", "end", "section")
_THIN = {"lineweight": 18}
_TURN = math.tan(math.radians(90) / 4)          # the bulge of a quarter circle


class Parts:
    """Mixed into draw._Drawing."""

    def _op_hardware(self, s: dict) -> list:
        from .draw import _bool, _text, _xy
        from .hardware import STANDARD, _plain_size, _sizes

        kinds = {k: STANDARD[k] - {"threads"} for k in _DRAW if k in STANDARD}
        kind = s.get("standard")
        if kind not in kinds:
            raise RecipeError(f"\"standard\" must be one of {', '.join(sorted(kinds))}")
        if s.get("size") in (None, ""):
            raise RecipeError(f"a {kind.replace('_', ' ')} needs a \"size\"; there is {_sizes(kind)}")
        view = s.get("view", "side")
        if view not in VIEWS:
            raise RecipeError(f"\"view\" must be one of {', '.join(VIEWS)}")
        if "length" in s and "length" not in kinds[kind]:
            raise RecipeError(f"a {kind.replace('_', ' ')} has no \"length\" to give")
        mm = self.mm_per_unit
        spec = {"size": s["size"]}
        if "length" in kinds[kind] and (view != "end" or "length" in s):
            from .draw import _positive

            spec["length"] = _positive(s, "length") * mm
        if kind in ("dowel_pin", "circlip"):
            spec["across"] = _plain_size(s)
        pen = _Pen(self, _xy(s, "at"), 1 / mm, _number(s, "angle", default=0.0 if view == "end" else -90.0) + (0 if view == "end" else 90),
                   self._attribs(s))
        if isinstance(s["size"], str):
            _text(s, "size")
        _DRAW[kind](pen, spec, view)
        if _bool(s, "center_mark", True):
            pen.axis(view)
        return pen.made

    def _op_thread(self, s: dict) -> list:
        """A tapped hole, or with "external" the end or a length of a threaded shaft."""
        from .draw import _bool, _positive, _text, _xy
        from .threads import read_thread, tap_drill

        t, view, mm = read_thread(_text(s, "size")), s.get("view", "end"), self.mm_per_unit
        if view not in VIEWS:
            raise RecipeError(f"\"view\" must be one of {', '.join(VIEWS)}")
        at, outside, through = _xy(s, "at"), _bool(s, "external", False), _bool(s, "through", False)
        inner = t.major - 1.2269 * t.pitch if outside else tap_drill(t)
        depth = _positive(s, "depth") * mm if "depth" in s else None
        drilled = _positive(s, "drill_depth") * mm if "drill_depth" in s else None
        if drilled is not None and (depth is None or drilled < depth):
            raise RecipeError("\"drill_depth\" is how deep the hole is drilled, at least as deep as the thread's \"depth\"")
        look = self._attribs(s)
        if view == "side" and not outside:            # seen through the metal
            look = {**self._attribs({**s, "layer": s.get("layer", "HIDDEN")})}
        pen = _Pen(self, at, 1 / mm, _number(s, "angle", default=0.0 if view == "end" else -90.0) + (0 if view == "end" else 90), look)
        if view == "end":
            pen.thread_end(t.major, inner, outside)
        elif depth is None:
            raise RecipeError("a thread from the side or in section needs its \"depth\"")
        else:
            bottom = depth if through or outside else drilled if drilled is not None else depth + 3 * t.pitch
            r, R = inner / 2, t.major / 2
            if outside:
                c = min(0.6 * t.pitch, depth / 3)
                pen.line((-R, 0), (-R, c - depth), (c - R, -depth), (R - c, -depth), (R, c - depth), (R, 0))
                for side in (-1, 1):
                    pen.line((side * r, 0), (side * r, c - depth), thin=True)
            else:
                tip = 0.0 if through else r / math.tan(math.radians(59))
                for side in (-1, 1):
                    pen.line((side * r, 0), (side * r, -bottom))
                    pen.line((side * R, 0), (side * R, -depth), thin=True)
                if not through:
                    pen.line((-R, -depth), (R, -depth))
                    pen.line((-r, -bottom), (0, -bottom - tip), (r, -bottom))
                    if bottom > depth:
                        pen.line((-r, -bottom), (r, -bottom))
                bottom += tip
            pen.reach(R, 0.0, -bottom)
        if _bool(s, "center_mark", True):
            pen.axis(view)
        callout = s.get("callout", False)
        if callout is not False:
            if view != "end":
                raise RecipeError("\"callout\" goes with the view from the \"end\"; point a \"leader\" at the thread here")
            if callout is True:
                n = self._how_many(s)
                callout = (f"{n}x " if n > 1 else "") + _text(s, "size") + (" THRU" if through else f" DEPTH {depth / mm:g}" if depth else "")
            self.callouts.append((self.step, at, t.major / 2 / mm, _text({"callout": callout}, "callout"), False, None))
        return pen.made

    def _how_many(self, s: dict) -> int:
        from .draw import _pattern_matrices

        return (len(_pattern_matrices(s["pattern"])) if "pattern" in s else 1) * (2 if "mirror" in s else 1)


class _Pen:
    """Draws a part in its own coordinates and millimetres, its axis upright, where it goes."""

    def __init__(self, drawing, at, scale: float, turned: float, look: dict):
        self.drawing, self.at, self.scale, self.turned, self.look = drawing, at, scale, math.radians(turned), look
        self.made: list = []
        self.box = [0.0, 0.0, 0.0]               # how far out it reaches, and from where to where up

    def P(self, x: float, y: float) -> tuple[float, float]:
        c, s = math.cos(self.turned) * self.scale, math.sin(self.turned) * self.scale
        return self.at[0] + x * c - y * s, self.at[1] + x * s + y * c

    def _style(self, thin: bool) -> dict:
        return {**self.look, **(_THIN if thin else {})}

    def reach(self, out: float, *ups: float) -> None:
        self.box = [max(self.box[0], out), min(self.box[1], *ups), max(self.box[2], *ups)] if any(self.box) else [out, min(ups), max(ups)]

    def line(self, *points, closed: bool = False, thin: bool = False) -> list:
        """A line through points (x, y) or (x, y, bulge)."""
        loop = [(*self.P(p[0], p[1]), p[2] if len(p) > 2 else 0.0) for p in points]
        if len(loop) == 2 and not closed and not loop[0][2]:
            self.made.append(self.drawing.msp.add_line(loop[0][:2], loop[1][:2], dxfattribs=self._style(thin)))
        else:
            self.made.append(self.drawing.msp.add_lwpolyline(loop, format="xyb", close=closed, dxfattribs=self._style(thin)))
        self.reach(max(abs(p[0]) for p in points), *(p[1] for p in points))
        return loop

    def rect(self, out: float, low: float, high: float, left: float | None = None, thin: bool = False) -> list:
        left = -out if left is None else left
        return self.line((left, low), (out, low), (out, high), (left, high), closed=True, thin=thin)

    def circle(self, diameter: float, x: float = 0.0, y: float = 0.0, thin: bool = False) -> tuple:
        self.made.append(self.drawing.msp.add_circle(self.P(x, y), diameter / 2 * self.scale, dxfattribs=self._style(thin)))
        self.reach(diameter / 2 + abs(x), y - diameter / 2, y + diameter / 2)
        return "circle", self.P(x, y), diameter / 2 * self.scale

    def arc(self, radius: float, start: float, end: float, thin: bool = False) -> None:
        turned = math.degrees(self.turned)
        self.made.append(self.drawing.msp.add_arc(self.at, radius * self.scale, start + turned, end + turned, dxfattribs=self._style(thin)))

    def hexagon(self, flats: float) -> None:
        e = flats / math.sqrt(3)
        self.line(*[(e * math.cos(math.radians(60 * k)), e * math.sin(math.radians(60 * k))) for k in range(6)], closed=True)

    def hatch(self, *loops, pattern: dict | str) -> None:
        self.made.append(self.drawing._hatch([lp if lp[0] == "circle" else ("poly", lp, True) for lp in loops], pattern))

    def thread_end(self, major: float, inner: float, outside: bool) -> None:
        """A thread from the end: what is there in full, and thin, three quarters of its other diameter."""
        self.circle(major if outside else inner)
        self.arc((inner if outside else major) / 2, 100, 10, thin=True)
        self.reach(major / 2, -major / 2, major / 2)

    def shank(self, t, length: float, threaded: float, top: float = 0.0) -> None:
        """A screw's shank down from ``top``, the last of it threaded."""
        r, inner = t.major / 2, t.major / 2 - 0.6134 * t.pitch
        threaded, c = min(threaded, length), min(0.6 * t.pitch, length / 3)
        end = top - length
        self.line((-r, top), (-r, end + c), (c - r, end), (r - c, end), (r, end + c), (r, top))
        self.line((-r, end + c), (r, end + c))
        if threaded < length:
            self.line((-r, end + threaded), (r, end + threaded))
        for side in (-1, 1):
            self.line((side * inner, end + c), (side * inner, end + threaded), thin=True)

    def axis(self, view: str) -> None:
        """Its centre lines, which get a little longer than it is once the scale is known."""
        out, low, high = self.box
        look = {"layer": self.drawing._layer("CENTER")}
        if view == "end":
            self.made += self.drawing._center_mark(self.at, 2 * out * self.scale, look)
            return
        line = self.drawing.msp.add_line(self.P(0, low), self.P(0, high), dxfattribs=look)
        self.drawing.center_marks.append((line, (high - low) / 2 * self.scale))
        self.made.append(line)


def _hex_side(pen: _Pen, flats: float, low: float, high: float, both: bool) -> None:
    """A hexagon's side with three faces showing, its corners taken off at the top, or at both ends."""
    e, half = flats / math.sqrt(3), flats / 2
    c = min((e - half) * math.tan(math.radians(30)), (high - low) * .45)
    bottom = [(-half, low), (half, low), (e, low + c)] if both else [(-e, low), (e, low)]
    pen.line(*bottom, (e, high - c), (half, high), (-half, high), (-e, high - c), *([(-e, low + c)] if both else []), closed=True)
    for x in (-e / 2, e / 2):
        pen.line((x, low + (c if both else 0)), (x, high - c))
    for (at, up) in ((high, 1), (low, -1))[:2 if both else 1]:
        for a, b in ((-e, -e / 2), (-e / 2, e / 2), (e / 2, e)):
            bulge = -up * 2 * c / (b - a)
            pen.line((a, at - up * c, bulge), (b, at - up * c))


def _screw_head(pen: _Pen, spec: dict, view: str, kind: str) -> None:
    from .hardware import _is_inch, _row
    from .threads import read_thread

    t = read_thread(spec["size"])
    row, d = _row(kind, t.major), t.major
    if view == "end":
        if kind == "hex_bolt":
            pen.hexagon(row[0])
            pen.circle(row[0] * .95)
        else:
            pen.circle(row[1] if kind == "countersunk_screw" else row[0])
            pen.hexagon(row[2])
        return
    length, inch = spec["length"], _is_inch(t)
    if kind == "socket_head_screw":
        r, k, c = row[0] / 2, row[1], 0.06 * d
        pen.line((-r, 0), (r, 0), (r, k - c), (r - c, k), (c - r, k), (-r, k - c), closed=True)
        pen.shank(t, length, 2 * d + (12.7 if inch else 12))
    elif kind == "button_head_screw":
        r, k, top = row[0] / 2, row[1], 0.6 * row[2]
        rim = 0.08 * k
        centre = (top ** 2 + k ** 2 - r ** 2 - rim ** 2) / (2 * (k - rim))
        bulge = math.tan((math.atan2(k - centre, top) - math.atan2(rim - centre, r)) / 4)
        pen.line((-r, 0), (r, 0), (r, rim, bulge), (top, k), (-top, k, bulge), (-r, rim), closed=True)
        pen.shank(t, length, length)
    elif kind == "countersunk_screw":
        sharp, dk = row[:2]
        slope = 1 / math.tan(math.radians(41 if inch else 45))
        rim, k = (sharp - dk) / 2 * slope, (sharp - d) / 2 * slope
        if length <= k:
            raise RecipeError(f"a countersunk screw's length is measured over its head, which is {k / pen.drawing.mm_per_unit:.3g} deep")
        pen.line((-dk / 2, 0), (dk / 2, 0), (dk / 2, -rim), (d / 2, -k), (-d / 2, -k), (-dk / 2, -rim), closed=True)
        pen.shank(t, length - k, length, -k)
    else:
        _hex_side(pen, row[0], 0, row[1], False)
        pen.shank(t, length, 2 * d + ((6.35 if length <= 152.4 else 12.7) if inch else 6 if length <= 125 else 12 if length <= 200 else 25))


def _rod(pen: _Pen, spec: dict, view: str, kind: str = "threaded_rod") -> None:
    from .hardware import _row
    from .threads import read_thread

    t = read_thread(spec["size"])
    if view == "end":
        pen.thread_end(t.major, t.major - 1.2269 * t.pitch, True)
        if kind == "set_screw":
            pen.hexagon(_row(kind, t.major)[0])
        return
    pen.shank(t, spec["length"], spec["length"])
    pen.line((-t.major / 2, 0), (t.major / 2, 0))


def _nut(pen: _Pen, spec: dict, view: str, kind: str) -> None:
    from .hardware import _row
    from .threads import read_thread, tap_drill

    t = read_thread(spec["size"])
    flats, m, *ring = _row(kind, t.major)
    if view == "end":
        pen.hexagon(flats)
        pen.circle(flats * (.92 if ring else .95))
        pen.thread_end(t.major, tap_drill(t), False)
        return
    _hex_side(pen, flats, 0, m, not ring)
    if ring:
        r, c = .46 * flats, .25 * (ring[0] - m)
        pen.line((-r, m), (-r, ring[0] - c, -_TURN), (c - r, ring[0]), (r - c, ring[0], -_TURN), (r, ring[0] - c), (r, m))


def _washer(pen: _Pen, spec: dict, view: str, kind: str) -> None:
    from .hardware import _row
    from .threads import read_thread

    hole, outside, thick = _row(kind, read_thread(spec["size"]).major)
    if view == "end":
        pen.circle(outside)
        pen.circle(hole)
        if kind == "spring_washer":
            pen.line((hole / 2 * .99, thick * .3), (outside / 2 * .99, thick * .3))
        return
    pen.rect(outside / 2, 0, thick)
    if kind == "spring_washer":
        for x in (-thick * .3, thick * .3):
            pen.line((x - thick * .3, 0), (x + thick * .3, thick))


def _insert(pen: _Pen, spec: dict, view: str) -> None:
    from .hardware import _row
    from .threads import read_thread, tap_drill

    t = read_thread(spec["size"])
    length, outside = _row("heat_set_insert", t.major)
    if view == "end":
        pen.circle(outside)
        pen.thread_end(t.major, tap_drill(t), False)
        return
    pen.rect(outside / 2, -length, 0)
    for k in (.42, .58, .85):
        pen.line((-outside / 2, -k * length), (outside / 2, -k * length))


def _dowel(pen: _Pen, spec: dict, view: str) -> None:
    from .hardware import _row

    d = spec["across"]
    c, = _row("dowel_pin", d)
    if view == "end":
        pen.circle(d)
        return
    length = spec["length"]
    c = min(c, length / 3)
    r, tip = d / 2, d / 2 - c * math.tan(math.radians(15))
    pen.line((-tip, 0), (tip, 0), (r, -c), (r, c - length), (tip, -length), (-tip, -length), (-r, c - length), (-r, -c), closed=True)
    for y in (-c, c - length):
        pen.line((-r, y), (r, y))


def _circlip(pen: _Pen, spec: dict, view: str) -> None:
    from .hardware import _row

    thick, groove, wide, lug, eye = _row("circlip", spec["across"])
    r, R = groove / 2, groove / 2 + wide
    if view == "side":
        pen.rect(R, 0, thick)
        return
    if view == "section":
        for side in (-1, 1):
            pen.hatch(pen.rect(side * R, 0, thick, left=side * r), pattern="SOLID")
        return
    # The ring from one side of its gap round to the other, with a lug at each end.
    half, apart, far = .2 * eye, 1.1 * eye, r + lug
    a, b = math.atan2(half, r), math.asin(min((half + 1.8 * eye) / R, 1.0))
    inner, outer = math.tan((2 * math.pi - 2 * a) / 4), math.tan((2 * math.pi - 2 * b) / 4)
    up = half + 1.8 * eye
    pen.line((r * math.cos(a), r * math.sin(a), inner), (r * math.cos(a), -r * math.sin(a)), (far, -half), (far, -up), (R * math.cos(b), -up, -outer),
             (R * math.cos(b), up), (far, up), (far, half), closed=True)
    for side in (-1, 1):
        pen.circle(eye, far - .8 * eye, side * apart)


def _bearing(pen: _Pen, spec: dict, view: str) -> None:
    from .hardware import _BEARING, _SHIELDED_WIDTH, _sizes

    key = re.sub(r"\s", "", str(spec["size"]).lower())
    plain = re.sub(r"-?(2rs1?|rs|2z|zz|z|dd|uu)$", "", key)
    if plain not in _BEARING:
        raise RecipeError(f"unknown bearing {spec['size']!r}; there is {_sizes('ball_bearing')}")
    bore, outside, width = _BEARING[plain]
    closed = plain != key                        # shields hide the balls
    width = _SHIELDED_WIDTH.get(plain, width) if closed else width
    ring, ball, middle = (outside - bore) / 2 * .29, min((outside - bore) / 2 * .58, width * .8), (bore + outside) / 4
    r, R, half = bore / 2, outside / 2, width / 2
    if view == "end":
        for d in (outside, outside - 2 * ring, bore + 2 * ring, bore):
            pen.circle(d)
        count = 0 if closed else max(6, int(math.pi * 2 * middle / (ball * 1.35)))
        lane = outside / 2 - ring - (bore / 2 + ring)
        for k in range(count):                   # what shows of them between the rings
            a, show = 2 * math.pi * k / count, math.asin(min(lane / ball, 1.0))
            for way in (0, math.pi):
                x, y = middle * math.cos(a), middle * math.sin(a)
                turn = a + way + math.pi / 2
                p, q = ((x + ball / 2 * math.cos(turn + d), y + ball / 2 * math.sin(turn + d)) for d in (-show, show))
                pen.line((*p, math.tan(show / 2)), q)
        return
    if view == "side":
        pen.rect(R, -half, half)
        return
    deep = middle - r - ring                     # from the middle of a ball to either ring, whose groove it lies in
    h = math.sqrt(max(ball ** 2 / 4 - deep ** 2, 0.0))
    groove = math.tan(math.asin(min(2 * h / ball, 1.0)) / 2)
    for side in (-1, 1):
        for a, b, way in ((r, r + ring, -1), (R, R - ring, 1)):
            a, b = side * a, side * b
            pen.hatch(pen.line((a, -half), (b, -half), (b, -h, way * side * groove), (b, h), (b, half), (a, half), closed=True),
                      pattern={"pattern": "ANSI31", "scale": .4})
        pen.circle(ball, side * middle, 0)
        if closed:
            for y in (-half * .92, half * .92):
                pen.line((side * (r + ring), y), (side * (R - ring), y))
    for y in (-half, half):                      # the edges of the bore behind
        pen.line((-r, y), (r, y))
        pen.line((-R + ring, y), (-r - ring, y))
        pen.line((r + ring, y), (R - ring, y))


_DRAW = {
    **{kind: lambda pen, spec, view, kind=kind: _screw_head(pen, spec, view, kind)
       for kind in ("socket_head_screw", "button_head_screw", "countersunk_screw", "hex_bolt")},
    **{kind: lambda pen, spec, view, kind=kind: _rod(pen, spec, view, kind) for kind in ("set_screw", "threaded_rod")},
    **{kind: lambda pen, spec, view, kind=kind: _nut(pen, spec, view, kind) for kind in ("hex_nut", "lock_nut")},
    **{kind: lambda pen, spec, view, kind=kind: _washer(pen, spec, view, kind) for kind in ("washer", "spring_washer")},
    "heat_set_insert": _insert, "dowel_pin": _dowel, "circlip": _circlip, "ball_bearing": _bearing,
}
