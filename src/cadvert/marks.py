"""The marks that tie a set of drawings together, and those that measure a building.

A section line, an elevation or a detail names the sheet it is drawn on, in a bubble; grid lines
end in a letter or a number; a level gives its height beside an elevation or a section. All are
the same size on paper at any scale, and find their place outside the dimensions by themselves.
``Marks`` is mixed into the recipe drawer, like ``drafting.Drafting``.
"""

from __future__ import annotations

import math

from .build import RecipeError, _number
from .drafting import CROSSED, SIDES, feet_and_inches

BUBBLE = 1.65              # a bubble's radius, in text heights
_WAYS = {"top": (0, 1), "bottom": (0, -1), "left": (-1, 0), "right": (1, 0)}
_FACING = {"top": "bottom", "bottom": "top", "left": "right", "right": "left"}
# The order they are placed in, each clear of those before it.
MARKS = ("grid_line", "section_line", "elevation_mark", "level_mark")


class Marks:
    """Mixed into draw._Drawing."""

    # ── what the steps say ────────────────────────────────────────────────────

    def _op_grid_line(self, s: dict) -> list:
        from .draw import _dist, _text, _xy

        if _dist(_xy(s, "from"), _xy(s, "to")) < 1e-6:
            raise RecipeError("\"from\" and \"to\" are the same point")
        _short(_text(s, "label"), "label", 4)
        if s.get("bubble", "to") not in ("from", "to", "both"):
            raise RecipeError("\"bubble\" must be \"from\", \"to\" or \"both\": the end(s) the label stands at")
        self.architectural = True
        self.late.append((self.step, "grid_line", s))
        return []

    def _op_elevation_mark(self, s: dict) -> list:
        from .draw import _xy

        self._refers_to(s)
        if SIDES.get(str(s.get("looking")).lower()) is None:
            raise RecipeError("\"looking\" must be \"up\", \"down\", \"left\" or \"right\": the way you look at the "
                              "building from the mark")
        if "at" in s:
            _xy(s, "at")
        self.architectural = True
        self.late.append((self.step, "elevation_mark", s))
        return []

    def _op_level_mark(self, s: dict) -> list:
        from .draw import _text, _xy

        _xy(s, "at")
        if "text" in s:
            _text(s, "text")
        if SIDES.get(str(s.get("side", "right")).lower()) not in ("left", "right"):
            raise RecipeError("\"side\" must be \"left\" or \"right\" of the view")
        if not isinstance(s.get("value", 0), (int, float, str)) or isinstance(s.get("value"), bool):
            raise RecipeError("\"value\" must be the height as a number, or the text to print for it")
        self.architectural = True
        self.late.append((self.step, "level_mark", s))
        return []

    def _op_detail_mark(self, s: dict) -> list:
        """What the detail shows, ringed. Its bubble is placed with the callouts."""
        from .draw import _radius, _size, _xy

        c = _xy(s, "center")
        self._refers_to(s)
        attribs = {"layer": self._layer("SECTION"), "linetype": "DASHED", "lineweight": 35}
        if "size" in s:
            if {"diameter", "radius"} & set(s):
                raise RecipeError("give \"size\" (a box) or \"diameter\" (a ring), not both")
            w, h = _size(s)
            r, b = min(w, h) * 0.15, math.tan(math.pi / 8)
            x0, y0, x1, y1 = c[0] - w / 2, c[1] - h / 2, c[0] + w / 2, c[1] + h / 2
            ring = [(x0 + r, y0, 0), (x1 - r, y0, b), (x1, y0 + r, 0), (x1, y1 - r, b),
                    (x1 - r, y1, 0), (x0 + r, y1, b), (x0, y1 - r, 0), (x0, y0 + r, b)]
            made = [self.msp.add_lwpolyline(ring, format="xyb", close=True, dxfattribs=attribs)]

            def radius(ux: float, uy: float) -> float:          # out to the box in a direction
                return min(w / 2 / max(abs(ux), 1e-9), h / 2 / max(abs(uy), 1e-9))
        else:
            radius = _radius(s)
            made = [self.msp.add_circle(c, radius, dxfattribs=attribs)]
        self.details.append((self.step, c, radius, s))
        return made

    def _refers_to(self, s: dict) -> None:
        """Check the label and the sheet number of a mark."""
        from .draw import _text

        if "label" in s:
            _short(_text(s, "label"), "label", 4)
        if "sheet" in s:
            _short(_text(s, "sheet"), "sheet", 10)

    # ── drawing them, once the dimensions are there ───────────────────────────

    def place_marks(self, th: float, f: float) -> None:
        """Draw the marks that stand outside the dimensions, level with one another."""
        from .draw import _union

        self.standing = {}                 # view → its box with all its dimensions
        for view in self.view_boxes:
            mine = [box for at, box in self.beside if self._view_of([at], self.view_boxes) == view]
            air = (7 if self.tagged else 0) * f
            ground = [b for b in self.ground if self._view_of([((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)], self.view_boxes) == view]
            self.standing[view] = _union([(view[0] - air, view[1] - air * .6, view[2] + air, view[3] + air * .6), *mine, *ground])
        for op in MARKS[:-1]:
            self._late([job for job in self.late if job[1] == op and (op != "section_line" or "sheet" in job[2])], th, f)
        self._levels([(i, s) for i, op, s in self.late if op == "level_mark"], th, f)

    def _bubble(self, at, th: float, label: str, sheet: str = "", pointing=None) -> list:
        """A ring with a label, over the number of the sheet it refers to if there is one, and a
        black point on the side that is looked at."""
        r = BUBBLE * th
        line, text = {"layer": self._layer("SYMBOLS")}, {"layer": self._layer("TEXT")}
        made = [self.msp.add_circle(at, r, dxfattribs=line)]
        if pointing is not None:
            a, d = math.atan2(pointing[1], pointing[0]), math.pi / 4
            apex = (at[0] + r * math.sqrt(2) * math.cos(a), at[1] + r * math.sqrt(2) * math.sin(a))
            one, two = ((at[0] + r * math.cos(a + t), at[1] + r * math.sin(a + t)) for t in (d, -d))
            point = self.msp.add_hatch(color=256, dxfattribs=line)
            # Back from the second corner to the first along the ring.
            point.paths.add_polyline_path([(*one, 0), (*apex, 0), (*two, math.tan(d / 2))], is_closed=True)
            made.append(point)
        if sheet:
            made.append(self.msp.add_line((at[0] - r, at[1]), (at[0] + r, at[1]), dxfattribs=line))
            made.append(self._fitted(label, (at[0], at[1] + r * .45), r * 1.1, th * .95, text))
            made.append(self._fitted(sheet, (at[0], at[1] - r * .42), r * 1.45, th * .68, text))
        else:
            made.append(self._fitted(label, at, r * 1.35, th * 1.1, text))
        return made

    def _fitted(self, text: str, at, width: float, height: float, attribs: dict):
        wide = self._text_width(text, height)
        return self._sheet_text(text, at, height * min(1.0, width / wide), "middle_center", attribs)

    def _stand(self, start, way, half: float) -> tuple[float, float]:
        """The first spot from ``start`` along ``way`` where a mark this big is clear of the others."""
        at = start
        for _ in range(12):
            box = (at[0] - half, at[1] - half, at[0] + half, at[1] + half)
            hit = [b for b in self.marked if box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3]]
            if not hit:
                break
            at = (at[0] + way[0] * half * 0.5, at[1] + way[1] * half * 0.5)
        box = (at[0] - half, at[1] - half, at[0] + half, at[1] + half)
        self.marked.append(box)
        self.beside.append((start, box))
        return at

    def _beyond(self, end, u, half: float, f: float, near: float = .06) -> tuple[float, float]:
        """Where the bubble of a line that ends at ``end``, running out along ``u``, stands: past
        the view's dimensions, or at the line's own end if that lies well inside the view (the end of a
        line drawn to the middle of an outer wall does not). ``near`` is how much of the view is its edge."""
        view = self._view_of([end], self.view_boxes)
        full = self.standing.get(view, view)
        k = 0 if abs(u[0]) > abs(u[1]) else 1
        near = max(8 * f, (view[k + 2] - view[k]) * near)
        past = end[k] >= view[k + 2] - near if u[k] > 0 else end[k] <= view[k] + near
        go = half
        if past:
            edge = full[k + 2] if u[k] > 0 else full[k]
            go = max((edge - end[k]) / u[k] + 2 * f, 0.0) + half
        return self._stand((end[0] + u[0] * go, end[1] + u[1] * go), u, half)

    def _late_grid_line(self, s: dict, th: float, f: float) -> list:
        from .draw import _text, _xy

        a, b = _xy(s, "from"), _xy(s, "to")
        length, r = math.dist(a, b), BUBBLE * th
        u = ((b[0] - a[0]) / length, (b[1] - a[1]) / length)
        ends, made, where = [a, b], [], s.get("bubble", "to")
        for k, (end, way) in enumerate(((a, (-u[0], -u[1])), (b, u))):
            if where in ("both", ("from", "to")[k]):
                at = self._beyond(end, way, r, f)
                made += self._bubble(at, th, _text(s, "label"))
                ends[k] = (at[0] - way[0] * r, at[1] - way[1] * r)
            else:                              # the other end runs a little way past the building
                view, j = self._view_of([end], self.view_boxes), 0 if abs(way[0]) > abs(way[1]) else 1
                edge = view[j + 2] if way[j] > 0 else view[j]
                out = (edge - end[j]) / way[j] + 5 * f
                if 0 < out < max(8 * f, (view[j + 2] - view[j]) * .06) + 5 * f:
                    ends[k] = (end[0] + way[0] * out, end[1] + way[1] * out)
        return [self.msp.add_line(*ends, dxfattribs={"layer": self._layer("GRID")}), *made]

    def section_bubbles(self, s: dict, th: float, f: float) -> list:
        """The ends of a cutting line whose section is on another sheet. The line itself is left
        out between them: it would run through every room."""
        from .draw import _text, _xy

        a, b = _xy(s, "from"), _xy(s, "to")
        length, r = math.dist(a, b), BUBBLE * th
        u = ((b[0] - a[0]) / length, (b[1] - a[1]) / length)
        normal = self._looking(s, u)
        thick = {"layer": self._layer("SECTION"), "lineweight": 50, "linetype": "Continuous"}
        made = []
        for end, way in ((a, (-u[0], -u[1])), (b, u)):
            at = self._beyond(end, way, r * 1.05, f, .16)       # a porch or a door may stand out past the walls
            reach = min(math.dist(at, end) + 5 * f, math.dist(at, (a if end is b else b)) * .5)
            # From the bubble to just inside; a long way, across rows of dimensions, only its two ends.
            runs = [(r, reach)] if reach - r < 20 * f else [(r, r + 6 * f), (reach - 8 * f, reach)]
            made += [self.msp.add_line((at[0] - way[0] * v, at[1] - way[1] * v), (at[0] - way[0] * w, at[1] - way[1] * w),
                                       dxfattribs=thick) for v, w in runs]
            made += self._bubble(at, th, _text({"label": s.get("label", "A")}, "label"), _text(s, "sheet"), normal)
        return made

    def _late_elevation_mark(self, s: dict, th: float, f: float) -> list:
        from .draw import _xy

        looking = SIDES[str(s["looking"]).lower()]
        half = BUBBLE * th * 1.45
        if "at" in s:
            at = _xy(s, "at")
            self.marked.append((at[0] - half, at[1] - half, at[0] + half, at[1] + half))
        else:
            side = _FACING[looking]
            view = self._around(s) or max(self.view_boxes, key=lambda v: (v[2] - v[0]) * (v[3] - v[1]))
            view = self._view_of([((view[0] + view[2]) / 2, (view[1] + view[3]) / 2)], self.view_boxes)
            full, way = self.standing[view], _WAYS[side]
            middle = ((view[0] + view[2]) / 2, (view[1] + view[3]) / 2)
            out = 2 * f + half
            start = {"top": (middle[0], full[3] + out), "bottom": (middle[0], full[1] - out),
                     "left": (full[0] - out, middle[1]), "right": (full[2] + out, middle[1])}[side]
            at = self._stand(start, way, half)
        label = str(s.get("label", ""))
        return self._bubble(at, th, label or "1", str(s.get("sheet", "")), _WAYS[looking])

    def _levels(self, marks: list, th: float, f: float) -> None:
        """Heights beside their views: a line out from each level to a name and a height, moved
        apart where levels are too close for that."""
        from .draw import _union, _xy

        groups: dict[tuple, list] = {}
        for i, s in marks:
            view = self._view_of([_xy(s, "at")], self.view_boxes)
            groups.setdefault((view, SIDES[str(s.get("side", "right")).lower()]), []).append((_xy(s, "at"), i, s))
        for (view, side), found in groups.items():
            found.sort(key=lambda m: m[0][1])
            way = 1 if side == "right" else -1
            full = _union([self.standing.get(view, view), *(b for b in self.marked if view[1] < b[3] and b[1] < view[3])])
            start = (full[2] if way > 0 else full[0]) + way * 3 * f
            size = th * .8
            rows = _apart([at[1] for at, _, _ in found], size * 2.0)
            words = [self._level_words(at, s) for at, _, s in found]
            widest = max(self._text_width(w, size) for w in words)
            moved = any(abs(y - at[1]) > 1e-9 for y, (at, _, _) in zip(rows, found))
            head = start + way * (5 * f if moved else 0)
            for y, text, (at, i, s) in zip(rows, words, found):
                line = {"layer": self._layer("LEVELS")}
                ink, label = {"layer": self._layer("SYMBOLS")}, {"layer": self._layer("TEXT")}
                points = [(at[0] + way * 1.5 * f, at[1]), (start, at[1]), (head, y)]
                end = head + way * (size * 2.0 + widest)
                made = [self.msp.add_line(points[0], points[1], dxfattribs=line)]
                if moved:
                    made.append(self.msp.add_line(points[1], points[2], dxfattribs={**line, "linetype": "Continuous"}))
                made.append(self.msp.add_line((head, y), (end, y), dxfattribs={**line, "linetype": "Continuous"}))
                # A point standing on the line, as levels are marked.
                tip = head + way * size * .75
                made.append(self.msp.add_solid([(tip, y), (tip - size * .55, y + size), (tip + size * .55, y + size)],
                                               dxfattribs=ink))
                x = head + way * size * 1.6
                made.append(self._sheet_text(text, (x, y + size * .3), size, "left" if way > 0 else "right", label))
                box = (min(start, end), y - size * .3, max(start, end), y + size * 1.4)
                self.marked.append(box)
                self.beside.append((at, box))
                self.made[i] = made

    def _level_words(self, at, s: dict) -> str:
        """"+2.700 FIRST FLOOR": metres to the millimetre, or feet and inches."""
        from .draw import _text

        value = s.get("value", at[1])
        if not isinstance(value, str):
            if self.units in ("ft", "in"):
                feet = value if self.units == "ft" else value / 12
                value = f"{'+' if feet > 0 else ''}{feet_and_inches(feet)}"
            else:
                metres = value * self.mm_per_unit / 1000
                value = "±0.000" if abs(metres) < 0.0005 else f"{metres:+.3f}"
        return f"{value}  {_text(s, 'text')}".strip() if "text" in s else value

    def place_details(self, th: float) -> None:
        """A leader from each ringed detail to a bubble where there is room for one."""
        from .draw import _text

        for i, c, radius, s in self.details:
            r = BUBBLE * th
            spot = self.find_room(c, radius, "", th, _number(s, "angle") if "angle" in s else None, size=(2 * r, 2 * r),
                                  inside=0.5, solid=0.0 if self.architectural else 1.0)
            at = spot.middle
            away = math.dist(at, spot.tip)
            u = ((at[0] - spot.tip[0]) / away, (at[1] - spot.tip[1]) / away)
            made = [self.msp.add_line(spot.tip, (at[0] - u[0] * r, at[1] - u[1] * r), dxfattribs={"layer": self._layer("SYMBOLS")})]
            made += self._bubble(at, th, _text({"label": s.get("label", "1")}, "label"), str(s.get("sheet", "")))
            self.made[i] = self.made.get(i, []) + made
            self.obstacles.add(made[:2], CROSSED)
            self.beside.append((c, spot.box))


def _short(text: str, what: str, most: int) -> None:
    if len(text) > most or "\n" in text:
        raise RecipeError(f"\"{what}\" stands in a small bubble: {most} characters at most, not {text[:30]!r}")


def _apart(wanted: list[float], least: float) -> list[float]:
    """Sorted positions moved as little as possible to stand ``least`` apart."""
    groups: list[list] = []                # [middle, how many] of runs that stand shoulder to shoulder
    for v in wanted:
        groups.append([v, 1])
        while len(groups) > 1 and groups[-1][0] - groups[-2][0] < least * (groups[-1][1] + groups[-2][1]) / 2 - 1e-12:
            (b, m), (a, n) = groups.pop(), groups.pop()
            # Each group's middle is the mean of where its members would be; keep it so.
            groups.append([(a * n + b * m) / (n + m), n + m])
    return [middle + (k - (n - 1) / 2) * least for middle, n in groups for k in range(n)]
