"""What makes a drawing look drafted: the conventions ``draw.py`` draws with.

``layer_look`` gives a layer its usual pen, colour and line type from its name. ``Drafting`` is
the part of the recipe drawer that works out what a drafter would: where dimensions and hole
callouts go, how walls meet and what stands in their openings, plan symbols at their real size,
and the sheet's frame, title block, notes and tables. Sizes named *_MM are on paper.
"""

from __future__ import annotations

import datetime
import math
import re
from typing import Any, NamedTuple

from .build import RecipeError, _number

MARGIN_MM = 10.0           # between the paper's edge and the frame
TITLE_W_MM, TITLE_H_MM = 180.0, 36.0
SECTION_MM = 10.0          # the arrow and letter at the end of a section line
FIRST_ROW_MM, ROW_MM = 11.0, 8.5          # dimension rows: from the shape, and between rows

# ── layers ────────────────────────────────────────────────────────────────────
# What a layer's name says it holds → how that is usually drawn. The first match wins.
_LOOKS: list[tuple[str, dict]] = [
    (r"DIM", {"color": 7, "lineweight": 0.18}),
    (r"HATCH|FILL|POCHE|SECTION.?LINES", {"color": 8, "lineweight": 0.13}),
    (r"TEXT|NOTE|LABEL|ANNO|TAG", {"color": 7, "lineweight": 0.25}),
    (r"CENT(ER|RE)|AXIS|AXES|PCD", {"color": 1, "linetype": "center", "lineweight": 0.18}),
    (r"HIDDEN", {"color": 7, "linetype": "hidden", "lineweight": 0.25}),
    (r"THREAD", {"color": 7, "lineweight": 0.18}),
    (r"CUTTING|SECTION", {"color": 7, "linetype": "center", "lineweight": 0.35}),
    (r"BORDER|FRAME", {"color": 7, "lineweight": 0.7}),
    (r"TITLE", {"color": 7, "lineweight": 0.25}),
    (r"WALL", {"color": 7, "lineweight": 0.5}),
    (r"DOOR", {"color": 7, "lineweight": 0.25}),
    (r"WINDOW|GLAZ", {"color": 7, "lineweight": 0.25}),
    (r"FURN|FIXT|SANIT|PLUMB|KITCHEN|APPLIANCE|EQUIP", {"color": 8, "lineweight": 0.18}),
    (r"STAIR", {"color": 7, "lineweight": 0.25}),
    (r"SETBACK|EASEMENT", {"color": 8, "linetype": "dashed", "lineweight": 0.18}),
    (r"BOUNDARY|PROPERTY|PLOT|LOT", {"color": 7, "linetype": "phantom", "lineweight": 0.6}),
    (r"BUILDING|HOUSE|GARAGE|ROOF", {"color": 7, "lineweight": 0.6}),
    (r"ROAD|STREET|KERB|CURB", {"color": 7, "lineweight": 0.3}),
    (r"DRIVE|PAV|PATH|PATIO|DECK|WALK", {"color": 8, "lineweight": 0.18}),
    (r"TREE|LANDSC|PLANT|GARDEN|GRASS|HEDGE", {"color": 94, "lineweight": 0.18}),
    (r"WATER|POOL", {"color": 5, "lineweight": 0.18}),
    (r"OUTLINE|VISIBLE|PART|BODY|PROFILE|GEOMETRY|OBJECT|HOLE|CUT", {"color": 7, "lineweight": 0.5}),
]


def layer_look(name: str) -> dict:
    """The usual colour, line type and pen of a layer with this name."""
    upper = name.upper()
    for words, look in _LOOKS:
        if re.search(words, upper):
            return look
    return {"lineweight": 0.35}


# ── plan symbols, full size in millimetres ────────────────────────────────────
# name → (width, depth, layer, parts). A symbol stands with the middle of its back edge on "at"
# and its front towards -Y, so at angle 0 it stands against a wall above it. Parts are fractions
# of the width (-0.5…0.5) and depth (0 back … 1 front):
#   ("r", x0, d0, x1, d1[, corner radius mm]), ("l", x0, d0, x1, d1), ("c", x, d, radius mm),
#   ("e", x, d, width fraction, depth fraction)
_CHAIR = [("r", -.5, 0, .5, 1, 40), ("r", -.5, 0, .5, .14, 20)]
SYMBOLS: dict[str, tuple[float, float, str, list]] = {
    "bed_single": (900, 2000, "FURNITURE", [("r", -.5, 0, .5, 1, 30), ("r", -.36, .04, .36, .2, 60),
                                            ("l", -.5, .34, .5, .34), ("l", -.5, .34, .5, .26)]),
    "bed_double": (1500, 2000, "FURNITURE", [("r", -.5, 0, .5, 1, 30), ("r", -.45, .04, -.04, .2, 60),
                                             ("r", .04, .04, .45, .2, 60), ("l", -.5, .34, .5, .34),
                                             ("l", -.5, .34, .5, .26)]),
    "nightstand": (450, 400, "FURNITURE", [("r", -.5, 0, .5, 1), ("c", 0, .5, 110)]),
    "wardrobe": (1500, 600, "FURNITURE", [("r", -.5, 0, .5, 1), ("l", -.48, .5, .48, .5)]
                 + [("l", x / 100, .18, x / 100 + .012, .82) for x in range(-42, 46, 8)]),
    "chest": (900, 450, "FURNITURE", [("r", -.5, 0, .5, 1), ("l", -.5, .88, .5, .88)]),
    "desk": (1400, 650, "FURNITURE", [("r", -.5, 0, .5, 1), ("r", -.16, 1.1, .16, 1.75, 60),
                                      ("r", -.16, 1.65, .16, 1.75, 30)]),
    "chair": (450, 450, "FURNITURE", _CHAIR),
    "sofa": (2000, 900, "FURNITURE", [("r", -.5, 0, .5, 1, 60), ("r", -.41, .26, 0, 1, 40),
                                      ("r", 0, .26, .41, 1, 40), ("l", -.41, .26, .41, .26)]),
    "armchair": (850, 850, "FURNITURE", [("r", -.5, 0, .5, 1, 60), ("r", -.3, .28, .3, 1, 40)]),
    "coffee_table": (1100, 600, "FURNITURE", [("r", -.5, 0, .5, 1, 40)]),
    "tv_unit": (1600, 400, "FURNITURE", [("r", -.5, 0, .5, 1), ("r", -.36, .4, .36, .56)]),
    "bookshelf": (900, 300, "FURNITURE", [("r", -.5, 0, .5, 1), ("l", -.5, 0, .5, 1), ("l", -.5, 1, .5, 0)]),
    "dining_table_4": (1200, 800, "FURNITURE", [("r", -.5, 0, .5, 1, 30)]
                       + [("r", x - .16, d, x + .16, d + .4, 40) for x in (-.25, .25) for d in (-.46, 1.06)]),
    "dining_table_6": (1800, 900, "FURNITURE", [("r", -.5, 0, .5, 1, 30)]
                       + [("r", x - .12, d, x + .12, d + .42, 40) for x in (-.32, 0, .32) for d in (-.48, 1.06)]),
    "kitchen_sink": (800, 500, "FIXTURES", [("r", -.5, 0, .5, 1, 30), ("r", -.45, .2, 0, .9, 40), ("c", -.22, .55, 30),
                                            ("c", 0, .1, 25)] + [("l", x / 100, .25, x / 100, .88) for x in (10, 18, 26, 34, 42)]),
    "hob": (600, 520, "FIXTURES", [("r", -.5, 0, .5, 1, 20), ("c", -.23, .28, 80), ("c", .23, .28, 100),
                                   ("c", -.23, .72, 100), ("c", .23, .72, 80)]),
    "fridge": (600, 650, "FIXTURES", [("r", -.5, 0, .5, 1), ("l", -.5, .9, .5, .9), ("l", -.5, 0, .5, .9)]),
    "washing_machine": (600, 600, "FIXTURES", [("r", -.5, 0, .5, 1), ("c", 0, .52, 210), ("l", -.5, .12, .5, .12)]),
    "toilet": (380, 680, "FIXTURES", [("r", -.5, 0, .5, .28, 30), ("e", 0, .64, .94, .72), ("e", 0, .66, .62, .5)]),
    "basin": (550, 450, "FIXTURES", [("r", -.5, 0, .5, 1, 60), ("e", 0, .56, .76, .64), ("c", 0, .56, 20), ("c", 0, .12, 20)]),
    "bathtub": (1700, 750, "FIXTURES", [("r", -.5, 0, .5, 1, 20), ("r", -.46, .1, .46, .9, 250), ("c", .38, .5, 25)]),
    "shower": (900, 900, "FIXTURES", [("r", -.5, 0, .5, 1), ("l", -.5, 0, .5, 1), ("l", -.5, 1, .5, 0), ("c", 0, .5, 45)]),
    "car": (1800, 4500, "FURNITURE", [("r", -.5, 0, .5, 1, 450), ("r", -.42, .28, .42, .74, 200), ("l", -.42, .28, -.36, .4),
                                      ("l", -.36, .4, .36, .4), ("l", .36, .4, .42, .28), ("l", -.36, .4, -.36, .64),
                                      ("l", .36, .4, .36, .64), ("l", -.36, .64, .36, .64), ("l", -.42, .74, -.36, .64),
                                      ("l", .42, .74, .36, .64)]),
    "tree": (4000, 4000, "LANDSCAPE", []),       # drawn by _tree()
    "shrub": (1200, 1200, "LANDSCAPE", []),
}
OPENINGS = ("door", "double_door", "sliding_door", "garage_door", "window", "opening")

# Drawing scales that people with feet and inches use: (paper, real, how it is written).
IMPERIAL_SCALES = [(1, 6, "2\" = 1'-0\""), (1, 8, "1 1/2\" = 1'-0\""), (1, 12, "1\" = 1'-0\""),
                   (1, 16, "3/4\" = 1'-0\""), (1, 24, "1/2\" = 1'-0\""), (1, 32, "3/8\" = 1'-0\""),
                   (1, 48, "1/4\" = 1'-0\""), (1, 64, "3/16\" = 1'-0\""), (1, 96, "1/8\" = 1'-0\""),
                   (1, 120, "1\" = 10'"), (1, 192, "1/16\" = 1'-0\""), (1, 240, "1\" = 20'"),
                   (1, 360, "1\" = 30'"), (1, 480, "1\" = 40'"), (1, 600, "1\" = 50'"),
                   (1, 1200, "1\" = 100'"), (1, 2400, "1\" = 200'"), (1, 6000, "1\" = 500'")]


def feet_and_inches(feet: float) -> str:
    """12.5 → 12'-6\", to the nearest eighth of an inch."""
    sign, eighths = "-" if feet < 0 else "", round(abs(feet) * 96)
    ft, rest = divmod(eighths, 96)
    inches, part = divmod(rest, 8)
    fraction = ""
    if part:
        g = math.gcd(part, 8)
        fraction = f" {part // g}/{8 // g}"
    return f"{sign}{ft}'-{inches}{fraction}\""


class Spot(NamedTuple):
    """Where a leader and its text go."""
    tip: tuple[float, float]
    elbow: tuple[float, float]
    land: tuple[float, float]
    box: tuple[float, float, float, float]
    right: bool

    @property
    def middle(self) -> tuple[float, float]:
        return (self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2


SIDES = {"top": "top", "above": "top", "up": "top", "bottom": "bottom", "below": "bottom", "down": "bottom",
         "left": "left", "right": "right"}


class Drafting:
    """Mixed into draw._Drawing, which has the document, the layers and the recipe's steps."""

    # ── walls: openings, and how walls meet ───────────────────────────────────

    def wall_chunks(self, pts: list, sides: tuple[float, float], closed: bool, openings) -> tuple[list, list]:
        """A run of wall with openings cut out: the outline of each piece left, and the cuts as
        (opening, jamb points on face one, jamb points on face two)."""
        from ezdxf.math import offset_vertices_2d

        faces = [[tuple(v)[:2] for v in offset_vertices_2d(pts, off, closed=closed)] for off in sides]
        n = len(pts)
        segments = n if closed else n - 1
        cuts = []
        if not isinstance(openings, list):
            raise RecipeError("\"openings\" must be a list, e.g. [{\"type\": \"door\", \"at\": 900, \"width\": 900}]")
        for k, o in enumerate(openings, start=1):
            try:
                cuts.append(self._opening_cut(o, pts, segments, max(map(abs, sides))))
            except RecipeError as exc:
                raise RecipeError(f"opening {k}: {exc}") from None
        cuts.sort(key=lambda c: (c[0], c[1]))
        for a, b in zip(cuts, cuts[1:]):
            if a[0] == b[0] and b[1] < a[2] - 1e-9:
                raise RecipeError(f"two openings overlap on segment {a[0] + 1}")

        def at(face: int, seg: int, s: float) -> tuple[float, float]:
            (ax, ay), (bx, by) = pts[seg], pts[(seg + 1) % n]
            length = math.hypot(bx - ax, by - ay)
            ux, uy = (bx - ax) / length, (by - ay) / length
            return ax + ux * s - uy * sides[face], ay + uy * s + ux * sides[face]

        def chunk(start, end) -> list:
            """The outline from one cut's end (or the wall's start) to the next cut's start."""
            one, two = [], []
            for face, line in ((0, one), (1, two)):
                seg, s = start if start else (0, None)
                line.append(at(face, seg, s) if start else faces[face][0])
                stop = end[0] if end else segments - 1
                if start and end and (stop < seg or (stop == seg and end[1] < s)):
                    stop += segments             # round the corner where a closed wall starts
                for corner in range(seg + 1, stop + 1):
                    line.append(faces[face][corner % n])
                line.append(at(face, end[0], end[1]) if end else faces[face][n - 1])
            return one + two[::-1]

        pieces = []
        if closed:
            for a, b in zip(cuts, cuts[1:] + cuts[:1]):
                pieces.append(chunk((a[0], a[2]), (b[0], b[1])))
        else:
            marks = [None, *cuts, None]
            for a, b in zip(marks, marks[1:]):
                start, end = (a[0], a[2]) if a else None, (b[0], b[1]) if b else None
                if (end and not start and end[0] == 0 and end[1] < 1e-9):
                    continue                     # the opening starts where the wall does
                if start and not end and start[0] == segments - 1:
                    (ax, ay), (bx, by) = pts[-2], pts[-1]
                    if math.hypot(bx - ax, by - ay) - start[1] < 1e-9:
                        continue
                pieces.append(chunk(start, end))
        jambs = [(o, (at(0, seg, s0), at(0, seg, s1)), (at(1, seg, s0), at(1, seg, s1)))
                 for seg, s0, s1, o in cuts]
        return pieces, jambs

    @staticmethod
    def _opening_cut(o, pts: list, segments: int, thickness: float) -> tuple[int, float, float, dict]:
        if not isinstance(o, dict):
            raise RecipeError("each opening is an object with \"type\", \"at\" and \"width\"")
        bad = set(o) - {"type", "segment", "at", "width", "hinge", "swing", "label", "id", "note"}
        if bad:
            raise RecipeError(f"unknown field(s) {', '.join(sorted(bad))}; an opening has type, segment, at, "
                              "width, hinge, swing and label")
        if o.get("type", "opening") not in OPENINGS:
            raise RecipeError(f"\"type\" must be one of {', '.join(OPENINGS)}")
        if o.get("hinge", "start") not in ("start", "end"):
            raise RecipeError("\"hinge\" must be \"start\" or \"end\": the jamb nearer the segment's start or its end")
        if o.get("swing", "left") not in ("left", "right"):
            raise RecipeError("\"swing\" must be \"left\" or \"right\": the side the door opens to, walking along the wall")
        spot = o.get("at") if isinstance(o.get("at"), list) else None
        seg = o.get("segment", 1)
        if isinstance(seg, bool) or not isinstance(seg, int) or not 1 <= seg <= segments:
            raise RecipeError(f"\"segment\" must be a whole number from 1 to {segments} (segment 1 runs from the "
                              "first point to the second)")
        width = _number(o, "width")
        if spot is None:
            middle = _number(o, "at")
        elif not _is_point(spot):
            raise RecipeError("\"at\" must be a point [x, y] on the wall, or the distance along the segment")
        else:
            along = []                # (how far the point is from a segment, the segment, how far along it)
            for k in range(1, segments + 1):
                (ax, ay), (bx, by) = pts[k - 1], pts[k % len(pts)]
                length = math.hypot(bx - ax, by - ay)
                s = ((spot[0] - ax) * (bx - ax) + (spot[1] - ay) * (by - ay)) / length
                t = min(max(s, 0.0), length)
                along.append((math.dist(spot, (ax + (bx - ax) * t / length, ay + (by - ay) * t / length)), k, s))
            away, seg, middle = min(a for a in along if "segment" not in o or a[1] == seg)
            if away > thickness * 1.05:
                raise RecipeError(f"[{spot[0]:g}, {spot[1]:g}] isn't on this wall: its nearest stretch, segment {seg}, "
                                  f"is {away:g} away")
        if width <= 0:
            raise RecipeError("\"width\" must be more than zero")
        a, b = pts[seg - 1], pts[seg % len(pts)]
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        s0, s1 = middle - width / 2, middle + width / 2
        if s0 < -1e-6 * length or s1 > length * (1 + 1e-6):
            raise RecipeError(f"it runs from {s0:g} to {s1:g} along segment {seg}, which is {length:g} long "
                              "(\"at\" is the middle of the opening: a point [x, y] on the wall, or the distance "
                              "from the segment's start)")
        return seg - 1, max(s0, 0.0), min(s1, length), o

    def draw_opening(self, o: dict, one, two) -> list:
        """The symbol in an opening. ``one`` and ``two`` are its jambs on the wall's left-hand and
        right-hand faces, walking along the wall."""
        kind = o.get("type", "opening")
        if (one[0][0] - two[0][0]) * -(one[1][1] - one[0][1]) + (one[0][1] - two[0][1]) * (one[1][0] - one[0][0]) < 0:
            one, two = two, one                        # ``one`` is the left-hand face
        width = math.dist(one[0], one[1])
        ux, uy = (one[1][0] - one[0][0]) / width, (one[1][1] - one[0][1]) / width
        left = o.get("swing", "left") == "left"
        face, away = (one, (-uy, ux)) if left else (two, (uy, -ux))
        mm = 1 / self.mm_per_unit
        made: list = []
        door = {"layer": self._layer("DOORS")}
        thin = {**door, "lineweight": 13}

        def leaf(hinge, tip, length: float) -> None:
            """A door leaf standing open at right angles, and the quarter circle it sweeps."""
            dx, dy = (tip[0] - hinge[0]) / math.dist(hinge, tip), (tip[1] - hinge[1]) / math.dist(hinge, tip)
            thick = min(40 * mm, length / 8)
            end = (hinge[0] + away[0] * length, hinge[1] + away[1] * length)
            made.append(self.msp.add_lwpolyline([hinge, end, (end[0] + dx * thick, end[1] + dy * thick),
                                                 (hinge[0] + dx * thick, hinge[1] + dy * thick)],
                                                close=True, dxfattribs=door))
            a = math.degrees(math.atan2(dy, dx))
            b = math.degrees(math.atan2(away[1], away[0]))
            if (b - a) % 360 > 180:
                a, b = b, a
            made.append(self.msp.add_arc(hinge, length, a, b, dxfattribs=thin))

        if kind == "door":
            hinge, tip = (face[0], face[1]) if o.get("hinge", "start") == "start" else (face[1], face[0])
            leaf(hinge, tip, width)
        elif kind == "double_door":
            middle = ((face[0][0] + face[1][0]) / 2, (face[0][1] + face[1][1]) / 2)
            leaf(face[0], middle, width / 2)
            leaf(face[1], middle, width / 2)
        elif kind in ("window", "sliding_door"):
            frame = {"layer": self._layer("WINDOWS" if kind == "window" else "DOORS")}

            def across(t: float, s0: float = 0.0, s1: float = 1.0):
                """A line along the opening, a fraction t of the way from one face to the other."""
                ends = [(one[i][0] + (two[i][0] - one[i][0]) * t, one[i][1] + (two[i][1] - one[i][1]) * t) for i in (0, 1)]
                return [(ends[0][0] + (ends[1][0] - ends[0][0]) * s, ends[0][1] + (ends[1][1] - ends[0][1]) * s) for s in (s0, s1)]

            made += [self.msp.add_line(*across(t), dxfattribs=frame) for t in (0.0, 1.0)]
            if kind == "window":
                made += [self.msp.add_line(*across(t), dxfattribs={**frame, "lineweight": 13}) for t in (0.42, 0.58)]
            else:
                for t0, t1, s0, s1 in ((0.3, 0.5, 0.0, 0.54), (0.5, 0.7, 0.46, 1.0)):
                    a, b = across(t0, s0, s1), across(t1, s0, s1)
                    made.append(self.msp.add_lwpolyline([a[0], a[1], b[1], b[0]], close=True, dxfattribs=frame))
        elif kind == "garage_door":
            frame = {**door, "linetype": "DASHED", "lineweight": 18}
            depth = min(width * 0.45, 1200 * mm)
            made.append(self.msp.add_line(two[0], two[1], dxfattribs=door))
            made.append(self.msp.add_line(one[0], one[1], dxfattribs=door))
            made.append(self.msp.add_lwpolyline([face[0], (face[0][0] + away[0] * depth, face[0][1] + away[1] * depth),
                                                 (face[1][0] + away[0] * depth, face[1][1] + away[1] * depth), face[1]],
                                                dxfattribs=frame))
        else:
            frame = {**door, "linetype": "DASHED", "lineweight": 13}
            made += [self.msp.add_line(f[0], f[1], dxfattribs=frame) for f in (one, two)]

        if o.get("label"):
            # On the side the door doesn't open to, or outside a window.
            other = two if face is one else one
            off = 1.1
            middle = ((other[0][0] + other[1][0]) / 2, (other[0][1] + other[1][1]) / 2)
            text = self._add_text(str(o["label"])[:20], middle, None, "middle_center", 0.0,
                                  {"layer": self._layer("TEXT")}, factor=0.8)
            self.nudges.append((text, (-away[0] * off, -away[1] * off)))
            self.tagged = True
            made.append(text)
        return made

    def join_walls(self) -> None:
        """Where walls touch or cross, take out the lines between them, as one wall would be drawn."""
        regions = []              # (layer, [loops of points], [entities])
        for i, size in self.wall_units:
            made = self.made[i]
            for k in range(0, len(made), size):
                loops = [e for e in made[k:k + size] if e.dxftype() == "LWPOLYLINE" and e.closed
                         and e.dxf.layer == made[k].dxf.layer]
                if loops:
                    regions.append((i, [[(x, y) for x, y in e.get_points("xy")] for e in loops], loops))
        if len(regions) < 2 or len(regions) > 400:
            return
        span = max(max(abs(v) for p in lp for v in p) for _, loops, _ in regions for lp in loops) or 1.0
        eps = max(span * 1e-9, 1e-7)
        boxes = [(min(p[0] for lp in r[1] for p in lp), min(p[1] for lp in r[1] for p in lp),
                  max(p[0] for lp in r[1] for p in lp), max(p[1] for lp in r[1] for p in lp)) for r in regions]
        for k, (i, loops, entities) in enumerate(regions):
            near = [j for j, b in enumerate(boxes) if j != k and b[0] <= boxes[k][2] + eps and b[2] >= boxes[k][0] - eps
                    and b[1] <= boxes[k][3] + eps and b[3] >= boxes[k][1] - eps]
            if not near:
                continue
            for loop, entity in zip(loops, entities):
                kept, whole = [], True
                for a, b in zip(loop, loop[1:] + loop[:1]):
                    parts = _outside(a, b, [(regions[j][1], j < k) for j in near], loops, eps)
                    whole = whole and len(parts) == 1 and parts[0] == (a, b)
                    kept += parts
                if whole:
                    continue
                at = self.made[i].index(entity)
                attribs = {key: entity.dxf.get(key) for key in ("layer", "color", "true_color", "linetype", "lineweight")
                           if entity.dxf.hasattr(key)}
                lines = [self.msp.add_lwpolyline(run, dxfattribs=attribs) for run in _chains(kept, eps)]
                self.msp.delete_entity(entity)
                self.made[i][at:at + 1] = lines

    # ── plan symbols and stairs ───────────────────────────────────────────────

    def _op_symbol(self, s: dict) -> list:
        from .draw import _size, _xy

        name = str(s.get("name", "")).strip().lower().replace(" ", "_").replace("-", "_")
        if name not in SYMBOLS:
            raise RecipeError(f"unknown symbol {s.get('name')!r}; there are {', '.join(SYMBOLS)}")
        w_mm, d_mm, layer, parts = SYMBOLS[name]
        mm = 1 / self.mm_per_unit
        w, d = _size(s) if "size" in s else (w_mm * mm, d_mm * mm)
        x, y = _xy(s, "at")
        angle = math.radians(_number(s, "angle", default=0.0))
        cos, sin = math.cos(angle), math.sin(angle)
        attribs = self._attribs(s, layer)

        def P(u: float, v: float) -> tuple[float, float]:     # along the width, and out from the back
            return x + u * cos + v * sin, y + u * sin - v * cos

        if name in ("tree", "shrub"):
            return self._tree((x, y), min(w, d) / 2, attribs, trunk=name == "tree")
        made = []
        for part in parts:
            kind, v = part[0], part[1:]
            if kind == "r":
                x0, d0, x1, d1 = v[0] * w, v[1] * d, v[2] * w, v[3] * d
                r = min(v[4] * mm if len(v) > 4 else 0.0, abs(x1 - x0) / 2, abs(d1 - d0) / 2)
                if r > 0:
                    b = math.tan(math.pi / 8)
                    ring = [(x0 + r, d0, 0), (x1 - r, d0, -b), (x1, d0 + r, 0), (x1, d1 - r, -b),
                            (x1 - r, d1, 0), (x0 + r, d1, -b), (x0, d1 - r, 0), (x0, d0 + r, -b)]
                else:
                    ring = [(x0, d0, 0), (x1, d0, 0), (x1, d1, 0), (x0, d1, 0)]
                made.append(self.msp.add_lwpolyline([(*P(a, b), bulge) for a, b, bulge in ring], format="xyb",
                                                    close=True, dxfattribs=attribs))
            elif kind == "l":
                made.append(self.msp.add_line(P(v[0] * w, v[1] * d), P(v[2] * w, v[3] * d), dxfattribs=attribs))
            elif kind == "c":
                made.append(self.msp.add_circle(P(v[0] * w, v[1] * d), v[2] * mm * min(w / (w_mm * mm), d / (d_mm * mm)),
                                                dxfattribs=attribs))
            else:
                rx, ry = v[2] * w / 2, v[3] * d / 2
                major, ratio = ((rx * cos, rx * sin), ry / rx) if rx >= ry else ((ry * sin, -ry * cos), rx / ry)
                made.append(self.msp.add_ellipse(P(v[0] * w, v[1] * d), major_axis=major, ratio=ratio, dxfattribs=attribs))
        return made

    def _tree(self, at, r: float, attribs: dict, trunk: bool) -> list:
        """A canopy seen from above: a ring of shallow scallops."""
        n = 12 if trunk else 8
        ring = [(at[0] + r * math.cos(2 * math.pi * k / n), at[1] + r * math.sin(2 * math.pi * k / n), 0.45) for k in range(n)]
        made = [self.msp.add_lwpolyline(ring, format="xyb", close=True, dxfattribs=attribs)]
        if trunk:
            made.append(self.msp.add_circle(at, r * 0.07, dxfattribs=attribs))
            made += [self.msp.add_line((at[0] + r * .14 * math.cos(a), at[1] + r * .14 * math.sin(a)),
                                       (at[0] + r * .62 * math.cos(a), at[1] + r * .62 * math.sin(a)), dxfattribs=attribs)
                     for a in (math.radians(20 + 72 * k) for k in range(5))]
        return made

    def _op_stairs(self, s: dict) -> list:
        from .draw import _rect_points, _size

        w, h = _size(s)
        going = SIDES.get(str(s.get("direction", "up")).lower())
        if going is None:
            raise RecipeError("\"direction\" must be \"up\", \"down\", \"left\" or \"right\": the way you climb")
        steps = s.get("steps")
        if isinstance(steps, bool) or not isinstance(steps, int) or not 2 <= steps <= 60:
            raise RecipeError("\"steps\" must be a whole number from 2 to 60")
        pts = [(p[0], p[1]) for p in _rect_points({k: v for k, v in s.items() if k in ("corner", "center", "size")})]
        x0, y0 = pts[0]
        attribs = self._attribs(s, "STAIRS")
        thin = {**attribs, "lineweight": 18}
        made = [self.msp.add_lwpolyline(pts, close=True, dxfattribs=attribs)]
        upright = going in ("top", "bottom")
        for k in range(1, steps):
            t = k / steps
            made.append(self.msp.add_line((x0, y0 + h * t), (x0 + w, y0 + h * t), dxfattribs=thin) if upright else
                        self.msp.add_line((x0 + w * t, y0), (x0 + w * t, y0 + h), dxfattribs=thin))
        cx, cy = x0 + w / 2, y0 + h / 2
        start, end = {"top": ((cx, y0 + h * .04), (cx, y0 + h * .92)), "bottom": ((cx, y0 + h * .96), (cx, y0 + h * .08)),
                      "right": ((x0 + w * .04, cy), (x0 + w * .92, cy)), "left": ((x0 + w * .96, cy), (x0 + w * .08, cy))}[going]
        made += self._arrow_line(end, start, min(w, h) * 0.16, thin)
        return made

    def _arrow_line(self, tip, tail, size: float, attribs: dict) -> list:
        """A line with a filled arrowhead at ``tip``."""
        a = math.atan2(tail[1] - tip[1], tail[0] - tip[0])
        wings = [(tip[0] + size * math.cos(a + t), tip[1] + size * math.sin(a + t)) for t in (0.17, -0.17)]
        return [self.msp.add_line(tip, tail, dxfattribs=attribs),
                self.msp.add_solid([tip, *wings], dxfattribs={k: v for k, v in attribs.items() if k != "linetype"})]

    # ── round parts ───────────────────────────────────────────────────────────

    def _op_bolt_circle(self, s: dict) -> list:
        from .draw import _positive, _xy

        c, pcd, hole = _xy(s, "center"), _positive(s, "diameter"), _positive(s, "hole")
        count = s.get("count")
        if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= 120:
            raise RecipeError("\"count\" must be a whole number from 1 to 120")
        start = math.radians(_number(s, "start_angle", default=90.0))
        attribs, axis = self._attribs(s, "OUTLINE"), {"layer": self._layer("CENTER")}
        made = [self.msp.add_circle(c, pcd / 2, dxfattribs=axis)]
        for k in range(count):
            a = start + 2 * math.pi * k / count
            ux, uy = math.cos(a), math.sin(a)
            x, y = c[0] + ux * pcd / 2, c[1] + uy * pcd / 2
            made.append(self.msp.add_circle((x, y), hole / 2, dxfattribs=attribs))
            made.append(self.msp.add_line((x - ux * hole * .75, y - uy * hole * .75), (x + ux * hole * .75, y + uy * hole * .75),
                                          dxfattribs=axis))
        callout = s.get("callout", True)
        if callout is not False:
            text = callout if isinstance(callout, str) else f"{count}x Ø<> EQ SP\nON Ø{_trim(pcd)} PCD"
            # Point at the hole nearest the upper right, where there is usually room.
            best = max(range(count), key=lambda k: math.cos(start + 2 * math.pi * k / count - math.pi / 4))
            a = start + 2 * math.pi * best / count
            self.callouts.append((self.step, (c[0] + math.cos(a) * pcd / 2, c[1] + math.sin(a) * pcd / 2), hole / 2,
                                  text.replace("<>", _trim(hole))))
        return made

    def _op_section_line(self, s: dict) -> list:
        from .draw import _dist, _xy

        a, b = _xy(s, "from"), _xy(s, "to")
        if _dist(a, b) < 1e-6:
            raise RecipeError("\"from\" and \"to\" are the same point")
        looking = s.get("looking")
        if looking is not None and SIDES.get(str(looking).lower()) is None:
            raise RecipeError("\"looking\" must be \"up\", \"down\", \"left\" or \"right\"")
        self.late.append((self.step, "section_line", s))
        return [self.msp.add_line(a, b, dxfattribs={"layer": self._layer("SECTION"), "lineweight": 18})]

    def _late_section_line(self, s: dict, th: float, f: float) -> list:
        """The thick ends, arrows and letters of a cutting line, sized to the drawing."""
        from .draw import _xy

        a, b = _xy(s, "from"), _xy(s, "to")
        length = math.dist(a, b)
        u = ((b[0] - a[0]) / length, (b[1] - a[1]) / length)
        normal = (-u[1], u[0])
        want = {"top": (0, 1), "bottom": (0, -1), "left": (-1, 0), "right": (1, 0)}.get(
            SIDES.get(str(s.get("looking") or ("up" if abs(u[0]) > abs(u[1]) else "left")).lower()))
        if normal[0] * want[0] + normal[1] * want[1] < 0:
            normal = (-normal[0], -normal[1])
        thick = {"layer": self._layer("SECTION"), "lineweight": 60, "linetype": "Continuous"}
        letter = str(s.get("label", "A"))[:3]
        made = []
        for end, way in ((a, -1), (b, 1)):
            out = (end[0] + u[0] * way * th * 1.2, end[1] + u[1] * way * th * 1.2)
            inner = (end[0] - u[0] * way * th * 0.8, end[1] - u[1] * way * th * 0.8)
            made.append(self.msp.add_line(inner, out, dxfattribs=thick))
            tip = (out[0] + normal[0] * th * 2.4, out[1] + normal[1] * th * 2.4)
            made += self._arrow_line(tip, out, th * 1.1, {**thick, "lineweight": 25})
            at = (out[0] + u[0] * way * th * 1.1 + normal[0] * th * 1.4, out[1] + u[1] * way * th * 1.1 + normal[1] * th * 1.4)
            made.append(self._sheet_text(letter, at, th * 1.4, "middle_center", {"layer": self._layer("TEXT")}))
        return made

    # ── dimensions that place themselves ──────────────────────────────────────

    def views(self, geometry: list, span: float) -> list[tuple[float, float, float, float]]:
        """The separate views in a drawing: shapes close to one another belong together."""
        from .draw import _extents, _union

        gap = span * 0.04
        groups: list[tuple] = []
        for e in geometry:
            box = _extents([e])
            if box is None:
                continue
            touching = [g for g in groups if g[0] <= box[2] + gap and g[2] >= box[0] - gap
                        and g[1] <= box[3] + gap and g[3] >= box[1] - gap]
            groups = [g for g in groups if g not in touching] + [_union([box, *touching])]
        merged = True
        while merged:                                # groups that grew into each other
            merged = False
            for k, g in enumerate(groups):
                near = [h for h in groups[k + 1:] if h[0] <= g[2] + gap and h[2] >= g[0] - gap
                        and h[1] <= g[3] + gap and h[3] >= g[1] - gap]
                if near:
                    groups = [h for h in groups if h is not g and h not in near] + [_union([g, *near])]
                    merged = True
                    break
        return groups

    def plan_dimensions(self, views: list) -> None:
        """Give every dimension without an "offset" a side of its view and a row there: the
        shortest nearest the shape, chains in one row and inside the overall size, none crossing
        another."""
        rows: dict[tuple, list[list[tuple[float, float]]]] = {}
        waiting = []
        for i, s in self.dimensions:
            if not self._places_itself(s):
                continue
            points = self._guarded(i, s, lambda s=s: self._measured(s))
            x = (min(p[0] for p in points), max(p[0] for p in points))
            y = (min(p[1] for p in points), max(p[1] for p in points))
            box = self._guarded(i, s, lambda s=s: self._around(s)) or self._view_of(points, views)
            side = SIDES.get(str(s.get("side", "")).lower())
            if side is None:
                wide = s.get("type") == "horizontal" or (s.get("type") != "vertical" and x[1] - x[0] >= y[1] - y[0])
                middle = (sum(y) / 2, (box[1] + box[3]) / 2) if wide else (sum(x) / 2, (box[0] + box[2]) / 2)
                side = ("top" if middle[0] > middle[1] + 1e-9 else "bottom") if wide else (
                    "left" if middle[0] < middle[1] - 1e-9 else "right")
            lo, hi = x if side in ("top", "bottom") else y
            stops = sorted(p[0] if side in ("top", "bottom") else p[1] for p in points)
            longest = max(b - a for a, b in zip(stops, stops[1:]))
            waiting.append(((round(longest, 9), len(points) == 2, i), side, box, lo, hi))
        for (_, _, i), side, box, lo, hi in sorted(waiting, key=lambda w: w[0]):
            taken = rows.setdefault((side, box), [])
            # Beyond every row that holds something this one spans, so no extension line is crossed.
            row = 0
            for k, spans in enumerate(taken):
                if any(a < hi - 1e-9 and b > lo + 1e-9 for a, b in spans):
                    row = k + 1
            while len(taken) <= row:
                taken.append([])
            taken[row].append((lo, hi))
            self.rows[i] = (side, box, row)
        self.row_counts = {side: max((len(r) for (sd, _), r in rows.items() if sd == side), default=0)
                           for side in ("top", "bottom", "left", "right")}

    @staticmethod
    def _places_itself(s: dict) -> bool:
        return "offset" not in s and s.get("type", "linear") in ("linear", "horizontal", "vertical", "chain") and (
            "side" in s or s.get("type") in ("horizontal", "vertical", "chain") or Drafting._square(s))

    @staticmethod
    def _square(s: dict) -> bool:
        """Whether a plain dimension's points line up, so it runs across or up the page."""
        (ax, ay), (bx, by) = s["from"], s["to"]
        return abs(ax - bx) < 1e-9 or abs(ay - by) < 1e-9

    def _measured(self, s: dict) -> list:
        if "along" in s:
            return self._wall_stops(s)
        return [tuple(p) for p in s["points"]] if s.get("type") == "chain" else [tuple(s["from"]), tuple(s["to"])]

    def _wall_stops(self, s: dict) -> list:
        """The ends of a wall's stretches that face a side, and of the openings in them: what a
        chain "along" it measures, so its numbers are those of the wall as drawn."""
        side, name = SIDES[str(s["side"]).lower()], s["along"]
        runs = [self.runs[i] for i, op in self.ops.items() if op.get("id") == name and i in self.runs]
        if not runs:
            raise RecipeError(f"no wall has the \"id\" {name!r}")
        k = 0 if side in ("top", "bottom") else 1              # the way the chain runs
        sign = 1 if side in ("top", "right") else -1
        facing = []
        for pts, closed, cuts in runs:
            turn = sum(ax * by - bx * ay for (ax, ay), (bx, by) in zip(pts, pts[1:] + pts[:1]))
            for seg, (a, b) in enumerate(zip(pts, pts[1:] + (pts[:1] if closed else []))):
                if abs(a[1 - k] - b[1 - k]) > 1e-6 * math.dist(a, b):
                    continue                                   # not square to this side
                # Walking round a ring, what is outside lies to one hand.
                out = a[0] - b[0] if k == 0 else b[1] - a[1]
                if closed and out * turn * sign <= 0:
                    continue
                u = [(b[0] - a[0]) / math.dist(a, b), (b[1] - a[1]) / math.dist(a, b)]
                ends = [(a[0] + u[0] * d, a[1] + u[1] * d) for n, s0, s1 in cuts if n == seg for d in (s0, s1)]
                facing.append((a[1 - k] * sign, [a, *ends, b]))
            if not closed and facing:
                furthest = max(level for level, _ in facing)
                facing = [f for f in facing if f[0] == furthest]
        stops: dict[float, tuple] = {}
        for level, points in sorted(facing, key=lambda f: f[0]):
            stops.update({round(p[k], 6): tuple(p) for p in points})
        if len(stops) < 2:
            raise RecipeError(f"{name!r} has no straight stretch facing the {side}")
        return [stops[v] for v in sorted(stops)]

    def _around(self, s: dict):
        """The box of the step(s) a dimension is asked to stand next to."""
        from .draw import _extents

        names = s.get("around")
        if names is None:
            return None
        names = names if isinstance(names, list) else [names]
        steps = [i for i, op in self.ops.items() if op.get("id") in names]
        if not steps:
            raise RecipeError(f"no shape has the \"id\" {', '.join(map(repr, names))}")
        return _extents([e for i in steps for e in self.made.get(i, []) if e.dxftype() not in ("TEXT", "MTEXT")])

    @staticmethod
    def _view_of(points: list, views: list):
        px, py = sum(p[0] for p in points) / len(points), sum(p[1] for p in points) / len(points)

        def away(v) -> float:
            return max(v[0] - px, px - v[2], 0) + max(v[1] - py, py - v[3], 0)

        return min(views, key=away) if views else (*points[0], *points[-1])

    def row_offset(self, i: int, f: float) -> tuple[str, float]:
        """The side and the coordinate of a planned dimension's line."""
        side, box, row = self.rows[i]
        reach = (FIRST_ROW_MM + row * ROW_MM + self.past(side, box, f)) * f
        return side, {"top": box[3] + reach, "bottom": box[1] - reach, "left": box[0] - reach, "right": box[2] + reach}[side]

    def past(self, side: str, box, f: float) -> float:
        """Paper millimetres taken on a side of a view before its dimensions start: by the arrows
        of a section line, or by the tags outside doors and windows."""
        from .draw import _xy

        upright = side in ("top", "bottom")
        for _, op, s in self.late:
            if op != "section_line":
                continue
            a, b = _xy(s, "from"), _xy(s, "to")
            across = 0 if upright else 1
            if abs(a[across] - b[across]) < abs(a[1 - across] - b[1 - across]) and box[across] <= a[across] <= box[across + 2]:
                low, high = sorted((a[1 - across], b[1 - across]))
                reach = {"top": high - box[3], "bottom": box[1] - low, "left": box[0] - low, "right": high - box[2]}[side]
                return max(reach / f, 0.0) + SECTION_MM
        # The number stands between the line and the shape on two of the sides: keep it off the
        # end of a centre line there.
        clear = FIRST_ROW_MM - (5.0 if side in ("right", "bottom") else 1.0)
        reach = 0.0
        for e in self.axes:
            (ax, ay, _), (bx, by, _) = e.dxf.start, e.dxf.end
            low, high = (min(ax, bx), min(ay, by)), (max(ax, bx), max(ay, by))
            if low[0] < box[2] and high[0] > box[0] and low[1] < box[3] and high[1] > box[1]:
                out = {"top": high[1] - box[3], "bottom": box[1] - low[1], "left": box[0] - low[0], "right": high[0] - box[2]}[side]
                reach = max(reach, out / f if out / f < FIRST_ROW_MM * 1.5 else 0.0)
        return max(reach - clear, (4.0 if upright else 7.0) if self.tagged else 0.0)

    # ── callouts that find their own room ─────────────────────────────────────

    def find_room(self, at, radius: float, text: str, th: float, angle: float | None = None) -> Spot:
        """Where a leader from a circle (or a point) and its text fit best: near, clear of other
        labels, and crossing as little as possible. ``angle`` is the direction to prefer."""
        if self.obstacles is None:
            self.obstacles = _Obstacles(self._everything())
            self.taken = [box for _, _, box in self._labels()]
        rows = text.split("\n")
        w = max(self._text_width(r, th) for r in rows)
        h = th * (1.0 + 1.6 * (len(rows) - 1))
        view = self._view_of([at], self.view_boxes)
        best = None
        around = (45, 135, -45, -135, 30, 150, 60, 120, -30, -150, -60, -120)
        for degrees in around if angle is None else (angle, *around):
            a = math.radians(degrees)
            ux, uy = math.cos(a), math.sin(a)
            right = ux > 0
            tip = (at[0] + ux * radius, at[1] + uy * radius)
            # On a rounded corner only part of the circle is there to point at.
            against = 0 if angle is None else 0.015 * abs((degrees - angle + 180) % 360 - 180)
            against += 30 if radius and not self.obstacles.on_circle(at, radius, tip) else 0
            # Just outside the circle, or far enough to be clear of the whole view.
            clear = max(((view[2] if right else view[0]) - at[0]) / ux, 0.0) + 2 * th if abs(ux) > .1 else radius
            clear_up = max(((view[3] if uy > 0 else view[1]) - at[1]) / uy, 0.0) + 2 * th if abs(uy) > .1 else radius
            for reach in (radius + 2.5 * th, radius + 4 * th, radius + 6 * th, radius + 9 * th, clear, clear_up,
                          clear + 5 * th, clear_up + 5 * th):
                elbow = (at[0] + ux * reach, at[1] + uy * reach)
                land = (elbow[0] + (1 if right else -1) * th, elbow[1])
                x0 = land[0] + th * .4 if right else land[0] - th * .4 - w
                box = (x0, land[1] - h / 2, x0 + w, land[1] + h / 2)
                grown = (box[0] - th * .4, box[1] - th * .5, box[2] + th * .4, box[3] + th * .5)
                # Sizes read best outside the part.
                inside = view[0] < (box[0] + box[2]) / 2 < view[2] and view[1] < land[1] < view[3]
                struck = sum(1 for b in self.taken if _crosses(tip, elbow, b) or _crosses(elbow, land, b))
                cost = (against + 1.5 * inside + 8 * struck + (reach - radius) / th * 0.25 + 12 * sum(1 for b in self.taken if _overlap(grown, b))
                        + 5 * min(self.obstacles.in_box(grown), 4) + 1.2 * self.obstacles.crossing(tip, elbow))
                if best is None or cost < best[0] - 1e-9:
                    best = (cost, Spot(tip, elbow, land, box, right))
        self.taken.append(best[1].box)
        return best[1]

    def _settle(self, dimension, spot: Spot, th: float) -> None:
        """Put the text of a radius or diameter exactly where there was room for it, its leader
        running up to it. ezdxf only guesses how wide a text is."""
        from ezdxf.enums import MTextEntityAlignment

        x = spot.box[0] if spot.right else spot.box[2]
        edge = x - th * .4 if spot.right else x + th * .4
        block = self.doc.blocks.get(dimension.dxf.geometry)
        for text in block.query("MTEXT"):
            text.dxf.insert = (*spot.middle, 0)
            text.dxf.attachment_point = MTextEntityAlignment.MIDDLE_CENTER
        for line in block.query("LINE"):
            a, b = line.dxf.start, line.dxf.end
            if abs(a.y - spot.elbow[1]) < th * .01 and abs(b.y - spot.elbow[1]) < th * .01:
                line.dxf.start, line.dxf.end = spot.elbow, (edge, spot.elbow[1])
        dimension.dxf.text_midpoint = (*spot.middle, 0)

    def place_callouts(self, th: float, f: float) -> None:
        for i, at, radius, text in self.callouts:
            from .draw import _union

            text = re.sub(r"\s*\n\s*", "\n", text.strip())
            spot = self.find_room(at, radius, text, th)
            attribs = {"layer": self._layer("DIMENSIONS")}
            made = self._arrow_line(spot.tip, spot.elbow, th * 0.95, attribs)
            made.append(self.msp.add_line(spot.elbow, spot.land, dxfattribs=attribs))
            made.append(self._add_text(text, (spot.land[0] + (th * .4 if spot.right else -th * .4), spot.land[1]), th,
                                       "middle_left" if spot.right else "middle_right", 0.0, attribs))
            self.explicit_text.pop()                     # a height of our own, not the recipe's
            self.made[i] = self.made.get(i, []) + made
            self.obstacles.add(made[:1] + made[2:3])
            self.beside.append((at, _union([spot.box, (*spot.elbow, *spot.elbow)])))

    def _text_width(self, text: str, height: float) -> float:
        from .draw import _extents

        probe = self.msp.add_text(text, height=height)
        box = _extents([probe])
        self.msp.delete_entity(probe)
        return box[2] - box[0] if box else len(text) * height * 0.7

    def clear_hatches(self, th: float) -> None:
        """Leave a gap in a pattern hatch behind every label printed on it."""
        from ezdxf.lldxf import const
        from ezdxf.path import from_hatch

        labels = [box for _, _, box in self._labels()]
        for hatch, *_ in self.hatches:
            loops = None
            for b in labels:
                box = (b[0] - th * .35, b[1] - th * .35, b[2] + th * .35, b[3] + th * .35)
                if loops is None:
                    loops = [[(p.x, p.y) for p in path.flattening(th / 10)] for path in from_hatch(hatch)]
                corners = [(box[0], box[1]), (box[2], box[1]), (box[2], box[3]), (box[0], box[3])]
                if all(_inside(p, loops, 0.0) is True for p in corners):
                    hatch.paths.add_polyline_path(corners, is_closed=True, flags=const.BOUNDARY_PATH_OUTERMOST)

    # ── the sheet ─────────────────────────────────────────────────────────────

    def draw_frame(self, P, w: float, h: float, f: float) -> list:
        """The paper's edge, a frame, and the letters and numbers along it that name its zones."""
        m = MARGIN_MM
        edge = {"layer": self._layer("BORDER"), "lineweight": 13}
        frame = {"layer": self._layer("BORDER")}
        label = {"layer": self._layer("TITLE")}
        made = [self.msp.add_lwpolyline([P(0, 0), P(w, 0), P(w, h), P(0, h)], close=True, dxfattribs=edge),
                self.msp.add_lwpolyline([P(m, m), P(w - m, m), P(w - m, h - m), P(m, h - m)], close=True, dxfattribs=frame)]
        for length, across in ((w, True), (h, False)):
            n = max(2, 2 * round((length - 2 * m) / 100))
            for k in range(n + 1):
                t = m + (length - 2 * m) * k / n
                middle = 2 * k == n
                for near, far in ((m, m - (6 if middle else 4)), ((h if across else w) - m, (h if across else w) - m + (6 if middle else 4))):
                    a, b = (P(t, near), P(t, far)) if across else (P(near, t), P(far, t))
                    if 0 < k < n:
                        made.append(self.msp.add_line(a, b, dxfattribs={**edge, "lineweight": 50 if middle else 13}))
                if k < n:
                    c = t + (length - 2 * m) / n / 2
                    name = str(k + 1) if across else "ABCDEFGHJKLMNPQRSTUVWXYZ"[(n - 1 - k) % 24]
                    for side in (m / 2 + 1, (h if across else w) - m / 2 - 1):
                        at = P(c, side) if across else P(side, c)
                        made.append(self._sheet_text(name, at, 2.2 * f, "middle_center", label))
        return made

    def draw_title_block(self, s: dict, P, w: float, f: float, sheet: str, scale: str, name: str) -> list:
        """The title block in the lower right corner. Only what is known gets a box."""
        from .draw import _clean

        def given(key: str, default: Any = "") -> str:
            return _clean(str(s.get(key, default) or ""))

        today = datetime.date.today()
        date = f"{today:%Y-%m-%d}" if self.units not in ("in", "ft") else f"{today:%m/%d/%Y}"
        bottom = [("SCALE", scale, 30), ("SIZE", sheet, 18), ("DATE", given("date", date), 26), ("DRAWN BY", given("drawn_by"), 30),
                  ("CHECKED BY", given("checked_by"), 28), ("DRAWING NO.", given("number"), 36), ("REV", given("revision"), 14)]
        middle = [("MATERIAL", given("material"), 50), ("FINISH", given("finish"), 40), ("TOLERANCES", given("tolerances"), 45),
                  ("PROJECT", given("project"), 50), ("DIMENSIONS IN", {"in": "INCHES", "ft": "FEET AND INCHES", "m": "METRES",
                                                                       "cm": "CENTIMETRES"}.get(self.units, "MILLIMETRES"), 36)]
        top = [("TITLE", given("title", name) or name, 120), ("COMPANY", given("company"), 60)]
        rows = [(bottom, 10.5, 2.8), (middle, 10.5, 2.8), (top, 15.0, 5.0)]
        frame, thin = {"layer": self._layer("BORDER")}, {"layer": self._layer("BORDER"), "lineweight": 18}
        text = {"layer": self._layer("TITLE")}
        bx, y = w - MARGIN_MM - TITLE_W_MM, MARGIN_MM
        made = [self.msp.add_lwpolyline([P(bx, y), P(bx + TITLE_W_MM, y), P(bx + TITLE_W_MM, y + TITLE_H_MM),
                                         P(bx, y + TITLE_H_MM)], close=True, dxfattribs=frame)]
        for cells, height, size in rows:
            cells = [c for c in cells if c[1]]
            whole, x = sum(c[2] for c in cells), bx
            for k, (label, value, share) in enumerate(cells):
                cw = TITLE_W_MM * share / whole
                if k:
                    made.append(self.msp.add_line(P(x, y), P(x, y + height), dxfattribs=thin))
                made.append(self._sheet_text(label, P(x + 1.5, y + height - 1.3), 1.6 * f, "top_left", text))
                value_h = 3.5 if label == "COMPANY" else size
                wide = self._text_width(value, value_h * f) / f
                if wide > cw - 3:                        # shrink to fit, then shorten
                    value_h = max(value_h * (cw - 3) / wide, 1.8)
                    while len(value) > 4 and self._text_width(value, value_h * f) / f > cw - 3:
                        value = value[:-2].rstrip() + "…"
                made.append(self._sheet_text(value, P(x + 1.5, y + (2.2 if height < 12 else 3.4)), value_h * f, "left", text))
                x += cw
            y += height
            if y < MARGIN_MM + TITLE_H_MM - 0.1:
                made.append(self.msp.add_line(P(bx, y), P(bx + TITLE_W_MM, y), dxfattribs=thin))
        return made

    # ── notes, tables, titles, the north arrow and the scale bar ──────────────

    def _op_notes(self, s: dict) -> list:
        items = s.get("items")
        if not isinstance(items, list) or not items or not all(isinstance(v, str) and v.strip() for v in items):
            raise RecipeError("\"items\" must be a list of notes, e.g. [\"BREAK SHARP EDGES\"]")
        if len(items) > 30:
            raise RecipeError("a list of notes can have at most 30 items")
        self.late.append((self.step, "notes", s))
        return []

    def _note_lines(self, s: dict, width: float, height: float) -> list[str]:
        """The numbered notes, wrapped to a width (both on paper)."""
        from .draw import _clean

        lines = []
        for k, item in enumerate(s["items"], start=1):
            line = f"{k}."
            for word in _clean(item).split():
                if self._text_width(f"{line} {word}", height) > width and line != f"{k}.":
                    lines.append(line)
                    line = "   "
                line = f"{line} {word}"
            lines.append(line)
        return lines

    def _late_notes(self, s: dict, th: float, f: float) -> list:
        from .draw import _clean, _xy

        size = 0.75 * th
        attribs = {"layer": self._layer("TEXT")}
        if "at" in s:
            (x, y), width = _xy(s, "at"), 110 * f
        elif self.notes_box:
            x, y, width = self.notes_box
        else:
            box = self.so_far()
            x, y, width = box[0], box[1] - 3 * th, max(box[2] - box[0], 60 * f)
        made = [self._sheet_text(_clean(str(s.get("title", "NOTES"))), (x, y), size * 1.15, "top_left", attribs)]
        for k, line in enumerate(self._note_lines(s, width, size), start=1):
            made.append(self._sheet_text(line, (x, y - size * (0.5 + 1.65 * k)), size, "top_left", attribs))
        return made

    def _op_table(self, s: dict) -> list:
        columns, rows = s.get("columns"), s.get("rows")
        if not isinstance(columns, list) or not 1 <= len(columns) <= 12:
            raise RecipeError("\"columns\" must list 1 to 12 headings")
        if not isinstance(rows, list) or not 1 <= len(rows) <= 60 or not all(isinstance(r, list) and len(r) == len(columns) for r in rows):
            raise RecipeError(f"\"rows\" must be 1 to 60 lists of {len(columns)} values, one for each column")
        self.late.append((self.step, "table", s))
        return []

    def table_size(self, s: dict, th: float) -> tuple[list[float], float]:
        size = 0.75 * th
        cells = [[str(v) for v in r] for r in [s["columns"], *s["rows"]]]
        widths = [max(self._text_width(r[c] or " ", size) for r in cells) + size * 1.6 for c in range(len(cells[0]))]
        if s.get("title"):                           # at least as wide as its title
            widths[-1] += max(self._text_width(str(s["title"]), size * 1.2) - sum(widths), 0.0)
        return widths, size * 2.1

    def _late_table(self, s: dict, th: float, f: float) -> list:
        from .draw import _clean, _xy

        widths, row = self.table_size(s, th)
        size, total = 0.75 * th, sum(widths)
        rows = [s["columns"], *s["rows"]]
        if "at" in s:
            x, y = _xy(s, "at")
        elif self.frame:
            x, y = self.frame[2] - total - 4 * f, self.frame[3] - 4 * f - self.table_drop
            self.table_drop += row * len(rows) + (size * 2.4 if s.get("title") else 0) + 6 * f
        else:
            box = self.so_far()
            x, y = box[2] + 4 * th, box[3]
        text, line = {"layer": self._layer("TEXT")}, {"layer": self._layer("TEXT"), "lineweight": 18}
        made = []
        if s.get("title"):
            made.append(self._sheet_text(_clean(str(s["title"])), (x, y), size * 1.2, "top_left", text))
            y -= size * 2.4
        height = row * len(rows)
        made.append(self.msp.add_lwpolyline([(x, y), (x + total, y), (x + total, y - height), (x, y - height)], close=True,
                                            dxfattribs={**text, "lineweight": 35}))
        for k in range(1, len(rows)):
            made.append(self.msp.add_line((x, y - row * k), (x + total, y - row * k), dxfattribs={**line, "lineweight": 35 if k == 1 else 13}))
        left = x
        for c, cw in enumerate(widths):
            if c:
                made.append(self.msp.add_line((left, y), (left, y - height), dxfattribs=line))
            for k, r in enumerate(rows):
                value = _clean(str(r[c]))
                if value:
                    made.append(self._sheet_text(value, (left + size * .8, y - row * (k + .5)), size, "middle_left", text))
            left += cw
        return made

    def _op_view_title(self, s: dict) -> list:
        from .draw import _text

        _text(s, "text")
        self.late.append((self.step, "view_title", s))
        return []

    def more_room(self, room: tuple[list, list], f: float) -> tuple[list, list] | None:
        """The views of a sheet stand where the recipe puts them, at full size; their dimensions,
        callouts and titles take the same room on paper at any scale. Where those of two titled
        views run into each other: what to open up between the views. ``room`` is what is open
        already. None if all is well."""
        if self.sheet is None or len(self.titled) < 2:
            return None
        views = self.view_boxes
        full = []
        for view in views:
            mine = [box for at, box in self.beside if self._view_of([at], views) == view]
            full.append((min([view[0], *(b[0] for b in mine)]), min([view[1], *(b[1] for b in mine)]),
                         max([view[2], *(b[2] for b in mine)]), max([view[3], *(b[3] for b in mine)])))
        air = 5 * f
        wanted: tuple[dict, dict] = ({}, {})
        for i, a in enumerate(views):
            for j, b in enumerate(views):
                if a not in self.titled or b not in self.titled:
                    continue
                for axis in (0, 1):
                    other = 1 - axis
                    if a[axis + 2] > b[axis] or not (full[i][other] < full[j][other + 2] + air and full[j][other] < full[i][other + 2] + air):
                        continue                     # b isn't past a, or they pass each other
                    if a[other] >= b[other + 2] or b[other] >= a[other + 2]:
                        continue                     # on a slant: the views beside them decide
                    short = full[i][axis + 2] + air - full[j][axis]
                    if short <= 1e-9 * f:
                        continue
                    gap = self._clear_gap(a[axis + 2], b[axis], axis)
                    if gap is not None:
                        wanted[axis][gap] = max(wanted[axis].get(gap, 0.0), short)
        if not any(wanted):
            return None
        out = []
        for axis in (0, 1):
            open_now = dict(room[axis])
            for (lo, hi), short in wanted[axis].items():
                lo, hi = _before(lo, room[axis]), _before(hi, room[axis])
                where = next((w for w in open_now if lo < w < hi), (lo + hi) / 2)
                open_now[where] = open_now.get(where, 0.0) + math.ceil(short / (5 * f) - 1e-9) * 5 * f
            out.append(sorted(open_now.items()))
        return out[0], out[1]

    def _clear_gap(self, lo: float, hi: float, axis: int):
        """The widest part of lo…hi that no view stands in and nothing is measured across."""
        edges = [lo]
        for v in sorted(self.view_boxes, key=lambda v: v[axis]):
            if v[axis] < hi and v[axis + 2] > lo and not (v[axis] >= hi or v[axis + 2] <= lo):
                edges += [v[axis], v[axis + 2]]
        edges.append(hi)
        gaps, reach = [], lo
        for a, b in zip(edges[1::2], edges[2::2] + [None]):
            if a > reach:
                gaps.append((reach, a))
            reach = max(reach, b if b is not None else hi)
        if not gaps:
            return None
        gap = max(gaps, key=lambda g: g[1] - g[0])
        for _, s in self.dimensions:
            if s.get("type") not in ("radius", "diameter", "angular"):
                along = [p[axis] for p in self._measured(s)]
                if min(along) <= gap[0] + 1e-9 and max(along) >= gap[1] - 1e-9:
                    return None
        return gap

    def _below(self, view, f: float) -> float:
        """How far down a view's dimensions and section arrows reach."""
        rows = [r for side, box, r in self.rows.values() if side == "bottom" and _overlap(box, view)]
        dims = FIRST_ROW_MM + max(rows) * ROW_MM if rows else 0
        return view[1] - (dims + self.past("bottom", view, f)) * f

    def _late_view_title(self, s: dict, th: float, f: float) -> list:
        from .draw import _text, _union, _xy

        attribs = {"layer": self._layer("TEXT")}
        text, size = _text(s, "text").replace("\n", " "), th * 1.35
        if "at" in s:
            x, y = _xy(s, "at")
        else:
            if "at" not in s and _is_point(s.get("under")):
                around = (*s["under"], *s["under"])
            else:
                around = self._around({"around": s["under"]}) if "under" in s else None
            view = self._view_of([((around[0] + around[2]) / 2, (around[1] + around[3]) / 2)], self.view_boxes) if around else (
                _union(self.view_boxes))
            x = (view[0] + view[2]) / 2
            # Below the view's dimensions, and level with the titles of the views beside it.
            y = min(self._below(v, f) for v in self.view_boxes or [view]
                    if v[1] < view[3] and v[3] > view[1]) - 2.4 * th
        wide = self._text_width(text, size)
        under = min((v for v in self.view_boxes if v[0] < x < v[2] and v[1] > y), key=lambda v: v[1], default=None)
        if under:
            self.titled.add(under)
            self.beside.append((((under[0] + under[2]) / 2, (under[1] + under[3]) / 2),
                                (x - wide / 2 - th, y - size * 1.8 - th, x + wide / 2 + th, y)))
        made = [self._sheet_text(text, (x, y), size, "top_center", attribs),
                self.msp.add_line((x - wide / 2 - th * .4, y - size * 1.4), (x + wide / 2 + th * .4, y - size * 1.4),
                                  dxfattribs={**attribs, "lineweight": 50})]
        if self.scale_label:
            made.append(self._sheet_text(f"SCALE {self.scale_label}", (x, y - size * 1.8), th * .75, "top_center", attribs))
        return made

    def _op_north_arrow(self, s: dict) -> list:
        self.late.append((self.step, "north_arrow", s))
        return []

    def _late_north_arrow(self, s: dict, th: float, f: float) -> list:
        from .draw import _xy

        r = 8 * f
        if "at" in s:
            x, y = _xy(s, "at")
        elif self.frame:
            x, y = self.frame[0] + r * 2, self.frame[3] - r * 2.2
        else:
            box = self.so_far()
            x, y = box[2] + r * 2, box[3] - r
        a = math.radians(90 + _number(s, "angle", default=0.0))
        attribs = {"layer": self._layer("TEXT")}

        def Q(along: float, out: float) -> tuple[float, float]:
            return x + r * (along * math.cos(a) + out * math.sin(a)), y + r * (along * math.sin(a) - out * math.cos(a))

        return [self.msp.add_circle((x, y), r, dxfattribs=attribs),
                self.msp.add_solid([Q(1, 0), Q(-.72, -.55), Q(-.4, 0)], dxfattribs=attribs),
                self.msp.add_lwpolyline([Q(1, 0), Q(-.4, 0), Q(-.72, .55)], close=True, dxfattribs=attribs),
                self._sheet_text("N", Q(1.42, 0), th * 1.2, "middle_center", attribs)]

    def _op_scale_bar(self, s: dict) -> list:
        self.late.append((self.step, "scale_bar", s))
        return []

    def _late_scale_bar(self, s: dict, th: float, f: float) -> list:
        from .draw import _xy

        size = 12 * f                                # each of its four parts: a round number near 12 mm
        ten = 10 ** math.floor(math.log10(size))
        step = min((m * ten for m in (1, 2, 2.5, 5, 10)), key=lambda v: abs(math.log(v / size)))
        height = 1.8 * f
        unit = {"ft": "'", "in": "\""}.get(self.units, f" {self.units}")
        shown, label = step, unit
        if self.units == "mm" and step >= 250:                  # people read plans in metres
            shown, label = step / 1000, " m"
        if "at" in s:
            x, y = _xy(s, "at")
        elif self.frame:
            x, y = self.scale_bar_at
        else:
            box = self.so_far()
            x, y = box[0], box[1] - 4 * th
        attribs = {"layer": self._layer("TEXT"), "lineweight": 18}
        made = [self.msp.add_lwpolyline([(x, y), (x + 4 * step, y), (x + 4 * step, y + height), (x, y + height)], close=True,
                                        dxfattribs=attribs)]
        for k in (0, 2):
            made.append(self.msp.add_solid([(x + k * step, y), (x + (k + 1) * step, y), (x + k * step, y + height),
                                            (x + (k + 1) * step, y + height)], dxfattribs=attribs))
        for k in range(5):
            made.append(self._sheet_text(_trim(shown * k) + (label if k == 4 else ""), (x + k * step, y + height + th * .3),
                                         th * .65, "bottom_center", attribs))
        return made

    # ── shared ────────────────────────────────────────────────────────────────

    def _everything(self) -> list:
        return [e for i in sorted(self.made) for e in self.made[i]]

    def so_far(self) -> tuple[float, float, float, float]:
        from .draw import _extents

        return _extents(self._everything()) or (0.0, 0.0, 0.0, 0.0)


# ── geometry ──────────────────────────────────────────────────────────────────

def _crosses(p, q, box) -> bool:
    """Whether the line p→q passes through a box."""
    t0, t1 = 0.0, 1.0
    for a, d, lo, hi in ((p[0], q[0] - p[0], box[0], box[2]), (p[1], q[1] - p[1], box[1], box[3])):
        if abs(d) < 1e-12:
            if not lo <= a <= hi:
                return False
            continue
        a0, a1 = sorted(((lo - a) / d, (hi - a) / d))
        t0, t1 = max(t0, a0), min(t1, a1)
    return t0 <= t1


# ── room between the views of a sheet ─────────────────────────────────────────


def spread(steps: list, room: tuple[list, list]) -> list:
    """A recipe's steps with the views moved apart. ``room`` is what to open up across and up the
    drawing: (where, how much), each in a gap between views, so no shape is stretched."""
    if not any(room):
        return steps

    def move(v: float, axis: int) -> float:
        return v + sum(much for where, much in room[axis] if where < v)

    def point(p):
        return [move(p[0], 0), move(p[1], 1)] if _is_point(p) else p

    def step(s):
        if not isinstance(s, dict):
            return s
        s = dict(s)
        for key in ("from", "to", "through", "center", "corner", "at", "under"):
            if key in s:
                s[key] = point(s[key])
        if isinstance(s.get("points"), list):
            s["points"] = [step(p) if isinstance(p, dict) else point(p) for p in s["points"]]
        for key in ("holes", "openings"):
            if isinstance(s.get(key), list):
                s[key] = [step(h) for h in s[key]]
        pattern, mirror = s.get("pattern"), s.get("mirror")
        if isinstance(pattern, dict) and pattern.get("type") == "polar":
            s["pattern"] = {**pattern, "center": point(pattern.get("center", [0.0, 0.0]))}
        if isinstance(mirror, dict):
            s["mirror"] = {k: move(v, "xy".index(k)) if k in ("x", "y") and isinstance(v, (int, float)) else v
                           for k, v in mirror.items()}
        return s

    return [step(s) for s in steps]


def _before(v: float, room: list) -> float:
    """Where a coordinate was before ``room`` was opened up."""
    moved = 0.0
    for where, much in sorted(room):
        if v - moved > where + much / 2:
            moved += much
    return v - moved


def _is_point(v) -> bool:
    return isinstance(v, list) and len(v) == 2 and all(isinstance(n, (int, float)) and not isinstance(n, bool) for n in v)


def _trim(v: float) -> str:
    return f"{v:.3f}".rstrip("0").rstrip(".")


def _overlap(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _inside(p, loops: list, eps: float):
    """True inside an area drawn as loops (even-odd), False outside, None on its edge."""
    x, y = p
    inside = False
    for loop in loops:
        for (ax, ay), (bx, by) in zip(loop, loop[1:] + loop[:1]):
            length = math.hypot(bx - ax, by - ay)
            if length < 1e-12:
                continue
            if eps and abs((bx - ax) * (y - ay) - (by - ay) * (x - ax)) / length <= eps:
                t = ((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / length
                if -eps <= t <= length + eps:
                    return None
            if (ay > y) != (by > y) and x < (bx - ax) * (y - ay) / (by - ay) + ax:
                inside = not inside
    return inside


def _outside(a, b, others: list, own: list, eps: float) -> list:
    """The parts of the edge a→b that no other wall covers. Along an edge two walls share, the
    line goes if they lie on either side of it, and stays once if they lie on the same side."""
    length = math.dist(a, b)
    if length < eps:
        return []
    ux, uy = (b[0] - a[0]) / length, (b[1] - a[1]) / length
    stops = {0.0, length}
    for loops, _ in others:
        for loop in loops:
            for c, d in zip(loop, loop[1:] + loop[:1]):
                h0 = -uy * (c[0] - a[0]) + ux * (c[1] - a[1])          # how far each end is off the edge's line
                h1 = -uy * (d[0] - a[0]) + ux * (d[1] - a[1])
                t0, t1 = ux * (c[0] - a[0]) + uy * (c[1] - a[1]), ux * (d[0] - a[0]) + uy * (d[1] - a[1])
                if abs(h0) <= eps:
                    stops.add(t0)
                if abs(h1) <= eps:
                    stops.add(t1)
                if (h0 > eps and h1 < -eps) or (h0 < -eps and h1 > eps):
                    stops.add(t0 + (t1 - t0) * h0 / (h0 - h1))
    marks = sorted(t for t in stops if -eps <= t <= length + eps)
    probe = eps * 1000
    kept: list = []
    for t0, t1 in zip(marks, marks[1:]):
        if t1 - t0 <= eps * 10:
            continue
        m = ((a[0] + ux * (t0 + t1) / 2), (a[1] + uy * (t0 + t1) / 2))
        hidden = False
        for loops, earlier in others:
            where = _inside(m, loops, eps)
            if where is True:
                hidden = True
            elif where is None:
                left = (m[0] - uy * probe, m[1] + ux * probe)
                same_side = bool(_inside(left, loops, 0.0)) == bool(_inside(left, own, 0.0))
                hidden = hidden or not same_side or earlier
            if hidden:
                break
        if not hidden:
            p, q = (a[0] + ux * t0, a[1] + uy * t0), (a[0] + ux * t1, a[1] + uy * t1)
            if kept and math.dist(kept[-1][1], p) <= eps * 10:
                kept[-1] = (kept[-1][0], q)
            else:
                kept.append((p, q))
    if len(kept) == 1 and math.dist(kept[0][0], a) <= eps * 10 and math.dist(kept[0][1], b) <= eps * 10:
        return [(a, b)]
    return kept


def _chains(segments: list, eps: float) -> list[list]:
    """Join segments that follow one another into runs."""
    runs: list[list] = []
    for p, q in segments:
        if runs and math.dist(runs[-1][-1], p) <= eps * 10:
            runs[-1].append(q)
        else:
            runs.append([p, q])
    if len(runs) > 1 and math.dist(runs[-1][-1], runs[0][0]) <= eps * 10:
        runs[0] = runs.pop()[:-1] + runs[0]
    return runs


class _Obstacles:
    """Every line already drawn, to keep new labels clear of them."""

    def __init__(self, entities: list):
        import numpy as np

        self.np = np
        self.lines = np.empty((0, 4))
        self.add(entities)

    def add(self, entities: list) -> None:
        from ezdxf import disassemble

        found = []
        for primitive in disassemble.to_primitives(disassemble.recursive_decompose(entities)):
            if primitive.entity.dxftype() in ("TEXT", "MTEXT", "HATCH") or primitive.path is None:
                continue
            extent = primitive.path.control_vertices()
            size = max((max(v.x for v in extent) - min(v.x for v in extent),
                        max(v.y for v in extent) - min(v.y for v in extent)), default=0) if extent else 0
            pts = list(primitive.path.flattening(max(size / 200, 1e-6)))
            found += [(p.x, p.y, q.x, q.y) for p, q in zip(pts, pts[1:])]
        if found:
            self.lines = self.np.vstack([self.lines, self.np.array(found)])

    def on_circle(self, center, radius: float, p) -> bool:
        """Whether the circle (or arc) about ``center`` is drawn at the point ``p`` of it."""
        np = self.np
        if not len(self.lines):
            return False
        ax, ay, bx, by = self.lines.T
        tol = radius * 0.01
        round_ = (np.abs(np.hypot(ax - center[0], ay - center[1]) - radius) < tol) & (
            np.abs(np.hypot(bx - center[0], by - center[1]) - radius) < tol)
        length = np.hypot(bx - ax, by - ay)
        near = np.hypot(ax - p[0], ay - p[1]) + np.hypot(bx - p[0], by - p[1])
        return bool(np.any(round_ & (near < length * 1.02 + tol)))

    def in_box(self, box) -> int:
        """How many lines pass through a box."""
        np, (x0, y0, x1, y1) = self.np, box
        if not len(self.lines):
            return 0
        ax, ay, bx, by = self.lines.T
        dx, dy = bx - ax, by - ay
        t0, t1 = np.zeros(len(ax)), np.ones(len(ax))
        with np.errstate(divide="ignore", invalid="ignore"):
            for d, lo, hi in ((dx, x0 - ax, x1 - ax), (dy, y0 - ay, y1 - ay)):
                still = np.abs(d) < 1e-12
                a, b = np.where(still, np.where((lo <= 0) & (hi >= 0), -np.inf, np.inf), lo / d), np.where(
                    still, np.where((lo <= 0) & (hi >= 0), np.inf, -np.inf), hi / d)
                t0, t1 = np.maximum(t0, np.minimum(a, b)), np.minimum(t1, np.maximum(a, b))
                t1 = np.where(still & ~((lo <= 0) & (hi >= 0)), -1.0, t1)
        return int(np.count_nonzero(t0 <= t1))

    def crossing(self, p, q) -> int:
        """How many lines the line p→q crosses."""
        np = self.np
        if not len(self.lines):
            return 0
        ax, ay, bx, by = self.lines.T

        def side(x, y):
            return (q[0] - p[0]) * (y - p[1]) - (q[1] - p[1]) * (x - p[0])

        def other(x, y):
            return (bx - ax) * (y - ay) - (by - ay) * (x - ax)

        return int(np.count_nonzero((side(ax, ay) * side(bx, by) < 0) & (other(*p) * other(*q) < 0)))
