"""What makes a drawing look drafted: the conventions ``draw.py`` draws with.

``layer_look`` gives a layer its usual pen, colour and line type from its name. ``Drafting`` is
the part of the recipe drawer that works out what a drafter would: where dimensions and hole
callouts go, how walls meet and what stands in their openings, plan symbols at their real size,
and the titles of views and the room between them. Sizes named *_MM are on paper.
"""

from __future__ import annotations

import math
import re
from typing import NamedTuple

from .build import RecipeError, _number

ROOM_MM = 150.0            # between two views there is room for anything that goes with them
SECTION_MM = 10.0          # the arrow and letter at the end of a section line
FIRST_ROW_MM, ROW_MM = 11.0, 8.5          # dimension rows: from the shape, and between rows
STAGGER_MM = 5.5           # more, past a row with numbers on both sides of its line
CROSSED = 2.5              # how much worse it is to cross a dimension or a leader than a line of the part
TITLE = 1.35               # the size of a view's title, next to the drawing's text
BALLOON = 1.5              # the radius of the ring round an item number, in text heights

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
    (r"^GRID|GRID.?LINE", {"color": 8, "linetype": "center", "lineweight": 0.18}),
    (r"LEVEL|DATUM", {"color": 8, "linetype": "dashed", "lineweight": 0.18}),
    (r"SYMBOL", {"color": 7, "lineweight": 0.25}),
    (r"^BREAK", {"color": 7, "lineweight": 0.18}),
    (r"SIDING|CLADDING|BOARD|SHINGLE|TILE|ROOFING|BRICKWORK|INSULATION", {"color": 8, "lineweight": 0.13}),
    (r"FOOTING|FOUNDATION", {"color": 7, "linetype": "hidden", "lineweight": 0.35}),
    (r"BEAM|JOIST|RAFTER|TRUSS|FRAMING|STRUCT|COLUMN", {"color": 7, "lineweight": 0.35}),
    (r"ELECTR|POWER|LIGHTING|SOCKET|SWITCH", {"color": 7, "lineweight": 0.35}),
    (r"CIRCUIT|WIRING", {"color": 7, "linetype": "dashed", "lineweight": 0.18}),
    (r"GROUND|GRADE", {"color": 7, "lineweight": 0.7}),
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
            return dict(look)                   # the caller's own, to change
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
IMPERIAL_SCALES = [(1, 2, "6\" = 1'-0\""), (1, 4, "3\" = 1'-0\""), (1, 6, "2\" = 1'-0\""), (1, 8, "1 1/2\" = 1'-0\""), (1, 12, "1\" = 1'-0\""),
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
    cost: float = 0.0                           # what is wrong with it: nothing, up to about 2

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
                                  text.replace("<>", _trim(hole)), False, None))
        return made

    def _op_section_line(self, s: dict) -> list:
        from .draw import _dist, _xy

        a, b = _xy(s, "from"), _xy(s, "to")
        if _dist(a, b) < 1e-6:
            raise RecipeError("\"from\" and \"to\" are the same point")
        looking = s.get("looking")
        if looking is not None and SIDES.get(str(looking).lower()) is None:
            raise RecipeError("\"looking\" must be \"up\", \"down\", \"left\" or \"right\"")
        self._refers_to(s)
        self.late.append((self.step, "section_line", s))
        if "sheet" in s:
            return []
        return [self.msp.add_line(a, b, dxfattribs={"layer": self._layer("SECTION"), "lineweight": 18})]

    def _late_section_line(self, s: dict, th: float, f: float) -> list:
        """The thick ends, arrows and letters of a cutting line, sized to the drawing."""
        from .draw import _xy

        if "sheet" in s:
            return self.section_bubbles(s, th, f)
        a, b = _xy(s, "from"), _xy(s, "to")
        length = math.dist(a, b)
        u = ((b[0] - a[0]) / length, (b[1] - a[1]) / length)
        normal = self._looking(s, u)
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

    @staticmethod
    def _looking(s: dict, u) -> tuple[float, float]:
        """Which way a section along ``u`` looks: square to the line, on the side asked for."""
        normal = (-u[1], u[0])
        want = {"top": (0, 1), "bottom": (0, -1), "left": (-1, 0), "right": (1, 0)}.get(
            SIDES.get(str(s.get("looking") or ("up" if abs(u[0]) > abs(u[1]) else "left")).lower()))
        return (-normal[0], -normal[1]) if normal[0] * want[0] + normal[1] * want[1] < 0 else normal

    # ── dimensions that place themselves ──────────────────────────────────────

    def views(self, geometry: list, span: float) -> list[tuple[float, float, float, float]]:
        """The separate views in a drawing: shapes close to one another belong together, unless
        each has a title of its own."""
        titled = []
        for _, op, s in self.late:
            if op == "view_title" and "under" in s:
                box = self._put_under(s)
                titled.append(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2))
        first = None
        for part in (0.04, 0.015, 0.005, 0.001):
            groups = self._clusters(geometry, span * part)
            first = first or groups
            under = [g for g in groups for p in titled if g[0] <= p[0] <= g[2] and g[1] <= p[1] <= g[3]]
            if len(set(under)) == len(under):
                return groups
        return first

    @staticmethod
    def _clusters(geometry: list, gap: float) -> list[tuple[float, float, float, float]]:
        from .draw import _extents, _union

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

    def plan_dimensions(self, views: list, guess) -> None:
        """Give every dimension without an "offset" a side of its view and a row there: the
        shortest nearest the shape, chains in one row and inside the overall size (two chains over
        the same length in the order given), none crossing another. One that is to stand "around" a
        shape does so where there is nothing else there, and otherwise outside the whole view.
        ``guess`` gives the drawing units that a paper millimetre will be, more or less."""
        rows: dict[tuple, list[list[tuple[float, float]]]] = {}
        waiting, chains = [], {}
        for i, s in self.dimensions:
            if not self._places_itself(s):
                continue
            points = self._guarded(i, s, lambda s=s: self._measured(s))
            x = (min(p[0] for p in points), max(p[0] for p in points))
            y = (min(p[1] for p in points), max(p[1] for p in points))
            view = self._view_of(points, views)
            box = self._guarded(i, s, lambda s=s: self._around(s)) or view
            side = SIDES.get(str(s.get("side", "")).lower())
            if side is None:
                wide = s.get("type") == "horizontal" or (s.get("type") != "vertical" and x[1] - x[0] >= y[1] - y[0])
                middle = (sum(y) / 2, (box[1] + box[3]) / 2) if wide else (sum(x) / 2, (box[0] + box[2]) / 2)
                side = ("top" if middle[0] > middle[1] + 1e-9 else "bottom") if wide else (
                    "left" if middle[0] < middle[1] - 1e-9 else "right")
            lo, hi = x if side in ("top", "bottom") else y
            if box not in views:
                depth = FIRST_ROW_MM * guess()
                a, b = {"top": (box[3], box[3] + depth), "bottom": (box[1] - depth, box[1]),
                        "left": (box[0] - depth, box[0]), "right": (box[2], box[2] + depth)}[side]
                air = (b - a) * .05
                if self._something_in(_span(0 if side in ("top", "bottom") else 1, min(lo, hi) + air, max(lo, hi) - air, a + air, b - air)):
                    box = view
            stops = sorted(p[0] if side in ("top", "bottom") else p[1] for p in points)
            longest = max(b - a for a, b in zip(stops, stops[1:]))
            same = (side, box, round(lo, 6), round(hi, 6)) if len(points) > 2 else i
            chains[same] = min(longest, chains.get(same, longest))
            waiting.append((same, len(points) == 2, i, side, box, lo, hi))
        for _, _, i, side, box, lo, hi in sorted(waiting, key=lambda w: (round(chains[w[0]], 9), *w[1:3])):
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
        """The box of what a dimension is asked to stand next to: steps by their "id", or a whole
        view by the "id", the text or the number of its title."""
        from .draw import _union

        names = s.get("around")
        if names is None:
            return None
        boxes = [self._shape(name) or self._titled_view(name) for name in (names if isinstance(names, list) else [names])]
        if None in boxes or not boxes:
            raise RecipeError(f"no shape has the \"id\" {', '.join(map(repr, names if isinstance(names, list) else [names]))}, "
                              "and no view a title like that")
        return _union(boxes)

    def _shape(self, name):
        """The box of the steps with an "id"."""
        from .draw import _extents

        return _extents([e for i, op in self.ops.items() if op.get("id") == name and op["op"] != "view_title"
                         for e in self.made.get(i, []) if e.dxftype() not in ("TEXT", "MTEXT")])

    def _titled_view(self, name):
        """The view whose title goes by a name, once the views are known."""
        for _, op, s in self.late:
            if op != "view_title" or not self.view_boxes:
                continue
            if name == s.get("id") or _same_words(name, s["text"]) or "number" in s and _same_words(name, s["number"]):
                return self._view_under(s)
        return None

    def _view_under(self, s: dict):
        """The view a title belongs to: the one with the shape or the point it is put "under", the
        nearest above where it stands, or all there is."""
        from .draw import _union

        if "under" in s:
            around = self._put_under(s)
            return self._view_of([((around[0] + around[2]) / 2, (around[1] + around[3]) / 2)], self.view_boxes)
        if "at" in s:
            x, y = s["at"]
            over = [v for v in self.view_boxes if v[1] >= y and v[0] <= x <= v[2]]
            return min(over, key=lambda v: v[1]) if over else self._view_of([s["at"]], self.view_boxes)
        return _union(self.view_boxes)

    def _put_under(self, s: dict) -> tuple[float, float, float, float]:
        """What a title is put "under": a point, or the box of one or more shapes."""
        from .draw import _union

        if _is_point(s["under"]):
            return (*s["under"], *s["under"])
        names = s["under"] if isinstance(s["under"], list) else [s["under"]]
        boxes = [box for box in map(self._shape, names) if box]
        if not boxes:
            raise RecipeError(f"no shape has the \"id\" {', '.join(map(repr, names))}")
        return _union(boxes)

    def _something_in(self, box) -> bool:
        """Whether a place in the drawing is taken by a shape, or lies inside a hatched one."""
        if self.shapes is None:
            axes = {id(e) for e in self.axes}
            self.shapes = (_Obstacles([e for i, op in self.ops.items() if op["op"] not in ("text", "section_line", "detail_mark")
                                       for e in self.made.get(i, []) if id(e) not in axes]),
                           [loops for i in self.made for e in self.made[i] if e.dxftype() == "HATCH" for loops in [_outline(e)]])
        lines, hatched = self.shapes
        middle = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        return bool(lines.in_box(box)) or any(_inside(middle, loops, 0.0) for loops in hatched)

    @staticmethod
    def _view_of(points: list, views: list):
        px, py = sum(p[0] for p in points) / len(points), sum(p[1] for p in points) / len(points)

        def away(v) -> float:
            return max(v[0] - px, px - v[2], 0) + max(v[1] - py, py - v[3], 0)

        return min(views, key=away) if views else (*points[0], *points[-1])

    def row_offset(self, i: int, f: float) -> tuple[str, float]:
        """The side and the coordinate of a planned dimension's line."""
        side, box, row = self.rows[i]
        # Chains with sizes too short for their numbers print some of them on the far side of the line.
        beyond = {self.rows[j][2] for j, s in self.dimensions if j in self.rows and self.rows[j][:2] == (side, box)
                  and self.rows[j][2] < row and self._crowded(j, s, f)}
        reach = (FIRST_ROW_MM + row * ROW_MM + len(beyond) * STAGGER_MM + self.past(side, box, f)) * f
        return side, {"top": box[3] + reach, "bottom": box[1] - reach, "left": box[0] - reach, "right": box[2] + reach}[side]

    def _crowded(self, i: int, s: dict, f: float) -> bool:
        """Whether two sizes next to each other in a chain are too short for their numbers."""
        points = self._measured(s)
        if len(points) < 3:
            return False
        k = 0 if self.rows[i][0] in ("top", "bottom") else 1
        stops = sorted(p[k] for p in points)
        th = self.text_height
        tight = [self._text_width(feet_and_inches(b - a) if self.units == "ft" else _trim(round(b - a)), th) > b - a - th / 2
                 for a, b in zip(stops, stops[1:])]
        return any(a and b for a, b in zip(tight, tight[1:]))

    def past(self, side: str, box, f: float) -> float:
        """Paper millimetres taken on a side of a view before its dimensions start: by the arrows
        of a section line, or by the tags outside doors and windows."""
        from .draw import _xy

        upright = side in ("top", "bottom")
        for _, op, s in self.late:
            if op != "section_line" or "sheet" in s:
                continue
            a, b = _xy(s, "from"), _xy(s, "to")
            across = 0 if upright else 1
            low, high = sorted((a[1 - across], b[1 - across]))
            if high - low > abs(a[across] - b[across]) and box[across] <= a[across] <= box[across + 2] and (
                    low < box[3 - across] and high > box[1 - across]):              # through this view, not one above or beside it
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

    def _look_round(self) -> None:
        """Take in what is drawn already, before anything looks for a place among it."""
        if self.obstacles is None:
            self.obstacles = _Obstacles()
            for i in sorted(self.made):
                self.obstacles.add(self.made[i], CROSSED if self.ops[i]["op"] in ("dimension", "leader") else 1.0)
            self.taken = [box for _, _, box in self._labels()]

    def find_room(self, at, radius, text: str, th: float, angle: float | None = None, size=None,
                  inside: float = 1.5, side: str | None = None, solid: float = 0.0, hung: tuple[float, float] = (0.0, 0.0),
                  rise: float = 0.0) -> Spot:
        """Where a leader from a circle (or a point) and its text, or anything of a ``size``, fit
        best: near, clear of other labels, and crossing as little as possible. ``radius`` can be a
        function that gives how far the edge is in a direction, for what isn't round. ``angle`` is
        the direction to prefer, ``side`` the one to keep to; ``inside`` is what it costs to stand
        within the view, and ``solid`` in the part itself or with a leader through that. ``hung`` is
        the room to keep below it for what will hang there: how wide, and how far down; ``rise`` that
        above it for what will stand there."""
        self._look_round()
        rows = text.split("\n")
        w, h = size or (max(self._text_width(r, th) for r in rows), th * (1.0 + 1.6 * (len(rows) - 1)))
        view = self._view_of([at], self.view_boxes)
        touched = [] if radius else self.obstacles.through(at, th * .3)
        best = None
        around = (45, 135, -45, -135, 30, 150, 60, 120, -30, -150, -60, -120)
        if side:
            towards = {"right": 0, "top": 90, "left": 180, "bottom": -90}[side]
            around = [d for d in around if abs((d - towards + 180) % 360 - 180) <= 60]
        for degrees in around if angle is None else (angle, *around):
            a = math.radians(degrees)
            ux, uy = math.cos(a), math.sin(a)
            right = ux > 0
            out = radius(ux, uy) if callable(radius) else radius
            tip = (at[0] + ux * out, at[1] + uy * out)
            # On a rounded corner only part of the circle is there to point at.
            against = 0 if angle is None else 0.015 * abs((degrees - angle + 180) % 360 - 180)
            against += 30 if out and not callable(radius) and not self.obstacles.on_circle(at, out, tip) else 0
            # A leader that all but runs along the line it points at can't be told from it.
            slant = min((abs((degrees - line + 90) % 180 - 90) for line in touched), default=90)
            against += 5 * max(0.0, 1 - slant / 28)
            # Just outside the circle, or far enough to be clear of the whole view.
            clear = max(((view[2] if right else view[0]) - at[0]) / ux, 0.0) + 2 * th if abs(ux) > .1 else out
            clear_up = max(((view[3] if uy > 0 else view[1]) - at[1]) / uy, 0.0) + 2 * th if abs(uy) > .1 else out
            for reach in (out + 2.5 * th, out + 4 * th, out + 6 * th, out + 9 * th, clear, clear_up,
                          clear + 5 * th, clear_up + 5 * th):
                elbow = (at[0] + ux * reach, at[1] + uy * reach)
                land = (elbow[0] + (1 if right else -1) * th, elbow[1])
                x0 = land[0] + th * .4 if right else land[0] - th * .4 - w
                box = (x0, land[1] - h / 2, x0 + w, land[1] + h / 2)
                all_of_it = (min(x0, x0 + w - hung[0]) if not right else x0, box[1] - hung[1],
                             max(x0 + w, x0 + hung[0]) if right else x0 + w, box[3] + rise)
                grown = (all_of_it[0] - th * .4, all_of_it[1] - th * .5, all_of_it[2] + th * .4, all_of_it[3] + th * .5)
                # Sizes read best outside the part.
                on_part = view[0] < (box[0] + box[2]) / 2 < view[2] and view[1] < land[1] < view[3]
                struck = sum(1 for b in self.taken if _crosses(tip, elbow, b) or _crosses(elbow, land, b))
                cost = (against + inside * on_part + 8 * struck + (reach - out) / th * 0.25 + 12 * sum(1 for b in self.taken if _overlap(grown, b))
                        + 5 * min(self.obstacles.weight_in(grown), 4)
                        + 1.2 * (self.obstacles.crossing(tip, elbow) + self.obstacles.crossing(elbow, (box[0] if right else box[2], land[1]))))
                if solid and (best is None or cost < best[0] - 1e-9):
                    middle = ((all_of_it[0] + all_of_it[2]) / 2, (all_of_it[1] + all_of_it[3]) / 2)
                    ways = [(tip[0] + (elbow[0] - tip[0]) * t, tip[1] + (elbow[1] - tip[1]) * t) for t in (.4, .7, 1.0)]
                    # It comes to the surface from outside: not through the metal.
                    cost += solid * (1.5 * self._in_material(middle) + sum(self._in_material(p) for p in ways) / 2
                                     + 2 * self._in_material((tip[0] + ux * th * .4, tip[1] + uy * th * .4)))
                if best is None or cost < best[0] - 1e-9:
                    best = (cost, Spot(tip, elbow, land, box, right, cost), all_of_it)
        self.taken.append(best[2])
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
        from .draw import _union

        # A number that a parts list on the drawing explains is an item: it goes in a ring.
        items = self.items | item_numbers(s for _, op, s in self.late if op == "table")
        rings, words = [], []
        for i, at, radius, text, balloon, side in self.callouts:
            text = re.sub(r"\s*\n\s*", "\n", text.strip())
            if balloon or balloon is None and text in items:
                rings.append((i, at, text, side))
            else:
                words.append((i, at, radius, text, side))
        self._balloons(rings, th)
        for i, at, radius, text, side in words:
            spot = self.find_room(at, radius, text, th, side=side)
            for share in (.6, .42) if "\n" not in text and len(text) > 24 else ():
                if spot.cost > 3:               # on more lines there may be room for it closer by
                    lines = "\n".join(self._wrapped(text.replace("\n", " "), self._text_width(text.replace("\n", " "), th) * share, th))
                    other = self.find_room(at, radius, lines, th, side=side)
                    if other.cost < spot.cost - 1:
                        self.taken.remove(spot.box)
                        spot, text = other, lines
                    else:
                        self.taken.remove(other.box)
            attribs = {"layer": self._layer("DIMENSIONS")}
            made = self._arrow_line(spot.tip, spot.elbow, th * 0.95, attribs)
            made.append(self.msp.add_line(spot.elbow, spot.land, dxfattribs=attribs))
            made.append(self._add_text(text, (spot.land[0] + (th * .4 if spot.right else -th * .4), spot.land[1]), th,
                                       "middle_left" if spot.right else "middle_right", 0.0, attribs))
            self.explicit_text.pop()                     # a height of our own, not the recipe's
            self.made[i] = self.made.get(i, []) + made
            self.obstacles.add(made[:1] + made[2:3], CROSSED)
            self.beside.append((at, _union([spot.box, (*spot.elbow, *spot.elbow)])))

    def _balloons(self, rings: list, th: float) -> None:
        """Item numbers in rings: in line with one another along the sides of their view, so that
        they can be found at a glance."""
        for view in dict.fromkeys(self._view_of([at], self.view_boxes) for _, at, *_ in rings):
            mine = [ring for ring in rings if self._view_of([ring[1]], self.view_boxes) == view]
            places = self._lined_up([(at, side) for _, at, _, side in mine], view, th) if len(mine) > 1 else [None]
            for (i, at, text, side), c in zip(mine, places):
                self.made[i] = self.made.get(i, []) + self._balloon(at, text, th, c, side)
                self.beside.append((at, self.taken[-1]))

    def _lined_up(self, rings: list, view, th: float) -> list:
        """The middles of the rings of some balloons, each a point and perhaps a side to keep to: on
        whichever sides of the view their lines get to them best, in the order of what they point at,
        so that no two lines cross."""
        from .draw import _union
        from .marks import _apart

        self._look_round()
        points, wanted = [at for at, _ in rings], [side for _, side in rings]
        r = BALLOON * th
        full = _union([view, *(box for at, box in self.beside if self._view_of([at], self.view_boxes) == view)])
        lines = {"left": full[0] - r - 1.2 * th, "right": full[2] + r + 1.2 * th, "top": full[3] + r + 1.2 * th, "bottom": full[1] - r - 1.2 * th}
        sharing = [(side,) for side in ("top", "right", "left", "bottom")] + [("left", "right"), ("top", "bottom"), ("top", "right"),
                                                                               ("top", "left"), ("left", "right", "top")]
        best = None
        for sides in sharing:
            places: dict[int, tuple] = {}
            near = [given or min(sides, key=lambda side: abs(p[1 if side in ("top", "bottom") else 0] - lines[side])) for p, given in zip(points, wanted)]
            for side in dict.fromkeys(near):
                along = 0 if side in ("top", "bottom") else 1
                row = sorted((k for k, s in enumerate(near) if s == side), key=lambda k: (points[k][along], points[k][1 - along]))
                for k, v in zip(row, _apart([points[k][along] for k in row], 2.8 * r)):
                    places[k] = (v, lines[side]) if along == 0 else (lines[side], v)
                for _ in row:                   # of two points one behind the other, the order is as their lines fall
                    for j, k in zip(row, row[1:]):
                        if _meet(points[j], places[j], points[k], places[k]):
                            places[j], places[k] = places[k], places[j]
                    row.sort(key=lambda k: places[k][along])
            cost = 2.5 * (len(sides) - 1) + (1.0 if "bottom" in sides else 0.0)          # titles stand at the bottom
            for k, c in places.items():
                at = points[k]
                box = (c[0] - r * 1.1, c[1] - r * 1.1, c[0] + r * 1.1, c[1] + r * 1.1)
                cost += (math.dist(at, c) / th * .12 + 1.2 * self.obstacles.crossing(at, c) + 8 * sum(1 for b in self.taken if _crosses(at, c, b))
                         + 12 * sum(1 for b in self.taken if _overlap(box, b)) + 5 * min(self.obstacles.in_box(box), 4))
                cost += sum(6 for j, d in places.items() if j < k and _meet(at, c, points[j], d))
            if best is None or cost < best[0] - 1e-9:
                best = (cost, places)
        return [best[1][k] for k in range(len(points))]

    def _balloon(self, at, text: str, th: float, c=None, side: str | None = None) -> list:
        """An item number in a ring, at ``c`` or outside the part, on a ``side`` if one is given, with a line to it that ends in a
        dot, or in an arrow where it points at an edge."""
        r = BALLOON * th
        if c is None:
            c = self.find_room(at, 0.0, "", th, size=(2 * r, 2 * r), inside=8.0, side=side).middle
        else:
            self.taken.append((c[0] - r, c[1] - r, c[0] + r, c[1] + r))
        away = math.dist(c, at)
        rim = (c[0] + (at[0] - c[0]) * r / away, c[1] + (at[1] - c[1]) * r / away)
        line, dot = {"layer": self._layer("DIMENSIONS")}, th * .22
        if self.obstacles.in_box((at[0] - dot, at[1] - dot, at[0] + dot, at[1] + dot)):
            made = self._arrow_line(at, rim, th * 0.95, line)
        else:
            end = self.msp.add_hatch(color=256, dxfattribs=line)
            end.paths.add_polyline_path([(at[0] - dot, at[1], 1), (at[0] + dot, at[1], 1)], is_closed=True)
            made = [self.msp.add_line(at, rim, dxfattribs=line), end]
        self.obstacles.add(made[:1], CROSSED)
        return [*made, self.msp.add_circle(c, r, dxfattribs=line),
                self._fitted(text, c, r * 1.4, th, {"layer": self._layer("TEXT")})]

    def place_numbers(self, th: float) -> None:
        """Give the number of every level and upright dimension a clear spot. One too wide for its
        dimension goes past the end of it, over a run of the dimension line; between neighbours that
        leave no room there it goes beyond the tips of the extension lines, further out if it must,
        with a line to the dimension it belongs to."""
        from .draw import _dimension_texts, _text_box

        linear = []                             # (dimension, the way it runs, its number's box, its ends)
        for i, e in self._linear():
            k = {0: 0, 90: 1}.get(round(e.dxf.angle, 6))
            texts = _dimension_texts(self.doc, e) if k is not None else []
            box = _text_box(texts[0]) if texts else None
            if box is not None:
                linear.append((i, e, k, box, sorted((e.dxf.defpoint2[k], e.dxf.defpoint3[k]))))
        if not linear:
            return
        air = th * .25
        wide = [d for d in linear if d[3][d[2] + 2] - d[3][d[2]] > d[4][1] - d[4][0] - 2 * air]
        if not wide:
            return
        others = [box for step, _, box in self._labels() if self.ops.get(step, {}).get("op") != "dimension"]
        boxes = {id(e): box for _, e, _, box, _ in linear}
        lines = _Obstacles(self._everything())
        for i, e, k, box, ends in wide:
            taken = others + [b for key, b in boxes.items() if key != id(e)]
            runs = [(d[4], d[1].dxf.defpoint[1 - k]) for d in linear if d[2] == k and d[1] is not e]
            boxes[id(e)] = self._beside_its_line(e, k, box, ends, taken, runs, lines, th) or box
            self.settled.add(id(e))

    def _beside_its_line(self, dimension, k: int, box, ends: list, taken: list, runs: list, lines, th: float):
        """Move the number of a dimension that is too short for it; its new box, or None if there is
        no better place. ``k`` is the way the dimension runs, ``runs`` the ends and the height of the
        others along the same way."""
        from .draw import _dimension_texts

        o = 1 - k
        at = dimension.dxf.defpoint[o]
        long, tall = box[k + 2] - box[k], box[o + 2] - box[o]
        middle = (ends[0] + ends[1]) / 2
        # The shape lies to one side of the line; out is the other.
        out = 1 if at >= (dimension.dxf.defpoint2[o] + dimension.dxf.defpoint3[o]) / 2 else -1
        outside = [b for b in (_reach(line, k) for line in self._lines_of(dimension)) if b]
        tail = max([th * 1.4, *(ends[0] - b[0] for b in outside), *(b[1] - ends[1] for b in outside)])
        up = (box[o] + box[o + 2]) / 2 - at          # from the line to the middle of a number over it
        spots = []                              # (what it costs, middle along, middle across, with a shelf)
        for way in (1, -1):
            for further in (0.0, 1.5, 3.0):
                start = (ends[1] if way > 0 else ends[0]) + way * (tail + further * th)
                spots.append((further * .4 + (0 if way > 0 else .1), start + way * long / 2, at + up, True))
        for row in (0, 1):
            for shift in (0.0, .5, -.5, 1.0, -1.0, 1.6, -1.6):
                spots.append((1.2 + 1.5 * row + 3.2 * abs(shift), middle + shift * max(long, th * 2),
                              at + out * (th * .8 + tall / 2 + row * th * 1.4), False))
        best = None
        for cost, along, across, shelf in spots:
            new = _span(k, along - long / 2, along + long / 2, across - tall / 2, across + tall / 2)
            near = _grown(new, th * .25)
            cost += 10 * sum(1 for b in taken if _overlap(near, b)) + 4 * min(lines.in_box(near), 4)
            if shelf:
                lo, hi = sorted((middle, along + (long / 2 if along > middle else -long / 2)))
                cost += 10 * sum(1 for (a, b), level in runs if abs(level - at) < th * 1.5 and a < hi - 1e-9 and b > lo + 1e-9
                                 and not (a <= ends[0] + 1e-9 and b >= ends[1] - 1e-9 and abs(level - at) > th * .1))
                cost += 3 * lines.in_box(_span(k, *((ends[1] + tail + th * .1, hi) if along > middle else (lo, ends[0] - tail - th * .1)), at, at))
            if best is None or cost < best[0] - 1e-9:
                best = (cost, along, across, shelf, new)
        _, along, across, shelf, new = best
        block = self.doc.blocks.get(dimension.dxf.geometry)
        point = (along, across) if k == 0 else (across, along)
        for text in _dimension_texts(self.doc, dimension):
            text.dxf.insert = (*point, 0)
            text.dxf.attachment_point = 5
        look = {"layer": dimension.dxf.layer, **({"color": dimension.dxf.color} if dimension.dxf.hasattr("color") else {})}
        line = None
        if shelf:
            far = new[k + 2] if along > middle else new[k]
            line = ((ends[1] if along > middle else ends[0]), at), (far, at)
        elif abs(along - middle) > long * .4 or abs(across - at) > tall / 2 + th:
            near = at + out * (abs(across - at) - tall / 2 - th * .1)
            line = (middle, at), (min(max(middle, new[k]), new[k + 2]), near)
        if line:
            a, b = (line if k == 0 else (p[::-1] for p in line))
            block.add_line(a, b, dxfattribs=look)
        dimension.dxf.text_midpoint = (*point, 0)
        dimension.dxf.dimtype |= 128            # so that a CAD program leaves it there
        return new

    def _linear(self) -> list[tuple]:
        """Every dimension along a line, with its step."""
        return [(i, e) for i, s in self.dimensions if s.get("type") not in ("radius", "diameter", "angular")
                for e in self.made.get(i, []) if e.dxftype() == "DIMENSION"]

    def _lines_of(self, dimension) -> list:
        return list(self.doc.blocks.get(dimension.dxf.geometry).query("LINE"))

    def clear_numbers(self, th: float) -> None:
        """Keep the thin lines of one dimension off the numbers of another, and off other labels: a
        number slides along its own line to where nothing runs through it; where there is no such
        place, the line that would strike it is broken."""
        linear = self._linear()
        lines = []                             # (line, the layout it is in, the step of its own)
        for i, e in linear:
            block = self.doc.blocks.get(e.dxf.geometry)
            a = math.radians(e.dxf.angle)
            for line in block.query("LINE"):
                d = line.dxf.end - line.dxf.start
                if abs(d.x * math.cos(a) + d.y * math.sin(a)) < 1e-3 * d.magnitude:        # not the one with the number
                    lines.append((line, block, None))
        for i, op in self.ops.items():
            if op["op"] in ("section_line", "grid_line"):
                lines += [(e, self.msp, i) for e in self.made.get(i, []) if e.dxftype() == "LINE"]
        # A number gives way to the line of a leader too, but that isn't one to break.
        leaders = [e for i, *_ in self.callouts for e in self.made.get(i, []) if e.dxftype() == "LINE" and e.dxf.layer == "DIMENSIONS"]
        if not lines and not leaders:
            return

        labels = [box for step, _, box in self._labels() if self.ops.get(step, {}).get("op") != "dimension"]
        for _, e in linear:
            k = {0: 0, 90: 1}.get(round(e.dxf.angle, 6))
            if k is not None and id(e) not in self.settled:
                self._slide(e, k, [line for line, *_ in lines] + leaders, labels, th)

        boxes = [box for _, _, box in self._labels()]
        air = th * .25
        grown = [(b[0] - air, b[1] - air, b[2] + air, b[3] + air) for b in boxes]
        for line, layout, i in lines:
            p, q = line.dxf.start, line.dxf.end
            length = math.dist(p, q)
            cuts = sorted(c for c in (_within(p, q, box) for box in grown) if c)
            if not cuts or length < th * .5:
                continue
            kept, at = [], 0.0
            for start, end in [*cuts, (1.0, 1.0)]:
                if (start - at) * length > th * .4:
                    kept.append((at, start))
                at = max(at, end)
            if not kept:
                continue                       # all of it is under the label: leave that to the warning
            for k, (start, end) in enumerate(kept):
                one = line if k == 0 else line.copy()
                if k:
                    layout.add_entity(one)
                    if i is not None:
                        self.made[i].append(one)
                one.dxf.start, one.dxf.end = p.lerp(q, start), p.lerp(q, end)

    def _slide(self, dimension, k: int, lines: list, labels: list, th: float) -> None:
        """Move the number of a level (k = 0) or upright dimension clear of the lines and words across it."""
        from .draw import _dimension_texts, _text_box

        texts = _dimension_texts(self.doc, dimension)
        box = _text_box(texts[0]) if texts else None
        if box is None:
            return
        o, air = 1 - k, th * .3
        half, middle = (box[k + 2] - box[k]) / 2 + air, (box[k] + box[k + 2]) / 2
        ends = sorted((dimension.dxf.defpoint2[k], dimension.dxf.defpoint3[k]))
        if not ends[0] < middle < ends[1]:
            return                             # too long for its place, it stands beside it already
        band = _span(k, *ends, box[o], box[o + 2])
        across = []
        for p, q in ((line.dxf.start, line.dxf.end) for line in lines):
            part = _within(p, q, band)
            if part:
                a, b = sorted(p[k] + t * (q[k] - p[k]) for t in part)
                if ends[0] + th * .01 < b and a < ends[1] - th * .01:              # its own extension lines are at the ends
                    across.append((a, b))
        across += [(b[k], b[k + 2]) for b in labels if b[o] < box[o + 2] and b[o + 2] > box[o] and b[k] < ends[1] and b[k + 2] > ends[0]]
        if not any(a - half < middle < b + half for a, b in across):
            return
        free = [x for a, b in across for x in (a - half * 1.001, b + half * 1.001)]
        free = [x for x in free if ends[0] + half <= x <= ends[1] - half and not any(a - half < x < b + half for a, b in across)]
        if not free:
            return
        by = min(free, key=lambda x: abs(x - middle)) - middle
        move = (by, 0, 0) if k == 0 else (0, by, 0)
        for text in texts:
            text.dxf.insert = text.dxf.insert + move
        dimension.dxf.text_midpoint = dimension.dxf.text_midpoint + move
        dimension.dxf.dimtype |= 128           # so that a CAD program leaves it there

    def clear_hatches(self, th: float) -> None:
        """Leave a gap in a pattern hatch behind every label printed on it, or partly on it."""
        from ezdxf.lldxf import const

        labels = [(b[0] - th * .35, b[1] - th * .35, b[2] + th * .35, b[3] + th * .35) for _, _, b in self._labels()]
        for hatch, *_ in self.hatches:
            loops = _outline(hatch)
            if not loops:
                continue
            xs, ys = [p[0] for loop in loops for p in loop], [p[1] for loop in loops for p in loop]
            whole = (min(xs), min(ys), max(xs), max(ys))
            for box in labels:
                # What each loop has in the box is taken out again, so nothing there is filled.
                for loop in loops if _overlap(box, whole) else ():
                    part = _clipped(loop, box)
                    if len(part) > 2 and abs(_area(part)) > (th * .05) ** 2:
                        hatch.paths.add_polyline_path(part, is_closed=True, flags=const.BOUNDARY_PATH_OUTERMOST)

    # ── titles of views, and the room between them ────────────────────────────

    def _op_view_title(self, s: dict) -> list:
        from .draw import _text, _xy

        _text(s, "text")
        if "at" in s:
            _xy(s, "at")
        if "number" in s and len(_text(s, "number")) > 3:
            raise RecipeError("\"number\" stands in a small bubble beside the title: 3 characters at most")
        self.late.append((self.step, "view_title", s))
        return []

    def more_room(self, room: tuple[list, list], f: float) -> tuple[list, list] | None:
        """The views of a sheet stand where the recipe puts them, at full size; their dimensions,
        callouts and titles take the same room on paper at any scale. Where those of two titled
        views run into each other: what to open up between the views. ``room`` is what is open
        already. None if all is well."""
        if self.sheet is None and self.place is None or len(self.titled) < 2:
            return None
        views, full = self.view_boxes, self._full_views(near=45 * f)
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
                    if short <= 1e-9 * f or b[axis] - a[axis + 2] > ROOM_MM * f:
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
                where = next((w for w in open_now if lo <= w <= hi), (lo + hi) / 2)
                open_now[where] = open_now.get(where, 0.0) + math.ceil(short / (5 * f) - 1e-9) * 5 * f
            out.append(sorted(open_now.items()))
        return out[0], out[1]

    def less_room(self, room: tuple[list, list], f: float) -> tuple[list, list] | None:
        """For a drawing too large for its sheet: what to close up between titled views that stand
        further apart than they need, if that could make it fit."""
        if self.sheet is None or len(self.titled) < 2:
            return None
        full, out, gained = self._full_views(), [], [0.0, 0.0]
        texts = [tuple(e.dxf.insert)[:2] for i, op in self.ops.items() if op["op"] in ("text", "leader", "level_mark")
                 for e in self.made.get(i, []) if e.dxftype() in ("TEXT", "MTEXT")]
        for axis in (0, 1):
            # From the left (or the bottom): the strips of the page that no view reaches into.
            strips, reach = [], None
            for box in sorted(full, key=lambda b: b[axis]):
                if reach is not None and box[axis] - reach > 12 * f:
                    strips.append((reach, box[axis]))
                reach = max(box[axis + 2], reach if reach is not None else box[axis + 2])
            open_now = dict(room[axis])
            for lo, hi in strips:
                gap = self._clear_gap(lo, hi, axis)
                if gap is None or any(lo < t[axis] < hi for t in texts):
                    continue
                spare = math.floor((hi - lo - 6 * f) / (5 * f)) * 5 * f
                a, b = _before(lo, room[axis]), _before(hi, room[axis])
                where = next((w for w in open_now if a <= w <= b), (a + b) / 2)
                open_now[where] = open_now.get(where, 0.0) - spare
                gained[axis] += spare
            out.append(sorted(open_now.items()))
        if not any(gained) or any(gained[k] < self.over[k] for k in (0, 1)):
            return None
        return out[0], out[1]

    def _full_views(self, near: float = math.inf) -> list[tuple[float, float, float, float]]:
        """The views, each with the dimensions, callouts and title that belong to it; not the callouts
        that stand further off than ``near``, having found no room any nearer."""
        full = []
        for view in self.view_boxes:
            mine = [view, *(box for at, box in self.beside if self._view_of([at], self.view_boxes) == view
                            and (box in self.titles or _overlap(box, _grown(view, near))))]
            full.append((min(b[0] for b in mine), min(b[1] for b in mine), max(b[2] for b in mine), max(b[3] for b in mine)))
        return full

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
        """How far down a view's dimensions, section arrows and bubbles reach."""
        rows = [self.row_offset(i, f)[1] for i, (side, box, _) in self.rows.items() if side == "bottom" and _overlap(box, view)]
        marks = [b[1] for at, b in self.beside if b in self.marked and self._view_of([at], self.view_boxes) == view]
        return min([view[1] - self.past("bottom", view, f) * f, *rows, *marks])

    def _late_view_title(self, s: dict, th: float, f: float) -> list:
        """The titles that stand where the recipe puts them; the others are done by ``place_titles``."""
        from .draw import _text, _xy

        return self._view_title(_text(s, "text"), str(s.get("number", "")).strip(), *_xy(s, "at"), th, None)

    def place_titles(self, th: float, f: float) -> None:
        """Put each title under its own view, below its dimensions and whatever else is there, and
        those of views that stand side by side on one line."""
        from .draw import _extents, _text

        waiting = []                           # [step, words, number, view, middle, width, top]
        for i, op, s in self.late:
            if op == "view_title" and "at" not in s:
                view = self._guarded(i, s, lambda s=s: self._view_under(s))
                words, number = _text(s, "text").replace("\n", " "), str(s.get("number", "")).strip()
                wide = self._text_width(words, th * TITLE) + (2.4 * th * TITLE * 1.25 if number else 0.0)
                waiting.append([i, words, number, view, (view[0] + view[2]) / 2, wide, self._below(view, f) - 2.4 * th])
        if not waiting:
            return
        labels = [box for _, _, box in self._labels()]
        lines = _Obstacles(self._everything())
        tall = 2.9 * TITLE * th
        titled = {t[3] for t in waiting}

        def free(title, top: float) -> bool:
            """Whether it isn't past the next view down: room is made for it above that (see more_room)."""
            _, _, _, view, x, wide, _ = title
            return not any(top - tall <= v[3] <= view[1] and v[0] < x + wide / 2 and v[2] > x - wide / 2 for v in titled)

        for again in (True, False):
            for title in waiting:
                _, _, _, _, x, wide, top = title
                for _ in range(40):             # down, until there is nothing in the way
                    box = (x - wide / 2 - th, top - tall, x + wide / 2 + th, top + th * .4)
                    hit = [b for b in labels if _overlap(b, box)]
                    if not hit and not lines.in_box(box):
                        break
                    top = min([b[1] for b in hit], default=top) - th * (.5 if hit else 1.2)
                title[6] = top if free(title, top) else title[6]
            if again:
                for title in waiting:           # nearly level is level
                    title[6] = min(o[6] for o in waiting if o is title or free(title, o[6]) and (
                        o[3][2] <= title[3][0] or o[3][0] >= title[3][2]) and (
                        abs(o[6] - title[6]) < 8 * th or abs(o[3][1] - title[3][1]) < 8 * th))
        for i, words, number, view, x, wide, top in waiting:
            made = self._view_title(words, number, x, top, th, view)
            self.made[i] = self.made.get(i, []) + made
            self.titled.add(view)
            box = _extents(made)
            self.titles.append((box[0] - th, box[1] - th, box[2] + th, box[3]))
            self.beside.append((((view[0] + view[2]) / 2, (view[1] + view[3]) / 2), self.titles[-1]))

    def _view_title(self, text: str, number: str, x: float, y: float, th: float, view) -> list:
        attribs = {"layer": self._layer("TEXT")}
        text, size = text.replace("\n", " "), th * TITLE
        r = size * 1.25 if number else 0.0            # its bubble, to the left
        wide = self._text_width(text, size) + 2.4 * r
        if number:
            made = [self._sheet_text(text, (x - wide / 2 + 2.4 * r, y), size, "top_left", attribs),
                    self.msp.add_line((x - wide / 2 + 2 * r, y - size * 1.4), (x + wide / 2 + th * .4, y - size * 1.4),
                                      dxfattribs={**attribs, "lineweight": 50}),
                    self.msp.add_circle((x - wide / 2 + r, y - size * 1.4), r, dxfattribs={**attribs, "lineweight": 35}),
                    self._sheet_text(number, (x - wide / 2 + r, y - size * 1.4), size, "middle_center", attribs)]
            if self.scale_label:
                made.append(self._sheet_text(f"SCALE {self.scale_label}", (x - wide / 2 + 2.4 * r, y - size * 1.8), th * .75,
                                             "top_left", attribs))
            return made
        made = [self._sheet_text(text, (x, y), size, "top_center", attribs),
                self.msp.add_line((x - wide / 2 - th * .4, y - size * 1.4), (x + wide / 2 + th * .4, y - size * 1.4),
                                  dxfattribs={**attribs, "lineweight": 50})]
        if self.scale_label:
            made.append(self._sheet_text(f"SCALE {self.scale_label}", (x, y - size * 1.8), th * .75, "top_center", attribs))
        return made

    # ── shared ────────────────────────────────────────────────────────────────

    def _everything(self) -> list:
        return [e for i in sorted(self.made) for e in self.made[i]]

    def so_far(self) -> tuple[float, float, float, float]:
        from .draw import _extents

        return _extents(self._everything()) or (0.0, 0.0, 0.0, 0.0)


def item_numbers(tables) -> set[str]:
    """The numbers that parts lists begin their rows with."""
    return {str(row[0]).strip() for s in tables for row in s.get("rows") or []
            if isinstance(row, list) and row and re.fullmatch(r"\d{1,3}[A-Za-z]?", str(row[0]).strip())}


# ── geometry ──────────────────────────────────────────────────────────────────

def _within(p, q, box) -> tuple[float, float] | None:
    """The part of the line p→q that lies in a box, as fractions of its length."""
    t0, t1 = 0.0, 1.0
    for k in (0, 1):
        d, lo, hi = q[k] - p[k], box[k] - p[k], box[k + 2] - p[k]
        if abs(d) < 1e-12:
            if lo >= 0 or hi <= 0:
                return None
            continue
        a, b = sorted((lo / d, hi / d))
        t0, t1 = max(t0, a), min(t1, b)
    return (t0, t1) if t0 < t1 else None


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


def spread(steps: list[tuple], room: tuple[list, list]) -> list[tuple]:
    """A recipe's steps, each with its number, with the views moved apart. ``room`` is what to open
    up across and up the drawing: (where, how much), each in a gap between views, so no shape is
    stretched."""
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
        if isinstance(s.get("lines"), list):
            s["lines"] = [step({"points": one})["points"] if isinstance(one, list) else one for one in s["lines"]]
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

    return [(i, step(s)) for i, s in steps]


def _before(v: float, room: list) -> float:
    """Where a coordinate was before ``room`` was opened up; all of what was opened up was one place."""
    moved = 0.0
    for where, much in sorted(room):
        if v > where + moved + much:
            moved += much
        elif v > where + moved:
            return where
    return v - moved


def _is_point(v) -> bool:
    return isinstance(v, list) and len(v) == 2 and all(isinstance(n, (int, float)) and not isinstance(n, bool) for n in v)


def _trim(v: float) -> str:
    return f"{v:.3f}".rstrip("0").rstrip(".")


def _clipped(loop: list, box) -> list[tuple[float, float]]:
    """The part of a closed shape that lies in a box."""
    points = loop[:-1] if len(loop) > 1 and loop[0] == loop[-1] else loop
    for k, edge, sign in ((0, box[0], 1), (0, box[2], -1), (1, box[1], 1), (1, box[3], -1)):
        kept = []
        for p, q in zip(points, points[1:] + points[:1]):
            inside, next_inside = (p[k] - edge) * sign >= 0, (q[k] - edge) * sign >= 0
            if inside:
                kept.append(p)
            if inside != next_inside:
                t = (edge - p[k]) / (q[k] - p[k])
                kept.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
        points = kept
    return points


def _area(loop: list) -> float:
    return sum(ax * by - bx * ay for (ax, ay), (bx, by) in zip(loop, loop[1:] + loop[:1])) / 2


def _same_words(a, b) -> bool:
    return " ".join(str(a).split()).upper() == " ".join(str(b).split()).upper()


def _outline(hatch) -> list[list[tuple[float, float]]]:
    """The loops a hatch fills, as points."""
    from ezdxf.path import from_hatch

    loops = []
    for path in from_hatch(hatch):
        points = path.control_vertices()
        size = max((max(p[k] for p in points) - min(p[k] for p in points) for k in (0, 1)), default=0.0) if points else 0.0
        loops.append([(p.x, p.y) for p in path.flattening(max(size / 400, 1e-9))])
    return loops


def _span(k: int, a: float, b: float, low: float, high: float) -> tuple[float, float, float, float]:
    """A box from a to b across the page (k = 0) or up it (k = 1), and from low to high the other way."""
    return (a, low, b, high) if k == 0 else (low, a, high, b)


def _grown(box, by: float) -> tuple[float, float, float, float]:
    return (box[0] - by, box[1] - by, box[2] + by, box[3] + by)


def _reach(line, k: int) -> tuple[float, float] | None:
    """From where to where a line runs across the page (k = 0) or up it, if it does so at all."""
    a, b = line.dxf.start, line.dxf.end
    return (min(a[k], b[k]), max(a[k], b[k])) if abs(a[k] - b[k]) > abs(a[1 - k] - b[1 - k]) else None


def _meet(p, q, a, b) -> bool:
    """Whether the lines p→q and a→b cross."""
    def side(o, d, v) -> float:
        return (d[0] - o[0]) * (v[1] - o[1]) - (d[1] - o[1]) * (v[0] - o[0])

    return side(p, q, a) * side(p, q, b) < 0 and side(a, b, p) * side(a, b, q) < 0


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

    def __init__(self, entities: list = ()):
        import numpy as np

        self.np = np
        self.lines = np.empty((0, 4))
        self.weights = np.empty(0)             # how much it matters that something crosses each
        self.add(entities)

    def add(self, entities: list, weight: float = 1.0) -> None:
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
            self.weights = self.np.concatenate([self.weights, self.np.full(len(found), weight)])

    def through(self, p, near: float) -> list[float]:
        """The directions, in degrees, of the lines that pass within ``near`` of a point."""
        np = self.np
        if not len(self.lines):
            return []
        ax, ay, bx, by = self.lines.T
        dx, dy = bx - ax, by - ay
        length = np.maximum(dx * dx + dy * dy, 1e-24)
        t = np.clip(((p[0] - ax) * dx + (p[1] - ay) * dy) / length, 0, 1)
        close = (np.hypot(ax + t * dx - p[0], ay + t * dy - p[1]) <= near) & (length > near * near)
        return [float(v) for v in np.unique(np.round(np.degrees(np.arctan2(dy[close], dx[close])), 1))]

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
        return int(self.np.count_nonzero(self.inside(box)))

    def weight_in(self, box) -> float:
        """The lines that pass through a box, each counted for as much as it matters."""
        return float(self.weights[self.inside(box)].sum())

    def inside(self, box):
        """Which lines pass through a box."""
        np, (x0, y0, x1, y1) = self.np, box
        ax, ay, bx, by = self.lines.T
        near = (np.minimum(ax, bx) <= x1) & (np.maximum(ax, bx) >= x0) & (np.minimum(ay, by) <= y1) & (np.maximum(ay, by) >= y0)
        # Of those beside it at both ends: the corners of the box all lie to one side of the line.
        for k in np.flatnonzero(near):
            px, py, dx, dy = ax[k], ay[k], bx[k] - ax[k], by[k] - ay[k]
            sides = [dx * (y - py) - dy * (x - px) for x in (x0, x1) for y in (y0, y1)]
            near[k] = min(sides) <= 0 <= max(sides)
        return near

    def only(self, weight: float) -> _Obstacles:
        """The lines that count for so much, on their own."""
        out = _Obstacles()
        out.lines, out.weights = self.lines[self.weights == weight], self.weights[self.weights == weight]
        return out

    def meets(self, other) -> bool:
        """Whether any of these lines crosses any of another lot."""
        if not len(self.lines) or not len(other.lines):
            return False
        return any(self.crossing((x0, y0), (x1, y1)) for x0, y0, x1, y1 in other.lines)

    def crossing(self, p, q) -> float:
        """How many lines the line p→q crosses, each counted for as much as it matters."""
        if not len(self.lines):
            return 0.0
        ax, ay, bx, by = self.lines.T

        def side(x, y):
            return (q[0] - p[0]) * (y - p[1]) - (q[1] - p[1]) * (x - p[0])

        def other(x, y):
            return (bx - ax) * (y - ay) - (by - ay) * (x - ax)

        return float(self.weights[(side(ax, ay) * side(bx, by) < 0) & (other(*p) * other(*q) < 0)].sum())
