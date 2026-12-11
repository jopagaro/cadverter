"""Gears and racks with true involute teeth, for the ``gear`` and ``rack`` steps; and what holds
things on a shaft, the ``keyway`` and ``circlip_groove`` steps.

The outline of a tooth is worked out the way a hob cuts it: a rack with straight flanks and
rounded tips (the ISO 53 basic rack: teeth one module high, one and a quarter deep, tip radius
0.38) is rolled round the blank, and the space it sweeps out is the space between two teeth.
The flank comes out as the involute and the root as the fillet a cutter really leaves, undercut
and all, so two gears of one module run together at the standard centre distance,
module × (teeth + teeth) / 2, without touching anywhere they shouldn't.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from .build import RecipeError, _count, _direction, _length, _number, _point
from .threads import (_TAU, _Piece, _Setting, _Tube, _curve_piece, _ease, _frame, _placed, _round_face, _spans,
                      _sweep, note)

_ADDENDUM, _DEDENDUM, _TIP_RADIUS = 1.0, 1.25, 0.38         # in modules

# Parallel keys, DIN 6885: for shafts up to this diameter → (width, height, depth in the shaft,
# depth in the hub), mm
KEYS = [(8, 2, 2, 1.2, 1.0), (10, 3, 3, 1.8, 1.4), (12, 4, 4, 2.5, 1.8), (17, 5, 5, 3.0, 2.3), (22, 6, 6, 3.5, 2.8),
        (30, 8, 7, 4.0, 3.3), (38, 10, 8, 5.0, 3.3), (44, 12, 8, 5.0, 3.3), (50, 14, 9, 5.5, 3.8),
        (58, 16, 10, 6.0, 4.3), (65, 18, 11, 7.0, 4.4), (75, 20, 12, 7.5, 4.9), (85, 22, 14, 9.0, 5.4),
        (95, 25, 14, 9.0, 5.4), (110, 28, 16, 10.0, 6.4)]


def key_for(shaft: float) -> tuple:
    """(width, height, depth in the shaft, depth in the hub) of the standard key, all in mm."""
    if shaft < 6 - 1e-9 or shaft > KEYS[-1][0] + 1e-9:
        raise RecipeError(f"there is no standard key for a diameter of {shaft:.4g} mm: they go from 6 to "
                          f"{KEYS[-1][0]} mm")
    return next(row[1:] for row in KEYS if shaft <= row[0] + 1e-9)


# ── What an assembly needs to know ───────────────────────────────────────────

@dataclass(frozen=True)
class Teeth:
    """A gear as it stands in the part, in millimetres and degrees: in its own frame it rises from
    Z = 0 about +Z with a tooth (a space, for a ring) centred on +X at the bottom."""
    frame: np.ndarray
    module: float
    count: int
    pressure_angle: float
    helix: float
    herringbone: bool
    internal: bool
    width: float
    backlash: float
    step: dict | None = None

    @property
    def radius(self) -> float:
        """Of the pitch circle. The module is measured square to the teeth."""
        return self.module * self.count / math.cos(math.radians(self.helix)) / 2

    def moved(self, m: np.ndarray) -> Teeth:
        return replace(self, frame=m @ self.frame)

    def turn_at(self, z: float) -> float:
        """How far round, in radians, the teeth have wound at height *z*."""
        if self.herringbone:
            z = min(z, self.width - z)
        return z * math.tan(math.radians(self.helix)) / self.radius


@dataclass(frozen=True)
class RackTeeth:
    """A rack: its frame stands in the middle of its pitch line, X along it and Z the way it faces."""
    frame: np.ndarray
    module: float
    count: int
    pressure_angle: float
    width: float
    backlash: float
    step: dict | None = None

    def moved(self, m: np.ndarray) -> RackTeeth:
        return replace(self, frame=m @ self.frame)


@dataclass(frozen=True)
class Seat:
    """Where a key or a circlip goes, for a step with an "id": its place, the way out, and for a
    key the way it lies."""
    at: np.ndarray
    axis: np.ndarray
    along: np.ndarray | None = None
    step: dict | None = None

    def moved(self, m: np.ndarray) -> Seat:
        return replace(self, at=m[:3, :3] @ self.at + m[:3, 3], axis=m[:3, :3] @ self.axis,
                       along=None if self.along is None else m[:3, :3] @ self.along)


def tooth_space(g: Teeth | RackTeeth):
    """The room a gear's teeth, or a rack's, take up: from the bottom of them to a hair past their
    tips and their ends (cutting flush with those takes the kernel many times as long)."""
    from .build import _boolean, _primitive
    m = g.module
    if isinstance(g, RackTeeth):
        length = math.pi * m * g.count
        box = _primitive("box", {"size": [length, g.width + 0.04, 2.4 * m],
                                 "corner": [-length / 2, -g.width / 2 - 0.02, -1.3 * m]})
        return _laid(box, g.frame[:3, 3], g.frame[:3, 0], g.frame[:3, 2])
    inner, outer = (g.radius - 1.1 * m, g.radius + 1.3 * m) if g.internal else (g.radius - 1.3 * m, g.radius + 1.1 * m)

    def drum(radius: float, past: float):
        return _primitive("cylinder", {"radius": radius, "height": g.width + 2 * past, "axis": g.frame[:3, 2].tolist(),
                                       "base": (g.frame @ [0, 0, -past, 1])[:3].tolist()})
    return _boolean("cut", drum(outer, 0.02), [drum(inner, 1.0)]) if inner > 0 else drum(outer, 0.02)


def _in_mm(frame: np.ndarray) -> np.ndarray:
    from .build import UNIT_MM
    frame[:3, 3] *= UNIT_MM.get()
    return frame


# ── The gear step ────────────────────────────────────────────────────────────

def gear(s: dict):
    from .build import UNIT_MM, _boolean
    teeth, width = _count(s, "teeth"), _length(s, "width")
    ring = _flag(s, "internal")
    helix, herringbone = _number(s, "helix_angle", default=0.0), _flag(s, "herringbone")
    if not -45 <= helix <= 45:
        raise RecipeError("\"helix_angle\" must be between -45 and 45 degrees (positive is right-handed)")
    if herringbone and not helix:
        raise RecipeError("a herringbone gear needs a \"helix_angle\", e.g. 30")
    if not ring and not 6 <= teeth <= 400:
        raise RecipeError("a gear needs between 6 and 400 teeth")
    if ring and not 12 <= teeth <= 400:
        raise RecipeError("a ring gear needs between 12 and 400 teeth")
    backlash = _number(s, "backlash", default=0.0)
    # The module and pressure angle are measured square to the teeth, as hobs are sized; seen
    # along the axis a helical gear's teeth are that much wider.
    lean = math.cos(math.radians(helix))
    m = _length(s, "module")
    angle = math.atan(math.tan(math.radians(_pressure_angle(s))) / lean)
    r = m * teeth / lean / 2
    if not 0 <= backlash <= 0.3 * m:
        raise RecipeError(f"\"backlash\" must be between 0 and {0.3 * m:.3g} (0.3 of the module)")
    outline, reach = _teeth(teeth, r, m, angle, (-backlash if ring else backlash) / lean, ring)
    twist = math.tan(math.radians(helix)) / r

    if ring:
        for key in ("bore", "keyway", "hub"):
            if key in s:
                raise RecipeError(f"a ring gear has no \"{key}\"")
        outside = _length(s, "outside_diameter") if "outside_diameter" in s else 2 * reach + 4 * m
        if outside / 2 < reach + 0.5 * m:
            raise RecipeError(f"\"outside_diameter\" must be at least {2 * reach + m:.4g}, to leave a rim outside "
                              f"the teeth")
        if twist:
            hole = _twisted(outline, width, twist, herringbone, reach)
            body = _boolean("cut", _disc(outside / 2, 0.0, width), [hole])
        else:
            body = _extruded(outline, width, outside / 2)
    else:
        if "outside_diameter" in s:
            raise RecipeError("\"outside_diameter\" is for a ring gear (\"internal\": true); a gear's own follows "
                              "from its module and teeth")
        body = _twisted(outline, width, twist, herringbone, reach) if twist else _extruded(outline, width)
        root = r - _DEDENDUM * m
        top = width
        if hub := s.get("hub"):
            if not isinstance(hub, dict) or set(hub) != {"diameter", "height"}:
                raise RecipeError("\"hub\" is {\"diameter\": …, \"height\": …}, the height it stands above the teeth")
            if _length(hub, "diameter") / 2 > root:
                raise RecipeError(f"the hub must be narrower than the bottom of the teeth, {2 * root:.4g}")
            top = width + _length(hub, "height")
            body = _boolean("add", body, [_disc(hub["diameter"] / 2, 0.0, top)])
        if cutters := _bore(s, root, top):
            body = _boolean("cut", body, cutters)
    where = _point(s, "base"), _direction(s.get("axis", "+z"), "axis"), "right", \
        math.radians(_number(s, "angle", default=0.0))
    if s.get("mode", "add") == "add":
        unit = UNIT_MM.get()
        note(Teeth(_in_mm(_frame(*where)), m * unit, teeth, _pressure_angle(s), helix, herringbone, ring, width * unit,
                   backlash * unit))
    return _placed(body, *where)


def _pressure_angle(s: dict) -> float:
    a = _number(s, "pressure_angle", default=20.0)
    if not 14 <= a <= 30:
        raise RecipeError("\"pressure_angle\" must be between 14 and 30 degrees; 20 is the usual one")
    return a


def _flag(s: dict, key: str) -> bool:
    v = s.get(key, False)
    if not isinstance(v, bool):
        raise RecipeError(f"\"{key}\" must be true or false")
    return v


def _bore(s: dict, root: float, top: float) -> list:
    """What cuts the bore, with its keyway, right through."""
    if "bore" not in s:
        if s.get("keyway"):
            raise RecipeError("a keyway needs a \"bore\"")
        return []
    from .build import UNIT_MM, _primitive
    d, unit = _length(s, "bore"), UNIT_MM.get()
    cutters = [_disc(d / 2, -1.0, top + 2)]
    reach, key = d / 2, s.get("keyway")
    if key:
        if key is True:
            try:
                wide, _, _, deep = (v / unit for v in key_for(d * unit))
            except RecipeError as exc:
                raise RecipeError(f"{exc}; give \"keyway\": {{\"width\": …, \"depth\": …}}") from None
        elif isinstance(key, dict) and set(key) == {"width", "depth"}:
            wide, deep = _length(key, "width"), _length(key, "depth")
            if wide >= d:
                raise RecipeError("the keyway must be narrower than the bore")
        else:
            raise RecipeError("\"keyway\" is true for the standard one, or {\"width\": …, \"depth\": …}")
        reach += deep
        cutters.append(_primitive("box", {"size": [reach, wide, top + 2], "corner": [0.0, -wide / 2, -1.0]}))
    if reach > 0.97 * root:
        raise RecipeError(f"the bore is too big: the teeth start {2 * root:.4g} across, so there would be no rim "
                          f"left around it")
    return cutters


def _disc(r: float, z: float, h: float):
    from .build import _primitive
    return _primitive("cylinder", {"radius": r, "height": h, "base": [0.0, 0.0, z]})


# ── The outline ──────────────────────────────────────────────────────────────

def _teeth(n: int, r: float, m: float, alpha: float, backlash: float, ring: bool = False):
    """The outline of *n* teeth on pitch radius *r*, anticlockwise, the first tooth centred on
    +X, and the radius of its tips. Pieces are ("arc", radius, from, to) or a _Piece.

    For a ring gear it is the outline of the hole: a gear whose teeth are the ring's spaces, so
    they reach out to the ring's root and stop short at its tips.
    """
    up, down = (_DEDENDUM, _ADDENDUM) if ring else (_ADDENDUM, _DEDENDUM)
    half = math.pi * r / (2 * n) + backlash / 2             # half the cutter's tooth at its pitch line
    sin, cos, tan = math.sin(alpha), math.cos(alpha), math.tan(alpha)

    def flank(y):
        """The involute: where the cutter's flank, at height y on it, meets the blank."""
        x = half + y * tan
        return _rolled(x, y, -y / tan - x, r)       # touching where its normal meets the pitch point

    tip = r + up * m
    # The flank is only an involute down to the base circle, where the cutter's contact runs out.
    lowest = -r * sin * sin
    y_tip = _solve(lambda y: float(np.hypot(*flank(y))), tip, max(lowest, -2 * m), 4 * m)
    sharp = math.pi / n - 0.05 * m / tip                    # leave the teeth a little width at the tip
    if float(_round_from(flank(y_tip))) > sharp:
        y_tip = _solve(lambda y: float(_round_from(flank(y))), sharp, 0.0, y_tip)
        tip = float(np.hypot(*flank(y_tip)))

    if ring:
        y_low = max(-down * m, lowest + 1e-9)
        root = float(np.hypot(*flank(y_low)))
        fillet, bottom = None, float(_round_from(flank(y_low)))
    else:
        root = r - down * m
        rho = min(_TIP_RADIUS * m, 0.95 * (half - down * m * tan) * cos / (1 - sin))
        centre = half - (rho + (down * m - rho) * sin) / cos
        if rho <= 0.02 * m or centre < 0:
            raise RecipeError("the teeth have no room between them at the root; use a smaller \"pressure_angle\" "
                              "or less \"backlash\"")

        def corner(beta):
            """The fillet, cut by the cutter's rounded corner; beta runs from its tip to its flank."""
            x, y = centre + rho * np.sin(beta), -down * m + rho * (1 - np.cos(beta))
            return _rolled(x, y, -y * np.tan(beta) - x, r)

        end, y_low = math.pi / 2 - alpha, -down * m + rho * (1 - sin)
        if y_low < lowest:
            end, y_low = _undercut(corner, flank, end, lowest)
        bottom = centre / r
        fillet = _curve_piece(lambda t: corner(end * t), tip)

    involute = _curve_piece(lambda t: flank(y_low + (y_tip - y_low) * t), tip)
    shoulder = float(_round_from(flank(y_tip)))
    # The curves so far climb the clockwise side of a space. Going round anticlockwise, that side
    # is met first, and goes down; its mirror image climbs the other.
    side = [p for p in (fillet, involute) if p is not None]
    down_side = [p.back() for p in reversed(side)]
    up_side = [_Piece(p.poles * [-1, 1], p.degree) for p in side]
    pitch, pieces = _TAU / n, []
    for k in range(n):
        space = (k + 0.5) * pitch
        pieces.append(("arc", tip, space - pitch + shoulder, space - shoulder))
        pieces += [_spun(p, space) for p in down_side]
        pieces.append(("arc", root, space - bottom, space + bottom))
        pieces += [_spun(p, space) for p in up_side]
    return pieces, tip


def _rolled(x, y, shift, r: float) -> np.ndarray:
    """A point (x, y) of the cutter, when it has moved *shift* along, in the turning blank's
    frame: (across the space, out from the centre)."""
    turn = shift / r
    u, v = x + shift, y + r
    return np.stack([u * np.cos(turn) - v * np.sin(turn), u * np.sin(turn) + v * np.cos(turn)], axis=-1)


def _round_from(p) -> np.ndarray:
    """How far round from the middle of the space a point is."""
    return np.arctan2(p[..., 0], p[..., 1])


def _spun(piece: _Piece, angle: float) -> _Piece:
    """A piece drawn about +Y (clockwise positive) turned to stand about *angle* from +X."""
    a = angle - math.pi / 2
    c, d = math.cos(a), math.sin(a)
    return _Piece(piece.poles @ np.array([[c, d], [-d, c]]), piece.degree)


def _undercut(corner, flank, end: float, lowest: float) -> tuple[float, float]:
    """Where the fillet cuts into the involute on a gear with few teeth: (beta, y)."""
    def gap(beta):
        p = corner(beta)
        radius = float(np.hypot(*p))
        low = float(np.hypot(*flank(lowest)))
        if radius <= low:
            return 1.0
        y = _solve(lambda q: float(np.hypot(*flank(q))), radius, lowest, -lowest)
        return float(_round_from(p) - _round_from(flank(y)))
    betas = np.linspace(0.02, end, 200)
    inside = [b for b in betas if gap(b) > 0]
    beta = inside[-1]
    if beta < end - 1e-9:
        beta = _solve(gap, 0.0, beta, float(betas[betas > beta][0]))
    radius = float(np.hypot(*corner(beta)))
    return beta, _solve(lambda q: float(np.hypot(*flank(q))), radius, lowest, -lowest)


def _solve(f, target: float, a: float, b: float) -> float:
    """Where f, which goes steadily up or down between a and b, reaches *target*."""
    up = f(b) > f(a)
    for _ in range(80):
        mid = (a + b) / 2
        if (f(mid) < target) == up:
            a = mid
        else:
            b = mid
    return (a + b) / 2


# ── Making it solid ──────────────────────────────────────────────────────────

def _twisted(outline: list, width: float, twist: float, herringbone: bool, size: float):
    """The outline carried along Z, turning *twist* radians for each unit of height."""
    loop = []
    for p in outline:
        if isinstance(p, tuple):
            _, r, a, b = p
            p = _curve_piece(lambda t, r=r, a=a, b=b: r * np.c_[np.cos(a + (b - a) * t), np.sin(a + (b - a) * t)],
                             size)
        loop.append(p)

    def leg(z0, z1, a0, a1):
        def frame(t):
            a, zero = a0 + (a1 - a0) * t, np.zeros_like(t)
            return (np.c_[zero, zero, z0 + (z1 - z0) * t], np.c_[np.cos(a), np.sin(a), zero],
                    np.c_[-np.sin(a), np.cos(a), zero])
        return frame, _spans(a1 - a0)

    turn = twist * width
    if herringbone:
        legs = [leg(0, width / 2, 0, turn / 2), leg(width / 2, width, turn / 2, 0)]
    else:
        n = max(1, math.ceil(abs(turn) / _TAU))
        legs = [leg(width * k / n, width * (k + 1) / n, turn * k / n, turn * (k + 1) / n) for k in range(n)]
    return _sweep([loop], legs, size)


def _extruded(outline: list, width: float, around: float = 0.0):
    """The same for straight teeth, whose tips and roots can stay true cylinders; or, given the
    radius of a disc *around* it, that disc with the outline as a hole."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.Geom import Geom_Plane
    from OCP.gp import gp_Dir, gp_Pnt, gp_Vec

    from .threads import _Pen, _circle, _spline
    pen = _Pen(max(p[1] for p in outline if isinstance(p, tuple)))
    starts = [p[1] * np.array([math.cos(p[2]), math.sin(p[2])]) if isinstance(p, tuple) else p.poles[0]
              for p in outline]
    corners = [pen.vertex((*q, 0.0)) for q in starts]
    edges = []
    for k, p in enumerate(outline):
        ends = corners[k], corners[(k + 1) % len(corners)]
        if isinstance(p, tuple):
            edges.append(pen.edge(_circle(p[1], 0.0), *ends, p[2], p[3]))
        else:
            edges.append(pen.edge(_spline(np.c_[p.poles, np.zeros(len(p.poles))], 0.0, 1.0, p.degree),
                                  *ends, 0.0, 1.0))
    face = pen.face(Geom_Plane(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)))
    if around:
        rim = pen.vertex((around, 0.0, 0.0))
        pen.wire(face, [(pen.edge(_circle(around, 0.0), rim, rim, 0.0, _TAU), True)])
        pen.wire(face, [(e, False) for e in reversed(edges)])
    else:
        pen.wire(face, [(e, True) for e in edges])
    return BRepPrimAPI_MakePrism(face, gp_Vec(0, 0, float(width))).Shape()


# ── Racks ────────────────────────────────────────────────────────────────────

def rack(s: dict):
    """A straight gear: the cutter's own outline, upside down."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.gp import gp_Vec

    from .build import UNIT_MM, _profile_face
    m, teeth, width = _length(s, "module"), _count(s, "teeth"), _length(s, "width")
    if teeth > 400:
        raise RecipeError("a rack can have at most 400 teeth")
    alpha = math.radians(_pressure_angle(s))
    backlash = _number(s, "backlash", default=0.0)
    if not 0 <= backlash <= 0.3 * m:
        raise RecipeError(f"\"backlash\" must be between 0 and {0.3 * m:.3g} (0.3 of the module)")
    height = _length(s, "height") if "height" in s else 4.0 * m
    if height < (_ADDENDUM + _DEDENDUM + 0.5) * m:
        raise RecipeError(f"\"height\", from the back to the tips, must be at least "
                          f"{(_ADDENDUM + _DEDENDUM + 0.5) * m:.4g}")
    along, facing = _direction(s.get("along", "+x"), "along"), _direction(s.get("facing", "+z"), "facing")
    if abs(float(along @ facing)) > 1e-6:
        raise RecipeError("\"along\" and \"facing\" must be square to each other")

    pitch, line = math.pi * m, height - _ADDENDUM * m       # the pitch line's height
    half = pitch / 4 - backlash / 2                         # half a tooth at the pitch line
    low = line - _DEDENDUM * m
    tip, foot = half - _ADDENDUM * m * math.tan(alpha), half + _DEDENDUM * m * math.tan(alpha)
    rho = min(_TIP_RADIUS * m, 0.9 * (pitch / 2 - foot) / math.tan((math.pi / 2 - alpha) / 2))
    cut = rho * math.tan((math.pi / 2 - alpha) / 2)         # how much the rounding takes off each side
    up = np.array([-math.sin(alpha), math.cos(alpha)])
    points: list = [[0.0, 0.0], [teeth * pitch, 0.0], [teeth * pitch, low]]
    for k in reversed(range(teeth)):
        mid = (k + 0.5) * pitch
        for side in (1, -1):
            toe = np.array([mid + side * foot, low])
            flat, slope = toe + [side * cut, 0.0], toe + cut * up * [side, 1]
            middle = toe + (flat + slope - 2 * toe) * _arc_reach(rho, cut, flat, slope, toe)
            if side > 0:
                points += [flat.tolist(), {"to": slope.tolist(), "through": middle.tolist()},
                           [mid + tip, height]]
            else:
                points += [[mid - tip, height], slope.tolist(),
                           {"to": flat.tolist(), "through": middle.tolist()}]
    points.append([0.0, low])
    face = _profile_face({"type": "polygon", "points": points}, "XZ", 0.0)
    solid = BRepPrimAPI_MakePrism(face, gp_Vec(0, float(width), 0)).Shape()
    side, base = np.cross(facing, along), _point(s, "base")
    if s.get("mode", "add") == "add":
        frame = np.eye(4)
        frame[:3, :3], frame[:3, 3] = np.column_stack([along, side, facing]), base + line * facing
        unit = UNIT_MM.get()
        note(RackTeeth(_in_mm(frame), m * unit, teeth, _pressure_angle(s), width * unit, backlash * unit))
    return _laid(solid, base - along * teeth * pitch / 2 - side * width / 2, along, facing)


def _laid(shape, at, along, up):
    """A shape drawn at the origin moved to *at*, its X turned along *along* and its Z to *up*."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Ax3, gp_Dir, gp_Pnt, gp_Trsf
    move = gp_Trsf()
    move.SetTransformation(gp_Ax3(gp_Pnt(*(float(v) for v in at)), gp_Dir(*(float(v) for v in up)),
                                  gp_Dir(*(float(v) for v in along))), gp_Ax3())
    return BRepBuilderAPI_Transform(shape, move, True).Shape()


def _arc_reach(rho: float, cut: float, flat, slope, toe) -> float:
    """How far from the corner towards the middle of its chord a rounding's midpoint is."""
    chord = float(np.linalg.norm((flat + slope) / 2 - toe))
    return (math.hypot(rho, cut) - rho) / chord / 2


# ── On the shaft ─────────────────────────────────────────────────────────────

def keyway(s: dict, body):
    """A slot for a parallel key in a shaft, or in a bore, of the standard size for its diameter.

    It opens at an end of the shaft it reaches; an end short of that is round, as a cutter leaves
    it and as the key is.
    """
    from .build import UNIT_MM, _boolean, _primitive
    tube = _round_face(s, body)
    d, unit = 2 * tube.radius, UNIT_MM.get()
    if {"width", "depth"} <= set(s):
        wide, deep = _length(s, "width"), _length(s, "depth")
    elif {"width", "depth"} & set(s):
        raise RecipeError("give both \"width\" and \"depth\", or neither for the standard key")
    else:
        wide, _, shaft, hub = (v / unit for v in key_for(d * unit))
        deep = hub if tube.inside else shaft
    kind = "hole" if tube.inside else "shaft"
    if wide >= 0.9 * d or (not tube.inside and deep >= tube.radius):
        raise RecipeError(f"that keyway is too big for a diameter of {d:.4g}")
    out = _toward(s, tube)
    # Measured from the end of the shaft, its chamfer included; *start* and *end* along the face.
    before, after = _chamfers(body, tube)
    offset = _number(s, "offset", default=0.0)
    length = _length(s, "length") if "length" in s else before + tube.length + after - offset
    start, end = offset - before, offset - before + length
    if offset < 0 or end > tube.length + after + 1e-6 or length < 1e-6:
        raise RecipeError(f"the keyway would run from {offset:.4g} to {offset + length:.4g}, and the {kind} there is "
                          f"{before + tube.length + after:.4g} long")
    open_ = [near < 1e-6 and _ends_in_the_open(body, t)
             for near, t in ((start, tube), (tube.length - end, tube.flipped()))]
    if length < wide * (2 - sum(open_)) / 2:
        raise RecipeError(f"a keyway {wide:.4g} wide has to be longer than {length:.4g}")

    # Drawn lying along X from the start of the face, with Z away from the shaft's axis.
    floor, top = (0.0, tube.radius + deep) if tube.inside else (tube.radius - deep, 1.2 * tube.radius)
    round_ = 0.0 if tube.inside else wide / 2               # a bore's is broached, not milled
    x0, x1 = (start - d if open_[0] else start + round_), (end + d if open_[1] else end - round_)
    tools = [_primitive("cylinder", {"radius": wide / 2, "height": top - floor, "base": [x, 0.0, floor]})
             for x, is_open in ((x0, open_[0]), (x1, open_[1])) if round_ and not is_open]
    if x1 - x0 > 1e-6:
        tools.append(_primitive("box", {"size": [x1 - x0, wide, top - floor], "corner": [x0, -wide / 2, floor]}))
    if not tube.inside:
        at = tube.origin + (start + end) / 2 * tube.axis + floor * out
        note(Seat(at * unit, out, tube.axis if tube.axis[int(np.argmax(np.abs(tube.axis)))] > 0 else -tube.axis))
    return _boolean("cut", body, [_laid(t, tube.origin, tube.axis, out) for t in tools])


def _chamfers(body, tube: _Tube) -> tuple[float, float]:
    """How much longer than its round face a shaft is, at either end."""
    setting, most = _Setting(body), 0.6 * tube.radius
    return _ease(setting, tube, most).reach, _ease(setting, tube.flipped(), most).reach


def _toward(s: dict, tube: _Tube) -> np.ndarray:
    """Which side of the shaft a keyway is on: as asked, or where a gear's keyway would be."""
    if "toward" not in s:
        k = int(np.argmax(np.abs(tube.axis)))
        return _frame([0, 0, 0], tube.axis * np.sign(tube.axis[k]))[:3, 0]
    out = _direction(s["toward"], "toward")
    if abs(float(out @ tube.axis)) > 1e-6:
        raise RecipeError("\"toward\" is the side of the shaft the keyway is on, so it must be square to the shaft's "
                          "axis")
    return out


def _ends_in_the_open(body, tube: _Tube) -> bool:
    """Whether there is nothing past the start of a round face that a cutter would run into."""
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.TopAbs import TopAbs_IN

    from .build import _pnt
    solid = BRepClass3d_SolidClassifier(body)
    across = _frame([0, 0, 0], tube.axis)[:3, :2]
    r = tube.radius * (1.02 if tube.inside else 0.98)
    for k in range(8):
        side = across @ [math.cos(k * math.pi / 4), math.sin(k * math.pi / 4)]
        solid.Perform(_pnt(tube.origin - 0.02 * tube.radius * tube.axis + r * side), 1e-7)
        if solid.State() == TopAbs_IN:
            return False
    return True


def circlip_groove(s: dict, body):
    """The groove an outside circlip sits in, of the standard size for its shaft."""
    from .build import UNIT_MM, _boolean, _primitive
    from .hardware import circlip_seat
    tube = _round_face(s, body)
    if tube.inside:
        raise RecipeError("that is a hole, and the circlips here go on shafts; cut the groove for one in a bore with a "
                          "\"revolve\"")
    unit = UNIT_MM.get()
    groove, wide = (v / unit for v in circlip_seat(2 * tube.radius * unit))
    if "offset" not in s:
        raise RecipeError("say where the groove is: \"offset\" is how far it starts from the end of the shaft")
    before, _ = _chamfers(body, tube)
    start = _number(s, "offset") - before
    if start < 0 or start + wide > tube.length + 1e-6:
        raise RecipeError(f"a groove {wide:.4g} wide at an \"offset\" of {start + before:.4g} isn't on the round face "
                          f"there, which runs from {before:.4g} to {before + tube.length:.4g} from the end")

    def drum(r: float, z: float, h: float):
        return _primitive("cylinder", {"radius": r, "height": h, "base": (tube.origin + z * tube.axis).tolist(),
                                       "axis": tube.axis.tolist()})
    # The clip lies against the far side, where what it holds pushes the other way.
    note(Seat((tube.origin + (start + wide) * tube.axis) * unit, -tube.axis))
    ring = _boolean("cut", drum(1.2 * tube.radius, start, wide), [drum(groove / 2, start - wide, 3 * wide)])
    return _boolean("cut", body, [ring])
