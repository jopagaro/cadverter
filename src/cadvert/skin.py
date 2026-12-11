"""Skins: one smooth closed surface through a run of cross-sections.

The flowing shapes (a freeform body, a loft, a sweep along a spline) all come down to the same
thing: a list of sections, each a closed loop of points in step with its neighbours, and a
surface through them. OpenCascade can do that itself, but it twists when the sections differ in
kind, bulges between sections that don't change, and gives no say in either. So the surface is
worked out here and handed over as one B-spline per smooth face:

* around a section, a cubic spline through its points (closed, or one run per side where the
  section has corners, so a duct's corners stay crisp);
* along the body, the sections joined by curves whose slopes are held back where a plain spline
  would overshoot: a body that stays 40 wide for a while stays exactly 40 wide.

The faces are then closed with flat ends (or none, where the body closes to a point), and
hollowed, when asked, by a second skin inside the first.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

_ROUND = 1e-5              # and how far a curve through points may stray from a true one, for its size
_FLAT = 1e-7              # mm a run of points may stray from a plane or a line and still be one
_SEW = 1e-5               # mm between edges that are the same edge


class SkinError(ValueError):
    """The sections don't make a solid; the message says why, in a recipe's own terms."""


@dataclass
class Skin:
    """The side of a body: its faces and the loop of edges left open at each end (None where it
    closes to a point)."""

    faces: list
    start: list | None
    end: list | None


# ── Curves through points ────────────────────────────────────────────────────

def slopes(x: np.ndarray, y: np.ndarray, first=None, last=None, hold: bool = True,
           round_again: bool = False) -> np.ndarray:
    """Slopes of a smooth curve y(x) through the points that never overshoots them.

    The curve is the natural cubic spline wherever that stays between its points; elsewhere the
    slope is cut back (to zero at a peak) the way Hyman's filter does, unless *hold* is off. *y*
    may have any number of columns, each a curve of its own. *first* and *last* fix the end
    slopes; *round_again* joins the last point smoothly to the first.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    flat = y.reshape(len(x), -1)
    n = len(x)
    h = np.diff(x)[:, None]
    d = np.diff(flat, axis=0) / h
    ends = [None if e is None else np.asarray(e, float).reshape(-1) for e in (first, last)]
    if n == 2:
        m = np.vstack([d[0], d[0]])
    else:
        a, rhs = np.zeros((n, n)), np.zeros_like(flat)
        for i in range(1, n - 1):
            a[i, i - 1], a[i, i], a[i, i + 1] = h[i, 0], 2 * (h[i, 0] + h[i - 1, 0]), h[i - 1, 0]
            rhs[i] = 3 * (h[i] * d[i - 1] + h[i - 1] * d[i])
        if round_again:
            p, q = h[-1, 0], h[0, 0]
            a[0, 0], a[0, 1], a[0, -2], rhs[0] = 2 * (p + q), p, q, 3 * (q * d[-1] + p * d[0])
            a[-1, 0], a[-1, -1] = 1, -1
        else:
            a[0, 0], a[0, 1], rhs[0] = 2, 1, 3 * d[0]
            a[-1, -1], a[-1, -2], rhs[-1] = 2, 1, 3 * d[-1]
        for row, e in ((0, ends[0]), (-1, ends[1])):
            if e is not None:
                a[row] = 0
                a[row, row], rhs[row] = 1, e
        m = np.linalg.solve(a, rhs)
        if hold:                                 # held back where the points turn or level off
            lo = np.vstack([d[:1], d])
            hi = np.vstack([d, d[-1:]])
            small = np.minimum(np.abs(lo), np.abs(hi))
            same = np.sign(lo) == np.sign(hi)
            sign = np.sign(hi)
            m = np.where(same, sign * np.clip(sign * m, 0, 3 * small), 0.0)
    for row, e in ((0, ends[0]), (-1, ends[1])):
        if e is not None:
            m[row] = e
    return m.reshape(y.shape)


def follow(x: np.ndarray, y: np.ndarray, m: np.ndarray, at: np.ndarray) -> np.ndarray:
    """The curve through (x, y) with slopes m, read at *at*."""
    at = np.asarray(at, float)
    if len(x) == 1:
        return np.broadcast_to(y[0], at.shape + y.shape[1:]).astype(float)
    k = np.clip(np.searchsorted(x, at, side="right") - 1, 0, len(x) - 2)
    h = x[k + 1] - x[k]
    t = np.clip((at - x[k]) / h, 0.0, 1.0)
    shape = t.shape + (1,) * (y.ndim - 1)
    t, h = t.reshape(shape), h.reshape(shape)
    return ((2 * t**3 - 3 * t**2 + 1) * y[k] + (t**3 - 2 * t**2 + t) * h * m[k]
            + (3 * t**2 - 2 * t**3) * y[k + 1] + (t**3 - t**2) * h * m[k + 1])


def _basis(knots: np.ndarray, degree: int, x: np.ndarray) -> np.ndarray:
    """Every B-spline basis function of the flat knots, at every x."""
    spans = len(knots) - 1
    n = np.zeros((len(x), spans))
    last = int(np.searchsorted(knots, knots[-1], side="left")) - 1
    for i in range(spans):
        n[:, i] = (x >= knots[i]) & (x < knots[i + 1])
    n[x >= knots[-1]] = 0.0
    n[x >= knots[-1], last] = 1.0
    for d in range(1, degree + 1):
        m = np.zeros((len(x), spans - d))
        for i in range(spans - d):
            a, b = knots[i + d] - knots[i], knots[i + d + 1] - knots[i + 1]
            if a > 0:
                m[:, i] += (x - knots[i]) / a * n[:, i]
            if b > 0:
                m[:, i] += (knots[i + d + 1] - x) / b * n[:, i + 1]
        n = m
    return n


def _solve(a: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """a · out = rows along the second axis of an (M, N, 3) array."""
    m, n, _ = rows.shape
    out = np.linalg.solve(a, rows.transpose(1, 0, 2).reshape(n, -1))
    return out.reshape(-1, m, 3).transpose(1, 0, 2)


def _through_open(rows: np.ndarray, v: np.ndarray):
    """Poles, knots, multiplicities and degree of splines through each row's points."""
    n = len(v)
    p = min(3, n - 1)
    inner = v[2:n - 2] if n > 4 else v[:0]
    flat = np.concatenate([[v[0]] * (p + 1), inner, [v[-1]] * (p + 1)])
    poles = _solve(_basis(flat, p, v), rows)
    return poles, np.concatenate([v[:1], inner, v[-1:]]), [p + 1] + [1] * len(inner) + [p + 1], p


def _through_closed(rows: np.ndarray, v: np.ndarray):
    """The same for closed loops: *v* has one more value than a row has points (the way round)."""
    n, turn = len(v) - 1, v[-1] - v[0]
    around = np.concatenate([v[n - 3:n] - turn, v, v[1:4] + turn])
    full = _basis(around, 3, v[:n])
    a = full[:, :n].copy()
    a[:, :3] += full[:, n:n + 3]
    loop = _solve(a, rows)
    loop = np.concatenate([loop, loop[:, :3]], axis=1)
    # The same curve with its ends pinned at v[0], which is the form OpenCascade is easiest with.
    flat = np.concatenate([[v[0]] * 4, v[1:-1], [v[-1]] * 4])
    m = len(flat) - 4
    at = np.array([flat[j + 1:j + 4].mean() for j in range(m)])
    values = np.einsum("kj,mjc->mkc", _basis(around, 3, at), loop)
    poles = _solve(_basis(flat, 3, at), values)
    poles[:, -1] = poles[:, 0]
    return poles, v, [4] + [1] * (len(v) - 2) + [4], 3


def between(rows: np.ndarray, closed: bool) -> np.ndarray:
    """Where the curves through each row's points run, half way from each point to the next. (A
    closed row ends with the point it starts with.)"""
    v = _steps(rows, closed=False)
    poles, knots, mults, degree = _through_closed(rows[:, :-1], v) if closed else _through_open(rows, v)
    return np.einsum("kj,mjc->mkc", _basis(np.repeat(knots, mults), degree, (v[1:] + v[:-1]) / 2), poles)


# ── Outlines ─────────────────────────────────────────────────────────────────

def respace(points: np.ndarray, count: int) -> np.ndarray:
    """*count* points along an open run of points, spaced half by distance and half by how much
    the run turns, so a tight corner gets its share. (A run that hardly turns is spaced by
    distance alone: shared out by next to nothing, its points would jump about between rows.)"""
    step = np.diff(points, axis=0)
    size = np.linalg.norm(step, axis=1)
    angle = np.unwrap(np.arctan2(step[:, 1], step[:, 0]))
    turn = np.abs(np.diff(angle))
    turn = (np.append(turn, 0) + np.append(0, turn)) / 2
    weight = size / max(size.sum(), 1e-300)
    weight = weight + np.minimum(turn / max(turn.sum(), 1.0), 8 * weight)     # (never a crowd at a sharp corner)
    s = np.concatenate([[0], np.cumsum(weight)])
    return np.column_stack([np.interp(np.linspace(0, s[-1], count), s, points[:, i]) for i in (0, 1)])


def inset(loop: np.ndarray, pace: np.ndarray, bend: np.ndarray, wall: float, floors: list,
          ends: tuple, count: int):
    """A convex outline moved in by *wall*: *count* points up its right side from the bottom to
    the top, then as many down its left, or None when there is no room left.

    *pace* and *bend* are the first and second rates of change of the points along the body, for
    the wall is measured square to the surface, not just within the section. *floors* are flat
    sides, as (normal y, normal z, level along it), and may be moved out instead of in. *ends*
    are the y of the lowest and highest points, where the two sides are divided.

    Every tangent of the outline is moved in, and what is inside them all is the room there is:
    where the outline turns more tightly than the wall, that leaves a corner.
    """
    step = np.roll(loop, -1, axis=0) - loop
    size = np.linalg.norm(step, axis=1)
    sides = size > 1e-9 * size.max()
    for ny, nz, _ in floors:                     # the flat side itself is dealt with as a floor
        level = np.abs(step @ [ny, nz]) < 1e-9 * np.maximum(size, 1e-30)
        out = loop @ [ny, nz]
        sides &= ~(level & (out > out.max() - 1e-9 * size.sum()) & (size > 0.5 * size.max()))
    normal = np.column_stack([step[:, 1], -step[:, 0]])[sides] / size[sides, None]

    def between(a):
        return (a + np.roll(a, -1, axis=0))[sides] / 2

    here, rate, change = between(loop), (between(pace) * normal).sum(axis=1), (between(bend) * normal).sum(axis=1)
    # How far in the surface next door reaches, where the body bulges along its length.
    away = np.linspace(-2 * wall, 2 * wall, 41)[:, None]
    near = np.minimum(change, 0)
    depth = (wall * np.hypot(1, rate + near * away) + near * away**2 / 2).max(axis=0)
    lines = np.column_stack([normal, (here * normal).sum(axis=1) - depth])
    room = _inside(np.concatenate([lines, np.array(floors).reshape(-1, 3)]), loop)
    if room is None:
        return None
    pts, line = room
    run = []
    for k, p in enumerate(pts):
        q = pts[(k + 1) % len(pts)]
        if line[k] >= len(lines):                                # along a flat side
            run += [p, None]
            continue
        parts = math.ceil(np.linalg.norm(q - p) / (0.01 * size.sum()))
        run += [p + (q - p) * t / parts for t in range(parts)]
    if sum(p is None for p in run) < len(floors):            # no room as far as a flat side
        return None
    return _halves(run, ends, count, wall)


def _inside(lines: np.ndarray, around: np.ndarray):
    """The convex outline inside every one of *lines* (normal y, normal z, level along it), and
    which of them runs on from each of its points; None when nothing is."""
    lo, hi = around.min(axis=0), around.max(axis=0)
    pad = np.ptp(around, axis=0).max()
    lo, hi = lo - pad, hi + pad
    pts, line = np.array([lo, [hi[0], lo[1]], hi, [lo[0], hi[1]]]), np.full(4, -1)
    for k, (ny, nz, level) in enumerate(lines):
        over = pts @ [ny, nz] - level
        out = over > 1e-12 * pad
        if not out.any():
            continue
        if out.all():
            return None
        n, worst = len(pts), int(np.argmax(over))
        within = np.flatnonzero(~np.roll(out, -worst))
        a, b = (worst + within[-1]) % n, (worst + within[0] - 1) % n         # the last points in and out
        cut = [pts[i] + (pts[(i + 1) % n] - pts[i]) * over[i] / (over[i] - over[(i + 1) % n]) for i in (a, b)]
        kept = (b + 1 + np.arange((a - b) % n)) % n
        pts = np.concatenate([cut[1:], pts[kept], cut[:1]])
        line = np.concatenate([line[[b]], line[kept], [k]])
    return pts, line


def _halves(run: list, ends: tuple, count: int, wall: float):
    """A closed run of points (None where a flat side is) as *count* points up its right side
    and *count* down its left."""
    flat = np.array([p for p in run if p is not None])
    lo, hi = flat.min(axis=0), flat.max(axis=0)
    if (hi - lo).min() < 0.3 * wall:
        return None
    middle = (lo + hi) / 2
    loop = []                                    # with the dividing points added, and marked
    marks = {}
    n = len(run)
    for k, p in enumerate(run):
        q = run[(k + 1) % n]
        if p is None:
            marks["low" if run[k - 1][1] < middle[1] else "high"] = (len(loop) - 1, len(loop))
            continue
        loop.append(p)
        if q is None:
            continue
        for name, y, below in (("low", ends[0], True), ("high", ends[1], False)):
            y = min(max(y, lo[0] + 0.2 * (hi[0] - lo[0])), hi[0] - 0.2 * (hi[0] - lo[0]))
            if (p[1] < middle[1]) == below and (q[1] < middle[1]) == below and (p[0] - y) * (q[0] - y) <= 0 \
                    and p[0] != q[0] and name not in marks:
                loop.append(p + (np.asarray(q) - p) * (y - p[0]) / (q[0] - p[0]))
                marks[name] = (len(loop) - 1, len(loop) - 1)
    if len(marks) < 2:
        return None
    pts, n = np.array(loop), len(loop)

    def part(a, b):
        return respace(pts[np.arange(a, b + 1 if b >= a else b + n + 1) % n], count)

    right, left = part(marks["low"][1] % n, marks["high"][0]), part(marks["high"][1] % n, marks["low"][0])
    if marks["high"][0] == marks["high"][1]:
        left = left[1:]
    if marks["low"][0] == marks["low"][1]:
        left = left[:-1]
    return np.concatenate([right, left])


def tangled(loop: np.ndarray):
    """A point where a closed run of (u, v) points crosses itself, or None."""
    a, b = loop, np.roll(loop, -1, axis=0)
    n = len(loop)
    d = b - a

    def side(p, q, r):                           # of each r from each line p→q
        line, to = (q - p)[:, None], r[None] - p[:, None]
        return line[..., 0] * to[..., 1] - line[..., 1] * to[..., 0]

    cross = (side(a, b, a) * side(a, b, b) < 0) & (side(a, b, a) * side(a, b, b) < 0).T
    i, j = np.nonzero(np.triu(cross, 2))
    keep = (j - i) < n - 1
    if not np.any(keep):
        return None
    i, j = int(i[keep][0]), int(j[keep][0])
    gap = a[j] - a[i]
    t = (gap[0] * d[j, 1] - gap[1] * d[j, 0]) / (d[i, 0] * d[j, 1] - d[i, 1] * d[j, 0])
    return (a[i] + d[i] * t).tolist()


# ── The skin ─────────────────────────────────────────────────────────────────

def skin(rows: np.ndarray, along: np.ndarray, tangents: np.ndarray | None = None,
         corners: list[int] | None = None, around: list | None = None) -> Skin:
    """A surface through *rows*, an (M, N, 3) array: M closed loops of N points in step.

    *along* is a parameter per row; *tangents* the rate of change of each point with it (None
    joins the rows with straight lines). *corners* are the columns where every loop turns a
    corner: the surface is one face per side between them, or one smooth face without any.
    *around* is a parameter per column for each side, for skins that must meet others exactly.
    """
    rows = np.asarray(rows, float)
    cuts = [0, len(rows) - 1] if tangents is not None else list(range(len(rows)))
    columns = _sides(rows.shape[1], corners)
    # One parameter round the body for every row, so the pieces meet exactly where they join.
    around = around or steps_around(rows, corners)
    if not corners:
        rows, tangents, around = _turned(rows, tangents, around)
    rows = rows.copy()
    for end in (rows[0], rows[-1]):
        if _shut(end) and np.ptp(end, axis=0).max() >= _SEW:
            # Closed to a line, where the sides meet each other: evenly spaced, so they match.
            for side, v in zip(columns, around):
                if side is None:
                    raise SkinError("a smooth body can't close to a line")
                end[side] = end[side[0]] + np.outer(v, end[side[-1]] - end[side[0]])
    faces = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        for side, v in zip(columns, around):
            take = slice(a, b + 1)
            pts = rows[take] if side is None else rows[take][:, side]
            if tangents is None:
                tan = None
            else:
                tan = tangents[take] if side is None else tangents[take][:, side]
            faces += _faces(pts, along[take], tan, v, closed=side is None, halves=len(columns) == 1)
    return Skin(faces, _loop(rows[0], columns, around), _loop(rows[-1], columns, around))


def _sides(n: int, corners) -> list:
    """The columns of each side between *corners*, or [None] for one smooth loop."""
    corners = sorted(set(corners or []))
    if not corners:
        return [None]
    return [np.arange(a, (b if b > a else b + n) + 1) % n for a, b in zip(corners, corners[1:] + corners[:1])]


def steps_around(rows: np.ndarray, corners=None) -> list:
    return [_steps(rows if side is None else rows[:, side], side is None)
            for side in _sides(rows.shape[1], corners)]


def _steps(rows: np.ndarray, closed: bool) -> np.ndarray:
    """One parameter per column, by the distance between columns over every row."""
    pts = np.concatenate([rows, rows[:, :1]], axis=1) if closed else rows
    step = np.linalg.norm(np.diff(pts, axis=1), axis=2).sum(axis=0)
    if step.min() <= 1e-9 * step.sum():
        raise SkinError("two points of a section fall in the same place")
    return np.concatenate([[0.0], np.cumsum(step / step.sum())])


def _turned(rows, tangents, around):
    """A smooth loop begun where its two faces are to meet: between the middle of a side and the
    middle of the top, since a body is most often cut just there, and OpenCascade loses its way
    when a cut runs along the line where two faces meet."""
    q = 3 * rows.shape[1] // 16
    v = around[0]
    v = np.concatenate([v[q:-1] - v[q], v[:q + 1] + v[-1] - v[q]])
    return (np.roll(rows, -q, axis=1), None if tangents is None else np.roll(tangents, -q, axis=1), [v])


def _faces(rows: np.ndarray, u: np.ndarray, tangents, v: np.ndarray, closed: bool, halves: bool) -> list:
    """The face of one side of a body, or two *halves* of it where one side goes all the way round:
    OpenCascade drills and saves a face that meets itself wrongly (the hole can vanish, or be all
    that's kept)."""
    if not closed and (plane := _plane(rows)) is not None:
        face = _flat_face(rows, u, tangents, v, plane)
        if face is not None:
            return [face]
    if tangents is None:
        control, uk, um, du = rows, u, [2] + [1] * (len(u) - 2) + [2], 1
    else:
        control, uk, um, du = _hermite(rows, u, tangents), u, [4] + [2] * (len(u) - 2) + [4], 3
    poles, vk, vm, dv = (_through_closed if closed else _through_open)(control, v)
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    faces = []
    for part in _split(v) if halves else [None]:
        surface = _surface(poles, uk, um, du, vk, vm, dv)
        if part:
            surface.Segment(u[0], u[-1], *part)
        mk = BRepBuilderAPI_MakeFace(surface, 1e-6)
        if not mk.IsDone():
            raise SkinError("the sections don't make a surface")
        faces.append(mk.Face())
    return faces


def _split(v: np.ndarray) -> list:
    middle = v[(len(v) - 1) // 2]
    return [(v[0], middle), (middle, v[-1])]


def _hermite(rows: np.ndarray, u: np.ndarray, tangents: np.ndarray) -> np.ndarray:
    """Control rows of the curves through *rows* with those tangents (cubic, smooth at each)."""
    h = np.diff(u)[:, None, None] / 3
    out = np.empty((2 * len(rows),) + rows.shape[1:])
    out[0], out[-1] = rows[0], rows[-1]
    out[1:-1:2] = rows[:-1] + h * tangents[:-1]
    out[2::2][:len(rows) - 1] = rows[1:] - h * tangents[1:]
    return out


def _plane(rows: np.ndarray):
    """(a point, the unit normal) of the plane a patch of points lies in, or None."""
    pts = rows.reshape(-1, 3)
    c = pts.mean(axis=0)
    _, size, axes = np.linalg.svd(pts - c, full_matrices=False)
    if size[1] < 1e-9 or np.max(np.abs((pts - c) @ axes[2])) > _FLAT:
        return None
    return c, axes[2]


def _flat_face(rows, u, tangents, v, plane):
    """A patch lying in a plane, as a piece of that plane (holes and selections need to know)."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
    from OCP.gp import gp_Pln

    from .build import _gdir, _pnt
    edges = [edge(rows[0], v), smooth_edge(rows[:, -1], u, None if tangents is None else tangents[:, -1]),
             edge(rows[-1][::-1], v[-1] - v[::-1]),
             smooth_edge(rows[:, 0], u, None if tangents is None else tangents[:, 0])]
    wire = BRepBuilderAPI_MakeWire()
    for e in edges:
        if e is not None:
            wire.Add(e)
            if not wire.IsDone():
                return None
    mk = BRepBuilderAPI_MakeFace(gp_Pln(_pnt(plane[0]), _gdir(plane[1])), wire.Wire(), True)
    if not mk.IsDone():
        return None
    from .build import _is_valid
    return mk.Face() if _is_valid(mk.Face()) else None


def edge(points: np.ndarray, v: np.ndarray):
    """The curve through a row of points, as a line when it is one. None if it has no length."""
    if np.ptp(points, axis=0).max() < _SEW:
        return None
    if _straight(points):
        return _line(points[0], points[-1])
    poles, knots, mults, p = _through_open(points[None], v)
    return _curve_edge(poles[0], knots, mults, p)


def smooth_edge(points: np.ndarray, u: np.ndarray, tangents):
    """The curve through points with those tangents at each, as a line when it is one."""
    if np.ptp(points, axis=0).max() < _SEW:
        return None
    if tangents is None:
        return _line(points[0], points[-1])
    control = _hermite(points[:, None], u, np.asarray(tangents)[:, None])[:, 0]
    if _straight(control):
        return _line(points[0], points[-1])
    return _curve_edge(control, u, [4] + [2] * (len(u) - 2) + [4], 3)


def _straight(points: np.ndarray) -> bool:
    d = points[-1] - points[0]
    size = np.linalg.norm(d)
    if size < _SEW:
        return False
    d /= size
    off = points - points[0]
    return bool(np.max(np.linalg.norm(off - np.outer(off @ d, d), axis=1)) < _FLAT)


def _shut(row: np.ndarray) -> bool:
    """Whether a section has closed to a point or a line."""
    size = np.linalg.svd(row - row.mean(axis=0), compute_uv=False) / math.sqrt(len(row))
    return bool(size[1] < _SEW)


def _loop(row: np.ndarray, columns, steps) -> list | None:
    """The edges round one end of a skin, or None where it has closed."""
    if _shut(row):
        return None
    edges = []
    for side, v in zip(columns, steps):
        if len(columns) == 1:                    # two faces, so two edges
            curve = _through_closed(row[None], v) if side is None else _through_open(row[None, side], v)
            edges += [_curve_edge(curve[0][0], *curve[1:], part) for part in _split(v)]
        elif (made := edge(row[side], v)) is not None:
            edges.append(made)
    return edges


# ── Closing it up ────────────────────────────────────────────────────────────

def solid(outer: Skin, inner: Skin | None = None, open_start: bool = False, open_end: bool = False):
    """A solid from a skin: flat ends where it doesn't close by itself, and the space inside
    *inner* left empty. An end that is *open* is a ring between the two skins."""
    faces = list(outer.faces)
    void = list(inner.faces) if inner else []
    for which, is_open in (("start", open_start), ("end", open_end)):
        out, into = getattr(outer, which), getattr(inner, which) if inner else None
        if is_open and out and into:
            faces.append(_cap(out, into))
            continue
        if out:
            faces.append(_cap(out))
        if into:
            void.append(_cap(into))
    if inner is None:
        return enclose([faces])
    if open_start or open_end:
        return enclose([faces + void])
    return enclose([faces, void])


def flat(points: np.ndarray, corners=None):
    """The flat face inside one closed loop of points."""
    rows = np.asarray(points, float)[None]
    return _cap(_loop(rows[0], _sides(rows.shape[1], corners), steps_around(rows, corners)))


def _cap(loop: list, hole: list | None = None):
    """The flat face inside a loop of edges (round a hole, if there is one)."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    mk = BRepBuilderAPI_MakeFace(_wire(loop), True)
    if not mk.IsDone():
        raise SkinError("an end of the body isn't flat")
    face = mk.Face()
    if hole:
        from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
        from OCP.TopAbs import TopAbs_FACE
        from OCP.TopExp import TopExp_Explorer
        from OCP.TopoDS import TopoDS
        cut = BRepAlgoAPI_Cut(face, _cap(hole))
        found = TopExp_Explorer(cut.Shape(), TopAbs_FACE) if cut.IsDone() else None
        if found is None or not found.More():
            raise SkinError("the wall is too thick for the open end")
        face = TopoDS.Face_s(found.Current())
    return face


def _wire(edges: list):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeWire
    wire = BRepBuilderAPI_MakeWire()
    for e in edges:
        wire.Add(e)
        if not wire.IsDone():
            raise SkinError("a section's outline doesn't join up")
    return wire.Wire()


def enclose(groups: list[list]):
    """One solid from groups of faces: the first encloses it, any others enclose hollows."""
    from OCP.BRep import BRep_Builder
    from OCP.BRepLib import BRepLib
    from OCP.TopoDS import TopoDS_Solid

    from .build import _is_valid
    builder, out = BRep_Builder(), TopoDS_Solid()
    builder.MakeSolid(out)
    for k, faces in enumerate(groups):
        alone = TopoDS_Solid()
        builder.MakeSolid(alone)
        shell = sew(faces)
        builder.Add(alone, shell)
        if not BRepLib.OrientClosedSolid_s(alone):
            raise SkinError("the skin doesn't close")
        shell = _first_shell(alone)
        builder.Add(out, shell if k == 0 else shell.Reversed())
    _loosen(out)
    if not _is_valid(out):
        raise SkinError("the skin doesn't make a valid solid")
    return out


def _loosen(body) -> None:
    """Own up to how far the curves round a body's flat ends may be from the true ones, so that a
    cylinder set on a round end shares its rim instead of crossing it all the way round."""
    from OCP.BRep import BRep_Builder
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Line, GeomAbs_Plane
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_VERTEX
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    from .build import _bounds
    lo, hi = _bounds(body)
    far = max(_ROUND * float(np.linalg.norm(hi - lo)), 1e-5)
    builder = BRep_Builder()
    faces = TopExp_Explorer(body, TopAbs_FACE)
    while faces.More():
        face = TopoDS.Face_s(faces.Current())
        faces.Next()
        if BRepAdaptor_Surface(face, False).GetType() != GeomAbs_Plane:
            continue
        edges = TopExp_Explorer(face, TopAbs_EDGE)
        while edges.More():
            e = TopoDS.Edge_s(edges.Current())
            edges.Next()
            if BRepAdaptor_Curve(e).GetType() == GeomAbs_Line:
                continue
            builder.UpdateEdge(e, far)
            ends = TopExp_Explorer(e, TopAbs_VERTEX)
            while ends.More():
                builder.UpdateVertex(TopoDS.Vertex_s(ends.Current()), far)
                ends.Next()


def sew(faces: list):
    """Faces joined along the edges they share into one closed shell."""
    from OCP.BRep import BRep_Builder
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Sewing
    from OCP.TopoDS import TopoDS_Shell

    if len(faces) > 1:
        join = BRepBuilderAPI_Sewing(_SEW)
        for f in faces:
            join.Add(f)
        join.Perform()
        shape = join.SewedShape()
        if shape.IsNull() or join.NbFreeEdges():
            raise SkinError("the faces don't join up into a closed body")
        shell = _first_shell(shape)
        if shell is not None:
            return shell
        raise SkinError("the faces don't join up into a closed body")
    builder, shell = BRep_Builder(), TopoDS_Shell()
    builder.MakeShell(shell)
    builder.Add(shell, faces[0])
    shell.Closed(True)
    return shell


def _first_shell(shape):
    from OCP.TopAbs import TopAbs_SHELL
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    ex = TopExp_Explorer(shape, TopAbs_SHELL)
    return TopoDS.Shell_s(ex.Current()) if ex.More() else None


# ── Does it cross itself? ────────────────────────────────────────────────────

def crossing(rows: np.ndarray, along: np.ndarray, tangents=None, corners=None):
    """Where a skin passes through itself, as (the row before, a point), or None.

    Looked for on a net of triangles: a coarse one first, then a fine one around anything the
    coarse one finds, since flat triangles on a thin curved body can touch where it doesn't.
    """
    found = _net_crossing(rows, along, tangents, corners, between=1, most=24, near=None)
    if found is None:
        return None
    found = _net_crossing(rows, along, tangents, corners, between=4, most=96, near=found)
    return None if found is None else (found[0], found[1][0])


def _net_crossing(rows, along, tangents, corners, between, most, near):
    m, n, _ = rows.shape
    keep = np.unique(np.concatenate([np.linspace(0, n, min(n, most), endpoint=False).astype(int),
                                     np.array(corners or [], int)]))
    pts = rows[:, keep]
    w = along
    if tangents is not None and between:
        w = np.unique(np.concatenate([along[:-1] + np.diff(along) * k / (between + 1) for k in range(between + 1)]
                                     + [along[-1:]]))
        pts = follow(along, pts, tangents[:, keep], w)
    m, n = pts.shape[:2]
    i, j = np.meshgrid(np.arange(m - 1), np.arange(n), indexing="ij")
    i, j = i.ravel(), j.ravel()
    a, b, c, d = pts[i, j], pts[i, (j + 1) % n], pts[i + 1, j], pts[i + 1, (j + 1) % n]
    tris = np.concatenate([np.stack([a, b, d], axis=1), np.stack([a, d, c], axis=1)])
    ii, jj = np.tile(i, 2), np.tile(j, 2)
    lo, hi = tris.min(axis=1), tris.max(axis=1)
    real = np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1) > 1e-12
    if near is not None:
        box = near[1]
        pad = 0.02 * np.ptp(pts.reshape(-1, 3), axis=0).max()
        real &= np.all(lo <= box.max(axis=0) + pad, axis=1) & np.all(hi >= box.min(axis=0) - pad, axis=1)
    pick = np.flatnonzero(real)
    tris, ii, jj, lo, hi = tris[pick], ii[pick], jj[pick], lo[pick], hi[pick]
    if len(tris) > 12000:                        # can't happen but for an enormous near region
        return near
    hits = []
    for start in range(0, len(tris), 500):
        part = slice(start, start + 500)
        touch = np.ones((len(tris[part]), len(tris)), bool)
        for x in range(3):
            touch &= (lo[part, None, x] < hi[None, :, x]) & (hi[part, None, x] > lo[None, :, x])
        p, q = np.nonzero(touch)
        p = p + start
        gap = np.abs(jj[p] - jj[q])
        apart = (np.abs(ii[p] - ii[q]) > 1) | (np.minimum(gap, n - gap) > 1)
        p, q = p[apart], q[apart]
        if len(p):
            for e in range(3):
                hit, at = _pierces(tris[p, e], tris[p, (e + 1) % 3], tris[q])
                if np.any(hit):
                    hits.append((ii[p][hit], at[hit]))
    if not hits:
        return None
    rows_hit = np.concatenate([h[0] for h in hits])
    at = np.concatenate([h[1] for h in hits])
    first = int(np.argmin(rows_hit))
    order = np.argsort(np.linalg.norm(at - at[first], axis=1))
    row = int(np.clip(np.searchsorted(along, w[rows_hit[first]], side="right") - 1, 0, len(along) - 2))
    return row, at[order]


def _pierces(a: np.ndarray, b: np.ndarray, tri: np.ndarray):
    """Which segments a→b pass through the inside of their triangle, and where."""
    d = b - a
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    h = np.cross(d, e2)
    det = (e1 * h).sum(axis=1)
    scale = np.linalg.norm(d, axis=1) * np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1)
    ok = np.abs(det) > 1e-9 * np.maximum(scale, 1e-300)
    f = 1 / np.where(ok, det, 1.0)
    s = a - tri[:, 0]
    u = f * (s * h).sum(axis=1)
    q = np.cross(s, e1)
    v = f * (d * q).sum(axis=1)
    t = f * (e2 * q).sum(axis=1)
    e = 1e-4
    hit = ok & (u > e) & (v > e) & (u + v < 1 - e) & (t > e) & (t < 1 - e)
    return hit, a + d * t[:, None]


# ── OpenCascade's own types ──────────────────────────────────────────────────

def _surface(poles, uk, um, du, vk, vm, dv):
    from OCP.Geom import Geom_BSplineSurface
    from OCP.gp import gp_Pnt
    from OCP.TColgp import TColgp_Array2OfPnt
    grid = TColgp_Array2OfPnt(1, poles.shape[0], 1, poles.shape[1])
    for i, row in enumerate(poles.tolist(), start=1):
        for j, (x, y, z) in enumerate(row, start=1):
            grid.SetValue(i, j, gp_Pnt(x, y, z))
    return Geom_BSplineSurface(grid, _reals(uk), _reals(vk), _whole(um), _whole(vm), du, dv, False, False)


def _curve_edge(poles, knots, mults, degree, part=None):
    """The edge along a curve, or along the *part* of it between two parameters."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
    from OCP.Geom import Geom_BSplineCurve
    from OCP.gp import gp_Pnt
    from OCP.TColgp import TColgp_Array1OfPnt
    row = TColgp_Array1OfPnt(1, len(poles))
    for i, (x, y, z) in enumerate(poles.tolist(), start=1):
        row.SetValue(i, gp_Pnt(x, y, z))
    curve = Geom_BSplineCurve(row, _reals(knots), _whole(mults), degree, False)
    if part:
        curve.Segment(*part)
    mk = BRepBuilderAPI_MakeEdge(curve)
    if not mk.IsDone():
        raise SkinError("an edge of the body has no length")
    return mk.Edge()


def _line(a, b):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge

    from .build import _pnt
    mk = BRepBuilderAPI_MakeEdge(_pnt(a), _pnt(b))
    if not mk.IsDone():
        raise SkinError("an edge of the body has no length")
    return mk.Edge()


def _reals(values):
    from OCP.TColStd import TColStd_Array1OfReal
    out = TColStd_Array1OfReal(1, len(values))
    for i, v in enumerate(values, start=1):
        out.SetValue(i, float(v))
    return out


def _whole(values):
    from OCP.TColStd import TColStd_Array1OfInteger
    out = TColStd_Array1OfInteger(1, len(values))
    for i, v in enumerate(values, start=1):
        out.SetValue(i, int(v))
    return out
