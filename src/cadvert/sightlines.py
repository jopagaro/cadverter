"""What you see of a building from one side: its flat faces projected, with hidden lines taken out.

A building is all flat faces, so this is done exactly and quickly with plain arithmetic: every
edge is cut where another crosses it in the view, and each piece is kept if no face lies in front
of its middle. Doing it here rather than with the kernel's own hidden-line pass also tells, for
each line, what lies on either side of it — open sky, or something further back — which is what
decides its pen: a drafter draws the outline of a building heavier than a step in a wall, and that
heavier than a glazing bar.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

OUTLINE, PROFILE, EDGE, FINE = 4, 3, 2, 1  # pens, heaviest first
_IN_FRONT = 2.0            # mm a face must be nearer to hide something
_STEP = 120.0              # mm between the two sides of a line for it to be more than a crease
_FAR = 600.0               # and for one part to stand clear of another, as a garage does in front of a house
_CHUNK = 1500              # points tested at a time


class Face(NamedTuple):
    """A flat face: loops of (x, y, z), the way it faces, and what it belongs to."""
    loops: list
    normal: tuple
    kind: str


class View(NamedTuple):
    """Where you stand: ``right`` and ``up`` are the page's axes, ``ahead`` is the way you look."""
    right: tuple
    up: tuple
    ahead: tuple

    def flat(self, points) -> np.ndarray:
        """(across, up, how far away) for each point."""
        return np.asarray(points, float) @ np.array([self.right, self.up, self.ahead], float).T


class Line(NamedTuple):
    """A visible line on the page, with its pen and what it is an edge of."""
    a: tuple[float, float]
    b: tuple[float, float]
    pen: int
    kind: str


class Scene:
    """The faces turned towards you, ready to ask what hides what."""

    def __init__(self, faces: list[Face], view: View):
        self.faces: list[Face] = []
        self.flat: list[list[np.ndarray]] = []
        self.planes: list[tuple[float, float, float]] = []        # how far away at (u, v): a·u + b·v + c
        axes = np.array([view.right, view.up, view.ahead], float)
        for face in faces:
            n = axes @ np.array(face.normal, float)
            if n[2] > -1e-3:
                continue                                          # edge on, or facing away
            loops = [view.flat(loop) for loop in face.loops]
            p = loops[0][0]
            self.faces.append(face)
            self.flat.append(loops)
            self.planes.append((-n[0] / n[2], -n[1] / n[2], (n @ p) / n[2]))
        segments, owner = [], []
        for k, loops in enumerate(self.flat):
            for loop in loops:
                segments.append(np.hstack([loop[:, :2], np.roll(loop[:, :2], -1, axis=0)]))
                owner += [k] * len(loop)
        self.segments = np.vstack(segments) if segments else np.empty((0, 4))
        self.owner = np.array(owner, int)
        self.starts = np.flatnonzero(np.r_[True, self.owner[1:] != self.owner[:-1]]) if len(owner) else np.empty(0, int)

    def covering(self, points: np.ndarray) -> np.ndarray:
        """For each point of the page, how far away each face there is: infinity where it isn't."""
        if not len(self.planes):
            return np.full((len(points), 1), np.inf)
        ax, ay, bx, by = self.segments.T
        planes = np.array(self.planes)
        out = np.empty((len(points), len(planes)))
        rise = np.where(by == ay, 1.0, by - ay)
        for k in range(0, len(points), _CHUNK):
            x, y = points[k:k + _CHUNK, 0:1], points[k:k + _CHUNK, 1:2]
            hits = ((ay > y) != (by > y)) & (x < (bx - ax) * (y - ay) / rise + ax)
            odd = np.add.reduceat(hits, self.starts, axis=1) % 2 == 1
            away = x * planes[:, 0] + y * planes[:, 1] + planes[:, 2]
            out[k:k + _CHUNK] = np.where(odd, away, np.inf)
        return out


def visible_lines(scene: Scene) -> list[Line]:
    """The edges you can see, joined into the longest straight lines they make."""
    edges = _edges(scene)
    if not edges:
        return []
    a = np.array([e[0] for e in edges])
    b = np.array([e[1] for e in edges])
    cuts = _cuts(a, b)
    first, last, which = [], [], []
    for k, ts in enumerate(cuts):
        for t0, t1 in zip(ts, ts[1:]):
            first.append(t0)
            last.append(t1)
            which.append(k)
    t0, t1, which = np.array(first)[:, None], np.array(last)[:, None], np.array(which)
    p, q = a[which] + (b[which] - a[which]) * t0, a[which] + (b[which] - a[which]) * t1
    middle = (p + q) / 2
    seen = scene.covering(middle[:, :2]).min(axis=1) > middle[:, 2] - _IN_FRONT
    p, q, middle, which = p[seen], q[seen], middle[seen], which[seen]
    if not len(p):
        return []
    way = q[:, :2] - p[:, :2]
    side = np.stack([-way[:, 1], way[:, 0]], axis=1) / np.maximum(np.hypot(*way.T), 1e-9)[:, None] * 4.0
    left = scene.covering(middle[:, :2] + side).min(axis=1)
    right = scene.covering(middle[:, :2] - side).min(axis=1)
    open_ = np.isinf(left) | np.isinf(right)
    with np.errstate(invalid="ignore"):
        step = np.abs(np.where(open_, 0, left) - np.where(open_, 0, right))
    lines = []
    for k, (x, y) in enumerate(zip(p[:, :2], q[:, :2])):
        kind = edges[which[k]][2]
        pen = OUTLINE if open_[k] else PROFILE if step[k] > _FAR else EDGE if step[k] > _STEP or kind not in ("pane", "panel") else FINE
        lines.append(Line((float(x[0]), float(x[1])), (float(y[0]), float(y[1])), FINE if kind == "pane" else pen, kind))
    return _merged(lines)


def _edges(scene: Scene) -> list[tuple]:
    """Each edge of the faces in sight, once, unless it only divides a flat surface."""
    found: dict[tuple, list[int]] = {}
    ends: dict[tuple, tuple] = {}
    for k, loops in enumerate(scene.flat):
        for loop in loops:
            keys = [tuple(v) for v in np.round(loop).astype(int).tolist()]
            for i in range(len(loop)):
                j = (i + 1) % len(loop)
                if np.hypot(*(loop[i, :2] - loop[j, :2])) < 0.5:
                    continue
                key = (min(keys[i], keys[j]), max(keys[i], keys[j]))
                found.setdefault(key, []).append(k)
                ends[key] = (loop[i], loop[j])
    out = []
    for key, owners in found.items():
        if len(owners) > 1:
            n = [np.array(scene.faces[k].normal) for k in owners]
            kinds = {scene.faces[k].kind for k in owners}
            if len(kinds) == 1 and all(float(n[0] @ m) > 0.9999 for m in n[1:]):
                continue
        kind = min((scene.faces[k].kind for k in owners), key=lambda v: v == "pane")
        out.append((*ends[key], kind))
    return out


def _cuts(a: np.ndarray, b: np.ndarray) -> list[list[float]]:
    """Where along each line the others cross it or end on it, as fractions, with 0 and 1."""
    ax, ay, bx, by = a[:, 0], a[:, 1], b[:, 0], b[:, 1]
    dx, dy = bx - ax, by - ay
    length = np.hypot(dx, dy)
    out = []
    for k in range(len(a)):
        # Every line's ends as (along this one, off to its side).
        ux, uy = dx[k] / length[k], dy[k] / length[k]
        sa, sb = (ax - ax[k]) * ux + (ay - ay[k]) * uy, (bx - ax[k]) * ux + (by - ay[k]) * uy
        ha, hb = (ay - ay[k]) * ux - (ax - ax[k]) * uy, (by - ay[k]) * ux - (bx - ax[k]) * uy
        stops = [sa[np.abs(ha) < 0.5], sb[np.abs(hb) < 0.5]]
        cross = (np.minimum(ha, hb) < 0) & (np.maximum(ha, hb) > 0)
        stops.append(sa[cross] + (sb[cross] - sa[cross]) * ha[cross] / (ha[cross] - hb[cross]))
        s = np.unique(np.round(np.concatenate(stops), 2))
        s = s[(s > 1.0) & (s < length[k] - 1.0)] / length[k]
        ts = [0.0]
        for t in s.tolist():
            if (t - ts[-1]) * length[k] > 1.0:
                ts.append(t)
        out.append(ts + [1.0])
    return out


def _merged(lines: list[Line]) -> list[Line]:
    """Lines that lie on one another drawn once, with the heavier pen, and pieces in line joined."""
    groups: dict[tuple, list] = {}
    for line in lines:
        (x0, y0), (x1, y1) = line.a, line.b
        if (x1, y1) < (x0, y0):
            x0, y0, x1, y1 = x1, y1, x0, y0
        n = np.hypot(x1 - x0, y1 - y0)
        ux, uy = (x1 - x0) / n, (y1 - y0) / n
        if ux < 1e-6 and uy < 0:                                  # upright lines all run up the page
            ux, uy = -ux, -uy
        off = y0 * ux - x0 * uy
        key = (round(float(np.arctan2(uy, ux)) * 800), round(float(off)))
        key = next((k for k in ((key[0], key[1] + d) for d in (0, -1, 1)) if k in groups), key)
        group = groups.setdefault(key, [(ux, uy, off)])
        s0, s1 = x0 * group[0][0] + y0 * group[0][1], x1 * group[0][0] + y1 * group[0][1]
        group.append((min(s0, s1), max(s0, s1), line.pen, line.kind))
    out = []
    for (ux, uy, off), *spans in groups.values():
        marks = sorted({v for s in spans for v in s[:2]})
        runs: list[list] = []
        for lo, hi in zip(marks, marks[1:]):
            over = [s for s in spans if s[0] < hi - 0.25 and s[1] > lo + 0.25]
            if hi - lo < 0.5 or not over:
                continue
            _, _, pen, kind = max(over, key=lambda s: s[2])
            if runs and runs[-1][2] == pen and (runs[-1][3] == "cut") == (kind == "cut") and lo - runs[-1][1] < 0.6:
                runs[-1][1] = hi
            else:
                runs.append([lo, hi, pen, kind])
        out += [Line((s0 * ux - off * uy, s0 * uy + off * ux), (s1 * ux - off * uy, s1 * uy + off * ux), pen, kind)
                for s0, s1, pen, kind in runs]
    return out


def chained(lines: list[Line]) -> list[list[tuple[float, float]]]:
    """Lines as runs that can be drawn without lifting the pen."""
    ends: dict[tuple, list[int]] = {}
    for k, line in enumerate(lines):
        for p in (line.a, line.b):
            ends.setdefault((round(p[0]), round(p[1])), []).append(k)
    used: set[int] = set()
    out = []

    def follow(p) -> tuple | None:
        for k in ends.get((round(p[0]), round(p[1])), []):
            if k not in used:
                used.add(k)
                a, b = lines[k].a, lines[k].b
                return b if max(abs(a[0] - p[0]), abs(a[1] - p[1])) < 1.5 else a
        return None

    for k, line in enumerate(lines):
        if k in used:
            continue
        used.add(k)
        run = [line.a, line.b]
        while (nxt := follow(run[-1])) is not None:
            run.append(nxt)
        while (nxt := follow(run[0])) is not None:
            run.insert(0, nxt)
        out.append(run)
    return out


def beyond(faces: list[Face], normal: tuple, at: float) -> list[Face]:
    """The parts of faces past a plane: where position · normal > at."""
    n = np.array(normal, float)
    out = []
    for face in faces:
        loops = []
        for loop in face.loops:
            pts = np.asarray(loop, float)
            d = pts @ n - at
            if (d >= -1e-6).all():
                loops.append(loop)
                continue
            if (d <= 1e-6).all():
                continue
            kept = []
            for i in range(len(pts)):
                j = (i + 1) % len(pts)
                if d[i] >= 0:
                    kept.append(tuple(pts[i]))
                if (d[i] > 0) != (d[j] > 0) and abs(d[i] - d[j]) > 1e-9:
                    kept.append(tuple(pts[i] + (pts[j] - pts[i]) * d[i] / (d[i] - d[j])))
            if len(kept) > 2:
                loops.append(kept)
        if loops:
            out.append(face._replace(loops=loops))
    return out
