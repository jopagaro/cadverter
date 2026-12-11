"""Clash: whether two parts run into each other, and whether they come near enough to touch.

Asking the kernel for what two parts have in common is slow, and worst just where it matters:
seconds for two freeform shells that merely lie against each other, and sometimes nothing at all
for two threads a millimetre into each other. So it is worked out from the parts' surfaces as
triangles. A grid of rays is sent through the room where both are, along X, Y and Z; each ray goes
in and out of either part, and where it is inside both at once they clash.

Parts that fit closely share a film of nothing: a pin in its hole, with both a little off the true
circle for being made of flat triangles. So where a ray finds something, two more are sent through the
same point, and what the three have to say gives its real thickness, however it lies.
"""

from __future__ import annotations

from functools import cached_property

import numpy as np

FINE = 0.01                # mm; how far the triangles may be off the true surface
_ACROSS = 160              # rays along the longest side of the room two parts share
_CLOSEST = 0.1              # mm; rays needn't be closer together than this
_AT_ONCE = 1_000_000       # rays and triangles tried against each other in one go, for the memory it takes
_TRIED = 300               # places looked at in all directions, for each way the rays go


class Surface:
    """A part as triangles, (T, 3, 3), each looking outwards."""

    def __init__(self, corners: np.ndarray):
        self.corners = corners
        self.low, self.high = corners.min(axis=1), corners.max(axis=1)

    @cached_property
    def closed(self) -> bool:
        """Whether there is an inside: all that looks one way is made up for by what looks the other."""
        outwards = np.cross(self.corners[:, 1] - self.corners[:, 0], self.corners[:, 2] - self.corners[:, 0])
        return bool(np.linalg.norm(outwards.sum(axis=0)) < 1e-4 * np.linalg.norm(outwards, axis=1).sum())

    def moved(self, m: np.ndarray) -> Surface:
        corners = self.corners @ m[:3, :3].T + m[:3, 3]
        return Surface(corners if np.linalg.det(m[:3, :3]) > 0 else corners[:, ::-1])       # a mirror turns them over

    def within(self, low: np.ndarray, high: np.ndarray, skip: int | None = None) -> Surface:
        """Only the triangles that come into a box; along the axis *skip*, wherever they are."""
        axes = [k for k in range(3) if k != skip]
        keep = np.all((self.low[:, axes] <= high[axes]) & (self.high[:, axes] >= low[axes]), axis=1)
        return Surface(self.corners[keep])


def shared(a: Surface, b: Surface, low: np.ndarray, high: np.ndarray, film: float):
    """(mm³ two parts share, the box that is in), leaving out what is thinner than *film*; None if they
    share nothing. *low* and *high* are the box both are in."""
    if np.any(high - low <= film):
        return None
    spacing = max(float((high - low).max()) / _ACROSS, _CLOSEST)
    near = [[s.within(low, high, skip=k) for s in (a, b)] for k in range(3)]
    found = []
    for k in range(3):
        u, v = (k + 1) % 3, (k + 2) % 3
        # Off the middle of each step by an odd amount, so that rays don't run along edges.
        steps = [np.arange(lo + at * spacing, hi, spacing) if hi - lo > spacing else np.array([lo + at * (hi - lo)])
                 for lo, hi, at in ((low[u], high[u], 0.4637), (low[v], high[v], 0.5281))]
        rays = np.stack(np.meshgrid(*steps, indexing="ij"), axis=-1).reshape(-1, 2)
        ray, start, end = _inside_both(near[k], k, rays, _grid_hits(steps))
        long = end - start > film
        ray, start, end = ray[long], start[long], end[long]
        if not len(ray):
            continue
        pick = np.unique(np.linspace(0, len(ray) - 1, _TRIED).astype(int))
        points = np.empty((len(pick), 3))
        points[:, [u, v]], points[:, k] = rays[ray[pick]], (start[pick] + end[pick]) / 2
        # Straight through a layer lying any which way, the squares of 1/thickness add up.
        thin = 1 / (end[pick] - start[pick]) ** 2
        for other in (u, v):
            thin += 1 / np.maximum(_through(near[other], other, points), 1e-9) ** 2
        thick = thin < film ** -2
        if thick.any():
            cell = np.prod([spacing if len(s) > 1 else hi - lo for s, lo, hi in (
                (steps[0], low[u], high[u]), (steps[1], low[v], high[v]))])
            ends = points[thick].copy(), points[thick].copy()
            ends[0][:, k], ends[1][:, k] = start[pick][thick], end[pick][thick]
            found.append((len(ray) * thick.mean(), float((end - start).sum() * cell * thick.mean()),
                          ends[0].min(axis=0), ends[1].max(axis=0)))
    if not found:
        return None
    # The way that the most rays went through it is the one that measures it best.
    volume = max(found, key=lambda f: f[0])[1]
    return volume, np.min([f[2] for f in found], axis=0), np.max([f[3] for f in found], axis=0)


def _grid_hits(steps):
    """What finds the rays of a grid that may go through triangles: (T, 2) lowest and highest corners
    in; index of the triangle and of the ray out, a lot at a time."""
    def hits(low: np.ndarray, high: np.ndarray):
        first = np.stack([np.searchsorted(s, low[:, k]) for k, s in enumerate(steps)], axis=1)
        count = np.stack([np.searchsorted(s, high[:, k], "right") for k, s in enumerate(steps)], axis=1) - first
        total = count[:, 0] * count[:, 1]
        lot = np.cumsum(total) // _AT_ONCE
        for some in np.split(np.arange(len(low)), np.nonzero(np.diff(lot))[0] + 1):
            many = total[some]
            triangle = np.repeat(some, many)
            nth = np.arange(len(triangle)) - np.repeat(np.cumsum(many) - many, many)
            across = count[triangle, 1]
            yield triangle, (first[triangle, 0] + nth // np.maximum(across, 1)) * len(steps[1]) \
                + first[triangle, 1] + nth % np.maximum(across, 1)
    return hits


def _crossings(s: Surface, k: int, rays: np.ndarray, hits) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where rays along axis *k* meet a surface: which ray, how far along, and +1 going in, -1 coming out."""
    axes = [(k + 1) % 3, (k + 2) % 3]
    flat, along = s.corners[:, :, axes], s.corners[:, :, k]
    met = [(np.empty(0, int), np.empty(0), np.empty(0, int))]
    for triangle, ray in hits(s.low[:, axes], s.high[:, axes]):
        p, corner = rays[ray], [flat[triangle, i] for i in range(3)]

        def side(i: int, j: int) -> np.ndarray:
            d, e = corner[j] - corner[i], p - corner[i]
            return d[:, 0] * e[:, 1] - d[:, 1] * e[:, 0]
        weights = np.stack([side(1, 2), side(2, 0), side(0, 1)], axis=1)
        area = weights.sum(axis=1)
        inside = (np.all(weights > 0, axis=1) | np.all(weights < 0, axis=1)) & (area != 0)
        weights, area = weights[inside], area[inside]
        height = (weights * along[triangle[inside]]).sum(axis=1) / area
        met.append((ray[inside], height, np.where(area > 0, -1, 1)))
    return tuple(np.concatenate(x) for x in zip(*met))


def _inside_both(surfaces, k: int, rays: np.ndarray, hits) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(which ray, from, to) of each stretch that is inside both surfaces at once."""
    met = [_crossings(s, k, rays, hits) for s in surfaces]
    ray, at = (np.concatenate([m[i] for m in met]) for i in (0, 1))
    if not len(ray):
        return ray, at, at
    which = np.concatenate([np.full(len(m[0]), i) for i, m in enumerate(met)])
    step = np.concatenate([m[2] for m in met])
    order = np.lexsort((at, ray))
    ray, at, which, step = ray[order], at[order], which[order], step[order]
    new = np.concatenate([[True], ray[1:] != ray[:-1]])
    first = np.maximum.accumulate(np.where(new, np.arange(len(ray)), 0))        # crossing of the same ray
    last = np.concatenate([np.nonzero(new)[0][1:], [len(ray)]])[np.cumsum(new) - 1] - 1
    within = ~np.concatenate([new[1:], [True]])
    for i in (0, 1):
        depth = np.cumsum(np.where(which == i, step, 0))
        outside = np.concatenate([[0], depth])[first]
        # One that went along an edge, and so doesn't come out as often as it went in, says nothing.
        within &= (depth > outside) & (depth[last] == outside)
    start = np.nonzero(within)[0]
    return ray[start], at[start], at[start + 1]


def _through(surfaces, k: int, points: np.ndarray) -> np.ndarray:
    """How far it is, along axis *k*, through what both surfaces share at each of *points*; 0 if a
    point isn't in both."""
    rays = points[:, [(k + 1) % 3, (k + 2) % 3]]

    def hits(low, high):
        met = [np.nonzero(np.all((low <= r) & (high >= r), axis=1))[0] for r in rays]
        if met:
            yield np.concatenate(met), np.repeat(np.arange(len(rays)), [len(m) for m in met])
    ray, start, end = _inside_both(surfaces, k, rays, hits)
    out = np.zeros(len(points))
    holds = (start <= points[ray, k]) & (end >= points[ray, k])
    out[ray[holds]] = (end - start)[holds]
    return out


# ── Near enough to touch ─────────────────────────────────────────────────────

def near(a: Surface, b: Surface, low: np.ndarray, high: np.ndarray, reach: float) -> bool:
    """Whether the two come within *reach* of each other. *low* and *high* are the box to look in."""
    a, b = a.within(low, high), b.within(low - reach, high + reach)
    if not len(a.corners) or not len(b.corners):
        return False
    for i, j in _neighbours(a, b, low, high, reach):
        if _any_within(a.corners[i], b.corners[j], reach):
            return True
    return False


def _neighbours(a: Surface, b: Surface, low: np.ndarray, high: np.ndarray, reach: float, most: int = 40000):
    """Pairs of triangles whose boxes come within *reach*, in lots of at most *most*."""
    size = max(float((high - low).max()) / 48, reach)
    shape = np.maximum(np.ceil((high - low) / size).astype(int), 1)

    def cells(s: Surface, spare: float):
        """(cell, triangle) for every cell of the room that a triangle's box comes into."""
        first, last = (np.clip(((c - low) / size).astype(int), 0, shape - 1) for c in (s.low - spare, s.high + spare))
        count = last - first + 1
        total = count.prod(axis=1)
        triangle = np.repeat(np.arange(len(total)), total)
        nth = np.arange(len(triangle)) - np.repeat(np.cumsum(total) - total, total)
        x, rest = np.divmod(nth, count[triangle, 1] * count[triangle, 2])
        y, z = np.divmod(rest, count[triangle, 2])
        at = first[triangle] + np.stack([x, y, z], axis=1)
        cell = (at[:, 0] * shape[1] + at[:, 1]) * shape[2] + at[:, 2]
        order = np.argsort(cell, kind="stable")
        return cell[order], triangle[order]
    (cell_a, of_a), (cell_b, of_b) = cells(a, reach), cells(b, 0.0)
    start, end = np.searchsorted(cell_b, cell_a), np.searchsorted(cell_b, cell_a, "right")
    many = end - start
    lots = np.searchsorted(np.cumsum(many), np.arange(most, many.sum() + most, most)) + 1
    for k, m in zip(np.concatenate([[0], lots[:-1]]), lots):
        n = many[k:m]
        i = np.repeat(of_a[k:m], n)
        j = of_b[np.repeat(start[k:m], n) + np.arange(len(i)) - np.repeat(np.cumsum(n) - n, n)]
        close = np.all((a.low[i] - reach <= b.high[j]) & (a.high[i] + reach >= b.low[j]), axis=1)
        if close.any():
            yield i[close], j[close]


def _any_within(p: np.ndarray, q: np.ndarray, reach: float) -> bool:
    """Whether any triangle of *p* is within *reach* of the one of *q* beside it: at two of their
    edges, at a corner over the other's inside, or where an edge goes through it."""
    for one, other in ((p, q), (q, p)):
        normal = np.cross(other[:, 1] - other[:, 0], other[:, 2] - other[:, 0])
        length = np.linalg.norm(normal, axis=1)

        def over(points) -> np.ndarray:
            out = length > 0
            for i, j in ((0, 1), (1, 2), (2, 0)):
                side = np.cross(other[:, j] - other[:, i], points - other[:, i])
                out &= np.einsum("ij,ij->i", side, normal) >= 0
            return out
        off = [np.einsum("ij,ij->i", one[:, k] - other[:, 0], normal) for k in range(3)]
        for k in range(3):
            if ((np.abs(off[k]) <= reach * length) & over(one[:, k])).any():
                return True
            m = (k + 1) % 3
            through = off[k] * off[m] < 0
            share = np.where(through, off[k] / np.where(through, off[k] - off[m], 1), 0)[:, None]
            if (through & over(one[:, k] + share * (one[:, m] - one[:, k]))).any():
                return True
    return any(_edges_within(p[:, i], p[:, (i + 1) % 3], q[:, j], q[:, (j + 1) % 3], reach)
               for i in range(3) for j in range(3))


def _edges_within(p0, p1, q0, q1, reach: float) -> bool:
    d, e, r = p1 - p0, q1 - q0, p0 - q0
    dd, ee, de, dr, er = (np.einsum("ij,ij->i", x, y) for x, y in ((d, d), (e, e), (d, e), (d, r), (e, r)))
    dd, ee = np.maximum(dd, 1e-18), np.maximum(ee, 1e-18)
    flat = dd * ee - de * de
    s = np.clip(np.where(flat > 1e-12 * dd * ee, (de * er - dr * ee) / np.where(flat > 0, flat, 1), 0), 0, 1)
    t = np.clip((de * s + er) / ee, 0, 1)
    s = np.clip((de * t - dr) / dd, 0, 1)
    gap = r + s[:, None] * d - t[:, None] * e
    return bool((np.einsum("ij,ij->i", gap, gap) <= reach * reach).any())
