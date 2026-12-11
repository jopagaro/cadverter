"""What someone measuring the part would ask for, worked out from its faces and features.

Sections:
  1. Holes: distance to their nearest neighbour, and the material left between them
  2. Holes: distance to the sides of the part, and the material left there
  3. Material left under blind holes and pockets
  4. Thinnest wall between flat faces
  5. Symmetry
  6. Draft angles and undercuts for a straight pull
  7. Overall dimensions
and, for an assembly, part_clearances(): the room between neighbouring parts.

All of it comes from the axes, sizes and outlines already in the graph, a hole counting as its
cylinders and a threaded one as a cylinder of its major diameter. Distances between the real
surfaces are for the tools to work out when asked: between two modelled threads one takes longer
than all of this.
"""

from __future__ import annotations
import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .topology import TopologyGraph
from .features import HOLES, DetectedFeature, _guarded, _Part, _dot, _out, _outward, _sub, across, assign_feature_ids
from .utils import fmt, normalize


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class SpatialRelationship:
    description: str
    value: float
    from_ref: str           # a feature id ("hole_3"), a face ("F12") or words
    to_ref: str
    notes: str = ""
    unit: str = "mm"        # of the value: "mm", "°", or "" for a count or a yes


HOLE_SPACING = "Hole spacing, center to center"
HOLE_WALL = "Wall between holes"
HOLES_MEET = "Holes running into each other"
HOLE_TO_SIDE = "Hole center to side of part"
UNDER = "Material underneath"
THINNEST = "Thinnest wall between flat faces"
SYMMETRY = "Symmetry"
DRAFT = "Draft angle"
UNDERCUT = "Undercut faces (cannot be reached by straight pull)"
CLEARANCE = "Clearance between parts"


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

_MOST_HOLES = 2000       # beyond these numbers a question is left unanswered rather than slow
_MOST_FLATS = 2500
_MOST_EDGES = 3000


def compute_spatial_relationships(
    graph: TopologyGraph,
    features: list[DetectedFeature],
    shape=None,                        # not needed any more; kept for callers that pass it
    pull_direction: tuple = (0, 0, 1), # for draft angle / undercut analysis
) -> list[SpatialRelationship]:
    part = _Part(graph)
    ids = assign_feature_ids(features)
    holes = [h for i, f in zip(ids, features) if f.feature_type in HOLES and (h := _guarded(_Hole, i, f, part))][:_MOST_HOLES]
    flats = _Flats(part)
    rels = _guarded(_neighbouring_holes, holes, flats) or []
    crossed = {i for r in rels if r.description == HOLES_MEET for i in (r.from_ref, r.to_ref)}
    rels += _guarded(_sides, holes, crossed, [(i, f) for i, f in zip(ids, features) if f.feature_type in ("BOSS", "TEETH")],
                     flats) or []
    rels += _guarded(_underneath, zip(ids, features), flats) or []

    # Of several parts together these say nothing: each has its own way out of its own mould.
    if graph.body_count <= 1:
        pull = normalize(pull_direction)
        smallest = min(hi - lo for lo, hi in graph.bounding_box.values())
        thinnest, trapped = _guarded(_walls, flats, pull, smallest) or ([], set())
        rels += thinnest
        rels += _guarded(_symmetry, part, graph.bounding_box) or []
        rels += _guarded(_draft, flats, pull, {i for f in features if f.feature_type == "CHAMFER" for i in f.face_ids}) or []
        rels += _guarded(_undercuts, zip(ids, features), trapped, pull) or []

    for axis, (low, high) in graph.bounding_box.items():
        rels.append(SpatialRelationship(f"Overall {axis} dimension", high - low,
                                        f"{axis}min={fmt(low)}", f"{axis}max={fmt(high)}"))
    return rels


# ---------------------------------------------------------------------------
# Flat faces and their outlines
# ---------------------------------------------------------------------------

class _Flats:
    """The flat faces of a part, and whether a point lies within one."""

    def __init__(self, part: _Part, only: set[int] | None = None):
        self.part = part
        self.ids = [f for f in part.of_type("PLANE") if (only is None or f in only) and part.rim(f)]
        geometry = [part.faces[f].geometry for f in self.ids]
        self.normals = np.array([_outward(g) for g in geometry]).reshape(-1, 3)
        self.levels = np.array([_dot(_outward(g), g["origin"]) for g in geometry])
        self.bodies = np.array([part.body[f] for f in self.ids])
        self._outlines: dict[int, tuple] = {}
        self._boxes = None

    def outline(self, i: int) -> tuple:
        """(u, v, the straight pieces round it and round its holes) of a face, in its own plane."""
        if i not in self._outlines:
            u, v = across(tuple(self.normals[i]))
            pieces = []
            for e in self.part.rim(self.ids[i]):
                line = np.array(_polyline(self.part, e))
                if len(line) > 1:
                    flat = np.column_stack([line @ np.array(u), line @ np.array(v)])
                    pieces.append(np.column_stack([flat[:-1], flat[1:]]))
            self._outlines[i] = np.array(u), np.array(v), np.concatenate(pieces) if pieces else np.empty((0, 4))
        return self._outlines[i]

    def contains(self, i: int, points) -> np.ndarray:
        """Which of these points, brought straight onto the face's plane, are on the face."""
        u, v, pieces = self.outline(i)
        x, y = (np.atleast_2d(points) @ axis for axis in (u, v))
        x1, y1, x2, y2 = pieces.T
        with np.errstate(divide="ignore", invalid="ignore"):
            over = (y1 > y[:, None]) != (y2 > y[:, None])
            return (over & (x[:, None] < (x2 - x1) * (y[:, None] - y1) / (y2 - y1) + x1)).sum(1) % 2 == 1

    def boxes(self) -> tuple[np.ndarray, np.ndarray]:
        if self._boxes is None:
            low, high = [], []
            for i in range(len(self.ids)):
                u, v, pieces = self.outline(i)
                ends = np.concatenate([pieces[:, :2], pieces[:, 2:]])
                at = np.outer(ends[:, 0], u) + np.outer(ends[:, 1], v) + self.levels[i] * self.normals[i]
                low.append(at.min(0) if len(at) else np.zeros(3))
                high.append(at.max(0) if len(at) else np.zeros(3))
            self._boxes = np.array(low).reshape(-1, 3), np.array(high).reshape(-1, 3)
        return self._boxes

    def overlap(self, i: int, j: int) -> tuple[float, float, float] | None:
        """A point in the middle of where two parallel faces lie over each other, halfway between them;
        None if they don't, as far as a grid of points tells."""
        u, v, one = self.outline(i)
        two = self.outline(j)
        ends = np.concatenate([two[2][:, :2], two[2][:, 2:]])
        ends = np.outer(ends[:, 0], two[0]) + np.outer(ends[:, 1], two[1])
        other = np.column_stack([ends @ u, ends @ v])
        mine = np.concatenate([one[:, :2], one[:, 2:]])
        low, high = np.maximum(mine.min(0), other.min(0)), np.minimum(mine.max(0), other.max(0))
        if (high - low).min() < 1e-4:
            return None
        steps = np.array([0.02, 0.15, 0.31, 0.5, 0.69, 0.85, 0.98])
        x, y = (a.ravel() for a in np.meshgrid(*(low[k] + steps * (high[k] - low[k]) for k in (0, 1))))
        points = np.outer(x, u) + np.outer(y, v)
        both = points[self.contains(i, points) & self.contains(j, points)]
        if not len(both):
            return None
        middle = both[np.argmin(((both - both.mean(0)) ** 2).sum(1))]
        return tuple((middle + (self.levels[i] - self.levels[j]) / 2 * self.normals[i]).tolist())

    def facing(self, gap_low: float, gap_high: float, inside: bool):
        """Pairs of parallel faces that look away from each other with material between them
        (*inside*), or at each other with none, nearest first: (distance, i, j)."""
        low, high = self.boxes()
        if not len(self.ids):
            return
        opposite = self.normals @ self.normals.T < -0.9999
        gap = self.levels[:, None] + self.levels[None]       # each level is along its own normal
        if not inside:
            gap = -gap
        near = opposite & (gap > gap_low) & (gap < gap_high) & (self.bodies[:, None] == self.bodies[None])
        near = np.triu(near)
        first, second = np.nonzero(near)
        slack = gap[first, second][:, None] * np.abs(self.normals[first]) + 1e-6
        over = ((low[first] <= high[second] + slack) & (low[second] <= high[first] + slack)).all(1)
        first, second = first[over], second[over]
        for k in np.argsort(gap[first, second], kind="stable"):
            yield float(gap[first[k], second[k]]), int(first[k]), int(second[k])


def _polyline(part: _Part, edge) -> list[tuple]:
    """An edge as a run of points: exact where it is straight, every 15° round a circle."""
    g, kind = edge.geometry, edge.geometry.get("type")
    if kind == "LINE":
        return [g["start"], g["end"]]
    if kind == "NURBS_CURVE":
        return [tuple(p[:3]) for p in g.get("control_points") or ()]
    if kind not in ("CIRCLE", "ELLIPSE"):
        return [part.points[v] for v in edge.vertex_ids if v in part.points]
    c, n, r = np.array(g["center"]), np.array(normalize(g["normal"])), g.get("radius", g.get("major_radius"))
    ends = [np.array(part.points[v]) for v in edge.vertex_ids if v in part.points]
    if not r:
        return []
    if g.get("is_full_circle") or len(ends) < 2 or "arc_length" not in g:
        u, v = (np.array(x) for x in across(tuple(n)))
        angles = np.linspace(0, 2 * math.pi, 25)
        return list(c + r * (np.outer(np.cos(angles), u) + np.outer(np.sin(angles), v)))
    u = (ends[0] - c) / r
    v = np.cross(n, u)
    turn = g["arc_length"] / r
    if np.linalg.norm(c + r * (math.cos(turn) * u + math.sin(turn) * v) - ends[1]) > 1e-3 * r + 1e-4:
        v = -v
    angles = np.linspace(0, turn, 2 + int(turn / math.radians(15)))
    return list(c + r * (np.outer(np.cos(angles), u) + np.outer(np.sin(angles), v)))


# ---------------------------------------------------------------------------
# 1. Holes and their neighbours
# ---------------------------------------------------------------------------

class _Hole:
    """A hole as the cylinders it is made of: (from, to, radius) along its axis from its mouth."""

    def __init__(self, fid: str, feature: DetectedFeature, part: _Part):
        p = feature.parameters
        self.id, self.through, self.body = fid, p["through"], part.body.get(feature.face_ids[0])
        self.origin, self.axis, self.depth = p["axis_origin"], p["axis"], p["depth"]
        bore = p.get("major_diameter") or p.get("diameter") or p["bore_diameter"]
        start, lengths = 0.0, []
        if "steps" in p:
            for d, length in p["steps"]:
                lengths.append((start, start + length, d / 2))
                start += length
        elif "cbore_depth" in p:
            lengths = [(0.0, p["cbore_depth"], p["cbore_diameter"] / 2), (p["cbore_depth"], self.depth, bore / 2)]
        else:
            lengths = [(0.0, self.depth, bore / 2)]
        if "sink_diameter" in p:
            lengths.append((0.0, 0.0, p["sink_diameter"] / 2))
        self.plain = [(a, max(b, a + 1e-3), r) for a, b, r in lengths]       # without a chamfer round its mouth
        mouth = lengths[-1 if "sink_diameter" in p else 0][2] + p.get("mouth_chamfer", 0.0)
        self.lengths = self.plain + ([(0.0, 1e-3, mouth)] if "mouth_chamfer" in p else [])
        self.radius = max(r for _, _, r in self.lengths)

    def at(self, t: float) -> tuple:
        return _out(self.origin, self.axis, t)

    def wall_to(self, other: "_Hole") -> float:
        """The least distance between two holes with parallel axes, less than nothing when they overlap."""
        along = _dot(_sub(other.origin, self.origin), self.axis)
        same = _dot(self.axis, other.axis) > 0
        apart = _off_axis(other.origin, self.origin, self.axis)
        best = math.inf
        for a, b, r in self.lengths:
            for c, d, q in other.lengths:
                c, d = (along + c, along + d) if same else (along - d, along - c)
                clear = max(a, c) - min(b, d)
                side = apart - r - q
                best = min(best, side if clear <= 1e-6 else math.hypot(max(side, 0.0), clear))
        return best


def _off_axis(p, o, a) -> float:
    v = _sub(p, o)
    return math.sqrt(max(0.0, _dot(v, v) - _dot(v, a) ** 2))


def _neighbouring_holes(holes: list[_Hole], flats: _Flats) -> list[SpatialRelationship]:
    rels = []
    for group in _by_body(holes):
        if len(group) < 2:
            continue
        o, a = np.array([h.origin for h in group]), np.array([h.axis for h in group])
        depth, r = np.array([h.depth for h in group]), np.array([h.radius for h in group])
        pairs: dict[tuple[int, int], float] = {}
        for i, hole in enumerate(group):
            v = o - o[i]
            parallel = np.abs(a @ a[i]) > 0.9999
            apart = np.sqrt(np.maximum(0.0, (v * v).sum(1) - (v @ a[i]) ** 2))
            # Side by side only: not in line with each other, and not one past the other's end.
            along, reach = v @ a[i], depth * np.sign(a @ a[i])
            level = (np.minimum(along, along + reach) < depth[i] - 1e-3) & (np.maximum(along, along + reach) > 1e-3)
            near = np.where(parallel & level & (apart > 1e-3), apart, np.inf)
            near[i] = np.inf
            for by in (near, near - r):                     # the nearest, and the thinnest wall
                if np.isfinite(by.min()):
                    for j in np.nonzero(by < by.min() + 1e-3)[0] if len(group) <= 100 else [by.argmin()]:
                        pairs.setdefault((min(i, int(j)), max(i, int(j))), float(near[j]))
        for (i, j), apart in sorted(pairs.items()):
            one, two = group[i], group[j]
            rels.append(SpatialRelationship(HOLE_SPACING, round(apart, 3), one.id, two.id))
            wall = one.wall_to(two)
            if wall < 0:
                rels.append(SpatialRelationship(HOLES_MEET, 0.0, one.id, two.id, "they overlap"))
            elif not _air_between(one, two, flats):
                rels.append(SpatialRelationship(HOLE_WALL, round(wall, 3), one.id, two.id))

        # Holes drilled across each other.
        if len(group) > 500:
            continue
        for i, hole in enumerate(group[:-1]):
            others = np.arange(i + 1, len(group))[np.abs(a[i + 1:] @ a[i]) < 0.9999]
            if not len(others):
                continue
            gap = _between(o[i], depth[i] * a[i], o[others], depth[others][:, None] * a[others]) - r[i] - r[others]
            for k in np.nonzero(gap < 1e-6)[0]:
                # Near enough for their widest parts; now for where they come nearest.
                two = group[int(others[k])]
                if min(_between(np.array(hole.at(p)), np.array(_sub(hole.at(q), hole.at(p))),
                                np.array([two.at(s)]), np.array([_sub(two.at(t), two.at(s))]))[0] - x - y
                       for p, q, x in hole.lengths for s, t, y in two.lengths) < -1e-3:
                    rels.append(SpatialRelationship(HOLES_MEET, 0.0, hole.id, two.id, "one is drilled into the other"))
    return rels


def _by_body(holes: list[_Hole]) -> list[list[_Hole]]:
    groups = defaultdict(list)
    for h in holes:
        groups[h.body].append(h)
    return list(groups.values())


def _between(p, d, q, e) -> np.ndarray:
    """The least distances from the line from p to p + d to those from each q to q + e."""
    r = p - q
    a, c, f = max(d @ d, 1e-12), np.maximum((e * e).sum(1), 1e-12), (e * r).sum(1)
    b, g = e @ d, r @ d
    below = a * c - b * b
    s = np.clip(np.where(below > 1e-9 * a * c, (b * f - g * c) / np.where(below == 0, 1, below), 0.0), 0, 1)
    t = np.clip((b * s + f) / c, 0, 1)
    s = np.clip((b * t - g) / a, 0, 1)
    return np.linalg.norm(p + s[:, None] * d - q - t[:, None] * e, axis=1)


def _air_between(one: _Hole, two: _Hole, flats: _Flats) -> bool:
    """Whether a flat side of the part comes between two holes side by side."""
    along = _dot(_sub(two.origin, one.origin), one.axis)
    far = along + two.depth * (1 if _dot(one.axis, two.axis) > 0 else -1)
    level = (max(0.0, min(along, far)) + min(one.depth, max(along, far))) / 2
    p = np.array(one.at(level))
    step = np.array(_sub(two.origin, one.origin)) - along * np.array(one.axis)
    rise = flats.normals @ step
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (flats.levels - flats.normals @ p) / rise
    crossed = np.nonzero((np.abs(rise) > 1e-9) & (t > 0) & (t < 1) & (flats.bodies == one.body))[0]
    return any(flats.contains(int(i), p + t[i] * step)[0] for i in crossed)


# ---------------------------------------------------------------------------
# 2. Holes and the sides of the part
# ---------------------------------------------------------------------------

def _sides(holes: list[_Hole], crossed: set[str], bosses: list[tuple[str, DetectedFeature]],
           flats: _Flats) -> list[SpatialRelationship]:
    """From the centre of each hole to the nearest side of the part, and to the nearest one square
    to that. What stands between a hole and a side is material, so the nearest side in any
    direction is where the material ends."""
    rels = []
    round_ = defaultdict(list)
    for fid, f in bosses:
        p = f.parameters
        if "teeth" not in p:
            side = (p["axis_origin"], p["axis"], p["height"], p["radius"], f"the outside of {fid}")
        elif not p["internal"]:
            side = (p["center"], p["axis"], p["width"], p["root_diameter"] / 2, f"the roots of {fid}")
        else:
            continue
        round_[flats.part.body.get(f.face_ids[0])].append(side)
    for hole in holes:
        found = []                                        # (distance, direction, name, radius there)
        a = np.array(hole.axis)
        square = np.abs(flats.normals @ a) < 0.02
        # Halfway along it, and where another hole might be in the way there, at other places too.
        for level in sorted({s + part * (t - s) for s, t, _ in hole.plain
                             for part in ((0.15, 0.5, 0.8) if hole.id in crossed else (0.5,))}):
            r = max(q for s, t, q in hole.plain if s <= level <= t)
            c = np.array(hole.at(level))
            away = flats.levels - flats.normals @ c
            ways = []
            for i in np.argsort(away):
                if not square[i] or away[i] < r * 0.5 or flats.bodies[i] != hole.body:
                    continue
                n = flats.normals[i]
                if any(abs(n @ w) > 0.5 for w in ways) or not flats.contains(int(i), c + away[i] * n)[0]:
                    continue
                ways.append(n)
                found.append((float(away[i]), n, f"F{flats.ids[i]}{_where(n, flats.levels[i])}", r))
                if len(ways) == 2:
                    break
            for origin, axis, height, radius, name in round_.get(hole.body, ()):
                along = _dot(_sub(hole.at(level), origin), axis)
                if abs(_dot(axis, hole.axis)) < 0.9999 or not -1e-6 <= along <= height + 1e-6:
                    continue
                aside = _off_axis(hole.origin, origin, axis)
                if aside < radius - 0.5 * r:
                    found.append((radius - aside, None, name, r))
        chosen = []
        for away, n, name, r in sorted(found, key=lambda x: (x[0] - x[3], x[0])):
            if not chosen or (n is not None and chosen[0][1] is not None and abs(n @ chosen[0][1]) < 0.5):
                chosen.append((away, n, name, r))
            if len(chosen) == 2 or chosen[0][1] is None:
                break
        for away, _, name, r in chosen:
            rels.append(SpatialRelationship(HOLE_TO_SIDE, round(away, 3), hole.id, name, f"{fmt(max(away - r, 0.0))} of material"))
    return rels


def _where(n, level: float) -> str:
    for k, axis in enumerate("xyz"):
        if abs(n[k]) > 0.9999:
            return f" at {axis}={fmt(level * round(n[k]) + 0.0)}"
    return ""


# ---------------------------------------------------------------------------
# 3. What is left underneath
# ---------------------------------------------------------------------------

def _underneath(features, flats: _Flats) -> list[SpatialRelationship]:
    rels = []
    for fid, f in features:
        p = f.parameters
        if f.feature_type in HOLES:
            at = p["depth"] + p.get("point_length", 0.0)
            start = None if p["through"] or p.get("enclosed") else _out(p["axis_origin"], p["axis"], at)
        elif f.feature_type in ("POCKET", "SLOT") and p.get("center") and not p.get("through"):
            at = 0.0 if f.feature_type == "POCKET" or "floor_face_id" in p else p["depth"]
            start = _out(p["center"], p["axis"], at)
        else:
            continue
        if start is None:
            continue
        c, n = np.array(start), np.array(p["axis"])
        away = flats.levels - flats.normals @ c
        facing = (flats.normals @ n > 0.999) & (away > 1e-6) & (flats.bodies == flats.part.body.get(f.face_ids[0]))
        for i in sorted(np.nonzero(facing)[0], key=lambda i: away[i]):
            if flats.contains(int(i), c)[0]:
                rels.append(SpatialRelationship(UNDER, round(float(away[i]), 3), fid, f"F{flats.ids[i]}"))
                break
    return rels


# ---------------------------------------------------------------------------
# 4. Walls between flat faces
# ---------------------------------------------------------------------------

def _walls(flats: _Flats, pull, smallest: float) -> tuple[list[SpatialRelationship], set[int]]:
    """(the thinnest wall, the faces that have another hanging over them)."""
    if len(flats.ids) > _MOST_FLATS:
        return [], set()
    thinnest = []
    for tried, (gap, i, j) in enumerate(flats.facing(1e-3, 0.999 * smallest, inside=True)):
        if flats.overlap(i, j):
            thinnest = [SpatialRelationship(THINNEST, round(gap, 3), f"F{flats.ids[i]}", f"F{flats.ids[j]}")]
            break
        if tried > 400:
            break
    level = np.abs(flats.normals @ np.array(pull)) > 0.05
    trapped: set[int] = set()
    for tried, (_, i, j) in enumerate(flats.facing(1e-3, math.inf, inside=False)):
        if tried > 2000:
            break
        if level[i] and not {flats.ids[i], flats.ids[j]} <= trapped and flats.overlap(i, j):
            trapped |= {flats.ids[i], flats.ids[j]}
    return thinnest, trapped


# ---------------------------------------------------------------------------
# 5. Symmetry
# ---------------------------------------------------------------------------

def _symmetry(part: _Part, box: dict) -> list[SpatialRelationship]:
    """The planes through the middle of the part that it is a mirror image about: every edge has
    to have a twin, of the same kind and size, across the plane."""
    rows = []
    for e in part.edges.values():
        if len(e.face_ids) == 2 and e.face_ids[0] == e.face_ids[1]:
            continue                                      # a seam is where the CAD system put it
        g, kind = e.geometry, e.geometry.get("type")
        if kind == "LINE":
            rows.append((1, g["length"], *((a + b) / 2 for a, b in zip(g["start"], g["end"]))))
        elif kind in ("CIRCLE", "ELLIPSE"):
            rows.append((2, g.get("arc_length", g.get("major_radius", 0.0)) + g.get("radius", 0.0), *g["center"]))
        elif g.get("control_points"):
            points = [p[:3] for p in g["control_points"]]
            rows.append((3, 0.0, *((a + b) / 2 for a, b in zip(points[0], points[-1]))))
    if not rows or len(rows) > _MOST_EDGES:
        return []
    rows = np.array(rows)
    rels = []
    for k, axis in enumerate("XYZ"):
        middle = sum(box[axis]) / 2
        twin = rows.copy()
        twin[:, 2 + k] = 2 * middle - twin[:, 2 + k]
        if all((np.abs(rows - t).max(1) < 0.01).any() for t in twin):
            plane = "XYZ".replace(axis, "")
            rels.append(SpatialRelationship(SYMMETRY, 1.0, f"{plane} plane at {axis}={fmt(middle + 0.0)}", "whole part",
                                            "a mirror image of itself", unit=""))
    return rels


# ---------------------------------------------------------------------------
# 6. Draft and undercuts
# ---------------------------------------------------------------------------

def _draft(flats: _Flats, pull, chamfers: set[int]) -> list[SpatialRelationship]:
    """How far each flat side face leans from the pull direction: 0° is parallel to it, so it rubs
    all the way out of a mould; 1° or more lets go."""
    rels = []
    for fid, n in zip(flats.ids[:2000], flats.normals):
        draft = math.degrees(math.asin(max(-1.0, min(1.0, float(n @ np.array(pull))))))
        if abs(draft) < 89.0 and fid not in chamfers:
            rels.append(SpatialRelationship(DRAFT, round(draft, 2) + 0.0, f"F{fid}", f"pull direction {_way(pull)}",
                                            "< 1° may cause ejection issues" if abs(draft) < 1.0 else "", unit="°"))
    return rels


def _undercuts(features, trapped: set[int], pull) -> list[SpatialRelationship]:
    """What neither half of a mould opening along the pull can reach: whatever goes into the part
    from the side, and faces with another face over them."""
    names, faces, claimed = [], set(trapped), set()
    for fid, f in features:
        axis = f.parameters.get("axis")
        if (f.feature_type in (*HOLES, "POCKET", "SLOT", "GROOVE") and axis and not f.parameters.get("open_ends")
                and abs(_dot(axis, pull)) < 0.999 and not (f.feature_type == "POCKET" and f.parameters.get("through"))):
            names.append(fid)
            faces |= set(f.face_ids)
            claimed |= set(f.face_ids)
    refs = names + [f"F{i}" for i in sorted(trapped - claimed)]
    return [SpatialRelationship(
        UNDERCUT, float(len(faces)), f"pull direction {_way(pull)}", ", ".join(refs[:12]) + (" …" if len(refs) > 12 else "") or "none",
        "a mould opening this way needs side actions for these" if refs else "a two-part mould can open this way", unit="")]


def _way(pull) -> str:
    for k, axis in enumerate("XYZ"):
        if abs(pull[k]) > 0.9999:
            return ("+" if pull[k] > 0 else "-") + axis
    return f"({', '.join(fmt(c) for c in pull)})"


# ---------------------------------------------------------------------------
# Between the parts of an assembly
# ---------------------------------------------------------------------------

def _screws_in(shaft: float, hole: float) -> bool:
    """Whether a plain shaft in a smaller hole stands for a screw in its thread."""
    size = round(shaft)
    return size > 1 and abs(shaft - size) < 1e-3 and 0.75 * shaft < hole < 0.92 * shaft


def part_clearances(graph: TopologyGraph, assembly, parts: list, nearest: float = 3.0) -> list[SpatialRelationship]:
    """The room between neighbouring parts, for the component instances given: how much bigger a
    round hole is than what goes through it, and the gap between flat faces that look at each
    other. Parts that only meet some other way are left out."""
    own = {f: i for i, inst in enumerate(parts) for f in inst.face_ids}
    part = _Part(graph)
    found: dict[tuple[int, int], dict[str, tuple]] = defaultdict(dict)

    def note(i: int, j: int, kind: str, value: float, words: str) -> None:
        pair = (min(i, j), max(i, j))
        if kind not in found[pair] or value < found[pair][kind][0]:
            found[pair][kind] = (value, words)

    # Round things in round holes.
    inner, outer = [], []
    for fid in part.of_type("THREAD") + part.of_type("CYLINDER"):
        tube = part.tube(fid) if fid in own else None
        if tube and tube.sweep > math.pi * 1.1:
            (inner if part.faces[fid].geometry.get("concave") else outer).append((fid, tube))
    if inner and outer and len(inner) * len(outer) < 4e6:
        o, a = np.array([t.origin for _, t in outer]), np.array([t.axis for _, t in outer])
        r = np.array([t.radius for _, t in outer])
        owner = np.array([own[f] for f, _ in outer])
        threaded = np.array([part.kind(f) == "THREAD" for f, _ in outer])
        low, high = (np.array([getattr(t, end).at for _, t in outer]) for end in ("low", "high"))
        for fid, tube in inner:
            v, axis = o - np.array(tube.origin), np.array(tube.axis)
            aside = np.sqrt(np.maximum(0.0, (v * v).sum(1) - (v @ axis) ** 2))
            turn = a @ axis
            ends = np.sort([v @ axis + low * turn, v @ axis + high * turn], axis=0)
            over = np.minimum(ends[1], tube.high.at) - np.maximum(ends[0], tube.low.at)
            for k in np.nonzero((owner != own[fid]) & (np.abs(turn) > 0.9999) & (aside < 0.5 * tube.radius)
                                & (over > 0.2 * np.minimum(high - low, tube.high.at - tube.low.at))
                                & (np.abs(tube.radius - r) < min(nearest, 0.25 * tube.radius)))[0]:
                if part.kind(fid) == "THREAD" or not threaded[k] and _screws_in(2 * r[k], 2 * tube.radius):
                    continue                              # a screw in its nut: the thread is the fit
                note(own[fid], int(owner[k]), "round", 2 * (tube.radius - r[k]) - 2 * aside[k] * (aside[k] > 1e-3),
                     f"∅{fmt(2 * r[k])} in ∅{fmt(2 * tube.radius)}")

    flats = _Flats(part, set(own))
    if 1 < len(flats.ids) <= _MOST_FLATS:
        flats.bodies = np.zeros(len(flats.ids))           # any part with any other
        for tried, (gap, i, j) in enumerate(flats.facing(-1e-3, nearest, inside=False)):
            one, two = own[flats.ids[i]], own[flats.ids[j]]
            if one == two or "flat" in found.get((min(one, two), max(one, two)), {}):
                continue
            if at := flats.overlap(i, j):
                note(one, two, "flat", max(gap, 0.0), f"F{flats.ids[i]} to F{flats.ids[j]}, around "
                                                      f"[{', '.join(fmt(round(x, 3) + 0.0) for x in at)}]")
            if tried > 4000:
                break
    return [SpatialRelationship(CLEARANCE, round(value, 3) + 0.0, parts[i].name, parts[j].name,
                                f"{words}, on the diameter" if kind == "round" else f"flat faces {words}")
            for (i, j), kinds in sorted(found.items()) for kind, (value, words) in sorted(kinds.items())]
