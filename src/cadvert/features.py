"""Feature detection from topology graph.

Every detector returns a confidence score in [0.0, 1.0].
  1.0 = topologically unambiguous
  0.7–0.9 = high confidence, one condition is softer
  0.4–0.6 = plausible but ambiguous geometry
  < 0.4   = suppressed (not emitted)

CONFIDENCE_THRESHOLD controls the emit cutoff.

First the part is put back as it was designed (class _Part): the hundreds of freeform faces of a
modelled thread become one threaded face, and a cylinder that the CAD system cut in two halves, as
many do with every hole and shaft, becomes one again. What is found refers to the original faces.

Detection order matters because claimed faces prevent double-counting:
  1. The teeth of gears and the like, by the outline of their ends
  2. Holes: followed along their axis through every diameter, countersink, chamfer, thread and
     drill point, so that each is one feature however it is made up
  3. Bosses, shafts and their threads
  4. Fillets and chamfers
  5. Slots, with round ends or running out at an edge
  6. Pockets, cut-outs, ribs and pads
  7. Patterns
"""

from __future__ import annotations
import logging
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Any

import numpy as np

from .topology import TopologyGraph, FaceInfo, EdgeInfo
from .utils import fmt, normalize


log = logging.getLogger("cadvert")

CONFIDENCE_THRESHOLD = 0.40


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class DetectedFeature:
    feature_type: str
    face_ids: list[int]
    edge_ids: list[int]
    parameters: dict[str, Any]
    confidence: float = 1.0
    standard_match: str | None = None
    notes: str = ""


_FEATURE_SLUG: dict[str, str] = {
    "THROUGH_HOLE": "hole",
    "BLIND_HOLE":   "hole",
    "BOSS":         "boss",
    "FILLET":       "fillet",
    "CHAMFER":      "chamfer",
    "POCKET":       "pocket",
    "COUNTERBORE":  "counterbore",
    "COUNTERSINK":  "countersink",
    "SLOT":         "slot",
    "GROOVE":       "groove",
    "RIB":          "rib",
    "PAD":          "pad",
    "TEETH":        "teeth",
    "PATTERN":      "pattern",
}

HOLES = ("THROUGH_HOLE", "BLIND_HOLE", "COUNTERBORE", "COUNTERSINK")


def assign_feature_ids(features: list) -> list[str]:
    """Return a stable ID string for each feature, e.g. 'hole_1', 'fillet_3'."""
    counts: dict[str, int] = {}
    ids: list[str] = []
    for feat in features:
        slug = _FEATURE_SLUG.get(feat.feature_type, feat.feature_type.lower())
        counts[slug] = counts.get(slug, 0) + 1
        ids.append(f"{slug}_{counts[slug]}")
    return ids


# ---------------------------------------------------------------------------
# Standard sizes
# ---------------------------------------------------------------------------

# thread → (close and normal clearance hole, ISO 273), tapping drill
_METRIC = {
    "M1.6": ((1.7, 1.8), 1.25), "M2": ((2.2, 2.4), 1.6), "M2.5": ((2.7, 2.9), 2.05), "M3": ((3.2, 3.4), 2.5),
    "M4": ((4.3, 4.5), 3.3), "M5": ((5.3, 5.5), 4.2), "M6": ((6.4, 6.6), 5.0), "M8": ((8.4, 9.0), 6.8),
    "M10": ((10.5, 11.0), 8.5), "M12": ((13.0, 13.5), 10.2), "M16": ((17.0, 17.5), 14.0),
    "M20": ((21.0, 22.0), 17.5), "M24": ((25.0, 26.0), 21.0),
}
# The same in inches.
_INCH = {
    "#4-40": ((0.116, 0.1285), 0.089), "#6-32": ((0.144, 0.1495), 0.1065), "#8-32": ((0.1695, 0.177), 0.136),
    "#10-24": ((0.196, 0.201), 0.1495), "1/4-20": ((0.257, 0.266), 0.201), "5/16-18": ((0.323, 0.332), 0.257),
    "3/8-16": ((0.386, 0.397), 0.3125), "1/2-13": ((0.516, 0.531), 0.4219),
}


def _match_standard(diameter: float, through: bool, inches: bool) -> str | None:
    """What a hole of this size (mm) is usually for, if it is that size exactly and the part is made
    in those units. Only a through hole can be there to clear a bolt."""
    unit, table, near = (25.4, _INCH, 0.03) if inches else (1.0, _METRIC, 0.021)
    for name, (clearance, _) in table.items():
        if through and any(abs(d * unit - diameter) <= near for d in clearance):
            return f"{name.split('-')[0]} clearance"
    for name, (_, drill) in table.items():
        if abs(drill * unit - diameter) <= near and not (through and drill == int(drill)):     # ∅5 is mostly just ∅5
            return f"{name} tap drill size"
    n = round(diameter / 25.4 * 64)
    if inches and 0 < n <= 128 and abs(n / 64 * 25.4 - diameter) <= near:
        g = math.gcd(n, 64)
        whole, n, d = n // 64, n // g % (64 // g), 64 // g
        return " ".join(filter(None, [str(whole) if whole else "", f"{n}/{d}" if n else ""])) + '"'
    return None


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def detect_features(graph: TopologyGraph) -> list[DetectedFeature]:
    part = _Part(graph)
    claimed: set[int] = set()   # face ids already assigned
    features: list[DetectedFeature] = []

    def _emit(found) -> None:
        for feat in found:
            if feat is not None and feat.confidence >= CONFIDENCE_THRESHOLD:
                features.append(feat)
                claimed.update(feat.face_ids)

    def _each(detect, *kinds, where=lambda g: True) -> None:
        """Try every face of some kinds that isn't part of a feature yet."""
        for fid in (f for kind in kinds for f in part.of_type(kind)):
            if fid not in claimed and where(part.faces[fid].geometry):
                _emit([_guarded(detect, part, fid)])

    tubes = ("THREAD", "CYLINDER")
    _emit(_guarded(_detect_teeth, part) or ())
    _each(_read_hole, *tubes, where=lambda g: g.get("concave") is True)
    features = _guarded(_join_crossed, part, features) or features
    _guarded(_tag_holes, part, [f for f in features if f.feature_type in HOLES])
    _each(_read_boss, *tubes, where=lambda g: g.get("concave") is False)
    features = _guarded(_find_grooves, features) or features
    _each(_detect_fillet, "TORUS")
    # Rounded straight edges — the commonest fillet — are partial cylinders, not tori.
    _each(_detect_edge_fillet, "CYLINDER")
    _each(_detect_chamfer, "PLANE")
    _each(_detect_round_chamfer, "CONE")
    for detect in (_detect_slots, _detect_pockets, _detect_cutouts):
        _emit(_guarded(detect, part, claimed) or ())
    _each(lambda part, fid: _detect_channel(part, fid, claimed), "PLANE")
    _emit(_guarded(_detect_raised, part, claimed) or ())
    features += _guarded(_detect_patterns, part, features) or []    # patterns don't claim faces

    # Back to the faces of the graph. The first one stands for the feature when it is measured to,
    # so of a thread that is its biggest piece.
    area = {f.id: f.area for f in graph.faces}
    first = {f: max(ids, key=lambda i: (round(area[i], 3), -i)) for f, ids in part.face_ids.items()}
    for feat in features:
        if "child_face_ids" in feat.parameters:
            feat.parameters["child_face_ids"] = [first.get(f, f) for f in feat.parameters["child_face_ids"]]
        feat.face_ids = [i for f in feat.face_ids
                         for i in sorted(part.face_ids.get(f, (f,)), key=lambda i: (i != first.get(f, f), i))]
        feat.edge_ids = [i for e in feat.edge_ids for i in part.edge_ids.get(e, (e,))]
    return features


def _guarded(work, *args):
    """What *work* makes of its arguments, or None if it fails: a shape that one of these doesn't
    understand is no reason to say nothing about the rest of the part."""
    try:
        return work(*args)
    except Exception:
        log.exception("%s was left out of the analysis", getattr(work, "__name__", work).strip("_<>"))
        return None


# ---------------------------------------------------------------------------
# Vectors
# ---------------------------------------------------------------------------

def _dot(a, b) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _sub(a, b) -> tuple:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _cross(a, b) -> tuple:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _out(o, a, t) -> tuple:
    """The point *t* along the axis, without the noise that turns 0 into -0.000."""
    return tuple(round(o[i] + t * a[i], 9) + 0.0 for i in range(3))


def _off(p, o, a) -> float:
    """How far a point is from an axis."""
    v = _sub(p, o)
    return math.sqrt(max(0.0, _dot(v, v) - _dot(v, a) ** 2))


def across(a) -> tuple[tuple, tuple]:
    """Two directions square to *a* and to each other, along the world's axes where possible."""
    u = next(e for e in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)) if abs(_dot(e, a)) < 0.9)
    u = normalize(_sub(u, tuple(_dot(u, a) * c for c in a)))
    v = _cross(a, u)
    return (u, v) if max(v, key=abs) > 0 else (u, tuple(-c for c in v))


# ---------------------------------------------------------------------------
# The part, as it was designed
# ---------------------------------------------------------------------------

_FULL = 2 * math.pi
_MOST = math.radians(200)      # a cylinder going further round than this is a hole or a shaft


@dataclass
class _End:
    """One end of a round length of a hole or shaft: where it is along the axis, the edges there
    with the face beyond each, and the edge if it is one circle round the axis."""
    at: float
    links: list[tuple[EdgeInfo, int | None]]
    circle: EdgeInfo | None = None


@dataclass
class _Tube:
    """A cylinder or a thread: its axis, how far round it goes, and its two ends."""
    origin: tuple
    axis: tuple
    radius: float
    sweep: float
    low: _End
    high: _End


@dataclass
class _Length:
    """One length of a hole, between two places along its axis: a plain or threaded one ("tube"),
    a cone or a rounding. *far* is its end on the way it was reached, None for a drill point."""
    face: int
    kind: str
    start: float
    stop: float
    r_start: float
    r_stop: float
    far: _End | None = None


class _Part:
    """The faces and edges of a graph by id, with threads and cut-up cylinders made whole.

    A face made of several keeps the smallest of their ids; ``face_ids`` and ``edge_ids`` say
    which ones it stands for."""

    def __init__(self, graph: TopologyGraph):
        self.faces: dict[int, FaceInfo] = {f.id: f for f in graph.faces}
        self.edges: dict[int, EdgeInfo] = {e.id: e for e in graph.edges}
        self.points = {v.id: v.point for v in graph.vertices}
        self.face_ids: dict[int, list[int]] = {}
        self.edge_ids: dict[int, list[int]] = {}
        self._tubes: dict[int, _Tube | None] = {}
        self._inches: dict[int, bool] | None = None
        self._lines: dict[tuple, list[int]] | None = None
        self._join(_find_threads(self))
        self._join(self._halves())
        self._join_arcs()
        self.body = self._bodies() if graph.body_count > 1 else dict.fromkeys(self.faces, 0)
        self.body |= {i: self.body[whole] for whole, ids in self.face_ids.items() for i in ids if whole in self.body}

    def of_type(self, kind: str) -> list[int]:
        return sorted(f.id for f in self.faces.values() if f.geometry.get("type") == kind)

    def kind(self, fid: int | None) -> str | None:
        return self.faces[fid].geometry.get("type") if fid in self.faces else None

    def other(self, edge: EdgeInfo, fid: int) -> int | None:
        return next((f for f in edge.face_ids if f != fid), None)

    def rim(self, fid: int) -> list[EdgeInfo]:
        """The edges of a face that it doesn't meet itself along."""
        edges = (self.edges[e] for e in self.faces[fid].edge_ids)
        return [e for e in edges if len(e.face_ids) != 2 or e.face_ids[0] != e.face_ids[1]]

    def outside(self, fid: int) -> list[EdgeInfo]:
        """The edges round the outside of a flat face, without those round the openings in it."""
        near = _Groups()
        rim = self.rim(fid)
        for e in rim:
            for v in e.vertex_ids or (("ring", e.id),):
                near.join(("edge", e.id), v)
        loops = defaultdict(list)
        for e in rim:
            loops[near.find(("edge", e.id))].append(e)
        if len(loops) < 2:
            return rim

        def reach(loop):
            around = [p for e in loop for p in self._around(e)]
            return math.dist([min(c) for c in zip(*around)], [max(c) for c in zip(*around)]) if around else 0.0
        return max(loops.values(), key=reach)

    def _around(self, edge: EdgeInfo) -> list:
        g = edge.geometry
        if g.get("type") == "CIRCLE" and g.get("is_full_circle"):
            u, v = across(g["normal"])
            return [_out(g["center"], d, t) for d in (u, v) for t in (-g["radius"], g["radius"])]
        return [self.points[v] for v in edge.vertex_ids if v in self.points] + [p[:3] for p in g.get("control_points") or ()]

    def corners(self, fids) -> list[tuple]:
        return [self.points[v] for v in {v for f in fids for e in self.faces[f].edge_ids
                                         for v in self.edges[e].vertex_ids} if v in self.points]

    # ── Putting it together ───────────────────────────────────────────────────

    def _join(self, groups: list[tuple[list[int], dict]]) -> None:
        """Make one face of each group of faces, with the geometry given."""
        owner = {}
        for ids, geometry in groups:
            whole = min(ids)
            owner |= dict.fromkeys(ids, whole)
            self.face_ids[whole] = sorted(i for f in ids for i in self.face_ids.get(f, (f,)))
            edges = {e for f in ids for e in self.faces[f].edge_ids}
            area = sum(self.faces[f].area for f in ids)
            for f in ids:
                del self.faces[f]
            own = set(ids)
            rim = sorted(e for e in edges if not own.issuperset(self.edges[e].face_ids))
            self.faces[whole] = FaceInfo(whole, geometry, rim, area)
            for e in edges:
                edge = self.edges[e]
                self.edges[e] = replace(edge, face_ids=[owner.get(f, f) for f in edge.face_ids])

    def _halves(self) -> list[tuple[list[int], dict]]:
        near = _Groups()
        for e in self.edges.values():
            if e.convexity == "tangent" and len(e.face_ids) == 2 and e.face_ids[0] != e.face_ids[1]:
                a, b = (self.faces[f].geometry for f in e.face_ids)
                if _same_surface(a, b):
                    near.join(*e.face_ids)
        return [(ids, self.faces[min(ids)].geometry) for ids in near.groups()]

    def _join_arcs(self) -> None:
        """Make one circle of the arcs that go right round between the same two faces."""
        arcs = defaultdict(list)
        for e in self.edges.values():
            g = e.geometry
            if (g.get("type") == "CIRCLE" and not g.get("is_full_circle") and len(e.face_ids) == 2
                    and e.face_ids[0] != e.face_ids[1]):
                arcs[(*sorted(e.face_ids), round(g["radius"], 3), *(round(c, 3) + 0.0 for c in g["center"]))].append(e)
        for group in arcs.values():
            g = group[0].geometry
            if len(group) < 2 or abs(sum(e.geometry["arc_length"] for e in group) - _FULL * g["radius"]) > 1e-3 * g["radius"]:
                continue
            ids = sorted(e.id for e in group)
            self.edge_ids[ids[0]] = ids
            self.edges[ids[0]] = replace(group[0], id=ids[0], geometry={**g, "arc_length": _FULL * g["radius"],
                                                                        "is_full_circle": True},
                                         vertex_ids=sorted({v for e in group for v in e.vertex_ids}))
            for f in group[0].face_ids:
                face = self.faces[f]
                self.faces[f] = replace(face, edge_ids=[e for e in face.edge_ids if e not in ids[1:]])

    def _bodies(self) -> dict[int, int]:
        """Which separate body each face belongs to: those joined by edges are one."""
        near = _Groups()
        for e in self.edges.values():
            for f in e.face_ids[1:]:
                near.join(e.face_ids[0], f)
        return {f: near.find(f) for f in self.faces}

    def inches(self, fid: int) -> bool:
        """Whether the body a face is on was drawn in inches: most of its lengths and diameters are
        round numbers of those rather than of millimetres."""
        if self._inches is None:
            sizes = defaultdict(set)
            for f in self.faces.values():
                if f.geometry.get("type") == "CYLINDER":
                    sizes[self.body[f.id]].add(round(2 * f.geometry["radius"], 3))
            for e in self.edges.values():
                if e.geometry.get("type") == "LINE" and e.face_ids:
                    sizes[self.body[e.face_ids[0]]].add(round(e.geometry["length"], 3))
            self._inches = {}
            for body, values in sizes.items():
                inch = sum(_is_round(v, 25.4 / 64) or _is_round(v, 0.127) for v in values)
                metric = sum(_is_round(v, 0.05) and not _is_round(v, 3.175) for v in values)
                self._inches[body] = inch > metric
        return self._inches.get(self.body.get(fid), False)

    # ── Round lengths ─────────────────────────────────────────────────────────

    def span(self, edge: EdgeInfo, o, a) -> tuple[float, float]:
        """From where to where an edge goes along an axis."""
        g, kind = edge.geometry, edge.geometry.get("type")
        points = [self.points[v] for v in edge.vertex_ids if v in self.points]
        if kind in ("CIRCLE", "ELLIPSE"):
            at = _dot(_sub(g["center"], o), a)
            reach = g.get("radius", g.get("major_radius")) * math.sqrt(max(0.0, 1 - _dot(g["normal"], a) ** 2))
            if reach < 1e-6 or g.get("is_full_circle") or len(points) < 2:
                return at - reach, at + reach
        elif g.get("control_points"):
            points = g["control_points"]
        along = [_dot(_sub(p, o), a) for p in points] or [0.0]
        return min(along), max(along)

    def goes_round(self, edge: EdgeInfo, o, a) -> bool:
        """Whether an edge is a circle, or an arc of one, round an axis."""
        g = edge.geometry
        return (g.get("type") == "CIRCLE" and abs(_dot(g["normal"], a)) > 0.9999 and _off(g["center"], o, a) < 5e-3)

    def tube(self, fid: int) -> _Tube | None:
        """A cylinder or thread as a length of a hole or shaft, or None if it isn't one."""
        if fid not in self._tubes:
            self._tubes[fid] = self._measure(fid)
        return self._tubes[fid]

    def _measure(self, fid: int) -> _Tube | None:
        face = self.faces[fid]
        g = face.geometry
        o, a, r = g["axis_origin"], normalize(g["axis_dir"]), g["radius"]
        sides, rims = [], []
        for e in self.rim(fid):
            if e.geometry.get("type") == "LINE" and abs(_dot(e.geometry["direction"], a)) > 0.999:
                sides.append(e)
            else:
                rims.append((*self.span(e, o, a), e))
        if not rims:
            return None
        low, high = min(s[0] for s in rims), max(s[1] for s in rims)
        if high - low < 1e-6:
            return None

        # Which edges make up each end. Those in between are where something else breaks in.
        groups = [[s] for s in rims]
        if len(rims) > 2 and not sides:
            near = _Groups()
            for _, _, e in rims:
                for v in e.vertex_ids:
                    near.join(("edge", e.id), v)
            by_loop = defaultdict(list)
            for s in rims:
                by_loop[near.find(("edge", s[2].id))].append(s)
            groups = list(by_loop.values())
        ends: tuple[list, list] = ([], [])
        for group in groups:
            lo, hi = min(s[0] for s in group), max(s[1] for s in group)
            to_low, to_high = lo - low, high - hi
            if min(to_low, to_high) > 0.25 * (high - low):
                continue
            ends[to_high < to_low].extend(e for _, _, e in group)
        if not ends[0] or not ends[1]:
            return None
        # A whole circle at the very end is all there is to that end; other holes near it aren't.
        ends = tuple(next(([e] for e in end if self.goes_round(e, o, a) and e.geometry.get("is_full_circle")
                           and abs(self.span(e, o, a)[0] - at) < 1e-6), end) for end, at in zip(ends, (low, high)))

        sweep = _FULL
        if sides:
            sweep = max(sum(e.geometry["arc_length"] / e.geometry["radius"] for e in end if self.goes_round(e, o, a))
                        for end in ends) or face.area / (r * (high - low))
        return _Tube(o, a, r, sweep, self._end(fid, ends[0], o, a, -1), self._end(fid, ends[1], o, a, 1))

    def _end(self, fid: int, edges: list[EdgeInfo], o, a, way: int) -> _End:
        links = [(e, self.other(e, fid)) for e in edges]
        spans = [self.span(e, o, a) for e in edges]
        low, high = min(s[0] for s in spans), max(s[1] for s in spans)
        if len(edges) == 1 and self.goes_round(edges[0], o, a) and edges[0].geometry.get("is_full_circle"):
            return _End(low, links, edges[0])
        # Not square to the axis, or not all there: measure where the axis itself comes out.
        for _, f in links:
            at = _pierced(self.faces[f].geometry, o, a, low, high) if f is not None else None
            if at is not None:
                return _End(at, links)
        return _End(high if way > 0 else low, links)

    def held(self, end: _End, a, way: int) -> bool:
        """Whether a flat face beyond an end looks back along the axis: the floor of a hole, or
        what a boss stands on."""
        return any(self.kind(f) == "PLANE" and _dot(_outward(self.faces[f].geometry), a) * way < -0.5
                   for _, f in end.links)

    def shut(self, end: _End, o, a, way: int) -> bool:
        """Whether the faces beyond an end close it off, rather than the hole coming out there."""
        if self.held(end, a, way):
            return True
        for _, f in end.links:
            g = self.faces[f].geometry if f is not None else {}
            kind = g.get("type")
            if kind == "CONE" and (_dot(_sub(g["apex"], o), a) - end.at) * way > 1e-6 and _off(g["apex"], o, a) < 5e-3:
                return True            # the cone a drill leaves
            if kind == "SPHERE" and end.circle and abs(g["radius"] / end.circle.geometry["radius"] - 1) < 0.01:
                return True            # a ball-ended cutter's
        return False

    def beyond(self, fid: int, end: _End, o, a, way: int, seen: set[int], inside: bool = True) -> _Length | None:
        """How a hole or shaft goes on past one end of a length of it, if it does."""
        found = self._joined_on(fid, end, o, a, way, seen, inside)
        if found or not inside:
            return found
        # Where a thread runs out into a wider part, what lies between them can be in shreds. A hole
        # on the same axis that starts right there is the next length all the same.
        if self._lines is None:
            self._lines = defaultdict(list)
            for f in self.of_type("CYLINDER") + self.of_type("THREAD"):
                if self.faces[f].geometry.get("concave") and (tube := self.tube(f)):
                    self._lines[self._line(f, tube.origin, tube.axis)].append(f)
        for f in self._lines.get(self._line(fid, o, a), ()):
            if f not in seen:
                tube = self.tube(f)
                near = min((abs(_dot(_sub(_out(tube.origin, tube.axis, e.at), o), a) - end.at), e is tube.high)
                           for e in (tube.low, tube.high))
                if near[0] < 0.05 and (found := self._length(f, None, end.at, o, a, way, inside)):
                    return found
        return None

    def _line(self, fid: int, o, a) -> tuple:
        """The same for everything round one axis in one body."""
        a = _out((0, 0, 0), a, 1.0 if max(a, key=abs) > 0 else -1.0)
        return self.body[fid], *(round(c + 0.00123, 2) for c in (*a, *_out(o, a, -_dot(o, a))))

    def _joined_on(self, fid: int, end: _End, o, a, way: int, seen: set[int], inside: bool) -> _Length | None:
        """How a hole goes on past one end of a length of it: straight into the next one, or across
        the flat step between two diameters."""
        if not end.circle:
            # Where a thread runs out into the plain hole, the edge between them isn't a circle.
            for _, f in end.links if inside else ():
                if f is not None and f not in seen and self.kind(f) in ("CYLINDER", "THREAD"):
                    if found := self._length(f, None, end.at, o, a, way, inside):
                        return found
            return None
        f = end.links[0][1]
        if f is None or f in seen:
            return None
        found = self._length(f, end.circle, end.at, o, a, way, inside)
        if found or self.kind(f) != "PLANE" or not inside:
            return found
        g = self.faces[f].geometry
        wider = _dot(_outward(g), a) * way > 0
        for e in self.rim(f):
            if (e.id != end.circle.id and e.geometry.get("is_full_circle") and self.goes_round(e, o, a)
                    and (e.geometry["radius"] > end.circle.geometry["radius"]) == wider):
                next_ = self.other(e, f)
                if next_ is not None and next_ not in seen:
                    if found := self._length(next_, e, end.at, o, a, way, inside):
                        return found
        return None

    def _length(self, fid: int, edge: EdgeInfo | None, at: float, o, a, way: int, inside: bool) -> _Length | None:
        g, kind = self.faces[fid].geometry, self.kind(fid)
        if kind in ("CYLINDER", "THREAD") and inside:
            tube = self.tube(fid)
            if not g.get("concave") or tube is None or tube.sweep < _MOST or not _coaxial(tube.origin, tube.axis, o, a):
                return None
            same = _dot(tube.axis, a) > 0
            far = tube.high if same == (way > 0) else tube.low
            stop = _dot(_sub(tube.origin, o), a) + (far.at if same else -far.at)
            if (stop - at) * way < 1e-6:
                return None
            return _Length(fid, "tube", at, stop, tube.radius, tube.radius, replace(far, at=stop))
        if kind not in ("CONE", "TORUS") or not _coaxial(g["center"] if kind == "TORUS" else g["apex"], g["axis_dir"], o, a):
            return None
        r = edge.geometry["radius"]
        for e in self.rim(fid):
            if (e.id != edge.id and e.geometry.get("is_full_circle") and e.geometry["radius"] > 1e-6
                    and self.goes_round(e, o, a)):
                stop = _dot(_sub(e.geometry["center"], o), a)
                if (stop - at) * way > 1e-6:
                    return _Length(fid, "cone" if kind == "CONE" else "round", at, stop, r, e.geometry["radius"],
                                   _End(stop, [(e, self.other(e, fid))], e))
        if kind == "CONE" and inside:
            tip = _dot(_sub(g["apex"], o), a)
            others = [t for e in self.rim(fid) if e.id != edge.id for t in self.span(e, o, a)]
            if (tip - at) * way > 1e-6 and all(abs(t - tip) < 1e-3 for t in others):
                return _Length(fid, "cone", at, tip, r, 0.0)
        return None


class _Groups:
    """Things joined in pairs, sorted into groups."""

    def __init__(self):
        self._up: dict = {}

    def find(self, x):
        up = self._up
        up.setdefault(x, x)
        while up[x] != x:
            up[x] = up[up[x]]
            x = up[x]
        return x

    def join(self, a, b) -> None:
        a, b = self.find(a), self.find(b)
        if a != b:
            self._up[b] = a

    def groups(self) -> list[list]:
        out = defaultdict(list)
        for x in self._up:
            out[self.find(x)].append(x)
        return [g for g in out.values() if len(g) > 1]


def _is_round(value: float, step: float) -> bool:
    return value > 0.5 * step and abs(value - round(value / step) * step) < 0.0016


def _outward(g: dict) -> tuple:
    """Which way a flat face looks, out of the material."""
    return g.get("outward_normal") or g["normal"]


def _coaxial(o1, a1, o2, a2) -> bool:
    return abs(_dot(a1, a2)) > 0.99999 and _off(o1, o2, a2) < 5e-3


def _same_surface(a: dict, b: dict) -> bool:
    kind = a.get("type")
    if kind != b.get("type") or kind not in ("CYLINDER", "CONE", "TORUS"):
        return False
    if kind == "CYLINDER":
        return (a.get("concave") == b.get("concave") and abs(a["radius"] - b["radius"]) < 1e-5
                and _coaxial(a["axis_origin"], a["axis_dir"], b["axis_origin"], b["axis_dir"]))
    if kind == "CONE":
        return (math.dist(a["apex"], b["apex"]) < 1e-4 and abs(a["half_angle"] - b["half_angle"]) < 1e-4
                and abs(_dot(a["axis_dir"], b["axis_dir"])) > 0.99999)
    return (math.dist(a["center"], b["center"]) < 1e-4 and abs(a["minor_radius"] - b["minor_radius"]) < 1e-5
            and abs(a["major_radius"] - b["major_radius"]) < 1e-5
            and abs(_dot(a["axis_dir"], b["axis_dir"])) > 0.99999)


def _pierced(g: dict, o, a, low: float, high: float) -> float | None:
    """Where an axis goes through a surface, if that is between *low* and *high* along it."""
    kind, hits = g.get("type"), []
    if kind == "PLANE":
        slope = _dot(g["normal"], a)
        if abs(slope) > 0.05:
            hits = [(g["d"] - _dot(g["normal"], o)) / slope]
    elif kind in ("CYLINDER", "SPHERE"):
        v = _sub(o, g["axis_origin"] if kind == "CYLINDER" else g["center"])
        d = a
        if kind == "CYLINDER":
            b = normalize(g["axis_dir"])
            v, d = (_sub(x, tuple(_dot(x, b) * c for c in b)) for x in (v, d))
        k, m, c = _dot(d, d), _dot(v, d), _dot(v, v) - g["radius"] ** 2
        if k > 1e-6 and m * m >= k * c:
            root = math.sqrt(m * m - k * c)
            hits = [(-m - root) / k, (-m + root) / k]
    return next((t for t in hits if low - 1e-6 <= t <= high + 1e-6), None)


# ---------------------------------------------------------------------------
# Threads
# ---------------------------------------------------------------------------

def _find_threads(part: _Part) -> list[tuple[list[int], dict]]:
    """Threads that are really there, rather than only drilled for: the faces of each, and the
    threaded cylinder they make.

    A modelled thread is a run of freeform faces joined along helixes of one pitch round one axis,
    with the strips of plain cylinder that may be left along its crests and roots."""
    winding = {f.id for f in part.faces.values() if f.geometry.get("type") == "NURBS_SURFACE"}
    if not winding:
        return []
    for f in part.faces.values():
        g = f.geometry
        if g.get("type") == "CYLINDER" and len(f.edge_ids) > 2:
            a = np.array(normalize(g["axis_dir"]))
            leads = [c[1] for e in f.edge_ids if (c := _climb(part.edges[e], np.array(g["axis_origin"]), a))]
            if len(leads) > 1 and 2 * len(leads) >= len(f.edge_ids) and np.ptp(leads) < 0.02 * abs(leads[0]):
                winding.add(f.id)
    found, seen = [], set()
    for start in sorted(winding):
        if start in seen:
            continue
        faces, queue = {start}, [start]
        while queue:
            for eid in part.faces[queue.pop()].edge_ids:
                for fid in part.edges[eid].face_ids:
                    if fid in winding and fid not in faces:
                        faces.add(fid)
                        queue.append(fid)
        seen |= faces
        if geometry := _guarded(_read_thread, part, faces):
            found.append((sorted(faces), geometry))
    return found


def _read_thread(part: _Part, own: set[int]) -> dict | None:
    edges = [part.edges[eid] for eid in sorted({eid for f in own for eid in part.faces[f].edge_ids})]
    rim = [e for e in edges if not own.issuperset(e.face_ids)]
    circles = [e.geometry for e in rim if e.geometry.get("type") == "CIRCLE"]
    inner = [e for e in edges if own.issuperset(e.face_ids)]
    if circles:
        axis, origin = np.array(normalize(circles[0]["normal"])), np.array(circles[0]["center"])
        if any(_off(g["center"], circles[0]["center"], tuple(axis)) > 1e-4 for g in circles):
            return None
    elif line := _helix_axis(inner):
        axis, origin = line[0], np.round(line[1], 3)     # no better known than that
    else:
        return None
    axis = -axis if axis[np.abs(axis).argmax()] > 0 else axis        # like a hole drilled from above
    helixes = [(*climb, e) for e in edges if (climb := _climb(e, origin, axis))]
    leads = sorted(h[1] for h in helixes if own.issuperset(h[2].face_ids))
    if len(leads) < 3:
        return None
    lead = leads[len(leads) // 2]
    helixes = [h for h in helixes if abs(h[1] - lead) <= 0.02 * abs(lead)]
    minor, major = (2 * pick(h[0] for h in helixes) for pick in (min, max))
    if max(abs(x - lead) for x in leads) > 0.02 * abs(lead) or major - minor < 0.01 * major:
        return None

    # The crests of a screw are outside corners of the part; in a tapped hole the same corners are
    # inside ones. (Rounded threads have neither, but their holes open out at the mouth.)
    corners = {h[2].convexity for h in helixes if 2 * h[0] > major - 1e-4} & {"convex", "concave"}
    if not circles and ({h[2].convexity for h in helixes} < {"convex", "concave"} or abs(lead) > major):
        return None                    # a spring or a twisted bar, not something cut round a core
    inside = "concave" in corners if corners else any(2 * g["radius"] > major + 1e-6 for g in circles)
    starts, crest = _flats(helixes, major, lead, origin, axis)
    pitch = abs(lead) / starts
    root = _flats(helixes, minor, lead, origin, axis)[1]
    # How far its flanks lean from square to the axis: 15° on a lead screw, about 30° on others.
    lean = math.atan2((1 - crest - root) * pitch, major - minor) if crest and root else math.pi / 6
    if lean < math.radians(20):
        name = _lead_screw_name(major, pitch, starts, inside)
    else:
        name = _screw_name(major, minor, pitch, crest, lean, inside)
        name = f"{name}, {starts} starts" if name and starts > 1 else name
    size = name or f"∅{fmt(major)}x{fmt(abs(lead))}"
    return {
        "type": "THREAD", "axis_origin": tuple(origin.tolist()), "axis_dir": tuple(axis.tolist()),
        "radius": (minor if inside else major) / 2, "concave": inside, "thread": size,
        "major_diameter": major, "minor_diameter": minor, "lead": abs(lead), "hand": "left" if lead < 0 else "right",
        **({"starts": starts} if starts > 1 else {}),
    }


def _flats(helixes, across_: float, lead: float, origin, axis) -> tuple[int, float]:
    """(how many starts a thread has, how wide the flats of its crests or roots are in pitches),
    from the helixes along their edges, at one diameter; (1, 0) if it is round there."""
    u = np.array(across(tuple(axis))[0])
    v = np.cross(axis, u)
    at = []
    for r, _, e in helixes:
        if abs(2 * r - across_) < 1e-3:
            p = np.array(e.geometry["control_points"][0][:3]) - origin
            at.append((p @ axis - lead * math.atan2(p @ v, p @ u) / _FULL) % abs(lead))
    levels = [x for x in _levels(at) if x - min(at) < abs(lead) - 5e-3]     # one just short of a turn is the first again
    if len(levels) < 2 or len(levels) % 2:
        return 1, 0.0
    starts = len(levels) // 2
    gaps = np.diff([*levels, levels[0] + abs(lead)])
    if max(np.ptp(gaps[::2]), np.ptp(gaps[1::2])) > 0.02 * abs(lead):
        return 1, 0.0
    return starts, float(min(gaps[0], gaps[1])) * starts / abs(lead)


def _screw_name(major: float, minor: float, pitch: float, crest: float, lean: float, inside: bool) -> str | None:
    """The designation of a thread for screws, or None if it is no usual one.

    A printed one is set back all over by some clearance, its crests further, where they would be
    too sharp. The width of its teeth tells by how much, and so the size it was made from."""
    from .threads import thread_name, thread_size
    way = 1 if inside else -1

    def named(size: float, off: float) -> str | None:
        name = thread_name(size, pitch)
        true = thread_size(name)[0] if name else 0.0
        # A screw is never bigger than its size, nor a nut smaller.
        return name if name and abs(size - true) < off and (size - true) * way > -0.03 else None

    for angle, depth, half in ((30.0, 0.613435, 0.324760), (27.5, 0.640327, 0.320164)):
        a = math.radians(angle)
        if crest and abs(math.degrees(lean) - angle) < 1:
            middle = major / 2 - (0.5 - crest) * pitch / (2 * math.tan(a))            # teeth as wide as the gaps
            if crest > 0.07:
                back = way * (middle - major / 2 + half * pitch) / (1 / math.sin(a) - 1)
                size = major - 2 * way * back
            elif not inside:
                back = (minor / 2 + (depth - half) * pitch - middle) / (1 / math.sin(a) - 1)
                size = minor + 2 * (depth * pitch + back)
            else:
                continue
            if -0.01 < back < 0.2 * pitch + 0.05 and (name := named(size, 0.04)):
                return name
    return named(major, 0.3 * pitch)


_TRAPEZOIDAL = (1.5, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20)       # pitches, ISO 2904
_ACME = (16, 14, 12, 10, 8, 6, 5, 4, 3, 2)                                  # threads to the inch, ASME B1.5


def _lead_screw_name(major: float, pitch: float, starts: int, inside: bool) -> str | None:
    """The designation of a thread with broad flat crests. Its screw is as big as it says, or a
    little less for clearance; its nut is bigger by the room those standards leave at the crests."""
    for p in _TRAPEZOIDAL:
        if abs(pitch - p) < 2e-3:
            room = 2 * (0.15 if p <= 1.5 else 0.25 if p <= 5 else 0.5 if p <= 12 else 1.0) if inside else 0.0
            d = round(major - room + (-0.15 if inside else 0.15))
            if d >= 6 and -0.02 < (major - room - d) * (1 if inside else -1) < 0.45:
                return f"Tr{d}x{p:g}" if starts == 1 else f"Tr{d}x{p * starts:g}(P{p:g})"
    for n in _ACME:
        if abs(pitch - 25.4 / n) < 2e-3 and starts == 1:
            room = 2 * (0.254 if pitch >= 2.5 else 0.127) if inside else 0.0
            d = Fraction(round((major - room + (-0.15 if inside else 0.15)) / 25.4 * 16), 16)
            if d and -0.02 < (major - room - float(d) * 25.4) * (1 if inside else -1) < 0.45:
                whole, part_ = divmod(d, 1)
                return "-".join(str(x) for x in (whole, part_) if x) + f"-{n} Acme"
    return None


def _climb(edge: EdgeInfo, origin, axis) -> tuple[float, float] | None:
    """(distance from the axis, height gained in a turn, less than nothing for a left hand) of an
    edge that is a helix round it, or None. A spline sets off from each end towards its next
    control point, which is all that is needed to tell."""
    poles = edge.geometry.get("control_points") if edge.geometry.get("type") == "NURBS_CURVE" else None
    if not poles or len(poles) < 4:
        return None
    ends = []
    for p, q in (poles[:2], poles[:-3:-1]):
        out = np.array(p[:3]) - origin
        out = out - (out @ axis) * axis
        step = np.array(q[:3]) - np.array(p[:3])
        r, length = float(np.linalg.norm(out)), float(np.linalg.norm(step))
        rise, round_ = float(step @ axis), float(step @ np.cross(axis, out))
        if r < 1e-6 or length < 1e-9 or abs(step @ out) > 1e-3 * r * length or abs(round_) < 0.1 * r * length:
            return None
        ends.append((r, 2 * math.pi * r * r * rise / round_))
    (r0, lead0), (r1, lead1) = ends
    if abs(lead0) < 1e-6 or abs(r0 - r1) > 1e-4 * r0 or abs(lead0 - lead1) > 0.01 * abs(lead0):
        return None
    return r0, lead0


def _helix_axis(edges: list[EdgeInfo]) -> tuple[np.ndarray, np.ndarray] | None:
    """(direction, a point) of the axis that the first of these edges to be a helix goes round.

    A helix bends straight towards its axis everywhere, so how it bends at its two ends gives the
    axis's direction, and how sharply gives the distance to it."""
    for e in edges:
        g = e.geometry
        poles, p = np.array(g.get("control_points") or ()), g.get("degree") or 0
        if g.get("type") != "NURBS_CURVE" or p < 3 or len(poles) < p + 2 or np.ptp(g.get("weights") or [1.0]) > 1e-9:
            continue
        knots, ends = np.array(g["knot_vector"]), []
        for q, t in ((poles, knots), (poles[::-1], -knots[::-1])):
            if min(t[p + 1] - t[1], t[p + 2] - t[2]) < 1e-12:
                break
            one, two = p * (q[1] - q[0]) / (t[p + 1] - t[1]), p * (q[2] - q[1]) / (t[p + 2] - t[2])
            speed = float(np.linalg.norm(one)) or 1.0
            along, bend = one / speed, (p - 1) / (t[p + 1] - t[2]) * (two - one) / speed ** 2
            bend = bend - (bend @ along) * along
            sharp = float(np.linalg.norm(bend))
            if sharp < 1e-9:
                break
            ends.append((q[0], along, bend / sharp, sharp))
        if len(ends) < 2:
            continue
        (p0, t0, n0, k0), (p1, t1, n1, k1) = ends
        axis = np.cross(n0, n1)
        if np.linalg.norm(axis) < 1e-3:                # half a turn, or whole ones
            axis = (p1 - p0) - ((p1 - p0) @ n0) * n0
        length = float(np.linalg.norm(axis))
        if length < 1e-9:
            continue
        axis = axis / length
        axis = axis if axis[np.abs(axis).argmax()] > 0 else -axis
        r0, r1 = (1 - (t0 @ axis) ** 2) / k0, (1 - (t1 @ axis) ** 2) / k1
        centre = p0 + r0 * n0
        apart = p1 + r1 * n1 - centre
        if abs(r0 - r1) < 1e-3 * r0 and np.linalg.norm(apart - (apart @ axis) * axis) < 1e-3 * r0:
            return axis, centre
    return None


# ---------------------------------------------------------------------------
# Holes
# ---------------------------------------------------------------------------

def _read_hole(part: _Part, fid: int) -> DetectedFeature | None:
    """The hole a concave cylinder or thread is a length of, all of it."""
    tube = part.tube(fid)
    if tube is None or tube.sweep < _MOST:
        return None
    o, a = tube.origin, tube.axis
    run = [_Length(fid, "tube", tube.low.at, tube.high.at, tube.radius, tube.radius)]
    seen, ends, shut = {fid}, {}, {}
    for way, end in ((-1, tube.low), (1, tube.high)):
        last = fid
        while end is not None and (more := part.beyond(last, end, o, a, way, seen)):
            seen.add(more.face)
            if way < 0:
                run.insert(0, replace(more, start=more.stop, stop=more.start, r_start=more.r_stop, r_stop=more.r_start))
            else:
                run.append(more)
            last, end = more.face, more.far
        ends[way] = end
        shut[way] = end is None or part.shut(end, o, a, way)

    # Which end it is made from: the open one, the one on the outside, the wider, or where its axis starts.
    def outside(way):
        into_another = any(part.faces[f].geometry.get("concave") for _, f in ends[way].links if f is not None) \
            if ends[way] else False
        return not shut[way], not into_another, round(run[-1].r_stop if way > 0 else run[0].r_start, 3)
    entry = 1 if outside(1) > outside(-1) else -1
    if entry > 0:
        run = [replace(l, start=l.stop, stop=l.start, r_start=l.r_stop, r_stop=l.r_start) for l in reversed(run)]
    into = tuple(-c for c in a) if entry > 0 else a
    mouth, bottom = ends[entry], ends[-entry]
    top = run[0].start
    through = not shut[1] and not shut[-1]
    cut = [replace(l, start=abs(l.start - top), stop=abs(l.stop - top)) for l in run]   # now as depths

    point = bottom is None                                   # it ends in a drill point
    depth = cut[-1].start if point else cut[-1].stop
    lengths = [l for l in cut if l.kind == "tube"]
    steps = []                                               # [radius, from, to, faces, thread, lengths]
    for l in lengths:
        g = part.faces[l.face].geometry
        thread = g if g["type"] == "THREAD" else None
        if steps and abs(steps[-1][0] - l.r_start) < 0.03 * l.r_start and abs(steps[-1][2] - l.start) < 1e-4:
            steps[-1][2], steps[-1][3], steps[-1][4] = l.stop, steps[-1][3] + [l.face], steps[-1][4] or thread
            steps[-1][5] += [l]
            steps[-1][0] = min(steps[-1][0], l.r_start)
        else:
            steps.append([l.r_start, l.start, l.stop, [l.face], thread, [l]])
    bore = min(steps, key=lambda s: s[0])
    # What is cut round its mouth: a countersink is clearly wider than the hole, a chamfer isn't.
    first, sink = cut[0], None
    for l in cut[:cut.index(lengths[0])]:
        wider = l.r_start - l.r_stop
        angle = 2 * math.degrees(math.atan2(wider, l.stop - l.start))
        if l.kind == "cone" and 55 < angle < 145 and wider >= 0.4 * l.r_stop:
            sink = (2 * l.r_start, angle, l.stop, l.face)

    edges = [e for e in (mouth.circle if mouth else None, bottom.circle if bottom else None) if e]
    for l in lengths:
        edges += [e for e in part.rim(l.face) if part.goes_round(e, o, a)]
    if not edges:
        edges = [e for end in (mouth, bottom) if end for e, _ in end.links]
    params: dict[str, Any] = {
        "axis": _out((0, 0, 0), into, 1.0), "axis_origin": _out(o, a, top),
        "center_2d": _center_2d(_out(o, a, top), a), "through": through,
        "entry_face_id": _beyond(part, mouth),
        "exit_face_id" if through else "bottom_face_id": cut[-1].face if point else _beyond(part, bottom),
    }
    if first.kind == "cone" and first.r_start > first.r_stop and not (sink and sink[3] == first.face):
        params["mouth_chamfer"] = first.r_start - first.r_stop
    elif first.kind == "round" and first.r_start > first.r_stop:
        params["mouth_radius"] = part.faces[first.face].geometry["minor_radius"]
    if tube.sweep < _FULL - 0.02:
        params["open_side"] = True
    std = None
    if thread := next((s[4] for s in steps if s[4]), None):
        bore = next(s for s in steps if s[4])
        threaded = next(l for l in bore[5] if l.face in part.faces and part.kind(l.face) == "THREAD")
        long = threaded.stop - threaded.start
        params |= {k: thread[k] for k in ("thread", "major_diameter", "minor_diameter", "lead", "hand")}
        params["thread_depth"] = long
        words = thread["thread"] + (" left-hand" if thread["hand"] == "left" else "")
        std = f"tapped {words}" + (f", {fmt(long)} mm deep" if long < bore[2] - bore[1] - 1e-3 else "")
    if shut[1] and shut[-1]:
        params["enclosed"] = True
    if point:
        params["point_length"] = cut[-1].stop - cut[-1].start
    counterbored = steps[0][0] > bore[0] * 1.001
    if len({round(s[0], 2) for s in steps}) > 1 + counterbored or len(steps) > 2 and counterbored:
        params["steps"] = [[2 * r, stop - start] for r, start, stop, *_ in steps]       # from its mouth
    d = 2 * bore[0]
    faces = bore[3] + [f for s in steps if s is not bore for f in s[3]] + [l.face for l in cut if l.kind != "tube"]
    square = sum(part.kind(_beyond(part, e)) == "PLANE" for e in (mouth, bottom) if e)
    confidence = 0.55 if shut[1] and shut[-1] else (1.0 if through else 0.9) - 0.1 * (2 - square - point)
    if tube.sweep < _FULL - 0.02:
        confidence -= 0.1
    ending = "through" if through else "blind"

    if counterbored:
        kind, wide = "COUNTERBORE", steps[0]
        params |= {"bore_diameter": d, "cbore_diameter": 2 * wide[0], "cbore_depth": wide[2], "total_depth": depth,
                   "depth": depth, "bore_face_id": bore[3][0], "cbore_face_id": wide[3][0]}
        notes = (f"Counterbore ∅{fmt(2 * wide[0])} mm, {fmt(wide[2])} mm deep, on a ∅{fmt(d)} mm hole, "
                 f"{fmt(depth)} mm {ending} in all")
    elif sink:
        kind = "COUNTERSINK"
        params |= {"bore_diameter": d, "sink_diameter": sink[0], "cone_half_angle": sink[1] / 2, "sink_depth": sink[2],
                   "depth": depth, "apex": part.faces[sink[3]].geometry["apex"], "bore_face_id": bore[3][0],
                   "cone_face_id": sink[3]}
        notes = (f"Countersink ∅{fmt(sink[0])} mm, {fmt(sink[1])}° included angle, on a ∅{fmt(d)} mm hole, "
                 f"{fmt(depth)} mm {ending}")
    else:
        kind = "THROUGH_HOLE" if through else "BLIND_HOLE"
        params |= {"diameter": d, "radius": bore[0], "depth": depth}
        notes = f"∅{fmt(d)} mm, depth={fmt(depth)} mm"
    return DetectedFeature(kind, faces, sorted({e.id for e in edges}), params, max(0.4, confidence), std, notes)


def _join_crossed(part: _Part, features: list[DetectedFeature]) -> list[DetectedFeature]:
    """A hole that another one is drilled across is there in pieces; make it one again, unless
    there is more room between the pieces than there is hole, as in a pipe drilled through."""
    lines = defaultdict(list)
    for f in features:
        if f.feature_type in HOLES:
            p = f.parameters
            a = p["axis"] if max(p["axis"], key=abs) > 0 else _out((0, 0, 0), p["axis"], -1.0)
            foot = _out(p["axis_origin"], a, -_dot(p["axis_origin"], a))
            at = _dot(p["axis_origin"], a)
            far = at + p["depth"] * _dot(p["axis"], a)
            key = (part.body[f.face_ids[0]], *(round(c + 0.00123, 2) for c in (*a, *foot)))
            lines[key].append([min(at, far), max(at, far), f, a, foot])
    joined: dict[int, DetectedFeature | None] = {}
    for key, pieces in lines.items():
        if len(pieces) < 2:
            continue
        pieces.sort(key=lambda x: x[0])
        across_ = [(q, a, foot, min(x[0] for x in others), max(x[1] for x in others))
                   for k, others in lines.items() if k[0] == key[0] and abs(_dot(others[0][3], pieces[0][3])) < 0.99
                   for _, _, f, a, foot in others[:1]
                   for q in [f.parameters.get("diameter", f.parameters.get("bore_diameter")) / 2]]
        one = pieces[0]
        for two in pieces[1:]:
            low, high, a = one[1], two[0], one[3]
            middle = _out(one[4], a, (low + high) / 2)
            crossed = 1e-3 < high - low < one[1] - one[0] + two[1] - two[0] and any(
                _off(middle, foot, b) < q and start < _dot(middle, b) < stop
                and high - low < 2 * q / math.sqrt(1 - _dot(a, b) ** 2) + 0.05 for q, b, foot, start, stop in across_)
            whole = _joined(one[2], two[2], a) if crossed else None
            if whole:
                joined |= {id(one[2]): None, id(two[2]): None, id(whole): whole}
                one = [one[0], two[1], whole, a, one[4]]
            else:
                one = two
    if not joined:
        return features
    new = [w for w in joined.values() if w is not None]
    return [f for f in features if id(f) not in joined] + new


def _joined(low: DetectedFeature, high: DetectedFeature, a) -> DetectedFeature | None:
    """Two pieces of a hole, the first further back along *a*, as one."""
    p, q = low.parameters, high.parameters
    plain = ("THROUGH_HOLE", "BLIND_HOLE")
    if (any(k in x for k in ("thread", "steps", "enclosed") for x in (p, q)) or not (p["through"] or q["through"])
            or low.feature_type not in plain and high.feature_type not in plain
            or abs(p.get("diameter", p.get("bore_diameter")) - q.get("diameter", q.get("bore_diameter"))) > 1e-3):
        return None
    # It is made from its counterbored end, or its open one, or the one its axis starts from.
    ahead = (low.feature_type not in plain, p["through"], _dot(p["axis"], a) > 0)
    back = (high.feature_type not in plain, q["through"], _dot(q["axis"], a) < 0)
    near, far, way = (low, high, 1.0) if ahead >= back else (high, low, -1.0)
    p, q, into = dict(near.parameters), far.parameters, _out((0, 0, 0), a, way)
    if _dot(p["axis"], into) < 0:
        return None
    away = _dot(q["axis"], into) < 0
    depth = _dot(_sub(q["axis_origin"], p["axis_origin"]), into) + (0.0 if away else q["depth"])
    old, p["through"] = p["depth"], q["through"]
    p |= {k: depth for k in ("depth", "total_depth") if k in p}
    last = p.pop("exit_face_id", None)
    if q["through"]:
        p["exit_face_id"] = q.get("entry_face_id" if away else "exit_face_id", last)
    else:
        p |= {k: q[k] for k in ("bottom_face_id", "point_length") if k in q}
    kind = near.feature_type if near.feature_type not in plain else "THROUGH_HOLE" if q["through"] else "BLIND_HOLE"
    notes = near.notes.replace(f"{fmt(old)} mm", f"{fmt(depth)} mm")
    return DetectedFeature(kind, near.face_ids + far.face_ids, sorted({*near.edge_ids, *far.edge_ids}), p,
                           min(near.confidence, far.confidence), None,
                           notes if q["through"] else notes.replace(" through", " blind"))


def _tag_holes(part: _Part, holes: list[DetectedFeature]) -> None:
    """Say what standard size each hole is. A big one on its own is more likely a bore for
    something than there for a bolt."""
    def size(hole):
        return part.body[hole.face_ids[0]], round(hole.parameters.get("diameter", hole.parameters.get("bore_diameter")), 2)
    count = Counter(map(size, holes))
    for hole in holes:
        p = hole.parameters
        d = p.get("diameter", p.get("bore_diameter"))
        if not hole.standard_match and (d < 14 or count[size(hole)] > 1):
            hole.standard_match = _match_standard(d, p["through"], part.inches(hole.face_ids[0]))
        if hole.standard_match:
            hole.notes += f" — {hole.standard_match}"


def _beyond(part: _Part, end: _End | None) -> int | None:
    """The face at an end, a flat one if there are several."""
    faces = [f for _, f in end.links if f is not None] if end else []
    return next((f for f in faces if part.kind(f) == "PLANE"), faces[0] if faces else None)


def _center_2d(ao: tuple, axis: tuple) -> tuple:
    ax, ay, az = (abs(v) for v in axis)
    if az >= ax and az >= ay:
        return (ao[0], ao[1])
    elif ay >= ax:
        return (ao[0], ao[2])
    else:
        return (ao[1], ao[2])


# ---------------------------------------------------------------------------
# Bosses and shafts
# ---------------------------------------------------------------------------

def _read_boss(part: _Part, fid: int) -> DetectedFeature | None:
    tube = part.tube(fid)
    if tube is None or tube.sweep < _MOST:
        return None
    o, a, r = tube.origin, tube.axis, tube.radius
    g = part.faces[fid].geometry
    ends, held = {}, {}
    for way, end in ((-1, tube.low), (1, tube.high)):
        # It is as long as it was before its ends were chamfered or rounded.
        edge = part.beyond(fid, end, o, a, way, set(), inside=False)
        if edge and abs(edge.stop - edge.start) < r and abs(edge.r_stop - r) < 0.5 * r:
            end = edge.far
        ends[way], held[way] = end, part.held(end, a, way)
    up = 1 if held[-1] or not held[1] else -1           # away from what it stands on
    base, top = ends[-up], ends[up]
    height = abs(top.at - base.at)
    params: dict[str, Any] = {
        "diameter": 2 * r, "radius": r, "height": height, "axis": _out((0, 0, 0), a, up),
        "axis_origin": _out(o, a, base.at), "base_face_id": _beyond(part, base), "top_face_id": _beyond(part, top),
    }
    if held[1] and held[-1]:
        params["between"] = True                         # a neck between two wider parts
    if tube.sweep < _FULL - 0.02:
        params["open_side"] = True
    std, what = None, "boss"
    if g["type"] == "THREAD":
        params |= {k: g[k] for k in ("thread", "major_diameter", "minor_diameter", "lead", "hand")}
        params["thread_depth"] = tube.high.at - tube.low.at
        words = g["thread"] + (" left-hand" if g["hand"] == "left" else "")
        std, what = f"{words} thread", f"{words} thread"
    edges = [e for e in (tube.low.circle, tube.high.circle) if e] or [e for e, _ in tube.low.links + tube.high.links]
    return DetectedFeature("BOSS", [fid], sorted({e.id for e in edges}), params, 0.95 if std else 0.75, std,
                           f"∅{fmt(2 * r)} mm {what}, {fmt(height)} mm long")


def _find_grooves(features: list[DetectedFeature]) -> list[DetectedFeature]:
    """Grooves round a shaft (a short neck between two wider parts) and in a face (a recess with
    its middle left standing, as for an O-ring)."""
    floors = {f.parameters["bottom_face_id"]: f for f in features if f.feature_type == "BLIND_HOLE"}
    gone, out = set(), []
    for f in features:
        p = f.parameters
        if f.feature_type != "BOSS" or "thread" in p:
            out.append(f)
            continue
        hole = floors.get(p["base_face_id"])
        if p.get("between") and p["height"] < 0.5 * p["radius"]:
            at = _out(p["axis_origin"], p["axis"], p["height"] / 2)
            out.append(DetectedFeature(
                "GROOVE", f.face_ids, f.edge_ids,
                {"inner_diameter": p["diameter"], "width": p["height"], "axis": p["axis"], "center": at}, 0.75,
                notes=f"Groove round a shaft, {fmt(p['height'])} mm wide, ∅{fmt(p['diameter'])} mm at the bottom"))
        elif (hole and abs(hole.parameters["depth"] - p["height"]) < 1e-3 and hole.parameters["diameter"] > p["diameter"]
              and _coaxial(p["axis_origin"], p["axis"], hole.parameters["axis_origin"], hole.parameters["axis"])):
            q = hole.parameters
            gone.add(id(hole))
            out.append(DetectedFeature(
                "GROOVE", hole.face_ids + f.face_ids + [p["base_face_id"]], sorted({*hole.edge_ids, *f.edge_ids}),
                {"inner_diameter": p["diameter"], "outer_diameter": q["diameter"],
                 "width": (q["diameter"] - p["diameter"]) / 2, "depth": q["depth"], "axis": q["axis"],
                 "center": q["axis_origin"]}, 0.85,
                notes=f"Ring groove in a face, ∅{fmt(p['diameter'])} to ∅{fmt(q['diameter'])} mm, {fmt(q['depth'])} mm deep"))
        else:
            out.append(f)
    return [f for f in out if id(f) not in gone]


# ---------------------------------------------------------------------------
# Fillet
# ---------------------------------------------------------------------------

def _detect_fillet(part: _Part, fid: int) -> DetectedFeature | None:
    """The rounding of a round edge. It runs round the ring's own axis, where the bend of a bar or
    pipe, which is the same surface, runs along it between two ends."""
    g = part.faces[fid].geometry
    rim = part.rim(fid)
    if not any(part.goes_round(e, g["center"], normalize(g["axis_dir"])) for e in rim):
        return None
    return DetectedFeature(
        "FILLET", [fid], [e.id for e in rim],
        {"radius": g["minor_radius"], "adjacent_face_ids": _neighbours(part, rim, fid), "center": g["center"],
         "axis_dir": g["axis_dir"]},
        notes=f"Fillet R={fmt(g['minor_radius'])} mm")


def _neighbours(part: _Part, edges, fid: int) -> list[int]:
    return sorted({f for e in edges if (f := part.other(e, fid)) is not None})


def _detect_edge_fillet(part: _Part, fid: int) -> DetectedFeature | None:
    """A rounded straight edge: a partial cylinder that blends smoothly (tangent) into
    the faces either side, sweeping less than a half-turn. A slot's end sweeps exactly a
    half-turn and a hole a full turn, so neither is mistaken for one."""
    g = part.faces[fid].geometry
    rim = part.rim(fid)
    r = g["radius"]
    sides = [e for e in rim if e.geometry.get("type") == "LINE" and e.convexity == "tangent"]
    tube = part.tube(fid)
    if tube and tube.sweep >= math.radians(179):
        return None
    if not any(e.geometry.get("type") == "CIRCLE" for e in rim) and len(sides) < 2:
        return None
    tangent = [e for e in rim if e.convexity == "tangent"]
    beside = _neighbours(part, tangent, fid)
    if len(beside) < 2:
        return None
    convex = g.get("concave") is False
    return DetectedFeature(
        "FILLET", [fid], [e.id for e in rim],
        {"radius": r, "adjacent_face_ids": beside, "axis_dir": g["axis_dir"], "convex": convex},
        0.9, notes=f"Fillet R={fmt(r)} mm ({'rounded outside edge' if convex else 'inside corner'})")


# ---------------------------------------------------------------------------
# Chamfer
# ---------------------------------------------------------------------------

def _strips(part: _Part, fid: int) -> list[tuple]:
    """The ways a flat face can be seen as a strip: (direction, its outermost edges on one side, on
    the other, width, length) for every direction that two or more of its straight edges have."""
    g = part.faces[fid].geometry
    by_direction: list[tuple[tuple, list]] = []
    for e in part.rim(fid):
        if e.geometry.get("type") == "LINE":
            d = e.geometry["direction"]
            for known, edges in by_direction:
                if abs(_dot(known, d)) > 0.9999:
                    edges.append(e)
                    break
            else:
                by_direction.append((d, [e]))
    strips = []
    for d, edges in by_direction:
        side = _cross(g["normal"], d)
        where = [_dot(e.geometry["start"], side) for e in edges]
        low, high = min(where), max(where)
        if high - low > 1e-4:
            ends = [_dot(p, d) for e in edges for p in (e.geometry["start"], e.geometry["end"])]
            strips.append((d, [e for e, w in zip(edges, where) if w < low + 1e-4],
                           [e for e, w in zip(edges, where) if w > high - 1e-4], high - low, max(ends) - min(ends)))
    return sorted(strips, key=lambda s: s[3] / s[4])


def _detect_chamfer(part: _Part, fid: int) -> DetectedFeature | None:
    """A chamfer is a flat bevel cut along an edge: its two sides are parallel outside corners onto
    the two faces it bevels between, at a shallow angle (a 45° chamfer meets each at 45°, where an
    ordinary corner is 90°), and at least one of those is bigger than it is. (The face between two
    chamfers has the same sides as they do, and isn't one.)

    Its ends may touch any number of faces — bevelling a box edge leaves it touching
    four — so faces are not counted.
    """
    for _, left, right, width, length in _strips(part, fid):
        sides = left + right
        if any(e.convexity != "convex" or not 10 <= (e.dihedral_angle or 0) <= 80 for e in sides):
            continue                                      # a bevel, not a square corner
        one, two = left[0].dihedral_angle, right[0].dihedral_angle
        if one + two > 125:                               # the top of a gear tooth, say
            continue
        beside = [_neighbours(part, side, fid) for side in (left, right)]
        if not beside[0] or not beside[1] or set(beside[0]) & set(beside[1]):
            continue
        if max(sum(part.faces[f].area for f in fs) for fs in beside) < 1.5 * width * length:
            continue
        # How much it takes off each face: a chamfer is dimensioned by these, not by its own width.
        legs = [width * math.sin(math.radians(x)) / math.sin(math.radians(one + two)) for x in (two, one)]
        return _chamfer(part, fid, sorted(legs), width, sorted((one, two)), beside[0] + beside[1])
    return None


def _detect_round_chamfer(part: _Part, fid: int) -> DetectedFeature | None:
    """The chamfer on the end of a shaft or round boss, or on one of its shoulders."""
    g = part.faces[fid].geometry
    o, a = g["apex"], normalize(g["axis_dir"])
    circles = [e for e in part.rim(fid) if e.geometry.get("is_full_circle") and part.goes_round(e, o, a)]
    if len(circles) != 2 or any(e.convexity != "convex" for e in circles):
        return None
    small, big = sorted(circles, key=lambda e: e.geometry["radius"])
    f = part.other(big, fid)
    if part.kind(f) not in ("CYLINDER", "THREAD") or part.faces[f].geometry.get("concave") is not False:
        return None
    off = big.geometry["radius"] - small.geometry["radius"]
    along = abs(_dot(_sub(big.geometry["center"], small.geometry["center"]), a))
    if off > 0.5 * big.geometry["radius"] or along > big.geometry["radius"]:
        return None                                       # a taper
    angle = math.degrees(math.atan2(off, along))
    return _chamfer(part, fid, sorted((off, along)), math.hypot(off, along), sorted((angle, 90 - angle)),
                    _neighbours(part, circles, fid))


def _chamfer(part: _Part, fid: int, legs, face_width: float, angles, beside) -> DetectedFeature:
    angles = [round(x, 1) for x in angles]
    size = fmt(legs[0]) if legs[1] - legs[0] < 1e-3 else f"{fmt(legs[0])} × {fmt(legs[1])}"
    params = {"width": legs[0], "legs": list(legs), "face_width": face_width, "angles": angles,
              "adjacent_face_ids": sorted(beside)}
    if n := part.faces[fid].geometry.get("normal"):
        params["normal"] = n
    return DetectedFeature("CHAMFER", [fid], [e.id for e in part.rim(fid)], params, 0.9 if legs[0] < 10 else 0.7,
                           notes=f"Chamfer {size} mm at {angles[0]:g}°/{angles[1]:g}°")


# ---------------------------------------------------------------------------
# Slots
# ---------------------------------------------------------------------------

def _detect_slots(part: _Part, claimed: set[int]) -> list[DetectedFeature]:
    """A slot has two half-round ends of one radius, facing each other between two flat sides."""
    ends = []
    for fid in part.of_type("CYLINDER"):
        g = part.faces[fid].geometry
        tube = part.tube(fid) if fid not in claimed and g.get("concave") is not False else None
        if tube is None or abs(tube.sweep - math.pi) > 0.05:
            continue
        sides = [e for e in part.rim(fid) if e.geometry.get("type") == "LINE" and e.convexity == "tangent"]
        walls = [f for f in _neighbours(part, sides, fid) if part.kind(f) == "PLANE"]
        if len(walls) != 2:
            continue
        along = normalize(_cross(part.faces[walls[0]].geometry["normal"], tube.axis))
        reach = sum(_dot(_sub(p, tube.origin), along) for p in part.corners(walls))
        ends.append((fid, tube, tuple(math.copysign(1, reach) * c for c in along), walls))
    slots, used = [], set()
    for fid, tube, along, walls in ends:
        if fid in used:
            continue
        partners = []
        for other, tube2, along2, walls2 in ends:
            gap = _sub(tube2.origin, tube.origin)
            gap = _sub(gap, tuple(_dot(gap, tube.axis) * c for c in tube.axis))
            length = math.sqrt(_dot(gap, gap))
            if (other not in used and other != fid and abs(tube2.radius - tube.radius) < 1e-3
                    and _dot(along, along2) < -0.999 and length > 1e-6 and _dot(gap, along) > 0.9999 * length
                    and part.body[other] == part.body[fid]):
                partners.append((length, other, walls2, tube2))
        if not partners:
            # Open at the other end: a slot in from an edge, as for a bolt to slide into.
            far = [[e for e in part.rim(w) if e.convexity == "convex" and e.geometry.get("type") == "LINE"
                    and abs(_dot(e.geometry["direction"], tube.axis)) > 0.999
                    and _dot(_sub(e.geometry["start"], tube.origin), along) > 1e-6] for w in walls]
            if all(far):
                reach = min(_dot(_sub(es[0].geometry["start"], tube.origin), along) for es in far)
                slots.append(_slot(part, [fid], tube, along, walls, reach, open_=True))
            continue
        length, other, walls2, tube2 = min(partners, key=lambda p: p[0])
        used |= {fid, other}
        slots.append(_slot(part, [fid, other], tube, along, sorted({*walls, *walls2}), length))
    return slots


def _slot(part: _Part, ends: list[int], tube: _Tube, along, walls, length: float, open_: bool = False) -> DetectedFeature:
    """The slot going *length* along from the centre of its round end to that of the other, or to the edge."""
    o, a, r = tube.origin, tube.axis, tube.radius
    shut = {way: part.shut(end, o, a, way) for way, end in ((-1, tube.low), (1, tube.high))}
    entry = 1 if shut[-1] and not shut[1] else -1
    depth = tube.high.at - tube.low.at
    through = not shut[1] and not shut[-1]
    over_all = length + (r if open_ else 2 * r)
    params = {
        "width": 2 * r, "radius": r, "length": over_all, "depth": depth, "through": through,
        "axis": _out((0, 0, 0), a, -entry), "direction": _out((0, 0, 0), along, 1.0),
        "center": _out(_out(o, a, (tube.high if entry > 0 else tube.low).at), along, length / 2),
        "end_a_face_id": ends[0], "wall_face_ids": sorted(walls),
    }
    if open_:
        params["open_ends"] = True
        size = f"{fmt(over_all)} mm long, open at one end"
    else:
        params |= {"center_distance": length, "end_b_face_id": ends[1]}
        size = f"{fmt(over_all)} mm end to end ({fmt(length)} mm between centres)"
    faces = [*ends, *params["wall_face_ids"]]
    return DetectedFeature("SLOT", faces, sorted({e for f in faces for e in part.faces[f].edge_ids}), params, 0.9,
                           notes=f"Slot {fmt(2 * r)} mm wide, {size}, {fmt(depth)} mm {'through' if through else 'deep'}")


def _detect_channel(part: _Part, fid: int, claimed: set[int]) -> DetectedFeature | None:
    """A slot that runs out at an edge of the part: a flat floor with a wall up each of two
    opposite sides, and open at one or both ends — a keyway, a guide, the gap between two fins."""
    g = part.faces[fid].geometry
    n = g.get("outward_normal")
    if n is None:
        return None
    for d, left, right, width, length in _strips(part, fid):
        if any(e.convexity != "concave" for e in left + right):
            continue
        beside = [_neighbours(part, side, fid) for side in (left, right)]
        walls = beside[0] + beside[1]
        if not beside[0] or not beside[1] or any(part.kind(f) != "PLANE" or f in claimed for f in walls):
            continue
        ends = [e for e in part.rim(fid) if e not in left and e not in right
                and not {f for f in e.face_ids if f != fid} & claimed]
        if not any(e.convexity == "convex" for e in ends):
            continue
        # Both walls stand straight up from the floor and reach as far along it as it goes.
        if any(abs(_dot(part.faces[f].geometry["normal"], n)) > 0.2 for f in walls):
            continue
        if any(sum(e.geometry["length"] for e in side) < 0.7 * length for side in (left, right)):
            continue
        level = _dot(n, g["origin"])
        depth = min(max(_dot(n, p) for p in part.corners(fs)) for fs in beside) - level
        if depth < 1e-3 or _is_sliver(depth, width):
            continue
        across_ = _cross(n, d)
        points = part.corners([fid])
        mid = [(min(v) + max(v)) / 2 for axis in (d, across_) for v in [[_dot(p, axis) for p in points]]]
        center = tuple(mid[0] * d[i] + mid[1] * across_[i] + level * n[i] for i in range(3))
        depth = _keyway_depth(part, walls, n, center, width) or depth
        faces = [fid, *sorted(walls)]
        return DetectedFeature(
            "SLOT", faces, sorted({e for f in faces for e in part.faces[f].edge_ids}),
            {"width": width, "length": length, "depth": depth, "through": False, "open_ends": True,
             "axis": _out((0, 0, 0), n, -1.0), "direction": _out((0, 0, 0), d, 1.0), "center": _out(center, n, 0.0),
             "floor_face_id": fid, "wall_face_ids": sorted(walls)},
            0.8, notes=f"Open-ended slot {fmt(width)} mm wide, {fmt(depth)} mm deep, {fmt(length)} mm long" if length > width
            else f"Notch {fmt(width)} mm wide, {fmt(depth)} mm deep, across {fmt(length)} mm")
    return None


# ---------------------------------------------------------------------------
# Pockets and cut-outs
# ---------------------------------------------------------------------------

def _detect_pockets(part: _Part, claimed: set[int]) -> list[DetectedFeature]:
    """A pocket is a floor with walls rising from it: a planar face whose every edge to
    the rest of the part is an inside (concave) corner, plus the walls and blends joined
    to it by inside corners.

    Edges into features already found (a hole drilled through the floor, a boss standing
    on it) are ignored, so they don't hide the pocket. Outside corners are never crossed,
    which keeps the part's own outer shape — and a raised block's base, whose outer edges
    are outside corners — from being mistaken for a pocket.
    """
    used: set[int] = set()
    pockets = []
    for floor_fid in part.of_type("PLANE"):
        if floor_fid in claimed or floor_fid in used:
            continue
        rim = [e for e in part.rim(floor_fid) if any(f != floor_fid and f not in claimed for f in e.face_ids)]
        concave_rim = [e for e in rim if e.convexity == "concave"]
        if len(concave_rim) < 2 or any(e.convexity == "convex" for e in rim):
            continue
        # The walls are round it, not round something standing on it, and it doesn't reach the outside
        # of a shaft, as the end of a keyway does.
        outside = part.outside(floor_fid)
        if (not {e.id for e in concave_rim} & {e.id for e in outside}
                or any(e.convexity == "convex" and part.faces[part.other(e, floor_fid)].geometry.get("concave") is False
                       for e in outside)):
            continue

        # Walk out from the floor across inside corners — and across smooth (tangent)
        # joins into concave blends, so rounded pocket corners come along.
        faces, queue = {floor_fid}, [floor_fid]
        while queue:
            cur = queue.pop()
            for e in part.rim(cur):
                for nxt in e.face_ids:
                    if nxt == cur or nxt in faces or nxt in claimed:
                        continue
                    g = part.faces[nxt].geometry
                    blend = g.get("type") in ("CYLINDER", "TORUS") and g.get("concave", True)
                    if e.convexity == "concave" or (e.convexity == "tangent" and blend):
                        faces.add(nxt)
                        queue.append(nxt)
        walls = sorted(faces - {floor_fid})
        if not walls:
            continue
        used |= faces

        g = part.faces[floor_fid].geometry
        params: dict[str, Any] = {"floor_face_id": floor_fid, "wall_face_ids": walls, "n_faces": len(faces)}
        size = ""
        n = g.get("outward_normal")
        if n:
            level = _dot(n, g["origin"])
            params["depth"] = max(_dot(n, p) for p in part.corners(walls)) - level
            length, width, center, _ = _rectangle(part, rim, n, part.corners([floor_fid]), level)
            params["depth"] = _keyway_depth(part, walls, n, center, width) or params["depth"]
            params |= {"length": length, "width": width, "center": center, "axis": _out((0, 0, 0), n, -1.0)}
            if _is_sliver(params["depth"], width):
                continue
            size = f" {_outline(part, walls, params)}, {fmt(params['depth'])} mm deep,"
        pockets.append(DetectedFeature(
            "POCKET", sorted(faces), sorted({e for f in faces for e in part.faces[f].edge_ids}), params, 0.85,
            notes=f"Pocket:{size} floor F{floor_fid} with {len(walls)} wall faces"))
    return pockets


def _keyway_depth(part: _Part, walls, n, center, width: float) -> float | None:
    """How deep a slot cut along a shaft or a bore is: from the round face, as a keyway is given,
    and not from where its walls meet it, which is lower."""
    for w in walls:
        for e in part.rim(w):
            g = part.faces[f].geometry if (f := part.other(e, w)) is not None else {}
            if g.get("type") == "CYLINDER" and abs(_dot(g["axis_dir"], n)) < 1e-3:
                to_axis = _sub(g["axis_origin"], center)
                if abs(_dot(to_axis, _cross(g["axis_dir"], n))) < width / 2 and g["radius"] > width / 2:
                    depth = _dot(to_axis, n) + (-g["radius"] if g.get("concave") else g["radius"])
                    if depth > 1e-3:
                        return depth
    return None


def _is_sliver(depth: float, across: float) -> bool:
    """A step this low was left where two shapes nearly meet, such as a thread's end and a relief;
    nobody drew it."""
    return depth < min(0.05, 0.01 * across)


def _is_hexagon(part: _Part, walls, length: float, width: float) -> bool:
    return (len(walls) == 6 and all(part.kind(f) == "PLANE" for f in walls)
            and abs(length / width - 2 / math.sqrt(3)) < 1e-3)


def _outline(part: _Part, walls: list[int], params: dict) -> str:
    """The size of a pocket in words, and across its flats if it is a hexagon, as for a key or a nut."""
    length, width = params["length"], params["width"]
    if _is_hexagon(part, walls, length, width):
        params["across_flats"] = width
        return f"hexagon {fmt(width)} mm across flats"
    return f"{fmt(length)} × {fmt(width)} mm"


def _rectangle(part: _Part, edges, n, points, level: float) -> tuple[float, float, tuple, tuple]:
    """(length, width, centre, direction) of the rectangle round *points* in the plane square to *n*
    at *level*, turned to line up with the longest of *edges*."""
    lines = [e for e in edges if e.geometry.get("type") == "LINE" and abs(_dot(e.geometry["direction"], n)) < 1e-3]
    u = max(lines, key=lambda e: e.geometry["length"]).geometry["direction"] if lines else across(n)[0]
    v = _cross(n, u)
    reach = [(min(c), max(c)) for axis in (u, v) for c in [[_dot(p, axis) for p in points]]]
    size = [hi - lo for lo, hi in reach]
    mid = [(hi + lo) / 2 for lo, hi in reach]
    center = _out(tuple(mid[0] * u[i] + mid[1] * v[i] for i in range(3)), n, level)
    return max(size), min(size), center, u if size[0] >= size[1] else v


def _detect_cutouts(part: _Part, claimed: set[int]) -> list[DetectedFeature]:
    """A hole that isn't round: walls joined in a ring by inside corners, sharp or rounded, with
    neither floor nor lid."""
    found, seen = [], set()
    for start in part.of_type("PLANE"):
        if start in claimed or start in seen:
            continue
        first = next((e for e in part.rim(start) if e.geometry.get("type") == "LINE" and _turns_in(part, e)), None)
        if first is None:
            continue
        a = first.geometry["direction"]
        ring, queue, joints = {start}, [start], set()
        while queue and len(ring) < 200:
            for e in part.rim(queue.pop()):
                if e.geometry.get("type") != "LINE" or abs(_dot(e.geometry["direction"], a)) < 0.9999 or not _turns_in(part, e):
                    continue
                joints.add(e.id)
                for f in e.face_ids:
                    if f not in ring:
                        ring.add(f)
                        queue.append(f)
        seen |= ring
        flat = [f for f in ring if part.kind(f) == "PLANE"]
        # Once round, every wall is joined to two others. Walls on the floor of something aren't through.
        if len(flat) < 3 or len(joints) != len(ring) or any(f in claimed for f in flat):
            continue
        ends = [e for f in ring for e in part.rim(f) if e.id not in joints]
        if any(e.convexity == "concave" for e in ends):
            continue
        along = [_dot(p, a) for p in part.corners(ring)]
        depth = max(along) - min(along)
        if depth < 1e-3:
            continue
        level = max(along)
        length, width, center, _ = _rectangle(part, ends, a, part.corners(ring), level)
        params = {"length": length, "width": width, "depth": depth, "through": True, "center": center,
                  "axis": _out((0, 0, 0), a, -1.0), "floor_face_id": None, "wall_face_ids": sorted(flat), "n_faces": len(ring)}
        found.append(DetectedFeature(
            "POCKET", sorted(flat), sorted({e for f in flat for e in part.faces[f].edge_ids}), params, 0.85,
            notes=f"Cut-out {_outline(part, flat, params)} right through, {fmt(depth)} mm"))
    return found


def _detect_raised(part: _Part, claimed: set[int]) -> list[DetectedFeature]:
    """What stands up from a flat face: ribs, fins and pads. Its top has only outside corners, and
    walls on two or more sides of it come down to inside ones, on faces of one level."""
    found = []
    for fid in part.of_type("PLANE"):
        if fid in claimed:
            continue
        n = _outward(part.faces[fid].geometry)
        rim = part.rim(fid)
        walls = _neighbours(part, rim, fid)
        if any(e.convexity != "convex" for e in rim) or len(walls) < 3 or claimed & set(walls):
            continue
        feet = defaultdict(set)                           # level → the walls standing there
        for w in walls:
            for e in part.rim(w):
                f = part.other(e, w)
                if e.convexity == "concave" and part.kind(f) == "PLANE" and _dot(_outward(part.faces[f].geometry), n) > 0.999:
                    feet[round(_dot(n, part.faces[f].geometry["origin"]), 3)].add(w)
        if len(feet) != 1:
            continue
        (level, standing), = feet.items()
        flat = [w for w in standing if part.kind(w) == "PLANE"]
        if not any(_dot(_outward(part.faces[a].geometry), _outward(part.faces[b].geometry)) < -0.9 for a in flat for b in flat):
            continue
        height = _dot(n, part.faces[fid].geometry["origin"]) - level
        length, width, center, d = _rectangle(part, rim, n, part.corners([fid]), level)
        if height < 1e-3 or _is_sliver(height, width):
            continue
        kind = "RIB" if length > 3 * width else "PAD"
        faces = [fid, *sorted(standing)]
        hexagon = {"across_flats": width} if _is_hexagon(part, standing, length, width) else {}
        found.append(DetectedFeature(
            kind, faces, sorted({e for f in faces for e in part.faces[f].edge_ids}),
            {"width": width, "length": length, "height": height, "axis": _out((0, 0, 0), n, 1.0),
             "direction": _out((0, 0, 0), d, 1.0), "center": center, "top_face_id": fid, "wall_face_ids": sorted(standing), **hexagon},
            0.75, notes=f"{'Rib' if kind == 'RIB' else 'Raised pad'} {fmt(width)} × {fmt(length)} mm, {fmt(height)} mm high"))
    return found


def _turns_in(part: _Part, e: EdgeInfo) -> bool:
    """Whether an edge is an inside corner, or the join of a wall to the rounding of one."""
    return e.convexity == "concave" or (e.convexity == "tangent" and len(e.face_ids) == 2 and any(
        part.kind(f) == "CYLINDER" and part.faces[f].geometry.get("concave") for f in e.face_ids))


# ---------------------------------------------------------------------------
# Teeth
# ---------------------------------------------------------------------------

_MODULES = (0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 1, 1.125, 1.25, 1.375, 1.5, 1.75, 2, 2.25, 2.5, 2.75,
            3, 3.25, 3.5, 4, 4.5, 5, 5.5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 18, 20)


def _detect_teeth(part: _Part) -> list[DetectedFeature]:
    """Gears, sprockets, splines and the like, by the outline of their flat ends: the same piece
    of it over and over round a centre. Their flanks may be any kind of surface."""
    ends = []
    for fid in part.of_type("PLANE"):
        rim = [e for e in part.rim(fid) if len(e.vertex_ids) == 2]
        if len(rim) < 16:
            continue
        near = _Groups()
        for e in rim:
            near.join(*e.vertex_ids)
        loops = defaultdict(list)
        for e in rim:
            loops[near.find(e.vertex_ids[0])].append(e)
        for loop in loops.values():
            if len(loop) >= 16 and sum(e.convexity == "concave" for e in loop) < len(loop) / 2:
                if found := _repeats(part, fid, loop):
                    ends.append((fid, loop, *found))
    found, used = [], set()
    for k, (fid, loop, count, center, low, high) in enumerate(ends):
        if k in used:
            continue
        n = _out((0, 0, 0), _outward(part.faces[fid].geometry), -1.0)
        faces = set(_neighbours(part, loop, fid))
        along = [_dot(_sub(p, center), n) for p in part.corners(faces)]
        width = max(along)
        for j, (other, edges, *same) in enumerate(ends[k + 1:], k + 1):      # its far end
            if (j not in used and same[0] == count and abs(same[3] - high) < 1e-3 and _off(same[1], center, n) < 5e-3
                    and _dot(_outward(part.faces[other].geometry), n) > 0.999):
                theirs = set(_neighbours(part, edges, other))
                far = _dot(_sub(same[1], center), n)
                # Two halves that meet in the middle are a herringbone's.
                if far > 0 and width + max(_dot(_sub(same[1], p), n) for p in part.corners(theirs)) > far - 1e-3:
                    used.add(j)
                    faces |= theirs
                    width = far
                    break
        internal = any(math.dist(p, center) > high + 1e-3 for p in part.corners([fid])) or any(
            e.geometry.get("is_full_circle") and e.geometry["radius"] > high for e in part.rim(fid))
        params = {"teeth": count, "tip_diameter": 2 * (low if internal else high), "root_diameter": 2 * (high if internal else low),
                  "width": width, "internal": internal, "axis": n, "center": center}
        params |= _gear_size(params)
        tag = None
        if "module" in params:
            tag = (f"module {params['module']:g}" if "transverse_module" not in params else
                   f"module {params['transverse_module']:.4g} along its axis, {params['module']:.4g} across the teeth")
            tag += f", helix angle {params['helix_angle']:g}°" if "helix_angle" in params else ""
        found.append(DetectedFeature(
            "TEETH", sorted(faces), sorted({e for f in faces for e in part.faces[f].edge_ids}), params, 0.85, tag,
            f"{count} teeth round the {'inside' if internal else 'outside'}, ∅{fmt(params['tip_diameter'])} mm at the tips,"
            f" ∅{fmt(params['root_diameter'])} mm at the roots, {fmt(width)} mm wide" + (f" — {tag}" if tag else "")))
    return found


def _repeats(part: _Part, fid: int, loop: list[EdgeInfo]) -> tuple[int, tuple, float, float] | None:
    """(how many times a closed outline repeats round its centre, the centre, its least and
    greatest radius), when that is eight times or more."""
    points = np.array([part.points[v] for v in {v for e in loop for v in e.vertex_ids} if v in part.points])
    if len(points) < 8:
        return None
    center = points.mean(0)
    u, v = (np.array(x) for x in across(_outward(part.faces[fid].geometry)))
    x, y = (points - center) @ u, (points - center) @ v
    r, turn = np.hypot(x, y), np.arctan2(y, x)
    order = np.argsort(r)
    groups = np.split(order, np.nonzero(np.diff(r[order]) > 1e-3)[0] + 1)
    if r.min() < 1e-3:
        return None
    each = [(np.sort(turn[g]), 2e-3 / r[g[0]] + 1e-5) for g in groups]

    def turned(n: int) -> bool:
        """Whether it looks the same after the n-th part of a turn."""
        return all(np.abs(np.append(at[(step := len(at) // n):], at[:step] + _FULL) - at - _FULL / n).max() < near
                   for at, near in each)
    most = math.gcd(*(len(g) for g in groups))
    count = next((n for n in range(most, 7, -1) if most % n == 0 and turned(n)), None)
    if count is None:
        return None
    # The bottom of a round gap, or the top of a round tooth, is in the middle of its edge.
    reach = [float(r.min()), float(r.max())]
    for e in loop:
        g = e.geometry
        if g.get("type") == "CIRCLE" and "arc_length" in g and math.dist(g["center"], center) > 1e-2:
            c = np.array(g["center"])
            out = sum(np.array(part.points[i]) for i in e.vertex_ids) / 2 - c
            if (size := np.linalg.norm(out)) > 1e-3 * g["radius"]:
                way = 1 if g["arc_length"] < math.pi * g["radius"] else -1
                reach.append(float(np.linalg.norm(c + way * g["radius"] * out / size - center)))
    low, high = min(reach), max(reach)
    return (count, tuple(float(c) for c in center), low, high) if high - low > 0.01 * high else None


def _gear_size(p: dict) -> dict:
    """The module of standard teeth, which reach one module out from the pitch circle and one and
    a quarter in, and how much they lean, as far as their number and size tell for certain."""
    tip, root, z = p["tip_diameter"], p["root_diameter"], p["teeth"]
    for m in _MODULES:
        pitch = z * m
        if p["internal"]:                   # often with its tips shortened, to clear the other gear
            if abs(root - pitch - 2.5 * m) < 2e-4 * root and -2.01 * m < tip - pitch < -m:
                return {"module": m, "pitch_diameter": pitch}
        elif abs(tip - pitch - 2 * m) < 1e-3 * tip and abs(tip - root - 4.5 * m) < 0.03 * m:
            return {"module": m, "pitch_diameter": pitch}
        elif abs(tip - root - 4.5 * m) < 1e-3 * m and (lean := pitch / (tip - 2 * m)) < math.cos(math.radians(4)):
            angle = math.degrees(math.acos(lean))
            if angle < 46:
                return {"module": m, "pitch_diameter": tip - 2 * m, "helix_angle": round(angle, 2)}
    # A helical gear can also be made to a module seen along its axis.
    m = (tip - root) / 4.5
    along = (tip - 2 * m) / z
    if not p["internal"] and 0.7 < m / along < 0.998 and any(abs(along - x) < 2e-4 * x for x in _MODULES):
        angle = math.degrees(math.acos(m / along))
        if abs(angle - round(2 * angle) / 2) < 0.02:
            return {"module": m, "transverse_module": along, "pitch_diameter": z * along, "helix_angle": round(2 * angle) / 2}
    return {}


# ---------------------------------------------------------------------------
# Patterns
# ---------------------------------------------------------------------------

def _detect_patterns(part: _Part, features: list[DetectedFeature]) -> list[DetectedFeature]:
    """Features that are the same in every way but place: on one body, from one level, one way."""
    groups: dict[tuple, list[DetectedFeature]] = defaultdict(list)
    for feat in features:
        p = feat.parameters
        axis, at = p.get("axis"), p.get("axis_origin") or p.get("center")
        if not axis or not at or feat.feature_type not in (*HOLES, "BOSS", "SLOT", "POCKET", "RIB", "PAD", "GROOVE"):
            continue
        size = [p.get(k) for k in ("diameter", "bore_diameter", "cbore_diameter", "sink_diameter", "cbore_depth",
                                   "depth", "height", "width", "length", "thread_depth", "inner_diameter")]
        turned = [round(abs(c), 3) for c in p["direction"]] if "direction" in p else None
        if p.get("through"):                              # it has no right way up
            axis = max(axis, tuple(-c for c in axis))
            at = min(at, _out(at, p["axis"], p.get("depth", 0.0)), key=lambda q: _dot(q, axis))
        key = (feat.feature_type, part.body[feat.face_ids[0]], p.get("thread"), str(turned),
               *(None if v is None else round(v, 2) for v in size), *(round(c, 3) + 0.0 for c in axis),
               round(_dot(at, axis), 2) + 0.0)
        groups[key].append(feat)

    patterns = []
    for (ftype, *_), members in groups.items():
        if len(members) < 2:
            continue
        p = members[0].parameters
        centers = [m.parameters.get("axis_origin") or m.parameters["center"] for m in members]
        # Through holes may be told from either side; take them all at one level.
        centers = [_out(c, p["axis"], -_dot(_sub(c, centers[0]), p["axis"])) for c in centers]
        layout, extra = _layout(centers, p["axis"])
        if layout.startswith("nearest") and len(members) > 4:
            # A bore among bolt holes that happen to be as big isn't one of them.
            middle = [sum(c) / len(centers) for c in zip(*centers)]
            k = min(range(len(centers)), key=lambda i: math.dist(centers[i], middle))
            others = centers[:k] + centers[k + 1:]
            better = _layout(others, p["axis"])
            if math.dist(centers[k], middle) < 5e-3 and not better[0].startswith("nearest"):
                (layout, extra), centers, members = better, others, members[:k] + members[k + 1:]
        d = p.get("diameter", p.get("bore_diameter"))
        size = p["thread"] if "thread" in p else f"∅{fmt(d)} mm" if d else f"{fmt(p['width'])} × {fmt(p['length'])} mm" if "length" in p else \
            f"{fmt(p['width'])} mm wide"
        patterns.append(DetectedFeature(
            "PATTERN", [f for m in members for f in m.face_ids], [e for m in members for e in m.edge_ids],
            {"child_type": ftype, "count": len(members), "size": size, **{k: p[k] for k in ("diameter", "thread") if k in p},
             "layout": layout, **extra, "centers": centers, "axis": p["axis"],
             "child_face_ids": [m.face_ids[0] for m in members if m.face_ids]},
            min(m.confidence for m in members), notes=f"{len(members)}× {ftype} {size}: {layout}"))
    return patterns


def _layout(centers: list[tuple], axis) -> tuple[str, dict]:
    """How things of one kind are laid out, seen along their axis, in words and as numbers."""
    u, v = across(axis)
    points = np.array([[_dot(c, u), _dot(c, v)] for c in centers])
    n = len(points)
    to = [np.hypot(*(points[i + 1:] - points[i]).T) for i in range(min(n - 1, 400))]
    i = min(range(len(to)), key=lambda k: to[k].min())
    nearest = float(to[i].min())
    step = (points[i + 1 + int(to[i].argmin())] - points[i]) / (nearest or 1.0)
    far = points[1 + int(to[0].argmax())] - points[0]
    length = float(np.hypot(*far))
    if length < 5e-3:
        return "at one place", {}

    if np.ptp(points @ np.array((-far[1], far[0]))) / length < 1e-2:
        gap, text = _spacing(_levels(points @ far / length))
        way = next((f" along {name}" for name, e in zip("XYZ", np.eye(3))
                    if abs(_dot(e, u) * far[0] + _dot(e, v) * far[1]) > 0.9999 * length), "")
        return (f"{text} mm apart{way}" if n == 2 else f"in a row{way}, {text} mm apart"), {"spacing": gap}
    for x, y in ((1.0, 0.0), step):
        columns, rows = _levels(points @ np.array((x, y))), _levels(points @ np.array((-y, x)))
        if len(columns) > 1 and len(rows) > 1 and len(columns) * len(rows) == n:
            (dx, sx), (dy, sy) = _spacing(columns), _spacing(rows)
            words = f"{len(columns)} × {len(rows)} grid, {sx} × {sy} mm apart"
            if n == 4:
                words = f"corners of a {sx} × {sy} mm rectangle" if abs(dx - dy) > 1e-3 else \
                    f"corners of a {sx} mm square (∅{fmt(dx * math.sqrt(2))} mm circle)"
            return words, {"spacing": [dx, dy], "rows": [len(columns), len(rows)]}

    # On a circle? The one that fits best goes through all of them or none.
    (cx, cy, c), *_ = np.linalg.lstsq(np.column_stack([2 * points, np.ones(n)]), (points ** 2).sum(1), rcond=None)
    r = math.sqrt(max(0.0, c + cx * cx + cy * cy))
    if np.abs(np.hypot(*(points - (cx, cy)).T) - r).max() < 1e-2:
        angles = np.sort(np.arctan2(points[:, 1] - cy, points[:, 0] - cx))
        even = np.ptp(np.diff(np.append(angles, angles[0] + _FULL))) < 1e-3
        if even or n > 4:
            return (f"{'evenly' if even else 'unevenly'} spaced on a ∅{fmt(2 * r)} mm circle",
                    {"circle_diameter": 2 * r, "spacing": nearest})
    return f"nearest two {fmt(nearest)} mm apart", {"spacing": nearest}


def _levels(values) -> list[float]:
    """The distinct values among these, in order."""
    out: list[float] = []
    for v in sorted(values):
        if not out or v - out[-1] > 5e-3:
            out.append(float(v))
    return out


def _spacing(levels: list[float]) -> tuple[float, str]:
    steps = [b - a for a, b in zip(levels, levels[1:])]
    if max(steps) - min(steps) < 5e-3:
        return sum(steps) / len(steps), fmt(sum(steps) / len(steps))
    return min(steps), "/".join(fmt(s) for s in steps[:8]) + ("/…" if len(steps) > 8 else "")
