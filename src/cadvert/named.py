"""Named shapes: a body described once and used many times, and the same body a little smaller or
bigger all round.

A product is mostly one outside shape used again and again: the shell is cut from it, the space
inside it is the same shape a wall smaller, the lid has to fit it with a gap, a button is a piece
of its skin. So a recipe can name it::

    "shapes": {"body": [{"op": "freeform", …}, {"op": "freeform", …, "note": "cabin"}]},
    "steps": [
      {"op": "shape", "name": "body"},
      {"op": "shape", "name": "body", "inset": 2.4, "open": ["bottom"], "mode": "cut"}
    ]

A joined-up body can't simply be offset: OpenCascade gives up on one whose faces flow into each
other, or never comes back from it. But the steps that made it are still at hand, so its inside is
put together the same way from theirs: what they add, smaller by the wall; what they cut away,
bigger by it. ``shell`` uses the same for the bodies OpenCascade can't hollow.
"""

from __future__ import annotations

import json
import math
from collections import OrderedDict
from contextvars import ContextVar

import numpy as np

from . import build as _b
from .build import RecipeError

SOLIDS: dict[str, set] = {
    "shape": {"name", "inset", "outset", "open"},
    "panel": {"of", "from", "profile", "thickness", "gap"},
}
EDITS: dict[str, set] = {}

_MAX_SHAPES = 40
_KEPT = 24                          # how many finished shapes are kept to use again
_FLOWING = {"freeform", "loft"}     # made in any size by ``shapes``
_SIDES = {"left": "-x", "right": "+x", "front": "-y", "back": "+y", "bottom": "-z", "top": "+z"}

# What a shape came out as and what there was to say about it, by everything that went into it.
_made: OrderedDict = OrderedDict()


class _Known:
    """The shapes named in the recipe being built, and the parameters their formulas can use."""

    def __init__(self, shapes: dict, names: dict, warnings: list | None = None):
        self.shapes, self.names = shapes, names
        self.warnings = [] if warnings is None else warnings
        self.making: tuple = ()     # the names being made, so one can't be made from itself
        self.steps: list = []       # the steps of the body so far, their formulas worked out


_KNOWN: ContextVar[_Known] = ContextVar("NAMED_SHAPES", default=_Known({}, {}))


def read(raw, above: dict | None = None) -> dict:
    """The "shapes" of a recipe added to those it was given, as {name: list of steps}."""
    out = dict(above or {})
    if raw is None:
        return out
    if not isinstance(raw, dict):
        raise RecipeError("\"shapes\" is an object: {\"name\": a step, or a list of steps}")
    if len(raw) + len(out) > _MAX_SHAPES:
        raise RecipeError(f"a recipe can name at most {_MAX_SHAPES} shapes")
    for name, steps in raw.items():
        steps = [steps] if isinstance(steps, dict) else steps
        if not isinstance(steps, list) or not steps or not all(isinstance(x, dict) for x in steps):
            raise RecipeError(f"shape \"{name}\" must be a step, or a list of steps")
        out[str(name)] = steps
    return out


def using(shapes: dict, names: dict, warnings: list):
    """Make these the shapes that steps can name, until ``done`` is given what this returns."""
    return _KNOWN.set(_Known(shapes, names, warnings))


def done(token) -> None:
    _KNOWN.reset(token)


def built(op: str, s: dict) -> None:
    """Remember a step of the body being built: ``shell`` may have to hollow it from them."""
    _KNOWN.get().steps.append((op, s))


def so_far() -> list[tuple[str, dict]]:
    return list(_KNOWN.get().steps)


def make(op: str, s: dict):
    if op == "panel":
        return _panel(s)
    by = _grown(s)
    if "open" in s and by <= 0:
        raise RecipeError("\"open\" goes with an \"inset\": it runs the space inside out through a flat side")
    return _copy(_shape(s.get("name"), by, s.get("open", [])))


# ── Shapes by name ───────────────────────────────────────────────────────────

def _grown(s: dict) -> float:
    """How much smaller all round a shape step wants the shape; bigger, if negative."""
    if "inset" in s and "outset" in s:
        raise RecipeError("give \"inset\" (smaller all round) or \"outset\" (bigger all round), not both")
    for key, sign in (("inset", 1), ("outset", -1)):
        if key in s and s[key] != 0:
            return sign * _b._length(s, key)
    return 0.0


def _steps(name) -> list[tuple[str, dict]]:
    """The steps of a named shape with their formulas worked out."""
    known = _KNOWN.get()
    if not isinstance(name, str) or name not in known.shapes:
        there = ", ".join(f"\"{n}\"" for n in known.shapes)
        raise RecipeError(f"there is no shape named {name!r}; "
                          + (f"the recipe's \"shapes\" has {there}" if there else
                             "name it in the recipe's \"shapes\": {\"body\": {\"op\": \"freeform\", …}}"))
    out = []
    for i, step in enumerate(known.shapes[name], start=1):
        try:
            op, copies = _b.ready(step, known.names)
        except RecipeError as exc:
            raise RecipeError(f"shape \"{name}\", step {i}: {exc}") from None
        out += [(op, c) for c in copies]
    return out


def _shape(name, by: float, sides):
    """A named shape, *by* smaller all round, run out through its *sides*."""
    known = _KNOWN.get()
    steps = _steps(name)
    if name in known.making:
        raise RecipeError(f"shape \"{name}\" is made from itself")
    uses_others = any(op in SOLIDS for op, _ in steps)
    key = json.dumps([_b.UNIT_MM.get(), round(by, 9), sides, steps,
                      [known.shapes, known.names] if uses_others else None], sort_keys=True, default=str)
    if key in _made:
        _made.move_to_end(key)
        solid, said = _made[key]
        known.warnings += [w for w in said if w not in known.warnings]
        return solid
    token = _KNOWN.set(inner := _Known(known.shapes, known.names, said := []))
    inner.making = (*known.making, name)
    try:
        if not by:
            solid = None
            for i, (op, s) in enumerate(steps, start=1):
                label = f"Shape \"{name}\", step {i} ({op})"
                try:
                    solid = _b._run_step(op, s, solid, said, label)
                    built(op, s)
                except RecipeError as exc:
                    raise RecipeError(f"shape \"{name}\", step {i}: {exc}") from None
            if not _b._is_valid(solid):
                solid = _b._fix(solid)
        else:
            inner.making = known.making
            whole = _shape(name, 0.0, [])
            inner.making = (*known.making, name)
            solid = resized(steps, by, whole, said, f"shape \"{name}\"")
            if by > 0:
                said += thin_spots(whole, solid, by, f"shape \"{name}\" with an inset of {by:g}")
            if sides:
                solid = opened(solid, _b._select_faces(whole, _facing(sides)), by)
    finally:
        _KNOWN.reset(token)
    _made[key] = solid, said
    known.warnings += [w for w in said if w not in known.warnings]
    while len(_made) > _KEPT:
        _made.popitem(last=False)
    return solid


def _facing(sides) -> list:
    sides = [sides] if isinstance(sides, (str, dict)) else sides
    if not isinstance(sides, list):
        raise RecipeError("\"open\" lists the flat sides left open, e.g. [\"bottom\"]")
    return [_SIDES.get(x, x) if isinstance(x, str) else x for x in sides]


def _copy(shape):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
    return BRepBuilderAPI_Copy(shape).Shape()


# ── The inside of a body, from the steps that made it ────────────────────────

def hollow(body, steps: list, wall: float, faces: list, warnings: list[str], label: str):
    """The body *steps* made, with walls all round but for the flat *faces* left open."""
    inside = resized(steps, wall, body, warnings, label)
    warnings += thin_spots(body, inside, wall, label)
    if faces:
        inside = opened(inside, faces, wall)
    return _b._combined("cut", body, [inside])


def resized(steps: list, by: float, whole, warnings: list[str], label: str):
    """The body *steps* make, *by* smaller all round (bigger, if negative): each solid they add is
    made smaller, and each they cut away bigger. *whole* is the body itself."""
    added = [(op, s, _placed(op, s, _solid(op, s)))
             for op, s in steps if op != "hole" and _is_solid(op) and s.get("mode", "add") == "add"]
    body = None
    for op, s in steps:
        if op == "shell" or {"wall", "inside"} & set(s):
            raise RecipeError(f"{label} is hollow already; leave the \"{'wall' if op != 'shell' else 'shell'}\" out "
                              "of it, and cut the same shape with an \"inset\" out of it instead")
        if op == "mirror" and body is not None:
            body = _mirrored(body, s, by)
        elif op in ("fillet", "chamfer") and body is not None:
            body = _eased(op, s, body, by)
        elif op == "hole" or _is_solid(op):
            mode = "cut" if op == "hole" else s.get("mode", "add")
            tools = [t for t in _tools(op, s, -by if mode == "cut" else by, whole, warnings, label) if t is not None]
            if by > 0 and mode == "add":
                mine = next(shapes for o, x, shapes in added if x is s)
                others = [t for _, x, shapes in added if x is not s for t in shapes]
                tools = [_run_through(t, _buried(out, others), by, 2.2 * by) for t, out in zip(tools, mine)]
            if not tools:
                if mode == "intersect":
                    body = None
                continue
            if body is None:
                if mode == "add":
                    body = tools[0] if len(tools) == 1 else _b._boolean("add", tools[0], tools[1:])
                continue
            body = _b._combined(mode, body, tools)
    pieces = sorted(_b._solids(body), key=_b._volume, reverse=True) if body is not None else []
    if not pieces or _b._volume(pieces[0]) <= 0:
        raise RecipeError(f"there is no room inside {label} for {by:g} mm walls; use a thinner wall")
    # The sealed-up insides of lamps, bosses and the like are left solid.
    rooms = [p for p in pieces if _b._volume(p) > 0.02 * _b._volume(pieces[0])]
    if len(rooms) > 1 and by > 0:
        warnings.append(f"{label}: the space inside comes to {len(rooms)} separate rooms with {by:g} mm walls between "
                        f"them; let the solids it is joined from reach at least {2 * by:g} mm into each other.")
    if len(rooms) == len(pieces):
        return body
    return rooms[0] if len(rooms) == 1 else _b._boolean("add", rooms[0], rooms[1:])


def _is_solid(op: str) -> bool:
    return op in _b._SOLID_OPS or _b._module_for("SOLIDS", op) is not None


def _plain(s: dict) -> dict:
    return {k: v for k, v in s.items() if k not in ("mode", "pattern", "mirror")}


def _solid(op: str, s: dict):
    module = None if op in _b._SOLID_OPS else _b._module_for("SOLIDS", op)
    return module.make(op, _plain(s)) if module else _b._primitive(op, _plain(s))


def _placed(op: str, s: dict, solid) -> list:
    return [t for group in _b.copies([[solid]], s) for t in group]


def _tools(op: str, s: dict, by: float, whole, warnings, label: str) -> list:
    """The solids of a step, each *by* smaller all round, wherever its pattern puts them."""
    if op == "hole":
        from .hardware import screw_hole
        groups = _b._hole_tools(screw_hole(s, _b.UNIT_MM.get()), whole, [], label)
        return [_offset(t, by) for g in _b.copies(groups, s) for t in g[:-1]]       # (but for the sliver above)
    solid = _smaller(op, _plain(s), by)
    return [] if solid is None else _placed(op, s, solid)


def _smaller(op: str, s: dict, by: float):
    """One step's solid, *by* smaller all round; None when nothing is left of it."""
    from . import shapes
    if op in _FLOWING:
        try:
            return shapes.moved(op, s, by)
        except shapes.NoRoom:
            return None
    if op == "shape":
        by += _grown(s)
        if "open" in s:
            raise RecipeError("a shape with an \"open\" side can't be made smaller again")
        return _shape(s.get("name"), by, [])
    if op == "box":
        size = _b._vec(s.get("size"), 3, "size", positive=True)
        if min(size) <= 2 * by + 1e-6:
            return None
        s = {**s, "size": (size - 2 * by).tolist()}
        if "corner" in s:
            s["corner"] = (_b._vec(s["corner"], 3, "corner") + by).tolist()
        else:
            s.setdefault("center", [0, 0, size[2] / 2])
        return _b._primitive(op, s)
    if op == "cylinder":
        r, h, axis = _b._radius(s), _b._length(s, "height"), _b._direction(s.get("axis", "+z"), "axis")
        if min(2 * r, h) <= 2 * by + 1e-6:
            return None
        base = (_b._point(s, "base") + axis * by).tolist()
        return _b._primitive(op, {"radius": r - by, "height": h - 2 * by, "axis": axis.tolist(), "base": base})
    if op == "sphere":
        r = _b._radius(s)
        return _b._primitive(op, {"center": _b._point(s, "center").tolist(), "radius": r - by}) if r > by else None
    return _offset(_solid(op, s), by)


def _offset(solid, by: float):
    """Any other solid, by OpenCascade's offset; None when it is too thin to have an inside."""
    from OCP.BRepOffset import BRepOffset_Skin
    from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeOffsetShape
    from OCP.GeomAbs import GeomAbs_Arc, GeomAbs_Intersection
    full = _b._volume(solid)
    if by > 0 and _thickness(solid) <= 2 * by:
        return None
    if not _b._freeform_tips(solid):                        # which it doesn't survive trying
        for join in (GeomAbs_Intersection, GeomAbs_Arc):
            try:
                mk = BRepOffsetAPI_MakeOffsetShape()
                mk.PerformByJoin(solid, -by, 1e-3, BRepOffset_Skin, False, False, join)
                shape = mk.Shape() if mk.IsDone() else None
            except Exception:
                continue
            if shape is None or shape.IsNull():
                continue
            found = _b._solids(shape)
            if len(found) != 1 or not _b._is_valid(found[0]):
                continue
            if 0 < _b._volume(found[0]) < full if by > 0 else _b._volume(found[0]) > full:
                return found[0]
    raise RecipeError(f"couldn't make it {abs(by):g} mm {'smaller' if by > 0 else 'bigger'} all round; freeform, loft, "
                      "box, cylinder, sphere and plain extrusions can be — make it from those, or draw the "
                      f"{'smaller' if by > 0 else 'bigger'} one with its own step")


def _thickness(solid) -> float:
    """Twice the volume over the surface: about how thick a plate is, and more than the least
    thickness of anything else."""
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(solid, props)
    return 2 * _b._volume(solid) / max(props.Mass(), 1e-12)


def _eased(op: str, s: dict, body, by: float):
    """A rounded edge of the body, on its inside: by as much less as the wall is thick. One much
    smaller than the wall leaves the inside sharp."""
    key = "radius" if op == "fillet" else "distance"
    size = _b._length(s, key) - by * (1 if op == "fillet" else 0.6)
    if size < 0.5 * by or size <= 0:
        return body
    try:
        return getattr(_b, f"_{op}")(body, size, s.get("edges", "all"), [], "")
    except RecipeError:
        return body                                         # the thin places, if any, are reported


def _mirrored(body, s: dict, by: float):
    """The inside with its mirror image. Where the body was cut off flat at the mirror's plane the
    halves join up into one, and so must their insides."""
    if by > 0:
        plane, offset = _b._plane(s)
        n = np.array(_b._PLANES[plane][2])
        body = _run_through(body, [(n * way, way * offset) for way in (1, -1)], by, by + 0.01)
    return _b._mirror(body, {k: v for k, v in s.items() if k in ("plane", "offset")})


# ── Running a space out through flat sides ───────────────────────────────────

def opened(inside, faces: list, wall: float):
    """The space inside a body run out through flat *faces* of it, so that cutting it out leaves
    them open."""
    planes = []
    for f in faces:
        normal, point = _b._plane_of(f)
        if normal is None:
            raise RecipeError("only a flat side can be left open")
        planes.append((normal, float(normal @ point)))
    out = _run_through(inside, planes, wall, 1.2 * wall)
    if out is inside:
        raise RecipeError("there is no space behind the side to be left open; the body is solid there")
    return out


def _run_through(inside, planes: list, wall: float, reach: float):
    """The space inside, with whichever of its flat sides lie a wall's thickness behind one of the
    *planes* (a normal and the level along it) carried on by *reach*.

    The sides are put together with the rest of its faces as they are: adding a block that starts
    exactly where the space ends is what booleans are worst at.
    """
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism

    from . import skin
    out, changed = [], False
    for solid in _b._solids(inside):
        faces = []
        for f in _faces(solid):
            n, point = _b._plane_of(f)
            way = next((np.asarray(normal) for normal, level in planes if n is not None and float(n @ normal) > 0.9999
                        and abs(float(normal @ point) - level + wall) < 0.05 * wall), None)
            if way is None:
                faces.append(f)
                continue
            faces += [g for g in _faces(BRepPrimAPI_MakePrism(f, _b._gvec(way * reach)).Shape()) if not g.IsSame(f)]
            changed = True
        try:
            out.append(skin.enclose([faces]) if len(faces) > len(_faces(solid)) else solid)
        except skin.SkinError:
            raise RecipeError("couldn't carry the space inside on through its flat side") from None
    if not changed:
        return inside
    return out[0] if len(out) == 1 else _b._boolean("add", out[0], out[1:])


def _buried(solid, others: list) -> list:
    """The flat sides of a solid that lie inside the rest of the body, as planes: where a cabin
    sits on a hull, and the space inside goes from one into the other."""
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.TopAbs import TopAbs_IN, TopAbs_ON
    if not others:
        return []
    look = [BRepClass3d_SolidClassifier(o) for o in others]
    out = []
    for f in _faces(solid):
        normal, middle = _b._plane_of(f)
        if normal is None:
            continue
        rim = _rim(f)
        spots = np.concatenate([middle[None], middle + 0.9 * (rim - middle)])

        def within(p) -> bool:
            for c in look:
                c.Perform(_b._pnt(p), 1e-4)
                if c.State() in (TopAbs_IN, TopAbs_ON):
                    return True
            return False

        if all(within(p) for p in spots):
            out.append((normal, float(normal @ middle)))
    return out


def _faces(shape) -> list:
    from .shapes import _faces as faces
    return faces(shape)


def _rim(face) -> np.ndarray:
    """A few points round the edge of a face."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    pts = []
    ex = TopExp_Explorer(face, TopAbs_EDGE)
    while ex.More() and len(pts) < 200:
        c = BRepAdaptor_Curve(TopoDS.Edge_s(ex.Current()))
        pts += [_b._np(c.Value(float(t))) for t in np.linspace(c.FirstParameter(), c.LastParameter(), 6)]
        ex.Next()
    return np.array(pts).reshape(-1, 3)


# ── Looking for thin places ──────────────────────────────────────────────────

def thin_spots(body, inside, wall: float, label: str, least: float = 0.8) -> list[str]:
    """What to say about the places where the wall between a body and the space inside it has come
    out much thinner than asked, or has a hole in it."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.TopAbs import TopAbs_OUT

    points, _ = _spread(inside, 0.8 * wall, 4000)
    skin, normals = _spread(body, 0.5 * wall, 60000)
    d, k = _nearest(points, skin, 1.2 * wall)
    d = np.where(k >= 0, ((skin[k] - points) * normals[k]).sum(axis=1), math.inf)       # less than 0: outside it
    limit = min(least / _b.UNIT_MM.get(), 0.5 * wall)
    # That is quick, and wrong beside the body's edges: so the worst of them are measured properly.
    surface = _shells(body)
    look = BRepClass3d_SolidClassifier(body)
    for _ in range(8):
        at = int(np.argmin(d))
        if d[at] > limit:
            break
        p = points[at]
        measure = BRepExtrema_DistShapeShape(BRepBuilderAPI_MakeVertex(_b._pnt(p)).Vertex(), surface)
        gap = float(measure.Value()) if measure.IsDone() else math.inf
        near = ", ".join(f"{x:.4g}" for x in p)
        look.Perform(_b._pnt(p), 1e-4)
        if look.State() == TopAbs_OUT and gap > 0.05 * wall:
            return [f"{label}: the space inside breaks through the surface near [{near}]: something there is cut "
                    f"deeper than the {wall:g} mm wall."]
        if gap < limit:
            return [f"{label}: the wall is only {gap:.2g} mm thick near [{near}]."]
        d[np.linalg.norm(points - p, axis=1) < 2 * wall] = math.inf
    return []


def _shells(body):
    """A body's surface on its own: to its solid, a point inside has no distance at all."""
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Compound
    builder, out = BRep_Builder(), TopoDS_Compound()
    builder.MakeCompound(out)
    for f in _faces(body):
        builder.Add(out, f)
    return out


def _spread(shape, apart: float, most: int) -> tuple[np.ndarray, np.ndarray]:
    """Points about evenly spread over a shape's surface, and the way out at each."""
    from .export import tessellate
    pts, normals = [], []
    for body in tessellate(shape)[:1]:
        p, t = np.asarray(body.positions, float), np.asarray(body.triangles)
        a, b, c = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]
        n = np.cross(b - a, c - a)
        size = np.linalg.norm(n, axis=1)
        a, b, c, n, size = (x[size > 1e-12] for x in (a, b, c, n, size))
        apart = max(apart, math.sqrt(size.sum() / 2 / most))
        # Enough points in each triangle for its size; small ones share, by chance but always the same.
        want = size / 2 / apart**2
        rng = np.random.default_rng(1)
        count = np.floor(want + rng.random(len(want))).astype(int)
        k = np.repeat(np.arange(len(a)), count)
        u, v = rng.random(len(k)), rng.random(len(k))
        over = u + v > 1
        u[over], v[over] = 1 - u[over], 1 - v[over]
        pts.append(a[k] + (b[k] - a[k]) * u[:, None] + (c[k] - a[k]) * v[:, None])
        normals.append(n[k] / size[k, None])
    return np.concatenate(pts), np.concatenate(normals)


def _nearest(points: np.ndarray, cloud: np.ndarray, reach: float) -> tuple[np.ndarray, np.ndarray]:
    """For each point the distance to the nearest of a cloud and which it is (-1: none in reach)."""
    low = np.minimum(points.min(axis=0), cloud.min(axis=0)) - reach
    cell = np.floor((cloud - low) / reach).astype(np.int64) + 1
    span = cell.max(axis=0) + 3
    mine = np.floor((points - low) / reach).astype(np.int64) + 1
    span = np.maximum(span, mine.max(axis=0) + 3)
    key = (cell[:, 0] * span[1] + cell[:, 1]) * span[2] + cell[:, 2]
    order = np.argsort(key, kind="stable")
    key = key[order]
    best, which = np.full(len(points), math.inf), np.full(len(points), -1)
    for step in np.array(np.meshgrid(*[[-1, 0, 1]] * 3)).reshape(3, -1).T:
        at = mine + step
        want = (at[:, 0] * span[1] + at[:, 1]) * span[2] + at[:, 2]
        first, last = np.searchsorted(key, want), np.searchsorted(key, want, side="right")
        count = last - first
        who = np.repeat(np.arange(len(points)), count)
        if not len(who):
            continue
        there = order[np.repeat(first - np.concatenate([[0], np.cumsum(count)[:-1]]), count) + np.arange(len(who))]
        d = np.linalg.norm(points[who] - cloud[there], axis=1)
        by = np.lexsort((d, who))
        who, there, d = who[by], there[by], d[by]
        top = np.concatenate([[True], who[1:] != who[:-1]])
        who, there, d = who[top], there[top], d[top]
        closer = d < best[who]
        best[who[closer]], which[who[closer]] = d[closer], there[closer]
    far = best > reach
    which[far] = -1
    return best, which


# ── Panels ───────────────────────────────────────────────────────────────────

def _panel(s: dict):
    """A piece of a named shape's skin, as its own part: the button, hatch or badge that fits the
    opening the same profile makes, with a gap all round it."""
    from . import shapes
    thick = _b._length(s, "thickness")
    gap = _b._length(s, "gap") if s.get("gap") else 0.0
    whole = _shape(s.get("of"), 0.0, [])
    return shapes.piece_of_skin(whole, _shape(s.get("of"), thick, []), s.get("profile"), s.get("from"), gap)
