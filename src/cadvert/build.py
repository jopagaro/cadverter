"""Build: a solid from a recipe — how CADVERT makes new parts.

A recipe is plain JSON: a name and an ordered list of steps, each adding material to the
part, cutting it away, or finishing it (fillets, chamfers, shelling)::

    {
      "name": "Mounting plate",
      "steps": [
        {"op": "box", "size": [80, 50, 6]},
        {"op": "hole", "diameter": 5.5, "at": [[-32, -17, 6], [32, -17, 6], [-32, 17, 6], [32, 17, 6]]},
        {"op": "fillet", "radius": 4, "edges": {"parallel_to": "z"}}
      ]
    }

Models write recipes rather than code, so nothing a model writes is ever run: every step is
checked against a fixed vocabulary and carried out by the functions here. A step that can't
be built is reported by number with the reason, so a model can correct it and try again; a
step that builds but does nothing useful (a cut that misses, a boss floating in the air) is
built and reported as a warning.

Conventions — the same ones the recipe tool tells models:

* Millimetres (or inches with ``"units": "in"``), Z up, right-handed.
* Points are ``[x, y, z]``; directions are ``"+x"``, ``"-z"`` … or ``[dx, dy, dz]``.
* A sketch plane is ``"XY"``, ``"XZ"`` or ``"YZ"``; profile points are in that plane's two
  axes in that order (XZ → ``[x, z]``), ``offset`` is the coordinate along the remaining axis,
  and extrusion runs along that remaining axis (+Z, +Y, +X; a negative distance goes back).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

MAX_STEPS = 200
MAX_COPIES = 500          # instances one step may make (points × pattern)
MAX_LENGTH = 10_000.0     # mm; a part ten metres across is a typo, not a design
MIN_LENGTH = 1e-3
_EPS = 0.01               # how far a cutting tool starts above the surface it enters

_AXES = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}
# plane → (u axis, v axis, the third axis: offset and extrusion run along it)
_PLANES = {
    "XY": ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    "XZ": ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
    "YZ": ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
}

_SOLID_OPS = {"box", "cylinder", "cone", "sphere", "extrude", "revolve"}
_COMMON = {"op", "id", "note", "repeat"}
# Modules with steps of their own. Each has SOLIDS and EDITS ({op: its fields}), make(op, step)
# → a solid (which then takes "mode" and "pattern" like any other) and edit(op, step, body,
# warnings, label) → the changed body. ``shapes`` also has PROFILES and outline().
_MODULES = ("threads", "shapes")
_FIELDS = {
    "box":      _COMMON | {"mode", "size", "center", "corner", "pattern"},
    "cylinder": _COMMON | {"mode", "diameter", "radius", "height", "base", "axis", "pattern"},
    "cone":     _COMMON | {"mode", "diameter1", "radius1", "diameter2", "radius2", "height",
                           "base", "axis", "pattern"},
    "sphere":   _COMMON | {"mode", "diameter", "radius", "center", "pattern"},
    "extrude":  _COMMON | {"mode", "plane", "offset", "profile", "distance", "symmetric", "pattern"},
    "revolve":  _COMMON | {"mode", "plane", "offset", "profile", "axis", "axis_point", "angle",
                           "pattern"},
    "hole":     _COMMON | {"diameter", "radius", "at", "direction", "depth", "through",
                           "counterbore", "countersink", "pattern"},
    "fillet":   _COMMON | {"radius", "edges"},
    "chamfer":  _COMMON | {"distance", "edges"},
    "shell":    _COMMON | {"thickness", "open"},
    "mirror":   _COMMON | {"plane", "offset"},
}
_PROFILE_FIELDS = {
    "rect":            {"type", "size", "center", "corner_radius", "holes"},
    "circle":          {"type", "diameter", "radius", "center", "holes"},
    "slot":            {"type", "length", "width", "center", "angle", "holes"},
    "regular_polygon": {"type", "sides", "diameter", "across_flats", "center", "angle", "holes"},
    "polygon":         {"type", "points", "corner_radius", "holes"},
}
_EDGE_KEYS = {"parallel_to", "on_face", "type", "radius", "near", "within"}


class RecipeError(ValueError):
    """The recipe can't be built. ``step`` is the 1-based step it failed at, if any."""

    def __init__(self, message: str, step: int | None = None):
        super().__init__(message)
        self.step = step


def _module_for(kind: str, name: str):
    """The module whose *kind* table (SOLIDS, EDITS, PROFILES) has *name*, or None."""
    from importlib import import_module
    for m in _MODULES:
        module = import_module(f".{m}", __package__)
        if name in getattr(module, kind, {}):
            return module
    return None


def step_fields(op) -> set | None:
    """The fields a step may have, or None for an op that doesn't exist."""
    if not isinstance(op, str):
        return None
    if op in _FIELDS:
        return _FIELDS[op]
    if module := _module_for("SOLIDS", op):
        return _COMMON | {"mode", "pattern"} | module.SOLIDS[op]
    if module := _module_for("EDITS", op):
        return _COMMON | module.EDITS[op]
    return None


def step_names() -> list[str]:
    from importlib import import_module
    names = set(_FIELDS)
    for m in _MODULES:
        module = import_module(f".{m}", __package__)
        names |= set(module.SOLIDS) | set(module.EDITS)
    return sorted(names)


@dataclass
class BuildResult:
    shape: object                       # TopoDS_Shape, millimetres
    name: str
    warnings: list[str] = field(default_factory=list)
    volume: float = 0.0                 # mm³
    solids: int = 0


# ── Entry point ──────────────────────────────────────────────────────────────

def build_part(recipe: dict, names: dict | None = None) -> BuildResult:
    """Build the solid a recipe describes. Raises RecipeError naming the step that failed.

    *names* are parameters already worked out (an assembly's), which the recipe's own add to.
    """
    from .formula import FormulaError, instances, read_params
    if not isinstance(recipe, dict):
        raise RecipeError("The recipe must be a JSON object with a \"steps\" list")
    steps = recipe.get("steps")
    if not isinstance(steps, list) or not steps:
        raise RecipeError("The recipe needs a non-empty \"steps\" list")
    if len(steps) > MAX_STEPS:
        raise RecipeError(f"A recipe can have at most {MAX_STEPS} steps")
    units = str(recipe.get("units", "mm")).strip().lower()
    if units not in ("mm", "in"):
        raise RecipeError("\"units\" must be \"mm\" or \"in\"")
    name = str(recipe.get("name") or "Part").strip()[:80] or "Part"
    try:
        names = {**(names or {}), **read_params(recipe.get("params"), names)}
    except FormulaError as exc:
        raise RecipeError(str(exc)) from None

    body = None
    warnings: list[str] = []
    for i, step in enumerate(steps, start=1):
        label = _label(i, step)
        try:
            if not isinstance(step, dict):
                raise RecipeError("each step must be an object with an \"op\"")
            op = step.get("op")
            fields = step_fields(op)
            if fields is None:
                raise RecipeError(f"unknown op {op!r}; use one of {', '.join(step_names())}")
            unknown = set(step) - fields
            if unknown:
                raise RecipeError(f"unknown field(s) {', '.join(sorted(unknown))}; "
                                  f"{op} takes {', '.join(sorted(fields - _COMMON))}")
            for s in instances(step, names):
                body = _run_step(op, s, body, warnings, label)
        except FormulaError as exc:
            raise RecipeError(f"{label}: {exc}", step=i) from None
        except RecipeError as exc:
            raise RecipeError(f"{label}: {exc}", step=i) from None
        except Exception as exc:          # OpenCascade's own failures
            raise RecipeError(f"{label}: OpenCascade couldn't build this step ({_occ_message(exc)})",
                              step=i) from None

    if body is None:
        raise RecipeError("The recipe made no solid: start with box, cylinder, cone, sphere, "
                          "extrude or revolve")
    if units == "in":
        body = _scale(body, 25.4)
    if not _is_valid(body):
        body = _fix(body)
    solids = _count_solids(body)
    if solids > 1:
        warnings.append(f"The finished part is {solids} separate solids, not one piece.")
    return BuildResult(shape=body, name=name, warnings=warnings, volume=_volume(body), solids=solids)


def write_step(shape, path, name: str = "Part") -> None:
    """Write a built part as STEP, named *name* and marked as made by CADVERT."""
    from .export import step_bytes
    with open(path, "wb") as f:
        f.write(step_bytes(shape, name=name, originating_system="CADVERT"))


# ── Steps ────────────────────────────────────────────────────────────────────

def _run_step(op: str, s: dict, body, warnings: list[str], label: str):
    module = None if op in _FIELDS else _module_for("SOLIDS", op)
    if op in _SOLID_OPS or op == "hole" or module:
        if op == "hole":
            if body is None:
                raise RecipeError("there is no part yet to drill — add material first")
            groups = _hole_tools(s, body)          # one group of tools per hole
            mode = "cut"
        else:
            groups = [[module.make(op, s) if module else _primitive(op, s)]]
            mode = s.get("mode", "add")
            if mode not in ("add", "cut", "intersect"):
                raise RecipeError("\"mode\" must be \"add\", \"cut\" or \"intersect\"")
        groups = _apply_pattern(groups, s.get("pattern"))
        tools = [t for g in groups for t in g]
        if body is None:
            if mode != "add":
                raise RecipeError(f"the first step must add material, not {mode}")
            return tools[0] if len(tools) == 1 else _boolean("add", tools[0], tools[1:])
        before_v, before_n = _volume(body), _count_solids(body)
        if mode == "cut" and 1 < len(groups) <= 50:
            # A pattern that runs off the part still removes material overall; say which copies miss.
            missed = [k for k, g in enumerate(groups, start=1) if not _overlaps(body, g[0])]
            if missed and len(missed) < len(groups):
                warnings.append(f"{label}: {len(missed)} of {len(groups)} copies miss the part "
                                f"(copies {', '.join(map(str, missed))}, counting in the order they were "
                                f"listed or patterned).")
        result = _boolean(mode, body, tools)
        after_v = _volume(result)
        scale = max(before_v, 1.0)
        if mode == "add":
            if after_v - before_v < 1e-6 * scale:
                warnings.append(f"{label} added no material: it lies entirely inside the part.")
            n = _count_solids(result)
            if n > before_n:
                warnings.append(f"{label} doesn't touch the rest of the part, which is now "
                                f"{n} separate pieces.")
        elif mode == "cut":
            if after_v < 1e-6 * scale:
                raise RecipeError("this cut removes the whole part")
            if before_v - after_v < 1e-6 * scale:
                warnings.append(f"{label} removed no material: it misses the part. "
                                f"Check its position{' and direction' if op == 'hole' else ''}.")
        else:
            if after_v < 1e-6 * scale:
                raise RecipeError("the intersection is empty: the shapes don't overlap")
        return result

    if body is None:
        raise RecipeError(f"{op} needs a part to work on — add material first")
    if op == "fillet":
        return _fillet(body, _length(s, "radius"), s.get("edges", "all"))
    if op == "chamfer":
        return _chamfer(body, _length(s, "distance"), s.get("edges", "all"))
    if op == "shell":
        return _shell(body, _length(s, "thickness"), s.get("open", []))
    if op == "mirror":
        return _mirror(body, s)
    if module := _module_for("EDITS", op):
        return module.edit(op, s, body, warnings, label)
    raise RecipeError(f"unknown op {op!r}")


def _primitive(op: str, s: dict):
    from OCP.BRepPrimAPI import (BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCone,
                                 BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakeSphere)

    if op == "box":
        size = _vec(s.get("size"), 3, "size", positive=True)
        if "center" in s and "corner" in s:
            raise RecipeError("give \"center\" or \"corner\", not both")
        if "corner" in s:
            lo = _vec(s["corner"], 3, "corner")
        else:
            center = _vec(s["center"], 3, "center") if "center" in s else np.array([0, 0, size[2] / 2])
            lo = center - size / 2
        return BRepPrimAPI_MakeBox(_pnt(lo), *map(float, size)).Shape()

    if op == "cylinder":
        r = _radius(s)
        h = _length(s, "height")
        return BRepPrimAPI_MakeCylinder(_ax2(_point(s, "base"), _direction(s.get("axis", "+z"), "axis")),
                                        r, h).Shape()

    if op == "cone":
        r1 = _radius(s, suffix="1", allow_zero=True)
        r2 = _radius(s, suffix="2", allow_zero=True)
        if abs(r1 - r2) < MIN_LENGTH:
            raise RecipeError("the two radii are equal — use a cylinder")
        h = _length(s, "height")
        return BRepPrimAPI_MakeCone(_ax2(_point(s, "base"), _direction(s.get("axis", "+z"), "axis")),
                                    r1, r2, h).Shape()

    if op == "sphere":
        return BRepPrimAPI_MakeSphere(_pnt(_point(s, "center")), _radius(s)).Shape()

    if op == "extrude":
        from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
        plane, offset = _plane(s)
        distance = _number(s, "distance")
        if abs(distance) < MIN_LENGTH:
            raise RecipeError("\"distance\" can't be zero")
        _check_length(abs(distance), "distance")
        face = _profile_face(s.get("profile"), plane, offset)
        axis = np.array(_PLANES[plane][2])
        if s.get("symmetric"):
            face = _translate(face, -axis * abs(distance) / 2)
            distance = abs(distance)
        return BRepPrimAPI_MakePrism(face, _gvec(axis * distance)).Shape()

    if op == "revolve":
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeRevol
        from OCP.gp import gp_Ax1
        plane, offset = _plane(s)
        face = _profile_face(s.get("profile"), plane, offset)
        axis = _direction(s.get("axis"), "axis")
        normal = np.array(_PLANES[plane][2])
        point = _point(s, "axis_point")
        if abs(float(axis @ normal)) > 1e-6:
            raise RecipeError(f"the axis must lie in the {plane} plane")
        if abs(float(point @ normal) - offset) > 1e-6:
            raise RecipeError(f"axis_point must lie in the sketch plane ({'xyz'[int(np.argmax(normal))]}"
                              f" = {offset:g})")
        angle = _number(s, "angle", default=360.0)
        if not 0 < angle <= 360:
            raise RecipeError("\"angle\" must be more than 0 and at most 360 degrees")
        try:
            shape = BRepPrimAPI_MakeRevol(face, gp_Ax1(_pnt(point), _gdir(axis)), math.radians(angle)).Shape()
        except Exception:
            shape = None
        if shape is None or not _is_valid(shape) or _volume(shape) <= 0:
            raise RecipeError("couldn't revolve the profile — it probably crosses the axis; keep it on "
                              "one side of the axis")
        return shape

    raise RecipeError(f"unknown op {op!r}")


def _hole_tools(s: dict, body) -> list[list]:
    """Cylinders (and counterbore / countersink) to cut: one group per point in "at".

    Each tool starts on the point itself, so the hole's axis is placed exactly where the
    recipe says (a feature list reads its position from there).
    """
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCone, BRepPrimAPI_MakeCylinder

    r = _radius(s)
    direction = _direction(s.get("direction", "-z"), "direction")
    points = _points(s.get("at"), "at")
    through = s.get("through")
    depth = s.get("depth")
    if depth is not None and through:
        raise RecipeError("give \"depth\" or \"through\": true, not both")
    if depth is None:
        lo, hi = _bounds(body)
        reach = float(np.linalg.norm(hi - lo))
    else:
        depth = _length(s, "depth")

    cb = s.get("counterbore")
    cs = s.get("countersink")
    if cb is not None and cs is not None:
        raise RecipeError("a hole has a counterbore or a countersink, not both")
    if cb is not None:
        if not isinstance(cb, dict) or set(cb) - {"diameter", "depth"}:
            raise RecipeError("\"counterbore\" is {\"diameter\": …, \"depth\": …}")
        cb_r = _length(cb, "diameter") / 2
        cb_depth = _length(cb, "depth")
        if cb_r <= r:
            raise RecipeError("the counterbore must be wider than the hole")
    if cs is not None:
        if not isinstance(cs, dict) or set(cs) - {"diameter", "angle"}:
            raise RecipeError("\"countersink\" is {\"diameter\": …, \"angle\": 90}")
        cs_r = _length(cs, "diameter") / 2
        cs_angle = _number(cs, "angle", default=90.0)
        if cs_r <= r:
            raise RecipeError("the countersink must be wider than the hole")
        if not 30 <= cs_angle <= 150:
            raise RecipeError("countersink \"angle\" must be between 30 and 150 degrees")

    groups = []
    lo, hi = _bounds(body)
    for p in points:
        if depth is None:
            # Through: far enough to leave the part from any entry point inside its box.
            length = reach + float(np.linalg.norm(p - (lo + hi) / 2)) + 1.0
        else:
            length = depth
        group = [BRepPrimAPI_MakeCylinder(_ax2(p, direction), r, length).Shape()]
        if cb is not None:
            group.append(BRepPrimAPI_MakeCylinder(_ax2(p, direction), cb_r, cb_depth).Shape())
        if cs is not None:
            h = (cs_r - r) / math.tan(math.radians(cs_angle) / 2)
            group.append(BRepPrimAPI_MakeCone(_ax2(p, direction), cs_r, r, h).Shape())
        # A sliver above the surface, so a point a hair below it still opens the hole.
        top = cb_r if cb is not None else cs_r if cs is not None else r
        group.append(BRepPrimAPI_MakeCylinder(_ax2(p - direction * _EPS, direction), top, _EPS).Shape())
        groups.append(group)
    return groups


def _fillet(body, radius: float, selector):
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
    edges = _select_edges(body, selector)
    mk = BRepFilletAPI_MakeFillet(body)
    for e in edges:
        mk.Add(radius, e)
    try:
        mk.Build()
        ok = mk.IsDone()
        shape = mk.Shape() if ok else None
    except Exception:
        ok, shape = False, None
    if not ok or shape is None or not _is_valid(shape):
        raise RecipeError(f"couldn't round {len(edges)} edge(s) with radius {radius:g} mm — the radius "
                          "is probably larger than a face beside one of them; try a smaller radius or "
                          "fewer edges")
    return shape


def _chamfer(body, distance: float, selector):
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeChamfer
    edges = _select_edges(body, selector)
    mk = BRepFilletAPI_MakeChamfer(body)
    for e in edges:
        mk.Add(distance, e)
    try:
        mk.Build()
        ok = mk.IsDone()
        shape = mk.Shape() if ok else None
    except Exception:
        ok, shape = False, None
    if not ok or shape is None or not _is_valid(shape):
        raise RecipeError(f"couldn't chamfer {len(edges)} edge(s) by {distance:g} mm — the chamfer is "
                          "probably wider than a face beside one of them; try a smaller distance or "
                          "fewer edges")
    return shape


def _shell(body, thickness: float, open_faces):
    from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeThickSolid
    from OCP.TopTools import TopTools_ListOfShape

    faces = _select_faces(body, open_faces) if open_faces else []
    removed = TopTools_ListOfShape()
    for f in faces:
        removed.Append(f)
    mk = BRepOffsetAPI_MakeThickSolid()
    try:
        mk.MakeThickSolidByJoin(body, removed, -thickness, 1e-3)
        mk.Build()
        ok = mk.IsDone()
        shape = mk.Shape() if ok else None
    except Exception:
        ok, shape = False, None
    if not ok or shape is None or not _is_valid(shape) or _volume(shape) <= 0:
        raise RecipeError(f"couldn't hollow the part with {thickness:g} mm walls — the wall may be "
                          "thicker than a feature allows, or a fillet is smaller than the wall; shell "
                          "before adding small fillets")
    return _unify(shape)


def _mirror(body, s: dict):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Trsf
    plane, offset = _plane(s)
    normal = np.array(_PLANES[plane][2])
    t = gp_Trsf()
    t.SetMirror(_ax2(normal * offset, normal))
    copy = BRepBuilderAPI_Transform(body, t, True).Shape()
    return _boolean("add", body, [copy])


# ── Patterns ─────────────────────────────────────────────────────────────────

def _apply_pattern(groups: list[list], pattern) -> list[list]:
    """Each group of tools copied to every place the pattern names (the first copy is the
    original)."""
    if pattern is None:
        return groups
    if not isinstance(pattern, dict):
        raise RecipeError("\"pattern\" must be an object")
    kind = pattern.get("type")
    transforms = []
    from OCP.gp import gp_Ax1, gp_Trsf

    if kind == "linear":
        allowed = {"type", "direction", "count", "spacing", "direction2", "count2", "spacing2"}
        if set(pattern) - allowed:
            raise RecipeError(f"a linear pattern takes {', '.join(sorted(allowed - {'type'}))}")
        d1 = _direction(pattern.get("direction", "+x"), "pattern direction")
        n1 = _count(pattern, "count")
        s1 = _number(pattern, "spacing")
        n2, s2, d2 = 1, 0.0, np.zeros(3)
        if "count2" in pattern or "direction2" in pattern:
            d2 = _direction(pattern.get("direction2", "+y"), "pattern direction2")
            n2 = _count(pattern, "count2")
            s2 = _number(pattern, "spacing2")
        for a in range(n1):
            for b in range(n2):
                t = gp_Trsf()
                t.SetTranslation(_gvec(d1 * s1 * a + d2 * s2 * b))
                transforms.append(t)
    elif kind == "polar":
        allowed = {"type", "count", "axis", "center", "angle"}
        if set(pattern) - allowed:
            raise RecipeError(f"a polar pattern takes {', '.join(sorted(allowed - {'type'}))}")
        n = _count(pattern, "count")
        axis = _direction(pattern.get("axis", "+z"), "pattern axis")
        center = _vec(pattern["center"], 3, "pattern center") if "center" in pattern else np.zeros(3)
        total = _number(pattern, "angle", default=360.0)
        if not 0 < abs(total) <= 360:
            raise RecipeError("pattern \"angle\" must be between 0 and 360 degrees")
        step = total / n if abs(abs(total) - 360) < 1e-9 else (total / (n - 1) if n > 1 else 0)
        for k in range(n):
            t = gp_Trsf()
            t.SetRotation(gp_Ax1(_pnt(center), _gdir(axis)), math.radians(step * k))
            transforms.append(t)
    else:
        raise RecipeError("pattern \"type\" must be \"linear\" or \"polar\"")

    if len(transforms) * len(groups) > MAX_COPIES:
        raise RecipeError(f"this step would make {len(transforms) * len(groups)} copies; "
                          f"the limit is {MAX_COPIES}")
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Identity
    out = []
    for t in transforms:
        for group in groups:
            if t.Form() == gp_Identity:
                out.append(group)
            else:
                out.append([BRepBuilderAPI_Transform(tool, t, True).Shape() for tool in group])
    return out


# ── Profiles ─────────────────────────────────────────────────────────────────

def _profile_face(profile, plane: str, offset: float):
    """A planar face (possibly with holes in it) in the sketch plane."""
    if not isinstance(profile, dict):
        raise RecipeError("\"profile\" must be an object with a \"type\"")
    from . import shapes
    kind = profile.get("type")
    known = {**_PROFILE_FIELDS, **shapes.PROFILES}
    if not isinstance(kind, str) or kind not in known:
        raise RecipeError(f"profile type must be one of {', '.join(sorted(known))}")
    unknown = set(profile) - known[kind]
    if unknown:
        raise RecipeError(f"unknown profile field(s) {', '.join(sorted(unknown))}; a {kind} takes "
                          f"{', '.join(sorted(known[kind] - {'type'}))}")
    face = (shapes.outline if kind in shapes.PROFILES else _outline_face)(profile, kind, plane, offset)
    holes = profile.get("holes") or []
    if not isinstance(holes, list):
        raise RecipeError("profile \"holes\" must be a list of profiles")
    if holes:
        from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
        for h in holes:
            if isinstance(h, dict) and h.get("holes"):
                raise RecipeError("a hole in a profile can't have holes of its own")
            inner = _profile_face(h, plane, offset)
            cut = BRepAlgoAPI_Cut(face, inner)
            cut.Build()
            if not cut.IsDone():
                raise RecipeError("couldn't cut a hole out of the profile")
            face = cut.Shape()
    return face


def _outline_face(p: dict, kind: str, plane: str, offset: float):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
    from OCP.gp import gp_Circ

    u, v, n = (np.array(a) for a in _PLANES[plane])

    def to3d(uv):
        return n * offset + u * uv[0] + v * uv[1]

    center = _vec(p["center"], 2, "profile center") if "center" in p else np.zeros(2)

    if kind == "circle":
        r = _radius(p)
        edge = BRepBuilderAPI_MakeEdge(gp_Circ(_ax2(to3d(center), n), r)).Edge()
        return _face_from_edges([edge])

    if kind == "rect":
        w, h = _vec(p.get("size"), 2, "profile size", positive=True)
        pts = [center + d for d in ([-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2])]
        face = _polygon_face([to3d(q) for q in pts])
        r = _number(p, "corner_radius", default=0.0)
        if r < 0 or r >= min(w, h) / 2:
            raise RecipeError("corner_radius must be less than half the rectangle's shorter side")
        return _round_corners(face, r) if r > 0 else face

    if kind == "slot":
        length = _length(p, "length")
        width = _length(p, "width")
        if length <= width:
            raise RecipeError("a slot's length (end to end) must be more than its width")
        a = math.radians(_number(p, "angle", default=0.0))
        d = np.array([math.cos(a), math.sin(a)])
        side = np.array([-d[1], d[0]])
        r = width / 2
        c1, c2 = center - d * (length / 2 - r), center + d * (length / 2 - r)
        e = [
            _line(to3d(c1 + side * r), to3d(c2 + side * r)),
            _arc(to3d(c2 + side * r), to3d(c2 + d * r), to3d(c2 - side * r)),
            _line(to3d(c2 - side * r), to3d(c1 - side * r)),
            _arc(to3d(c1 - side * r), to3d(c1 - d * r), to3d(c1 + side * r)),
        ]
        return _face_from_edges(e)

    if kind == "regular_polygon":
        sides = _count(p, "sides")
        if sides < 3:
            raise RecipeError("a regular polygon needs at least 3 sides")
        if "across_flats" in p:
            R = _length(p, "across_flats") / 2 / math.cos(math.pi / sides)
        else:
            R = _length(p, "diameter") / 2
        a0 = math.radians(_number(p, "angle", default=0.0))
        pts = [center + R * np.array([math.cos(a0 + 2 * math.pi * k / sides),
                                      math.sin(a0 + 2 * math.pi * k / sides)]) for k in range(sides)]
        return _polygon_face([to3d(q) for q in pts])

    if kind == "polygon":
        raw = p.get("points")
        if not isinstance(raw, list) or len(raw) < 3:
            raise RecipeError("a polygon needs at least 3 points")
        edges = []
        first = prev = None
        for k, item in enumerate(raw):
            if isinstance(item, dict):
                if set(item) - {"to", "through"} or "to" not in item or "through" not in item:
                    raise RecipeError("an arc point is {\"to\": [u, v], \"through\": [u, v]}")
                if prev is None:
                    raise RecipeError("a polygon must start with a plain [u, v] point")
                to = _vec(item["to"], 2, f"points[{k}].to")
                through = _vec(item["through"], 2, f"points[{k}].through")
                edges.append(_arc(to3d(prev), to3d(through), to3d(to)))
                prev = to
            else:
                q = _vec(item, 2, f"points[{k}]")
                if prev is None:
                    first = q
                elif np.linalg.norm(q - prev) > MIN_LENGTH:
                    edges.append(_line(to3d(prev), to3d(q)))
                prev = q
        if np.linalg.norm(prev - first) > MIN_LENGTH:
            edges.append(_line(to3d(prev), to3d(first)))
        face = _face_from_edges(edges)
        r = _number(p, "corner_radius", default=0.0)
        if r < 0:
            raise RecipeError("corner_radius can't be negative")
        return _round_corners(face, r) if r > 0 else face

    raise RecipeError(f"unknown profile type {kind!r}")


def _line(a, b):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
    if np.linalg.norm(np.asarray(b) - np.asarray(a)) < MIN_LENGTH:
        raise RecipeError("two consecutive profile points are the same")
    return BRepBuilderAPI_MakeEdge(_pnt(a), _pnt(b)).Edge()


def _arc(a, mid, b):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
    from OCP.GC import GC_MakeArcOfCircle
    mk = GC_MakeArcOfCircle(_pnt(a), _pnt(mid), _pnt(b))
    if not mk.IsDone():
        raise RecipeError("an arc's three points lie on a straight line")
    return BRepBuilderAPI_MakeEdge(mk.Value()).Edge()


def _polygon_face(points):
    edges = [_line(points[k], points[(k + 1) % len(points)]) for k in range(len(points))]
    return _face_from_edges(edges)


def _face_from_edges(edges):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
    wire = BRepBuilderAPI_MakeWire()
    for e in edges:
        wire.Add(e)
    if not wire.IsDone():
        raise RecipeError("the profile outline doesn't join up into a closed loop")
    mk = BRepBuilderAPI_MakeFace(wire.Wire(), True)
    if not mk.IsDone():
        raise RecipeError("the profile isn't flat")
    face = mk.Face()
    if not _is_valid(face):
        raise RecipeError("the profile outline crosses itself")
    return face


def _round_corners(face, r: float):
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet2d
    from OCP.TopAbs import TopAbs_VERTEX
    from OCP.TopExp import TopExp
    from OCP.TopTools import TopTools_IndexedMapOfShape
    from OCP.TopoDS import TopoDS

    verts = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(face, TopAbs_VERTEX, verts)
    mk = BRepFilletAPI_MakeFillet2d(face)
    for k in range(1, verts.Extent() + 1):
        mk.AddFillet(TopoDS.Vertex_s(verts.FindKey(k)), r)
    mk.Build()
    if not mk.IsDone():
        raise RecipeError(f"couldn't round the profile's corners with radius {r:g} — try a smaller radius")
    return mk.Shape()


# ── Selecting edges and faces ────────────────────────────────────────────────

def _select_edges(body, selector) -> list:
    """Edges of *body* a selector picks: "all", one selector object, or a list of them (union)."""
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.TopExp import TopExp
    from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape, TopTools_IndexedMapOfShape
    from OCP.TopoDS import TopoDS

    emap = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(body, TopAbs_EDGE, emap)
    owners = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(body, TopAbs_EDGE, TopAbs_FACE, owners)

    # Only edges between two different faces can be rounded: not seams, not degenerate poles.
    candidates: list[int] = []
    for k in range(1, emap.Extent() + 1):
        e = TopoDS.Edge_s(emap.FindKey(k))
        if BRep_Tool.Degenerated_s(e):
            continue
        faces = owners.FindFromKey(e)
        distinct = []
        for f in faces:
            if not any(f.IsSame(g) for g in distinct):
                distinct.append(f)
        if len(distinct) >= 2:
            candidates.append(k)

    if selector in (None, "all"):
        chosen = candidates
    else:
        items = selector if isinstance(selector, list) else [selector]
        chosen_set: set[int] = set()
        for item in items:
            chosen_set |= set(_edges_matching(body, emap, candidates, item))
        chosen = sorted(chosen_set)
    if not chosen:
        raise RecipeError("the edge selection matched no edges")
    return [TopoDS.Edge_s(emap.FindKey(k)) for k in chosen]


def _edges_matching(body, emap, candidates: list[int], sel) -> list[int]:
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    if isinstance(sel, str):
        sel = {"on_face": sel}
    if not isinstance(sel, dict) or not sel:
        raise RecipeError("\"edges\" is \"all\", a selector object, or a list of selector objects")
    unknown = set(sel) - _EDGE_KEYS
    if unknown:
        raise RecipeError(f"unknown edge selector(s) {', '.join(sorted(unknown))}; use "
                          f"{', '.join(sorted(_EDGE_KEYS))}")
    keep = list(candidates)

    if "on_face" in sel:
        faces = _select_faces(body, sel["on_face"])
        on: set[int] = set()
        for f in faces:
            ex = TopExp_Explorer(f, TopAbs_EDGE)
            while ex.More():
                on.add(emap.FindIndex(ex.Current()))
                ex.Next()
        keep = [k for k in keep if k in on]

    info = {k: _edge_info(TopoDS.Edge_s(emap.FindKey(k))) for k in keep}

    if "type" in sel:
        t = sel["type"]
        if t not in ("line", "circle", "curve"):
            raise RecipeError("edge \"type\" must be \"line\", \"circle\" or \"curve\"")
        keep = [k for k in keep if info[k]["type"] == t]
    if "parallel_to" in sel:
        axis = _direction(sel["parallel_to"], "parallel_to")
        keep = [k for k in keep if info[k]["type"] == "line" and abs(float(info[k]["dir"] @ axis)) > 0.9999]
    if "radius" in sel:
        r = _number(sel, "radius")
        tol = max(1e-3, r * 1e-4)
        keep = [k for k in keep if info[k]["type"] == "circle" and abs(info[k]["radius"] - r) <= tol]
    if "within" in sel:
        w = sel["within"]
        if not isinstance(w, dict) or set(w) != {"min", "max"}:
            raise RecipeError("\"within\" is {\"min\": [x, y, z], \"max\": [x, y, z]}")
        lo, hi = _vec(w["min"], 3, "within.min") - 1e-3, _vec(w["max"], 3, "within.max") + 1e-3
        keep = [k for k in keep if np.all(info[k]["lo"] >= lo) and np.all(info[k]["hi"] <= hi)]
    if "near" in sel:
        pts = _points(sel["near"], "near")
        picked = set()
        for p in pts:
            if keep:
                picked.add(min(keep, key=lambda k: _distance_to_edge(info[k]["samples"], p)))
        keep = sorted(picked)
    return keep


def _edge_info(edge) -> dict:
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GeomAbs import GeomAbs_Circle, GeomAbs_Line

    c = BRepAdaptor_Curve(edge)
    t0, t1 = c.FirstParameter(), c.LastParameter()
    samples = np.array([_np(c.Value(t0 + (t1 - t0) * k / 16)) for k in range(17)])
    kind = c.GetType()
    out = {"samples": samples, "lo": samples.min(axis=0), "hi": samples.max(axis=0)}
    if kind == GeomAbs_Line:
        d = samples[-1] - samples[0]
        out.update(type="line", dir=d / (np.linalg.norm(d) or 1.0))
    elif kind == GeomAbs_Circle:
        out.update(type="circle", radius=c.Circle().Radius())
    else:
        out.update(type="curve")
    return out


def _distance_to_edge(samples: np.ndarray, p: np.ndarray) -> float:
    a, b = samples[:-1], samples[1:]
    ab = b - a
    t = np.clip(np.einsum("ij,ij->i", p - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-18), 0, 1)
    return float(np.min(np.linalg.norm(a + ab * t[:, None] - p, axis=1)))


def _select_faces(body, selector) -> list:
    """Faces a selector picks: "+z" (the outermost flat face(s) facing +Z), {"near": point},
    or a list of those."""
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp
    from OCP.TopTools import TopTools_IndexedMapOfShape
    from OCP.TopoDS import TopoDS

    fmap = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(body, TopAbs_FACE, fmap)
    faces = [TopoDS.Face_s(fmap.FindKey(k)) for k in range(1, fmap.Extent() + 1)]
    items = selector if isinstance(selector, list) else [selector]
    out: list = []
    for item in items:
        if isinstance(item, str) or (isinstance(item, dict) and set(item) == {"facing"}):
            d = _direction(item if isinstance(item, str) else item["facing"], "face direction")
            facing = [(f, float(c @ d)) for f in faces
                      for nrm, c in [_plane_of(f)] if nrm is not None and float(nrm @ d) > 0.9999]
            if not facing:
                raise RecipeError(f"no flat face faces {item if isinstance(item, str) else item['facing']}")
            top = max(h for _, h in facing)
            picked = [f for f, h in facing if h > top - 1e-4]
        elif isinstance(item, dict) and set(item) == {"near"}:
            from OCP.BRepExtrema import BRepExtrema_DistShapeShape
            from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
            p = _vec(item["near"], 3, "near")
            vertex = BRepBuilderAPI_MakeVertex(_pnt(p)).Vertex()
            picked = [min(faces, key=lambda f: BRepExtrema_DistShapeShape(vertex, f).Value())]
        else:
            raise RecipeError("a face is chosen by direction (\"+z\") or {\"near\": [x, y, z]}")
        for f in picked:
            if not any(f.IsSame(g) for g in out):
                out.append(f)
    return out


def _plane_of(face):
    """(outward unit normal, a point on it) for a flat face; (None, None) otherwise."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepGProp import BRepGProp
    from OCP.GeomAbs import GeomAbs_Plane
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_REVERSED

    s = BRepAdaptor_Surface(face)
    if s.GetType() != GeomAbs_Plane:
        return None, None
    nrm = _np(s.Plane().Axis().Direction())
    if face.Orientation() == TopAbs_REVERSED:
        nrm = -nrm
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, props)
    return nrm, _np(props.CentreOfMass())


# ── Shape helpers ────────────────────────────────────────────────────────────

def _boolean(mode: str, body, tools: list):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
    from OCP.TopTools import TopTools_ListOfShape

    if mode == "intersect" and len(tools) > 1:
        tools = [_boolean("add", tools[0], tools[1:])]
    op = {"add": BRepAlgoAPI_Fuse, "cut": BRepAlgoAPI_Cut, "intersect": BRepAlgoAPI_Common}[mode]()
    args, tl = TopTools_ListOfShape(), TopTools_ListOfShape()
    args.Append(body)
    for t in tools:
        tl.Append(t)
    op.SetArguments(args)
    op.SetTools(tl)
    op.Build()
    if not op.IsDone():
        raise RecipeError(f"the {'union' if mode == 'add' else mode} failed in OpenCascade")
    return _unify(op.Shape())


def _overlaps(body, tool) -> bool:
    """Whether *tool* shares any volume with *body*."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
    common = BRepAlgoAPI_Common(body, tool)
    if not common.IsDone():
        return True          # can't tell; don't cry wolf
    return _volume(common.Shape()) > 1e-6 * max(_volume(tool), 1e-9)


def _unify(shape):
    """Merge faces a boolean split but which lie on one surface, so a plate made of two
    boxes has one top face (which matters to fillets and to feature detection)."""
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
    u = ShapeUpgrade_UnifySameDomain(shape, True, True, False)
    u.Build()
    return u.Shape()


def _fix(shape):
    from OCP.ShapeFix import ShapeFix_Shape
    fix = ShapeFix_Shape(shape)
    fix.Perform()
    return fix.Shape()


def _is_valid(shape) -> bool:
    from OCP.BRepCheck import BRepCheck_Analyzer
    return BRepCheck_Analyzer(shape).IsValid()


def _volume(shape) -> float:
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    return abs(props.Mass())


def _count_solids(shape) -> int:
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    n, ex = 0, TopExp_Explorer(shape, TopAbs_SOLID)
    while ex.More():
        n += 1
        ex.Next()
    return n


def _bounds(shape):
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    box = Bnd_Box()
    BRepBndLib.Add_s(shape, box)
    xmin, ymin, zmin, xmax, ymax, zmax = box.Get()
    return np.array([xmin, ymin, zmin]), np.array([xmax, ymax, zmax])


def _translate(shape, offset):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Trsf
    t = gp_Trsf()
    t.SetTranslation(_gvec(offset))
    return BRepBuilderAPI_Transform(shape, t, True).Shape()


def _scale(shape, factor: float):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Pnt, gp_Trsf
    t = gp_Trsf()
    t.SetScale(gp_Pnt(0, 0, 0), factor)
    return BRepBuilderAPI_Transform(shape, t, True).Shape()


# ── Reading values ───────────────────────────────────────────────────────────

def _label(i: int, step) -> str:
    if isinstance(step, dict):
        tag = f" ({step.get('op')}" + (f" '{step['id']}'" if step.get("id") else "") + ")"
    else:
        tag = ""
    return f"Step {i}{tag}"


def _number(d: dict, key: str, default=None) -> float:
    v = d.get(key, default)
    if v is None:
        raise RecipeError(f"\"{key}\" is required")
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise RecipeError(f"\"{key}\" must be a number")
    return float(v)


def _check_length(v: float, what: str) -> None:
    if v > MAX_LENGTH:
        raise RecipeError(f"\"{what}\" is {v:g} — over the {MAX_LENGTH:g} mm limit")


def _length(d: dict, key: str) -> float:
    v = _number(d, key)
    if v < MIN_LENGTH:
        raise RecipeError(f"\"{key}\" must be more than zero")
    _check_length(v, key)
    return v


def _count(d: dict, key: str) -> int:
    v = d.get(key)
    if isinstance(v, bool) or not isinstance(v, int) or v < 1:
        raise RecipeError(f"\"{key}\" must be a whole number of at least 1")
    if v > MAX_COPIES:
        raise RecipeError(f"\"{key}\" can be at most {MAX_COPIES}")
    return v


def _radius(d: dict, suffix: str = "", allow_zero: bool = False) -> float:
    dk, rk = f"diameter{suffix}", f"radius{suffix}"
    if dk in d and rk in d:
        raise RecipeError(f"give \"{dk}\" or \"{rk}\", not both")
    if dk not in d and rk not in d:
        raise RecipeError(f"\"{dk}\" (or \"{rk}\") is required")
    r = _number(d, rk) if rk in d else _number(d, dk) / 2
    if allow_zero and r == 0:
        return 0.0
    if r < MIN_LENGTH / 2:
        raise RecipeError(f"\"{dk if dk in d else rk}\" must be more than zero")
    _check_length(r * 2, dk)
    return r


def _vec(v, n: int, what: str, positive: bool = False) -> np.ndarray:
    if (not isinstance(v, (list, tuple)) or len(v) != n
            or not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in v)):
        raise RecipeError(f"\"{what}\" must be {n} numbers, e.g. {[0] * n}")
    a = np.array(v, dtype=float)
    if positive and np.any(a < MIN_LENGTH):
        raise RecipeError(f"every value in \"{what}\" must be more than zero")
    if np.any(np.abs(a) > MAX_LENGTH):
        raise RecipeError(f"\"{what}\" is beyond the {MAX_LENGTH:g} mm limit")
    return a


def _point(d: dict, key: str) -> np.ndarray:
    return _vec(d[key], 3, key) if key in d else np.zeros(3)


def _points(v, what: str) -> list[np.ndarray]:
    if isinstance(v, (list, tuple)) and v and isinstance(v[0], (list, tuple)):
        if len(v) > MAX_COPIES:
            raise RecipeError(f"\"{what}\" can list at most {MAX_COPIES} points")
        return [_vec(p, 3, f"{what}[{k}]") for k, p in enumerate(v)]
    return [_vec(v, 3, what)]


def _direction(v, what: str) -> np.ndarray:
    if isinstance(v, str):
        s = v.strip().lower()
        sign = -1.0 if s.startswith("-") else 1.0
        s = s.lstrip("+-")
        if s in _AXES:
            return sign * np.array(_AXES[s])
        raise RecipeError(f"\"{what}\" must be +x, -x, +y, -y, +z, -z or [dx, dy, dz], not {v!r}")
    if v is None:
        raise RecipeError(f"\"{what}\" is required")
    a = _vec(v, 3, what)
    n = float(np.linalg.norm(a))
    if n < 1e-12:
        raise RecipeError(f"\"{what}\" can't be [0, 0, 0]")
    return a / n


def _plane(d: dict) -> tuple[str, float]:
    plane = str(d.get("plane", "XY")).upper()
    if plane == "ZX":
        plane = "XZ"
    if plane == "ZY":
        plane = "YZ"
    if plane == "YX":
        plane = "XY"
    if plane not in _PLANES:
        raise RecipeError("\"plane\" must be \"XY\", \"XZ\" or \"YZ\"")
    return plane, _number(d, "offset", default=0.0)


# ── OpenCascade value types ──────────────────────────────────────────────────

def _pnt(p):
    from OCP.gp import gp_Pnt
    return gp_Pnt(float(p[0]), float(p[1]), float(p[2]))


def _gvec(v):
    from OCP.gp import gp_Vec
    return gp_Vec(float(v[0]), float(v[1]), float(v[2]))


def _gdir(v):
    from OCP.gp import gp_Dir
    return gp_Dir(float(v[0]), float(v[1]), float(v[2]))


def _ax2(p, d):
    from OCP.gp import gp_Ax2
    return gp_Ax2(_pnt(p), _gdir(d))


def _np(p) -> np.ndarray:
    return np.array([p.X(), p.Y(), p.Z()], dtype=float)


def _occ_message(exc: Exception) -> str:
    text = str(exc).strip() or type(exc).__name__
    return text.splitlines()[0][:200]
