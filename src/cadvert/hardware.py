"""Standard hardware: thread sizes, fasteners and bearings, at their published sizes.

``thread_size`` reads a thread designation (``M8``, ``M10x1``, ``1/4-20``, ``#8-32``).
``standard_part`` builds a catalogue part for an assembly, so a design can use a real
M6 cap screw or a 608 bearing instead of having the model guess its dimensions.

Sizes are millimetres: ISO 4762 (socket head cap screws), ISO 4017 (hex bolts), ISO 4032
(hex nuts), ISO 7089 (plain washers), ISO 15 boundary dimensions (ball bearings).
"""

from __future__ import annotations

import math
import re

from .build import RecipeError, _number

# nominal diameter → coarse pitch (ISO 261)
_COARSE = {1.6: 0.35, 2: 0.4, 2.5: 0.45, 3: 0.5, 4: 0.7, 5: 0.8, 6: 1.0, 8: 1.25, 10: 1.5, 12: 1.75,
           14: 2.0, 16: 2.0, 18: 2.5, 20: 2.5, 22: 2.5, 24: 3.0, 27: 3.0, 30: 3.5, 36: 4.0, 42: 4.5,
           48: 5.0, 56: 5.5, 64: 6.0}
_NUMBERED = {0: 0.060, 1: 0.073, 2: 0.086, 3: 0.099, 4: 0.112, 5: 0.125, 6: 0.138, 8: 0.164,
             10: 0.190, 12: 0.216}                       # inches

# size → (head diameter, head height, socket across flats, socket depth)
_CAP_SCREW = {2: (3.8, 2, 1.5, 1), 2.5: (4.5, 2.5, 2, 1.1), 3: (5.5, 3, 2.5, 1.3), 4: (7, 4, 3, 2),
              5: (8.5, 5, 4, 2.5), 6: (10, 6, 5, 3), 8: (13, 8, 6, 4), 10: (16, 10, 8, 5),
              12: (18, 12, 10, 6), 16: (24, 16, 14, 8), 20: (30, 20, 17, 10)}
# size → (across flats, bolt head height, nut height)
_HEX = {3: (5.5, 2.0, 2.4), 4: (7, 2.8, 3.2), 5: (8, 3.5, 4.7), 6: (10, 4.0, 5.2), 8: (13, 5.3, 6.8),
        10: (16, 6.4, 8.4), 12: (18, 7.5, 10.8), 16: (24, 10.0, 14.8), 20: (30, 12.5, 18.0)}
# size → (hole, outside diameter, thickness)
_WASHER = {2: (2.2, 5, 0.3), 2.5: (2.7, 6, 0.5), 3: (3.2, 7, 0.5), 4: (4.3, 9, 0.8), 5: (5.3, 10, 1.0),
           6: (6.4, 12, 1.6), 8: (8.4, 16, 1.6), 10: (10.5, 20, 2.0), 12: (13, 24, 2.5),
           16: (17, 30, 3.0), 20: (21, 37, 3.0)}
# designation → (bore, outside diameter, width)
_BEARING = {"623": (3, 10, 4), "624": (4, 13, 5), "625": (5, 16, 5), "626": (6, 19, 6),
            "688": (8, 16, 5), "608": (8, 22, 7), "6800": (10, 19, 5), "6900": (10, 22, 6),
            "6000": (10, 26, 8), "6001": (12, 28, 8), "6002": (15, 32, 9), "6003": (17, 35, 10),
            "6004": (20, 42, 12), "6005": (25, 47, 12), "6006": (30, 55, 13), "6200": (10, 30, 9),
            "6201": (12, 32, 10), "6202": (15, 35, 11), "6203": (17, 40, 12), "6204": (20, 47, 14),
            "6205": (25, 52, 15), "6206": (30, 62, 16)}

STANDARD = {
    "socket_head_screw": {"size", "length", "threads"},
    "hex_bolt":          {"size", "length", "threads"},
    "hex_nut":           {"size", "threads"},
    "washer":            {"size"},
    "ball_bearing":      {"size"},
}
_LABEL = {"socket_head_screw": "Socket head screw", "hex_bolt": "Hex bolt", "hex_nut": "Hex nut",
          "washer": "Washer", "ball_bearing": "Ball bearing"}


def thread_size(text) -> tuple[float, float]:
    """(major diameter, pitch) in millimetres for a thread designation."""
    s = str(text).strip().lower().replace("×", "x").replace(" ", "")
    m = re.fullmatch(r"m(\d+(?:\.\d+)?)(?:x(\d+(?:\.\d+)?))?", s)
    if m:
        d = float(m[1])
        if m[2]:
            return d, float(m[2])
        if d not in _COARSE:
            raise RecipeError(f"{text!r} has no standard coarse pitch; write it as \"M{d:g}x<pitch>\"")
        return d, _COARSE[d]
    m = re.fullmatch(r"(?:#(\d+)|(?:(\d+)-)?(\d+)/(\d+)|(\d+(?:\.\d+)?))-(\d+(?:\.\d+)?)(?:unc|unf|unef)?", s)
    if m:
        if m[1] is not None:
            if int(m[1]) not in _NUMBERED:
                raise RecipeError(f"unknown screw size {text!r}")
            d = _NUMBERED[int(m[1])]
        elif m[3] is not None:
            if int(m[4]) == 0:
                raise RecipeError(f"unknown thread size {text!r}")
            d = int(m[2] or 0) + int(m[3]) / int(m[4])
        else:
            d = float(m[5])
        if d > 0 and float(m[6]) > 0:
            return d * 25.4, 25.4 / float(m[6])
    raise RecipeError(f"unknown thread size {text!r}; write it like \"M8\", \"M10x1\", \"1/4-20\" or \"#8-32\"")


def standard_name(spec: dict) -> str:
    kind = spec.get("standard")
    size = str(spec.get("size", "")).strip().upper().replace("X", "x")
    if "length" in spec:
        size += f"x{float(spec['length']):g}" if isinstance(spec["length"], (int, float)) else ""
    return f"{_LABEL.get(kind, 'Part')} {size}".strip()


def standard_part(spec: dict):
    """A catalogue part as a solid, in millimetres.

    Screws and bolts have the underside of the head on Z = 0 and the shank running down -Z;
    a nut or washer sits on Z = 0; a bearing is centred on the origin with its axis on Z.
    """
    kind = spec.get("standard")
    if kind not in STANDARD:
        raise RecipeError(f"\"standard\" must be one of {', '.join(sorted(STANDARD))}")
    unknown = set(spec) - STANDARD[kind] - {"standard", "color", "note"}
    if unknown:
        raise RecipeError(f"unknown field(s) {', '.join(sorted(unknown))}; {kind} takes "
                          f"{', '.join(sorted(STANDARD[kind]))}")
    if kind == "ball_bearing":
        return _bearing(str(spec.get("size", "")).strip())
    d, pitch = thread_size(spec.get("size"))
    if kind == "washer":
        hole, outside, t = _lookup(_WASHER, d, kind)
        return _cut(_cylinder(outside / 2, 0, t), _cylinder(hole / 2, -1, t + 2))
    threads = bool(spec.get("threads", False))
    if kind == "hex_nut":
        return _nut(d, pitch, threads)

    length = _number(spec, "length")
    if not 0 < length <= 500:
        raise RecipeError("\"length\" must be between 0 and 500 mm")
    if kind == "socket_head_screw":
        dk, k, s, t = _lookup(_CAP_SCREW, d, kind)
        head = _chamfer_top(_cylinder(dk / 2, 0, k), k, d * 0.06)
        head = _cut(head, _prism(6, s, k - t, t + 1))
    else:
        s, k, _ = _lookup(_HEX, d, kind)
        head = _common(_prism(6, s, 0, k), _barrel(s, 0, k, top_only=True))
    if threads:
        from .shapes import threaded_rod
        shank = threaded_rod(d, pitch, length, origin=(0, 0, 0), axis=(0, 0, -1), chamfer_start=False)
    else:
        shank = _chamfered_shank(d / 2, length, min(pitch, length / 3) * 0.6)
    return _fuse(head, shank)


# ── pieces ───────────────────────────────────────────────────────────────────

def _lookup(table: dict, d: float, kind: str):
    for size, row in table.items():
        if abs(size - d) < 1e-6:
            return row
    raise RecipeError(f"no standard {kind.replace('_', ' ')} in that size; there is "
                      + ", ".join(f"M{s:g}" for s in sorted(table)))


def _nut(d: float, pitch: float, threads: bool):
    s, _, m = _lookup(_HEX, d, "hex_nut")
    body = _common(_prism(6, s, 0, m), _barrel(s, 0, m))
    if threads:
        from .shapes import threaded_rod
        tool = threaded_rod(d, pitch, m + 0.2, origin=(0, 0, -0.1), axis=(0, 0, 1), internal=True)
    else:
        tool = _cylinder(d / 2, -1, m + 2)
    return _cut(body, tool)


def _bearing(size: str):
    """Two rings and a set of balls in their grooves: the boundary dimensions are the
    standard's, the insides are representative."""
    key = re.sub(r"[-\s]?(2rs|zz|2z|rs|z)$", "", size.lower())
    if key not in _BEARING:
        raise RecipeError(f"unknown bearing {size!r}; there is {', '.join(_BEARING)}")
    bore, outside, width = _BEARING[key]
    gap = (outside - bore) / 2
    ball = min(gap * 0.58, width * 0.8)
    pitch_r = (bore + outside) / 4
    ring = gap * 0.29
    inner = _cut(_cylinder(bore / 2 + ring, -width / 2, width), _cylinder(bore / 2, -width, 2 * width))
    outer = _cut(_cylinder(outside / 2, -width / 2, width), _cylinder(outside / 2 - ring, -width, 2 * width))
    groove = _torus(pitch_r, ball / 2 * 1.03)
    count = max(6, int(math.pi * 2 * pitch_r / (ball * 1.35)))
    balls = []
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeSphere
    from OCP.gp import gp_Pnt
    for k in range(count):
        a = 2 * math.pi * k / count
        balls.append(BRepPrimAPI_MakeSphere(gp_Pnt(pitch_r * math.cos(a), pitch_r * math.sin(a), 0), ball / 2).Shape())
    return _compound([_cut(inner, groove), _cut(outer, groove)] + balls)


def _ax(z: float, down: bool = False):
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    return gp_Ax2(gp_Pnt(0, 0, z), gp_Dir(0, 0, -1 if down else 1))


def _cylinder(r: float, z: float, h: float):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    return BRepPrimAPI_MakeCylinder(_ax(z), r, h).Shape()


def _torus(R: float, r: float):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeTorus
    return BRepPrimAPI_MakeTorus(_ax(0), R, r).Shape()


def _prism(sides: int, across_flats: float, z: float, h: float):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.gp import gp_Pnt, gp_Vec
    R = across_flats / 2 / math.cos(math.pi / sides)
    poly = BRepBuilderAPI_MakePolygon()
    for k in range(sides):
        a = 2 * math.pi * k / sides + math.pi / sides
        poly.Add(gp_Pnt(R * math.cos(a), R * math.sin(a), z))
    poly.Close()
    return BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(poly.Wire()).Face(), gp_Vec(0, 0, h)).Shape()


def _turned(points):
    """A solid turned about Z from (radius, z) points."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeRevol
    from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt
    poly = BRepBuilderAPI_MakePolygon()
    for r, z in points:
        poly.Add(gp_Pnt(r, 0, z))
    poly.Close()
    return BRepPrimAPI_MakeRevol(BRepBuilderAPI_MakeFace(poly.Wire()).Face(),
                                 gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1))).Shape()


def _barrel(s: float, z: float, h: float, top_only: bool = False):
    """What rounds off a hex's corners: a cylinder across them, chamfered at 30°."""
    R = s / 2 / math.cos(math.pi / 6) + 0.01
    r = s / 2 * 0.95
    c = min((R - r) * math.tan(math.radians(30)), h * 0.45)
    low = [(0, z), (R, z)] if top_only else [(0, z), (r, z), (R, z + c)]
    return _turned(low + [(R, z + h - c), (r, z + h), (0, z + h)])


def _chamfered_shank(r: float, length: float, c: float):
    return _turned([(0, 0), (r, 0), (r, -length + c), (r - c, -length), (0, -length)])


def _chamfer_top(cyl, top: float, c: float):
    from .build import _chamfer
    return _chamfer(cyl, c, {"on_face": "+z"})


def _cut(a, b):
    from .build import _boolean
    return _boolean("cut", a, [b])


def _common(a, b):
    from .build import _boolean
    return _boolean("intersect", a, [b])


def _fuse(a, b):
    from .build import _boolean
    return _boolean("add", a, [b])


def _compound(shapes):
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Compound
    builder, out = BRep_Builder(), TopoDS_Compound()
    builder.MakeCompound(out)
    for s in shapes:
        builder.Add(out, s)
    return out
