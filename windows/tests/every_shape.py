"""Every kind of shape and drawing once, so that a library left out of an engine is noticed.

    python windows/tests/every_shape.py        (engine_smoke.py runs it in the engine)
"""

import sys
import time

from cadvert.build import build_part
from cadvert.draw import build_drawing

PLATE = {"op": "box", "size": [80, 40, 20]}
PARTS = {
    "a computer mouse": [
        {"op": "freeform", "axis": "x", "top": [[0, 10], [40, 30], [100, 12]], "bottom": 0, "width": [[0, 40], [50, 60], [100, 40]],
         "shape": 2.5, "flat": "bottom", "start": "round", "end": {"round": 12}, "wall": 2, "open": ["bottom"]},
        {"op": "emboss", "from": "-y", "profile": {"type": "circle", "diameter": 6, "center": [50, 10]}, "depth": 0.5}],
    "a duct": [{"op": "loft", "wall": 1.5, "open": ["start", "end"], "sections": [
        {"profile": {"type": "rect", "size": [40, 40], "corner_radius": 4}, "plane": "XY", "offset": 0},
        {"profile": {"type": "circle", "diameter": 20}, "plane": "XY", "offset": 50}]}],
    "a bent pipe": [{"op": "sweep", "profile": {"type": "circle", "diameter": 12}, "path": [[0, 0, 0], [0, 0, 60], [50, 0, 60]],
                     "bend": 15, "wall": 1.5}],
    "a tapped plate": [PLATE, {"op": "hole", "thread": "M6", "at": [0, 0, 20]}, {"op": "fillet", "radius": 3, "edges": {"parallel_to": "z"}}],
    "a threaded rod": [{"op": "threaded_rod", "size": "M8", "length": 20}],
    "a gear": [{"op": "gear", "module": 2, "teeth": 20, "width": 10, "bore": 8, "keyway": True}],
    "a spring": [{"op": "spring", "wire": 1.5, "diameter": 15, "turns": 5, "length": 30}],
    "letters": [PLATE, {"op": "text", "text": "Ø8 M5", "size": 8, "depth": 1, "at": [0, 0, 20]}],
    "a crowned top": [PLATE, {"op": "surface", "mode": "intersect", "size": [80, 40], "base": -5,
                              "heights": [[15, 17, 15], [17, 20, 17], [15, 17, 15]]}],
}
DRAWING = {"name": "Every mark", "steps": [
    {"op": "rect", "id": "plate", "corner": [0, 0], "size": [80, 40], "hatch": "ANSI31"},
    {"op": "hardware", "standard": "socket_head_screw", "size": "M6", "length": 20, "at": [100, 30]},
    {"op": "thread", "size": "M8", "at": [20, 20], "depth": 12, "callout": True},
    {"op": "dimension", "from": [0, 0], "to": [80, 0], "side": "bottom", "tolerance": [0.1, 0]},
    {"op": "surface_finish", "at": [40, 40], "value": 1.6}, {"op": "datum", "at": [60, 0], "label": "A"},
    {"op": "geometric_tolerance", "at": [80, 20], "property": "flatness", "value": 0.1},
    {"op": "weld", "at": [0, 0], "size": 4}, {"op": "centre_hole", "at": [80, 10], "size": "A2.5/5.3"},
    {"op": "view", "title": "DETAIL X", "scale": "5:1", "detail_of": {"center": [80, 40], "diameter": 10}},
    {"op": "view", "title": "DETAIL A", "scale": "2:1", "steps": [{"op": "circle", "center": [0, 0], "diameter": 10}]},
    {"op": "sheet", "size": "A3", "title": "Every mark"}]}


def main() -> None:
    began = time.time()
    for name, steps in PARTS.items():
        try:
            made = build_part({"name": name, "steps": steps})
        except Exception as exc:
            sys.exit(f"{name} can't be made: {exc}")
        if not made.volume > 100:
            sys.exit(f"{name} came out empty: {made.volume} mm³")
    build_drawing(DRAWING)
    print(f"EVERY SHAPE {len(PARTS)} in {time.time() - began:.1f} s")


if __name__ == "__main__":
    main()
