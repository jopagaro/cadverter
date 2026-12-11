"""Bought parts and threads in a drawing: at their true size, from every side, in any units."""
import math

import pytest

pytest.importorskip("ezdxf")

from cadvert.build import RecipeError  # noqa: E402
from cadvert.draw import _extents, build_drawing, drawing_preview  # noqa: E402
from cadvert.hardware import STANDARD  # noqa: E402
from cadvert.parts2d import _DRAW, VIEWS  # noqa: E402

SIZES = {"dowel_pin": 6, "circlip": 12, "ball_bearing": "608", "heat_set_insert": "M4"}


def part(view="side", **step):
    d = build_drawing({"text_height": 2, "units": step.pop("units", "mm"), "steps": [{"op": "hardware", "view": view, "at": [0, 0], **step}]})
    assert d.doc.audit().errors == [] and d.warnings == []
    return d.doc.modelspace()


def box(made):
    return [round(v, 3) for v in _extents([e for e in made if e.dxf.layer == "OUTLINE"])]


@pytest.mark.parametrize("view", VIEWS)
@pytest.mark.parametrize("kind", sorted(_DRAW))
def test_every_part_from_every_side(kind, view):
    step = {"standard": kind, "size": SIZES.get(kind, "M8"), **({"length": 30} if "length" in STANDARD[kind] and view != "end" else {})}
    made = part(view, **step)
    x0, y0, x1, y1 = box(made)
    assert x1 - x0 > 5 and (view != "side" or x0 == -x1)
    assert len(made.query("LINE[layer=='CENTER']")) == (2 if view == "end" else 1)
    if "length" in step:
        assert y0 == -30                                              # it goes down into the hole
    assert len(part(view, **step, center_mark=False).query("LINE[layer=='CENTER']")) == 0


def test_true_sizes():
    assert box(part(standard="socket_head_screw", size="M6", length=20)) == [-5, -20, 5, 6]
    assert box(part(standard="hex_bolt", size="M8", length=40))[2] == pytest.approx(13 / math.sqrt(3), abs=1e-3)
    assert box(part(standard="washer", size="M8")) == [-8, 0, 8, 1.6]
    assert box(part("section", standard="ball_bearing", size="6201-2RS")) == [-16, -5, 16, 5]
    assert box(part("end", standard="ball_bearing", size="608")) == [-11, -11, 11, 11]
    # An inch screw in an inch drawing, and a metric one there.
    assert box(part(standard="socket_head_screw", size="1/4-20", length=1, units="in")) == pytest.approx([-0.1875, -1, 0.1875, 0.25], abs=6e-4)
    assert box(part(standard="washer", size="M8", units="in"))[2] == round(8 / 25.4, 3)


def test_a_part_can_lie_on_its_side():
    assert box(part(standard="socket_head_screw", size="M6", length=20, angle=0)) == [-6, -5, 20, 5]


def test_a_row_of_screws_is_one_step():
    made = part("end", standard="socket_head_screw", size="M6", pattern={"type": "linear", "direction": [1, 0], "count": 4, "spacing": 30})
    assert len(made.query("CIRCLE")) == 4


def test_a_cut_bearing_is_hatched_between_its_balls():
    made = part("section", standard="ball_bearing", size="608")
    assert len(made.query("HATCH")) == 4 and len(made.query("CIRCLE")) == 2


def test_parts_that_are_not_in_the_tables():
    for wrong, said in (({"standard": "wood_screw", "size": "M6"}, "socket_head_screw"), ({"standard": "hex_nut", "size": "M7x1"}, "M8"),
                        ({"standard": "hex_nut"}, "size"), ({"standard": "hex_bolt", "size": "M8"}, "length"),
                        ({"standard": "washer", "size": "M8", "length": 5}, "no \"length\""), ({"standard": "ball_bearing", "size": "999"}, "608"),
                        ({"standard": "countersunk_screw", "size": "M10", "length": 4}, "over its head"), ({"standard": "washer", "size": "M8", "view": "top"}, "view"),
                        ({"standard": "stepper_motor", "size": "NEMA17"}, "standard")):
        with pytest.raises(RecipeError, match=said):
            part(**{"view": "side", **wrong})


# ── threads ───────────────────────────────────────────────────────────────────


def thread(**step):
    d = build_drawing({"text_height": 2, "steps": [{"op": "thread", "size": "M8", "at": [0, 0], **step}]})
    return d, d.doc.modelspace()


def test_a_tapped_hole_from_the_end():
    _, made = thread()
    hole, arc = made.query("CIRCLE").first, made.query("ARC").first
    assert hole.dxf.radius == pytest.approx(6.75 / 2) and arc.dxf.radius == 4
    assert (arc.dxf.end_angle - arc.dxf.start_angle) % 360 == pytest.approx(270) and arc.dxf.lineweight < 25
    _, made = thread(external=True)
    assert made.query("CIRCLE").first.dxf.radius == 4 and made.query("ARC").first.dxf.radius < 3.5


def test_a_tapped_hole_cut_open():
    _, made = thread(view="section", depth=12, drill_depth=16)
    thin = [e for e in made.query("LINE") if e.dxf.hasattr("lineweight") and e.dxf.lineweight == 18]
    assert sorted((round(e.dxf.start.x, 3), round(e.dxf.end.y, 3)) for e in thin) == [(-4, -12), (4, -12)]
    assert box(made)[1] == pytest.approx(-16 - 6.75 / 2 / math.tan(math.radians(59)), abs=0.01)              # the drill's point
    _, through = thread(view="section", depth=12, through=True)
    assert box(through)[1] == -12
    _, hidden = thread(view="side", depth=12)
    assert len(hidden.query("LINE[layer=='HIDDEN']")) >= 4


def test_what_a_thread_says():
    def says(**step):
        return [t[0] for t in drawing_preview(thread(callout=True, **step)[0].doc)["texts"]]

    assert says(depth=12) == ["M8 DEPTH 12"] and says(through=True) == ["M8 THRU"]
    assert says(pattern={"type": "polar", "center": [20, 0], "count": 6}) == ["6x M8"]
    for wrong, said in (({"view": "section"}, "depth"), ({"view": "section", "depth": 12, "callout": True}, "leader"),
                        ({"depth": 12, "drill_depth": 8}, "drill_depth"), ({"size": "M8.3"}, "pitch")):
        with pytest.raises(RecipeError, match=said):
            thread(**wrong)


@pytest.mark.parametrize("standard, size", [("washer", "M8"), ("hex_nut", "M8"), ("circlip", 12)])
@pytest.mark.parametrize("angle, side, k", [(-90, "above", 1), (90, "under", 1), (0, "to the left", 0), (180, "to the right", 0)])
def test_what_lies_on_a_surface_is_on_the_side_of_the_screw_head(standard, size, angle, side, k):
    """"angle" is the way a screw through it points: -90 is down, so the washer is on top."""
    b = box(part(standard=standard, size=size, angle=angle))
    assert (b[k], b[k + 2])[side in ("under", "to the left")] == pytest.approx(0, abs=0.2)      # the arcs of a nut are measured roundly
    head = box(part(standard="hex_bolt", size="M8", length=30, angle=angle))
    at = (b[k] + b[k + 2]) / 2
    ends = (head[k], head[k + 2])
    assert (at > 0) == (max(ends, key=lambda v: -abs(v)) > 0)          # the short way out from "at" is the head
