"""The marks of a workshop drawing: surface finish, datums, geometric tolerances, welds and break
lines, each where it can be read and pointing at what it is about."""
import math

import pytest

pytest.importorskip("ezdxf")

from cadvert.build import RecipeError  # noqa: E402
from cadvert.draw import _extents, _text_box, build_drawing  # noqa: E402
from cadvert.symbols import PROPERTIES  # noqa: E402

PLATE = [{"op": "rect", "corner": [0, 0], "size": [120, 60]}, {"op": "circle", "center": [30, 30], "diameter": 16}]


def draw(*steps, **recipe):
    d = build_drawing({"text_height": 3, **recipe, "steps": [*PLATE, *steps]})
    assert d.doc.audit().errors == []
    return d


def added(*steps):
    """What steps add to a plate."""
    return list(draw(*steps).doc.modelspace())[2:]


def words(made):
    return [e.dxf.text for e in made if e.dxftype() == "TEXT"]


def test_a_finish_stands_on_its_surface_outside_the_part():
    top = added({"op": "surface_finish", "at": [60, 60], "value": 1.6})
    box = _extents(top)
    assert words(top) == ["Ra 1.6"] and box[1] == pytest.approx(60, abs=0.01) and box[1] < 61
    left = added({"op": "surface_finish", "at": [0, 30], "value": "Rz 10"})
    assert _extents(left)[2] == pytest.approx(0, abs=0.01)
    text = next(e for e in left if e.dxftype() == "TEXT")
    assert text.dxf.rotation == 90                                    # read from the right
    under = added({"op": "surface_finish", "at": [60, 0], "value": 3.2})
    assert any(e.dxftype() == "SOLID" for e in under)                 # on a leader: it can't hang upside down


def test_whether_a_surface_is_cut_shows_in_its_sign():
    kinds = {m: [e.dxftype() for e in added({"op": "surface_finish", "at": [60, 60], "value": 1.6, "machining": m})] for m in ("required", "any", "none")}
    assert "LINE" in kinds["required"] and "CIRCLE" in kinds["none"] and not {"LINE", "CIRCLE"} & set(kinds["any"])


def test_a_datum_stands_outside_the_part():
    made = added({"op": "datum", "at": [60, 0], "label": "A"})
    assert words(made) == ["A"] and _extents(made)[3] <= 0.01
    inside = added({"op": "datum", "at": [38, 30], "label": "B"})      # of a hole: into the hole or away from it, not across it
    assert words(inside) == ["B"]
    with pytest.raises(RecipeError, match="capital"):
        draw({"op": "datum", "at": [0, 0], "label": "first"})


def test_a_geometric_tolerance_has_its_boxes():
    made = added({"op": "geometric_tolerance", "at": [38, 30], "property": "position", "value": 0.1, "diameter": True, "modifier": "M",
                  "datums": ["A", "B"]})
    assert words(made) == ["Ø0.1", "M", "A", "B"]
    frame = max((e for e in made if e.dxftype() == "LWPOLYLINE" and e.closed), key=lambda e: _extents([e])[2] - _extents([e])[0])
    x0, y0, x1, y1 = _extents([frame])
    for e in made:
        if e.dxftype() == "TEXT":
            box = _text_box(e)
            assert x0 < box[0] and box[2] < x1 and y0 < box[1] and box[3] < y1


@pytest.mark.parametrize("name", PROPERTIES)
def test_every_property_has_a_sign_that_fits_its_box(name):
    xs, ys = [], []
    for kind, *v in PROPERTIES[name]:
        if kind in "ca":
            xs += [v[0] - v[2], v[0] + v[2]]
            ys += [v[1] - v[2], v[1] + v[2]]
        else:
            xs += v[::2]
            ys += v[1::2]
    assert max(map(abs, xs + ys)) <= 0.7 and added({"op": "geometric_tolerance", "at": [60, 60], "property": name, "value": 0.05})


def test_a_weld_says_its_size_on_the_side_it_is_on():
    def drawn(units="mm", **weld):
        at = [120, 30] if units == "mm" else [4.5, 1]
        made = list(build_drawing({"text_height": 3 if units == "mm" else .12, "units": units, "steps": [
            PLATE[0] if units == "mm" else {"op": "rect", "corner": [0, 0], "size": [4.5, 2]}, {"op": "weld", "at": at, **weld}]}).doc.modelspace())[1:]
        long = 8 if units == "mm" else .3
        level = [e for e in made if e.dxftype() == "LINE" and abs(e.dxf.start.y - e.dxf.end.y) < 1e-9 and abs(e.dxf.start.x - e.dxf.end.x) > long]
        return made, max((e for e in level if e.dxf.linetype != "HIDDEN"), key=lambda e: abs(e.dxf.start.x - e.dxf.end.x)).dxf.start.y, [
            e.dxf.start.y for e in level if e.dxf.linetype == "HIDDEN"]

    def stands(made, line, size):
        middles = [(b[1] + b[3]) / 2 for b in (_text_box(e) for e in made if e.dxftype() == "TEXT" and e.dxf.text == size)]
        return sum(y < line for y in middles), sum(y > line for y in middles)

    # ISO 2553 A: the side the arrow points at above the line, the other on the dashed one below it.
    for side, below, above in (("arrow", 0, 1), ("other", 1, 0), ("both", 1, 1)):
        made, line, dashed = drawn(size=5, length=50, pitch=100, side=side)
        assert stands(made, line, "5") == (below, above) and "50-100" in words(made)
        assert len(dashed) == (side != "both") and all(y < line for y in dashed)
    # In inches as AWS has it: the arrow's side below the line, and no dashed one.
    for side, below, above in (("arrow", 1, 0), ("other", 0, 1), ("both", 1, 1)):
        made, line, dashed = drawn("in", size=0.25, side=side)
        size = next(w for w in words(made) if "4" in w or "25" in w)
        assert stands(made, line, size) == (below, above) and not dashed
    assert "CIRCLE" in [e.dxftype() for e in drawn(around=True)[0]] and "135" in words(drawn(tail="135")[0])
    with pytest.raises(RecipeError, match="fillet"):
        draw({"op": "weld", "at": [0, 0], "type": "glue"})
    with pytest.raises(RecipeError, match="length"):
        draw({"op": "weld", "at": [0, 0], "pitch": 50})


def test_a_break_line_runs_a_little_past_its_ends():
    made, = added({"op": "break_line", "from": [80, 0], "to": [80, 60]})
    points = [p[:2] for p in made.get_points()]
    assert len(points) == 6 and points[0][1] < 0 and points[-1][1] > 60
    assert max(abs(x - 80) for x, _ in points) > 1                    # the zigzag
    assert math.dist(points[2], points[3]) < 12


def test_marks_that_make_no_sense():
    for wrong, said in (({"op": "surface_finish", "at": [0, 0]}, "value"), ({"op": "surface_finish", "at": [0, 0], "value": 1, "machining": "maybe"}, "machining"),
                        ({"op": "geometric_tolerance", "at": [0, 0], "property": "roundish", "value": 1}, "circularity"),
                        ({"op": "geometric_tolerance", "at": [0, 0], "property": "position", "value": "0.1"}, "value"),
                        ({"op": "geometric_tolerance", "at": [0, 0], "property": "position", "value": 0.1, "datums": "A"}, "datums"),
                        ({"op": "break_line", "from": [0, 0], "to": [0, 0]}, "same point")):
        with pytest.raises(RecipeError, match=said):
            draw(wrong)


def test_a_weld_in_a_corner_stands_in_the_open():
    made = list(build_drawing({"text_height": 3, "steps": [{"op": "rect", "corner": [0, 0], "size": [80, 8]}, {"op": "rect", "corner": [0, 8], "size": [8, 50]},
                                                           {"op": "weld", "at": [8, 8], "size": 4}]}).doc.modelspace())[2:]
    x0, y0, _, _ = _extents(made)
    assert x0 >= 7.9 and y0 >= 7.9


SHAFT = [{"op": "rect", "id": "shaft", "corner": [0, -12.5], "size": [100, 25]},
         {"op": "dimension", "id": "seat", "from": [0, -12.5], "to": [0, 12.5], "side": "left", "prefix": "Ø"}]


def on_a_shaft(*steps):
    d = build_drawing({"text_height": 3, "steps": [*SHAFT, *steps]})
    assert d.warnings == [] and d.doc.audit().errors == []
    made = [e for e in d.doc.modelspace() if e.dxftype() != "DIMENSION"][1:]
    line = next(e for e in d.doc.modelspace() if e.dxftype() == "DIMENSION").dxf.defpoint.x
    return made, line


@pytest.mark.parametrize("how", [{"dimension": "seat"}, {"at": "seat"}])
def test_a_datum_stands_in_line_with_a_dimension(how):
    """Which makes it the axis and not the surface."""
    made, line = on_a_shaft({"op": "datum", "label": "A", **how})
    foot = next(e for e in made if e.dxftype() == "SOLID")
    box = _extents([foot])
    assert (box[0] + box[2]) / 2 == pytest.approx(line, abs=1e-6)
    assert min(abs(box[1] - 12.5), abs(box[3] + 12.5)) < 0.01          # on the end of the dimension line
    assert words(made) == ["A"]


def test_a_tolerance_hangs_on_a_dimension():
    made, line = on_a_shaft({"op": "geometric_tolerance", "property": "runout", "value": 0.02, "datums": ["A"], "dimension": "seat"})
    frame = _extents([e for e in made if e.dxftype() == "LWPOLYLINE" and e.closed])
    assert frame[3] < -12.5 or frame[1] > 12.5
    ends = [p for e in made if e.dxftype() == "LINE" for p in (e.dxf.start, e.dxf.end)]
    assert any(abs(p.x - line) < 1e-6 for p in ends)                   # its leader runs on from the dimension line
    d = build_drawing({"text_height": 3, "steps": [
        {"op": "circle", "center": [0, 0], "diameter": 40}, {"op": "dimension", "id": "bore", "type": "diameter", "center": [0, 0], "diameter": 40},
        {"op": "geometric_tolerance", "property": "position", "value": 0.1, "dimension": "bore"}, {"op": "datum", "label": "B", "dimension": "bore"}]})
    assert d.warnings == [] and {"Ø40", "0.1", "B"} <= {t[0] for t in _words(d)}
    size, value, label = (next(t for t in _words(d) if t[0] == w) for w in ("Ø40", "0.1", "B"))
    assert size[2] > value[2] + value[4] and value[2] > label[2] + label[4]      # one under the other


def _words(d):
    from cadvert.draw import drawing_preview

    return drawing_preview(d.doc)["texts"]


def test_a_finish_can_stand_on_a_dimension():
    made, _ = on_a_shaft({"op": "surface_finish", "value": 0.8, "dimension": "seat"})
    box = _extents(made)
    assert words(made) == ["Ra 0.8"] and box[0] < 0 and box[1] == pytest.approx(12.5)      # on the upper extension line


def test_marks_go_to_the_side_they_are_told():
    sides = {"left": lambda b: b[2] <= 0.01, "right": lambda b: b[0] >= 119.99, "top": lambda b: b[1] >= 59.99, "bottom": lambda b: b[3] <= 0.01}
    for side, stands in sides.items():
        for step in ({"op": "datum", "label": "A"}, {"op": "geometric_tolerance", "property": "flatness", "value": 0.1}, {"op": "weld", "size": 3},
                     {"op": "surface_finish", "value": 1.6}):
            at = {"left": [0, 20], "right": [120, 20], "top": [60, 60], "bottom": [60, 0]}[side]
            # The words tell where it stands: a leader may start on the surface.
            boxes = [_text_box(e) for e in added({**step, "at": at, "side": side}) if e.dxftype() == "TEXT"]
            assert all(stands(b) for b in boxes), (step["op"], side)
    with pytest.raises(RecipeError, match="\"bottom\""):
        draw({"op": "datum", "at": [0, 0], "label": "A", "side": "near"})
    made = added({"op": "weld", "at": [60, 0], "size": 3, "side": ["both", "bottom"]})
    assert words(made).count("3") == 2 and _extents(made)[3] <= 0.01


def test_a_dimension_that_is_not_there():
    with pytest.raises(RecipeError, match="no dimension"):
        draw({"op": "datum", "label": "A", "dimension": "seat"})
    with pytest.raises(RecipeError, match="\"at\""):
        draw({"op": "datum", "label": "A"})


@pytest.mark.parametrize("outline", [
    [{"op": "polyline", "points": [[0, 0], [80, 0], [80, 20], [0, 20]]}, {"op": "line", "from": [0, 20], "to": [0, 0]}],
    [{"op": "polyline", "points": [[0, 10], [0, 20], [80, 20], [80, 10]], "mirror": {"y": 10}}],
    [{"op": "line", "from": a, "to": b} for a, b in (([0, 0], [80, 0]), ([80, 0], [80, 20]), ([80, 20], [0, 20]), ([0, 20], [0, 0]))]])
def test_marks_keep_out_of_a_part_drawn_with_open_lines(outline):
    for at, out in (([40, 20], lambda b: b[1] >= 19.99), ([40, 0], lambda b: b[3] <= 0.01), ([80, 8], lambda b: b[0] >= 79.99)):
        for step in ({"op": "datum", "label": "A"}, {"op": "surface_finish", "value": 1.6},
                     {"op": "geometric_tolerance", "property": "flatness", "value": 0.1}):
            d = build_drawing({"text_height": 3, "steps": [*outline, {**step, "at": at}]})
            boxes = [_text_box(e) for e in d.doc.modelspace() if e.dxftype() == "TEXT"]
            assert all(out(b) for b in boxes), (step["op"], at)


def test_a_centre_hole_has_its_sign_at_the_end_of_the_shaft():
    made = added({"op": "centre_hole", "at": [120, 30], "size": "A2.5/5.3", "count": 2})
    sign = next(e for e in made if e.dxftype() == "LWPOLYLINE" and not e.closed)
    assert words(made) == ["2x ISO 6411-A2.5/5.3"] and _extents([sign])[0] == pytest.approx(120) and _extents([sign])[2] > 121
    assert len(added({"op": "centre_hole", "at": [120, 30], "size": "B3", "keep": "none"})) == len(added({"op": "centre_hole", "at": [120, 30], "size": "B3"})) + 1
    for wrong, said in (({"size": "5 mm"}, "A2.5/5.3"), ({"size": "A2.5/5.3", "keep": "maybe"}, "required")):
        with pytest.raises(RecipeError, match=said):
            draw({"op": "centre_hole", "at": [120, 30], **wrong})


def test_the_finish_of_the_whole_part_has_room_in_the_title_block():
    d = build_drawing({"steps": [*PLATE, {"op": "sheet", "size": "A3", "surface_finish": 3.2}]})
    label = next(t for t in _words(d) if t[0] == "SURFACE FINISH")
    k = (d.sheet_box[2] - d.sheet_box[0]) / 420
    lines = [_extents([e]) for e in d.doc.modelspace() if e.dxftype() in ("LINE", "LWPOLYLINE")]
    under = [b for b in lines if b[2] - b[0] < 20 * k and label[1] - k < b[0] < label[1] + 25 * k and label[2] - 12 * k < b[3] < label[2] + label[4]
             and b[3] - b[1] < 10 * k]
    assert under and max(b[3] for b in under) < label[2] - .3 * k
