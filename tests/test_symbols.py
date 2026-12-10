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
    def drawn(**weld):
        made = added({"op": "weld", "at": [120, 30], **weld})
        level = [e for e in made if e.dxftype() == "LINE" and abs(e.dxf.start.y - e.dxf.end.y) < 1e-9 and abs(e.dxf.start.x - e.dxf.end.x) > 8]
        return made, max(level, key=lambda e: abs(e.dxf.start.x - e.dxf.end.x)).dxf.start.y

    for side, below, above in (("arrow", 1, 0), ("other", 0, 1), ("both", 1, 1)):
        made, line = drawn(size=5, length=50, pitch=100, side=side)
        sizes = [_text_box(e) for e in made if e.dxftype() == "TEXT" and e.dxf.text == "5"]
        middles = [(b[1] + b[3]) / 2 for b in sizes]
        assert (sum(y < line - 1 for y in middles), sum(y > line + 1 for y in middles)) == (below, above)
        assert "50-100" in words(made)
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
