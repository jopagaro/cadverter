"""Several views on one sheet, each with its own scale, title and coordinates."""
import copy

import pytest

ezdxf = pytest.importorskip("ezdxf")

from cadvert.build import RecipeError  # noqa: E402
from cadvert.draw import _extents, build_drawing, drawing_preview, dxf_bytes  # noqa: E402
from cadvert.planset import build_set  # noqa: E402
from cadvert.viewports import GAP_MM, _inside_circle, packed  # noqa: E402

MAIN = [{"op": "rect", "corner": [0, 0], "size": [200, 80]}, {"op": "dimension", "from": [0, 0], "to": [200, 0], "side": "bottom"}]
DETAIL = {"op": "view", "title": "DETAIL A", "scale": "5:1", "steps": [
    {"op": "rect", "corner": [0, 0], "size": [30, 3]}, {"op": "dimension", "from": [0, 0], "to": [30, 0], "side": "top"}]}
SECTION = {"op": "view", "title": "SECTION B-B", "number": "2", "scale": "2:1", "steps": [
    {"op": "rect", "corner": [500, 500], "size": [10, 60], "hatch": "ANSI31"}, {"op": "dimension", "from": [500, 500], "to": [500, 560], "side": "left"}]}
SHEET = {"op": "sheet", "size": "A3"}


def draw(*steps, **recipe):
    d = build_drawing(copy.deepcopy({**recipe, "steps": list(steps)}))
    assert d.doc.audit().errors == []
    return d


def rects(d):
    """Width and height on paper, in millimetres, of every rectangle drawn."""
    k = d.paper[0] / (d.sheet_box[2] - d.sheet_box[0])
    boxes = [_extents([e]) for e in d.doc.modelspace().query("LWPOLYLINE[layer=='OUTLINE']")]
    return [(round((b[2] - b[0]) * k, 2), round((b[3] - b[1]) * k, 2)) for b in boxes]


def words(d):
    return [t[0] for t in drawing_preview(d.doc)["texts"]]


def test_every_view_is_drawn_at_its_own_scale():
    d = draw(*MAIN, DETAIL, SECTION, SHEET)
    assert rects(d) == [(200, 80), (150, 15), (20, 120)] and d.scale == "1:1" and d.fits and d.warnings == []
    assert {"DETAIL A", "SCALE 5:1", "SECTION B-B", "2", "SCALE 2:1", "200", "30", "60"} <= set(words(d))
    # The main view keeps its place and its size, for whoever opens the file in a CAD program.
    assert _extents([d.doc.modelspace().query("LWPOLYLINE").first]) == (0, 0, 200, 80)


def test_dimensions_still_measure_the_real_thing():
    import io

    d = ezdxf.read(io.StringIO(dxf_bytes(draw(*MAIN, DETAIL, SECTION, SHEET).doc).decode("utf-8")))
    real = [round(e.get_measurement() * e.get_dim_style().dxf.dimlfac, 6) for e in d.modelspace().query("DIMENSION")]
    heights = {round(e.get_dim_style().dxf.dimtxt, 6) for e in d.modelspace().query("DIMENSION")}
    assert real == [200, 30, 60] and heights == {3.0}


def test_views_without_a_scale_share_the_largest_that_fits():
    views = [{"op": "view", "title": f"DETAIL {n}", "steps": [{"op": "rect", "corner": [0, 0], "size": [w, h]}]}
             for n, w, h in ((1, 100, 800), (2, 400, 150), (3, 300, 200), (4, 350, 250))]
    d = draw(*views, SHEET)
    assert d.scale == "1:5" and rects(d) == [(20, 160), (80, 30), (60, 40), (70, 50)]
    assert draw(*views, {**SHEET, "size": "A1"}).scale == "1:2"
    assert draw(*views, {**SHEET, "scale": "1:2", "size": "A1"}).scale == "1:2"


def test_scales_that_differ_are_shown_with_each_view():
    d = draw(DETAIL, SECTION, SHEET)
    assert d.scale == "AS SHOWN" and "AS SHOWN" in words(d) and {"SCALE 5:1", "SCALE 2:1"} <= set(words(d))


def test_views_stand_clear_of_each_other_and_of_the_title_block():
    d = draw(*MAIN, DETAIL, SECTION, {"op": "notes", "items": ["BREAK SHARP EDGES"]},
             {"op": "table", "columns": ["ITEM", "PART"], "rows": [["1", "PLATE"]]}, SHEET)
    boxes = [(t[1], t[2], t[1] + t[3], t[2] + t[4]) for t in drawing_preview(d.doc)["texts"]]
    assert not [1 for k, a in enumerate(boxes) for b in boxes[k + 1:] if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]]


def test_the_steps_of_a_view_are_listed_with_it():
    d = draw(*MAIN, {**DETAIL, "id": "a"}, SHEET)
    assert [s["step"] for s in d.steps] == [1, 2, 3, 4]
    assert d.steps[2]["scale"] == "5:1" and [s["op"] for s in d.steps[2]["steps"]][:2] == ["rect", "dimension"]
    assert d.steps[2]["steps"][0]["extents"] == [0, 0, 30, 3]          # in its own coordinates


def test_names_reach_into_views_and_a_view_can_repeat():
    d = draw({"op": "view", "title": "POST {i}", "repeat": {"i": [1, 3]}, "scale": "1:10", "steps": [
        {"op": "rect", "corner": [0, 0], "size": ["=w*i", 400]},
        {"op": "circle", "center": ["=40*j", 500], "diameter": 20, "repeat": {"j": "=i"}}]}, SHEET, params={"w": 100})
    assert rects(d) == [(10, 40), (20, 40), (30, 40)] and {"POST 1", "POST 2", "POST 3"} <= set(words(d))
    assert len(d.doc.modelspace().query("CIRCLE[layer=='OUTLINE']")) == 6


def test_mistakes_name_the_view_and_the_step_in_it():
    for wrong, said in (
            ({**DETAIL, "steps": [DETAIL["steps"][0], {"op": "circle", "center": [0, 0]}]}, r"Step 1 \(view\) \"DETAIL A\": its step 2 \(circle\)"),
            ({**DETAIL, "steps": [{"op": "rect", "corner": [0, 0], "size": ["=oops", 3]}]}, r"Step 1 \(view\): its step 1 \(rect\).*oops"),
            ({**DETAIL, "steps": []}, "steps"), ({**DETAIL, "title": ""}, "title"), ({**DETAIL, "size": 5}, "size"),
            ({**DETAIL, "steps": [SHEET]}, "goes on the sheet"), ({**DETAIL, "steps": [DETAIL]}, "goes on the sheet"), ({**DETAIL, "scale": "big"}, "scale")):
        with pytest.raises(RecipeError, match=said) as caught:
            draw(wrong, SHEET, params={"w": 1})
        assert caught.value.step == 1
    for steps, said in (([DETAIL], "add a \"sheet\" step"), ([DETAIL, {"op": "cover", "title": "X"}, SHEET], "cover")):
        with pytest.raises(RecipeError, match=said):
            draw(*steps)


def test_warnings_name_the_view():
    over = [{"op": "text", "text": w, "at": [15, -20], "height": 1} for w in ("ONE", "TWO")]
    assert any(w.startswith('Step 1 (view) "DETAIL A": its step 3 (text): "ONE" is printed over its step 4') for w in
               draw({**DETAIL, "steps": [*DETAIL["steps"], *over]}, SHEET).warnings)
    crowded = draw(*MAIN, {**DETAIL, "scale": "20:1"}, SHEET)
    assert not crowded.fits and any("don't fit" in w and "larger \"size\"" in w for w in crowded.warnings)


def shapes(d):
    """The box on paper, in millimetres from the lower left corner, of every rectangle drawn."""
    k = d.paper[0] / (d.sheet_box[2] - d.sheet_box[0])
    boxes = [_extents([e]) for e in d.doc.modelspace().query("LWPOLYLINE[layer=='OUTLINE']")]
    return [tuple((v - d.sheet_box[n % 2]) * k for n, v in enumerate(b)) for b in boxes]


def middle(box):
    return pytest.approx(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), abs=0.01)


def test_a_view_can_be_put_in_a_place():
    """The middle of its shapes, whatever dimensions it has."""
    d = draw({**DETAIL, "at": [100, 220]}, {**SECTION, "at": [330, 160]}, SHEET)
    a, b = shapes(d)
    assert (100, 220) == middle(a) and (330, 160) == middle(b)
    assert [s["at"] for s in d.steps if s["op"] == "view"] == [[100, 220], [330, 160]]
    more = {**DETAIL, "steps": [*DETAIL["steps"], {"op": "dimension", "from": [0, 0], "to": [0, 3], "side": "left"}]}
    assert (150, 220) == middle(shapes(draw({**more, "at": [150, 220]}, SHEET))[0])
    assert any("overlap" in w for w in draw({**DETAIL, "at": [200, 200]}, {**SECTION, "at": [220, 200]}, SHEET).warnings)


def test_a_view_with_a_place_is_moved_off_what_is_there():
    # How wide the notes come out depends on the fonts there are, so the view is put right on them.
    notes = {"op": "notes", "items": ["BREAK SHARP EDGES", "PAINT RAL 7016"]}
    d = draw({**DETAIL, "at": [55, 35]}, notes, SHEET)
    (_, y0, _, y1), = shapes(d)
    assert d.fits and 35 < (y0 + y1) / 2 < 35 + 60 and d.warnings == []
    wide = {"op": "view", "title": "BED", "scale": "1:1", "at": [210, 25], "steps": [{"op": "rect", "corner": [0, 0], "size": [380, 30]}]}
    assert any("runs over the title block" in w for w in draw(wide, SHEET).warnings)


FRONT = {"op": "view", "id": "front", "title": "FRONT VIEW", "steps": [{"op": "rect", "corner": [0, 0], "size": [80, 50]}]}
TOP = {"op": "view", "title": "TOP VIEW", "align_with": "front", "steps": [
    {"op": "rect", "corner": [300, 300], "size": [80, 20]}, {"op": "dimension", "from": [300, 300], "to": [300, 320], "side": "left"},
    {"op": "dimension", "from": [300, 320], "to": [380, 320], "side": "top"}]}
SIDE = {"op": "view", "title": "SECTION A-A", "align_with": "FRONT VIEW", "steps": [
    {"op": "rect", "corner": [0, 0], "size": [20, 50]}, {"op": "dimension", "from": [0, 0], "to": [20, 0], "side": "bottom"}]}


@pytest.mark.parametrize("projection, above", [("third", True), ("first", False)])
def test_views_line_up_with_each_other(projection, above):
    front, top, side = shapes(draw(FRONT, TOP, SIDE, {**SHEET, "projection": projection}))
    assert middle(front).expected[0] == pytest.approx((top[0] + top[2]) / 2, abs=0.01) and (top[1] > front[3]) == above
    assert middle(front).expected[1] == pytest.approx((side[1] + side[3]) / 2, abs=0.01) and side[0] > front[2]


def test_a_view_lines_up_on_the_side_it_is_told():
    for side, stands in (("left", lambda f, s: s[2] < f[0]), ("top", lambda f, s: s[1] > f[3]), ("bottom", lambda f, s: s[3] < f[1])):
        front, other = shapes(draw(FRONT, {**SIDE, "side": side}, SHEET))
        assert stands(front, other)
    # With the main view too, by its title.
    d = draw({"op": "rect", "id": "r", "corner": [0, 0], "size": [80, 50]}, {"op": "view_title", "text": "FRONT VIEW", "under": "r"}, SIDE, SHEET)
    front, side = shapes(d)
    assert (front[1] + front[3]) / 2 == pytest.approx((side[1] + side[3]) / 2, abs=0.01) and d.warnings == []


def test_lining_up_with_nothing():
    for wrong, said in (({**SIDE, "align_with": "BACK VIEW"}, "BACK VIEW"), ({**SIDE, "side": "near"}, "side"), ({**SIDE, "align_with": "SECTION A-A"}, "SECTION A-A")):
        with pytest.raises(RecipeError, match=said):
            draw(FRONT, wrong, SHEET)
    with pytest.raises(RecipeError, match="align_with"):
        draw({**FRONT, "align_with": "TOP VIEW"}, TOP, SHEET)


def test_item_numbers_are_balloons_in_views_too():
    parts = {"op": "table", "columns": ["ITEM", "PART"], "rows": [["1", "PLATE"], ["2", "PIN"]]}
    view = {**FRONT, "steps": [*FRONT["steps"], {"op": "leader", "at": [10, 10], "text": "1", "side": "left"}, {"op": "leader", "at": [60, 10], "text": "2", "side": "right"}]}
    d = draw(view, parts, SHEET)
    k, (box,) = d.paper[0] / (d.sheet_box[2] - d.sheet_box[0]), shapes(d)
    xs = sorted((e.dxf.center.x - d.sheet_box[0]) * k for e in d.doc.modelspace().query("CIRCLE") if e.dxf.layer != "FRAME" and e.dxf.radius * k > 3)
    assert len(xs) >= 2 and xs[0] < box[0] and any(x > box[2] for x in xs) and d.warnings == []


# ── details cut out of a view ─────────────────────────────────────────────────

STEPPED = [{"op": "polyline", "id": "o", "points": [[0, 0], [60, 0], [60, 20], [40, 20], [40, 40], [0, 40]], "closed": True, "hatch": "ANSI31"},
           {"op": "circle", "center": [20, 20], "diameter": 10}, {"op": "line", "from": [0, 5], "to": [60, 5], "layer": "HIDDEN"}]
CUT = {"op": "view", "title": "DETAIL X", "scale": "5:1", "detail_of": {"center": [40, 20], "diameter": 12}}


def test_a_detail_is_cut_out_of_the_main_view():
    d = draw(*STEPPED, CUT, SHEET)
    ring = min(d.doc.modelspace().query("CIRCLE[layer=='THIN']"), key=lambda e: e.dxf.radius)
    c, r = ring.dxf.center, ring.dxf.radius
    cut = [e for e in d.doc.modelspace().query("LINE[layer=='OUTLINE']")]
    ends = [p for e in cut for p in (e.dxf.start, e.dxf.end)]
    assert len(cut) == 2 and r * d.paper[0] / (d.sheet_box[2] - d.sheet_box[0]) == pytest.approx(30)
    # Both edges run from the corner, in the middle, to the circle.
    assert sorted(round(p.distance(c) / r, 6) for p in ends) == [0, 0, 1, 1]
    assert len(d.doc.modelspace().query("HATCH")) == 2 and {"DETAIL X", "X", "SCALE 5:1"} <= set(words(d))
    assert [s["step"] for s in d.steps] == [1, 2, 3, 4, 5]


def test_a_detail_can_have_steps_and_come_from_another_view():
    end = {"op": "view", "title": "END", "scale": "1:1", "steps": [{"op": "rect", "corner": [0, 0], "size": [30, 40], "corner_radius": 4}]}
    detail = {**CUT, "title": "DETAIL Z", "detail_of": {"view": "END", "center": [2, 2], "diameter": 14}, "steps": [
        {"op": "dimension", "type": "radius", "center": [4, 4], "radius": 4, "angle": 225}]}
    d = draw(*STEPPED, end, detail, SHEET)
    assert {"R4", "Z", "DETAIL Z"} <= set(words(d)) and len(d.doc.modelspace().query("ARC")) == 1
    # A ring that the recipe has already is not drawn twice.
    ringed = draw(*STEPPED, {"op": "detail_mark", "center": [40, 20], "diameter": 12, "label": "X"}, CUT, SHEET)
    assert words(ringed).count("X") == 1


def test_what_a_circle_holds():
    assert _inside_circle(("line", (-10, 0), (10, 0)), (0, 0), 5) == [("line", (-5, 0), (5, 0))]
    assert _inside_circle(("line", (-10, 6), (10, 6)), (0, 0), 5) == [] and _inside_circle(("circle", (0, 0), 3), (1, 0), 5) == [("circle", (0, 0), 3)]
    (kind, _, _, start, end), = _inside_circle(("circle", (5, 0), 5), (0, 0), 5)
    assert kind == "arc" and (start % 360, end % 360) == (pytest.approx(120), pytest.approx(240))
    # An arc that leaves the circle and comes back is in two.
    parts = _inside_circle(("arc", (5, 0), 5, 180, 170), (0, 0), 5)
    assert sorted(round((p[4] - p[3]) % 360) for p in parts) == [50, 60]


def test_details_that_make_no_sense():
    for wrong, said in (({"detail_of": [40, 20]}, "center"), ({"detail_of": {"center": [40, 20]}}, "diameter"), ({"scale": None}, "scale"),
                        ({"detail_of": {"center": [400, 20], "diameter": 12}}, "nothing inside"),
                        ({"detail_of": {"center": [40, 20], "diameter": 12, "view": "END"}}, "END")):
        with pytest.raises(RecipeError, match=said):
            draw(*STEPPED, {k: v for k, v in {**CUT, **wrong}.items() if v is not None}, SHEET)


def test_a_set_finds_the_details_on_its_sheets():
    plan = {"steps": [*MAIN, {"op": "detail_mark", "center": [50, 40], "diameter": 20, "label": "2", "sheet": "2"}]}
    result = build_set({"name": "Arm", "size": "A4", "sheets": copy.deepcopy([plan, {"title": "DETAILS", "size": "A3", "steps": [DETAIL, SECTION]}])})
    assert not any("2:" in w and "called" in w or w.startswith("1:") for w in result.warnings) and [s.scale for s in result.sheets][1] == "AS SHOWN"
    plan["steps"][-1]["label"] = "7"
    result = build_set({"name": "Arm", "sheets": copy.deepcopy([plan, {"title": "DETAILS", "steps": [DETAIL, SECTION]}])})
    assert any("no view there is called 7" in w for w in result.warnings)


def test_packing():
    assert packed([], (10, 10)) == []
    assert packed([(50, 20), (30, 20)], (100, 30)) is not None
    assert packed([(50, 20), (60, 20)], (100, 30)) is None and packed([(50, 20), (60, 20)], (100, 30), True) is not None
    # Beside a tall one, low ones are stacked.
    tall, one, two = packed([(30, 100), (40, 40), (40, 40)], (90, 110))
    assert one[0] == two[0] > tall[0] + 30 and one[1] >= two[1] + 40 + GAP_MM
    places = packed([(40, 40)] * 6, (160, 100))
    assert len({y for _, y in places}) == 2 and places[0][1] > places[3][1]
