"""Several views on one sheet, each with its own scale, title and coordinates."""
import copy

import pytest

ezdxf = pytest.importorskip("ezdxf")

from cadvert.build import RecipeError  # noqa: E402
from cadvert.draw import _extents, build_drawing, drawing_preview, dxf_bytes  # noqa: E402
from cadvert.planset import build_set  # noqa: E402
from cadvert.viewports import GAP_MM, packed  # noqa: E402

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


def test_a_view_can_be_put_in_a_place():
    d = draw({**DETAIL, "at": [100, 220]}, {**SECTION, "at": [330, 160]}, SHEET)
    k = 420 / (d.sheet_box[2] - d.sheet_box[0])
    a, b = ([(v - d.sheet_box[n % 2]) * k for n, v in enumerate(_extents([e]))] for e in d.doc.modelspace().query("LWPOLYLINE[layer=='OUTLINE']"))
    assert abs((a[0] + a[2]) / 2 - 100) < 10 and abs((a[1] + a[3]) / 2 - 220) < 20 and abs((b[0] + b[2]) / 2 - 330) < 12
    assert any("overlap" in w for w in draw({**DETAIL, "at": [200, 200]}, {**SECTION, "at": [220, 200]}, SHEET).warnings)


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
