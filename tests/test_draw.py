"""Drawings from JSON recipes (cadvert.draw): what they draw, how they fail, how they read back."""

import json
import math
import os
import subprocess
import sys

import pytest

ezdxf = pytest.importorskip("ezdxf")

from cadvert.build import RecipeError  # noqa: E402
from cadvert.draw import (_bulge, build_drawing, drawing_preview, drawing_svg, dxf_bytes,  # noqa: E402
                          write_dxf)
from cadvert.dxf import load_dxf  # noqa: E402

GASKET = {"name": "Pump gasket", "units": "mm", "layers": [{"name": "OUTLINE", "lineweight": 0.5}],
          "steps": [
    {"op": "rect", "center": [0, 0], "size": [120, 80], "corner_radius": 8, "layer": "OUTLINE",
     "holes": [{"op": "circle", "center": [0, 0], "diameter": 40}]},
    {"op": "circle", "center": [-50, -30], "diameter": 6.6, "center_mark": True, "layer": "OUTLINE",
     "pattern": {"type": "linear", "direction": [1, 0], "count": 2, "spacing": 100,
                 "direction2": [0, 1], "count2": 2, "spacing2": 60}},
    {"op": "dimension", "from": [-60, -40], "to": [60, -40], "offset": -12},
    {"op": "dimension", "from": [60, -40], "to": [60, 40], "offset": 12},
    {"op": "dimension", "type": "diameter", "center": [0, 0], "diameter": 40},
    {"op": "leader", "points": [[-50, -30], [-75, -55], [-85, -55]], "text": "4x Ø6.6 THRU"},
    {"op": "text", "text": "MATERIAL: 2 mm EPDM", "at": [0, -65], "align": "middle_center"},
]}

PLAN = {"name": "Bedroom", "units": "mm", "steps": [
    {"op": "wall", "points": [[0, 0], [4000, 0], [4000, 3000], [0, 3000]], "closed": True,
     "thickness": 200, "justify": "right", "layer": "WALLS", "hatch": "solid"},
    {"op": "text", "text": "BEDROOM\n4.0 x 3.0 m", "at": [2000, 1500], "align": "middle_center"},
    {"op": "dimension", "from": [-200, -200], "to": [4200, -200], "offset": -500},
    {"op": "sheet", "size": "A3", "title": "Bedroom plan", "number": "A-101"},
]}


def _read(tmp_path, recipe):
    d = build_drawing(recipe)
    path = tmp_path / "d.dxf"
    write_dxf(d.doc, path)
    return d, load_dxf(path), ezdxf.readfile(path)


def test_gasket_draws_and_reads_back(tmp_path):
    d, result, doc = _read(tmp_path, GASKET)
    assert d.warnings == []
    assert result.units == "mm"
    holes = sorted((e.params["center"][0], e.params["center"][1]) for e in result.entities
                   if e.kind == "CIRCLE" and abs(e.params["radius"] - 3.3) < 1e-9)
    assert holes == [(-50, -30), (-50, 30), (50, -30), (50, 30)]
    dims = sorted(round(e.params["measurement"], 6) for e in result.entities if e.kind == "DIMENSION")
    assert dims == [40, 80, 120]
    texts = {e.params.get("text") for e in result.entities if e.kind in ("TEXT", "MTEXT")}
    assert {"MATERIAL: 2 mm EPDM", "4x Ø6.6 THRU"} <= texts
    # Centre marks go on a CENTER layer drawn with a centre line.
    assert doc.layers.get("CENTER").dxf.linetype == "CENTER"
    assert len(doc.modelspace().query("LINE[layer=='CENTER']")) == 8
    # The DXF is clean enough for AutoCAD: nothing for the auditor to fix.
    assert not doc.audit().has_errors
    # Each step reports where it drew.
    assert d.steps[0]["extents"] == [-60, -40, 60, 40]


def test_text_and_dimensions_follow_the_drawing_size():
    small = build_drawing(GASKET)
    big = build_drawing({"units": "mm", "steps": [
        {"op": "rect", "corner": [0, 0], "size": [12000, 8000]},
        {"op": "text", "text": "SITE", "at": [6000, 4000]}]})
    h_small = small.doc.modelspace().query("TEXT")[0].dxf.height
    h_big = big.doc.modelspace().query("TEXT")[0].dxf.height
    assert 1 <= h_small <= 5 and 150 <= h_big <= 500


def test_sheet_picks_a_scale_and_frames_the_drawing():
    d = build_drawing(PLAN)
    assert d.scale == "1:20" and d.sheet == "A3 landscape" and d.paper == (420, 297)
    x0, y0, x1, y1 = d.extents
    assert math.isclose(x1 - x0, 420 * 20) and math.isclose(y1 - y0, 297 * 20)
    titles = {e.dxf.text for e in d.doc.modelspace().query("TEXT[layer=='TITLE']")}
    assert {"Bedroom plan", "A-101", "1:20", "A3"} <= titles
    # Text sits at 3 mm on an A3 sheet.
    mtext = d.doc.modelspace().query("MTEXT")[0]
    assert math.isclose(mtext.dxf.char_height, 3 * 20)


def test_sheet_with_a_given_scale():
    recipe = {**PLAN, "steps": PLAN["steps"][:-1] + [{"op": "sheet", "size": "A2", "scale": "1:50"}]}
    d = build_drawing(recipe)
    assert d.scale == "1:50" and d.paper == (594, 420)


def test_walls_have_their_thickness():
    d = build_drawing({"steps": [{"op": "wall", "points": [[0, 0], [1000, 0]], "thickness": 100}]})
    assert d.steps[0]["extents"] == [0, -50, 1000, 50]
    outline = d.doc.modelspace().query("LWPOLYLINE")[0]
    assert outline.closed and len(outline) == 4
    closed = build_drawing(PLAN)
    assert len(closed.doc.modelspace().query("LWPOLYLINE[layer=='WALLS']")) == 2


def test_polar_pattern_and_mirror():
    d = build_drawing({"steps": [
        {"op": "circle", "center": [35, 0], "diameter": 9, "pattern": {"type": "polar", "count": 6}},
        {"op": "arc", "center": [10, 0], "radius": 5, "start_angle": -90, "end_angle": 90,
         "mirror": {"x": 0}},
        {"op": "text", "text": "R", "at": [10, 0], "mirror": {"x": 0}},
    ]})
    msp = d.doc.modelspace()
    centers = sorted(round(math.degrees(math.atan2(c.dxf.center.y, c.dxf.center.x))) % 360
                     for c in msp.query("CIRCLE"))
    assert centers == [0, 60, 120, 180, 240, 300]
    arcs = msp.query("ARC")
    assert len(arcs) == 2 and all(a.dxf.extrusion.z > 0 for a in arcs)   # kept upright
    assert sorted(round(a.dxf.center.x) for a in arcs) == [-10, 10]
    texts = msp.query("TEXT")
    assert sorted(round(t.dxf.insert.x) for t in texts) == [-10, 10]


def test_polyline_arcs_and_rounded_corners():
    assert math.isclose(_bulge((-1, 0), (0, 1), (1, 0)), -1)      # clockwise half circle
    assert math.isclose(_bulge((1, 0), (0, 1), (-1, 0)), 1)       # counter-clockwise
    d = build_drawing({"steps": [{"op": "polyline", "closed": True, "corner_radius": 2,
                                   "points": [[0, 0], [10, 0], [10, 10], [0, 10]]}]})
    poly = d.doc.modelspace().query("LWPOLYLINE")[0]
    assert len(poly) == 8 and poly.closed
    assert d.steps[0]["extents"] == [0, 0, 10, 10]


def test_hatches_scale_with_the_drawing():
    d = build_drawing({"steps": [
        {"op": "rect", "corner": [0, 0], "size": [10000, 5000], "hatch": "ANSI31"}]})
    hatch = d.doc.modelspace().query("HATCH")[0]
    assert hatch.dxf.pattern_name == "ANSI31" and hatch.dxf.pattern_scale > 10


def test_preview_and_svg():
    d = build_drawing(PLAN)
    p = drawing_preview(d.doc)
    assert p["units"] == "mm"
    assert p["bounds"][2] - p["bounds"][0] == pytest.approx(8400, rel=1e-3)
    assert p["strokes"] and p["fills"]                    # outlines, and text/walls filled
    assert any(s["c"] == "#ffffff" for s in p["strokes"])  # the foreground colour
    assert all(len(path) >= 4 and len(path) % 2 == 0 for s in p["strokes"] for path in s["p"])
    svg = drawing_svg(d.doc, d.paper)
    assert svg.startswith("<?xml") and 'width="420mm" height="297mm"' in svg


def test_preview_keeps_lines_and_arrowheads():
    d = build_drawing({"steps": [
        {"op": "line", "from": [0, 0], "to": [100, 0]},
        {"op": "dimension", "from": [0, 0], "to": [100, 0], "offset": 10},
    ]})
    p = drawing_preview(d.doc)
    lines = [path for s in p["strokes"] for path in s["p"]]
    assert [0, 0, 100, 0] in lines                                # the LINE itself
    assert any(path[1] == path[3] == 10 for path in lines)        # the dimension line
    assert sum(1 for f in p["fills"] if len(f["p"][0]) == 6) >= 2  # two triangular arrowheads


def test_labels_printed_over_each_other_warn():
    d = build_drawing({"steps": [
        {"op": "line", "from": [0, 0], "to": [1000, 0]},
        {"op": "text", "text": "WALL 100", "at": [505, 80], "align": "middle_center"},
        {"op": "text", "text": "WALL 200", "at": [500, 75], "align": "middle_center"},
        {"op": "text", "text": "FAR AWAY", "at": [500, 600], "align": "middle_center"},
    ]})
    clashes = [w for w in d.warnings if "printed over" in w]
    assert len(clashes) == 1
    assert "WALL" in clashes[0] and "FAR AWAY" not in clashes[0]


def test_stacked_label_lines_do_not_warn():
    d = build_drawing({"steps": [
        {"op": "rect", "size": [4000, 3000]},
        {"op": "text", "text": "BEDROOM\n4.0 × 3.0 m", "at": [0, 0], "align": "middle_center"},
        {"op": "dimension", "from": [-2000, -1500], "to": [2000, -1500], "offset": -400},
    ]})
    assert not [w for w in d.warnings if "printed over" in w]


def test_odd_hatch_scale_warns():
    d = build_drawing({"steps": [{"op": "rect", "size": [100, 50], "hatch": {"pattern": "ANSI31", "scale": 0.04}}]})
    assert any("hatch \"scale\" 0.04" in w for w in d.warnings)


def test_inches_set_the_units():
    d = build_drawing({"units": "in", "steps": [{"op": "rect", "corner": [0, 0], "size": [4, 2]}]})
    assert d.doc.header["$INSUNITS"] == 1 and d.doc.header["$MEASUREMENT"] == 0


@pytest.mark.parametrize("steps, step, words", [
    ([{"op": "rect", "size": [10, 10]}, {"op": "spline"}], 2, "unknown op"),
    ([{"op": "circle", "center": [0, 0], "diameter": 5, "colour": "red"}], 1, "unknown field"),
    ([{"op": "rect", "size": [10, 4], "corner_radius": 3}], 1, "corner_radius"),
    ([{"op": "arc", "from": [0, 0], "through": [1, 1], "to": [2, 2]}], 1, "straight line"),
    ([{"op": "polyline", "points": [[0, 0], [5, 0], [5, 5]], "hatch": "solid"}], 1, "closed"),
    ([{"op": "line", "from": [0, 0], "to": [1, 0], "color": "chartreuse"}], 1, "colour"),
    ([{"op": "line", "from": [0, 0], "to": [1, 0], "linetype": "wiggly"}], 1, "linetype"),
    ([{"op": "line", "from": [0, 0], "to": [1, 0], "layer": "A/B"}], 1, "layer name"),
    ([{"op": "rect", "size": [1, 1], "hatch": "PLAID"}], 1, "hatch pattern"),
    ([{"op": "rect", "size": [1, 1]}, {"op": "dimension", "from": [0, 0], "to": [0, 0]}], 2, "same point"),
    ([{"op": "rect", "size": [1, 1]}, {"op": "sheet"}, {"op": "sheet"}], 3, "one sheet"),
    ([{"op": "rect", "size": [1, 1]}, {"op": "sheet", "scale": "big"}], 2, "scale"),
    ([{"op": "rect", "size": [1, 1]}, {"op": "sheet", "size": "B7"}], 2, "sheet \"size\""),
])
def test_errors_name_the_step(steps, step, words):
    with pytest.raises(RecipeError) as err:
        build_drawing({"steps": steps})
    assert err.value.step == step and words in str(err.value)


def test_recipe_level_errors():
    with pytest.raises(RecipeError, match="steps"):
        build_drawing({"name": "x"})
    with pytest.raises(RecipeError, match="units"):
        build_drawing({"units": "furlongs", "steps": [{"op": "rect", "size": [1, 1]}]})
    with pytest.raises(RecipeError, match="unknown recipe field"):
        build_drawing({"steps": [{"op": "rect", "size": [1, 1]}], "scale": "1:2"})
    with pytest.raises(RecipeError, match="Layer 1"):
        build_drawing({"layers": [{"name": "A", "color": 999}], "steps": [{"op": "rect", "size": [1, 1]}]})
    with pytest.raises(RecipeError, match="too big for an A4"):
        build_drawing({"steps": [{"op": "rect", "size": [9e6, 9e6]}, {"op": "sheet", "size": "A4"}]})


def test_warnings():
    far = build_drawing({"steps": [
        {"op": "rect", "corner": [0, 0], "size": [100, 50]},
        {"op": "circle", "center": [50, 25], "diameter": 10},
        {"op": "circle", "center": [5000, 25], "diameter": 10, "id": "stray"},
    ]})
    assert any("Step 3 (circle 'stray')" in w and "away from" in w for w in far.warnings)
    tiny = build_drawing({"steps": [
        {"op": "rect", "corner": [0, 0], "size": [10000, 5000]},
        {"op": "text", "text": "note", "at": [0, 0], "height": 2}]})
    assert any("too small to read" in w for w in tiny.warnings)


def brick(units, size, **more):
    hatch = {"pattern": "AR-BRSTD", "color": "gray", **more}
    d = build_drawing({"units": units, "steps": [{"op": "rect", "size": [size, size / 2], "hatch": hatch},
                                                 {"op": "sheet", "size": "A3", "scale": "1:20"}]})
    return d.doc.modelspace().query("HATCH")[0]


def test_a_hatch_is_as_dense_on_paper_in_any_unit_and_keeps_its_colour():
    mm, inch, feet = brick("mm", 3048), brick("in", 120), brick("ft", 10)
    widest = [max(max(abs(v) for v in line.offset) for line in h.pattern.lines) for h in (mm, inch, feet)]
    assert widest[0] == pytest.approx(widest[1] * 25.4, rel=0.02)
    assert widest[0] == pytest.approx(widest[2] * 304.8, rel=0.02)
    assert all(h.dxf.color == 8 for h in (mm, inch, feet))


def test_a_saved_drawing_names_its_fonts(tmp_path):
    d = build_drawing({"steps": [{"op": "rect", "size": [100, 60]}, {"op": "sheet", "title": "LID", "size": "A4"}]})
    write_dxf(d.doc, tmp_path / "lid.dxf")
    assert (tmp_path / "lid.dxf").read_bytes().count(b"AcDbText") == dxf_bytes(d.doc).count(b"AcDbText") > 10
    back = ezdxf.readfile(tmp_path / "lid.dxf")
    assert back.audit().errors == []
    assert any(style.has_extended_font_data and style.get_extended_font_data()[2] for style in back.styles)       # a bold one


def test_the_preview_carries_the_words_where_they_are_drawn():
    d = build_drawing({"steps": [{"op": "rect", "size": [100, 60]},
                                 {"op": "text", "text": "LID", "at": [10, 20], "height": 5},
                                 {"op": "text", "text": "UP", "at": [80, 10], "height": 5, "angle": 90}]})
    lid, up = drawing_preview(d.doc)["texts"]
    assert lid[0] == "LID" and lid[1:3] == pytest.approx([10, 20], abs=.6) and lid[4] == pytest.approx(5, rel=.1) and lid[5] == 0
    assert up[0] == "UP" and up[5] == 90


def test_a_broken_letter_in_a_file_does_not_stop_the_preview():
    doc = ezdxf.new()
    doc.modelspace().add_text("100\udcb0C", height=5)
    assert json.dumps(drawing_preview(doc), ensure_ascii=False).encode("utf-8")


# ── named sizes, formulas and repeats ─────────────────────────────────────────


def _texts(d):
    inside = [t for e in d.doc.modelspace().query("DIMENSION") for t in d.doc.blocks.get(e.dxf.geometry).query("MTEXT")]
    return [e.plain_text() if e.dxftype() == "MTEXT" else e.dxf.text for e in [*d.doc.modelspace().query("TEXT MTEXT"), *inside]]


def test_sizes_have_names_and_steps_repeat():
    d = build_drawing({"params": {"w": 120, "n": 3, "pitch": "=w/(n+1)"}, "steps": [
        {"op": "rect", "id": "plate", "corner": [0, 0], "size": ["=w", "=w/2"]},
        {"op": "circle", "id": "hole", "center": ["=pitch*(i+1)", 30], "diameter": 8, "repeat": {"i": "=n"}},
        {"op": "text", "text": "PLATE {w} WIDE, HOLES {w/(n+1)} APART", "at": [0, -20]},
        {"op": "dimension", "from": [0, 0], "to": ["=w", 0], "side": "bottom"}]})
    assert sorted(e.dxf.center.x for e in d.doc.modelspace().query("CIRCLE")) == [30, 60, 90]
    assert {"PLATE 120 WIDE, HOLES 30 APART", "120"} <= set(_texts(d)) and d.warnings == []
    # A repeated step is still one step of the recipe, by its own name.
    assert [(s["step"], s.get("id"), s["entities"]) for s in d.steps][:2] == [(1, "plate", 1), (2, "hole", 3)]


def test_wrong_formulas_name_the_step():
    with pytest.raises(RecipeError, match=r"Step 1 \(circle\).*wide"):
        build_drawing({"params": {"w": 1}, "steps": [{"op": "circle", "center": [0, 0], "diameter": "=wide"}]})
    with pytest.raises(RecipeError, match="params"):
        build_drawing({"params": {"w": "=h"}, "steps": GASKET["steps"]})
    d = build_drawing({"params": {"w": 1}, "steps": [{"op": "circle", "center": [0, 0], "diameter": 9}, {"op": "text", "text": "SEE {note 3}", "at": [9, 9]}]})
    assert "SEE {note 3}" in _texts(d) and any("{note 3}" in w for w in d.warnings)


# ── what a dimension says beside its number ───────────────────────────────────


@pytest.mark.parametrize("given, printed", [
    ({"tolerance": "H7"}, "100 H7"), ({"tolerance": 0.1}, "100 ±0.1"), ({"tolerance": "0.1 / -0.1"}, "100 ±0.1"),
    ({"prefix": "Ø", "suffix": "THRU"}, "Ø100 THRU"), ({"prefix": "R"}, "R100"), ({"quantity": 4, "prefix": "Ø"}, "4x Ø100"),
    ({"quantity": 1}, "100"), ({"text": "<> TYP", "tolerance": 0.05}, "100 TYP ±0.05")])
def test_words_round_a_dimension(given, printed):
    d = build_drawing({"steps": [{"op": "rect", "corner": [0, 0], "size": [100, 50]},
                                 {"op": "dimension", "from": [0, 0], "to": [100, 0], "side": "bottom", **given}]})
    assert _texts(d) == [printed]


def test_two_limits_stand_one_above_the_other():
    d = build_drawing({"steps": [{"op": "rect", "corner": [0, 0], "size": [100, 50]},
                                 {"op": "dimension", "from": [0, 0], "to": [100, 0], "side": "bottom", "tolerance": [0, 0.1]},
                                 {"op": "dimension", "from": [0, 0], "to": [0, 50], "side": "left", "tolerance": [-0.05, -0.1]}]})
    one, other = d.doc.modelspace().query("DIMENSION")
    assert "\\S+0.1^ 0;" in one.dxf.text and "\\S-0.05^ -0.1;" in other.dxf.text
    # In the picture the upper limit is above the lower one, and both are smaller than the number.
    words = {t[0]: t[1:] for t in drawing_preview(d.doc)["texts"]}
    assert words["+0.1"][1] > words["0"][1] and words["+0.1"][3] < words["100"][3]


def test_an_angle_is_tolerated_in_degrees():
    d = build_drawing({"steps": [{"op": "polyline", "points": [[50, 0], [0, 0], [40, 30]]},
                                 {"op": "dimension", "type": "angular", "center": [0, 0], "from": [50, 0], "to": [40, 30], "tolerance": 1}]})
    assert _texts(d)[0].endswith("° ±1°")


def test_tolerances_that_make_no_sense():
    for wrong in ([1, 2, 3], True, ["a", "b"], {}):
        with pytest.raises(RecipeError, match="tolerance"):
            build_drawing({"steps": [{"op": "rect", "size": [9, 9]}, {"op": "dimension", "from": [0, 0], "to": [9, 0], "tolerance": wrong}]})


def test_a_dimension_reads_the_same_whichever_end_comes_first():
    def drawn(a, b):
        d = build_drawing({"steps": [{"op": "rect", "corner": [0, 0], "size": [40, 60]},
                                     {"op": "dimension", "from": a, "to": b, "side": "left"}]})
        return drawing_preview(d.doc)

    assert drawn([0, 60], [0, 0]) == drawn([0, 0], [0, 60])


# ── hatching ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("pattern", ["AR-CONC", "AR-SAND", "ANSI31", "EARTH"])
def test_a_pattern_prints_the_same_in_any_units_at_any_scale(pattern):
    on_paper = set()
    for units, mm in (("mm", 1), ("in", 25.4), ("ft", 304.8), ("m", 1000)):
        for ratio in (1, 10, 50):
            d = build_drawing({"units": units, "steps": [
                {"op": "rect", "corner": [0, 0], "size": [80 * ratio / mm, 50 * ratio / mm], "hatch": pattern},
                {"op": "sheet", "size": "A4", "scale": f"1:{ratio}"}]})
            line = d.doc.modelspace().query("HATCH").first.pattern.lines[0]
            on_paper.add(round(math.hypot(*line.offset) * mm / ratio, 2))
    assert max(on_paper) - min(on_paper) <= 0.02 and 0.5 < max(on_paper) < 15


def test_the_scale_concrete_used_to_need_changes_nothing():
    def hatched(**spec):
        return build_drawing({"steps": [{"op": "rect", "size": [1200, 900], "hatch": {"pattern": "AR-CONC", **spec}}, {"op": "sheet"}]})

    left_out, given = hatched(), hatched(scale=0.08)
    assert drawing_preview(left_out.doc) == drawing_preview(given.doc)
    assert left_out.warnings == [] and "leave it out" in given.warnings[0]


def test_a_hatched_drawing_is_the_same_every_time():
    """In another process too: an app that compares pictures must not find every sheet changed."""
    code = ("import json, hashlib; from cadvert.draw import *\n"
            "d = build_drawing({'steps': [{'op': 'rect', 'size': [90, 60], 'hatch': 'ANSI31'}, {'op': 'circle', 'center': [99, 0], 'diameter': 20,"
            " 'hatch': 'AR-CONC'}, {'op': 'dimension', 'from': [-45, -30], 'to': [45, -30], 'side': 'bottom'}, {'op': 'sheet', 'date': '2026-01-01'}]})\n"
            "print(hashlib.sha256(json.dumps([drawing_preview(d.doc), drawing_preview(d.doc)]).encode()).hexdigest())")
    seen = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                           env={**os.environ, "PYTHONHASHSEED": seed}).stdout for seed in ("1", "2")}
    assert len(seen) == 1 and len(seen.pop()) == 65


def test_words_on_a_hatch_stand_in_a_gap():
    def lines(*more):
        d = build_drawing({"text_height": 4, "steps": [{"op": "rect", "corner": [0, 0], "size": [100, 60], "hatch": "ANSI31"}, *more]})
        # Lines of the hatch through the middle of the words.
        return sum(1 for s in drawing_preview(d.doc)["strokes"] for p in s["p"] if len(p) == 4 and abs(p[0] - p[2]) > 1 and abs(p[1] - p[3]) > 1
                   and min(p[0], p[2]) < 50 < max(p[0], p[2]) and abs(p[1] + (p[3] - p[1]) * (50 - p[0]) / (p[2] - p[0]) - 30) < 1.5)

    assert lines() > 0 and lines({"op": "text", "text": "CONCRETE", "at": [50, 30], "align": "middle_center"}) == 0
    # Also where they stand half on it.
    d = build_drawing({"text_height": 4, "steps": [{"op": "rect", "corner": [0, 0], "size": [100, 60], "hatch": "ANSI31"},
                                                   {"op": "text", "text": "CONCRETE", "at": [100, 30], "align": "middle_center"}]})
    assert len(d.doc.modelspace().query("HATCH").first.paths) == 2


def test_a_footing_is_dashed_on_a_plan_and_solid_where_it_is_cut():
    def linetypes(name, **step):
        d = build_drawing({"name": name, "units": "ft", "steps": [{"op": "rect", "size": [20, 2], "layer": "FOUNDATION", **step}, {"op": "sheet"}]})
        line = d.doc.modelspace().query("LWPOLYLINE").first
        return d.doc.layers.get("FOUNDATION").dxf.linetype if line.dxf.linetype == "BYLAYER" else line.dxf.linetype

    assert linetypes("Foundation plan") == "HIDDEN"
    assert linetypes("SECTION A-A") == "Continuous" and linetypes("Foundation plan") == "HIDDEN"          # and one drawing leaves the next alone
    assert linetypes("Foundation plan", hatch="AR-CONC") == linetypes("SECTION A-A") == linetypes("Footing detail") == "Continuous"


# ── holes and slots ───────────────────────────────────────────────────────────


def test_a_slot_gets_its_centre_lines():
    d = build_drawing({"text_height": 3, "steps": [{"op": "slot", "center": [10, 0], "length": 40, "width": 10, "center_mark": True}]})
    lines = [(e.dxf.start, e.dxf.end) for e in d.doc.modelspace().query("LINE[layer=='CENTER']")]
    assert sorted((round(a.x + b.x) / 2, abs(a.x - b.x) > 40) for a, b in lines) == [(-5, False), (10, True), (25, False)]


def test_a_sunk_hole_gets_its_second_circle_and_says_so():
    hole = {"op": "circle", "center": [0, 0], "diameter": 6.6, "callout": True}
    row = {"pattern": {"type": "linear", "direction": [1, 0], "count": 4, "spacing": 40}}
    d = build_drawing({"steps": [{**hole, **row, "countersink": 13.2}]})
    assert sorted(e.dxf.radius for e in d.doc.modelspace().query("CIRCLE")) == [3.3] * 4 + [6.6] * 4
    assert _texts(d) == ["4x Ø6.6\nCSK Ø13.2 x 90°"]
    assert _texts(build_drawing({"steps": [{**hole, "counterbore": {"diameter": 11, "depth": 6.4}}]})) == ["Ø6.6\nCBORE Ø11 DEPTH 6.4"]
    assert _texts(build_drawing({"units": "in", "steps": [{**hole, "diameter": 0.25, "countersink": True}]})) == ["Ø0.25\nCSK Ø0.5 x 82°"]
    with pytest.raises(RecipeError, match="wider than the hole"):
        build_drawing({"steps": [{**hole, "countersink": 5}]})
