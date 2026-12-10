"""Drawings from JSON recipes (cadvert.draw): what they draw, how they fail, how they read back."""

import json
import math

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
        {"op": "dimension", "from": [400, 0], "to": [600, 0], "offset": 50, "text": "WALL <>"},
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
    with pytest.raises(RecipeError, match="too big for a A4"):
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
