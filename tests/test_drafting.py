"""What the drawer works out by itself: where dimensions and callouts go, how walls meet and what
stands in their openings, plan symbols, and what goes on a sheet."""
import io
import math

import pytest

pytest.importorskip("ezdxf")

from cadvert.build import RecipeError  # noqa: E402
from cadvert.draw import _extents, _text_box, build_drawing, drawing_preview  # noqa: E402
from cadvert.drafting import SYMBOLS, _before, feet_and_inches, spread  # noqa: E402
from cadvert.sheet import clear_of  # noqa: E402

PLATE = [{"op": "rect", "center": [0, 0], "size": [120, 80]}]


def draw(*steps, **recipe):
    d = build_drawing({**recipe, "steps": list(steps)})
    assert d.doc.audit().errors == []
    return d


def texts(d):
    """Every text on the drawing, those of dimensions included, and its box."""
    found = []
    for e in d.doc.modelspace():
        inside = [e] if e.dxftype() in ("TEXT", "MTEXT") else (
            d.doc.blocks.get(e.dxf.geometry).query("TEXT MTEXT") if e.dxftype() == "DIMENSION" else [])
        for t in inside:
            found.append((t.plain_text() if t.dxftype() == "MTEXT" else t.dxf.text, _text_box(t)))
    return found


def dimension_line(d, n):
    """Where the n-th dimension's line runs: its x or y."""
    return d.doc.modelspace().query("DIMENSION")[n].dxf.defpoint


# ── dimensions ────────────────────────────────────────────────────────────────


def test_dimensions_take_rows_of_their_own():
    d = draw(*PLATE,
             {"op": "dimension", "from": [-60, -40], "to": [60, -40], "side": "bottom"},
             {"op": "dimension", "from": [-50, -30], "to": [50, -30], "side": "bottom"},
             {"op": "dimension", "from": [60, -40], "to": [60, 40], "side": "right"})
    whole, between, up = (dimension_line(d, n) for n in range(3))
    assert whole.y < between.y < -40          # the shorter one nearer the plate
    assert up.x > 60
    assert d.warnings == []


def test_chain_measures_from_point_to_point_in_one_row():
    d = draw(*PLATE, {"op": "dimension", "type": "chain", "side": "top",
                      "points": [[-60, 40], [-50, 40], [50, 40], [60, 40]]})
    dims = d.doc.modelspace().query("DIMENSION")
    assert [round(e.get_measurement()) for e in dims] == [10, 100, 10]
    assert len({round(e.dxf.defpoint.y, 6) for e in dims}) == 1


def test_the_sign_before_a_round_dimension_is_printed_once():
    d = draw({"op": "circle", "center": [0, 0], "diameter": 40},
             {"op": "dimension", "type": "diameter", "center": [0, 0], "diameter": 40, "text": "4x Ø<>"},
             {"op": "dimension", "type": "radius", "center": [0, 0], "radius": 20, "text": "R<> TYP"},
             {"op": "dimension", "type": "diameter", "center": [0, 0], "diameter": 40, "angle": 90})
    assert [t for t, _ in texts(d)] == ["4x Ø40", "R20 TYP", "Ø40"]


def test_feet_and_inches():
    assert feet_and_inches(12.5) == "12'-6\""
    assert feet_and_inches(10) == "10'-0\""
    assert feet_and_inches(11.99999) == "12'-0\""
    d = draw({"op": "rect", "corner": [0, 0], "size": [12.5, 10]},
             {"op": "dimension", "from": [0, 0], "to": [12.5, 0]}, {"op": "sheet", "size": "letter"}, units="ft")
    assert "12'-6\"" in [t for t, _ in texts(d)]
    assert d.scale.endswith("= 1'-0\"")


# ── callouts ──────────────────────────────────────────────────────────────────


def test_callout_counts_the_holes_and_stays_clear():
    d = draw({"op": "rect", "center": [0, 0], "size": [120, 80]},
             {"op": "circle", "center": [-50, -30], "diameter": 6.6, "center_mark": True, "callout": True,
              "pattern": {"type": "linear", "direction": [1, 0], "count": 2, "spacing": 100,
                          "direction2": [0, 1], "count2": 2, "spacing2": 60}},
             {"op": "circle", "center": [0, 0], "diameter": 40, "callout": "<> THRU"},
             {"op": "dimension", "from": [-50, -30], "to": [50, -30], "side": "bottom"},
             {"op": "dimension", "from": [-60, -40], "to": [-60, 40], "side": "left"})
    found = dict(texts(d))
    assert "4x Ø6.6" in found and "40 THRU" in found
    assert d.warnings == []
    boxes = list(found.values())
    for i, a in enumerate(boxes):
        for b in boxes[i + 1:]:
            assert a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1]


def test_bolt_circle():
    d = draw({"op": "bolt_circle", "center": [0, 0], "diameter": 120, "count": 6, "hole": 14})
    holes = d.doc.modelspace().query("CIRCLE[layer=='OUTLINE']")
    assert len(holes) == 6 and all(math.isclose(math.hypot(h.dxf.center.x, h.dxf.center.y), 60) for h in holes)
    assert any("6x Ø14" in t and "Ø120 PCD" in t for t, _ in texts(d))


# ── buildings ─────────────────────────────────────────────────────────────────


def wall(**fields):
    return {"op": "wall", "points": [[0, 0], [4000, 0], [4000, 3000], [0, 3000]], "closed": True,
            "justify": "right", "thickness": 200, **fields}


def test_openings_cut_the_wall_and_draw_what_stands_in_it():
    d = draw(wall(openings=[{"type": "door", "segment": 1, "at": 1000, "width": 900},
                            {"type": "window", "segment": 3, "at": 2000, "width": 1500}]))
    assert d.steps[0]["extents"] == [-200, -200, 4200, 3200]
    msp = d.doc.modelspace()
    assert len(msp.query("LWPOLYLINE[layer=='WALLS']")) == 2       # two pieces of wall left
    arc = msp.query("ARC[layer=='DOORS']")[0]
    assert math.isclose(arc.dxf.radius, 900, rel_tol=1e-3)
    assert arc.dxf.center.y >= 0                                  # swings into the room (left of the walk)
    assert len(msp.query("*[layer=='WINDOWS']")) >= 3


@pytest.mark.parametrize("opening, words", [
    ({"type": "door", "at": 200, "width": 900}, "middle of the opening"),
    ({"type": "hatch", "at": 900, "width": 900}, "must be one of"),
    ({"type": "door", "segment": 9, "at": 900, "width": 900}, "1 to 4"),
    ({"type": "door", "at": 900, "wide": 900}, "unknown field"),
])
def test_bad_openings_say_what_is_wrong(opening, words):
    with pytest.raises(RecipeError, match="opening 1") as e:
        draw(wall(openings=[opening]))
    assert words in str(e.value) and e.value.step == 1


def test_walls_that_meet_join_into_one_outline():
    d = draw({"op": "wall", "points": [[0, 0], [5000, 0]], "thickness": 200},
             {"op": "wall", "points": [[2500, 0], [2500, 3000]], "thickness": 100})
    # Nothing is drawn across the joint: the inner face is broken where the second wall starts.
    for e in d.doc.modelspace().query("LWPOLYLINE LINE"):
        if e.dxf.layer != "WALLS":
            continue
        pts = [p[:2] for p in e.get_points()] if e.dxftype() == "LWPOLYLINE" else [e.dxf.start[:2], e.dxf.end[:2]]
        if e.dxftype() == "LWPOLYLINE" and e.closed:
            pts = pts + pts[:1]
        for (ax, ay), (bx, by) in zip(pts, pts[1:]):
            assert not (math.isclose(ay, 100) and math.isclose(by, 100) and min(ax, bx) < 2499 and max(ax, bx) > 2501)


@pytest.mark.parametrize("name", SYMBOLS)
def test_every_symbol_draws_at_its_size(name):
    width, depth, *_ = SYMBOLS[name]
    d = draw({"op": "symbol", "name": name, "at": [0, 0]})
    x0, y0, x1, y1 = d.steps[0]["extents"]
    assert width * 0.9 <= x1 - x0 <= width * 1.15 and depth * 0.85 <= y1 - y0 <= depth * 2.2
    inches = draw({"op": "symbol", "name": name, "at": [0, 0]}, units="in")
    a, _, b, _ = inches.steps[0]["extents"]
    assert math.isclose((b - a) * 25.4, x1 - x0, rel_tol=1e-2)


def test_a_symbol_turns_with_its_back_on_the_point():
    d = draw({"op": "symbol", "name": "bed_single", "at": [0, 500], "angle": 90})     # wall on its left
    assert d.steps[0]["extents"] == pytest.approx([0, 50, 2000, 950])


# ── sheets ────────────────────────────────────────────────────────────────────


def inside(box, frame):
    return box[0] >= frame[0] and box[1] >= frame[1] and box[2] <= frame[2] and box[3] <= frame[3]


def test_everything_on_a_sheet_lies_inside_it_and_apart():
    d = draw(*PLATE,
             {"op": "section_line", "from": [0, -45], "to": [0, 45], "label": "A", "looking": "left"},
             {"op": "rect", "corner": [140, -40], "size": [20, 80], "hatch": "ANSI31", "id": "section"},
             {"op": "view_title", "text": "FRONT VIEW", "under": [0, 0]},
             {"op": "view_title", "text": "SECTION A-A", "under": "section"},
             {"op": "dimension", "from": [-60, -40], "to": [60, -40], "side": "bottom"},
             {"op": "notes", "items": ["REMOVE BURRS", "A long note that has to be broken over several lines " * 4]},
             {"op": "table", "title": "HOLES", "columns": ["NO.", "SIZE"], "rows": [["1", "6.6"], ["2", "40"]]},
             {"op": "scale_bar"}, {"op": "north_arrow"},
             {"op": "sheet", "size": "A3", "title": "Plate", "material": "Steel", "checked_by": "AB"})
    assert d.scale == "1:1" and d.warnings == []
    x0, y0, x1, y1 = d.sheet_box
    assert math.isclose(x1 - x0, 420) and math.isclose(y1 - y0, 297)
    assert d.extents == pytest.approx(d.sheet_box)
    found = texts(d)
    assert all(inside(box, d.sheet_box) for _, box in found)
    tops = {t: box[3] for t, box in found if t in ("FRONT VIEW", "SECTION A-A")}
    assert math.isclose(*tops.values(), abs_tol=1)                 # side by side, so level
    words = " ".join(t for t, _ in found)
    for expected in ("NOTES", "REMOVE BURRS", "HOLES", "SCALE 1:1", "Steel", "AB", "Plate"):
        assert expected in words
    for i, (a_text, a) in enumerate(found):
        for b_text, b in found[i + 1:]:
            assert (a[2] <= b[0] + .2 or b[2] <= a[0] + .2 or a[3] <= b[1] + .2 or b[3] <= a[1] + .2), (a_text, b_text)


def test_a_scale_is_chosen_that_leaves_room_for_the_notes():
    plain = [{"op": "rect", "corner": [0, 0], "size": [360, 200]}, {"op": "sheet", "size": "A3"}]
    many = {"op": "notes", "items": [f"NOTE {n}" for n in range(16)]}
    assert draw(*plain).scale == "1:1"
    assert draw(many, *plain).scale == "1:2"


def clear_of_each_other(d):
    found = texts(d)
    for i, (a_text, a) in enumerate(found):
        for b_text, b in found[i + 1:]:
            assert (a[2] <= b[0] + .3 or b[2] <= a[0] + .3 or a[3] <= b[1] + .3 or b[3] <= a[1] + .3), (a_text, b_text)


def test_titled_views_move_apart_to_make_room():
    views = [{"op": "rect", "id": "front", "corner": [0, 0], "size": [60, 60]},
             {"op": "circle", "center": [20, -35], "diameter": 6, "center_mark": True, "callout": True},
             {"op": "rect", "id": "plan", "corner": [0, -55], "size": [60, 40]},
             {"op": "rect", "id": "side", "corner": [75, 0], "size": [40, 60]},
             {"op": "dimension", "from": [0, 0], "to": [60, 0], "side": "bottom"},
             {"op": "dimension", "from": [60, 0], "to": [60, 60], "side": "right"},
             {"op": "dimension", "from": [75, 0], "to": [75, 60], "side": "left"},
             {"op": "dimension", "from": [0, -55], "to": [60, -55], "side": "bottom"}]
    titles = [{"op": "view_title", "text": t, "under": i} for t, i in
              (("FRONT", "front"), ("PLAN", "plan"), ("SIDE", "side"))]
    sheet = {"op": "sheet", "size": "A3"}

    d = draw(*views, *titles, sheet)
    front, hole, plan, side = (d.steps[k]["extents"] for k in range(4))
    assert len(d.moved) == 2 and d.warnings == []
    clear_of_each_other(d)
    assert front[1] - plan[3] > 25 and side[0] - front[2] > 25
    assert (front[0], front[1]) == (plan[0], side[1])                     # still in line
    assert front[2] - front[0] == plan[2] - plan[0] == 60                 # and nothing stretched
    assert math.isclose(hole[1] - plan[1], 17 - min(1.2, 1.5), abs_tol=.4)  # the hole went with its view
    assert [round(e.get_measurement()) for e in d.doc.modelspace().query("DIMENSION")] == [60, 60, 60, 60]

    # Only titled views are separate drawings: a house and its garage stay where they are.
    assert draw(*views, sheet).moved == []
    # So do views with a distance between them given.
    across = {"op": "dimension", "from": [60, 0], "to": [75, 0], "side": "top"}
    assert not any("right of" in m for m in draw(*views, across, *titles, sheet).moved)


def test_radii_about_one_centre_get_labels_of_their_own():
    d = draw({"op": "polyline", "closed": True, "points": [
                 [0, 0], [50, 0], {"to": [60, 10], "through": [57.0711, 2.9289]}, [60, 60], [55, 60], [55, 10],
                 {"to": [50, 5], "through": [53.5355, 6.4645]}, [0, 5]]},
             {"op": "dimension", "type": "radius", "center": [50, 10], "radius": 5},
             {"op": "dimension", "type": "radius", "center": [50, 10], "radius": 10})
    clear_of_each_other(d)
    for e in d.doc.modelspace().query("DIMENSION"):       # each points at its own arc, not a straight edge
        x, y = e.dxf.defpoint4.x - 50, e.dxf.defpoint4.y - 10
        assert x > 0 and y < 0


def test_labels_are_kept_clear_of_what_the_trial_found():
    tagged = draw(wall(openings=[{"type": "door", "at": 2000, "width": 900, "label": "D1"},
                                 {"type": "window", "segment": 3, "at": 2000, "width": 900, "label": "W1"}]),
                  {"op": "text", "style": "label", "text": "MASTER BEDROOM 1\n4.0 x 3.0 m", "at": [2000, 1800], "align": "middle_center"},
                  {"op": "dimension", "type": "chain", "points": [[0, 0], [1550, 0], [2450, 0], [4000, 0]], "side": "bottom"},
                  {"op": "table", "title": "DOOR AND WINDOW SCHEDULE", "columns": ["NO.", "W"], "rows": [["D1", "900"]]},
                  {"op": "notes", "items": ["ONE", "TWO", "THREE"]}, {"op": "scale_bar"},
                  {"op": "sheet", "size": "A4", "orientation": "portrait"})
    clear_of_each_other(tagged)
    x0, y0, x1, y1 = tagged.sheet_box
    edge = (x1 - x0) * 10 / 210                           # the frame stands 10 mm in
    schedule = next(box for t, box in texts(tagged) if t.startswith("DOOR AND"))
    assert schedule[2] < x1 - edge
    name = next(e for e in tagged.doc.modelspace().query("MTEXT") if "MASTER" in e.text)
    assert name.dxf.width > 10 * name.dxf.char_height     # wide enough to stay on one line


def test_a_hatch_leaves_a_gap_behind_a_label():
    d = draw({"op": "rect", "corner": [0, 0], "size": [10, 12], "hatch": "ANSI31"},
             {"op": "text", "style": "label", "text": "HOUSE", "at": [5, 6], "align": "middle_center"}, units="m")
    lines = [line for s in drawing_preview(d.doc)["strokes"] for line in s["p"]]
    slanted = [p for p in lines if len(p) == 4 and abs(p[0] - p[2]) > .01 and abs(p[1] - p[3]) > .01]
    assert len(slanted) > 20
    for ax, ay, bx, by in slanted:
        for t in (0, .25, .5, .75, 1):
            assert math.hypot(ax + (bx - ax) * t - 5, ay + (by - ay) * t - 6) > .2


ROOM = {"op": "wall", "id": "walls", "points": [[0, 0], [4000, 0], [4000, 3500], [0, 3500]], "closed": True,
        "thickness": 150, "justify": "right"}


def measured(d, horizontal=None):
    """Each linear dimension as (height or position of its line, what it measures)."""
    found = []
    for e in d.doc.modelspace().query("DIMENSION"):
        flat = abs(e.dxf.get("angle", 0)) < 1
        if horizontal in (None, flat):
            found.append((e.dxf.defpoint.y if flat else e.dxf.defpoint.x, round(e.get_measurement())))
    return found


def test_openings_stand_at_a_point_on_the_drawing():
    # The third stretch runs right to left; the point says where the window is all the same.
    openings = [{"type": "window", "at": [1800, 3500], "width": 1200}, {"type": "door", "at": [4075, 900], "width": 800}]
    by_point = draw({**ROOM, "openings": openings})
    by_distance = draw({**ROOM, "openings": [{**openings[0], "segment": 3, "at": 2200},
                                             {**openings[1], "segment": 2, "at": 900}]})
    assert by_point.steps[0] == by_distance.steps[0]
    lines = [drawing_preview(d.doc)["strokes"] for d in (by_point, by_distance)]
    assert lines[0] == lines[1]
    with pytest.raises(RecipeError, match="isn't on this wall"):
        draw({**ROOM, "openings": [{"type": "door", "at": [2000, 1500], "width": 800}]})


def test_a_chain_along_a_wall_measures_the_wall_as_drawn():
    walls = {**ROOM, "openings": [{"type": "window", "at": [1800, 3500], "width": 1200},
                                  {"type": "door", "at": [3300, 0], "width": 900}]}
    chain = {"op": "dimension", "type": "chain", "along": "walls"}
    assert [v for _, v in measured(draw(walls, {**chain, "side": "top"}))] == [1200, 1200, 1600]
    assert [v for _, v in measured(draw(walls, {**chain, "side": "bottom"}))] == [2850, 900, 250]
    assert [v for _, v in measured(draw(walls, {**chain, "side": "left"}))] == [3500]
    # Drawn the other way round, and one corner cut out: the same wall, both of the stretches at the top.
    ell = {**ROOM, "points": [[0, 0], [0, 3500], [2500, 3500], [2500, 2000], [4000, 2000], [4000, 0]], "justify": "left",
           "openings": [{"type": "window", "at": [1000, 3500], "width": 1000}]}
    assert [v for _, v in measured(draw(ell, {**chain, "side": "top"}))] == [500, 1000, 1000, 1500]
    with pytest.raises(RecipeError, match="no wall has the"):
        draw(walls, {**chain, "along": "house", "side": "top"})
    with pytest.raises(RecipeError, match="finds its own points"):
        draw(walls, {**chain, "side": "top", "points": [[0, 0], [1, 0]]})


def test_the_overall_size_goes_outside_the_chain():
    d = draw({"op": "rect", "corner": [0, 0], "size": [180, 30]},
             {"op": "dimension", "from": [0, 0], "to": [180, 0], "side": "bottom"},
             {"op": "dimension", "type": "chain", "points": [[0, 0], [40, 0], [140, 0], [180, 0]], "side": "bottom"})
    rows = measured(d)
    overall = next(y for y, v in rows if v == 180)
    assert all(y > overall for y, v in rows if v != 180)


def test_a_centre_line_stays_out_of_the_numbers():
    d = draw({"op": "rect", "corner": [0, 0], "size": [180, 30]},
             {"op": "line", "from": [-8, 15], "to": [188, 15], "layer": "CENTERLINE"},
             {"op": "dimension", "from": [180, 0], "to": [180, 30], "side": "right", "text": "Ø<>"},
             {"op": "dimension", "from": [0, 0], "to": [0, 30], "side": "left"}, {"op": "sheet", "size": "A3"})
    for text, (x0, y0, x1, y1) in texts(d):
        if "30" in text:
            assert x0 > 188 or x1 < -8


def test_layers_look_as_their_names_say():
    d = draw({"op": "line", "from": [0, 0], "to": [10, 0], "layer": "CENTER"},
             {"op": "line", "from": [0, 5], "to": [10, 5], "layer": "HIDDEN LINES"},
             {"op": "line", "from": [0, 9], "to": [10, 9], "layer": "Walls"},
             layers=[{"name": "HIDDEN LINES", "color": 3}])
    layers = d.doc.layers
    assert layers.get("CENTER").dxf.color == 1 and layers.get("CENTER").dxf.linetype.upper() == "CENTER"
    assert layers.get("HIDDEN LINES").dxf.color == 3          # the recipe's, with the usual line
    assert layers.get("HIDDEN LINES").dxf.linetype.upper() != "CONTINUOUS"
    assert layers.get("Walls").dxf.lineweight > layers.get("CENTER").dxf.lineweight


def test_picture_of_a_drawing():
    image = pytest.importorskip("PIL.Image")
    from cadvert.raster import drawing_png

    d = draw(*PLATE, {"op": "sheet", "size": "A4"})
    picture = image.open(io.BytesIO(drawing_png(drawing_preview(d.doc), max_px=800))).convert("L")
    assert max(picture.size) <= 800 and picture.size[0] > picture.size[1]
    low, high = picture.getextrema()
    assert low < 60 and high > 250                             # dark lines on white


# ── marks, levels and grid lines ──────────────────────────────────────────────

HOUSE = [{"op": "rect", "corner": [0, 0], "size": [9000, 6000], "id": "house"}]
ROWS = [{"op": "dimension", "from": [0, 0], "to": [9000, 0], "side": "bottom"},
        {"op": "dimension", "from": [0, 0], "to": [4000, 0], "side": "bottom"}]


def rings(d):
    return [e for e in d.doc.modelspace().query("CIRCLE") if e.dxf.layer == "SYMBOLS"]


def where(d, text):
    """The middle of the one text that reads so."""
    [box] = [b for t, b in texts(d) if t == text]
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def test_many_polylines_in_one_step():
    d = draw({"op": "lines", "lines": [[[0, 0], [10, 0]], [[0, 5], [10, 5], [10, 9]]], "layer": "SIDING"})
    assert [len(e) for e in d.doc.modelspace().query("LWPOLYLINE")] == [2, 3]
    with pytest.raises(RecipeError, match=r"lines"):
        draw({"op": "lines", "lines": [[[0, 0]]]})


def test_the_bubble_of_a_grid_line_stands_outside_the_dimensions():
    d = draw(*HOUSE, *ROWS, {"op": "grid_line", "from": [4000, 5900], "to": [4000, 100], "label": "2"})
    x, y = where(d, "2")
    assert x == pytest.approx(4000, abs=1)
    assert y < min(e.dxf.defpoint.y for e in d.doc.modelspace().query("DIMENSION"))
    [line] = [e for e in d.doc.modelspace().query("LINE") if e.dxf.layer == "GRID"]
    assert max(line.dxf.start.y, line.dxf.end.y) > 6000        # it runs out past the far wall


def test_a_section_on_another_sheet_is_marked_at_its_two_ends():
    cut = {"op": "section_line", "from": [3000, 0], "to": [3000, 6000], "label": "A", "looking": "left", "sheet": "A-301"}
    d = draw(*HOUSE, *ROWS, cut)
    assert [t for t, _ in texts(d)].count("A-301") == 2
    low, high = sorted(e.dxf.center.y for e in rings(d))
    assert low < min(e.dxf.defpoint.y for e in d.doc.modelspace().query("DIMENSION")) and high > 6000
    thick = [e for e in d.doc.modelspace().query("LINE") if e.dxf.layer == "SECTION"]
    assert not any(min(e.dxf.start.y, e.dxf.end.y) < 3000 < max(e.dxf.start.y, e.dxf.end.y) for e in thick)
    assert len(thick) == 3                     # across the dimensions below, only both ends of it
    with pytest.raises(RecipeError, match="sheet"):
        draw(*HOUSE, {**cut, "sheet": "A-301 AND MORE"})


def test_elevation_marks_stand_where_you_look_from():
    d = draw(*HOUSE, *ROWS, *({"op": "elevation_mark", "looking": way, "label": str(n), "sheet": "A-201"}
                              for n, way in enumerate(("up", "left", "down", "right"), 1)))
    south, east, north, west = (where(d, str(n)) for n in range(1, 5))
    assert south[1] < min(e.dxf.defpoint.y for e in d.doc.modelspace().query("DIMENSION"))
    assert east[0] > 9000 and north[1] > 6000 and west[0] < 0
    with pytest.raises(RecipeError, match="looking"):
        draw(*HOUSE, {"op": "elevation_mark", "label": "1"})


def test_a_detail_is_ringed_and_named():
    d = draw(*HOUSE, {"op": "detail_mark", "center": [9000, 6000], "diameter": 900, "label": "3", "sheet": "A-501"},
             {"op": "detail_mark", "center": [0, 0], "size": [1200, 800], "label": "4"})
    ring = [e for e in d.doc.modelspace() if e.dxf.layer == "SECTION"]
    assert [e.dxftype() for e in ring] == ["CIRCLE", "LWPOLYLINE"]
    assert math.dist(where(d, "3"), (9000, 6000)) > 450
    assert "A-501" in [t for t, _ in texts(d)]
    with pytest.raises(RecipeError, match="size.*diameter"):
        draw(*HOUSE, {"op": "detail_mark", "center": [0, 0], "size": [12, 8], "diameter": 9})


@pytest.mark.parametrize("units, k, shown", [
    ("mm", 1000, ["±0.000  GROUND", "+2.700  FLOOR"]), ("m", 1, ["±0.000  GROUND", "+2.700  FLOOR"]),
    ("ft", 10 / 2.7, ["0'-0\"  GROUND", "+10'-0\"  FLOOR"])])
def test_levels_in_the_units_people_use(units, k, shown):
    d = draw({"op": "rect", "corner": [0, 0], "size": [8 * k, 5 * k]},
             {"op": "level_mark", "at": [8 * k, 0], "text": "GROUND"},
             {"op": "level_mark", "at": [8 * k, 2.7 * k], "text": "FLOOR"}, units=units)
    assert [t for t, _ in texts(d)] == shown


def test_levels_too_close_for_their_words_move_apart():
    d = draw(*HOUSE, *({"op": "level_mark", "at": [9000, y], "text": name} for y, name in ((0, "FLOOR"), (-150, "GROUND"))),
             {"op": "level_mark", "at": [0, 2400], "side": "left", "text": "EAVES", "value": "+2.400 m"})
    (floor, ground, eaves) = (next(b for t, b in texts(d) if w in t) for w in ("FLOOR", "GROUND", "EAVES"))
    assert ground[3] <= floor[1] and floor[0] > 9000
    assert eaves[2] < 0 and any(t == "+2.400 m  EAVES" for t, _ in texts(d))


def test_the_ground_line_does_not_push_dimensions_away():
    ground = {"op": "line", "from": [-9000, 0], "to": [18000, 0], "layer": "GROUND"}
    rest = [{"op": "dimension", "from": [9000, 0], "to": [9000, 6000], "side": "right"}, {"op": "sheet", "size": "A3", "scale": "1:100"}]
    assert dimension_line(draw(*HOUSE, ground, *rest), 0).x == pytest.approx(dimension_line(draw(*HOUSE, *rest), 0).x)


# ── numbers and labels kept apart ─────────────────────────────────────────────


def test_a_number_slides_out_of_a_line_that_crosses_it():
    d = draw(*HOUSE, {"op": "dimension", "from": [0, 0], "to": [9000, 0], "side": "bottom"},
             {"op": "dimension", "type": "chain", "side": "bottom", "points": [[0, 0], [4500, 0], [9000, 0]]},
             {"op": "dimension", "type": "chain", "side": "bottom", "points": [[0, 0], [2250, 0], [9000, 0]]})
    for dim in d.doc.modelspace().query("DIMENSION"):
        for text in d.doc.blocks.get(dim.dxf.geometry).query("MTEXT"):
            x0, y0, x1, y1 = _text_box(text)
            for other in d.doc.modelspace().query("DIMENSION"):
                for line in d.doc.blocks.get(other.dxf.geometry).query("LINE"):
                    a, b = line.dxf.start, line.dxf.end
                    if abs(a.x - b.x) < 1e-6:
                        assert not (x0 < a.x < x1 and min(a.y, b.y) < y1 and max(a.y, b.y) > y0)


def test_a_number_slides_out_of_a_label():
    steps = [*HOUSE, {"op": "dimension", "from": [0, 0], "to": [9000, 0], "side": "bottom"}]
    [(_, box)] = texts(draw(*steps))
    d = draw(*steps, {"op": "text", "text": "W1", "at": [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2], "align": "middle_center"})
    assert d.warnings == []


def test_chains_over_the_same_length_keep_the_order_given():
    openings = {"op": "dimension", "type": "chain", "side": "right", "points": [[9000, 0], [9000, 500], [9000, 6000]]}
    walls = {"op": "dimension", "type": "chain", "side": "right", "points": [[9000, 0], [9000, 3000], [9000, 6000]]}
    for first, second in ((openings, walls), (walls, openings)):
        d = draw(*HOUSE, {"op": "dimension", "from": [9000, 0], "to": [9000, 6000], "side": "right"}, first, second)
        whole, a, _, b, _ = (dimension_line(d, n).x for n in range(5))
        assert a < b < whole


# ── buildings ─────────────────────────────────────────────────────────────────


def test_buildings_have_ticks_and_whole_millimetres():
    steps = [*HOUSE, {"op": "dimension", "from": [0, 0], "to": [1234.56, 0], "side": "bottom"},
             {"op": "dimension", "type": "aligned", "from": [0, 0], "to": [300, 400.4], "offset": 0}]
    d = build_drawing({"steps": steps}, building=True)
    assert {e.dxf.dimstyle for e in d.doc.modelspace().query("DIMENSION")} == {"CADVERT-TICKS"}
    assert [t for t, _ in texts(d)] == ["1235", "500"]
    assert [t for t, _ in texts(draw(*steps))] == ["1234.56", "500.32"]


def test_many_steps_only_for_those_who_ask():
    many = {"steps": [{"op": "line", "from": [0, n], "to": [9, n]} for n in range(301)]}
    with pytest.raises(RecipeError, match="300"):
        build_drawing(many)
    assert len(build_drawing(many, max_steps=400).doc.modelspace()) == 301


# ── parts lists ───────────────────────────────────────────────────────────────


def balloons(*more, **leader):
    d = draw(*PLATE, {"op": "leader", "at": [40, 0], "text": "2", **leader}, *more, {"op": "sheet", "size": "A4"})
    return len(d.doc.modelspace().query("CIRCLE[layer!='TITLE']"))


def test_item_numbers_get_balloons():
    parts = {"op": "table", "columns": ["ITEM", "PART"], "rows": [["1", "PLATE"], ["2", "LID"]]}
    assert balloons(balloon=True) == balloons(parts) == 1
    assert balloons() == balloons(parts, balloon=False) == 0


# ── sheets ────────────────────────────────────────────────────────────────────


def test_a_view_title_with_its_number():
    d = draw(*HOUSE, {"op": "view_title", "text": "SOUTH ELEVATION", "number": "12", "under": "house"}, {"op": "sheet", "size": "A3"})
    one, title = where(d, "12"), where(d, "SOUTH ELEVATION")
    assert one[0] < title[0] and title[1] < 0


def test_views_with_titles_are_not_taken_for_one():
    side = {"op": "rect", "corner": [9300, 0], "size": [6000, 6000], "id": "side"}
    d = draw(*HOUSE, side, {"op": "view_title", "text": "SOUTH ELEVATION", "under": "house"},
             {"op": "view_title", "text": "EAST ELEVATION", "under": "side"}, {"op": "sheet", "size": "A3"})
    a, b = (next(box for t, box in texts(d) if t == f"{w} ELEVATION") for w in ("SOUTH", "EAST"))
    assert a[2] < b[0]
    assert not [w for w in d.warnings if "printed over" in w]


def test_the_title_block_of_an_architect():
    fields = {"size": "A3", "title_block": "strip", "company": "NORTH SHORE BUILDING DESIGN", "project": "CABIN",
              "address": "12 SHORE ROAD\nLAKESIDE", "title": "GROUND FLOOR PLAN", "number": "A-101", "page": "3 of 9"}
    d = draw(*HOUSE, {"op": "sheet", **fields})
    words = " ".join(t for t, _ in texts(d))
    assert all(w in words for w in ("A-101", "CABIN", "12 SHORE ROAD", "3 OF 9"))
    x1 = d.sheet_box[2]
    strip = [b for t, b in texts(d) if t == "A-101"][0]
    assert strip[0] > x1 - (x1 - d.sheet_box[0]) * .16
    with pytest.raises(RecipeError, match="title_block"):
        draw(*HOUSE, {"op": "sheet", "title_block": "left"})


def test_a_sheet_of_tables_only_runs_in_columns():
    table = {"op": "table", "columns": ["MARK", "WHERE"], "rows": [[f"D{n}", "HALL"] for n in range(1, 31)]}
    d = draw({**table, "title": "DOORS"}, {**table, "title": "WINDOWS"}, {"op": "sheet", "size": "A3"})
    doors, windows = (next(b for t, b in texts(d) if t == w) for w in ("DOORS", "WINDOWS"))
    assert doors[3] == pytest.approx(windows[3], rel=1e-3) and windows[0] > doors[2]
    assert d.fits and d.warnings == []


def test_scales_written_the_american_way():
    house = {"op": "rect", "size": [40, 24]}
    for written in ('1/4" = 1\'-0"', "1:48"):
        assert draw(house, {"op": "sheet", "size": "ARCH D", "scale": written}, units="ft").scale == '1/4" = 1\'-0"'


# ── keeping words and lines apart ─────────────────────────────────────────────


def overlap(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def box_of(d, text):
    (found,) = [b for t, b in texts(d) if t == text]
    return found


def apart(d):
    """The words on a drawing that aren't printed over one another."""
    found = texts(d)
    return all(not overlap(a, b) for k, (_, a) in enumerate(found) for _, b in found[k + 1:])


def test_a_number_too_wide_for_its_place_stands_beside_it():
    d = draw({"op": "rect", "corner": [0, 0], "size": [60, 3]}, {"op": "dimension", "from": [0, 0], "to": [0, 3], "side": "left", "tolerance": 0.05},
             {"op": "sheet", "size": "A4", "scale": "1:1"})
    (_, box), = [(t, b) for t, b in texts(d) if t == "3 ±0.05"]
    assert box[1] > 3 or box[3] < 0                                    # not between its own arrows
    assert d.warnings == [] or all("running through" not in w for w in d.warnings)


def test_short_neighbours_in_a_chain_stand_clear_of_each_other():
    d = draw({"op": "rect", "corner": [0, 0], "size": [5000, 2000]},
             {"op": "dimension", "type": "chain", "points": [[0, 0], [600, 0], [1000, 0], [1400, 0], [5000, 0]], "side": "bottom"},
             {"op": "sheet", "size": "A4", "scale": "1:75"})
    assert {"600", "400", "3600"} <= {t for t, _ in texts(d)} and apart(d)


def test_sizes_too_small_for_the_scale_are_called_that():
    points = [[0, 0], *([x, 0] for x in range(0, 401, 20)), [5000, 0]]
    d = draw({"op": "rect", "corner": [0, 0], "size": [5000, 2000]}, {"op": "dimension", "type": "chain", "points": points, "side": "bottom"},
             {"op": "sheet", "size": "A4", "scale": "1:50"})
    assert any("too small to print side by side at 1:50: use a larger scale" in w for w in d.warnings)
    assert not any("move one of them" in w for w in d.warnings)


def test_balloons_line_up_beside_their_view():
    items = [{"op": "leader", "at": at, "text": str(n), "balloon": True} for n, at in enumerate([(20, 30), (40, 42), (60, 35), (80, 50)], 1)]
    d = draw({"op": "rect", "corner": [0, 0], "size": [100, 60]}, *items, {"op": "view_title", "text": "ASSEMBLY"}, {"op": "sheet", "size": "A3"})
    rings = [e.dxf.center for e in d.doc.modelspace().query("CIRCLE[layer!='TITLE']")]
    assert len(rings) == 4 and (len({round(c.x, 3) for c in rings}) == 1 or len({round(c.y, 3) for c in rings}) == 1)
    assert all(not (0 < c.x < 100 and 0 < c.y < 60) for c in rings) and apart(d) and d.warnings == []


def test_a_leader_goes_to_the_side_it_is_told():
    for side, beyond in (("left", lambda b: b[2] < 30), ("right", lambda b: b[0] > 30), ("top", lambda b: b[1] > 20), ("bottom", lambda b: b[3] < 20)):
        d = draw({"op": "rect", "corner": [0, 0], "size": [60, 40]}, {"op": "leader", "at": [30, 20], "text": "WELD", "side": side})
        assert beyond(box_of(d, "WELD"))
    for wrong in ({"side": "up above"}, {"side": "left", "points": [[0, 0], [5, 5]]}):
        with pytest.raises(RecipeError, match="side"):
            draw(*PLATE, {"op": "leader", "text": "WELD", **({} if "points" in wrong else {"at": [0, 0]}), **wrong})


def test_a_leader_leaves_a_slanting_line_at_an_angle():
    d = draw({"op": "line", "from": [0, 0], "to": [100, 100]}, {"op": "leader", "at": [50, 50], "text": "ROOF"})
    line = next(e for e in d.doc.modelspace().query("LINE[layer=='DIMENSIONS']") if 50 in (round(e.dxf.start.x), round(e.dxf.end.x)))
    way = math.degrees(math.atan2(line.dxf.end.y - line.dxf.start.y, line.dxf.end.x - line.dxf.start.x))
    assert 25 < (way - 45) % 180 < 155


def test_leaders_that_cross_and_words_with_a_line_through_them_are_reported():
    d = draw(*PLATE, {"op": "leader", "points": [[-30, 0], [30, 30]], "text": "ONE"}, {"op": "leader", "points": [[-30, 30], [30, 0]], "text": "TWO"})
    assert any("Step 2 (leader) and Step 3 (leader) cross" in w for w in d.warnings)
    d = draw(*PLATE, {"op": "text", "text": "ACROSS THE EDGE", "at": [60, 0], "align": "middle_center"})
    assert any('"ACROSS THE EDGE" has Step 1 (rect) running through it' in w for w in d.warnings)


def test_a_dimension_keeps_clear_of_its_whole_view_unless_told():
    parts = [{"op": "rect", "id": "low", "corner": [0, 0], "size": [100, 20]}, {"op": "rect", "id": "boss", "corner": [0, 20], "size": [40, 30]},
             {"op": "rect", "id": "rib", "corner": [60, 20], "size": [10, 10]}]
    def height(**around):
        d = draw(*parts, {"op": "view_title", "text": "SIDE", "id": "side"}, {"op": "dimension", "from": [60, 30], "to": [70, 30], "side": "top", **around},
                 {"op": "sheet", "size": "A3", "scale": "1:1"})
        return dimension_line(d, 0).y

    assert height() > 50 and height(around=["boss", "rib"]) > 50 and height(around="SIDE") > 50
    assert 30 < height(around=["low", "rib"]) < 50
    with pytest.raises(RecipeError, match="nothing"):
        height(around=["nothing"])


def test_titles_stay_under_their_own_views():
    views = [{"op": "rect", "id": n, "corner": [0, y], "size": [200, 40]} for n, y in (("a", 100), ("b", 50), ("c", 0))]
    titles = [{"op": "view_title", "text": f"VIEW {n.upper()}", "under": n} for n in "abc"]
    dims = [{"op": "dimension", "from": [0, y], "to": [200, y], "side": "bottom", "around": n} for n, y in (("a", 100), ("b", 50), ("c", 0))]
    d = draw(*views, *dims, *titles, {"op": "sheet", "size": "A3"})
    boxes = sorted((b for b in shapes(d)), key=lambda b: -b[1])
    for (_, low, *_), n, below in zip(boxes, "ABC", [*boxes[1:], None]):
        title = box_of(d, f"VIEW {n}")
        assert title[3] < low and (below is None or title[1] > below[3])
    assert apart(d) and d.warnings == []


def shapes(d):
    """The boxes of the rectangles a recipe drew."""
    found = []
    for e in d.doc.modelspace().query("LWPOLYLINE[layer=='OUTLINE']"):
        xs, ys = [p[0] for p in e.get_points()], [p[1] for p in e.get_points()]
        found.append((min(xs), min(ys), max(xs), max(ys)))
    return found


def test_the_bubble_of_a_boxed_detail_stands_close_to_its_box():
    d = draw({"op": "rect", "corner": [0, 0], "size": [9000, 5000]}, {"op": "detail_mark", "center": [8000, 500], "size": [1600, 1200], "label": "3", "sheet": "A-501"},
             {"op": "sheet", "size": "A3"})
    bubble = max(d.doc.modelspace().query("CIRCLE"), key=lambda e: e.dxf.radius)
    def away(p):
        return math.dist(p.vec2, bubble.dxf.center.vec2)

    ends = [sorted((e.dxf.start, e.dxf.end), key=away) for e in d.doc.modelspace().query("LINE") if e.dxf.layer not in ("BORDER", "TITLE")]
    near, far = min((e for e in ends if away(e[1]) > bubble.dxf.radius * 1.1), key=lambda e: away(e[0]))       # not the line across it
    assert away(near) <= bubble.dxf.radius * 1.3
    assert max(abs(far.x - 8000) - 800, abs(far.y - 500) - 600) == pytest.approx(0, abs=80)          # on the edge of the box
    assert away(far) < bubble.dxf.radius * 6


# ── title blocks, and what they say ───────────────────────────────────────────


LONG = "AS TURNED, RIM AND BEARING SEAT GROUND TO SIZE AFTER HEAT TREATMENT"


@pytest.mark.parametrize("block", ["corner", "strip"])
def test_long_words_in_a_title_block_go_on_more_lines(block):
    d = draw(*PLATE, {"op": "sheet", "size": "A3", "title_block": block, "finish": LONG, "material": "STEEL S275 JR, HOT ROLLED AND NORMALISED PLATE",
                      "tolerances": "ISO 2768-mK", "surface_finish": 3.2, "title": "PULLEY", "number": "7"})
    words = [t for t, _ in texts(d)]
    assert not any("…" in t for t in words) and apart(d) and d.warnings == []
    assert all(w in " ".join(words) for w in LONG.split())
    assert all(b[2] < d.sheet_box[2] - 5 for t, b in texts(d) if t in LONG and len(t) > 4)


def test_words_a_title_block_has_no_room_for_are_reported():
    d = draw(*PLATE, {"op": "sheet", "size": "A3", "finish": " ".join([LONG] * 8)})
    assert any("title block has no room" in w and "notes" in w for w in d.warnings)


def test_the_projection_goes_by_the_units_unless_given():
    assert draw(*PLATE, {"op": "sheet"}).projection == "first"
    assert draw(*PLATE, {"op": "sheet"}, units="in").projection == "third"
    assert draw(*PLATE, {"op": "sheet", "projection": "third"}).projection == "third"
    assert draw(*PLATE, {"op": "sheet", "projection": "none"}).projection is None
    assert draw(*PLATE).projection is None and draw({"op": "wall", "points": [[0, 0], [5, 0]], "thickness": 0.2}, {"op": "sheet"}, units="m").projection is None
    with pytest.raises(RecipeError, match="projection"):
        draw(*PLATE, {"op": "sheet", "projection": "isometric"})


def test_the_projection_follows_where_the_views_stand():
    front, top = {"op": "rect", "id": "f", "corner": [0, 0], "size": [80, 40]}, {"op": "rect", "id": "t", "corner": [0, 90], "size": [80, 30]}
    titles = [{"op": "view_title", "text": "FRONT VIEW", "under": "f"}, {"op": "view_title", "text": "TOP VIEW", "under": "t"}]
    assert draw(front, top, *titles, {"op": "sheet"}).projection == "third"
    d = draw(front, top, *titles, {"op": "sheet", "projection": "first"})
    assert any("laid out in third angle" in w for w in d.warnings)
    below = {**top, "corner": [0, -90]}
    assert draw(front, below, *titles, {"op": "sheet"}, units="in").projection == "first"


def test_advice_about_the_paper():
    full, = draw({"op": "rect", "size": [420, 200]}, {"op": "sheet", "size": "A3"}).warnings
    assert full == "Drawn at 1:2 on A3; it would fit A2 full size (1:1)."
    small, = draw({"op": "rect", "size": [100, 40]}, {"op": "sheet", "size": "A3", "scale": "1:1"}).warnings
    assert "2:1 fits too" in small
    assert draw({"op": "rect", "size": [300, 160]}, {"op": "sheet", "size": "A3"}).warnings == []


def test_notes_from_several_steps_make_one_list():
    d = draw(*PLATE, {"op": "notes", "items": ["ONE"]}, {"op": "notes", "items": ["TWO"]}, {"op": "sheet"})
    words = [t for t, _ in texts(d)]
    assert words.count("NOTES") == 1 and {"1. ONE", "2. TWO"} <= set(words)


def test_where_things_were_before_the_views_moved_apart():
    """A view stays in one piece when a drawing is first opened up and then closed up again."""
    room = [(10.0, 20.0), (50.0, -5.0)]
    for was in (0, 9, 12, 40, 52, 90):
        (_, step), = spread([(1, {"op": "circle", "center": [was, 0]})], (room, []))
        assert _before(step["center"][0], room) == pytest.approx(was)
    assert _before(25, room) == 10                  # in the room that was made: all of it was one place


def test_a_title_block_takes_no_more_rows_than_it_needs():
    def tall(**fields):
        d = build_drawing({"steps": [{"op": "rect", "size": [100, 50]}, {"op": "sheet", "size": "A3", "title": "PLATE", "material": "S235", "finish": "Zinc plated",
                                                                         "tolerances": "ISO 2768-m", **fields}]})
        assert d.warnings == [] or "fits" not in " ".join(d.warnings)
        return sum(1 for t, _ in texts(d) if t in ("MATERIAL", "DIMENSIONS IN", "PROJECTION")), {
            round(b[1], 1) for t, b in texts(d) if t in ("MATERIAL", "DIMENSIONS IN", "PROJECTION")}

    assert len(tall()[1]) == 1
    assert len(tall(project="A pump for the lower field and its pipes", surface_finish=3.2, finish="Painted in two coats, bores clean")[1]) == 2


# ── views moving apart ────────────────────────────────────────────────────────

BRACKET = [{"op": "rect", "id": "base", "corner": [-80, 0], "size": [160, 15]}, {"op": "rect", "id": "up", "corner": [-50, 15], "size": [100, 120]},
           {"op": "view_title", "text": "FRONT VIEW", "under": "base"},
           {"op": "dimension", "from": [-80, 0], "to": [-80, 15], "side": "left"},
           {"op": "section_line", "from": [0, 150], "to": [0, -8], "label": "A", "looking": "right"},
           {"op": "rect", "id": "side", "corner": [150, 0], "size": [100, 15]}, {"op": "rect", "corner": [215, 15], "size": [20, 120]},
           {"op": "view_title", "text": "SECTION A-A", "under": "side"},
           {"op": "dimension", "from": [150, 0], "to": [250, 0], "side": "bottom"},
           {"op": "rect", "id": "top", "corner": [-80, -160], "size": [160, 100]}, {"op": "rect", "corner": [-50, -145], "size": [100, 20]},
           {"op": "view_title", "text": "TOP VIEW", "under": "top"},
           {"op": "dimension", "from": [-80, -160], "to": [80, -160], "side": "bottom"}]
OVER = {"op": "dimension", "from": [-50, -125], "to": [50, -125], "side": "top"}


def _texts(d):
    return drawing_preview(d.doc)["texts"]


def on_paper(d):
    """The box in millimetres of each of the three views' base shapes: front, side and top."""
    k = d.paper[0] / (d.sheet_box[2] - d.sheet_box[0])
    return [[v * k for v in _extents([e])] for e in (d.doc.modelspace().query("LWPOLYLINE[layer=='OUTLINE']")[n] for n in (0, 2, 4))]


@pytest.mark.parametrize("more", [{}, {"around": "TOP VIEW"}, {"around": "top"}])
@pytest.mark.parametrize("sheet", [{}, {"scale": "1:2"}])
def test_a_dimension_over_a_lower_view_belongs_to_that_view(more, sheet):
    """It used to be put over the view above, which then moved away from it without end."""
    d = build_drawing({"steps": [*BRACKET, {**OVER, **more}, {"op": "sheet", "size": "A3", **sheet}]})
    front, side, top = on_paper(d)
    words = [t for t in _texts(d) if t[0] == "100"]
    k = d.paper[0] / (d.sheet_box[2] - d.sheet_box[0])
    assert d.fits and d.warnings == [] and d.scale == "1:2"
    over = next(t for t in words if abs(t[1] * k - (top[0] + top[2]) / 2) < 10)
    assert top[3] < over[2] * k < front[1]                             # between the two
    # Moved apart they are still exactly one under, and one beside, the other.
    assert (front[0], front[2]) == (pytest.approx(top[0]), pytest.approx(top[2])) and front[1] == pytest.approx(side[1])
    assert front[1] - top[3] < 80


def test_moving_apart_ends_and_is_never_the_recipe_s_mistake():
    """Whatever stands between two views, they are not moved further than a sheet is wide."""
    many = [{"op": "dimension", "from": [-50 + k, -125], "to": [50, -125], "side": "top"} for k in range(8)]
    d = build_drawing({"steps": [*BRACKET, *many, {"op": "sheet", "size": "A3"}]})
    assert d.moved and all(float(move.split(" by ")[1].split()[0]) <= 150 * 5 for move in d.moved)      # 150 mm of paper, at 1:5
    with pytest.raises(RecipeError, match="rows of dimensions"):
        build_drawing({"steps": [*BRACKET, *({**m, "from": [m["from"][0] + k / 10, -125]} for m in many for k in range(6)), {"op": "sheet", "size": "A3"}]})


def test_views_go_round_the_title_block_before_the_scale_drops():
    """The top view stands beside the title block, and the notes go over that."""
    notes = {"op": "notes", "items": ["WELD TO ISO 5817-C", "STRESS RELIEVE", "BREAK EDGES", "PRIME AND PAINT"]}
    table = {"op": "table", "title": "CUTTING LIST", "columns": ["ITEM", "QTY", "DESCRIPTION", "MATERIAL"], "rows": [
        ["1", "1", "BASE PLATE 160 x 100 x 15", "S355J2"], ["2", "1", "UPRIGHT PL 20 x 100 x 125", "S355J2"], ["3", "2", "GUSSET PL 8 x 50 x 50", "S355J2"]]}
    d = build_drawing({"steps": [*BRACKET, OVER, notes, table, {"op": "sheet", "size": "A3"}]})
    assert d.scale == "1:2" and d.fits and d.warnings == []
    boxes = [(t[1], t[2], t[1] + t[3], t[2] + t[4]) for t in _texts(d) if not t[5]]
    assert not [1 for k, a in enumerate(boxes) for b in boxes[k + 1:] if overlap(a, b)]


def test_notes_and_tables_go_where_they_are_put():
    d = build_drawing({"steps": [{"op": "rect", "corner": [0, 0], "size": [120, 60]}, {"op": "notes", "items": ["BREAK ALL EDGES"], "at": [300, 280]},
                                 {"op": "table", "title": "PARTS", "columns": ["ITEM"], "rows": [["1"]], "at": [30, 280]}, {"op": "sheet", "size": "A3"}]})
    k = d.paper[0] / (d.sheet_box[2] - d.sheet_box[0])
    for text, (x, y) in (("NOTES", (300, 280)), ("PARTS", (30, 280))):
        found = next(t for t in _texts(d) if t[0] == text)
        assert abs((found[1] - d.sheet_box[0]) * k - x) < 1.5 and -0.01 <= y - (found[2] + found[4] - d.sheet_box[1]) * k < 3
    assert d.fits and not any("doesn't fit" in w for w in d.warnings)
    over = build_drawing({"steps": [{"op": "rect", "corner": [0, 0], "size": [120, 60]}, {"op": "notes", "items": ["BREAK ALL EDGES"], "at": [190, 180]},
                                    {"op": "sheet", "size": "A3", "scale": "2:1"}]})
    assert not over.fits and any("leave out the \"at\"" in w for w in over.warnings)


def test_a_finding_place():
    frame = (0, 0, 100, 100)
    assert clear_of([(10, 10, 20, 20)], frame, [], 1, (0, 0)) == (0, 0)
    assert clear_of([(0, 0, 60, 60)], frame, [(0, 0, 100, 30)], 1) == (20, pytest.approx(35))
    assert clear_of([(0, 0, 60, 80)], frame, [(0, 0, 100, 30)], 1) is None
    x, y = clear_of([(10, 10, 30, 30)], frame, [(15, 0, 25, 50)], 1, (0, 0))
    assert (x, y) == (16, 0) or (x, y) == (0, 41)
