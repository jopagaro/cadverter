"""Sets of drawings: numbering, one title block, scales that match, the cover, and what happens
when a sheet can't be drawn or points at one that isn't there."""
import copy
import io
from types import SimpleNamespace

import pytest

pytest.importorskip("ezdxf")

from cadvert import building, planset  # noqa: E402
from cadvert.build import RecipeError  # noqa: E402
from cadvert.planset import build_set, set_files  # noqa: E402

PLATE = [{"op": "rect", "corner": [0, 0], "size": [120, 80]}]
WALLS = [{"op": "wall", "points": [[0, 0], [9000, 0], [9000, 7000], [0, 7000]], "closed": True, "thickness": 300}]
PROJECT = {"project": "Lakeside cabin", "address": "12 Shore Road", "company": "North Shore", "revision": "B"}


def texts(drawing):
    return [e.plain_text() if e.dxftype() == "MTEXT" else e.dxf.text for e in drawing.doc.modelspace().query("TEXT MTEXT")]


def make(*sheets, **recipe):
    result = build_set({"name": "Cabin", "sheets": [copy.deepcopy(s) for s in sheets], **recipe})
    for s in result.sheets:
        assert s.drawing.doc.audit().errors == []
    return result


@pytest.fixture
def house(monkeypatch):
    """building.py as far as a set needs it: a box of a house, and what it was asked."""
    asked = []

    def view_steps(b, sheet):
        asked.append(sheet)
        w, h = b.size
        if sheet["view"] in ("elevation", "section"):
            steps = [{"op": "rect", "corner": [0, 0], "size": [w, 2700]},
                     {"op": "level_mark", "at": [w, 0], "text": "GROUND"},
                     {"op": "view_title", "text": "SECTION A-A", "number": "A"}]
        elif sheet["view"] == "schedules":
            steps = [{"op": "table", "title": "DOORS", "columns": ["MARK", "WIDTH"], "rows": [["D1", "900"]]}]
        else:
            big = 1 if sheet.get("level") != "Wide" else 3
            steps = [{"op": "wall", "points": [[0, 0], [w * big, 0], [w * big, h], [0, h]], "closed": True, "thickness": 300},
                     {"op": "dimension", "from": [0, 0], "to": [w * big, 0], "side": "bottom"},
                     {"op": "section_line", "from": [w / 2, 0], "to": [w / 2, h], "label": "A", "sheet": b.section}]
        return SimpleNamespace(steps=steps, title=f"{sheet.get('level', '')} {sheet['view']}".replace("_", " ").strip().upper(),
                               scale_hint=None if sheet["view"] == "schedules" else sheet.get("scale", "1:50"),
                               warnings=["no stair"] if sheet["view"] == "section" else [])

    def plan_sheets(b, sheets):
        b.section = next((s["number"] for s in sheets if s["view"] == "section"), "A-301")

    monkeypatch.setattr(building, "VIEWS", {"floor_plan": {"level"}, "elevation": {"side"}, "section": set(), "schedules": set()})
    monkeypatch.setattr(building, "read_building", lambda raw, units: SimpleNamespace(size=raw["size"], section="", warnings=["a wall floats"]))
    monkeypatch.setattr(building, "view_steps", view_steps)
    monkeypatch.setattr(building, "plan_sheets", plan_sheets)
    return asked


# ── numbers ───────────────────────────────────────────────────────────────────

def test_the_sheets_of_a_product_are_numbered_one_two_three():
    result = make({"title": "Plate", "steps": PLATE}, {"title": "Cover", "steps": PLATE}, {"title": "Floor plan", "steps": PLATE})
    assert [s.number for s in result.sheets] == ["1", "2", "3"]
    assert (result.name, result.units, result.warnings, result.failed) == ("Cabin", "mm", [], [])


def test_plans_are_numbered_by_what_they_show():
    result = make({"title": "Ground floor plan", "steps": WALLS}, {"title": "First floor plan", "steps": WALLS},
                  {"title": "Foundation plan", "steps": WALLS}, {"title": "Window schedule", "steps": PLATE},
                  {"title": "Section A-A", "steps": PLATE}, {"title": "South elevation", "steps": PLATE},
                  {"title": "Eaves detail", "steps": PLATE}, {"title": "Electrical plan", "steps": WALLS},
                  {"title": "Site plan", "steps": PLATE}, {"title": "Cover", "steps": PLATE})
    assert {s.title: s.number for s in result.sheets} == {
        "Cover": "A-001", "Site plan": "A-100", "Ground floor plan": "A-101", "First floor plan": "A-102", "South elevation": "A-201",
        "Section A-A": "A-301", "Eaves detail": "A-501", "Window schedule": "A-601", "Foundation plan": "S-101",
        "Electrical plan": "E-101"}
    # By number within a series, the series as the recipe brings them up.
    assert [s.number for s in result.sheets] == ["A-001", "A-100", "A-101", "A-102", "A-201", "A-301", "A-501", "A-601", "S-101", "E-101"]


def test_numbers_given_are_kept_and_the_others_go_round_them():
    recipe = {"sheets": [{"title": "First floor plan", "steps": WALLS}, {"number": "A-101", "title": "Ground floor plan", "steps": WALLS}]}
    assert [(s.number, s.title) for s in build_set(recipe).sheets] == [("A-101", "Ground floor plan"), ("A-102", "First floor plan")]
    # A later change names them by these.
    assert [s["number"] for s in recipe["sheets"]] == ["A-102", "A-101"]


def test_a_number_used_twice_is_changed_and_reported():
    result = make({"number": "7", "title": "One", "steps": PLATE}, {"number": "7", "title": "Two", "steps": PLATE})
    assert sorted(s.number for s in result.sheets) == ["2", "7"]
    assert any(w.startswith("7: two sheets") for w in result.warnings)


# ── the title block ───────────────────────────────────────────────────────────

def test_one_title_block_for_all_and_what_a_sheet_says_differently():
    result = make({"title": "PLATE", "steps": PLATE, "material": "STEEL"}, {"title": "LID", "steps": PLATE, "revision": "C", "size": "A4"},
                  project={**PROJECT, "material": "ALUMINIUM"}, size="A3")
    one, two = (texts(s.drawing) for s in result.sheets)
    assert {"PLATE", "Lakeside cabin", "North Shore", "STEEL", "B", "1 OF 2"} <= set(one)
    assert {"LID", "Lakeside cabin", "North Shore", "ALUMINIUM", "C", "2 OF 2"} <= set(two)
    assert [(s.size, s.drawing.paper) for s in result.sheets] == [("A3", (420.0, 297.0)), ("A4", (297.0, 210.0))]


def test_a_sheet_step_of_its_own_is_taken_into_account():
    result = make({"steps": [*PLATE, {"op": "sheet", "title": "LID", "size": "A4", "scale": "1:2", "drawn_by": "JR"}]})
    sheet, = result.sheets
    assert (sheet.title, sheet.size, sheet.scale) == ("LID", "A4", "1:2")
    assert "JR" in texts(sheet.drawing) and "1 OF 1" in texts(sheet.drawing)


@pytest.mark.parametrize("units,steps,size", [("mm", PLATE, "A3"), ("ft", WALLS, "ARCH D"), ("in", PLATE, "ANSI B")])
def test_paper_people_have(units, steps, size):
    assert make({"steps": steps}, units=units).sheets[0].size == size


# ── mistakes ──────────────────────────────────────────────────────────────────

def test_one_bad_sheet_does_not_lose_the_others():
    result = make({"title": "GOOD", "steps": PLATE}, {"title": "BAD", "steps": [*PLATE, {"op": "circle", "center": [0, 0]}]},
                  {"title": "EMPTY"}, {"title": "FINE", "steps": PLATE})
    assert [s.title for s in result.sheets] == ["GOOD", "FINE"]
    assert [(f["number"], f["title"], f["step"]) for f in result.failed] == [("2", "BAD", 2), ("3", "EMPTY", None)]
    assert any(w.startswith("2: NOT DRAWN") and "Step 2 (circle)" in w for w in result.warnings)


def test_a_fault_of_our_own_loses_one_sheet_only(monkeypatch):
    from cadvert import draw
    real = draw.build_drawing

    def faulty(recipe, *args):
        if recipe["name"] == "BAD":
            raise ZeroDivisionError("float division by zero")
        return real(recipe, *args)

    monkeypatch.setattr(draw, "build_drawing", faulty)
    result = make({"title": "BAD", "steps": PLATE}, {"title": "GOOD", "steps": PLATE})
    assert [s.title for s in result.sheets] == ["GOOD"]
    assert "division" not in result.failed[0]["error"]


def test_when_nothing_can_be_drawn_it_says_which_sheet_and_step():
    with pytest.raises(RecipeError, match=r"Sheet 1 .*Step 1 \(circle\).*other 1 sheets"):
        make({"steps": [{"op": "circle", "center": [0, 0]}]}, {"steps": []})


@pytest.mark.parametrize("recipe,words", [
    ({}, "needs \"sheets\""),
    ({"sheets": []}, "needs \"sheets\""),
    ({"sheets": [1]}, "needs \"sheets\""),
    ({"sheets": [{"steps": PLATE}], "steps": PLATE}, r"unknown recipe field\(s\) steps"),
    ({"sheets": [{"steps": PLATE}], "units": "yards"}, "\"units\" must be one of"),
    ({"sheets": [{"steps": PLATE}], "project": {"client": "x"}}, "client"),
    ({"sheets": [{"steps": PLATE}], "project": {"revision": ["A"]}}, "must be text"),
    ({"sheets": [{"steps": PLATE, "colour": 1}]}, "colour"),
    ({"sheets": [{"steps": "x"}]}, "must be a list"),
    ({"sheets": [{"view": "floor_plan"}]}, "needs the set's \"building\""),
    ({"sheets": [{"steps": PLATE, "size": "A9"}]}, "unknown sheet \"size\""),
    ({"sheets": [{"steps": PLATE * 301}]}, "at most 300"),
    ({"sheets": [{"steps": PLATE}] * 61}, "at most 60"),
])
def test_mistakes_are_explained(recipe, words):
    with pytest.raises(RecipeError, match=words):
        build_set(copy.deepcopy(recipe))


# ── sheets that refer to one another ──────────────────────────────────────────

def test_a_reference_to_a_missing_sheet_is_reported():
    detail = {"title": "Eaves detail", "steps": [*PLATE, {"op": "view_title", "text": "EAVES", "number": "1"}]}
    plan = {"title": "Floor plan", "steps": [*WALLS, {"op": "detail_mark", "center": [0, 0], "diameter": 900, "label": "1", "sheet": "A-501"},
                                             {"op": "section_line", "from": [4000, 0], "to": [4000, 7000], "label": "A", "sheet": "A-301"},
                                             {"op": "notes", "items": ["SEE A-501 AND SHEET S-101.", "TILES: 2/A-503"]}]}
    result = make(plan, detail)
    missing = [w for w in result.warnings if "isn't in the set" in w]
    assert [w.split("refers to sheet ")[1][:5] for w in missing] == ["A-301", "S-101", "A-503"]
    assert all(w.startswith("A-101: ") for w in missing)


def test_a_mark_whose_detail_is_not_on_its_sheet_is_reported():
    detail = {"title": "Eaves detail", "steps": [*PLATE, {"op": "view_title", "text": "EAVES", "number": "1"}]}
    plan = {"title": "Floor plan", "steps": [*WALLS, {"op": "detail_mark", "center": [0, 0], "diameter": 900, "label": "2", "sheet": "A-501"}]}
    warning, = [w for w in make(plan, detail).warnings if "A-501" in w]
    assert "no view there is called 2" in warning


def test_sizes_are_not_taken_for_sheets():
    result = make({"steps": [*PLATE, {"op": "notes", "items": ["SHEET 2 MM THICK", "SEE SHEET 2", "DRAWING 1 OF 2", "M8-125 BOLTS"]}]},
                  {"steps": PLATE})
    assert result.warnings == []
    assert len([w for w in make({"steps": [*PLATE, {"op": "notes", "items": ["SEE SHEET 2"]}]}).warnings if "sheet 2" in w]) == 1


# ── buildings ─────────────────────────────────────────────────────────────────

def test_views_of_a_building(house):
    result = make({"view": "floor_plan", "level": "Ground"}, {"view": "section"}, {"view": "schedules"}, building={"size": [9000, 7000]}, project=PROJECT)
    assert [(s.number, s.title, s.scale) for s in result.sheets] == [
        ("A-101", "GROUND FLOOR PLAN", "1:50"), ("A-301", "SECTION", "1:50"), ("A-601", "SCHEDULES", "")]
    assert result.warnings == ["Building: a wall floats", "A-301: no stair"]
    assert house[0]["size"] == "A3" and house[0]["number"] == "A-101"
    assert "A-301" in texts(result.sheets[0].drawing)                  # the plan points to the section


def test_floor_plans_are_drawn_at_one_scale(house):
    result = make({"view": "floor_plan"}, {"view": "floor_plan", "level": "Wide"}, {"view": "section"},
                  {"view": "floor_plan", "scale": "1:20", "size": "A1"}, building={"size": [9000, 7000]})
    scales = {s.number: s.scale for s in result.sheets}
    assert scales["A-101"] == scales["A-102"] == "1:100"                # the wide one doesn't fit at 1:50
    assert scales["A-301"] == "1:50" and scales["A-103"] == "1:20"
    assert result.sheets[1].drawing.fits


def test_a_view_fills_its_sheet(house):
    small, large = ({"view": "floor_plan", "size": size} for size in ("A3", "A1"))
    plans = make(small, building={"size": [9000, 5000]}), make(large, building={"size": [9000, 5000]})
    assert [result.sheets[0].scale for result in plans] == ["1:50", "1:20"]
    assert all(result.sheets[0].drawing.fits for result in plans)


def test_warnings_about_a_view_count_only_the_steps_of_the_recipe(house):
    over = [{"op": "text", "at": [2000, 2000], "text": word} for word in ("HALL", "BATH")]
    result = make({"view": "floor_plan", "steps": over}, building={"size": [9000, 7000]})
    assert 'A-101: Step 1 (text): "HALL" is printed over Step 2 (text)\'s "BATH" — move one of them.' in result.warnings


def test_steps_can_be_added_to_a_view(house):
    own = [{"op": "text", "at": [2000, 2000], "text": "EXTRA", "height": 200}]
    result = make({"view": "floor_plan", "steps": own}, building={"size": [9000, 7000]})
    assert "EXTRA" in texts(result.sheets[0].drawing)
    with pytest.raises(RecipeError, match=r"Step 1 \(text\)"):           # counted as the recipe counts them
        make({"view": "floor_plan", "steps": [{"op": "text", "at": [0, 0]}]}, building={"size": [9000, 7000]})


def test_an_unknown_view_names_the_ones_there_are(house):
    with pytest.raises(RecipeError, match="there are cover, floor_plan, elevation"):
        make({"view": "flor_plan"}, building={"size": [9000, 7000]})


# ── the cover ─────────────────────────────────────────────────────────────────

def test_the_cover_lists_the_sheets(house):
    result = make({"view": "cover", "notes": ["DO NOT SCALE."]}, {"view": "floor_plan", "level": "Ground"}, {"view": "schedules"},
                  {"title": "BROKEN", "steps": [{"op": "circle"}]}, building={"size": [9000, 7000]}, project=PROJECT)
    cover = result.sheets[0]
    assert (cover.number, cover.title, cover.scale) == ("A-001", "COVER SHEET", "")
    said = texts(cover.drawing)
    assert {"LAKESIDE CABIN", "DRAWING INDEX", "A-101", "GROUND FLOOR PLAN", "1:50", "A-601", "SCHEDULES", "GENERAL NOTES"} <= set(said)
    assert any("DO NOT SCALE." in t for t in said)
    assert "GROUND" not in said                                        # the picture, without its annotation
    assert house[-1]["view"] == "elevation"


def test_a_cover_without_a_building():
    result = make({"view": "cover", "lines": ["ASSEMBLY DRAWINGS"], "picture": {"steps": [*PLATE, {"op": "dimension", "from": [0, 0], "to": [120, 0]}]}},
                  {"title": "PLATE", "steps": PLATE})
    cover = result.sheets[0].drawing
    assert "ASSEMBLY DRAWINGS" in texts(cover)
    assert not cover.doc.modelspace().query("DIMENSION")
    assert [s.number for s in result.sheets] == ["1", "2"]
    with pytest.raises(RecipeError, match="\"picture\" must be"):
        make({"view": "cover", "picture": 3})


# ── files ─────────────────────────────────────────────────────────────────────

def test_every_sheet_is_a_dxf_file():
    import ezdxf

    result = make({"title": "Ground floor plan", "steps": WALLS}, {"title": "Detail: 1/2\" \"plug\" <a|b>?", "steps": PLATE},
                  {"number": "A-601", "title": "Detail", "steps": PLATE}, {"number": "a-601", "title": "Detail", "steps": PLATE})
    files = set_files(result)
    names = [name for name, _ in files]
    assert names[0] == "A-101 Ground floor plan.dxf"
    assert names == sorted(names) and len({n.lower() for n in names}) == len(names) == 4
    assert not any(set(n) & set('\\/:*?"<>|') for n in names)
    doc = ezdxf.read(io.StringIO(files[0][1].decode("utf-8")))
    assert "Lakeside" not in str(doc) and len(doc.modelspace()) == len(result.sheets[0].drawing.doc.modelspace())


def test_plain_numbers_sort_as_numbers():
    files = set_files(make(*[{"title": f"Part {k}", "steps": PLATE} for k in range(1, 12)]))
    assert [n for n, _ in files] == sorted(n for n, _ in files)
    assert files[1][0] == "02 Part 2.dxf"


def test_names_windows_accepts():
    result = planset.SetResult("x", "mm", [planset.SheetResult(n, t, make({"steps": PLATE}).sheets[0].drawing, "A3", "") for n, t in
                                           (("", ""), ("1", "ends in a dot."), ("1", "Ends in a dot"), ("2", "x" * 300), ("CON", ""))])
    names = [n for n, _ in set_files(result)]
    assert names[:3] == ["Sheet.dxf", "1 ends in a dot.dxf", "1 Ends in a dot (2).dxf"]
    assert all(len(n) <= 110 for n in names) and "CON.dxf" not in names


# ── sizes with names, and notes ───────────────────────────────────────────────


def test_a_set_names_sizes_and_a_sheet_its_own():
    plate = {"op": "rect", "corner": [0, 0], "size": ["=w", "=w/2"]}
    says = {"op": "text", "text": "{w} WIDE", "at": [0, -15]}
    result = make({"title": "PLATE {w}", "steps": [plate, says]}, {"title": "LID", "params": {"w": 90, "h": "=w/3"}, "steps": [plate, says]},
                  params={"w": 120})
    assert [s.title for s in result.sheets] == ["PLATE 120", "LID"]
    assert "120 WIDE" in texts(result.sheets[0].drawing) and "90 WIDE" in texts(result.sheets[1].drawing)
    with pytest.raises(RecipeError, match="params"):
        make({"steps": PLATE}, params={"w": "=nothing"})


def test_every_sheet_takes_notes(house):
    result = make({"steps": PLATE, "notes": ["BREAK SHARP EDGES"]}, {"steps": [*PLATE, {"op": "notes", "items": ["ONE OFF"]}], "notes": "PAINT RED"})
    first, second = (texts(s.drawing) for s in result.sheets)
    assert "1. BREAK SHARP EDGES" in first and {"1. ONE OFF", "2. PAINT RED"} <= set(second)
    assert second.count("NOTES") == 1


def test_the_set_says_how_its_views_are_laid_out():
    result = make({"steps": PLATE}, project={"projection": "third", "surface_finish": 3.2})
    assert result.sheets[0].drawing.projection == "third" and {"PROJECTION", "Ra 3.2"} <= set(texts(result.sheets[0].drawing))


def test_a_scale_the_set_picked_is_not_held_against_the_recipe(house):
    result = make({"view": "floor_plan", "size": "A1"}, {"view": "floor_plan", "level": "Wide", "size": "A1"}, building={"size": [9000, 5000]})
    assert not any("\"scale\" given" in w for w in result.warnings)
