"""Buildings: one description read, checked and drawn as plans that agree with each other."""
import copy

import pytest

pytest.importorskip("ezdxf")

from cadvert import building  # noqa: E402
from cadvert.build import RecipeError, _volume  # noqa: E402
from cadvert.building import VIEWS, building_parts, building_shape, read_building, view_steps  # noqa: E402
from cadvert.draw import build_drawing  # noqa: E402
from cadvert.planset import build_set  # noqa: E402

BOX = [[0, 0], [9000, 0], [9000, 6000], [0, 6000]]
CABIN = {
    "north": 20,
    "levels": [{
        "name": "Ground", "height": 2400,
        "walls": [{"type": "exterior", "points": BOX, "thickness": 200},
                  {"points": [[5400, 0], [5400, 6000]]},
                  {"points": [[5400, 2400], [9000, 2400]]}],
        "openings": [{"type": "sliding_door", "at": [2700, 0], "width": 2400},
                     {"type": "window", "at": [0, 3000], "width": 1800, "height": 1200},
                     {"type": "door", "at": [4500, 6000]},
                     {"type": "window", "at": [9000, 4200], "width": 1500},
                     {"type": "door", "at": [5400, 3200]},
                     {"type": "door", "at": [5400, 1800]}],
        "rooms": [{"name": "Living", "at": [2700, 3000], "floor": "Oak"}, {"name": "Bedroom", "at": [7200, 4200]},
                  {"name": "Bathroom", "at": [7200, 1200]}],
        "furniture": [{"name": "sofa", "at": [200, 1500]}, {"name": "Worktop", "corner": [200, 5200], "size": [3400, 600]}],
    }],
    "roof": {"type": "gable", "pitch": 35, "ridge": "x"},
    "foundation": {"type": "strip"},
    "site": {"boundary": [[-9000, -14000], [21000, -14000], [21000, 14000], [-9000, 14000]], "setbacks": 5000, "road": {"name": "Lake road", "side": "up"}},
}
UPSTAIRS = {"levels": [
    {"name": "Ground", "height": 2500, "walls": [{"type": "exterior", "points": BOX}, {"points": [[3000, 0], [3000, 6000]]}],
     "openings": [{"type": "door", "at": [1500, 0]}, {"type": "door", "at": [3000, 5000]}, {"type": "window", "at": [6000, 0]}],
     "rooms": [{"name": "Hall", "at": [1500, 700]}, {"name": "Kitchen", "at": [6000, 3000]}],
     "stairs": [{"corner": [400, 1500], "size": [900, 3800], "direction": "up"}]},
    {"name": "First", "height": 2400, "walls": "same as Ground",
     "openings": [{"type": "door", "at": [3000, 800]}, {"type": "window", "at": [6000, 0], "width": 1500}],
     "rooms": [{"name": "Landing", "at": [2000, 700]}, {"name": "Bedroom", "at": [6000, 3000]}]}]}


def cabin(**changes):
    return {**copy.deepcopy(CABIN), **changes}


def level(**changes):
    """The cabin with something about its one level changed."""
    raw = cabin()
    raw["levels"][0].update(changes)
    return raw


def refused(raw, *words, units="mm"):
    with pytest.raises(RecipeError) as e:
        read_building(raw, units)
    for word in words:
        assert word in str(e.value), str(e.value)


def steps(b, view, op=None, **sheet):
    made = view_steps(b, {"view": view, "size": "A3", **sheet})
    return [s for s in made.steps if op is None or s["op"] == op]


def words(b, view, **sheet):
    out = []
    for s in steps(b, view, **sheet):
        out += [str(s.get("text", ""))] + [str(n) for n in s.get("items", [])]
        out += [str(c) for row in s.get("rows", []) for c in (row if isinstance(row, list) else row.values())] if s["op"] == "table" else []
    return "\n".join(out)


def draw(made, units="mm", size="A3"):
    """The steps of a view on a sheet, as the set makes it; its drawing must be a sound one."""
    d = build_drawing({"units": units, "steps": [{"op": "sheet", "size": size, "title": made.title, "scale": made.scale_hint or "1:100"},
                                                 *made.steps]}, max_steps=1500, building=True)
    assert d.doc.audit().errors == []
    return d


# ── reading ──────────────────────────────────────────────────────────────────

def test_the_least_is_four_walls():
    b = read_building({"levels": [{"walls": [{"type": "exterior", "points": BOX}]}]}, "mm")
    assert [lv.name for lv in b.levels] == ["Ground"]
    assert b.roofs[0].kind == "gable" and b.foundation.kind == "strip"
    assert any("no door to the outside" in w for w in b.warnings)


def test_units_say_the_same_thing():
    ft = {"levels": [{"height": 8, "walls": [{"type": "exterior", "points": [[0, 0], [20, 0], [20, 12], [0, 12]], "thickness": "6\""}],
                      "openings": [{"type": "door", "at": [10, 0]}], "rooms": [{"name": "Room", "at": [5, 5]}]}]}
    mm = {"levels": [{"height": "8'-0\"", "walls": [{"type": "exterior", "points": [["0mm", 0], ["20'-0\"", 0], ["240in", "144in"], [0, 3657.6]], "thickness": 152.4}],
                      "openings": [{"type": "door", "at": [3048, 0]}], "rooms": [{"name": "Room", "at": [1524, 1524]}]}]}
    one, two = read_building(ft, "ft"), read_building(mm, "mm")
    assert one.levels[0].rooms[0].area == pytest.approx(two.levels[0].rooms[0].area)
    assert one.imperial and not two.imperial


def test_sizes_can_be_named_and_worked_out():
    raw = cabin(params={"wide": 9000})
    raw["levels"][0]["walls"][0]["points"] = [[0, 0], ["=wide", 0], ["=wide", 6000], [0, 6000]]
    raw["levels"][0]["walls"][1]["points"] = [["=wide*0.6", 0], ["=wide*0.6", 6000]]
    assert read_building(raw, "mm").levels[0].rooms[0].area == pytest.approx(read_building(cabin(), "mm").levels[0].rooms[0].area)


def test_rooms_are_measured_inside_their_walls():
    rooms = {r.name: r for r in read_building(cabin(), "mm").levels[0].rooms}
    assert rooms["LIVING"].area == pytest.approx((5400 - 200 - 50) * 5600, rel=0.01)
    assert [r.number for r in rooms.values()] == ["101", "102", "103"]


def test_openings_alike_share_a_mark():
    raw = level()
    raw["levels"][0]["openings"].append({"type": "window", "at": [7200, 6000], "width": 1500})
    marks = [(o.kind, o.mark) for o in read_building(raw, "mm").levels[0].openings]
    assert marks == [("sliding_door", "D1"), ("window", "W1"), ("door", "D2"), ("window", "W2"), ("door", "D3"), ("door", "D3"), ("window", "W2")]


def test_an_upper_level_can_be_the_same_as_one_below():
    b = read_building(UPSTAIRS, "mm")
    assert [w.kind for w in b.levels[1].walls] == ["exterior", "interior"]
    assert b.levels[1].elevation == 2800                             # 2500 and a floor of 300
    stair = b.levels[0].stairs[0]
    assert stair.risers == 15 and stair.rise == pytest.approx(2800 / 15)


@pytest.mark.parametrize("raw, said", [
    ("a house", ["building"]),
    ({"levels": []}, ["levels"]),
    ({"storeys": []}, ["unknown field(s) storeys", "levels"]),
    (level(walls=[]), ["exterior"]),
    (level(walls="same as First"), ["same_as", "first"]),
    (level(openings=[{"type": "window", "at": [3000, 3000]}]), ["isn't on a wall", "nearest"]),
    (level(openings=[{"type": "window", "at": [200, 0], "width": 1500}]), ["from the end of its wall"]),
    (level(openings=[{"type": "window", "at": [2000, 0], "width": 1500}, {"type": "window", "at": [2500, 0], "width": 1500}]), ["overlaps", "window"]),
    (level(openings=[{"type": "window", "at": [2000, 0], "height": 2000, "sill": 900}]), ["higher than the wall"]),
    (level(openings=[{"type": "hatch", "at": [2000, 0]}]), ["door, double_door, sliding_door, garage_door, window, opening"]),
    (level(rooms=[{"name": "Attic", "at": [20000, 0]}]), ["Attic", "isn't inside any room"]),
    (level(furniture=[{"name": "sofa", "at": [2000, 2000], "angle": float("nan")}]), ["angle"]),
    (level(furniture=[{"name": "piano"}]), ["corner", "size"]),
    (cabin(roof={"type": "dome"}), ["gable, hip, shed, flat"]),
    (cabin(roof={"type": "gable", "pitch": "steep"}), ["6:12"]),
    (cabin(roof={"type": "gable", "over": "Living"}), ["over", "no level 'Living'", "outline"]),
    (cabin(foundation={"type": "rock"}), ["strip, slab, crawl, basement, pier"]),
    (cabin(north="up"), ["north"]),
    (cabin(site={"driveway": [[0, 0], [0, 0], [0, 0]]}), ["driveway", "corners"]),
    (cabin(site={"paths": 3}), ["paths"]),
    (cabin(porches=[[]]), ["Porch 1"]),
])
def test_what_cannot_be_read_says_why(raw, said):
    refused(raw, *said)


def test_a_wall_that_crosses_itself_is_refused():
    refused(level(walls=[{"type": "exterior", "points": [[0, 0], [9000, 6000], [9000, 0], [0, 6000]]}]), "crosses itself")


@pytest.mark.parametrize("junk", [None, [], {}, "", -1, float("nan"), float("inf"), True, [[]], {"a": []}])
@pytest.mark.parametrize("field", ["name", "height", "storey", "slab", "walls", "openings", "rooms", "furniture", "stairs", "electrical"])
def test_junk_is_refused_in_words(field, junk):
    """Whatever comes: it is read, or a RecipeError says what is wrong."""
    try:
        read_building(level(**{field: junk}), "mm")
    except RecipeError as e:
        assert "unhashable" not in str(e) and "NoneType" not in str(e)


# ── checks a builder would make ──────────────────────────────────────────────

def warned(raw, *said, units="mm"):
    found = read_building(raw, units).warnings
    assert any(all(word in w for word in said) for w in found), found


def test_a_sound_building_has_no_warnings():
    assert read_building(cabin(), "mm").warnings == []


def test_warnings():
    doors = CABIN["levels"][0]["openings"]
    warned(level(openings=doors[:4] + doors[5:]), "BEDROOM", "door")
    warned(level(openings=[o for o in doors if o["at"] != [9000, 4200]]), "BEDROOM", "window")
    warned(level(openings=doors[:5] + [{**doors[5], "width": 500}]), "500")
    short = level()
    short["levels"][0]["walls"][2]["points"] = [[5400, 2400], [8500, 2400]]
    short["levels"][0]["rooms"] = []
    warned(short, "short of the next wall")
    steep = copy.deepcopy(UPSTAIRS)
    steep["levels"][0]["stairs"][0]["size"] = [900, 2400]
    warned(steep, "stair")
    over = copy.deepcopy(UPSTAIRS)
    over["levels"][1]["walls"] = [{"type": "exterior", "points": [[0, 0], [12000, 0], [12000, 6000], [0, 6000]]}]
    over["levels"][1]["rooms"], over["levels"][1]["openings"] = [], []
    warned(over, "beneath")


# ── the model ────────────────────────────────────────────────────────────────

def top(b):
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(building_shape(b), box, False, False)
    return box.CornerMax().Z()


@pytest.mark.parametrize("pitch, rise", [(35, 0.7002), ("6:12", 0.5)])
def test_a_gable_is_as_high_as_its_pitch(pitch, rise):
    b = read_building(cabin(roof={"type": "gable", "pitch": pitch, "ridge": "x"}), "mm")
    slope = (1 + rise ** 2) ** 0.5
    assert top(b) == pytest.approx(2400 + 3000 * rise + b.roofs[0].thickness * slope, abs=2)


def test_every_roof_has_its_shape():
    ell = [[0, 0], [12000, 0], [12000, 6000], [6000, 6000], [6000, 11000], [0, 11000]]
    five = [[0, 0], [12000, 0], [12000, 6000], [6000, 11000], [0, 11000]]
    for outline, kinds in ((BOX, ("gable", "hip", "shed", "flat")), (ell, ("gable", "hip", "flat")), (five, ("hip", "flat"))):
        for kind in kinds:
            b = read_building({"levels": [{"walls": [{"type": "exterior", "points": outline}]}], "roof": kind}, "mm")
            assert _volume(b.roofs[0].shape) > 1e9, (kind, outline)
            assert steps(b, "roof_plan", "lines")


def test_roofs_side_by_side_share_a_level():
    west, east = [[0, 0], [5000, 0], [5000, 6000], [0, 6000]], [[5000, 0], [9000, 0], [9000, 6000], [5000, 6000]]
    b = read_building(cabin(roof=[{"type": "gable", "outline": west}, {"type": "shed", "outline": east, "pitch": 8}]), "mm")
    assert [r.kind for r in b.roofs] == ["gable", "shed"]             # and none over the whole
    assert _volume(building.shared(b.roofs[0].shape, b.roofs[1].shape)) < 1
    one = read_building(cabin(roof=[{"type": "gable", "outline": west}]), "mm")
    assert len(one.roofs) == 2                                        # what is left bare has the same


def test_the_model_has_its_parts():
    names = {name for name, _, _ in building_parts(read_building(UPSTAIRS, "mm"))}
    assert {"Walls", "Interior walls", "Floors", "Roof", "Foundation", "Stairs", "Doors", "Glass"} <= names


# ── the views ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("view", [v for v in VIEWS])
def test_every_view_draws(view):
    b = read_building(cabin(), "mm")
    made = view_steps(b, {"view": view, "size": "A3"})
    assert made.title and len(draw(made).doc.modelspace()) > 20


def test_a_floor_plan_says_what_there_is():
    b = read_building(cabin(), "mm")
    said = words(b, "floor_plan")
    for word in ("LIVING", "BEDROOM", "BATHROOM", "D1", "D3", "W1", "28.8 m²"):
        assert word in said, word
    walls = [s for s in steps(b, "floor_plan", "dimension") if s.get("side") == "bottom"]
    assert walls[-1]["from"][0] == 0 and walls[-1]["to"][0] == 9000
    assert {"north_arrow", "scale_bar", "section_line"} <= {s["op"] for s in steps(b, "floor_plan")}


def test_walls_out_of_square_have_their_sizes_along_them():
    skew = {"levels": [{"walls": [{"type": "exterior", "points": [[0, 0], [8, 2], [6.5, 8], [-1.5, 6]]}],
                        "openings": [{"type": "door", "at": [4, 1]}]}]}
    sizes = [s for s in steps(read_building(skew, "m"), "floor_plan", "dimension")]
    assert len(sizes) == 5 and {s["type"] for s in sizes} == {"aligned"}          # 2 and the door, then each way once
    assert all(s["to"][0] > s["from"][0] for s in sizes)                          # no number upside down


def test_names_keep_clear_of_the_furniture():
    raw = level(furniture=[{"name": "desk", "at": [2700, 3700], "angle": 0}])
    b = read_building(raw, "mm")
    from cadvert.plans import _takes
    x0, y0, x1, y1 = _takes(b.levels[0].furniture[0])
    assert y0 == pytest.approx(3700 - 650 * 1.75)                                 # the desk and the chair in front of it
    name = next(s for s in steps(b, "floor_plan", "text") if s["text"].startswith("LIVING"))
    assert not (x0 < name["at"][0] < x1 and y0 < name["at"][1] < y1)


def test_heights_agree_between_elevation_and_section():
    b = read_building(cabin(), "mm")
    marked = [{s["text"]: round(s["value"]) for s in steps(b, view, "level_mark")} for view in ("elevations", "section")]
    assert marked[0]["RIDGE"] == marked[1]["RIDGE"] == round(top(b))
    assert marked[0]["GROUND"] == marked[1]["GROUND"] == -150
    assert f"RIDGE +{top(b) / 1000:.3f}" in words(b, "roof_plan")


def test_one_side_or_all_four():
    b = read_building(cabin(), "mm")
    titles = [(s["number"], s["text"]) for s in steps(b, "elevations", "view_title")]
    assert sorted(titles) == [("1", "SOUTH ELEVATION"), ("2", "EAST ELEVATION"), ("3", "NORTH ELEVATION"), ("4", "WEST ELEVATION")]
    assert "NORTH" in view_steps(b, {"view": "elevation", "side": "north", "size": "A3"}).title


def test_schedules_count_what_the_plans_show():
    b = read_building(cabin(), "mm")
    tables = {s["title"]: s["rows"] for s in steps(b, "schedules", "table")}
    assert sum(int(row[1]) for row in tables["DOOR SCHEDULE"]) == 4
    assert sum(int(row[1]) for row in tables["WINDOW SCHEDULE"]) == 2
    assert [row[1] for row in tables[next(t for t in tables if "ROOM" in t)]] == ["LIVING", "BEDROOM", "BATHROOM"]


def test_the_site_plan_measures_to_the_boundary():
    said = words(read_building(cabin(), "mm"), "site_plan")
    for word in ("LAKE ROAD", "9.00 m", "14.00 m", "840.0 m²"):
        assert word in said, word


def test_the_foundation_names_a_bay_only_where_it_fits():
    raw = level()
    raw["levels"][0]["walls"] = [{"type": "exterior", "points": BOX}, {"points": [[4000, 0], [4000, 6000]], "bearing": True},
                                 {"points": [[6000, 0], [6000, 6000]], "bearing": True}]
    raw["levels"][0]["openings"], raw["levels"][0]["rooms"] = [], []
    b = read_building(raw, "mm")
    names = [s for s in steps(b, "foundation_plan", "text") if "GROUND-BEARING" in s["text"]]
    assert names and not any(4000 < s["at"][0] < 6000 for s in names)


def test_lights_have_switches_and_rooms_have_sockets():
    b = read_building(cabin(), "mm")
    from cadvert.plans import _fixtures
    kinds = [kind for kind, _, _ in _fixtures(b, b.levels[0])[0]]
    assert kinds.count("switch") >= 3 and kinds.count("socket") >= 3 and "smoke_alarm" in kinds
    given = level(electrical=[{"type": "socket", "at": [2000, 100]}])
    assert "socket" in [kind for kind, _, _ in _fixtures(read_building(given, "mm"), read_building(given, "mm").levels[0])[0]]


def test_a_view_that_cannot_be_drawn_says_why():
    b = read_building({"levels": [{"walls": [{"type": "exterior", "points": BOX}]}]}, "mm")
    with pytest.raises(RecipeError, match="nothing to schedule"):
        view_steps(b, {"view": "schedules"})
    with pytest.raises(RecipeError, match="no level 'Attic'"):
        view_steps(b, {"view": "floor_plan", "level": "Attic"})
    with pytest.raises(RecipeError, match="floor_plan"):
        view_steps(b, {"view": "perspective"})


def test_a_whole_set_in_feet_and_inches():
    shop = {"levels": [{"name": "First floor", "height": 10, "walls": [{"type": "exterior", "points": [[0, 0], [40, 0], [40, 28], [0, 28]], "thickness": "8\""},
                                                                      {"points": [[26, 0], [26, 28]]}],
                        "openings": [{"type": "double_door", "at": [12, 0], "style": "glazed"}, {"type": "door", "at": [26, 14], "width": 3},
                                     {"type": "window", "at": [33, 0], "width": 5}],
                        "rooms": [{"name": "Sales", "at": [10, 10]}, {"name": "Office", "at": [33, 10]}]}],
            "roof": {"type": "flat", "parapet": 2.5}, "foundation": {"type": "slab"}}
    d = build_set({"name": "Shop", "units": "ft", "building": shop,
                   "sheets": [{"view": v} for v in ("floor_plan", "elevations", "section", "roof_plan", "foundation_plan", "electrical_plan", "schedules")]})
    assert len(d.sheets) == 7 and not d.warnings
    said = "\n".join(e.plain_text() if e.dxftype() == "MTEXT" else e.dxf.text for s in d.sheets for e in s.drawing.doc.modelspace().query("TEXT MTEXT"))
    assert "SF" in said and "CENTRE" not in said and " mm" not in said
