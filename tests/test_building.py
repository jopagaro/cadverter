"""Buildings: one description read, checked and drawn as plans that agree with each other."""
import copy
import math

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


def test_the_foundation_names_every_bay_that_has_room_for_it():
    raw = level()
    raw["levels"][0]["walls"] = [{"type": "exterior", "points": BOX}, {"points": [[4000, 0], [4000, 6000]], "bearing": True},
                                 {"points": [[4900, 0], [4900, 6000]], "bearing": True}]
    raw["levels"][0]["openings"], raw["levels"][0]["rooms"] = [], []
    b = read_building(raw, "mm")
    names = [s for s in steps(b, "foundation_plan", "text") if "GROUND-BEARING" in s["text"]]
    assert len(names) == 2 and not any(4000 < s["at"][0] < 4900 for s in names)


def test_lights_have_switches_and_rooms_have_sockets():
    b = read_building(cabin(), "mm")
    from cadvert.plans import _fixtures
    kinds = [kind for kind, _, _ in _fixtures(b, b.levels[0])[0]]
    assert kinds.count("switch") >= 3 and kinds.count("socket") >= 3 and "smoke_alarm" in kinds
    given = level(electrical=[{"type": "socket", "at": [2000, 100]}])
    assert "socket" in [kind for kind, _, _ in _fixtures(read_building(given, "mm"), read_building(given, "mm").levels[0])[0]]


# ── what two whole trial sets found wanting ──────────────────────────────────

GARAGE = {
    "levels": [
        {"name": "Garage", "height": 9,
         "walls": [{"type": "exterior", "points": [[0, 0], [36, 0], [36, 30], [0, 30]]}, {"points": [[24, 0], [24, 30]], "bearing": True}],
         "openings": [{"type": "garage_door", "at": [6.5, 0], "width": 9, "height": 8}, {"type": "garage_door", "at": [17.5, 0], "width": 9, "height": 8},
                      {"type": "door", "at": [0, 21]}, {"type": "door", "at": [24, 21]}, {"type": "window", "at": [36, 10], "width": 4}],
         "rooms": [{"name": "Garage", "at": [12, 12]}, {"name": "Shop", "at": [30, 12]}],
         "stairs": [{"corner": [5, 26], "size": [14, 3], "direction": "right"}]},
        {"name": "Loft", "ceiling": "open", "knee_wall": 5,
         "walls": [{"type": "exterior", "points": [[0, 0], [24, 0], [24, 30], [0, 30]]}],
         "openings": [{"type": "window", "at": [12, 0], "width": 5, "height": 4, "sill": 3}],
         "rooms": [{"name": "Loft", "at": [12, 12]}]}],
    "roof": [{"type": "gable", "pitch": "10:12", "outline": [[0, 0], [24, 0], [24, 30], [0, 30]]},
             {"type": "shed", "pitch": "3:12", "outline": [[24, 0], [36, 0], [36, 30], [24, 30]], "finish": "standing seam metal"}],
    "porches": [{"name": "Side porch", "corner": [-6, 17], "size": [6, 8], "roof": True, "finish": "standing seam metal", "steps": "left"}],
    "constructions": {"exterior": {"finish": "board and batten", "layers": [["Board and batten", "3/4\""], ["Sheathing", "1/2\""],
                                                                           ["2x6 studs, R-21 batts", "5 1/2\""], ["Gypsum board", "5/8\""]]},
                      "roof": {"finish": "asphalt shingles", "layers": [["Shingles", "1/4\""], ["Sheathing", "5/8\""], ["2x12 rafters, R-38 batts", "11 1/4\""],
                                                                       ["Gypsum board", "5/8\""]]},
                      "floor": ["3/4\" subfloor", "2x10 joists @ 16\" o.c."], "ground_floor": "4\" concrete slab on 4\" gravel"},
    "foundation": {"type": "strip", "above_ground": "8\""}}


def garage(where=None, **changes):
    """The garage with something about it changed, or about one of its levels."""
    raw = copy.deepcopy(GARAGE)
    (raw if where is None else raw["levels"][where]).update(changes)
    return raw


def bungalow(**changes):
    """Two rooms and a covered terrace, in millimetres."""
    raw = level(furniture=[])
    raw["porches"] = [{"name": "Terrace", "corner": [1000, 6000], "size": [4000, 2500], "roof": True, **changes}]
    return raw


def test_the_garage_is_sound():
    assert read_building(garage(), "ft").warnings == []


def test_a_roof_given_by_its_outline_stands_on_the_walls_under_it():
    b = read_building(garage(), "ft")
    assert [(r.kind, r.level.name) for r in b.roofs] == [("gable", "Loft"), ("shed", "Garage")]
    ends = {round(p.X()) for p in corners(b.roofs[1].shape)}                      # in line with the wall it leans on, but for its overhang
    assert min(ends) >= 24 * 304.8 - 1


def corners(shape):
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_VERTEX
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    found = TopExp_Explorer(shape, TopAbs_VERTEX)
    while found.More():
        yield BRep_Tool.Pnt_s(TopoDS.Vertex_s(found.Current()))
        found.Next()


def test_roofs_that_overlap_float_or_are_too_flat_are_warned_of():
    whole = {"type": "gable", "outline": BOX}
    warned(cabin(roof=[whole, {"type": "shed", "pitch": 10, "outline": [[5000, 0], [9000, 0], [9000, 6000], [5000, 6000]]}]), "Two roofs", "cover the same")
    warned(cabin(roof=[{"type": "gable", "outline": [[0, 0], [9600, 0], [9600, 6000], [0, 6000]]}]), "outline", "past the walls")
    warned(cabin(roof=[{"type": "gable", "outline": [[0, 0], [12000, 0], [12000, 6000], [0, 6000]]}]), "outline", "it floats")
    low = garage()
    low["roof"][1]["over"] = "Loft"
    warned(low, "floats", "over", units="ft")
    warned(cabin(roof={"type": "gable", "pitch": 10, "finish": "clay tiles"}), "too flat for clay tiles")


@pytest.mark.parametrize("thing, said", [
    ({"furniture": [{"name": "Shelves", "corner": [4100, 5500], "size": [800, 300]}]}, ["D2", "shelves"]),     # in the swing of the way out
    ({"furniture": [{"name": "Bench", "corner": [1800, 200], "size": [1800, 350]}]}, ["bench", "D1"]),         # along a sliding door
])
def test_what_stands_in_a_doorway_is_warned_of(thing, said):
    warned(level(**thing), *said)


def test_a_stair_across_a_door_is_warned_of():
    assert not any("stair across" in w for w in read_building(UPSTAIRS, "mm").warnings)
    raw = copy.deepcopy(UPSTAIRS)
    raw["levels"][0]["openings"][0]["at"] = [850, 0]
    raw["levels"][0]["stairs"][0].update(corner=[400, 350])
    warned(raw, "door D1", "stair")


def test_an_opening_in_a_gable_goes_up_to_the_roof():
    b = read_building(garage(), "ft")
    assert b.levels[1].openings[0].head == pytest.approx(7 * 304.8)               # over walls of 5'-0"
    tall = garage(1, openings=[{"type": "window", "at": [12, 0], "width": 5, "height": 14, "sill": 3}])
    refused(tall, "opening 1", "the roof is", units="ft")
    side = garage(1, openings=[{"type": "window", "at": [0, 12], "width": 3, "height": 4, "sill": 3}])
    refused(side, "higher than the wall", units="ft")


def test_a_door_in_a_partition_goes_up_into_an_open_roof():
    raw = copy.deepcopy(UPSTAIRS)
    raw["levels"][1].update(knee_wall=1200, openings=[{"type": "door", "at": [3000, 3000]}])  # under the ridge
    b = read_building(raw, "mm")
    door = b.levels[1].openings[0]
    shape = next(shape for name, _, shape in building_parts(b) if name == "Interior walls")
    middle = building.prism(building.flat([[2990, 2900], [3010, 2900], [3010, 3100], [2990, 3100]]), b.levels[1].elevation, b.levels[1].elevation + 5000)
    left = _volume(building.shared(shape, middle))
    assert 0 < left < 20 * 200 * (5000 - door.head)                               # wall over it, up to the roof, and none in it
    raw["levels"][1]["openings"][0]["at"] = [3000, 800]
    refused(raw, "opening 1", "the roof is")
    raw["levels"][1].update(ceiling="flat", height=1900)
    raw["levels"][1].pop("knee_wall")
    raw["levels"][1]["openings"][0]["at"] = [3000, 3000]
    refused(raw, "higher than the wall")


def test_rooms_under_an_open_roof_have_no_ceiling():
    b = read_building(garage(), "ft")
    assert b.levels[1].open and b.levels[1].height == pytest.approx(5 * 304.8)
    shut = garage(1, ceiling="flat", openings=[])
    shut["levels"][1].pop("knee_wall")
    shut["levels"][1]["height"] = 5
    warned(shut, "LOFT", "high", units="ft")                                      # 5'-0" is no height for a ceiling
    rooms = next(s["rows"] for s in steps(b, "schedules", "table") if s["title"] == "ROOMS")
    assert next(row for row in rooms if "LOFT" in row)[-1] == "5'-6\" TO 15'-0\""
    refused(garage(1, ceiling="vaulted"), "flat, open", units="ft")


def test_timber_walls_keep_clear_of_the_ground():
    b = read_building(garage(), "ft")
    assert building.wall_foot(b, b.levels[0]) == pytest.approx(0, abs=1)          # on the slab, which is 8" up
    low = read_building(garage(foundation={"type": "strip", "above_ground": "2\""}), "ft")
    assert building.wall_foot(low, low.levels[0]) - low.ground >= 8 * 25.4 - 1    # on a curb
    assert any("too low for timber walls" in w for w in low.warnings)
    stone = read_building(cabin(), "mm")
    assert building.wall_foot(stone, stone.levels[0]) <= 0


def test_build_ups_are_lines_of_text_or_layers():
    layers = {"roof": ["Slates on battens", ["Rafters", 200]], "floor": "Boards on joists", "ground floor": [["Slab", 150]], "partitions": {"layers": ["Studs"], "finish": "paint"}}
    b = read_building(cabin(constructions=layers), "mm")
    assert set(b.constructions) == {"roof", "floor", "ground_floor", "interior"}
    said = words(b, "section").upper()
    for word in ("SLATES ON BATTENS", "RAFTERS 200", "SLAB 150", "STUDS"):
        assert word in said, word
    assert "PARTY WALL: TWO LEAVES OF BLOCK." in words(read_building(cabin(constructions={"party wall": "Two leaves of block"}), "mm"), "section").upper()
    refused(cabin(constructions={"roof": [["Slate", "thick"]]}), "roof")


def test_a_section_shows_its_layers_and_each_level():
    b = read_building(garage(), "ft")
    made = steps(b, "section", axis="y", at=15, looking="up")
    assert any(s.get("layer") == "LAYERS" for s in made)
    pointers = [s["text"] for s in made if s["op"] == "leader"]
    for name in ("OUTSIDE WALL", "ROOF"):
        assert sum(text.startswith(name) for text in pointers) == 1, pointers      # each named once
    marks = {s["text"] for s in made if s["op"] == "level_mark"}
    assert {"LOFT", "EAVES", "RIDGE", "LOWER EAVES", "TOP OF LOWER ROOF"} <= marks
    across = next(s for s in made if s["op"] == "dimension" and s.get("side") == "bottom" and s["type"] == "chain")
    assert [round(p[0] - across["points"][0][0], 2) for p in across["points"]] == [0, 24, 36]  # whole sizes, not to the middle of a wall


def test_the_floor_between_levels_has_its_own_size():
    for view in ("elevation", "section"):
        rows = [s for s in steps(read_building(UPSTAIRS, "mm"), view, "dimension", **({"side": "front"} if view == "elevation" else {})) if s["type"] == "chain"]
        gaps = {round(q[1] - p[1]) for s in rows for p, q in zip(s["points"], s["points"][1:])}
        assert {2500, 300} <= {abs(g) for g in gaps} or view == "elevation" and not rows, (view, gaps)


def test_stairs_and_landings_have_guards():
    for view in ("floor_plan", "section"):
        assert "GUARDS" in words(read_building(UPSTAIRS, "mm"), view, **({"level": "First"} if view == "floor_plan" else {})), view
        assert "GUARDS" not in words(read_building(cabin(), "mm"), view)


def test_a_handrail_is_hidden_by_what_is_in_front_of_it():
    def rails(raw, units="mm", **cut):
        return [line for s in steps(read_building(raw, units), "section", "lines", **cut) if s.get("layer") == "GUARDS" for line in s.get("paths", s.get("lines", []))]
    assert rails(UPSTAIRS, axis="x", at=2500, looking="left")                     # from the hall it stands in
    assert not rails(UPSTAIRS, axis="x", at=5000, looking="left")                 # from the kitchen, through a partition
    heights = [(p[1], q[1]) for p, q in rails(garage(), "ft", axis="y", at=15, looking="up")]
    assert heights and not any(min(h) < 9.4 and max(h) > 9.6 for h in heights)    # the floor between 9' and 10' is cut in front


def test_trusses_are_drawn_when_asked_for():
    b = read_building(cabin(roof={"type": "gable", "trusses": True}), "mm")
    said = words(b, "section")
    assert "TRUSSES" in said and "GUARDS" not in said
    refused(cabin(roof={"type": "flat", "trusses": True}), "trusses")


def test_a_porch_has_its_own_roof_and_pads():
    raw = bungalow()
    raw["constructions"] = {"roof": {"finish": "clay tiles"}}
    b = read_building(raw, "mm")
    porch = b.porches[0]
    assert porch.pitch == 8 and porch.finish.lower() == "sheet metal"             # too flat for the tiles of the house
    assert b.warnings == []
    roof = words(b, "roof_plan").upper()
    assert "TERRACE 8°" in roof and "SHEET METAL ON TERRACE" in roof and "CLAY TILES ON MAIN ROOF" in roof
    under = words(b, "foundation_plan")
    assert "TERRACE SLAB" in under and "ROOF POSTS OF TERRACE ON PADS" in under
    assert "10.0 m²" in words(b, "floor_plan")
    assert any(row[1] == "TERRACE, COVERED" for s in steps(b, "schedules", "table") if "ROOM" in s["title"] for row in s["rows"])
    refused(bungalow(roof=False, pitch=5), "roof")


def test_a_porch_roof_passes_below_the_eaves_if_it_can():
    short = {"size": [4000, 1200], "pitch": 2, "finish": "membrane"}
    raw = bungalow(**short)
    raw["roof"]["overhang"] = 100
    b = read_building(raw, "mm")
    assert b.porches[0].height == building.under_eaves(b, b.porches[0]) == 2100 and b.warnings == []
    raw["porches"][0]["height"] = 2300
    warned(raw, "TERRACE", "runs into the eaves", "2100")


def test_steps_down_from_a_porch_are_drawn():
    raw = bungalow(roof=False, steps="up")
    raw["foundation"] = {"type": "strip", "above_ground": 450}
    b = read_building(raw, "mm")
    assert building.porch_steps(b, b.porches[0])
    ups = [len([s for s in steps(each, "floor_plan", "text") if s["text"] == "UP"]) for each in (b, read_building(bungalow(roof=False), "mm"))]
    assert ups == [1, 0]
    warned(bungalow(steps="down"), "TERRACE", "into the building")


def test_every_gutter_has_a_downpipe_and_every_pitch_a_note():
    b = read_building(garage(), "ft")
    made = steps(b, "roof_plan")
    assert sum(s.get("text") == "DS" for s in made) >= 5                          # two sides, the lean-to and the porch
    said = words(b, "roof_plan")
    for pitch in ("10:12", "3:12", "2:12"):
        assert pitch in said.split("PITCH:")[1], pitch


def test_schedules_say_where_every_door_is():
    raw = level()
    raw["levels"][0]["walls"] = [{"type": "exterior", "points": [[0, 0], [24000, 0], [24000, 6000], [0, 6000]]},
                                 *({"points": [[x, 0], [x, 6000]]} for x in range(4000, 24000, 4000))]
    raw["levels"][0]["openings"] = [{"type": "door", "at": [x, 0]} for x in range(2000, 24000, 4000)]
    raw["levels"][0]["rooms"] = [{"name": f"Unit {k}", "at": [2000 + 4000 * k, 3000]} for k in range(6)]
    raw["levels"][0]["furniture"] = []
    doors = next(s["rows"] for s in steps(read_building(raw, "mm"), "schedules", "table") if s["title"] == "DOOR SCHEDULE")
    said = " ".join(str(row) for row in doors)
    assert all(f"UNIT {k}" in said for k in range(6)) and "MORE" not in said


# ── lights and sockets ───────────────────────────────────────────────────────

def fixtures(raw, units="mm", at=0):
    from cadvert.plans import _fixtures
    b = read_building(raw, units)
    said: list = []
    return b, _fixtures(b, b.levels[at], said)[0], said


def wired(*items):
    return level(electrical=["auto", *items])


def test_what_is_on_a_wall_is_on_a_real_one():
    for raw, units in ((cabin(), "mm"), (copy.deepcopy(UPSTAIRS), "mm"), (garage(), "ft")):
        b, found, _ = fixtures(raw, units)
        here = b.levels[0]
        steps_ = [poly for s in here.stairs for poly, _ in s.treads]
        for kind, (x, y), way in found:
            if kind not in ("socket", "switch", "panel"):
                continue
            behind = (x - way[0] * 40, y - way[1] * 40)
            assert not any(building.inside(behind, region) for region in here.regions), (kind, x, y)
            front = (x + way[0] * 60, y + way[1] * 60)
            assert kind == "switch" or not any(building.inside(front, [poly]) for poly in steps_), (kind, x, y)


def test_the_panel_has_clear_floor_in_front_and_a_stair_a_switch_at_each_end():
    b, found, _ = fixtures(garage(), "ft")
    (x, y), way = next((p, way) for kind, p, way in found if kind == "panel")
    assert not any(building.inside((x + way[0] * d, y + way[1] * d), [poly]) for d in (200, 500, 900) for s in b.levels[0].stairs for poly, _ in s.treads)
    foot = [p for kind, p, _ in found if kind == "switch" and p[1] > 25 * 304.8]
    assert foot                                                                   # beside the stair, not only by the doors
    _, above, _ = fixtures(garage(), "ft", 1)
    assert any(kind == "switch" for kind, _, _ in above)


def test_alarms_hang_clear_of_the_walls():
    b, found, _ = fixtures(copy.deepcopy(UPSTAIRS))
    for kind, at, _ in found:
        if kind.endswith("_alarm"):
            assert all(math.dist(at, (at[0], y)) > 300 for y in (200, 5800))


def test_fixtures_can_be_added_moved_taken_away_and_counted():
    def of(found, kind):
        return [p for k, p, _ in found if k == kind]
    _, plain, _ = fixtures(cabin())
    _, more, _ = fixtures(wired({"type": "socket", "at": [3000, 5700]}))
    assert len(of(more, "socket")) >= len(of(plain, "socket")) and any(abs(x - 3000) < 1 for x, _ in of(more, "socket"))
    _, counted, _ = fixtures(wired({"type": "light", "room": "Living", "count": 4}))
    assert len([p for p in of(counted, "light") if p[0] < 5400]) == 4
    _, none, _ = fixtures(wired({"type": "receptacle", "room": "Living", "count": 0}))
    assert not [p for p in of(none, "socket") if p[0] < 5300]
    _, moved, _ = fixtures(wired({"type": "panel", "at": [8000, 100]}))
    assert len(of(moved, "panel")) == 1 and of(moved, "panel")[0][0] == pytest.approx(8000)
    first = of(plain, "switch")[0]
    _, shifted, _ = fixtures(wired({"type": "switch", "from": list(first), "at": [5200, 4500]}))
    assert len(of(shifted, "switch")) == len(of(plain, "switch")) and first not in of(shifted, "switch")
    pair = [{"type": "switch", "at": [5300, 4000]}, {"type": "switch", "at": [5500, 4000]}]                  # back to back on a wall
    _, sides, _ = fixtures(level(electrical=["auto", {"type": "switch", "room": "Living", "count": 0}, {"type": "switch", "room": "Bedroom", "count": 0},
                                             *pair, {"type": "switch", "from": [5400, 4000], "at": [5600, 5000]}]))
    assert sorted(round(y) for x, y in of(sides, "switch") if 5300 < x < 5500 and y > 2500) == [4000, 5000]
    assert next(x for x, y in of(sides, "switch") if round(y) == 4000) < 5400     # the one in the living room stays
    _, fewer, _ = fixtures(wired({"type": "switch", "at": list(first), "remove": True}))
    assert len(of(fewer, "switch")) == len(of(plain, "switch")) - 1
    _, only, _ = fixtures(level(electrical=[{"type": "light", "at": [2700, 3000]}]))
    assert [k for k, _, _ in only] == ["light"]                                   # without "auto" the list is all there is


def test_what_is_wrong_with_a_fixture_is_said():
    refused(level(electrical=[{"type": "switch", "at": [1, 1], "remove": True}]), "auto")
    refused(wired({"type": "socket", "room": "Attic"}), "LIVING")
    refused(wired({"type": "lava_lamp", "at": [1, 1]}), "socket")
    refused(wired({"type": "switch", "from": [1, 1]}), "at")
    _, _, said = fixtures(wired({"type": "tv", "at": [100, 100], "remove": True}))
    assert any("no tv" in w for w in said), said
    _, _, said = fixtures(wired({"type": "switch", "room": "Bedroom", "count": 0}))
    assert any("BEDROOM have no switch" in w for w in said), said


def test_garage_doors_have_panels():
    b = read_building(garage(), "ft")
    flat = [s for s in steps(b, "elevation", "lines", side="front")]
    plain = read_building(garage(0, openings=[{**o, "type": "opening"} if o["type"] == "garage_door" else o for o in GARAGE["levels"][0]["openings"]]), "ft")
    count = lambda made: sum(len(s.get("lines", s.get("paths", []))) for s in made)
    assert count(flat) > count(steps(plain, "elevation", "lines", side="front")) + 8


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
