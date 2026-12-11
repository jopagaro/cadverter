"""Assemble: parts end up where the recipe puts them, meet the way a fitter would expect, and
come back from the STEP file with the same names, quantities, colours and places. A recipe that
doesn't fit together says so."""
import json

import numpy as np
import pytest

pytest.importorskip("OCP")
from cadvert.assemble import build_assembly  # noqa: E402
from cadvert.assembly import components_summary, extract_assembly, read_step_with_structure  # noqa: E402
from cadvert.build import RecipeError  # noqa: E402

BLOCK = {"steps": [{"op": "box", "size": [60, 40, 20]},
                   {"op": "hole", "id": "clear", "diameter": 6.6, "at": [-20, 0, 20]},
                   {"op": "hole", "id": "tapped", "diameter": 5, "depth": 15, "at": [20, 0, 20]},
                   {"op": "hole", "id": "seat", "diameter": 6.6, "counterbore": {"diameter": 11, "depth": 7},
                    "at": [0, 0, 20]},
                   {"op": "hole", "id": "side", "diameter": 10, "depth": 12, "direction": "-x", "at": [30, 0, 10]}]}
SCREW = {"standard": "socket_head_screw", "size": "M6", "length": 16}
COVER = {
    "name": "Cover plate",
    "parts": {
        "base":  {"material": "aluminium", "color": "#8aa0b4",
                  "steps": [{"op": "box", "size": [80, 50, 12]},
                            {"op": "hole", "id": "bolts", "diameter": 5, "depth": 10, "at": [[-30, 0, 12], [30, 0, 12]]}]},
        "cover": {"steps": [{"op": "box", "size": [80, 50, 4]},
                            {"op": "hole", "id": "bolts", "diameter": 6.6, "at": [[-30, 0, 4], [30, 0, 4]]}]},
        "screw": {"standard": "socket_head_screw", "size": "M6", "length": 12}},
    "place": [{"part": "base"}, {"part": "cover", "to": "base.top"}, {"part": "screw", "to": "cover.bolts"}],
}


def _cylinder(diameter, height, **kw):
    return {"steps": [{"op": "cylinder", "diameter": diameter, "height": height}], **kw}


def _put(placement, parts=None, first=None):
    """Where one placement on a block ends up: [(at, axis), …]."""
    place = [first or {"part": "block"}, placement]
    known = {"block": BLOCK, "screw": SCREW, **(parts or {})}
    built = build_assembly({"parts": {p["part"]: known[p["part"]] for p in place}, "place": place})
    return [(c["at"], c["axis"]) for c in built.components[1:]], built


def _read(built, tmp_path):
    path = tmp_path / "assembly.step"
    built.write(path)
    found = read_step_with_structure(path)
    return extract_assembly(found.shape, found.shape_tool), found, path


def _places(document):
    """Every placed part of an XDE document: (path of names, its placement as 12 numbers)."""
    from OCP.TDataStd import TDataStd_Name
    from OCP.TDF import TDF_Label, TDF_LabelSequence
    from OCP.TopLoc import TopLoc_Location
    from OCP.XCAFDoc import XCAFDoc_DocumentTool, XCAFDoc_ShapeTool
    out, roots = [], TDF_LabelSequence()
    XCAFDoc_DocumentTool.ShapeTool_s(document.Main()).GetFreeShapes(roots)

    def name(label):
        attribute = TDataStd_Name()
        label.FindAttribute(TDataStd_Name.GetID_s(), attribute)
        return attribute.Get().ToExtString()

    def walk(label, at, path):
        parts = TDF_LabelSequence()
        XCAFDoc_ShapeTool.GetComponents_s(label, parts)
        for k in range(1, parts.Length() + 1):
            part, target = parts.Value(k), TDF_Label()
            XCAFDoc_ShapeTool.GetReferredShape_s(part, target)
            here = at * XCAFDoc_ShapeTool.GetLocation_s(part)
            if XCAFDoc_ShapeTool.IsAssembly_s(target):
                walk(target, here, path + (name(part),))
            else:
                t = here.Transformation()
                out.append((path + (name(part), name(target)), [t.Value(r, c) for r in range(1, 4) for c in range(1, 5)]))

    walk(roots.Value(1), TopLoc_Location(), ())
    return out


# ── The whole way round ──────────────────────────────────────────────────────

def test_a_cover_screwed_to_its_base(tmp_path):
    built = build_assembly(COVER)
    assert built.warnings == []
    assert [(p["name"], p["quantity"]) for p in built.parts] == [
        ("Base", 1), ("Cover", 1), ("Socket head screw M6x12", 2)]
    assert [c["at"] for c in built.components] == [[0, 0, 0], [0, 0, 12], [-30, 0, 16], [30, 0, 16]]
    assert all(c["axis"] == "+z" for c in built.components)
    json.dumps([built.name, built.warnings, built.parts, built.components])      # plain data

    info, found, path = _read(built, tmp_path)
    assert info.root_name == "Cover plate"
    assert [i.name for i in info.instances] == [c["name"] for c in built.components]
    assert components_summary(info) == built.parts
    assert b"PRODUCT('Socket head screw M6x12'" in path.read_bytes()
    assert path.read_bytes().count(b"= PRODUCT(") == 4                  # each part once, and the whole
    wrote, read = _places(built.document), _places(found.document)
    assert [p for p, _ in wrote] == [p for p, _ in read]
    for (_, a), (_, b) in zip(wrote, read):
        assert np.allclose(a, b, atol=1e-6)


def test_the_server_reads_it_like_any_assembly(tmp_path):
    import cadvert
    built = build_assembly(COVER)
    built.write(tmp_path / "cover.step")
    result = cadvert.analyze(tmp_path / "cover.step")
    assert result.assembly.instance_count == 4 and result.assembly.part_count == 3
    assert "Socket head screw M6x12" in result.to_text()
    assert result.metadata.originating_system == "CADVERT"


# ── How two points meet ──────────────────────────────────────────────────────

def test_a_screw_goes_head_up_into_every_kind_of_hole():
    assert _put({"part": "screw", "to": "block.clear"})[0] == [([-20, 0, 20], "+z")]
    assert _put({"part": "screw", "to": "block.tapped"})[0] == [([20, 0, 20], "+z")]
    # A counterbored hole takes the head on its floor, unless the surface is asked for.
    assert _put({"part": "screw", "to": "block.seat"})[0] == [([0, 0, 13], "+z")]
    assert _put({"part": "screw", "to": "block.seat.entry"})[0] == [([0, 0, 20], "+z")]
    assert _put({"part": "screw", "to": "block.clear", "offset": 5})[0] == [([-20, 0, 25], "+z")]
    assert _put({"part": "screw", "to": "block.clear", "offset": [0, 0, 5]})[0] == [([-20, 0, 25], "+z")]


def test_a_nut_goes_under_the_far_end():
    places, built = _put({"part": "nut", "to": "block.clear.far"}, {"nut": {"standard": "hex_nut", "size": "M6"}})
    assert places == [([-20, 0, 0], "-z")] and not built.warnings
    with pytest.raises(RecipeError, match=r"no 'far'.*goes right through has a far end"):
        _put({"part": "screw", "to": "block.tapped.far"})


def test_what_fits_in_a_hole_goes_in():
    # A dowel stands on the bottom of a blind hole, also one in the side.
    assert _put({"part": "pin", "to": "block.tapped"}, {"pin": _cylinder(5, 30)})[0] == [([20, 0, 5], "+z")]
    assert _put({"part": "pin", "to": "block.side"}, {"pin": _cylinder(10, 30)})[0] == [([18, 0, 10], "+x")]
    # One with a head stops at the head; one wider than the hole stays on the rim.
    headed = {"steps": [{"op": "cylinder", "diameter": 6, "height": 18},
                        {"op": "cylinder", "diameter": 10, "base": [0, 0, 18], "height": 3}]}
    assert _put({"part": "pin", "to": "block.clear"}, {"pin": headed})[0] == [([-20, 0, 2], "+z")]
    assert _put({"part": "pin", "to": "block.clear"}, {"pin": _cylinder(8, 30)})[0] == [([-20, 0, 20], "+z")]
    # Through: flush with the surface, or with the far side if it is longer than the hole.
    assert _put({"part": "pin", "to": "block.clear"}, {"pin": _cylinder(6, 12)})[0] == [([-20, 0, 8], "+z")]
    assert _put({"part": "pin", "to": "block.clear"}, {"pin": _cylinder(6, 30)})[0] == [([-20, 0, 0], "+z")]


def test_a_bearing_sits_in_its_bore():
    bore = {"steps": [{"op": "box", "size": [40, 12, 40]},
                      {"op": "hole", "id": "seat", "diameter": 22, "depth": 7, "direction": "+y", "at": [0, -6, 20]}]}
    places, built = _put({"part": "bearing", "to": "housing.seat"},
                         {"housing": bore, "bearing": {"standard": "ball_bearing", "size": "608"}}, {"part": "housing"})
    assert places == [([0, -2.5, 20], "-y")]
    assert not [w for w in built.warnings if "bearing" in w]


def test_a_lid_turns_with_its_box():
    built = build_assembly({"parts": {"box": BLOCK, "lid": {"steps": [{"op": "box", "size": [60, 40, 3]}]}},
                            "place": [{"part": "box", "at": [5, 0, 0], "axis": "+x", "spin": 90},
                                      {"part": "lid", "to": "box.top"}]})
    _, lid = [np.array(m).reshape(3, 4) for _, m in _places(built.document)]
    box = np.array(_places(built.document)[0][1]).reshape(3, 4)
    assert np.allclose(lid[:, :3], box[:, :3])
    assert np.allclose(lid[:, 3], [25, 0, 0])


def test_directions_spin_and_turns():
    at = {"part": "screw", "at": [0, 0, 100]}
    for way in ("+x", "-x", "+y", "-y", "+z", "-z"):
        assert _put({**at, "axis": way})[0] == [([0, 0, 100], way)]

    def turn(**how):
        built = build_assembly({"parts": {"b": BLOCK}, "place": [{"part": "b", **how}]})
        return np.array(_places(built.document)[0][1]).reshape(3, 4)[:, :3]

    assert np.allclose(turn(spin=90) @ [1, 0, 0], [0, 1, 0])
    assert np.allclose(turn(axis="+x", x_axis="+y"), np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]]).T)
    assert np.allclose(turn(axis="-z") @ [1, 0, 0], [1, 0, 0])             # half a turn about X
    assert np.allclose(turn(rotate=[90, 0, 90]) @ [0, 1, 0], [0, 0, 1])    # about X, then about Z
    assert np.allclose(turn(rotate=[90, 0, 90]) @ [0, 0, 1], [1, 0, 0])
    with pytest.raises(RecipeError, match="rotate"):
        turn(rotate=[0, 0, 90], spin=10)
    with pytest.raises(RecipeError, match="square to the axis"):
        turn(axis="+x", x_axis="+x")


def test_named_points_meet_face_to_face():
    parts = {"arm": {"steps": [{"op": "box", "size": [80, 10, 10]}],
                     "points": {"end": {"at": [-40, 0, 5], "axis": "-x"}, "up": [0, 0, 10]}}}
    # The arm's -X end against the block's +X side: no turn is needed.
    assert _put({"part": "arm", "to": "block.right", "from": "end"}, parts)[0] == [([70, 0, 5], "+z")]
    assert _put({"part": "arm", "to": "block.right", "from": "left"}, parts)[0] == [([70, 0, 5], "+z")]
    assert _put({"part": "arm", "to": "block.top", "from": "up"}, parts)[0] == [([0, 0, 30], "-z")]
    assert _put({"part": "arm", "to": "block.top", "flip": True}, parts)[0] == [([0, 0, 20], "-z")]
    # With a direction given, only the points are brought together.
    assert _put({"part": "arm", "to": "block.right", "from": "end", "axis": "+z", "spin": 90}, parts)[0] == [
        ([30, 40, 5], "+z")]
    assert _put({"part": "arm", "at": [0, 0, 50], "from": "up"}, parts)[0] == [([0, 0, 40], "+z")]
    assert _put({"part": "screw", "to": "arm.up"}, parts, {"part": "arm"})[0] == [([0, 0, 10], "+z")]


def test_a_lid_is_lined_up_by_its_holes():
    """Holes put to holes: one lid, not one per hole, the right way up."""
    parts = {"box": {"steps": [{"op": "box", "size": [60, 60, 20]},
                               {"op": "hole", "id": "posts", "diameter": 2.5, "depth": 10, "at": [20, 20, 20],
                                "pattern": {"type": "polar", "count": 4}}]},
             "lid": {"steps": [{"op": "box", "size": [60, 60, 3], "corner": [0, 0, 0]},
                               {"op": "hole", "id": "screws", "diameter": 3.4, "counterbore": {"diameter": 6, "depth": 1},
                                "at": [[50, 10, 3], [10, 10, 3], [50, 50, 3], [10, 50, 3]]}]}}
    place = [{"part": "box"}, {"part": "lid", "to": "box.posts", "from": "screws"}]
    built = build_assembly({"parts": parts, "place": place})
    assert [(c["at"], c["axis"]) for c in built.components[1:]] == [([-30, -30, 20], "+z")]
    assert not built.warnings
    # Said outright, the other side goes down.
    place[1] = {**place[1], "from": "screws.entry"}
    assert build_assembly({"parts": parts, "place": place}).components[1]["axis"] == "-z"
    parts["lid"]["steps"][1]["at"][0] = [48, 10, 3]
    with pytest.raises(RecipeError, match="don't line up"):
        build_assembly({"parts": parts, "place": place})
    place[1] = {"part": "lid", "to": "box.top", "from": "screws"}
    with pytest.raises(RecipeError, match=r"4 points.*screws\.1"):
        build_assembly({"parts": parts, "place": place})


def test_a_hole_is_measured_on_the_finished_part():
    parts = {"plate": {"steps": [
        {"op": "box", "size": [60, 40, 10]},
        {"op": "hole", "id": "high", "diameter": 6, "at": [0, 0, 30]},                  # drilled from above
        {"op": "cylinder", "id": "bore", "mode": "cut", "diameter": 8, "base": [20, 0, 4], "height": 10},
        {"op": "cylinder", "id": "up", "mode": "cut", "diameter": 8, "base": [-20, 0, -1], "height": 30},
        {"op": "chamfer", "distance": 1, "edges": {"type": "circle"}}]}}

    def at(point):
        return _put({"part": "block", "to": f"plate.{point}"}, parts, {"part": "plate"})[0]

    assert at("high") == [([0, 0, 10], "+z")] and at("high.far") == [([0, 0, 0], "-z")]
    assert at("bore") == [([20, 0, 10], "+z")] and at("bore.bottom") == [([20, 0, 4], "+z")]
    assert at("up") == [([-20, 0, 10], "+z")] and at("up.far") == [([-20, 0, 0], "-z")]


def test_tapped_holes_and_threaded_rods():
    parts = {"block": {"steps": [{"op": "box", "size": [40, 40, 20]},
                                 {"op": "hole", "id": "tapped", "thread": "M8", "depth": 16, "at": [0, 0, 20]}]},
             "bolt": {"standard": "hex_bolt", "size": "M8", "length": 12},
             "big": {"standard": "hex_bolt", "size": "M10", "length": 12},
             "stud": {"steps": [{"op": "threaded_rod", "size": "M8", "length": 50}]}}

    def put(name):
        places, built = _put({"part": name, "to": "block.tapped"}, parts)
        return places, built.warnings

    assert put("bolt") == ([([0, 0, 20], "+z")], [])
    assert put("stud") == ([([0, 0, 4], "+z")], [])            # screwed in to the bottom
    places, [said] = put("big")
    assert places == [([0, 0, 20], "+z")] and "run into each other" in said


def test_a_cap_on_a_threaded_neck():
    """Threads that mate aren't a clash, even where the neck is only a thin wall; a cap put on too
    far is."""
    thread = {"op": "threaded_rod", "diameter": 30, "pitch": 3}
    parts = {"jar": {"steps": [{"op": "cylinder", "diameter": 40, "height": 50},
                               {**thread, "base": [0, 0, 50], "length": 14},
                               {"op": "hole", "id": "mouth", "diameter": 24, "depth": 60, "at": [0, 0, 64]}]},
             "cap": {"steps": [{"op": "cylinder", "diameter": 36, "height": 16},
                               {**thread, "id": "bore", "mode": "cut", "clearance": 0.3, "length": 14}]}}
    put = {"part": "cap", "to": "jar.mouth", "from": "bore.bottom"}
    places, built = _put(put, parts, {"part": "jar"})
    assert places == [([0, 0, 50], "+z")] and not built.warnings
    _, built = _put({**put, "offset": -4}, parts, {"part": "jar"})
    assert "Jar and Cap run into each other" in built.warnings[0]


def test_a_flat_head_screw_hole_opens_at_the_surface():
    sunk = {"steps": [{"op": "box", "size": [40, 40, 6]},
                      {"op": "hole", "id": "h", "diameter": 5, "countersink": {"diameter": 10}, "at": [0, 0, 6]}]}
    places, _ = _put({"part": "screw", "to": "sunk.h"}, {"sunk": sunk}, {"part": "sunk"})
    assert places == [([0, 0, 6], "+z")]


def test_an_arm_bears_on_the_side_of_a_round_post():
    parts = {"post": {"steps": [{"op": "cylinder", "diameter": 20, "height": 100},
                                {"op": "hole", "id": "pivot", "diameter": 6, "direction": "+x", "at": [-10, 0, 90]}]},
             "arm": {"steps": [{"op": "box", "size": [8, 120, 16], "center": [4, 50, 0]},
                               {"op": "hole", "id": "pivot", "diameter": 6, "direction": "+x", "at": [0, 0, 0]}]},
             "pin": {"steps": [{"op": "cylinder", "diameter": 6, "height": 28},
                               {"op": "cylinder", "diameter": 10, "base": [0, 0, 28], "height": 3}]}}
    built = build_assembly({"parts": parts, "place": [
        {"part": "post"}, {"part": "arm", "to": "post.pivot.far", "from": "pivot", "spin": 30},
        {"part": "pin", "to": "arm.pivot.far"}]})
    assert [(c["at"], c["axis"]) for c in built.components] == [
        ([0, 0, 0], "+z"), ([10, 0, 90], [0, -0.5, 0.866]), ([-10, 0, 90], "+x")]
    assert built.warnings == []


def test_a_hole_into_a_hollow_ends_at_the_wall():
    tray = {"steps": [{"op": "box", "size": [60, 60, 30]}, {"op": "shell", "thickness": 3, "open": ["+z"]},
                      {"op": "hole", "id": "side", "diameter": 6.6, "depth": 8, "direction": "-x", "at": [30, 0, 15]},
                      {"op": "hole", "id": "floor", "diameter": 6.6, "at": [0, 0, 3]}]}
    parts = {"tray": tray, "nut": {"standard": "hex_nut", "size": "M6"}}
    for ref, where in (("side.far", ([27, 0, 15], "-x")), ("floor", ([0, 0, 3], "+z")), ("floor.far", ([0, 0, 0], "-z"))):
        places, built = _put({"part": "nut", "to": f"tray.{ref}"}, parts, {"part": "tray"})
        assert places == [where] and not built.warnings


# ── Many copies ──────────────────────────────────────────────────────────────

def test_one_for_every_hole_of_every_copy():
    parts = {"shelf": {"steps": [{"op": "box", "size": [100, 30, 5]},
                                 {"op": "hole", "id": "holes", "diameter": 6.6, "at": [[-40, 0, 5], [40, 0, 5]]}]},
             "screw": SCREW}
    place = [{"part": "screw", "to": "shelf.holes"},
             {"part": "shelf", "id": "shelves", "repeat": {"i": 3}, "at": [0, 0, "=40*i"]}]
    built = build_assembly({"parts": parts, "place": place})
    assert [p["quantity"] for p in built.parts] == [6, 3]
    for ref, where in (("shelves.2.holes", [[-40, 0, 45], [40, 0, 45]]), ("shelves.3.holes.2", [[40, 0, 85]]),
                       ("shelves[1].holes[1]", [[-40, 0, 5]]), (["shelves.1.holes.1", "shelves.2.holes.1"],
                                                               [[-40, 0, 5], [-40, 0, 45]])):
        place[0]["to"] = ref
        built = build_assembly({"parts": parts, "place": place})
        assert [c["at"] for c in built.components if "screw" in c["name"]] == where, ref
    place[0]["to"] = "shelves.4.holes"
    with pytest.raises(RecipeError, match="there are 3 copies"):
        build_assembly({"parts": parts, "place": place})


def test_a_stack_of_the_same_parts():
    """"plate.top" with a second plate higher up means the plate that is there already."""
    parts = {"plate": {"steps": [{"op": "box", "size": [40, 40, 5]}]}, "post": _cylinder(10, 20)}
    place = [{"part": "plate"}, {"part": "post", "to": "plate.top"}, {"part": "plate", "to": "post.top"}]
    built = build_assembly({"parts": parts, "place": place})
    assert [c["at"][2] for c in built.components] == [0, 5, 25] and not built.warnings
    place += [{"part": "post", "to": "plate.top"}, {"part": "plate", "to": "plate.top", "offset": 20}]
    built = build_assembly({"parts": parts, "place": place})
    assert sorted(c["at"][2] for c in built.components) == [0, 5, 25, 30, 50]
    # What is listed later and stands by itself counts too.
    built = build_assembly({"parts": parts, "place": [
        {"part": "post", "to": "plate.top"}, {"part": "plate"}, {"part": "plate", "at": [100, 0, 0]}]})
    assert [c["at"] for c in built.components] == [[0, 0, 5], [100, 0, 5], [0, 0, 0], [100, 0, 0]]


def test_patterns_of_placements():
    leg = {"leg": _cylinder(8, 100)}
    built = build_assembly({"params": {"n": 3}, "parts": leg, "place": [
        {"part": "leg", "at": [50, 0, 0], "axis": "+x", "pattern": {"type": "polar", "count": "=n + 1"}},
        {"part": "leg", "at": [0, 0, 50], "pattern": {"type": "linear", "direction": "+x", "count": 2, "spacing": 20,
                                                      "direction2": "+z", "count2": 2, "spacing2": 200}}]})
    assert [(c["at"], c["axis"]) for c in built.components] == [
        ([50, 0, 0], "+x"), ([0, 50, 0], "+y"), ([-50, 0, 0], "-x"), ([0, -50, 0], "-y"),
        ([0, 0, 50], "+z"), ([0, 0, 250], "+z"), ([20, 0, 50], "+z"), ([20, 0, 250], "+z")]


def test_a_mirror_makes_the_other_hand_only_when_there_is_one():
    bracket = {"steps": [{"op": "box", "size": [30, 20, 4]}, {"op": "box", "size": [4, 20, 20], "center": [-13, 0, 10]},
                         {"op": "hole", "id": "hole", "diameter": 5, "at": [8, 5, 4]}]}
    place = [{"part": "base"}, {"part": "bracket", "id": "b", "at": [60, 0, 0], "mirror": {"plane": "YZ"}},
             {"part": "pin", "to": "b.hole"}]
    parts = {"base": {"steps": [{"op": "box", "size": [200, 60, 10], "center": [0, 0, -5]}]}, "bracket": bracket,
             "pin": _cylinder(5, 4)}
    built = build_assembly({"parts": parts, "place": place})
    assert [(p["name"], p["quantity"]) for p in built.parts] == [
        ("Base", 1), ("Bracket", 1), ("Bracket (mirrored)", 1), ("Pin", 2)]
    # The pins follow the hole to the other side, and the parts don't run into each other.
    assert [c["at"] for c in built.components[3:]] == [[68, 5, 0], [-68, 5, 0]] and not built.warnings

    bracket["steps"][2] = {"op": "hole", "id": "hole", "diameter": 5, "at": [8, 0, 4]}      # now its two halves are the same
    built = build_assembly({"parts": parts, "place": place})
    assert [(p["name"], p["quantity"]) for p in built.parts] == [("Base", 1), ("Bracket", 2), ("Pin", 2)]
    assert [c["at"] for c in built.components[3:]] == [[68, 0, 0], [-68, 0, 0]] and not built.warnings


def test_threads_stay_right_handed_in_a_mirror():
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.gp import gp_Pnt
    from OCP.TopAbs import TopAbs_IN
    lug = {"steps": [{"op": "box", "size": [30, 30, 12]}, {"op": "box", "size": [5, 5, 5], "center": [10, 10, 14]},
                     {"op": "hole", "id": "hole", "thread": "M10", "at": [0, 0, 12]}]}
    built = build_assembly({"parts": {"lug": lug}, "place": [{"part": "lug", "at": [20, 0, 0], "mirror": "YZ"}]})
    assert [p["name"] for p in built.parts] == ["Lug", "Lug (mirrored)"]
    solid = BRepClass3d_SolidClassifier(built.shape)

    def metal(x, degrees, z):
        a = np.radians(degrees)
        solid.Perform(gp_Pnt(x + 4.6 * np.cos(a), 4.6 * np.sin(a), z), 1e-6)
        return solid.State() == TopAbs_IN

    for x in (20, -20):
        heights = np.arange(4, 7, 0.1)
        here = [metal(x, 0, z) for z in heights]
        assert 0 < sum(here) < len(here)
        # A quarter turn counter-clockwise takes a right-hand thread up by a quarter of its pitch.
        assert here == [metal(x, 90, z + 1.5 / 4) for z in heights]
        assert here != [metal(x, 90, z - 1.5 / 4) for z in heights]


def test_sub_assemblies_keep_their_place_in_the_tree(tmp_path):
    parts = {"deck": {"steps": [{"op": "box", "size": [200, 100, 10]},
                                {"op": "hole", "id": "holes", "diameter": 6, "at": [80, 30, 10], "pattern":
                                 {"type": "linear", "direction": "-x", "count": 2, "spacing": 160,
                                  "direction2": "-y", "count2": 2, "spacing2": 60}}]},
             "plate": {"steps": [{"op": "box", "size": [30, 30, 3]}, {"op": "box", "size": [4, 20, 4], "center": [3, 5, -2]}]},
             "wheel": _cylinder(20, 8),
             "caster": {"place": [{"part": "plate"}, {"part": "wheel", "at": [-4, 0, -14], "axis": "+x"}],
                        "points": {"mount": {"at": [0, 0, 3], "axis": "+z"}}}}
    built = build_assembly({"parts": parts, "place": [
        {"part": "deck"}, {"part": "caster", "id": "casters", "to": "deck.holes.far", "from": "mount"}]})
    assert {p["name"]: p["quantity"] for p in built.parts} == {"Deck": 1, "Plate": 4, "Wheel": 4}
    info, found, _ = _read(built, tmp_path)
    assert {i.path for i in info.instances} == {(), ("Caster",)}
    assert [i.name for i in info.instances] == [c["name"] for c in built.components]
    for (a, m), (b, n) in zip(_places(built.document), _places(found.document)):
        assert a == b and np.allclose(m, n, atol=1e-6)

    # A mirrored sub-assembly: its own tree, with the same wheel in it.
    built = build_assembly({"parts": parts, "place": [
        {"part": "deck"}, {"part": "caster", "to": "deck.holes.1.far", "from": "mount", "mirror": "XZ"}]})
    assert {p["name"]: p["quantity"] for p in built.parts} == {"Deck": 1, "Plate": 1, "Wheel": 2, "Plate (mirrored)": 1}
    assert not built.warnings
    parts["caster"]["place"].append({"part": "caster"})
    with pytest.raises(RecipeError, match="can't contain itself"):
        build_assembly({"parts": parts, "place": [{"part": "caster"}]})


def test_a_hundred_fasteners():
    plate = {"steps": [{"op": "box", "size": [140, 140, 8]},
                       {"op": "hole", "id": "holes", "diameter": 6.6, "at": [-60, -60, 8], "pattern":
                        {"type": "linear", "direction": "+x", "count": 7, "spacing": 20,
                         "direction2": "+y", "count2": 7, "spacing2": 20}}]}
    built = build_assembly({"parts": {"plate": plate, "screw": SCREW, "washer": {"standard": "washer", "size": "M6"},
                                      "nut": {"standard": "hex_nut", "size": "M6"}},
                            "place": [{"part": "plate"}, {"part": "washer", "to": "plate.holes"},
                                      {"part": "screw", "to": "washer.top"}, {"part": "nut", "to": "plate.holes.far"}]})
    assert [p["quantity"] for p in built.parts] == [1, 49, 49, 49] and built.warnings == []


# ── Units, names, colours ────────────────────────────────────────────────────

def test_an_inch_assembly(tmp_path):
    built = build_assembly({"units": "in", "params": {"t": 0.5}, "parts": {
        "plate": {"steps": [{"op": "box", "size": [4, 2, "=t"]},
                            {"op": "hole", "id": "holes", "diameter": 0.281, "at": [[-1.5, 0, "=t"], [1.5, 0, "=t"]]}]},
        "block": {"units": "mm", "steps": [{"op": "box", "size": [25.4, 25.4, 25.4]}]},
        "screw": {"standard": "socket_head_screw", "size": "M6", "length": 1}},
        "place": [{"part": "plate"}, {"part": "block", "to": "plate.top"}, {"part": "screw", "to": "plate.holes"},
                  {"part": "block", "at": [0, 0, 3]}]})
    assert [c["at"] for c in built.components] == [[0, 0, 0], [0, 0, 0.5], [-1.5, 0, 0.5], [1.5, 0, 0.5], [0, 0, 3]]
    info, _, _ = _read(built, tmp_path)
    boxes = {i.name.split()[0]: i.bbox for i in info.instances}
    assert boxes["Plate"]["X"] == pytest.approx((-50.8, 50.8), abs=1e-4)
    assert boxes["Socket"]["Z"] == pytest.approx((-25.4, 6), abs=1e-4)        # an M6 head is 6 mm, not 6 in
    [loose] = built.warnings
    assert "1.5 in away" in loose


def test_names_survive_the_file(tmp_path):
    box = {"steps": [{"op": "box", "size": [10, 10, 10]}]}
    built = build_assembly({"name": "Prüfstand Ø20", "parts": {
        "part1": box, "top_plate": {**box, "name": "Deckel für 'Ø20' ½\" \\ neu"}, "other": {**box, "name": "Part1 of Prüfstand Ø20"}},
        "place": [{"part": "part1"}, {"part": "top_plate", "at": [0, 0, 10]}, {"part": "other", "at": [0, 0, 20]}]})
    names = [p["name"] for p in built.parts]
    assert names == ["Part1 of Prüfstand Ø20", "Deckel für 'Ø20' ½\" \\ neu", "Part1 of Prüfstand Ø20 (other)"]
    info, _, path = _read(built, tmp_path)
    assert [i.name for i in info.instances] == names and info.root_name == "Prüfstand Ø20"
    assert path.read_bytes().isascii()


def test_colours():
    box = {"steps": [{"op": "box", "size": [10, 10, 10]}]}

    def colors(**look):
        return [p["color"] for p in build_assembly({"parts": {"a": {**box, **look}, "b": box}, "place": [
            {"part": "a"}, {"part": "b", "at": [0, 0, 10]}]}).parts]

    assert colors(color="#ABC")[0] == "#aabbcc" and colors(color="steel blue")[0] == "#4682b4"
    plain = colors()
    assert plain[0] != plain[1] and all(len(c) == 7 and c[0] == "#" for c in plain)
    for bad in ("#12345", "shiny", 7):
        with pytest.raises(RecipeError, match="Part 'a'.*color"):
            colors(color=bad)


# ── What a fitter would say ──────────────────────────────────────────────────

def test_parts_that_run_into_each_other():
    box = {"steps": [{"op": "box", "size": [20, 20, 10]}]}
    [said] = build_assembly({"parts": {"low": box, "high": box}, "place": [
        {"part": "low"}, {"part": "high", "at": [0, 0, 8]}]}).warnings
    assert said == ("Low and High run into each other by 800 mm³, around [0, 0, 9] (20 x 20 x 2 mm). "
                    "Move one of them, or make room for it.")
    _, built = _put({"part": "screw", "at": [10, 15, 20]})
    [said] = built.warnings
    assert "give Block a hole for it" in said and "more than 6 mm" in said and '"thread": "M6"' in said
    # Too small a hole, or too shallow a one.
    thick = {"steps": [{"op": "box", "size": [30, 30, 30]}, {"op": "hole", "id": "h", "diameter": 4, "at": [0, 0, 30]},
                       {"op": "hole", "id": "short", "diameter": 5, "depth": 10, "at": [10, 0, 30]}]}
    for hole in ("h", "short"):
        _, built = _put({"part": "screw", "to": f"thick.{hole}"}, {"thick": thick}, {"part": "thick"})
        assert any("run into each other" in w for w in built.warnings), hole


@pytest.mark.parametrize("hole, fine", [
    ({"diameter": 4.5}, False), ({"diameter": 4.9}, False), ({"thread": "M4"}, False),
    ({"diameter": 5}, True), ({"diameter": 5.5}, True), ({"diameter": 4.2}, True), ({"thread": "M5"}, True),
])
def test_a_screw_needs_a_hole_that_is_tapped_for_it_or_lets_it_past(hole, fine):
    built = build_assembly({
        "params": {"screw": "M5"},
        "parts": {"lid": {"steps": [{"op": "box", "size": [30, 30, 6]}, {"op": "hole", "id": "h", "at": [0, 0, 6], **hole}]},
                  "screw": {"standard": "socket_head_screw", "size": "=screw", "length": 6}},
        "place": [{"part": "lid"}, {"part": "screw", "to": "lid.h"}]})
    assert (built.warnings == []) == fine
    assert fine or "Lid and Socket head screw M5x6 run into each other" in built.warnings[0]


def test_a_point_of_a_part_inside_a_sub_assembly():
    leaf = {"steps": [{"op": "box", "size": [30, 20, 2]},
                      {"op": "hole", "id": "holes", "diameter": 3.4, "at": [[-10, 0, 2], [10, 0, 2]]}]}
    parts = {"leaf": leaf, "screw": {"standard": "socket_head_screw", "size": "M3", "length": 8},
             "plate": {"steps": [{"op": "box", "size": [60, 60, 10]}]},
             "hinge": {"place": [{"part": "leaf"}, {"part": "leaf", "id": "other", "at": [0, 20, 0]}]}}

    def where(to, **more):
        built = build_assembly({"parts": parts, "place": [
            {"part": "plate"}, {"part": "hinge", "to": "plate.top"}, {"part": "screw", "to": to, **more}]})
        return [c["at"] for c in built.components if c["name"].startswith("Socket")]

    assert where("hinge.leaf.1.holes") == [[-10, 0, 12], [10, 0, 12]]
    assert where("hinge.other.holes") == [[-10, 20, 12], [10, 20, 12]]
    assert where("hinge.other.holes.2") == [[10, 20, 12]]
    assert len(where("hinge.leaf.holes")) == 4
    # … and the sub-assembly put by one of its own parts' points.
    built = build_assembly({"parts": parts, "place": [
        {"part": "plate"}, {"part": "hinge", "to": "plate.top", "from": "other.bottom"}]})
    assert [c["at"] for c in built.components if c["name"] == "Leaf"] == [[0, -20, 10], [0, 0, 10]]
    with pytest.raises(RecipeError, match=r"there are 2 of those.*leaf\.1\.bottom"):
        build_assembly({"parts": parts, "place": [
            {"part": "plate"}, {"part": "hinge", "to": "plate.top", "from": "leaf.bottom"}]})


def test_a_clash_repeated_is_said_once():
    _, built = _put({"part": "screw", "at": [10, 15, 20], "pattern": {"type": "linear", "direction": "-x", "count": 3,
                                                                      "spacing": 8}})
    [said] = [w for w in built.warnings if "Block" in w]
    assert "in 3 places" in said


def test_pairs_there_was_no_time_for_are_named(monkeypatch):
    monkeypatch.setattr("cadvert.assemble.CHECK_SECONDS", -1.0)
    built = build_assembly(COVER)
    said, = built.warnings
    assert "Base with Cover" in said and "Cover with Socket head screw M6x12" in said
    assert said.count("Cover with Socket head screw M6x12") == 1        # both screws, said once


def test_curved_shells_are_checked_in_no_time():
    def vase(wall):
        return {"steps": [{"op": "loft", "sections": [
            {"plane": "XY", "offset": z, "profile": {"type": "circle", "diameter": d - 2 * wall}}
            for z, d in ((0, 40), (30, 70), (60, 50), (90, 64))]}]}
    parts = {"one": vase(0), "other": vase(3)}
    inside = build_assembly({"parts": {**parts, "one": {"steps": [*vase(0)["steps"], {
        **vase(2.8)["steps"][0], "mode": "cut"}]}}, "place": [{"part": "one"}, {"part": "other"}]})
    assert not inside.warnings                              # 0.2 mm of room, and near enough to touch
    said, = build_assembly({"parts": parts, "place": [{"part": "one"}, {"part": "other", "at": [40, 0, 5]}]}).warnings
    assert "run into each other by" in said


def test_fits_are_not_clashes():
    for pin, hole in ((5.06, "tapped"), (6.6, "clear"), (10, "side")):           # pressed, pushed, turned
        _, built = _put({"part": "pin", "to": f"block.{hole}"}, {"pin": _cylinder(pin, 12)})
        assert built.warnings == [], hole


def test_parts_nothing_holds():
    _, built = _put({"part": "screw", "at": [0, 0, 60]})
    [said] = built.warnings
    assert "touching nothing that holds it" in said and "Block, 24 mm away" in said
    _, built = _put({"part": "screw", "at": [0, 0, 5000]})
    assert "from the rest of the assembly. Check the position" in built.warnings[0]
    # A lid and its screw hold each other, but not the block.
    lid = {"steps": [{"op": "box", "size": [60, 40, 3]}, {"op": "hole", "id": "h", "diameter": 6.6, "at": [0, 0, 3]}]}
    built = build_assembly({"parts": {"block": BLOCK, "lid": lid, "screw": {**SCREW, "length": 10}}, "place": [
        {"part": "block"}, {"part": "lid", "at": [0, 0, 60]}, {"part": "screw", "to": "lid.h"}]})
    [said] = built.warnings
    assert said.startswith("Lid, Socket head screw M6x10: touching nothing that holds it")


def test_left_out_and_doubled_parts():
    built = build_assembly({"parts": {"block": BLOCK, "screw": SCREW, "spare": SCREW}, "place": [
        {"part": "block"}, {"part": "screw", "to": "block.clear"}, {"part": "screw", "to": "block.clear"}]})
    assert built.parts[1]["quantity"] == 1
    assert any("Placement 3 (screw): 1 of its 1 would sit exactly where" in w for w in built.warnings)
    assert any("'spare' is defined but never placed" in w for w in built.warnings)


# ── Recipes that can't be built ──────────────────────────────────────────────

@pytest.mark.parametrize("change, said", [
    ({"parts": {}}, "\"parts\" must be an object"),
    ({"place": []}, "\"place\" must list"),
    ({"steps": []}, "unknown field.*steps"),
    ({"parts": {"a": {}}, "place": [{"part": "a"}]}, "Part 'a': give a part \"steps\""),
    ({"parts": {"a.b": {}}, "place": [{"part": "a.b"}]}, "can't be a part's name"),
    ({"parts": {"a": {"steps": [{"op": "hole", "at": [0, 0, 0]}]}}, "place": [{"part": "a"}]}, "Part 'a': Step 1 "),
    ({"parts": {"a": {"steps": [{"op": "box", "size": [1, 1, 1]}], "points": {"p": {"axis": "+z"}}}},
      "place": [{"part": "a"}]}, "point 'p' must be"),
    ({"parts": {"a": {"standard": "flux_capacitor"}}, "place": [{"part": "a"}]}, "Part 'a'.*standard"),
    ({"place": [{"part": "block", "where": 3}]}, r"Placement 1 \(block\): unknown field.*where"),
    ({"place": [{"part": "bloc"}]}, "there is no part 'bloc'; the parts are block, screw"),
    ({"place": [{"part": "block", "id": "screw"}]}, "also the name of another part"),
    ({"place": [{"part": "block"}, {"part": "screw", "to": "block.clera"}]}, r"no such point. It has clear, tapped"),
    ({"place": [{"part": "block"}, {"part": "screw", "to": "blok.clear"}]}, "no part or id called 'blok'"),
    ({"place": [{"part": "block"}, {"part": "screw", "to": "block.clear", "at": [0, 0, 0]}]}, "not both"),
    ({"place": [{"part": "block"}, {"part": "screw", "to": ["block.clear", 3]}]}, "\"to\" names a point"),
    ({"place": [{"part": "block"}, {"part": "screw", "to": "block.clear", "flip": "yes"}]}, "true or false"),
    ({"place": [{"part": "block"}, {"part": "screw", "at": [0, 0, 0], "flip": True}]}, "goes with \"to\""),
    ({"place": [{"part": "screw", "to": "block.clear"}]}, "'block' isn't placed"),
    ({"place": [{"part": "block", "to": "screw.tip"}, {"part": "screw", "to": "block.clear"}]}, "in a circle"),
    ({"place": [{"part": "block", "id": "b", "to": "b.top"}]}, "is this placement itself"),
    ({"place": [{"part": "block", "at": ["=nope", 0, 0]}]}, r"Placement 1 \(block\).*nope"),
    ({"place": [{"part": "block", "pattern": {"type": "spiral"}}]}, "linear"),
    ({"place": [{"part": "block", "mirror": "AB"}]}, "plane"),
    ({"place": [{"part": "block", "pattern": {"type": "linear", "count": 400, "spacing": 70}},
                {"part": "screw", "to": "block.clear"}]}, "the limit is 500"),
    ({"units": "ft"}, "units"),
    ({"params": {"2x": 1}}, "parameter"),
])
def test_a_recipe_that_is_wrong_says_where(change, said):
    recipe = {"parts": {"block": BLOCK, "screw": SCREW}, "place": [{"part": "block"}], **change}
    with pytest.raises(RecipeError, match=said):
        build_assembly(recipe)


@pytest.mark.parametrize("junk", [
    None, [], {"parts": [1]}, {"parts": {"a": None}, "place": [{"part": "a"}]}, {"parts": {"a": BLOCK}, "place": {}},
    {"parts": {"a": BLOCK}, "place": [None]}, {"parts": {"a": BLOCK}, "place": [{"part": ["a"]}]},
    {"parts": {"a": BLOCK}, "place": [{"part": "a", "id": {"x": 1}}]},
    {"parts": {"a": BLOCK}, "place": [{"part": "a", "at": "here"}]},
    {"parts": {"a": BLOCK}, "place": [{"part": "a", "mirror": 3}]},
    {"parts": {"a": BLOCK, "b": BLOCK}, "place": [{"part": "a"}, {"part": "b", "to": {}}]},
    {"parts": {"a": BLOCK, "b": BLOCK}, "place": [{"part": "a"}, {"part": "b", "to": "a.top", "from": 3}]},
    {"parts": {"a": BLOCK, "b": BLOCK}, "place": [{"part": "a"}, {"part": "b", "to": "a.top", "offset": "x"}]},
    {"parts": {"a": BLOCK, "b": BLOCK}, "place": [{"part": "a"}, {"part": "b", "to": "a..top"}]},
    {"parts": {"a": {**BLOCK, "points": 3}}, "place": [{"part": "a"}]},
    {"parts": {"a": {**BLOCK, "points": {"p": {"at": "x"}}}}, "place": [{"part": "a"}]},
    {"parts": {"a": {"standard": ["x"]}}, "place": [{"part": "a"}]},
    {"parts": {"a": {"standard": "washer", "size": [6]}}, "place": [{"part": "a"}]},
])
def test_nonsense_is_refused_in_plain_words(junk):
    with pytest.raises(RecipeError) as caught:
        build_assembly(junk)
    assert "object has no" not in str(caught.value) and "unhashable" not in str(caught.value)


@pytest.mark.parametrize("place, says", [({"to": []}, "names no point"), ({"pattern": {"type": [0]}}, "linear"),
                                         ({"pattern": {"type": {}}}, "polar")])
def test_a_placement_of_the_wrong_kind_is_explained(place, says):
    with pytest.raises(RecipeError, match=says):
        build_assembly({"parts": {"a": {"steps": [{"op": "box", "size": [10, 10, 10]}]}}, "place": [{"part": "a"}, {"part": "a", **place}]})


BODY = {"op": "freeform", "axis": "x", "top": [[0, 22], [40, 32], [100, 14]], "bottom": 0, "width": [[0, 50], [50, 60], [100, 46]],
        "flat": "bottom", "shape": 2.6, "start": "round", "end": "round"}
WINDOW = {"type": "rect", "size": [20, 16], "center": [70, 0], "corner_radius": 3}


def _height(made):
    from cadvert.utils import extent
    return extent(made.shape)["Z"][1]


def test_parts_made_from_one_named_shape_fit_each_other():
    recipe = {"shapes": {"outer": BODY}, "parts": {
        "shell": {"steps": [{"op": "shape", "name": "outer"}, {"op": "shape", "name": "outer", "inset": 2, "open": ["bottom"], "mode": "cut"},
                            {"op": "emboss", "from": "+z", "profile": WINDOW, "depth": 4}]},
        "button": {"steps": [{"op": "panel", "of": "outer", "from": "+z", "profile": WINDOW, "thickness": 2, "gap": 0.2}]}},
        "place": [{"part": "shell"}, {"part": "button"}]}
    made = build_assembly(recipe)
    assert not [w for w in made.warnings if "run into" in w]
    from cadvert.revise import revise
    taller = revise(recipe, {"update": True, "shapes": {"outer": {**BODY, "top": [[0, 22], [40, 40], [100, 20]]}}})
    assert taller["parts"] == recipe["parts"] and _height(build_assembly(taller)) > _height(made) + 5


@pytest.mark.parametrize("hole", [{"diameter": 4}, {"thread": "M4"}, {"for": "M4"}])
def test_a_screw_goes_to_both_holes_of_a_mirrored_step(hole):
    made = build_assembly({"parts": {
        "plate": {"steps": [{"op": "box", "size": [60, 20, 10]}, {"op": "hole", "id": "h", "at": [20, 0, 10], "mirror": "YZ", **hole}]},
        "pin": {"steps": [{"op": "cylinder", "diameter": 3, "height": 8, "base": [0, 0, -8]}, {"op": "cylinder", "diameter": 8, "height": 2}]}},
        "place": [{"part": "plate"}, {"part": "pin", "to": "plate.h"}]})
    assert sorted(round(p["at"][0], 3) for p in made.components if p["name"] == "Pin") == [-20, 20]
    assert not made.warnings


@pytest.mark.parametrize("body, hole, said", [
    ("box", {"at": [0, 0, -20]}, None),
    ("box", {"at": [[0, 0, -23], [10, 0, -20]]}, "by up to 2.6 mm, at 1 of 2 holes"),       # drilled from 3 mm outside
    ("round", {"at": [0, 0, -20]}, None),
    ("round", {"at": [0, 8, -20]}, "To hide the head"),                                      # where it curves away
    ("round", {"at": [0, 8, -20], "counterbore": {"depth": 7.5}}, None),
    ("box", {"at": [0, 0, -20], "head": None, "counterbore": {"depth": 1, "diameter": 8}, "diameter": 3.4}, None)])     # a spotface
def test_a_screws_head_that_sticks_out_of_its_counterbore_is_told(body, hole, said):
    solid = {"op": "box", "size": [60, 40, 40], "center": [0, 0, 0]} if body == "box" else {
        "op": "cylinder", "diameter": 40, "height": 60, "axis": "+x", "base": [-30, 0, 0]}
    hole = {"op": "hole", "id": "screws", "direction": "+z", "for": "M3", "head": "counterbored", **hole}
    if not hole["head"]:
        del hole["head"], hole["for"]
    found = build_assembly({"parts": {"body": {"steps": [solid, hole]},
                                      "screw": {"standard": "socket_head_screw", "size": "M3", "length": 12}},
                            "place": [{"part": "body"}, {"part": "screw", "to": "body.screws"}]}).warnings
    assert found == [] if said is None else len(found) == 1 and "sticks out of its counterbore" in found[0] and said in found[0]
