"""Changing a long recipe by its differences (revise.py)."""

import pytest

from cadvert.build import RecipeError
from cadvert.revise import revise

ASSEMBLY = {
    "name": "Box", "params": {"w": 80, "t": 3},
    "parts": {"box": {"steps": [1]}, "lid": {"steps": [2]}, "screw": {"standard": "socket_head_screw"}},
    "place": [{"part": "box"}, {"part": "lid", "at": [0, 0, 40]}, {"part": "screw", "id": "left", "at": [-30, 0, 43]},
              {"part": "screw", "id": "right", "at": [30, 0, 43]}],
}
SET = {
    "name": "Cabin", "project": {"project": "Cabin", "revision": "A"},
    "building": {"roof": {"type": "gable"}, "levels": [{"name": "Ground", "height": 2700, "rooms": [1]},
                                                       {"name": "Upper", "height": 2400}]},
    "sheets": [{"number": "A-101", "view": "floor_plan", "level": "Ground"}, {"number": "A-201", "view": "elevations"}],
}


def test_a_whole_recipe_replaces_the_old_one():
    assert revise(ASSEMBLY, {"name": "Other", "parts": {}, "update": False}) == {"name": "Other", "parts": {}}


def test_a_change_leaves_the_rest_and_the_old_recipe_alone():
    out = revise(ASSEMBLY, {"update": True, "params": {"w": 90}, "place": [{"part": "lid", "at": [0, 0, 50]}]})
    assert out["params"] == {"w": 90, "t": 3}
    assert out["place"][1] == {"part": "lid", "at": [0, 0, 50]}
    assert [p.get("id") for p in out["place"]] == [None, None, "left", "right"]
    assert out["parts"] == ASSEMBLY["parts"] and ASSEMBLY["params"]["w"] == 80


def test_placements_are_told_apart_by_id():
    out = revise(ASSEMBLY, {"update": True, "place": [{"part": "screw", "id": "left", "at": [0, 0, 0]},
                                                      {"part": "screw", "id": "third", "at": [1, 1, 1]}]})
    assert [p.get("id") for p in out["place"]] == [None, None, "left", "right", "third"]
    assert out["place"][2]["at"] == [0, 0, 0]


def test_removing_a_part_takes_its_placements_too():
    out = revise(ASSEMBLY, {"update": True, "remove": ["screw"]})
    assert set(out["parts"]) == {"box", "lid"} and len(out["place"]) == 2
    out = revise(ASSEMBLY, {"update": True, "remove": ["left"]})
    assert "screw" in out["parts"] and [p.get("id") for p in out["place"]] == [None, None, "right"]
    with pytest.raises(RecipeError, match="there is box, lid"):
        revise(ASSEMBLY, {"update": True, "remove": ["hinge"]})


def test_steps_change_by_id():
    part = {"name": "Plate", "params": {"w": 80}, "steps": [
        {"op": "box", "size": ["=w", 40, 6]}, {"op": "hole", "id": "holes", "diameter": 4.5}, {"op": "fillet", "id": "round"}]}
    out = revise(part, {"update": True, "params": {"w": 90}, "steps": [
        {"op": "hole", "id": "holes", "diameter": 5.5}, {"op": "box", "id": "rib", "before": "round"}, {"op": "shell"}]})
    assert out["params"] == {"w": 90}
    assert out["steps"] == [part["steps"][0], {"op": "hole", "id": "holes", "diameter": 5.5}, {"op": "box", "id": "rib"},
                            {"op": "fillet", "id": "round"}, {"op": "shell"}]
    assert [s["op"] for s in revise(part, {"update": True, "remove": ["holes"]})["steps"]] == ["box", "fillet"]
    with pytest.raises(RecipeError, match="there is holes, round"):
        revise(part, {"update": True, "steps": [{"op": "box", "before": "ribs"}]})
    with pytest.raises(RecipeError, match="must be a list"):
        revise(part, {"update": True, "steps": {"op": "box"}})


def test_one_step_of_one_part_of_an_assembly():
    lid = {"color": "red", "steps": [{"op": "box"}, {"op": "hole", "id": "holes", "diameter": 4.5}]}
    current = {**ASSEMBLY, "parts": {**ASSEMBLY["parts"], "lid": lid}}
    out = revise(current, {"update": True, "parts": {"lid": {
        "update": True, "steps": [{"op": "hole", "id": "holes", "diameter": 5.5}]}}})
    assert out["parts"]["lid"] == {"color": "red", "steps": [{"op": "box"}, {"op": "hole", "id": "holes", "diameter": 5.5}]}
    assert out["parts"]["box"] == ASSEMBLY["parts"]["box"]
    with pytest.raises(RecipeError, match="can't update the part 'hinge'"):
        revise(current, {"update": True, "parts": {"hinge": {"update": True, "color": "blue"}}})


def test_one_step_of_one_sheet_of_a_set():
    sheet = {"number": "3", "title": "ARM", "steps": [{"op": "rect", "id": "outline", "size": [100, 40]}, {"op": "circle"}]}
    current = {"name": "Tensioner", "sheets": [{"number": "1", "steps": []}, sheet]}
    out = revise(current, {"update": True, "sheets": [{
        "number": "3", "update": True, "steps": [{"op": "rect", "id": "outline", "size": [120, 40]}]}]})
    assert out["sheets"] == [current["sheets"][0], {**sheet, "steps": [
        {"op": "rect", "id": "outline", "size": [120, 40]}, {"op": "circle"}]}]
    with pytest.raises(RecipeError, match="there is 1, 3"):
        revise(current, {"update": True, "sheets": [{"number": "4", "update": True, "title": "BASE"}]})


def test_sheets_and_levels_change_one_by_one():
    out = revise(SET, {"update": True, "project": {"revision": "B"},
                       "building": {"levels": [{"name": "Upper", "height": 2500, "rooms": [2]}]},
                       "sheets": [{"number": "A-201", "view": "elevation", "side": "north"}, {"view": "schedules"}]})
    assert out["project"] == {"project": "Cabin", "revision": "B"}
    assert out["building"]["roof"] == {"type": "gable"}
    assert out["building"]["levels"] == [{"name": "Ground", "height": 2700, "rooms": [1]},
                                         {"name": "Upper", "height": 2500, "rooms": [2]}]
    assert [s["view"] for s in out["sheets"]] == ["floor_plan", "elevation", "schedules"]


@pytest.mark.parametrize("change", [{"update": True, "parts": 3}, {"update": True, "sheets": {}}, [],
                                    {"update": True, "remove": [3]}, {"update": True, "building": "x"}])
def test_nonsense_is_explained(change):
    with pytest.raises(RecipeError):
        revise(SET, change)


def test_nothing_to_update():
    with pytest.raises(RecipeError, match="whole recipe"):
        revise(None, {"update": True, "name": "x"})
