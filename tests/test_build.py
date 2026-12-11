"""Build: parts made from a recipe come out the size the recipe says, read back as the
features it describes, and a recipe that can't be built says which step and why."""
import pytest

import cadvert
from cadvert.build import RecipeError, build_part, write_step

PLATE = {
    "name": "Mounting plate",
    "steps": [
        {"op": "box", "size": [80, 50, 6]},
        {"op": "hole", "diameter": 5.5, "at": [[-32, -17, 6], [32, -17, 6], [-32, 17, 6], [32, 17, 6]]},
        {"op": "fillet", "radius": 4, "edges": {"parallel_to": "z"}},
    ],
}


def _analyze(recipe, tmp_path):
    built = build_part(recipe)
    path = tmp_path / "part.step"
    write_step(built.shape, path, built.name)
    return built, cadvert.analyze(path), path


def _features(result, kind):
    return [f for f in result.features if f.feature_type == kind]


def test_plate_reads_back_as_designed(tmp_path):
    built, result, _ = _analyze(PLATE, tmp_path)
    assert built.solids == 1 and not built.warnings
    box = result.graph.bounding_box
    assert [round(box[a][1] - box[a][0], 3) for a in "XYZ"] == [80, 50, 6]
    holes = _features(result, "THROUGH_HOLE")
    assert len(holes) == 4
    assert all(abs(h.parameters["diameter"] - 5.5) < 1e-6 for h in holes)
    corners = _features(result, "FILLET")
    assert len(corners) == 4


def test_step_file_is_named_and_marked(tmp_path):
    _, result, path = _analyze(PLATE, tmp_path)
    text = path.read_text()
    assert "PRODUCT('Mounting plate'" in text
    assert "Open CASCADE STEP translator" not in text
    assert result.metadata.originating_system == "CADVERT"


def test_revolved_flange_with_bolt_circle(tmp_path):
    recipe = {"name": "Flange", "steps": [
        {"op": "revolve", "plane": "XZ", "axis": "z",
         "profile": {"type": "polygon", "points": [[15, 0], [50, 0], [50, 10], [25, 10], [25, 30], [15, 30]]}},
        {"op": "hole", "diameter": 6.6, "at": [38, 0, 10], "pattern": {"type": "polar", "count": 6}},
    ]}
    _, result, _ = _analyze(recipe, tmp_path)
    bolts = [h for h in _features(result, "THROUGH_HOLE") if abs(h.parameters["diameter"] - 6.6) < 1e-6]
    assert len(bolts) == 6


def test_counterbore_and_blind_hole(tmp_path):
    recipe = {"steps": [
        {"op": "box", "corner": [0, 0, 0], "size": [60, 30, 15]},
        {"op": "hole", "diameter": 6.6, "at": [15, 15, 15], "counterbore": {"diameter": 11, "depth": 6.5}},
        {"op": "hole", "diameter": 3.3, "at": [45, 15, 15], "depth": 8},
    ]}
    _, result, _ = _analyze(recipe, tmp_path)
    assert len(_features(result, "COUNTERBORE")) == 1
    blind = _features(result, "BLIND_HOLE")
    assert len(blind) == 1 and abs(blind[0].parameters["depth"] - 8) < 1e-6


def test_shelled_box_is_open_on_top():
    built = build_part({"steps": [
        {"op": "box", "size": [100, 60, 40]},
        {"op": "shell", "thickness": 2.5, "open": ["+z"]},
    ]})
    solid = 100 * 60 * 40
    cavity = 95 * 55 * 37.5
    assert built.volume == pytest.approx(solid - cavity, rel=1e-6)


def test_inches_are_scaled_to_millimetres():
    built = build_part({"units": "in", "steps": [{"op": "box", "size": [1, 1, 1]}]})
    assert built.volume == pytest.approx(25.4 ** 3, rel=1e-9)


def test_mirror_makes_a_symmetric_part():
    built = build_part({"steps": [
        {"op": "box", "corner": [0, -5, 0], "size": [40, 10, 5]},
        {"op": "mirror", "plane": "YZ"},
    ]})
    assert built.solids == 1
    assert built.volume == pytest.approx(80 * 10 * 5, rel=1e-9)


def test_profile_with_holes_and_slot_cut():
    built = build_part({"steps": [
        {"op": "extrude", "distance": 3,
         "profile": {"type": "circle", "diameter": 30, "holes": [{"type": "circle", "diameter": 12}]}},
    ]})
    assert built.volume == pytest.approx(3.14159265 * (15 ** 2 - 6 ** 2) * 3, rel=1e-6)


@pytest.mark.parametrize("recipe, step, words", [
    ({"steps": [{"op": "cube", "size": [1, 1, 1]}]}, 1, "unknown op 'cube'"),
    ({"steps": [{"op": "box", "size": [10, 10, 10]}, {"op": "hole", "dia": 5, "at": [0, 0, 10]}]},
     2, "unknown field(s) dia"),
    ({"steps": [{"op": "box", "mode": "cut", "size": [10, 10, 10]}]}, 1, "first step must add"),
    ({"steps": [{"op": "box", "size": [10, 10, 2]}, {"op": "fillet", "radius": 5}]}, 2, "smaller radius"),
    ({"steps": [{"op": "extrude", "distance": 5,
                 "profile": {"type": "polygon", "points": [[0, 0], [10, 10], [10, 0], [0, 10]]}}]},
     1, "crosses itself"),
    ({"steps": [{"op": "box", "size": [10, 10, -1]}]}, 1, "more than zero"),
    ({"steps": [{"op": "box", "size": [10, 10, 10]},
                {"op": "box", "mode": "cut", "size": [20, 20, 20]}]}, 2, "removes the whole part"),
])
def test_unbuildable_steps_are_named(recipe, step, words):
    with pytest.raises(RecipeError) as err:
        build_part(recipe)
    assert err.value.step == step
    assert f"Step {step}" in str(err.value) and words in str(err.value)


def test_steps_that_do_nothing_are_warned_about():
    missed = build_part({"steps": [
        {"op": "box", "size": [10, 10, 10]},
        {"op": "hole", "diameter": 3, "at": [100, 100, 10]},
    ]})
    assert "removed no material" in missed.warnings[0]

    floating = build_part({"steps": [
        {"op": "box", "size": [10, 10, 10]},
        {"op": "sphere", "radius": 2, "center": [50, 0, 0]},
    ]})
    assert floating.solids == 2
    assert any("separate" in w for w in floating.warnings)

    partly = build_part({"steps": [
        {"op": "box", "size": [40, 10, 5]},
        {"op": "hole", "diameter": 3, "at": [-15, 0, 5],
         "pattern": {"type": "linear", "direction": "+x", "count": 4, "spacing": 15}},
    ]})
    assert "1 of 4 copies miss" in partly.warnings[0]


def test_pieces_are_loose_only_if_nothing_joins_them_in_the_end():
    rim = {"op": "cylinder", "diameter": 40, "height": 8}
    hollow = {"op": "cylinder", "diameter": 34, "height": 8, "mode": "cut"}
    hub, spoke = {"op": "cylinder", "diameter": 8, "height": 8}, {"op": "box", "size": [36, 3, 8]}
    wheel = build_part({"steps": [rim, hollow, hub, spoke]})
    assert wheel.solids == 1 and wheel.warnings == []
    loose = build_part({"steps": [rim, hollow, hub]})
    assert loose.solids == 2
    assert [w for w in loose.warnings if "Step 3 (cylinder) doesn't touch the rest of the part" in w]
    # One of two is joined; only the other is spoken of.
    pads = [{"op": "cylinder", "id": name, "diameter": 4, "height": 8, "base": [x, 0, 0]}
            for name, x in (("near", 30), ("far", 60))]
    half = build_part({"steps": [rim, *pads, {"op": "box", "size": [14, 3, 8], "corner": [18, -1.5, 0]}]})
    assert half.solids == 2 and len([w for w in half.warnings if "doesn't touch" in w]) == 1
    assert "'far'" in half.warnings[0]


def test_limits_stop_runaway_recipes():
    with pytest.raises(RecipeError, match="limit"):
        build_part({"steps": [
            {"op": "box", "size": [10, 10, 10]},
            {"op": "hole", "diameter": 1, "at": [0, 0, 10],
             "pattern": {"type": "linear", "count": 40, "spacing": 1, "count2": 40, "spacing2": 1}},
        ]})
    with pytest.raises(RecipeError, match="limit"):
        build_part({"steps": [{"op": "box", "size": [100000, 1, 1]}]})
