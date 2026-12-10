"""Distances between the features of parts whose every size is known."""
import time

import pytest

pytest.importorskip("OCP")

from cadvert import analyze, spatial
from cadvert.build import build_part, write_step


def measured(tmp_path, *steps):
    path = tmp_path / "part.step"
    write_step(build_part({"steps": list(steps)}).shape, path)
    return analyze(str(path))


def values(result, kind):
    return [r.value for r in result.spatial if r.description == kind]


PLATE = {"op": "box", "size": [80, 60, 12]}


def test_holes_to_each_other_and_to_the_sides(tmp_path):
    r = measured(tmp_path, PLATE, {"op": "hole", "diameter": 6, "at": [[-30, 0, 12], [-10, 0, 12]]})
    assert values(r, spatial.HOLE_SPACING) == [20] and values(r, spatial.HOLE_WALL) == [14]
    sides = [(s.value, s.from_ref, s.to_ref.split(" at ")[-1], s.notes) for s in r.spatial if s.description == spatial.HOLE_TO_SIDE]
    assert (10.0, "hole_1", "x=-40.000", "7.000 of material") in sides
    assert len(sides) == 4                              # the nearest side and the one square to it, for each hole


def test_the_wall_is_measured_where_it_is_thinnest(tmp_path):
    # Counterbore to counterbore, not bore to bore; a thread by its major diameter.
    r = measured(tmp_path, PLATE, {"op": "hole", "diameter": 5.5, "at": [[-10, 0, 12], [10, 0, 12]],
                                   "counterbore": {"diameter": 9.5, "depth": 5}})
    assert values(r, spatial.HOLE_WALL) == [10.5]
    r = measured(tmp_path, PLATE, {"op": "hole", "thread": "M6", "at": [[-10, 0, 12], [10, 0, 12]]})
    assert values(r, spatial.HOLE_WALL) == pytest.approx([14], abs=0.01)


def test_a_slot_between_two_holes_is_not_wall(tmp_path):
    r = measured(tmp_path, PLATE, {"op": "hole", "diameter": 6, "at": [[-10, 0, 12], [10, 0, 12]]},
                 {"op": "box", "mode": "cut", "size": [6, 40, 20], "center": [0, 0, 6]})
    assert values(r, spatial.HOLE_SPACING) == [20] and not values(r, spatial.HOLE_WALL)


def test_material_left_under_a_blind_hole_and_a_pocket(tmp_path):
    r = measured(tmp_path, PLATE, {"op": "hole", "diameter": 6, "at": [-30, 0, 12], "depth": 9},
                 {"op": "box", "mode": "cut", "size": [20, 20, 20], "center": [15, 0, 15]})
    assert sorted(values(r, spatial.UNDER)) == pytest.approx([3, 5])
    assert values(r, spatial.THINNEST) == [3]


def test_crossing_holes_are_told(tmp_path):
    r = measured(tmp_path, PLATE, {"op": "hole", "diameter": 5, "at": [40, 0, 6], "direction": "-x"},
                 {"op": "hole", "diameter": 5, "at": [[0, 0, 12], [0, 20, 12]]})
    assert len(values(r, spatial.HOLES_MEET)) == 1
    # Halfway along it there is the other hole, but the bottom of the plate is still 6 mm away.
    assert 6.0 in values(r, spatial.HOLE_TO_SIDE)


def test_a_holes_wall_beside_a_boss_is_the_outside_of_the_boss(tmp_path):
    r = measured(tmp_path, PLATE, {"op": "cylinder", "diameter": 20, "height": 20, "base": [0, 0, 12]},
                 {"op": "hole", "diameter": 10, "at": [0, 0, 32], "depth": 15})
    [side] = [s for s in r.spatial if s.description == spatial.HOLE_TO_SIDE]
    assert (side.value, side.to_ref, side.notes) == (10, "the outside of boss_1", "5.000 of material")


def test_draft_is_in_degrees_and_undercuts_are_named(tmp_path):
    r = measured(tmp_path, {**PLATE, "op": "box"}, {"op": "hole", "diameter": 5, "at": [40, 0, 6], "direction": "-x", "depth": 10})
    assert {s.unit for s in r.spatial if s.description == spatial.DRAFT} == {"°"}
    [under] = [s for s in r.spatial if s.description == spatial.UNDERCUT]
    assert under.unit == "" and under.to_ref == "hole_1"
    plain = measured(tmp_path, PLATE, {"op": "hole", "diameter": 5, "at": [0, 0, 12]})
    [under] = [s for s in plain.spatial if s.description == spatial.UNDERCUT]
    assert under.value == 0 and under.to_ref == "none"


def test_modelled_threads_cost_nothing_extra(tmp_path):
    # Exact distances between real thread faces used to take most of the whole analysis.
    r = measured(tmp_path, PLATE, {"op": "hole", "thread": "M4", "at": [[x, y, 12] for x in (-20, 0, 20) for y in (-15, 15)]})
    started = time.perf_counter()
    rels = spatial.compute_spatial_relationships(r.graph, r.features, shape=r.shape)
    assert time.perf_counter() - started < 0.5
    walls = [s.value for s in rels if s.description == spatial.HOLE_WALL]
    assert walls and walls == pytest.approx([16] * len(walls), abs=0.01)
