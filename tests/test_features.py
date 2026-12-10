"""Feature classification on parts built from scratch, one tricky case per test.

Each part is modelled here with OpenCASCADE, so the expected answer is known exactly.
These pin down three mistakes the detector used to make on ordinary machined parts:
through holes called "blind" when anything stood above the surface, counterbores split
into two unrelated holes, and bosses with a flat top called holes.
"""
from collections import Counter

import pytest

pytest.importorskip("OCP")

from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCone, BRepPrimAPI_MakeCylinder
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

from cadvert import analyze

Z = gp_Dir(0, 0, 1)


def box(dx, dy, dz, x=0, y=0, z=0):
    return BRepPrimAPI_MakeBox(gp_Pnt(x, y, z), dx, dy, dz).Shape()


def cyl(x, y, z, d, h):
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x, y, z), Z), d / 2, h).Shape()


def cone(x, y, z, r_bottom, r_top, h):
    return BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(x, y, z), Z), r_bottom, r_top, h).Shape()


def cut(a, b):
    return BRepAlgoAPI_Cut(a, b).Shape()


def fuse(a, b):
    return BRepAlgoAPI_Fuse(a, b).Shape()


def features_of(shape, tmp_path):
    path = tmp_path / "part.step"
    w = STEPControl_Writer()
    w.Transfer(shape, STEPControl_AsIs)
    assert w.Write(str(path)) == IFSelect_RetDone
    return analyze(str(path)).features


def of_type(features, ftype):
    return [f for f in features if f.feature_type == ftype]


def test_through_hole_stays_through_when_a_boss_rises_above(tmp_path):
    # The boss makes the plate's top face no longer the part's highest point — the old
    # bounding-box test then called every hole opening onto it "blind".
    plate = fuse(box(80, 50, 10), cyl(60, 25, 10, 16, 8))
    part = cut(plate, cyl(20, 25, -1, 6, 12))
    feats = features_of(part, tmp_path)
    holes = [f for f in feats if f.feature_type in ("THROUGH_HOLE", "BLIND_HOLE")]
    assert [h.feature_type for h in holes] == ["THROUGH_HOLE"]
    assert holes[0].parameters["depth"] == pytest.approx(10.0)


def test_flat_bottom_blind_hole(tmp_path):
    part = cut(box(40, 40, 20), cyl(20, 20, 14, 8, 10))      # 6 mm deep from the top
    [hole] = of_type(features_of(part, tmp_path), "BLIND_HOLE")
    assert hole.parameters["diameter"] == pytest.approx(8.0)
    assert hole.parameters["depth"] == pytest.approx(6.0)


def test_drill_point_blind_hole(tmp_path):
    drill = fuse(cyl(20, 20, 10, 8, 20), cone(20, 20, 10 - 2.4, 0.0, 4.0, 2.4))
    feats = features_of(cut(box(40, 40, 20), drill), tmp_path)
    assert len(of_type(feats, "BLIND_HOLE")) == 1
    assert not of_type(feats, "THROUGH_HOLE")


def test_countersunk_hole_is_one_through_feature(tmp_path):
    # Like a counterbore, a countersunk hole is reported as one feature covering the bore.
    sink = fuse(cyl(20, 20, -1, 6, 22), cone(20, 20, 17, 3.0, 6.0, 3.0))   # widens to the top
    feats = features_of(cut(box(40, 40, 20), sink), tmp_path)
    [cs] = of_type(feats, "COUNTERSINK")
    assert cs.parameters["bore_diameter"] == pytest.approx(6.0)
    assert cs.parameters["through"] is True
    assert not of_type(feats, "BLIND_HOLE")


def test_drill_point_is_not_a_countersink(tmp_path):
    drill = fuse(cyl(20, 20, 10, 8, 20), cone(20, 20, 10 - 2.4, 0.0, 4.0, 2.4))
    assert not of_type(features_of(cut(box(40, 40, 20), drill), tmp_path), "COUNTERSINK")


def test_through_counterbore_is_one_feature(tmp_path):
    part = cut(cut(box(40, 40, 14), cyl(20, 20, -1, 6.6, 16)), cyl(20, 20, 7.5, 11, 10))
    feats = features_of(part, tmp_path)
    [cb] = of_type(feats, "COUNTERBORE")
    p = cb.parameters
    assert p["bore_diameter"] == pytest.approx(6.6)
    assert p["cbore_diameter"] == pytest.approx(11.0)
    assert p["cbore_depth"] == pytest.approx(6.5)
    assert p["total_depth"] == pytest.approx(14.0)
    assert p["through"] is True
    assert not of_type(feats, "BLIND_HOLE") and not of_type(feats, "THROUGH_HOLE")


def test_blind_counterbore(tmp_path):
    part = cut(cut(box(40, 40, 20), cyl(20, 20, 8, 5, 20)), cyl(20, 20, 15, 9, 10))
    [cb] = of_type(features_of(part, tmp_path), "COUNTERBORE")
    assert cb.parameters["through"] is False
    assert cb.parameters["total_depth"] == pytest.approx(12.0)


def test_boss_with_a_flat_top_is_not_a_hole(tmp_path):
    part = fuse(box(60, 60, 8), cyl(30, 30, 8, 20, 12))
    feats = features_of(part, tmp_path)
    [boss] = of_type(feats, "BOSS")
    assert boss.parameters["diameter"] == pytest.approx(20.0)
    assert boss.parameters["height"] == pytest.approx(12.0)
    assert not of_type(feats, "BLIND_HOLE") and not of_type(feats, "THROUGH_HOLE")


def test_machined_plate_reads_as_designed(tmp_path):
    # Everything at once: counterbored corners, a hole row, a bored boss in a pocket.
    plate = box(140, 90, 14)
    plate = cut(plate, box(60, 46, 20, 40, 22, 6))
    plate = fuse(plate, cyl(70, 45, 6, 22, 12))
    plate = cut(plate, cyl(70, 45, -1, 8.5, 30))
    for x, y in ((12, 12), (128, 12), (12, 78), (128, 78)):
        plate = cut(cut(plate, cyl(x, y, -1, 6.6, 16)), cyl(x, y, 7.5, 11, 10))
    for x in (35, 52.5, 70, 87.5, 105):
        plate = cut(plate, cyl(x, 82, -1, 4.2, 16))
    feats = features_of(plate, tmp_path)
    counts = Counter(f.feature_type for f in feats if f.feature_type != "PATTERN")
    assert counts["COUNTERBORE"] == 4
    assert counts["THROUGH_HOLE"] == 6        # five in the row + the bore through the boss
    assert counts["BOSS"] == 1
    assert counts["BLIND_HOLE"] == 0
    patterns = {(p.parameters["child_type"], p.parameters["count"]) for p in of_type(feats, "PATTERN")}
    assert ("COUNTERBORE", 4) in patterns and ("THROUGH_HOLE", 5) in patterns


# ── Pockets, fillets, and the look-alikes that must not trigger them ────────────

def _rounded_vertical_edges(shape, r):
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
    from OCP.GeomAbs import GeomAbs_Line
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    f = BRepFilletAPI_MakeFillet(shape)
    ex = TopExp_Explorer(shape, TopAbs_EDGE)
    while ex.More():
        e = TopoDS.Edge_s(ex.Current())
        c = BRepAdaptor_Curve(e)
        if c.GetType() == GeomAbs_Line and abs(abs(c.Line().Direction().Z()) - 1) < 1e-9:
            f.Add(r, e)
        ex.Next()
    return f.Shape()


def test_milled_pocket_with_depth(tmp_path):
    part = cut(box(80, 60, 20), box(40, 30, 10, 20, 15, 10))
    [pocket] = of_type(features_of(part, tmp_path), "POCKET")
    assert len(pocket.parameters["wall_face_ids"]) == 4
    assert pocket.parameters["depth"] == pytest.approx(10.0)


def test_hole_through_a_pocket_floor_keeps_the_pocket(tmp_path):
    part = cut(cut(box(80, 60, 20), box(40, 30, 10, 20, 15, 10)), cyl(40, 30, -1, 6, 30))
    feats = features_of(part, tmp_path)
    assert len(of_type(feats, "POCKET")) == 1
    assert len(of_type(feats, "THROUGH_HOLE")) == 1


@pytest.mark.parametrize("name,shape", [
    ("blind hole", lambda: cut(box(40, 40, 20), cyl(20, 20, 14, 8, 10))),
    ("raised block", lambda: fuse(box(80, 60, 10), box(20, 20, 10, 30, 20, 10))),
    ("plain box", lambda: box(40, 30, 20)),
])
def test_no_phantom_pockets(tmp_path, name, shape):
    # Each of these used to report a pocket — sometimes the whole part as one.
    assert not of_type(features_of(shape(), tmp_path), "POCKET"), name


def test_rounded_outside_edges_are_fillets(tmp_path):
    fillets = of_type(features_of(_rounded_vertical_edges(box(60, 40, 10), 5.0), tmp_path), "FILLET")
    assert len(fillets) == 4
    assert all(f.parameters["radius"] == pytest.approx(5.0) and f.parameters["convex"] for f in fillets)


def test_rounded_pocket_corners_are_inside_fillets(tmp_path):
    pocket = _rounded_vertical_edges(box(40, 30, 20, 20, 15, 10), 4.0)
    feats = features_of(cut(box(80, 60, 20), pocket), tmp_path)
    fillets = of_type(feats, "FILLET")
    assert len(fillets) == 4
    assert all(f.parameters["radius"] == pytest.approx(4.0) and not f.parameters["convex"] for f in fillets)
    [p] = of_type(feats, "POCKET")
    assert p.parameters["depth"] == pytest.approx(10.0)


def test_slot_ends_are_not_fillets(tmp_path):
    # A slot's round ends sweep a half-turn; only quarter-turn-ish blends are fillets.
    stadium = fuse(fuse(box(30, 10, 30, 25, 25, -5), cyl(25, 30, -5, 10, 30)), cyl(55, 30, -5, 10, 30))
    feats = features_of(cut(box(80, 60, 15), stadium), tmp_path)
    assert not of_type(feats, "FILLET")


def test_chamfered_edge_is_a_chamfer(tmp_path):
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeChamfer
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    b = box(40, 30, 20)
    ch = BRepFilletAPI_MakeChamfer(b)
    ex = TopExp_Explorer(b, TopAbs_EDGE)
    ch.Add(2.0, TopoDS.Edge_s(ex.Current()))
    feats = features_of(ch.Shape(), tmp_path)
    assert len(of_type(feats, "CHAMFER")) == 1
    assert not of_type(feats, "POCKET")


# ── Modelled threads ─────────────────────────────────────────────────────────

def threaded(tmp_path, *steps):
    from cadvert.build import build_part
    return features_of(build_part({"steps": [{"op": "box", "size": [60, 40, 12]}, *steps]}).shape, tmp_path)


@pytest.mark.parametrize("hole, kind, drill, depth, says", [
    ({"thread": "M4", "depth": 9}, "BLIND_HOLE", 3.3, 9, "tapped M4, 7.6"),
    ({"thread": "M4", "depth": 9, "thread_depth": 9}, "BLIND_HOLE", 3.3, 9, "tapped M4"),
    ({"thread": "M6"}, "THROUGH_HOLE", 5, 12, "tapped M6"),
    ({"thread": "M6", "thread_depth": 6, "hand": "left"}, "THROUGH_HOLE", 5, 12, "tapped M6 left-hand, 6.0"),
    ({"thread": "1/4-20"}, "THROUGH_HOLE", 5.08, 12, "tapped 1/4-20"),
    ({"thread": "M10x1"}, "THROUGH_HOLE", 9, 12, "tapped M10x1"),
    ({"thread": "M8", "clearance": 0.1}, "THROUGH_HOLE", 6.95, 12, "tapped M8"),
])
def test_a_modelled_thread_is_a_tapped_hole(tmp_path, hole, kind, drill, depth, says):
    # These used to be "BLIND HOLE, depth=0": only the plain end of the hole was recognized.
    feats = threaded(tmp_path, {"op": "hole", "at": [0, 0, 12], **hole})
    [f] = [f for f in feats if "thread" in f.parameters]
    assert f.feature_type == kind
    assert f.parameters["diameter"] == pytest.approx(drill, abs=1e-3)
    assert f.parameters["depth"] == pytest.approx(depth, abs=1e-3)
    assert f.standard_match.startswith(says)
    assert f.parameters["axis_origin"][:2] == pytest.approx((0, 0), abs=1e-6)
    assert len(of_type(feats, "BLIND_HOLE")) + len(of_type(feats, "THROUGH_HOLE")) == 1


def test_a_counterbored_tapped_hole_is_one_feature(tmp_path):
    feats = threaded(tmp_path, {"op": "hole", "thread": "M4", "at": [0, 0, 12], "counterbore": {"diameter": 8, "depth": 4}})
    [f] = [f for f in feats if f.feature_type != "FILLET"]
    p = f.parameters
    assert f.feature_type == "COUNTERBORE" and p["thread"] == "M4" and p["through"]
    assert (p["bore_diameter"], p["cbore_diameter"], p["cbore_depth"], p["thread_depth"], p["depth"]) == pytest.approx(
        (3.3, 8, 4, 8, 12), abs=1e-3)


def test_tapped_holes_make_a_pattern_and_open_into_a_round_side(tmp_path):
    feats = threaded(tmp_path, {"op": "hole", "thread": "M4", "depth": 8, "at": [[x, 0, 12] for x in (-20, 0, 20)]},
                     {"op": "cylinder", "diameter": 16, "height": 20, "base": [0, 0, 12]},
                     {"op": "hole", "thread": "M5", "at": [8, 0, 24], "direction": "-x", "depth": 7})
    assert [p.parameters["count"] for p in of_type(feats, "PATTERN")] == [3]
    [side] = [f for f in feats if f.parameters.get("thread") == "M5"]
    assert side.feature_type == "BLIND_HOLE" and side.parameters["depth"] == pytest.approx(7, abs=0.6)


def test_a_screw_thread_is_a_boss_and_other_windings_are_neither(tmp_path):
    feats = threaded(tmp_path, {"op": "threaded_rod", "size": "M8", "length": 20, "base": [0, 0, 12]})
    [rod] = of_type(feats, "BOSS")
    assert rod.standard_match == "M8 thread"
    assert (rod.parameters["diameter"], rod.parameters["height"]) == pytest.approx((8, 20), abs=1e-3)
    feats = threaded(tmp_path, {"op": "helix", "profile": {"type": "circle", "diameter": 3, "center": [10, 8]},
                                "pitch": 5, "turns": 3},
                     {"op": "gear", "module": 1, "teeth": 12, "width": 5, "helix_angle": 20, "base": [0, 0, 30]})
    assert not [f for f in feats if "thread" in f.parameters]


def test_a_thread_of_no_standard_gives_its_numbers(tmp_path):
    [hole] = threaded(tmp_path, {"op": "hole", "thread": "M17.3x1.3", "at": [0, 0, 12]})
    assert (hole.parameters["major_diameter"], hole.parameters["lead"]) == pytest.approx((17.3, 1.3), abs=1e-3)
    assert hole.parameters["thread"].startswith("∅17.3")


def test_a_tapped_hole_across_a_round_bar(tmp_path):
    # Both ends of it run out through a curved surface, so neither is a circle.
    from cadvert.build import build_part
    bar = build_part({"steps": [{"op": "cylinder", "diameter": 20, "height": 60, "axis": "+x", "base": [-30, 0, 0]},
                                {"op": "hole", "thread": "M6", "at": [0, 0, 10]},
                                {"op": "hole", "diameter": 5, "at": [20, 0, 10]}]}).shape
    feats = features_of(bar, tmp_path)
    tapped, plain = sorted(of_type(feats, "THROUGH_HOLE"), key=lambda f: "thread" not in f.parameters)
    assert tapped.parameters["thread"] == "M6" and "thread" not in plain.parameters
    assert tapped.parameters["depth"] == pytest.approx(20) == plain.parameters["depth"]
    assert [b.parameters["height"] for b in of_type(feats, "BOSS")] == pytest.approx([60])


# ── Sizes that used to come out wrong ────────────────────────────────────────

def built(tmp_path, *steps, **kw):
    from cadvert.build import build_part
    return features_of(build_part({"steps": list(steps), **kw}).shape, tmp_path)


PLATE = {"op": "box", "size": [80, 60, 12]}


def test_a_chamfer_is_as_wide_as_its_leg(tmp_path):
    # These used to be as "wide" as the edge they run along: w=77.700mm.
    corners = [{"op": "fillet", "radius": 5, "edges": {"parallel_to": "z"}}]
    for steps in ([PLATE], [PLATE, *corners], [{"op": "cylinder", "diameter": 30, "height": 12}]):
        feats = built(tmp_path, *steps, {"op": "chamfer", "distance": 0.5, "edges": {"on_face": "+z"}})
        chamfers = of_type(feats, "CHAMFER")
        assert chamfers, steps
        for c in chamfers:
            assert c.parameters["width"] == pytest.approx(0.5, abs=1e-3)
            assert c.parameters["legs"] == pytest.approx((0.5, 0.5), abs=1e-3)


def test_a_chamfer_round_a_hole_belongs_to_the_hole(tmp_path):
    feats = built(tmp_path, PLATE, {"op": "hole", "diameter": 8, "at": [0, 0, 12]},
                  {"op": "chamfer", "distance": 1, "edges": {"type": "circle", "radius": 4, "near": [4, 0, 12]}})
    [hole] = feats
    assert hole.feature_type == "THROUGH_HOLE"
    assert (hole.parameters["depth"], hole.parameters["mouth_chamfer"]) == pytest.approx((12, 1))


def test_a_countersink_has_its_own_depth(tmp_path):
    [sink] = built(tmp_path, PLATE, {"op": "hole", "diameter": 5.5, "at": [0, 0, 12], "countersink": {"diameter": 11}})
    p = sink.parameters
    assert sink.feature_type == "COUNTERSINK" and p["through"]
    assert (p["bore_diameter"], p["sink_diameter"], p["sink_depth"], p["depth"], p["cone_half_angle"]) == pytest.approx(
        (5.5, 11, 2.75, 12, 45), abs=1e-3)


@pytest.mark.parametrize("units, size, hole, says", [
    ("mm", [80, 60, 12], 8, None),               # is 5/16" to within a hundredth, but nobody meant that
    ("mm", [80, 60, 12], 6.6, "M6 clearance"),
    ("mm", [80, 60, 12], 6.35, None),
    ("in", [4, 3, 0.5], 0.25, '1/4"'),
])
def test_a_tag_fits_the_units_the_part_was_drawn_in(tmp_path, units, size, hole, says):
    feats = built(tmp_path, {"op": "box", "size": size}, {"op": "hole", "diameter": hole, "at": [0, 0, size[2]]}, units=units)
    assert [f.standard_match for f in of_type(feats, "THROUGH_HOLE")] == [says]


def test_a_cylinder_in_two_halves_is_one_hole(tmp_path):
    # Many CAD systems write every hole and shaft as two half cylinders.
    from OCP.ShapeUpgrade import ShapeUpgrade_ShapeDivideClosed
    part = fuse(cut(box(40, 40, 10), cyl(20, 20, -1, 6, 12)), cyl(8, 8, 10, 10, 5))
    split = ShapeUpgrade_ShapeDivideClosed(part)
    split.SetNbSplitPoints(1)
    assert split.Perform()
    feats = features_of(split.Result(), tmp_path)
    [hole], [boss] = of_type(feats, "THROUGH_HOLE"), of_type(feats, "BOSS")
    assert (hole.parameters["diameter"], hole.parameters["depth"]) == pytest.approx((6, 10))
    assert (boss.parameters["diameter"], boss.parameters["height"]) == pytest.approx((10, 5))
    assert len(hole.face_ids) == 2


# ── Slots, grooves, ribs, teeth ──────────────────────────────────────────────

def slot_cut(**profile):
    return {"op": "extrude", "mode": "cut", "profile": {"type": "slot", "length": 30, "width": 8}, "offset": 13,
            "distance": -14, **profile}


def test_slots_closed_and_open(tmp_path):
    feats = built(tmp_path, PLATE, slot_cut(), slot_cut(pattern={"type": "linear", "direction": "+x", "count": 2, "spacing": 40}))
    slots = {bool(f.parameters.get("open_ends")): f.parameters for f in of_type(feats, "SLOT")}
    assert (slots[False]["width"], slots[False]["length"], slots[False]["depth"]) == pytest.approx((8, 30, 12))
    assert slots[True]["width"] == pytest.approx(8) and slots[True]["length"] == pytest.approx(15)
    assert all(p["through"] for p in slots.values())
    assert not of_type(feats, "FILLET") and not of_type(feats, "POCKET")


def test_a_groove_round_a_shaft_and_ribs_in_a_row(tmp_path):
    shaft = [{"op": "cylinder", "diameter": 20, "height": 30}, {"op": "cylinder", "diameter": 16, "height": 3, "base": [0, 0, 30]},
             {"op": "cylinder", "diameter": 20, "height": 10, "base": [0, 0, 33]}]
    [groove] = of_type(built(tmp_path, *shaft), "GROOVE")
    assert (groove.parameters["width"], groove.parameters["inner_diameter"]) == pytest.approx((3, 16))
    fins = [{"op": "box", "size": [2, 50, 20], "center": [x, 0, 16]} for x in (-20, -10, 0, 10, 20)]
    feats = built(tmp_path, {"op": "box", "size": [80, 60, 6]}, *fins)
    assert len(of_type(feats, "RIB")) == 5
    [row] = of_type(feats, "PATTERN")
    assert row.parameters["layout"] == "in a row along X, 10.000 mm apart"


@pytest.mark.parametrize("gear, module, pitch", [
    ({"module": 2, "teeth": 20}, 2, 40),
    ({"module": 1.5, "teeth": 18, "helix_angle": 20}, 1.5, 28.733),
    ({"module": 1, "teeth": 40, "internal": True}, 1, 40),
])
def test_teeth_are_counted_and_not_called_fillets(tmp_path, gear, module, pitch):
    feats = built(tmp_path, {"op": "gear", "width": 8, **gear})
    [teeth] = of_type(feats, "TEETH")
    p = teeth.parameters
    assert p["teeth"] == gear["teeth"] and p["internal"] is bool(gear.get("internal"))
    assert (p["module"], p["pitch_diameter"], p["width"]) == pytest.approx((module, pitch, 8), abs=1e-3)
    assert not of_type(feats, "FILLET")


def test_the_layout_of_a_pattern_is_told(tmp_path):
    feats = built(tmp_path, {"op": "cylinder", "diameter": 100, "height": 10},
                  {"op": "hole", "diameter": 9, "at": [37, 0, 10], "pattern": {"type": "polar", "count": 6}},
                  {"op": "hole", "diameter": 4.5, "at": [[-8, -5, 10], [8, -5, 10], [-8, 5, 10], [8, 5, 10]]})
    layouts = {p.parameters["count"]: p.parameters["layout"] for p in of_type(feats, "PATTERN")}
    assert layouts == {6: "evenly spaced on a ∅74.000 mm circle", 4: "corners of a 16.000 × 10.000 mm rectangle"}


# ── Holes drilled across each other ──────────────────────────────────────────

ACROSS = {"op": "hole", "diameter": 5, "at": [40, 0, 6], "direction": "-x"}


@pytest.mark.parametrize("hole, kind, depth", [
    ({"diameter": 5}, "THROUGH_HOLE", 12),            # as wide as the one it crosses, which falls apart as well
    ({"diameter": 4}, "THROUGH_HOLE", 12),
    ({"diameter": 4, "depth": 11}, "BLIND_HOLE", 11),
    ({"diameter": 4, "counterbore": {"diameter": 8, "depth": 2}}, "COUNTERBORE", 12),
])
def test_a_hole_drilled_across_another_is_still_one_hole(tmp_path, hole, kind, depth):
    feats = built(tmp_path, PLATE, ACROSS, {"op": "hole", "at": [0, 0, 12], **hole})
    [down] = [f for f in feats if abs(f.parameters["axis"][2]) > 0.9]
    [along] = [f for f in feats if abs(f.parameters["axis"][0]) > 0.9]
    assert (down.feature_type, along.feature_type) == (kind, "THROUGH_HOLE")
    assert (down.parameters["depth"], along.parameters["depth"]) == pytest.approx((depth, 80))


def test_holes_through_both_walls_of_a_pipe_stay_two(tmp_path):
    feats = built(tmp_path, {"op": "cylinder", "diameter": 40, "height": 50}, {"op": "hole", "diameter": 30, "at": [0, 0, 50]},
                  {"op": "hole", "diameter": 5, "at": [20, 0, 20], "direction": "-x"})
    assert sorted(f.parameters["depth"] for f in of_type(feats, "THROUGH_HOLE")) == pytest.approx([5, 5, 50], abs=0.01)


# ---------------------------------------------------------------------------
# What a trial of threads and gears found
# ---------------------------------------------------------------------------

SLAB = {"op": "box", "size": [80, 60, 12]}


@pytest.mark.parametrize("size, says, clearance", [
    ("Tr12x3", "Tr12x3", 0), ("Tr12x3", "Tr12x3", 0.15), ("Tr16x2", "Tr16x2", 0.1), ("Tr8x8(P2)", "Tr8x8(P2)", 0),
    ("1/2-10 Acme", "1/2-10 Acme", 0.1), ("M16", "M16", 0.15), ("M4", "M4", 0.15), ("#8-32", "#8-32", 0.15)])
def test_a_thread_keeps_its_name_inside_and_out_and_with_room_to_turn(tmp_path, size, says, clearance):
    [rod] = of_type(built(tmp_path, {"op": "threaded_rod", "size": size, "length": 20, "clearance": clearance}), "BOSS")
    assert rod.parameters["thread"].startswith(says)
    [hole] = of_type(built(tmp_path, SLAB, {"op": "hole", "thread": size, "at": [0, 0, 12], "clearance": clearance}), "THROUGH_HOLE")
    assert hole.parameters["thread"].startswith(says) and hole.parameters["through"]


def test_a_square_shaft_end_is_no_pocket(tmp_path):
    around = [{"op": "box", "mode": "cut", "size": size, "center": at} for size, at in (
        ([30, 10, 20], [0, 11, 40]), ([30, 10, 20], [0, -11, 40]), ([10, 30, 20], [11, 0, 40]), ([10, 30, 20], [-11, 0, 40]))]
    for steps in (around, [{"op": "box", "size": [12, 12, 15], "center": [0, 0, 47.5]}]):
        kinds = Counter(f.feature_type for f in built(tmp_path, {"op": "cylinder", "diameter": 20, "height": 40}, *steps))
        assert not kinds["POCKET"] and not kinds["SLOT"] and kinds["PAD"] == 1


@pytest.mark.parametrize("body", [SLAB, {"op": "cylinder", "diameter": 40, "height": 12}])
def test_a_square_hole_right_through_is_no_slot(tmp_path, body):
    features = built(tmp_path, body, {"op": "box", "mode": "cut", "size": [10, 10, 40], "center": [0, 0, 6]})
    [hole] = of_type(features, "POCKET")
    assert hole.parameters["through"] and not of_type(features, "SLOT")
    assert [round(hole.parameters[k], 3) for k in ("width", "length", "depth")] == [10, 10, 12]


def test_a_bore_is_not_one_of_the_holes_round_it(tmp_path):
    features = built(tmp_path, {"op": "gear", "module": 1.5, "teeth": 48, "width": 12}, {"op": "hole", "diameter": 12, "at": [0, 0, 12]},
                     {"op": "hole", "diameter": 12, "at": [21, 0, 12], "pattern": {"type": "polar", "count": 6}})
    [pattern] = of_type(features, "PATTERN")
    assert pattern.parameters["count"] == 6 and len(of_type(features, "THROUGH_HOLE")) == 7
    [teeth] = of_type(features, "TEETH")
    assert teeth.parameters["teeth"] == 48 and not of_type(features, "FILLET")


def test_a_step_nobody_drew_is_no_pocket(tmp_path):
    def milled(depth):
        return of_type(built(tmp_path, SLAB, {"op": "box", "mode": "cut", "size": [42, 39, 2 * depth], "center": [0, 0, 12]}), "POCKET")
    assert not milled(0.016)
    assert milled(0.2)[0].parameters["depth"] == pytest.approx(0.2)


def test_one_detector_that_fails_loses_only_its_own_features(tmp_path, monkeypatch):
    import cadvert.features as finder

    def broken(*_):
        raise KeyError("diameter")
    monkeypatch.setattr(finder, "_detect_chamfer", broken)
    kinds = Counter(f.feature_type for f in built(
        tmp_path, SLAB, {"op": "hole", "diameter": 6, "at": [0, 0, 12]},
        {"op": "chamfer", "distance": 1, "edges": {"on_face": "-z", "type": "line"}}))
    assert kinds["THROUGH_HOLE"] == 1 and not kinds["CHAMFER"]


@pytest.mark.parametrize("steps, kind, length, depth", [
    ([{"op": "cylinder", "diameter": 20, "height": 60}, {"op": "box", "mode": "cut", "size": [6, 6, 15], "center": [0, 10, 52.5]}],
     "SLOT", 15, 3),
    ([{"op": "cylinder", "diameter": 20, "height": 60}, {"op": "box", "mode": "cut", "size": [6, 6, 15], "center": [0, 10, 30]}],
     "POCKET", 15, 3),
    ([{"op": "gear", "module": 1.5, "teeth": 48, "width": 12, "bore": 14, "keyway": True}], "SLOT", 12, 2.3)])
def test_a_keyway_is_as_deep_as_its_standard_says(tmp_path, steps, kind, length, depth):
    features = built(tmp_path, *steps)
    [keyway] = of_type(features, "SLOT") + of_type(features, "POCKET")
    assert keyway.feature_type == kind
    assert (keyway.parameters["length"], keyway.parameters["depth"]) == pytest.approx((length, depth), abs=1e-2)
