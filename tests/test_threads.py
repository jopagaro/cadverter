"""Threads, gears and springs: sound solids of the right size, that fit what they are made to fit."""

import math
import time

import numpy as np
import pytest

from cadvert import build as B
from cadvert import export
from cadvert import hardware as H
from cadvert import threads as T
from cadvert.assemble import build_assembly
from cadvert.build import RecipeError, build_part

PLATE = {"op": "box", "size": [40, 40, 16]}
BOSS = [{"op": "box", "size": [40, 40, 6]}, {"op": "cylinder", "diameter": 12, "height": 24, "base": [0, 0, 6]}]


def mesh(shape):
    """(points, triangles, volume) of the part as it is exported, which must be watertight."""
    w = export.weld(export.tessellate(shape)[0])
    assert export.open_edges(w.triangles) == 0
    p = w.positions[w.triangles]
    return w.positions, len(w.triangles), float(np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() / 6)


def make(*steps, warnings=0, **recipe):
    """The part a recipe makes, checked: one sound, closed solid that exports at the size it is."""
    built = build_part({"steps": list(steps), **recipe})
    assert len(built.warnings) == warnings, built.warnings
    assert B._is_valid(built.shape) and B._count_solids(built.shape) == 1
    volume = B._volume(built.shape)
    assert mesh(built.shape)[2] == pytest.approx(volume, rel=0.02)
    return built.shape, volume


def refused(why, *steps):
    with pytest.raises(RecipeError, match=why):
        build_part({"steps": list(steps)})


def size(shape):
    lo, hi = bounds(shape)
    return [round(float(c), 3) for c in hi - lo]


def bounds(shape):
    from OCP.BRepBndLib import BRepBndLib
    from OCP.Bnd import Bnd_Box
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box, False, False)
    b = box.Get()
    return np.array(b[:3]), np.array(b[3:])


# ── Designations ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text, major, pitch, form, starts", [
    ("M8", 8, 1.25, "iso", 1), ("m10 x 1", 10, 1, "iso", 1), ("M2.5", 2.5, 0.45, "iso", 1),
    ("1/4-20", 6.35, 1.27, "iso", 1), ("1/4-28 UNF", 6.35, 25.4 / 28, "iso", 1), ("1/4", 6.35, 1.27, "iso", 1),
    ("#8-32", 4.1656, 0.79375, "iso", 1), ("8-32", 4.1656, 0.79375, "iso", 1), ("1-1/2-6", 38.1, 25.4 / 6, "iso", 1),
    ("Tr8x2", 8, 2, "trapezoidal", 1), ("Tr8x8(P2)", 8, 2, "trapezoidal", 4), ("T8x8", 8, 2, "trapezoidal", 4),
    ("1/2-10 ACME", 12.7, 2.54, "acme", 1), ("G1/2", 20.955, 25.4 / 14, "whitworth", 1),
    ("28-400", 27.64, 25.4 / 6, "rounded", 1), ("PCO-1881", 27.43, 2.7, "rounded", 1),
    ("M42x9(P3)", 42, 3, "iso", 3), ("M42xPh9P3", 42, 3, "iso", 3),
])
def test_designations(text, major, pitch, form, starts):
    t = T.read_thread(text)
    assert (t.major, t.pitch) == pytest.approx((major, pitch))
    assert (t.form, t.starts) == (form, starts)
    assert T.thread_size(text) == (t.major, t.pitch)


@pytest.mark.parametrize("text", ["", "M", "M0", "M9", "M8x9", "8", "1/0-20", "#11-20", "NPT1/2", "G5", "Tr8x3(P2)",
                                  "cheese", None, 8, ["M8"], "M" + "8" * 60])
def test_unknown_designations_say_how_to_write_one(text):
    with pytest.raises(RecipeError):
        T.read_thread(text)


def test_tap_drills_are_the_charts():
    for text, drill in (("M3", 2.5), ("M4", 3.3), ("M5", 4.2), ("M6", 5), ("M8", 6.75), ("M10", 8.5), ("M12", 10.25)):
        assert T.tap_drill(T.read_thread(text)) == pytest.approx(drill)


def test_a_measured_thread_gets_its_name_back():
    for text in ("M4", "M8", "M10x1", "1/4-20", "#8-32", "G1/2", "28-400"):
        assert T.thread_name(*T.thread_size(text)) == text
    assert T.thread_name(7.8, 1.25) == "M8"         # cut with a clearance
    assert T.thread_name(8, 3.3) is None


# ── Threaded rod ─────────────────────────────────────────────────────────────

def theory(t, length, internal=False):
    """The volume of a rod with square ends: the thread's section, turned."""
    strips = T._outline(t, internal, 0.0)
    r, z = np.vstack([T._bezier(s, np.linspace(0, 1, 200)) for s in strips]).T
    return math.pi * float(np.sum((r[1:] ** 2 + r[:-1] ** 2) / 2 * np.diff(z))) / t.pitch * length


@pytest.mark.parametrize("text, length", [("M3", 10), ("M8", 20), ("M20", 60), ("M6x0.5", 15), ("1/4-20", 25),
                                          ("Tr8x8(P2)", 50), ("1/2-10 ACME", 40), ("G1/2", 25), ("28-400", 40)])
def test_rods_are_sound_and_the_right_size(text, length):
    t = T.read_thread(text)
    start = time.perf_counter()
    shape = T.threaded_rod(t, length)
    assert time.perf_counter() - start < 1           # it takes a hundredth of a second
    shape, volume = make({"op": "threaded_rod", "size": text, "length": length})
    assert size(shape) == pytest.approx([t.major, t.major, length], abs=1e-3)
    assert volume == pytest.approx(theory(t, length), rel=0.03)     # the chamfers take the rest
    longer = B._volume(T.threaded_rod(t, length + 10 * t.pitch * t.starts))
    assert longer - volume == pytest.approx(theory(t, 10 * t.pitch * t.starts), rel=1e-4)


def wall(strips, t, p, hand=1):
    """The radius an outline has at each point's place along the thread."""
    r, z = np.vstack([T._bezier(s, np.linspace(0, 1, 200)) for s in strips]).T
    along = p[:, 2] - hand * t.pitch * t.starts * np.arctan2(p[:, 1], p[:, 0]) / (2 * math.pi)
    return np.interp((along - z[0]) % t.pitch + z[0], z, r)


@pytest.mark.parametrize("text", ["M8", "Tr8x8(P2)", "28-400", "1/2-10 ACME", "G1/2"])
def test_a_screw_fits_its_nut_with_the_clearance_asked_for(text):
    t = T.read_thread(text)
    length = 8 * t.pitch * t.starts
    for clearance in (0.0, 0.05):
        for internal, way in ((False, 1), (True, -1)):
            p = mesh(T.threaded_rod(t, length, internal=internal, clearance=clearance))[0]
            p = p[(p[:, 2] > 2 * t.pitch) & (p[:, 2] < length - 2 * t.pitch)]
            other = wall(T._outline(t, not internal, clearance), t, p)
            room = way * (other - np.hypot(p[:, 0], p[:, 1]))
            assert len(p) > 500 and room.min() > 1.9 * clearance - 1e-3


def test_a_left_hand_thread_winds_the_other_way():
    t = T.read_thread("M8")
    p = mesh(T.threaded_rod(t, 20, hand="left"))[0]
    p = p[(p[:, 2] > 3) & (p[:, 2] < 17)]
    strips = T._outline(t, False, 0.0)
    assert np.abs(wall(strips, t, p * [1, -1, 1]) - np.hypot(p[:, 0], p[:, 1])).max() < 1e-3
    assert np.abs(wall(strips, t, p) - np.hypot(p[:, 0], p[:, 1])).max() > 0.3


def test_rods_stand_where_they_are_told_and_come_in_patterns():
    shape, _ = make({"op": "box", "size": [60, 60, 6]}, {"op": "threaded_rod", "size": "M5", "length": 15,
                    "base": [20, 20, 6], "pattern": {"type": "polar", "count": 4}})
    assert size(shape) == [60, 60, 21]
    shape, _ = make({"op": "threaded_rod", "diameter": 10, "pitch": 3, "form": "rounded", "starts": 2, "length": 30,
                     "axis": "+x", "base": [5, 0, 0], "hand": "left", "clearance": 0.1})
    assert bounds(shape)[0] == pytest.approx([5, -4.9, -4.9], abs=1e-3)


def test_inch_recipes_get_the_same_screw():
    shape, _ = make({"op": "threaded_rod", "size": "1/4-20", "length": 1}, units="in")
    assert size(shape) == pytest.approx([6.35, 6.35, 25.4], abs=1e-3)


def test_rods_that_cannot_be_made_say_why():
    rod = {"op": "threaded_rod", "size": "M8", "length": 20}
    refused("too short for its pitch", {**rod, "length": 0.5})
    refused("more than 400 turns", {**rod, "size": "M1", "length": 900})
    refused("clearance of 0.5 is too much", {**rod, "clearance": 0.5})
    refused("can't be negative", {**rod, "clearance": -0.1})
    refused("\"hand\" must be", {**rod, "hand": "both"})
    refused("\"form\" must be", {**rod, "form": "square"})
    refused("not both", {**rod, "pitch": 1})
    refused("say which thread", {"op": "threaded_rod", "diameter": 8, "length": 20})
    refused("too coarse", {"op": "threaded_rod", "diameter": 5, "pitch": 5, "length": 20})


# ── Tapped holes ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("hole", [
    {}, {"depth": 12}, {"depth": 12, "thread_depth": 12}, {"thread_depth": 7}, {"hand": "left", "clearance": 0.05},
    {"counterbore": {"diameter": 11, "depth": 5}}, {"countersink": {"diameter": 12, "angle": 90}},
])
def test_tapped_holes(hole):
    shape, volume = make(PLATE, {"op": "hole", "thread": "M6", "at": [0, 0, 16], **hole})
    drilled = B._volume(make(PLATE, {"op": "hole", "thread": "M6", "at": [0, 0, 16], "threads": "cosmetic",
                                     **{k: v for k, v in hole.items() if k not in ("hand", "clearance")}})[0])
    assert size(shape) == [40, 40, 16]
    assert 10 < drilled - volume < 120              # the thread is cut into the wall of the drilled hole


def test_a_cosmetic_thread_is_only_drilled():
    _, volume = make(PLATE, {"op": "hole", "thread": "M6", "threads": "cosmetic", "at": [0, 0, 16]})
    assert 40 * 40 * 16 - volume == pytest.approx(math.pi * 2.5 ** 2 * 16)


@pytest.mark.parametrize("body, hole", [
    ([{"op": "cylinder", "diameter": 30, "height": 20}], {"at": [15, 0, 10], "direction": "-x", "depth": 12}),
    ([{"op": "cylinder", "diameter": 40, "height": 20}, {"op": "hole", "diameter": 28, "at": [0, 0, 20]}],
     {"at": [20, 0, 10], "direction": "-x", "depth": 10}),
    ([PLATE, {"op": "hole", "diameter": 5, "at": [20, 0, 8], "direction": "-x"}], {"at": [0, 0, 16]}),
    ([PLATE, {"op": "box", "mode": "cut", "size": [20, 40, 8], "center": [0, 0, 8]}], {"at": [0, 0, 16]}),
])
def test_tapped_holes_into_curves_and_other_holes(body, hole):
    make(*body, {"op": "hole", "thread": "M5", **hole})


def test_a_row_of_tapped_holes_is_quick_and_a_field_of_them_is_drilled():
    plate = {"op": "box", "size": [80, 60, 10]}
    at = [[x, y, 10] for x in (-30, -10, 10, 30) for y in (-20, 0, 20)]
    start = time.perf_counter()
    build_part({"steps": [plate, {"op": "hole", "thread": "M4", "at": at}]})
    assert time.perf_counter() - start < 8           # about half a second
    many = {"op": "hole", "thread": "M4", "at": [-36, -26, 10],
            "pattern": {"type": "grid", "count": 9, "spacing": 9, "count2": 6, "spacing2": 10}}
    try:
        built = build_part({"steps": [plate, many]})
    except RecipeError:                             # the grid's own words for it
        at = [[-36 + 9 * i, -26 + 10 * j, 10] for i in range(9) for j in range(6)]
        built = build_part({"steps": [plate, {"op": "hole", "thread": "M4", "at": at}]})
    assert "tap drill size without their threads" in built.warnings[0]


def test_parts_with_threads_in_them_can_still_be_cut():
    # The kernel used to merge the countersinks of two threads and then cut nothing at all.
    steps = [PLATE, {"op": "hole", "thread": "M6", "at": [[-10, 0, 16], [10, 0, 16]]}]
    _, whole = make(*steps)
    half = {"op": "box", "size": [60, 30, 30], "corner": [-30, 0, -5]}
    _, front = make(*steps, {**half, "mode": "cut"})
    _, back = make(*steps, {**half, "mode": "intersect"})
    assert front + back == pytest.approx(whole, rel=1e-5) and front == pytest.approx(back, rel=0.01)


def test_hole_threads_that_make_no_sense_are_refused():
    hole = {"op": "hole", "thread": "M6", "at": [0, 0, 16]}
    refused("leave out \"diameter\"", PLATE, {**hole, "diameter": 5})
    refused("deeper than the hole", PLATE, {**hole, "depth": 5, "thread_depth": 9})
    refused("\"threads\" must be", PLATE, {**hole, "threads": "yes"})
    refused("NPT", PLATE, {**hole, "thread": "1/2 NPT"})
    refused("thread", PLATE, {"op": "hole", "diameter": 5, "thread_depth": 4, "at": [0, 0, 16]})


# ── Threads on what is already there ─────────────────────────────────────────

@pytest.mark.parametrize("before, step", [
    ([], {"size": "M12"}), ([], {"size": "M12", "length": 14}), ([], {"size": "M12x1", "hand": "left"}),
    ([], {"pitch": 2, "form": "trapezoidal", "starts": 2}),
    ([{"op": "chamfer", "distance": 1, "edges": {"on_face": "+z"}}], {"size": "M12", "length": 14}),
    ([{"op": "fillet", "radius": 2, "edges": {"near": [6, 0, 6]}}], {"size": "M12", "length": 14}),
])
def test_a_boss_can_be_threaded(before, step):
    shape, volume = make(*BOSS, *before, {"op": "thread", "near": [6, 0, 30], **step})
    assert size(shape) == [40, 40, 30]
    assert volume < B._volume(build_part({"steps": BOSS}).shape) - 50


def test_a_bore_can_be_threaded_by_size_or_by_pitch():
    bore = {"op": "hole", "diameter": 10.25, "at": [0, 0, 16]}
    _, by_size = make(PLATE, bore, {"op": "thread", "size": "M12"})
    _, by_pitch = make(PLATE, bore, {"op": "thread", "pitch": 1.75})       # the bore is the tap drill's size
    assert by_pitch == pytest.approx(by_size)
    make(PLATE, {**bore, "depth": 12}, {"op": "thread", "size": "M12", "near": [5, 0, 16], "length": 8})


def test_a_bottle_neck_keeps_its_height():
    # The kernel measured the part by surface that had been trimmed away, and got 78.65.
    shape, _ = make({"op": "cylinder", "diameter": 60, "height": 60},
                    {"op": "cylinder", "diameter": 27.64, "height": 17.3, "base": [0, 0, 60]},
                    {"op": "hole", "diameter": 21, "at": [0, 0, 77.3], "depth": 75},
                    {"op": "thread", "size": "28-400", "near": [13.8, 0, 77.3]})
    assert size(shape) == [60, 60, 77.3]


def test_threads_that_have_nowhere_to_go():
    thread = {"op": "thread", "size": "M12", "near": [6, 0, 30]}
    refused("the cylinder there is 12 across; M10 needs one of 10", *BOSS, {**thread, "size": "M10"})
    refused("2 round faces; say which", *BOSS, {"op": "hole", "diameter": 5, "at": [0, 0, 30]},
            {"op": "thread", "size": "M12"})
    refused("no plain round face is near", *BOSS, {**thread, "near": [20, 20, 0]})
    refused("the part has no round face", PLATE, {"op": "thread", "size": "M12"})
    refused(r"thread goes 1.07 deep, and near \[.*\] the wall is only 0.75 thick", *BOSS,
            {"op": "hole", "diameter": 10.5, "at": [0, 0, 30]}, thread)
    refused("longer than the cylinder", *BOSS, {**thread, "length": 40})
    refused("needs one of 10.25", PLATE, {"op": "hole", "diameter": 5, "at": [0, 0, 16]}, {"op": "thread", "size": "M12"})


BORE = [{"op": "cylinder", "diameter": 30, "height": 12}, {"op": "hole", "diameter": 10.25, "at": [0, 0, 12]}]


def walls(shape, radius):
    """The plain cylinders of a radius that are left on a part, by length."""
    return [round(t.length, 3) for t in T._tubes(shape) if abs(t.radius - radius) < 1e-3]


@pytest.mark.parametrize("ease", [
    [{"op": "chamfer", "distance": 0.5, "edges": {"near": [5.1, 0, 12]}}],
    [{"op": "chamfer", "distance": 2.5, "edges": [{"near": [5.1, 0, 12]}, {"near": [5.1, 0, 0]}]}],
    [{"op": "fillet", "radius": 1.5, "edges": {"near": [5.1, 0, 12]}}],
])
def test_a_thread_takes_a_mouth_that_is_chamfered_or_rounded(ease):
    _, plain = make(*BORE, {"op": "thread", "size": "M12", "near": [5.1, 0, 11]})
    _, eased = make(*BORE, *ease, {"op": "thread", "size": "M12", "near": [5.1, 0, 11]})
    assert plain - 350 < eased <= plain + 0.1


@pytest.mark.parametrize("cut", [
    {"op": "box", "mode": "cut", "size": [2, 20, 30], "corner": [5, -10, -1]},
    {"op": "box", "mode": "cut", "size": [2, 20, 8], "corner": [-1, -10, 16]},
    {"op": "hole", "diameter": 3, "at": [6, 0, 18], "direction": "-x"},
])
def test_a_thread_goes_round_what_is_cut_into_its_shaft(cut):
    rod = {"op": "cylinder", "diameter": 12, "height": 24}
    thread = {"op": "thread", "size": "M12", "near": [-6, 0, 24]}
    _, first = make(rod, thread, cut)
    _, last = make(rod, cut, thread)
    assert last == pytest.approx(first, rel=0.01)


def test_a_thread_leaves_no_ring_its_mate_would_run_into():
    rod = {"op": "cylinder", "diameter": 12, "height": 24}
    chamfer = {"op": "chamfer", "distance": 1, "edges": {"near": [6, 0, 24]}}
    for length, left in ((24, []), (22.5, []), (20, [4])):
        shape, _ = make(rod, chamfer, {"op": "thread", "size": "M12", "near": [6, 0, 23], "length": length})
        assert walls(shape, 6) == pytest.approx(left, abs=1.2)


def test_a_threaded_rod_cut_away_opens_both_faces():
    shape, _ = make({"op": "cylinder", "diameter": 32, "height": 16},
                    {"op": "threaded_rod", "mode": "cut", "size": "M20", "length": 16})
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.gp import gp_Pnt
    from OCP.TopAbs import TopAbs_OUT
    solid = BRepClass3d_SolidClassifier(shape)
    for z in (0.05, 15.95):
        for k in range(12):
            solid.Perform(gp_Pnt(9.9 * math.cos(k * math.pi / 6), 9.9 * math.sin(k * math.pi / 6), z), 1e-6)
            assert solid.State() == TopAbs_OUT


def test_several_starts_for_any_size():
    rod = {"op": "threaded_rod", "length": 30}
    _, one = make({**rod, "size": "M42x9(P3)"})
    _, two = make({**rod, "size": "M42x3", "starts": 3})
    assert one == pytest.approx(two)
    refused("3 starts", {**rod, "size": "M42x9(P3)", "starts": 2})
    for word in ("M42x9", "starts", "pitch"):
        refused(word, {**rod, "size": "M42q"})


def test_a_coarse_thread_can_be_shallow():
    """With a "depth" the flanks are at 45 degrees, which a printer can make without support."""
    t = T._step_thread({"pitch": 6, "depth": 1.5}, 42)
    strips = T._outline(t, False, 0.0)
    (r0, z0), (r1, z1) = strips[1][0], strips[1][-1]
    assert r1 - r0 == pytest.approx(1.5) and abs(z1 - z0) == pytest.approx(1.5)
    neck = {"op": "cylinder", "diameter": 42, "height": 24}
    _, shallow = make(neck, {"op": "thread", "pitch": 6, "depth": 1.5})
    _, full = make(neck, {"op": "thread", "pitch": 6})
    assert math.pi * 19.5 ** 2 * 24 < shallow and full < shallow
    make(neck, {"op": "thread", "pitch": 6, "depth": 1.5, "form": "rounded"})
    make({"op": "threaded_rod", "size": "M42x6", "depth": 2, "length": 40})
    refused("\"depth\" of 3 doesn't go with a pitch of 6: with this form it can be 0.3 to 2.64", neck,
            {"op": "thread", "pitch": 6, "depth": 3})


# ── On a shaft ───────────────────────────────────────────────────────────────

SHAFT = {"op": "cylinder", "diameter": 14, "height": 60}


def solid_at(shape, *point):
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.gp import gp_Pnt
    from OCP.TopAbs import TopAbs_IN
    it = BRepClass3d_SolidClassifier(shape)
    it.Perform(gp_Pnt(*map(float, point)), 1e-6)
    return it.State() == TopAbs_IN


def test_a_shaft_and_a_gear_have_their_keyways_on_the_same_side():
    shaft, volume = make(SHAFT, {"op": "keyway", "near": [7, 0, 60], "length": 20})
    gear, _ = make({"op": "gear", "module": 2, "teeth": 20, "width": 8, "bore": 14, "keyway": True})
    assert not solid_at(shaft, 5, 0, 50) and solid_at(shaft, 3.9, 0, 50) and solid_at(shaft, 5, 0, 30)
    assert not solid_at(gear, 9, 0, 4) and solid_at(gear, 9.5, 0, 4)
    assert all(solid_at(gear, *at) for at in ((0, 9, 4), (0, -9, 4), (-9, 0, 4)))
    # 5 x 3 mm, 20 long, open at the end and round at the other, less what the circle leaves off
    assert math.pi * 49 * 60 - volume == pytest.approx(15 * 20, rel=0.12)


def test_keyways_where_they_are_told():
    shape, _ = make(SHAFT, {"op": "keyway", "near": [7, 0, 60], "length": 20, "offset": 5, "toward": "-y"})
    assert solid_at(shape, 0, -6, 57) and not solid_at(shape, 0, -6, 45) and solid_at(shape, 0, -6, 30)
    make(SHAFT, {"op": "keyway", "width": 3, "depth": 2})
    make({**SHAFT, "diameter": 0.5, "height": 2}, {"op": "keyway"}, units="in")
    refused("longer|60 long", SHAFT, {"op": "keyway", "length": 80})
    refused("square to the shaft", SHAFT, {"op": "keyway", "toward": "+z"})
    refused("no standard key for a diameter of 4 mm", {**SHAFT, "diameter": 4}, {"op": "keyway"})
    refused("both \"width\" and \"depth\"", SHAFT, {"op": "keyway", "width": 3})


def test_circlip_grooves():
    shape, volume = make(SHAFT, {"op": "circlip_groove", "near": [7, 0, 60], "offset": 3})
    assert walls(shape, 6.7) == [1.1] and sorted(walls(shape, 7)) == [3, 55.9]
    assert math.pi * 49 * 60 - volume == pytest.approx(math.pi * (49 - 6.7 ** 2) * 1.1)
    refused("\"offset\" is how far", SHAFT, {"op": "circlip_groove"})
    refused("no standard circlip", {**SHAFT, "diameter": 23}, {"op": "circlip_groove", "offset": 3})


def test_every_circlip_and_key_is_sound():
    for shaft in H._CIRCLIP[0]:
        clip = H.standard_part({"standard": "circlip", "size": shaft})
        assert B._is_valid(clip) and B._count_solids(clip) == 1
    key = H.standard_part({"standard": "key", "size": 14, "length": 20})
    assert size(key) == [20, 5, 5] and H.standard_name({"standard": "key", "size": 14, "length": 20}) == "Key 5x5x20"
    assert B._volume(H.standard_part({"standard": "key", "size": "5x5", "length": 20})) == pytest.approx(B._volume(key))
    with pytest.raises(RecipeError, match="there is 2x2, 3x3"):
        H.standard_part({"standard": "key", "size": "5x7", "length": 20})


# ── Gears ────────────────────────────────────────────────────────────────────

GEAR = {"op": "gear", "module": 2, "width": 5}


@pytest.mark.parametrize("gear, across", [
    ({"teeth": 60}, 124), ({"teeth": 8}, None), ({"teeth": 20, "bore": 10, "keyway": True,
                                                  "hub": {"diameter": 24, "height": 8}}, 44),
    ({"teeth": 24, "helix_angle": 20}, 2 * 24 / math.cos(math.radians(20)) + 4),
    ({"teeth": 24, "helix_angle": -30, "herringbone": True, "bore": 8}, 2 * 24 / math.cos(math.radians(30)) + 4),
    ({"teeth": 30, "internal": True}, 2 * 30 + 5 + 8), ({"teeth": 12, "internal": True, "pressure_angle": 30}, None),
    ({"teeth": 30, "internal": True, "helix_angle": 15, "outside_diameter": 90}, 90),
])
def test_gears(gear, across):
    shape, _ = make({**GEAR, **gear})
    got = size(shape)
    assert got[2] == 5 + gear.get("hub", {}).get("height", 0)
    assert across is None or got[0] == pytest.approx(across, rel=0.01)


def gap(a, b):
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    near = BRepExtrema_DistShapeShape(a, b)
    assert near.IsDone()
    return near.Value()


@pytest.mark.parametrize("n1, n2, helix, ring", [(9, 14, 0, False), (12, 15, 20, False), (12, 24, 0, True)])
def test_gears_run_together(n1, n2, helix, ring):
    # At the standard centre distance, wherever in the mesh they are, the teeth are apart by exactly
    # the backlash and nothing else touches: the tooth form is the true one.
    play = 0.1
    common = {**GEAR, "width": 3, "backlash": play}
    centre = 2 * (n2 - n1 if ring else n1 + n2) / 2 / math.cos(math.radians(helix))
    for turn in (0, 0.3 * 360 / n1):
        if ring:
            pair = ({**common, "teeth": n1, "angle": turn, "base": [centre, 0, 0]},
                    {**common, "teeth": n2, "angle": turn * n1 / n2, "internal": True})
        else:
            pair = ({**common, "teeth": n1, "angle": turn, "helix_angle": helix},
                    {**common, "teeth": n2, "angle": 180 + 180 / n2 - turn * n1 / n2, "helix_angle": -helix,
                     "base": [centre, 0, 0]})
        a, b = (build_part({"steps": [g]}).shape for g in pair)
        assert B._volume(B._boolean("add", a, [b])) == pytest.approx(B._volume(a) + B._volume(b))
        assert gap(a, b) == pytest.approx(play * math.cos(math.radians(20)), rel=0.02)


def test_a_gear_runs_on_a_rack():
    rack, _ = make({"op": "rack", "module": 2, "teeth": 7, "width": 5, "height": 8, "backlash": 0.1, "facing": "+x",
                    "along": "+y", "base": [0, 0, 2.5]})
    assert size(rack) == pytest.approx([8, 14 * math.pi, 5], abs=1e-3)
    for travel in (0.0, 0.3):                       # its pitch line is a module below the tips
        gear = build_part({"steps": [{**GEAR, "teeth": 12, "backlash": 0.1, "base": [6 + 12, travel * 2 * math.pi, 0],
                                      "angle": 180 + 15 + travel * 30}]}).shape
        assert gap(gear, rack) == pytest.approx(0.1 * math.cos(math.radians(20)), rel=0.02)


def test_gears_that_cannot_be_made_say_why():
    gear = {**GEAR, "teeth": 20}
    refused("between 6 and 400 teeth", {**gear, "teeth": 4})
    refused("bore is too big", {**gear, "bore": 34})
    refused("needs a \"bore\"", {**gear, "keyway": True})
    refused("\"hub\" is", {**gear, "hub": 20})
    refused("between -45 and 45", {**gear, "helix_angle": 60})
    refused("needs a \"helix_angle\"", {**gear, "herringbone": True})
    refused("is for a ring gear", {**gear, "outside_diameter": 50})
    refused("ring gear has no \"bore\"", {**gear, "internal": True, "bore": 5})
    refused("square to each other", {"op": "rack", "module": 2, "teeth": 4, "width": 5, "along": "+z"})


# ── Springs and helixes ──────────────────────────────────────────────────────

SPRING = {"op": "spring", "wire": 1.5, "diameter": 15, "turns": 8, "length": 40}


@pytest.mark.parametrize("change", [{}, {"ends": "ground"}, {"ends": "open", "hand": "left"}])
def test_springs(change):
    shape, volume = make({**SPRING, **change})
    # The wire stands a hair off square at its open ends, so its tip is a hair short of the plane.
    assert size(shape) == pytest.approx([15, 15, 40], abs=0.1)
    wire = math.pi * 0.75 ** 2 * 8 * math.hypot(13.5 * math.pi, 5)
    assert volume == pytest.approx(wire, rel=0.04)


def test_springs_by_inside_diameter_and_pitch():
    shape, _ = make({"op": "spring", "wire": 2, "inside_diameter": 16, "turns": 6, "pitch": 5, "ends": "open"})
    assert size(shape) == pytest.approx([20, 20, 32], abs=0.1)
    refused("coils would touch", {**SPRING, "length": 10})
    refused("at least 3 turns", {**SPRING, "turns": 2})
    refused("free \"length\", or the \"pitch\"", {**SPRING, "pitch": 5})
    refused("too thick", {**SPRING, "wire": 8})


def test_a_helix_winds_any_profile():
    flight = {"op": "helix", "profile": {"type": "rect", "size": [12, 2], "center": [10, 2]}, "pitch": 15, "turns": 2}
    _, volume = make(flight)
    assert volume == pytest.approx(math.pi * (16 ** 2 - 4 ** 2) * 2 * 2, rel=1e-3)
    tube = {"type": "circle", "diameter": 6, "center": [20, 0],
            "holes": [{"type": "circle", "diameter": 4, "center": [20, 0]}]}
    make({"op": "helix", "profile": tube, "pitch": 10, "height": 25, "hand": "left", "axis": "-y"})
    make({"op": "cylinder", "diameter": 30, "height": 40}, {**flight, "mode": "cut", "pitch": 12, "profile": {
        "type": "circle", "diameter": 4, "center": [15, 8]}})
    refused("run into the next", {**flight, "pitch": 1.5})
    refused("one side of the axis", {**flight, "profile": {"type": "rect", "size": [12, 2]}})
    refused("not both", {**flight, "height": 30})


# ── Nonsense ─────────────────────────────────────────────────────────────────

ODD = [None, "", [], {}, True, -1, 0, 1e9, float("nan"), "x", {"a": 1}, [1, 2], 10 ** 40]


@pytest.mark.parametrize("op, good", [
    ("threaded_rod", {"size": "M8", "length": 6}), ("spring", {"wire": 1, "diameter": 10, "turns": 3, "length": 9}),
    ("helix", {"profile": {"type": "rect", "size": [4, 2], "center": [10, 2]}, "pitch": 15, "turns": 1}),
    ("gear", {"module": 1, "teeth": 8, "width": 4, "hub": None}), ("rack", {"module": 1, "teeth": 2, "width": 4}),
    ("thread", {"size": "M12", "near": [6, 0, 30]}), ("hole", {"thread": "M6", "at": [0, 0, 6], "depth": 5}),
])
def test_wrong_values_are_refused_in_words(op, good):
    for field in (*T.SOLIDS.get(op, T.EDITS.get(op, ())), *(("thread", "threads", "thread_depth") if op == "hole" else ())):
        for odd in ODD:
            step = {"op": op, **{k: v for k, v in good.items() if v is not None}, field: odd}
            try:
                build_part({"steps": [*(BOSS if op in ("thread", "hole") else ()), step]})
            except RecipeError as exc:
                assert "OpenCascade" not in str(exc), (step, exc)


# ── holes for screws ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("kind, size, head", [
    ("socket_head_screw", "M3", "counterbored"), ("socket_head_screw", "M12", "counterbored"),
    ("socket_head_screw", "1/4-20", "counterbored"), ("countersunk_screw", "M3", "countersunk"),
    ("countersunk_screw", "M10", "countersunk"), ("countersunk_screw", "#8-32", "countersunk"),
    ("hex_bolt", "M8", None), ("hex_bolt", "3/8-16", None),
])
def test_a_hole_made_for_a_screw_takes_it(kind, size, head):
    from cadvert.assemble import build_assembly
    hole = {"op": "hole", "id": "h", "for": size, "at": [0, 0, 25], **({"head": head} if head else {})}
    built = build_assembly({
        "parts": {"plate": {"steps": [{"op": "box", "size": [60, 60, 25]}, hole]},
                  "screw": {"standard": kind, "size": size, "length": 30}},
        "place": [{"part": "plate"}, {"part": "screw", "to": "plate.h"}]})
    assert built.warnings == []
    top = built.components[1]["at"][2]
    if head == "counterbored":                       # its head is below the surface, by less than a millimetre
        high = H._row(kind, T.read_thread(size).major)[1]
        assert 0 < 25 - (top + high) < 1
    else:
        assert top == pytest.approx(25, abs=0.01)


def test_a_hole_for_a_screw_in_inches_and_what_is_refused():
    plate = {"op": "box", "size": [2, 2, 1]}
    made = build_part({"units": "in", "steps": [plate, {"op": "hole", "for": "1/4-20", "at": [0, 0, 1]}]})
    assert made.volume / 25.4 ** 3 == pytest.approx(4 - math.pi * (9 / 64) ** 2, rel=1e-6)
    for bad, said in (({"for": "M5", "diameter": 5}, "leave out diameter"), ({"head": "countersunk"}, "goes with \"for\""),
                      ({"for": "M5", "head": "sunk"}, "counterbored"), ({"for": "M7"}, "no standard clearance hole")):
        with pytest.raises(RecipeError, match=said):
            build_part({"steps": [{"op": "box", "size": [40, 40, 20]}, {"op": "hole", "at": [0, 0, 20], **bad}]})


def test_small_screws():
    heads = {"socket_head_screw": (4.5, 2.5), "pan_head_screw": (5.0, 2.1), "hex_bolt": (5.0, 1.7)}
    for kind, (across, high) in heads.items():
        screw = H.standard_part({"standard": kind, "size": "M2.5", "length": 8})
        x, _, z = size(screw)
        assert x == pytest.approx(across, abs=0.01) and z == pytest.approx(8 + high, abs=0.12)
    sunk = H.standard_part({"standard": "countersunk_screw", "size": "M2", "length": 6})
    assert size(sunk) == pytest.approx([3.8, 3.8, 6], abs=0.01)
    assert H.standard_name({"standard": "pan_head_screw", "size": "m2.5", "length": 8}) == "Pan head screw M2.5x8"
    with pytest.raises(RecipeError, match='"pan_head_screw" comes in M2 and M2.5'):
        H.standard_part({"standard": "button_head_screw", "size": "M2", "length": 8})
    plate = {"steps": [{"op": "box", "size": [30, 12, 4]},
                       {"op": "hole", "id": "flat", "for": "M2.5", "at": [-8, 0, 4]},
                       {"op": "hole", "id": "sunk", "for": "M2", "head": "countersunk", "at": [8, 0, 4]}]}
    built = build_assembly({
        "parts": {"plate": plate, "pan": {"standard": "pan_head_screw", "size": "M2.5", "length": 8, "threads": True},
                  "nut": {"standard": "hex_nut", "size": "M2.5"},
                  "flat": {"standard": "countersunk_screw", "size": "M2", "length": 6}},
        "place": [{"part": "plate"}, {"part": "pan", "to": "plate.flat"}, {"part": "nut", "to": "plate.flat.far"},
                  {"part": "flat", "to": "plate.sunk"}]})
    assert built.warnings == []
