"""Flowing shapes: freeform bodies, lofts, sweeps and curved profiles come out closed, the size
their numbers say and fit to cut and join; what can't be made says what to change."""
import math

import numpy as np
import pytest

from cadvert import shapes
from cadvert.build import RecipeError, _is_valid, _volume, build_part, write_step
from cadvert.export import open_edges, tessellate, weld
from cadvert.utils import extent, surface_area

CIRCLE = {"type": "circle", "diameter": 30}
SQUARE = {"type": "rect", "size": [40, 40], "corner_radius": 6}
PEBBLE = {"op": "freeform", "axis": "x", "top": [[0, 20], [50, 30], [100, 18]],
          "width": [[0, 30], [60, 44], [100, 30]], "start": "round", "end": "round"}


def _make(*steps, **recipe):
    """The part, once it is known to be one closed solid that a printer could use."""
    built = build_part({"steps": list(steps), **recipe})
    assert _is_valid(built.shape) and built.volume > 0
    assert open_edges(weld(tessellate(built.shape)[0]).triangles) == 0
    return built


def _refused(*steps) -> str:
    with pytest.raises(RecipeError) as caught:
        build_part({"steps": list(steps)})
    return str(caught.value)


def _size(built) -> list:
    return [round(b - a, 2) for a, b in extent(built.shape).values()]


# ── Profiles ─────────────────────────────────────────────────────────────────

def _drawn(profile):
    return _make({"op": "extrude", "profile": profile, "distance": 10})


def test_ellipse_and_superellipse_have_their_true_areas():
    assert _drawn({"type": "ellipse", "size": [60, 24]}).volume == pytest.approx(math.pi * 30 * 12 * 10, rel=1e-3)
    n = 4
    area = 4 * 30 * 12 * math.gamma(1 + 1 / n) ** 2 / math.gamma(1 + 2 / n)
    oval = _make({"op": "twisted_extrude", "profile": {"type": "superellipse", "size": [60, 24], "exponent": n},
                  "distance": 10})
    assert oval.volume == pytest.approx(area * 10, rel=1e-3)


def test_spline_passes_through_its_points_and_keeps_corners_and_straight_runs():
    half_moon = _drawn({"type": "spline", "points": [{"corner": [0, 0]}, {"line": [40, 0]}, [32, 16], [20, 20], [8, 16]]})
    assert _size(half_moon)[0] >= 40 and _size(half_moon)[2] == 10
    triangle = _drawn({"type": "spline", "points": [{"corner": [0, 0]}, {"corner": [30, 0]}, {"corner": [0, 20]}]})
    assert triangle.volume == pytest.approx(30 * 20 / 2 * 10, rel=1e-6)


def test_airfoil_is_as_long_and_thick_as_its_numbers():
    wing = _make({"op": "twisted_extrude", "profile": {"type": "airfoil", "naca": "0012", "chord": 100}, "distance": 10})
    assert _size(wing)[0] == pytest.approx(100, abs=0.2)
    assert _size(wing)[1] == pytest.approx(12, abs=0.4)          # its blunt trailing edge adds a little


# ── Freeform bodies ──────────────────────────────────────────────────────────

def test_freeform_body_is_as_high_and_wide_as_its_silhouettes():
    built = _make({"op": "freeform", "axis": "x", "top": [[0, 20], [50, 30], [100, 18]], "bottom": [[0, 4], [100, 0]],
                   "width": [[0, 30], [60, 44], [100, 30]], "center": 5})
    box = extent(built.shape)
    assert box["X"] == pytest.approx((0, 100), abs=1e-3)
    assert box["Y"] == pytest.approx((5 - 22, 5 + 22), abs=0.05)
    assert box["Z"][1] == pytest.approx(30, abs=0.05)


def test_freeform_with_only_a_width_is_round():
    ball = _make({"op": "freeform", "axis": "z", "span": [0, 40], "width": 40, "start": {"round": 20}, "end": {"round": 20}})
    assert ball.volume == pytest.approx(math.pi * 40 ** 3 / 6, rel=0.01)


def test_freeform_on_a_flat_base_sits_flat():
    built = _make({**PEBBLE, "flat": "bottom", "start": {"edge": 3}, "end": "point"})
    assert extent(built.shape)["Z"][0] == pytest.approx(0, abs=1e-6)


def test_edge_of_a_flat_base_is_rounded_as_it_is_made():
    sharp, eased = _make({**PEBBLE, "flat": "bottom"}), _make({**PEBBLE, "flat": {"bottom": 3}})
    assert 0 < sharp.volume - eased.volume < 0.02 * sharp.volume
    assert extent(eased.shape)["Z"][0] == pytest.approx(0, abs=1e-4)
    said = _refused({**PEBBLE, "flat": "bottom"}, {"op": "fillet", "radius": 3, "edges": {"on_face": "-z"}})
    assert '"flat": {"bottom": 3}' in said


def test_body_closed_at_both_ends_can_be_drilled_and_saved(tmp_path):
    """A face that meets itself loses the whole body to its own hole on the way through STEP."""
    from OCP.STEPControl import STEPControl_Reader
    whole = _make(PEBBLE)
    for at, way in (([50, 0, 0], "+z"), ([50, 22, 15], "-y")):
        built = _make(PEBBLE, {"op": "hole", "diameter": 8, "at": at, "direction": way, "depth": 8})
        assert 300 < whole.volume - built.volume < 450
        write_step(built.shape, tmp_path / "part.step")
        reader = STEPControl_Reader()
        reader.ReadFile(str(tmp_path / "part.step"))
        reader.TransferRoots()
        assert _volume(reader.OneShape()) == pytest.approx(built.volume, rel=1e-4)


def test_walls_are_as_thick_as_asked():
    whole, hollow = _make(PEBBLE), _make({**PEBBLE, "wall": 2})
    skin = surface_area(whole.shape) * 2
    assert 0.88 * skin < hollow.volume < skin             # a little less than the outside times the wall


def test_space_inside_is_what_the_wall_leaves():
    for step in (PEBBLE,
                 {"op": "loft", "sections": [{"offset": 0, "profile": CIRCLE}, {"offset": 50, "profile": SQUARE}]},
                 {"op": "sweep", "profile": CIRCLE, "path": [[0, 0, 0], [0, 0, 60], [80, 0, 60]], "bend": 25},
                 {"op": "twisted_extrude", "profile": SQUARE, "distance": 40, "twist": 30}):
        solid, wall, inside = (_make({**step, **more}) for more in ({}, {"wall": 2}, {"inside": 2}))
        assert wall.volume + inside.volume == pytest.approx(solid.volume, rel=1e-4)


def test_open_boat_has_no_deck():
    hull = {"op": "freeform", "axis": "x", "top": 90, "bottom": [[0, 10], [120, 0], [380, 50]],
            "width": [[0, 110], [120, 150], [380, 0]], "waist": 1}
    closed, opened = _make({**hull, "wall": 4}), _make({**hull, "wall": 4, "open": ["top"]})
    assert opened.volume < closed.volume - 100000


def test_left_and_right_edges_are_drawn_apart():
    built = _make({"op": "freeform", "axis": "x", "top": 30, "left": [[0, 20], [100, 30]], "right": [[0, 20], [50, 12],
                   [100, 25]], "flat": "bottom"})
    box = extent(built.shape)
    assert box["Y"] == pytest.approx((-25, 30), abs=0.05)
    said = _refused({"op": "freeform", "axis": "x", "span": [0, 100], "top": 30, "left": 20})
    assert "\"right\"" in said


# ── Lofts ────────────────────────────────────────────────────────────────────

def test_loft_between_squares_is_a_frustum():
    built = _make({"op": "loft", "sections": [{"offset": 0, "profile": {"type": "rect", "size": [60, 60]}},
                                              {"offset": 30, "profile": {"type": "rect", "size": [40, 40]}}]})
    assert built.volume == pytest.approx(30 / 3 * (3600 + 1600 + 2400), rel=1e-6)


def _hump(half: float, high: float, peak: float = 0) -> dict:
    """A section drawn by hand with a straight bottom, its points not in step with its neighbours'."""
    return {"type": "spline", "points": [{"corner": [-half, 0]}, {"line": [half, 0]}, [half + 2, 0.34 * high],
                                         [0.85 * half, 0.78 * high], [peak, high], [-0.78 * half, 0.7 * high],
                                         [-half - 2, 0.28 * high]]}


HUMPS = {"op": "loft", "sections": [{"plane": "YZ", "offset": x, "profile": _hump(*size)} for x, size in
                                    ((0, (25, 28.6, 3)), (18, (31, 37.8, 6)), (46, (33, 42, 8)), (70, (30, 37, 6)),
                                     (97, (28, 26, 2)), (125, (25, 18.5)))],
         "start": {"round": 24}, "end": {"round": 15}}


def test_loft_of_hand_drawn_sections_is_smooth_and_ends_inside_its_length():
    box = extent(_make(HUMPS).shape)
    assert box["X"] == pytest.approx((0, 125), abs=0.01)
    assert box["Z"][0] == pytest.approx(0, abs=0.01) and box["Z"][1] == pytest.approx(42, abs=0.5)
    # No lumps: cut across half way between two sections it is as big as they are.
    def across(x):
        slab = {"op": "box", "mode": "intersect", "size": [0.1, 200, 200], "center": [x, 0, 0]}
        return _make(HUMPS, slab).volume / 0.1
    assert across(46) > across(58) > across(70) > across(83) > across(97)


def test_loft_walls_follow_every_section():
    whole = _make(HUMPS)
    shell = _make({**HUMPS, "wall": 2, "open": ["bottom"]})
    inner = _make({**HUMPS, "inside": 2})
    assert whole.volume - inner.volume == pytest.approx(_make({**HUMPS, "wall": 2}).volume, rel=1e-4)
    floor = whole.volume - inner.volume - shell.volume
    assert 50 * 90 * 2 < floor < 70 * 125 * 2


def test_loft_edge_is_rounded_like_a_freeform_bodys():
    rounded, plain = (_make({**HUMPS, "start": "flat", "end": end}) for end in ({"edge": 2.5}, "flat"))
    assert 0 < plain.volume - rounded.volume < 500
    assert extent(rounded.shape)["X"] == pytest.approx((0, 125), abs=0.01)


def test_duct_with_flanges_bored_out_last():
    duct = {"op": "loft", "square_ends": True,
            "sections": [{"offset": 0, "profile": {"type": "circle", "diameter": 100}},
                         {"offset": 120, "profile": {"type": "rect", "size": [110, 110], "corner_radius": 6}}]}
    built = _make(duct, {"op": "cylinder", "diameter": 140, "height": 5},
                  {"op": "box", "size": [150, 150, 5], "center": [0, 0, 117.5]}, {**duct, "mode": "cut", "inside": 2})
    assert built.solids == 1 and not built.warnings
    tube = _make({**duct, "wall": 2}).volume
    round_flange = math.pi / 4 * (140 ** 2 - 100 ** 2) * 5
    square_flange = (150 ** 2 - 110 ** 2) * 5
    assert built.volume == pytest.approx(tube + round_flange + square_flange, rel=0.01)


@pytest.mark.parametrize("profile", [CIRCLE, SQUARE, {"type": "slot", "length": 50, "width": 20},
                                     {"type": "superellipse", "size": [40, 30]}])
def test_the_same_outline_set_on_an_end_joins_flush(profile):
    """An end strays from its true profile by less than the two are taken to be the same."""
    loft = {"op": "loft", "sections": [{"offset": 0, "profile": {"type": "regular_polygon", "sides": 6, "diameter": 50}},
                                       {"offset": 60, "profile": profile}]}
    collar = {"op": "extrude", "offset": 60, "distance": 10, "profile": profile}
    both = _make(loft, collar)
    assert both.solids == 1
    assert both.volume == pytest.approx(_make(loft).volume + _make(collar).volume, rel=2e-3)


def test_propeller_blade_of_airfoils_on_a_hub():
    built = _make(
        {"op": "cylinder", "diameter": 24, "height": 16, "base": [0, 0, -8]},
        {"op": "loft", "end": "round", "pattern": {"type": "polar", "count": 3},
         "sections": [{"plane": "YZ", "offset": 8, "angle": 40, "profile": {"type": "airfoil", "chord": 18}},
                      {"plane": "YZ", "offset": 45, "angle": 22, "scale": 1.2},
                      {"plane": "YZ", "offset": 85, "angle": 12, "scale": 0.6}]})
    assert built.solids == 1 and max(_size(built)) > 150


# ── Sweeps ───────────────────────────────────────────────────────────────────

def test_bent_pipe_is_its_section_times_its_length():
    pipe = _make({"op": "sweep", "profile": {"type": "circle", "diameter": 20}, "wall": 2, "bend": 25,
                  "path": [[0, 0, 0], [0, 0, 60], [80, 0, 60]]})
    length = 60 + 80 - 2 * 25 + math.pi / 2 * 25
    assert pipe.volume == pytest.approx(math.pi * (10 ** 2 - 8 ** 2) * length, rel=1e-4)


def test_spring_and_frame_and_hollow_ring():
    spring = _make({"op": "sweep", "profile": {"type": "circle", "diameter": 3},
                    "helix": {"diameter": 30, "pitch": 8, "turns": 4}})
    assert spring.volume == pytest.approx(math.pi * 1.5 ** 2 * 4 * math.hypot(math.pi * 30, 8), rel=2e-3)
    loop = [[0, 0, 0], [60, 0, 0], [60, 60, 0], [0, 60, 0], [0, 0, 0]]
    frame = _make({"op": "sweep", "profile": {"type": "rect", "size": [10, 10]}, "path": loop})
    assert frame.volume == pytest.approx(70 ** 2 * 10 - 50 ** 2 * 10, rel=1e-6)
    ring = {"op": "sweep", "profile": {"type": "circle", "diameter": 10}, "path": loop, "bend": 12}
    assert _make({**ring, "wall": 2}).volume == pytest.approx(_make(ring).volume * (1 - 0.6 ** 2), rel=1e-4)


# ── Extrusions, surfaces, lettering ──────────────────────────────────────────

def test_taper_twist_and_crown():
    block = {"op": "twisted_extrude", "profile": {"type": "rect", "size": [40, 30]}, "distance": 20}
    lean = 20 * math.tan(math.radians(5))
    w, d = 40 - 2 * lean, 30 - 2 * lean
    prismoid = 20 / 6 * (40 * 30 + w * d + (40 + w) * (30 + d))
    assert _make({**block, "taper": 5}).volume == pytest.approx(prismoid, rel=1e-6)
    assert _make({**block, "twist": 60}).volume == pytest.approx(24000, rel=5e-3)
    crowned = _make({**block, "crown": 4})
    assert _size(crowned)[2] == pytest.approx(24, abs=0.05) and crowned.volume > 24000
    dished = _make({**block, "crown": -4})
    assert dished.volume < 24000 and _size(dished)[2] == pytest.approx(20, abs=0.05)


def test_surface_from_heights_crowns_a_block():
    built = _make({"op": "surface", "size": [60, 40], "heights": [[10, 12, 10], [12, 16, 12], [10, 12, 10]], "base": 0})
    assert _size(built) == [60, 40, 16]


def _lettering() -> bool:
    try:
        return bool(shapes._font())
    except RecipeError:
        return False


@pytest.mark.skipif(not _lettering(), reason="no font to letter with")
def test_lettering_cut_and_raised():
    plate = {"op": "box", "size": [80, 20, 5]}
    words = {"op": "text", "text": "CAD 42", "size": 10, "depth": 1, "at": [0, 0, 5]}
    raised, cut = _make(plate, words), _make(plate, {**words, "mode": "cut"})
    assert _size(raised)[2] == 6 and _size(cut)[2] == 5
    assert raised.volume - 8000 == pytest.approx(8000 - cut.volume, rel=1e-3)
    assert "no 日" in _refused(plate, {**words, "text": "日"})


# ── Lines and shapes on a surface ────────────────────────────────────────────

def test_groove_runs_all_round():
    box = _make({"op": "box", "size": [60, 40, 20]}, {"op": "groove", "plane": "XY", "offset": 10, "width": 2, "depth": 1})
    assert box.volume == pytest.approx(48000 - 2 * (60 * 40 - 58 * 38), rel=1e-6)
    built = _make({**PEBBLE, "wall": 2}, {"op": "groove", "plane": "XY", "offset": 9, "width": 0.6, "depth": 0.8})
    assert built.solids == 1 and not built.warnings


def test_emboss_follows_the_surface():
    window = {"op": "emboss", "from": "+z", "profile": {"type": "rect", "size": [24, 14], "center": [50, 0]}}
    whole = _make(PEBBLE)
    sunk, raised = _make(PEBBLE, {**window, "depth": 1}), _make(PEBBLE, {**window, "height": 1})
    assert whole.volume - sunk.volume == pytest.approx(24 * 14, rel=0.15)
    assert raised.volume - whole.volume == pytest.approx(24 * 14, rel=0.15)


# ── What can't be made ───────────────────────────────────────────────────────

@pytest.mark.parametrize("step, words", [
    ({"op": "freeform", "axis": "x"}, "needs"),
    ({"op": "freeform", "axis": "x", "top": "high", "width": 20}, "[position, value]"),
    ({"op": "freeform", "axis": "x", "front": 3, "width": 20}, "top"),
    ({**PEBBLE, "start": "sharp"}, "round"),
    ({**PEBBLE, "wall": 40}, "thinner wall"),
    ({**PEBBLE, "open": ["end"]}, "wall"),
    ({"op": "loft", "sections": [{"offset": 0, "profile": CIRCLE}]}, "two"),
    ({"op": "loft", "sections": [{"offset": 0, "profile": CIRCLE}, {"offset": 0, "profile": SQUARE}]},
     "move them apart"),
    ({"op": "loft", "wall": 21, "sections": [{"offset": 0, "profile": SQUARE}, {"offset": 50, "profile": SQUARE}]},
     "no room"),
    ({"op": "sweep", "profile": CIRCLE, "path": [[0, 0, 0], [0, 0, 50], [50, 0, 50]], "bend": 10}, "larger bend"),
    ({"op": "sweep", "profile": CIRCLE, "path": [[0, 0, 0]]}, "path"),
    ({"op": "twisted_extrude", "profile": {"type": "rect", "size": [20, 20]}, "distance": 50, "taper": 20}, "taper"),
    ({"op": "surface", "size": [60, 40], "heights": [[1, 2], [1]]}, "same number"),
    ({"op": "extrude", "distance": 5, "profile": {"type": "spline", "points": [[0, 0], [20, 20], [20, 0], [0, 20]]}},
     "crosses itself"),
    ({"op": "extrude", "distance": 5, "profile": {"type": "airfoil", "naca": "12", "chord": 40}}, "four digits"),
])
def test_what_is_wrong_is_put_in_words(step, words):
    said = _refused(step)
    assert "Step 1" in said and words in said


def test_crossing_sections_are_named():
    said = _refused({"op": "loft", "sections": [{"offset": 0, "profile": CIRCLE},
                                                {"at": [0, 0, 5], "normal": [1, 0, 1], "profile": CIRCLE}]})
    assert "sections 1 and 2" in said


# ── Fillets, chamfers and shells ─────────────────────────────────────────────

def test_fillet_rounds_what_it_can_and_says_where_it_could_not():
    built = _make({"op": "box", "size": [60, 40, 20]}, {"op": "box", "size": [20, 4, 5], "center": [0, 0, 22.5]},
                  {"op": "fillet", "radius": 3, "edges": {"parallel_to": "z"}})
    (warning,) = built.warnings
    assert "4 of the 8 edges can't take a 3 mm radius" in warning and "near" in warning
    assert built.volume < 48400 - 4 * (1 - math.pi / 4) * 9 * 20


def test_fillet_too_big_says_what_would_fit():
    said = _refused({"op": "box", "size": [60, 40, 10]}, {"op": "fillet", "radius": 8, "edges": "all"})
    assert "about the most that fits" in said and "radius" in said


def test_fillet_that_fails_says_where():
    said = _refused({"op": "box", "size": [40, 30, 10]}, {"op": "fillet", "radius": 6})
    assert "the trouble is near [" in said


def test_shell_of_a_freeform_body_is_its_own_wall():
    shelled = _make(PEBBLE, {"op": "shell", "thickness": 2})
    assert shelled.volume == pytest.approx(_make({**PEBBLE, "wall": 2}).volume, rel=1e-6)


def test_shell_after_small_fillets_says_so():
    said = _refused({"op": "box", "size": [60, 40, 20]}, {"op": "shell", "thickness": 12})
    assert "mm is about the most" in said or "Shell a simpler shape" in said


@pytest.mark.parametrize("ends", [((40, 4), 20), (20, (40, 4)), ((40, 4), 12), ((60, 2), 30), ((30, 1), (14, 1))])
@pytest.mark.parametrize("square", [False, True])
def test_a_duct_from_a_square_to_a_round_end_has_room_inside(ends, square):
    def profile(size):
        return {"type": "circle", "diameter": size} if isinstance(size, int) else {"type": "rect", "size": [size[0], size[0]], "corner_radius": size[1]}
    duct = {"op": "loft", "square_ends": square, "sections": [{"profile": profile(x), "plane": "XY", "offset": 50 * k} for k, x in enumerate(ends)]}
    full = build_part({"steps": [duct]}).volume
    made = build_part({"steps": [{**duct, "wall": 1.5, "open": ["start", "end"]}]})
    assert made.solids == 1 and not made.warnings and 0.05 * full < made.volume < 0.6 * full


def test_every_shape_the_packaged_apps_are_tried_with():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parents[1] / "windows" / "tests"))
    import every_shape
    every_shape.main()


def test_a_hole_that_opencascade_leaves_out_is_found():
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Compound
    from cadvert.build import _boolean, _bounds, _left_out
    body = build_part({"steps": [PEBBLE]}).shape
    lo, hi = _bounds(body)
    drills = [build_part({"steps": [{"op": "cylinder", "diameter": 4, "height": 200, "base": [x, (lo[1] + hi[1]) / 2, -100]}]}).shape
              for x in lo[0] + (hi[0] - lo[0]) * np.array([0.35, 0.65])]
    nothing = TopoDS_Compound()
    BRep_Builder().MakeCompound(nothing)
    both, one = _boolean("cut", body, drills), _boolean("cut", body, drills[:1])
    assert _left_out("cut", body, [*drills, nothing], both) is None
    assert _left_out("cut", body, drills, one)[0] == pytest.approx(lo[0] + (hi[0] - lo[0]) * 0.65, abs=2)
    assert _left_out("cut", body, [nothing, nothing], body) is None


def test_drilling_that_first_breaks_the_body_is_done_another_way():
    """The first tries leave out a hole, and the next gives a broken body, whose faces can't be merged in any time."""
    made = build_part({"steps": [
        {"op": "freeform", "axis": "x", "top": [[0, 9], [40, 11], [85, 9]], "bottom": -8, "width": [[0, 34], [40, 40], [360, 34]],
         "shape": 3, "start": {"round": 14}, "end": {"round": 14}},
        {"op": "cylinder", "mode": "cut", "diameter": 6, "height": 6, "base": [20, 0, 5], "mirror": "XZ",
         "pattern": {"type": "linear", "direction": "+x", "count": 3, "spacing": 20}},
        {"op": "hole", "for": "M3", "head": "counterbored", "counterbore": {"depth": 5}, "direction": "+z", "at": [[13, 0, -8], [72, 0, -8]]}]})
    assert made.warnings == [] and made.volume == pytest.approx(204805.6, abs=5)
