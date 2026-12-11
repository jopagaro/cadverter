"""Threads and gear teeth in an assembly: whether they fit is worked out right, and "spin": "fit" makes them."""

import math

import numpy as np
import pytest

from cadvert import export
from cadvert.assemble import build_assembly
from cadvert.build import RecipeError, _solids


def rod(size="M12", length=30, **more):
    return {"steps": [{"op": "threaded_rod", "size": size, "length": length, **more}]}


def nut(size="M12", length=10, **more):
    return {"steps": [{"op": "box", "size": [40, 40, length]},
                      {"op": "threaded_rod", "mode": "cut", "size": size, "length": length, **more}]}


def gear(teeth, **more):
    return {"steps": [{"op": "gear", "module": 1.5, "teeth": teeth, "width": 8, **more}]}


def put(*place, **parts):
    return build_assembly({"parts": parts, "place": list(place)})


def on(a, b, *at, **more):
    """*b* at a position to *a*, which stands at the origin."""
    return put({"part": "a", "at": [0, 0, 0]}, {"part": "b", "at": list(at), **more}, a=a, b=b)


def spin(built):
    return next((c["spin"] for c in built.components if "spin" in c), 0)


# ── How much two parts share ─────────────────────────────────────────────────

def section(body, normal, at):
    """The outline of an exported body in a plane, as straight pieces."""
    normal = np.array(normal, float)
    u = np.cross(normal, [0.3, 0.5, 0.8])
    u /= np.linalg.norm(u)
    corners = body.positions[body.triangles]
    height = corners @ normal - at + 1e-7
    out = []
    for tri, h in zip(corners, height):
        if (h > 0).all() or (h <= 0).all():
            continue
        ends = [tri[i] + h[i] / (h[i] - h[j]) * (tri[j] - tri[i]) for i, j in ((0, 1), (1, 2), (2, 0))
                if (h[i] > 0) != (h[j] > 0)]
        out.append([(p @ u, p @ np.cross(normal, u)) for p in ends])
    return np.array(out)


def shared(built, normal=(0, 0, 1), at=4.0, step=0.02):
    """mm² of a plane that is inside two parts at once. (The kernel's own overlap of two threads is
    slow, and wrong often enough to be no use here.)"""
    a, b = (section(export.tessellate(solid)[0], normal, at) for solid in _solids(built.shape))
    total = 0.0
    low, high = max(a[:, :, 1].min(), b[:, :, 1].min()), min(a[:, :, 1].max(), b[:, :, 1].max())
    for y in np.arange(low + step / 2, high, step):
        spans = []
        for s in (a, b):
            s = s[(s[:, 0, 1] > y) != (s[:, 1, 1] > y)]
            x = np.sort(s[:, 0, 0] + (y - s[:, 0, 1]) / (s[:, 1, 1] - s[:, 0, 1]) * (s[:, 1, 0] - s[:, 0, 0]))
            spans.append(x[:len(x) // 2 * 2].reshape(-1, 2))
        for p, q in spans[0]:
            total += float(np.maximum(0, np.minimum(q, spans[1][:, 1]) - np.maximum(p, spans[1][:, 0])).sum()) * step
    return total


# ── Threads ──────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("size, how, axis", [
    ("M12", {}, "+z"), ("M12", {}, "-z"), ("M12", {"hand": "left"}, "+z"), ("M12x3(P1)", {}, "+z"),
    ("Tr12x3", {}, "-z"),
    ("M20x4", {"form": "rounded"}, "+z"), ("M20x4", {"depth": 1}, "+z"),
])
def test_a_nut_is_turned_until_it_goes_on(size, how, axis):
    a, b = rod(size, **how), nut(size, **how)
    loose = on(a, b, 0, 0, 11.3, axis=axis)
    assert shared(loose, (0, 1, 0), 0) > 0.5
    [said] = loose.warnings
    assert said.startswith("A and B: their threads are out of step and run into each other by")
    assert said.endswith("or use \"spin\": \"fit\".")

    fitted = on(a, b, 0, 0, 11.3, axis=axis, spin="fit")
    assert not fitted.warnings and shared(fitted, (0, 1, 0), 0) < 0.08 and shared(fitted, (1, 0, 0), 0) < 0.08
    # and the turn the warning gives is the one that does it
    told = float(said.split("\"spin\": ")[1].split(",")[0])
    assert told == pytest.approx(spin(fitted), abs=0.02)
    assert not on(a, b, 0, 0, 11.3, axis=axis, spin=told).warnings


def test_threads_that_never_fit_are_told_why():
    def said(a, b):
        [text] = on(a, b, 0, 0, 11.3).warnings
        with pytest.raises(RecipeError, match="can't make it fit A"):
            on(a, b, 0, 0, 11.3, spin="fit")
        return text
    assert "one is left-handed and the other right-handed" in said(rod(), nut(hand="left"))
    assert "a pitch of 1.75 and the other a pitch of 1.25" in said(rod(), nut("M12x1.25"))
    assert "a pitch of 1 with 3 starts" in said(rod("M12x3(P1)"), nut("M12x1"))
    with pytest.raises(RecipeError, match="Nearest is the thread of A, whose axis is 3 mm to the side"):
        on(rod(), nut(), 3, 0, 11.3, spin="fit")
    with pytest.raises(RecipeError, match="Place it after its mate"):
        put({"part": "b", "spin": "fit"}, {"part": "a"}, a=rod(), b=nut())
    with pytest.raises(RecipeError, match="has neither: give it \"threads\": true"):
        on(nut("M10"), {"standard": "hex_bolt", "size": "M10", "length": 30}, 0, 0, 10, spin="fit")
    with pytest.raises(RecipeError, match="number of degrees, or \"fit\""):
        on(rod(), nut(), 0, 0, 11.3, spin="tight")


def test_what_looks_the_same_however_it_is_turned_goes_in_by_itself():
    plate = {"steps": [{"op": "box", "size": [40, 40, 12]},
                       {"op": "hole", "id": "h", "thread": "M10", "at": [4, 0, 12]}]}
    for part in (rod("M10"), {"standard": "hex_bolt", "size": "M10", "length": 10, "threads": True}):
        down = -0.4 if "steps" in part else 0
        built = put({"part": "a"}, {"part": "b", "to": "a.h", "offset": down}, a=plate, b=part)
        assert not built.warnings and shared(built, (0, 1, 0), 0) < 0.08
    # Told how to stand, it stays so.
    assert put({"part": "a"}, {"part": "b", "to": "a.h", "offset": -0.4, "spin": 10}, a=plate, b=rod("M10")).warnings


def test_a_ring_left_unthreaded_still_collides():
    """What stays at full diameter isn't a thread, however well the threads fit."""
    neck = {"steps": [{"op": "cylinder", "diameter": 12, "height": 30},
                      {"op": "thread", "size": "M12", "near": [6, 0, 30], "length": 12}]}
    assert not on(neck, nut(), 0, 0, 19, spin="fit").warnings
    [said] = on(neck, nut(), 0, 0, 12, spin="fit").warnings
    assert "run into each other by" in said and "threads" not in said


def test_threads_inside_sub_assemblies():
    pair = {"place": [{"part": "a"}, {"part": "b", "at": [0, 0, 5.3], "spin": "fit"}]}
    parts = {"a": rod(), "b": nut(), "pair": pair}
    plate = {"steps": [{"op": "box", "size": [60, 60, 10]}, {"op": "hole", "thread": "M12", "at": [20, 0, 10]}]}
    assert not put({"part": "pair", "axis": "+x"}, **parts).warnings
    place = [{"part": "plate"}, {"part": "pair", "at": [20, 0, -21.9]}]
    [said] = put(*place, plate=plate, **parts).warnings
    assert "Plate and A: their threads" in said and "Turn Pair by \"spin\"" in said
    place[1]["spin"] = "fit"
    assert not put(*place, plate=plate, **parts).warnings


# ── Gears ────────────────────────────────────────────────────────────────────

def apart(n1, n2, helix=0.0):
    """The centre distance of two gears, by their pitch circles."""
    return 0.75 * (n1 + n2) / math.cos(math.radians(helix))


@pytest.mark.parametrize("one, other, axis", [
    ({}, {}, "+z"), ({}, {}, "-z"), ({"helix_angle": 25}, {"helix_angle": -25}, "+z"),
    ({"helix_angle": 25}, {"helix_angle": -25}, "-z"),
    ({"helix_angle": 25, "herringbone": True}, {"helix_angle": -25, "herringbone": True}, "+z"),
])
def test_gears_are_turned_until_they_mesh(one, other, axis):
    d = apart(24, 17, one.get("helix_angle", 0))
    at = 0.6 * d, 0.8 * d, 0 if axis == "+z" else 8
    a, b = gear(24, **one), gear(17, **other)
    loose, fitted = on(a, b, *at, axis=axis), on(a, b, *at, axis=axis, spin="fit")
    assert "their teeth are out of step" in loose.warnings[0] and shared(loose) > 0.3
    assert not fitted.warnings and max(shared(fitted, at=z) for z in (1, 4, 7)) < 0.03
    told = float(loose.warnings[0].split("\"spin\": ")[1].split(",")[0])
    assert told == pytest.approx(spin(fitted), abs=0.02)


def test_gears_at_the_wrong_distance():
    a, b = gear(24, helix_angle=30), gear(16, helix_angle=-30)
    [said] = [w for w in on(a, b, 30, 0, 0).warnings if "pitch circles" in w]
    assert "pitch circles are 41.57 and 27.71 mm across (module × teeth / cos(helix angle)), so their centres should be " \
           "34.64 mm apart, not 30.00" in said
    with pytest.raises(RecipeError, match="should be 30.00 mm apart, not 38.00"):
        on(gear(24), gear(16), 38, 0, 0, spin="fit")
    with pytest.raises(RecipeError, match="not level with this one"):
        on(gear(24), gear(16), 30, 0, 9, spin="fit")


def test_gears_that_are_not_a_pair():
    assert "one \"helix_angle\" must be the other's opposite" in on(
        gear(24, helix_angle=20), gear(16, helix_angle=20), apart(24, 16, 20), 0, 0).warnings[0]
    other = {"steps": [{"op": "gear", "module": 2, "teeth": 12, "width": 8}]}
    assert "their modules are 1.5 and 2" in on(gear(24), other, 30, 0, 0).warnings[0]
    assert "pressure angles are 20 and 25" in on(gear(24), gear(16, pressure_angle=25), 30, 0, 0).warnings[0]


def test_a_train_of_gears_and_a_rack():
    rack = {"steps": [{"op": "rack", "module": 1.5, "teeth": 16, "width": 8, "height": 6}]}
    place = [{"part": "b"}, {"part": "a", "at": [0, 30, 0], "spin": "fit"},
             {"part": "rack", "at": [1, 30 + 18 + 4.5, 4], "axis": "-y", "x_axis": "+x"}]
    [said] = put(*place, a=gear(24), b=gear(16), rack=rack).warnings
    assert "A and Rack: their teeth are out of step" in said and "Move Rack by [" in said
    place[2]["spin"] = "fit"
    built = put(*place, a=gear(24), b=gear(16), rack=rack)
    assert not built.warnings and abs(built.components[2]["at"][0] - 1) <= 1.5 * math.pi / 2 + 1e-6
    # the other way about: the rack first, the gears after it
    place = [{"part": "rack", "at": [1, -4.5, 4], "axis": "+y", "x_axis": "+x"},
             {"part": "b", "at": [0, 12, 0], "spin": "fit"},
             {"part": "a", "at": [0, 42, 0], "spin": "fit"}]
    assert not put(*place, a=gear(24), b=gear(16), rack=rack).warnings


def test_planets_between_a_sun_and_a_ring():
    ring = gear(60, internal=True)

    def train(sun, planet):
        return put({"part": "sun"}, {"part": "planet", "at": [apart(sun, planet), 0, 0], "spin": "fit",
                                     "pattern": {"type": "polar", "count": 4}}, {"part": "ring", "spin": "fit"},
                   sun=gear(sun), planet=gear(planet), ring=ring).warnings
    assert not train(20, 20)
    [said] = train(18, 21)                      # 78 doesn't divide by 4, so two planets can't go in
    assert "in 2 places" in said and "can't fit both as they stand" in said


def test_mirrored_gears_mesh_too():
    place = [{"part": "a", "at": [40, 0, 0], "mirror": "YZ"},
             {"part": "b", "at": [40 + apart(24, 16, 20), 0, 0], "mirror": "YZ", "spin": "fit"}]
    built = put(*place, a=gear(24, helix_angle=20), b=gear(16, helix_angle=-20))
    assert len(built.components) == 4 and not [w for w in built.warnings if "teeth" in w]


# ── Keys and circlips ────────────────────────────────────────────────────────

def test_a_key_and_a_circlip_go_where_their_steps_say():
    shaft = {"steps": [{"op": "cylinder", "diameter": 14, "height": 60},
                       {"op": "keyway", "id": "seat", "near": [7, 0, 60], "length": 20, "offset": 8},
                       {"op": "circlip_groove", "id": "stop", "near": [7, 0, 60], "offset": 5}]}
    built = put({"part": "shaft", "axis": "+x"}, {"part": "key", "to": "shaft.seat"},
                {"part": "clip", "to": "shaft.stop"}, {"part": "wheel", "at": [36, 0, 0], "axis": "+x"},
                shaft=shaft, key={"standard": "key", "size": 14, "length": 20},
                clip={"standard": "circlip", "size": 14}, wheel=gear(24, bore=14.1, keyway=True))
    assert not built.warnings
    key, clip = built.components[1], built.components[2]
    assert key["at"] == [42, 0, -4] and key["axis"] == "-z"
    assert clip["at"] == [53.9, 0, 0] and clip["axis"] == "+x"
