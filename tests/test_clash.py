"""Clash: the rays through two parts' triangles find what the kernel finds, where it can be trusted,
and leave alone what only fits closely."""
import math

import numpy as np
import pytest

pytest.importorskip("OCP")
from cadvert import assemble as A  # noqa: E402
from cadvert import clash  # noqa: E402
from cadvert.build import build_part  # noqa: E402

BOX = {"op": "box", "size": [20, 12, 6]}
PIN = {"op": "cylinder", "diameter": 10, "height": 14}
PLATE = [{"op": "box", "size": [30, 30, 8]}, {"op": "hole", "diameter": 10, "at": [0, 0, 8]}]
BALL = {"op": "sphere", "diameter": 12}
VASE = {"op": "loft", "sections": [{"plane": "XY", "offset": z, "profile": {"type": "circle", "diameter": d}}
                                   for z, d in ((0, 16), (8, 24), (20, 12))]}


def _part(*steps):
    return A._Part("part", "part", plain=build_part({"steps": list(steps)}).shape)


def _moved(x=0.0, y=0.0, z=0.0, turn=0.0, tilt=0.0):
    c, s, d, e = *(f(math.radians(turn)) for f in (math.cos, math.sin)), *(
        f(math.radians(tilt)) for f in (math.cos, math.sin))
    out = np.eye(4)
    out[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, d, -e], [0, e, d]])
    out[:3, 3] = x, y, z
    return out


def _room(a, b, at, spare=0.0):
    (lo, hi), (low, high) = A._box(a), A._turned_box(at, *A._box(b))
    return np.maximum(lo, low) - spare, np.minimum(hi, high) + spare


def _shared(a, b, at):
    return clash.shared(A._skin(a, A._whole), A._skin(b, A._whole).moved(at), *_room(a, b, at), A.PRESS_FIT)


@pytest.mark.parametrize("one, other, at", [
    ([BOX], [BOX], dict(x=12, y=3, z=2)),
    ([BOX], [PIN], dict(x=4, turn=20, tilt=35)),
    (PLATE, [PIN], dict(x=3, z=-2)),
    (PLATE, [BALL], dict(x=5, y=1, z=6)),
    ([VASE], [BOX], dict(x=9, z=5, tilt=12)),
    ([VASE], [VASE], dict(x=14, turn=40, tilt=70, z=9)),
])
def test_rays_find_what_the_kernel_finds(one, other, at):
    a, b, at = _part(*one), _part(*other), _moved(**at)
    volume, low, high = _shared(a, b, at)
    exact, *_ = A._common(a.plain, A._placed(b.plain, at), 0)
    assert volume == pytest.approx(exact, rel=0.03)
    lo, hi = _room(a, b, at)
    assert np.all(low >= lo - 0.02) and np.all(high <= hi + 0.02)


@pytest.mark.parametrize("one, other, at", [
    ([BOX], [BOX], dict(z=6)),                              # one on the other
    (PLATE, [PIN], dict()),                                 # a pin the size of its hole
    (PLATE, [{**PIN, "diameter": 10.04}], dict()),          # pressed in
    (PLATE, [{**PIN, "diameter": 10.04}], dict(turn=31)),
    ([VASE], [{"op": "box", "size": [40, 40, 5], "corner": [-20, -20, -5]}], dict()),
    (PLATE, [BALL], dict(x=50)),
])
def test_what_only_fits_closely_is_no_clash(one, other, at):
    assert _shared(_part(*one), _part(*other), _moved(**at)) is None


def test_a_mirrored_part_still_has_its_inside_inside():
    bracket = _part(BOX, {"op": "box", "size": [4, 12, 10], "corner": [6, -6, 0]})
    mirror = np.diag([-1.0, 1, 1, 1])
    volume, low, high = _shared(bracket, bracket, mirror)
    # The slab is shared whole; the upright ends, now on the other side, aren't.
    assert volume == pytest.approx(20 * 12 * 6, rel=0.01)
    assert np.allclose([low, high], [[-10, -6, 0], [10, 6, 6]], atol=0.15)


def test_near_is_measured_to_the_nearest_point():
    def near(a, b, at):
        return clash.near(A._skin(a, A._whole), A._skin(b, A._whole).moved(at), *_room(a, b, at, A.TOUCHING),
                          A.TOUCHING)
    box, ball, pin = _part(BOX), _part(BALL), _part(PIN)
    assert near(box, ball, _moved(z=12.4)) and not near(box, ball, _moved(z=12.6))          # over a face
    edge = math.hypot(6 + 0.4, 0) / math.sqrt(2)
    assert near(box, ball, _moved(y=6 + edge, z=6 + edge))                                  # beside an edge
    edge = math.hypot(6 + 0.6, 0) / math.sqrt(2)
    assert not near(box, ball, _moved(y=6 + edge, z=6 + edge))
    assert near(_part(*PLATE), pin, _moved()) and near(box, box, _moved(x=20.4))
    assert not near(_part({"op": "box", "size": [40, 40, 8]}, {"op": "hole", "diameter": 12, "at": [0, 0, 8]}), pin,
                    _moved(z=1))                                                            # 1 mm all round


def test_a_bar_right_through_a_plate_touches_it_though_no_edge_is_near():
    sheet = _part({"op": "box", "size": [200, 200, 2]})
    bar = _part({"op": "box", "size": [1, 1, 100], "center": [13, 17, 0]})
    assert clash.near(A._skin(sheet, A._whole), A._skin(bar, A._whole), np.array([12.5, 16.5, 0]),
                      np.array([13.5, 17.5, 2]), 0.01)
