"""Named shapes: one body used as an outside, as the space inside it, and as pieces of its skin;
and hollowing a body joined from several."""
import pytest

from cadvert import build, named
from cadvert.build import RecipeError, _is_valid, _translate, _volume, build_part
from cadvert.export import open_edges, tessellate, weld
from cadvert.utils import extent

HULL = {"op": "freeform", "axis": "x", "top": [[0, 30], [90, 44], [190, 26]], "bottom": 8,
        "width": [[0, 66], [60, 78], [190, 62]], "flat": "bottom", "shape": 3, "waist": 0.4,
        "start": {"round": 10}, "end": {"round": 14}}
CABIN = {"op": "freeform", "axis": "x", "top": [[38, 44], [65, 62], [110, 62], [150, 40]], "bottom": 34,
         "width": [[38, 58], [90, 62], [150, 54]], "flat": "bottom", "start": {"round": 8}, "end": {"round": 8}}
ARCH = {"op": "cylinder", "mode": "cut", "diameter": 36, "height": 24, "base": [150, -45, 12], "axis": "+y",
        "mirror": "XZ"}


def _built(*steps, **recipe):
    return build_part({"steps": list(steps), **recipe})


def _sound(built, loose: int = 4) -> bool:
    """Closed, but for the odd triangle the mesher leaves out of a curved face."""
    return _is_valid(built.shape) and open_edges(weld(tessellate(built.shape)[0]).triangles) <= loose


def _refused(*steps, **recipe) -> str:
    with pytest.raises(RecipeError) as caught:
        _built(*steps, **recipe)
    return str(caught.value)


def _size(built) -> list:
    return [round(b - a, 3) for a, b in extent(built.shape).values()]


# ── Named shapes ─────────────────────────────────────────────────────────────

def test_a_shape_is_used_at_any_size():
    shapes = {"slab": {"op": "box", "size": ["=2*w", 20, 10]}}
    use = {"op": "shape", "name": "slab"}
    assert _size(_built(use, shapes=shapes, params={"w": 15})) == [30, 20, 10]
    assert _size(_built({**use, "inset": 2}, shapes=shapes, params={"w": 15})) == [26, 16, 6]
    assert _size(_built({**use, "outset": 1.5}, shapes=shapes, params={"w": 20})) == [43, 23, 13]


def test_what_a_shape_cuts_away_grows_as_it_shrinks():
    ring = [{"op": "cylinder", "diameter": 60, "height": 20},
            {"op": "hole", "diameter": 20, "at": [0, 0, 20], "through": True}]
    inner = _built({"op": "shape", "name": "ring", "inset": 2}, shapes={"ring": ring})
    assert inner.volume == pytest.approx(3.14159265 * (28**2 - 12**2) * 16, rel=1e-6)


def test_two_parts_of_one_assembly_can_share_shapes_given_to_them():
    shapes = {"slab": [{"op": "box", "size": ["=w", 20, 10]}]}
    assert _size(build_part({"steps": [{"op": "shape", "name": "slab"}]}, {"w": 12}, shapes)) == [12, 20, 10]


def test_freeform_outset_clears_the_shape_all_round():
    outer, inner = (_built({"op": "shape", "name": "hull", **by}, shapes={"hull": HULL})
                    for by in ({"outset": 1}, {}))
    assert _sound(outer)
    for (a, b), (c, d) in zip(extent(outer.shape).values(), extent(inner.shape).values()):
        assert c - a == pytest.approx(1, abs=0.1) and b - d == pytest.approx(1, abs=0.1)
    assert _volume(build._boolean("cut", inner.shape, [outer.shape])) < 1e-3


@pytest.mark.parametrize("steps, shapes, words", [
    ([{"op": "shape", "name": "x"}], {"a": HULL}, "\"shapes\" has \"a\""),
    ([{"op": "shape", "name": "x"}], None, "name it in the recipe's \"shapes\""),
    ([{"op": "shape", "name": "a"}], {"a": {"op": "shape", "name": "a"}}, "made from itself"),
    ([{"op": "shape", "name": "a", "inset": 1, "outset": 2}], {"a": HULL}, "not both"),
    ([{"op": "shape", "name": "a"}], {"a": {"op": "box", "sizes": 3}}, "step 1: unknown field(s) sizes"),
    ([{"op": "shape", "name": "a"}], {"a": 5}, "must be a step"),
    ([{"op": "shape", "name": "a", "inset": 30}], {"a": HULL}, "no room"),
    ([{"op": "shape", "name": "a", "inset": 2}], {"a": {**HULL, "wall": 2}}, "hollow already"),
])
def test_what_is_wrong_with_a_shape_is_put_in_words(steps, shapes, words):
    said = _refused(*steps, **({} if shapes is None else {"shapes": shapes}))
    assert words in said, said


def test_a_button_fits_its_window():
    window = {"type": "rect", "size": [40, 8], "center": [95, 22], "corner_radius": 2}
    shapes = {"hull": HULL}
    button = _built({"op": "panel", "of": "hull", "from": "-y", "profile": window, "thickness": 2, "gap": 0.3},
                    shapes=shapes)
    assert _sound(button) and button.solids == 1
    assert _size(button)[0] == pytest.approx(39.4, abs=0.01) and _size(button)[2] == pytest.approx(7.4, abs=0.01)
    shell = _built({"op": "shape", "name": "hull"},
                   {"op": "shape", "name": "hull", "inset": 2, "open": ["bottom"], "mode": "cut"},
                   {"op": "emboss", "from": "-y", "profile": window, "depth": 5}, shapes=shapes)
    assert _sound(shell)
    assert build._count_solids(build._boolean("intersect", shell.shape, [button.shape])) == 0


# ── Hollowing a body joined from several ─────────────────────────────────────

def test_shell_hollows_a_hull_with_a_cabin_and_wheel_arches():
    solid = _built(HULL, CABIN, ARCH)
    shell = _built(HULL, CABIN, ARCH, {"op": "shell", "thickness": 2.4, "open": ["-z"]})
    assert _sound(shell) and shell.solids == 1 and not shell.warnings
    assert 0.1 * solid.volume < shell.volume < 0.25 * solid.volume
    # One space from the hull up into the cabin, and it stays a wall away from the arches.
    look = [build._primitive("cylinder", {"diameter": 4, "height": 50, "base": [90, 0, 5]}),
            build._primitive("cylinder", {"diameter": 35, "height": 5, "base": [150, -21, 12], "axis": [0, 1, 0]})]
    assert _volume(build._boolean("intersect", shell.shape, look[:1])) == 0
    assert _volume(build._boolean("intersect", shell.shape, look[1:])) > 2 * 17.5**2


def test_a_cut_deeper_than_the_wall_is_reported():
    dent = {"op": "emboss", "from": "-y", "depth": 2, "profile": {"type": "rect", "size": [30, 10], "center": [95, 24]}}
    shell = {"op": "shell", "thickness": 2.4, "open": ["-z"]}
    thin = _built(HULL, dent, shell).warnings
    assert len(thin) == 1 and "only 0.4" in thin[0] and "mm thick near" in thin[0]
    gone = _built(HULL, {**dent, "depth": 4}, shell).warnings
    assert len(gone) == 1 and "breaks through the surface near" in gone[0]


# ── Mirrored steps, and booleans that go wrong ───────────────────────────────

def test_mirror_makes_the_other_side_too():
    box = {"op": "box", "size": [60, 40, 10]}
    holes = _built(box, {"op": "hole", "diameter": 4, "at": [20, 12, 10], "depth": 5, "mirror": "XZ"})
    assert holes.volume == pytest.approx(24000 - 2 * 3.14159265 * 4 * 5, rel=1e-6)
    posts = _built(box, {"op": "cylinder", "diameter": 6, "height": 8, "base": [10, 0, 9],
                         "mirror": {"plane": "YZ", "offset": 20}})
    assert extent(posts.shape)["X"] == pytest.approx((-30, 33), abs=1e-6)
    marks = _built(box, {"op": "emboss", "from": "+x", "depth": 1, "mirror": "YZ",
                         "profile": {"type": "circle", "diameter": 5, "center": [8, 5]}})
    assert marks.volume == pytest.approx(24000 - 2 * 3.14159265 * 2.5**2, rel=1e-4)
    assert "backwards" in _refused(box, {"op": "emboss", "from": "+x", "depth": 1, "mirror": "YZ", "text": "AB",
                                         "size": 5, "at": [0, 5]})
    assert "\"mirror\" is the plane" in _refused({**box, "mirror": 3})


def test_a_cut_that_fails_silently_is_tried_again(monkeypatch):
    real, calls = build._boolean, []

    def lazy(mode, body, tools, fuzzy=0.0, **more):
        calls.append(fuzzy)
        return body if len(calls) < give_up else real(mode, body, tools, fuzzy, **more)

    body = build._primitive("box", {"size": [20, 20, 20]})
    tool = build._primitive("box", {"size": [5, 5, 50]})
    monkeypatch.setattr(build, "_boolean", lazy)
    give_up = 3
    assert _volume(build._combined("cut", body, [tool])) == pytest.approx(8000 - 500)
    calls.clear()
    give_up = 99
    with pytest.raises(RecipeError, match="though it does reach the part"):
        build._combined("cut", body, [tool])
    calls.clear()                                       # one that truly misses is left alone
    assert _volume(build._combined("cut", body, [_translate(tool, [40, 0, 0])])) == pytest.approx(8000)
    assert len(calls) == 1


def test_shapes_once_made_are_kept():
    named._made.clear()
    use = [{"op": "shape", "name": "hull"}, {"op": "shape", "name": "hull", "inset": 2, "mode": "cut"}]
    first = _built(*use, shapes={"hull": HULL})
    kept = list(named._made.values())
    again = _built(*use, shapes={"hull": HULL})
    assert len(kept) == 2 and all(a is b for a, b in zip(kept, named._made.values()))
    assert again.volume == pytest.approx(first.volume, rel=1e-9)


def test_a_kept_shape_says_again_what_is_wrong_and_changes_with_those_it_uses():
    dented = [{"op": "box", "size": [40, 30, 20]}, {"op": "box", "mode": "cut", "size": [10, 30, 1.7],
                                                    "center": [0, 0, 19.15]},
              {"op": "emboss", "from": "+x", "depth": 1.7, "profile": {"type": "circle", "diameter": 8, "center": [0, 10]}}]
    use = [{"op": "shape", "name": "a"}, {"op": "shape", "name": "a", "inset": 2, "mode": "cut"}]
    first, again = (_built(*use, shapes={"a": dented}).warnings for _ in range(2))
    assert first == again and "mm thick near" in first[0]
    for wide in (10, 14):
        chain = {"a": {"op": "shape", "name": "b"}, "b": {"op": "shape", "name": "c"},
                 "c": {"op": "box", "size": [wide, 10, 10]}}
        assert _size(_built({"op": "shape", "name": "a"}, shapes=chain)) == [wide, 10, 10]
