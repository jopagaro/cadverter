"""Named sizes, formulas and repeats: the right answers, and no way to hang or escape."""

import math
import time

import pytest

from cadvert.formula import MAX_REPEAT, FormulaError, evaluate, instances, read_params, resolve


@pytest.mark.parametrize("text, value", [
    ("=w - 20", 60), ("w/2", 40), ("=2^3^2", 512), ("=-2^2", -4), ("=7 % 4", 3), ("=7 // 2", 3),
    ("=sin(30)", 0.5), ("=cos(60*i)", -0.5), ("=atan2(1, 1)", 45), ("=hypot(3, 4)", 5), ("=2*pi", 2 * math.pi),
    ("=max(t, 4, 2)", 6), ("=min(t)", 6), ("=round(2.4567, 2)", 2.46), ("=round(2.6)", 3), ("=floor(-0.5)", -1),
    ("=10 if i % 2 == 0 else 5", 10), ("=1 if 0 < i < 5 and not t > w else 0", 1), ("=(i > 1) * 3", 3),
    ("=acos(1.0000000000001)", 0), ("=sqrt(0.3 - 0.1*3)", 0),
])
def test_formulas_come_to_what_they_should(text, value):
    assert evaluate(text, {"w": 80, "t": 6, "i": 2}) == pytest.approx(value, abs=1e-6)


@pytest.mark.parametrize("text, why", [
    ("=", "empty"), ("=w +", "can't read"), ("=2 w", "can't read"), ("=q * 2", "unknown name 'q'.*names: w"),
    ("=w / 0", "divides by zero"), ("=sqrt(-4)", r"sqrt\(-4\) has no value"), ("=sin(1, 2)", "can't take 2"),
    ("=(-8)^(1/3)", "whole powers"), ("=nope(3)", "unknown function"), ("=log(0)", "no value"),
    ("='a'", "only numbers"), ("=True", "only numbers"), ("=[1,2]", "use numbers"), ("=1e400", "no value"),
])
def test_bad_formulas_say_what_is_wrong(text, why):
    with pytest.raises(FormulaError, match=why):
        evaluate(text, {"w": 80})


@pytest.mark.parametrize("text", [
    "=__import__('os').system('true')", "=().__class__", "=w.real", "=[x for x in (1,)][0]", "=(lambda: 1)()",
    "=f'{w}'", "=w if (y := 3) else 2", "=print(1)", "=sin(*[1])", "=round(1, ndigits=2)",
])
def test_a_formula_is_arithmetic_and_nothing_else(text):
    with pytest.raises(FormulaError):
        evaluate(text, {"w": 80})


@pytest.mark.parametrize("text", [
    "=9^9^9^9^9", "=n^n^n^n", "=floor(1e300)^floor(1e300)", "=" + "(" * 240 + "1" + ")" * 240,
    "=" + "-" * 490 + "1", "=" + "2^" * 240 + "2", "=" + "9" * 490 + "^9", "=1" + "+1" * 400,
])
def test_huge_and_deep_formulas_finish_at_once(text):
    start = time.perf_counter()
    try:
        assert math.isfinite(evaluate(text, {"n": 999}))
    except FormulaError:
        pass
    assert time.perf_counter() - start < 1


def test_params_are_worked_out_in_order_and_from_what_is_known():
    assert read_params({"w": 80, "half": "=w/2", "q": "=half + base"}, {"base": 5}) == {"w": 80, "half": 40, "q": 45}
    assert read_params(None) == {}
    assert evaluate("=µ*2", read_params({"µ": 3})) == 6          # however the letter was typed


def test_a_param_can_be_text_that_stands_by_itself():
    names = read_params({"screw": "M5", "pipe": "1/4-20", "same": "=screw", "w": "80"})
    assert names == {"screw": "M5", "pipe": "1/4-20", "same": "M5", "w": 80}
    [step] = instances({"op": "hole", "thread": "= screw", "diameter": "=w/2"}, names)
    assert step == {"op": "hole", "thread": "M5", "diameter": 40}
    with pytest.raises(FormulaError, match="screw is the text 'M5'"):
        evaluate("=screw + 1", names)


@pytest.mark.parametrize("raw", [
    [1], {"w": True}, {"w": None}, {"w": [1]}, {"w": 10 ** 400}, {"w": float("inf")}, {"2w": 1}, {"if": 1},
    {"sin": 1}, {"pi": 3}, {"a b": 1}, {"w": "80"[:0]}, {"a": "=b", "b": "=a"}, {f"p{i}": i for i in range(300)},
])
def test_bad_params_are_refused(raw):
    with pytest.raises(FormulaError):
        read_params(raw)


def test_a_repeat_makes_a_copy_for_each_value():
    step = {"op": "hole", "id": "=h", "diameter": "=d", "at": ["=10*i", "=10*j", 0], "repeat": {"i": 2, "j": [1, 3]}}
    out = instances(step, {"d": 5})
    assert [s["at"] for s in out] == [[10 * i, 10 * j, 0] for i in range(2) for j in (1, 2, 3)]
    assert out[0] == {"op": "hole", "id": "=h", "diameter": 5, "at": [0, 10, 0]}
    assert isinstance(out[0]["diameter"], int)


def test_a_run_of_points_is_drawn_from_an_equation():
    points = resolve([[0, 0], {"repeat": {"k": 5}, "point": ["=10*cos(90*k)", "=10*sin(90*k)"]}], {})
    assert points == [[0, 0], [10, 0], [0, 10], [-10, 0], [0, -10], [10, 0]]


@pytest.mark.parametrize("repeat", [
    6, {}, {"i": 0}, {"i": -3}, {"i": 2.5}, {"i": True}, {"i": [3, 1]}, {"i": [1, 2, 3]}, {"i": MAX_REPEAT + 1},
    {"i": 10 ** 30}, {"i": "=1e300"}, {"i": [-10 ** 30, 10 ** 30]}, {"i": 100, "j": 100}, {"for": 3}, {"pi": 3},
])
def test_bad_repeats_are_refused(repeat):
    with pytest.raises(FormulaError):
        instances({"op": "box", "repeat": repeat}, {})


def test_repeats_inside_repeats_are_stopped_before_they_take_minutes():
    ring = {"repeat": {"k": 500}, "point": ["=cos(k)", "=sin(k)"]}
    start = time.perf_counter()
    with pytest.raises(FormulaError, match="repeats need more than"):
        instances({"op": "extrude", "profile": {"points": [ring]}, "repeat": {"i": 500}}, {})
    assert time.perf_counter() - start < 3


def test_lists_nested_for_ever_are_refused():
    deep = []
    for _ in range(5000):
        deep = [deep]
    with pytest.raises(FormulaError, match="too deeply"):
        instances({"op": "box", "size": deep}, {})


def test_params_may_come_in_any_order():
    """Swift and Go shuffle an object's names when they pass it on, and a model may write them so."""
    raw = {"q": "=half + base", "half": "=w/2", "same": "=screw", "w": 80, "screw": "M5"}
    assert read_params(raw, {"base": 5}) == {"w": 80, "half": 40, "q": 45, "screw": "M5", "same": "M5"}
    assert list(read_params(raw, {"base": 5})) == list(raw)
    assert read_params({"w": "=w + 2", "h": "=w"}, {"w": 10}) == {"w": 12, "h": 12}       # its own name: from outside
    with pytest.raises(FormulaError, match="a and b are worked out from each other"):
        read_params({"a": "=b", "b": "=a+1"})
    with pytest.raises(FormulaError, match="unknown name 'c'"):
        read_params({"a": "=b", "b": "=c"})
    with pytest.raises(FormulaError, match="unknown name 'a'"):
        read_params({"a": "=a"})
