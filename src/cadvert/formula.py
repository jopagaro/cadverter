"""Named sizes, formulas and repeats in recipes.

A recipe may name its key sizes once and work everything else out from them::

    {"params": {"w": 80, "t": 6, "bolt_circle": "=w - 20"},
     "steps": [
        {"op": "box", "size": ["=w", "=w", "=t"]},
        {"op": "hole", "diameter": 5.5, "repeat": {"i": 6},
         "at": ["=bolt_circle/2 * cos(60*i)", "=bolt_circle/2 * sin(60*i)", "=t"]}]}

Any string that starts with ``=`` is a formula. ``repeat`` runs a step once for each value of
a counter (``{"i": 6}`` is 0…5, ``{"i": [1, 6]}`` is 1…6), and inside a list of points
``{"repeat": {"k": 40}, "point": ["=…", "=…"]}`` stands for that many points, which is how a
recipe draws a cam, an airfoil or any other curve given by an equation.

Formulas are arithmetic and nothing else: they are parsed, checked against the short list of
operations below and evaluated here. No name, attribute, call or index outside that list is
accepted, so a formula can't reach the program or the machine.
"""

from __future__ import annotations

import ast
import math
from functools import lru_cache
from keyword import iskeyword
from unicodedata import normalize

MAX_REPEAT = 500           # values one repeat may run through, over all its counters
MAX_FORMULA = 500          # characters
MAX_PARAMS = 200
MAX_WORK = 20_000          # formulas one step may need worked out, over all its repeats


def _unit(a: float) -> float:
    """A sine or cosine that rounding has pushed a hair past 1, put back."""
    return max(-1.0, min(1.0, a)) if abs(a) < 1 + 1e-9 else a


def _power(a: float, b: float) -> float:
    if a < 0 and b != math.floor(b):
        raise FormulaError(f"{a:g} can't be raised to the power {b:g}: a negative number only takes whole powers")
    return a ** b


_FUNCTIONS = {
    # Angles are degrees, like every other angle in a recipe.
    "sin": lambda a: math.sin(math.radians(a)),
    "cos": lambda a: math.cos(math.radians(a)),
    "tan": lambda a: math.tan(math.radians(a)),
    "asin": lambda a: math.degrees(math.asin(_unit(a))),
    "acos": lambda a: math.degrees(math.acos(_unit(a))),
    "atan": lambda a: math.degrees(math.atan(a)),
    "atan2": lambda y, x: math.degrees(math.atan2(y, x)),
    "sqrt": lambda a: math.sqrt(0.0 if -1e-9 < a < 0 else a),
    "abs": abs, "min": lambda a, *b: min(a, *b, a), "max": lambda a, *b: max(a, *b, a),
    "exp": math.exp, "log": math.log, "floor": math.floor, "ceil": math.ceil, "hypot": math.hypot,
    "round": lambda a, digits=0.0: round(a, int(digits)),
}
_CONSTANTS = {"pi": math.pi}
_BINARY = {
    ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b, ast.Mod: lambda a, b: a % b, ast.Pow: _power,
    ast.FloorDiv: lambda a, b: a // b,
}
_COMPARE = {
    ast.Lt: lambda a, b: a < b, ast.LtE: lambda a, b: a <= b, ast.Gt: lambda a, b: a > b,
    ast.GtE: lambda a, b: a >= b, ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b,
}
# Fields whose text is never a formula, even if it starts with "=".
_PLAIN = {"id", "note", "name", "text", "title", "description", "op"}


class FormulaError(ValueError):
    pass


def evaluate(text: str, names: dict) -> float:
    """The value of a formula (with or without its leading ``=``)."""
    source = text.strip().lstrip("=").strip()
    if not source:
        raise FormulaError("the formula is empty")
    if len(source) > MAX_FORMULA:
        raise FormulaError(f"a formula can be at most {MAX_FORMULA} characters")
    try:
        tree = _parsed(source)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        raise FormulaError(f"can't read the formula \"={source}\"") from None
    try:
        value = _value(tree, names)
    except FormulaError as exc:
        raise FormulaError(f"\"={source}\": {exc}") from None
    except ZeroDivisionError:
        raise FormulaError(f"\"={source}\" divides by zero") from None
    except (ValueError, OverflowError, TypeError, RecursionError):
        raise FormulaError(f"\"={source}\" has no value") from None
    if not math.isfinite(value):
        raise FormulaError(f"\"={source}\" has no value")
    return value


@lru_cache(maxsize=2000)
def _parsed(source: str):
    return ast.parse(source.replace("^", "**"), mode="eval").body


def _value(node, names: dict) -> float:
    """What a piece of a formula comes to: always a float, as floats overflow where Python's whole
    numbers would go on growing until the machine gave up (``9^9^9^9``)."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise FormulaError("only numbers are allowed")
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id in names:
            if isinstance(names[node.id], str):
                raise FormulaError(f"{node.id} is the text {names[node.id]!r}, which can only stand by itself; "
                                   f"a formula starts with \"=\"")
            return float(names[node.id])
        if node.id in _CONSTANTS:
            return _CONSTANTS[node.id]
        known = ", ".join(sorted(names)) or "none are defined"
        raise FormulaError(f"unknown name {node.id!r} (names: {known})")
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        return float(_BINARY[type(node.op)](_value(node.left, names), _value(node.right, names)))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd, ast.Not)):
        v = _value(node.operand, names)
        return -v if isinstance(node.op, ast.USub) else float(not v) if isinstance(node.op, ast.Not) else v
    if isinstance(node, ast.IfExp):
        return _value(node.body if _value(node.test, names) else node.orelse, names)
    if isinstance(node, ast.BoolOp):
        both = all if isinstance(node.op, ast.And) else any
        return float(both(_value(v, names) for v in node.values))
    if isinstance(node, ast.Compare) and all(type(op) in _COMPARE for op in node.ops):
        values = [_value(v, names) for v in (node.left, *node.comparators)]
        return float(all(_COMPARE[type(op)](a, b) for op, a, b in zip(node.ops, values, values[1:])))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        fn = _FUNCTIONS.get(node.func.id)
        if fn is None:
            raise FormulaError(f"unknown function {node.func.id!r}; use {', '.join(sorted(_FUNCTIONS))}")
        given = [_value(a, names) for a in node.args]
        try:
            return float(fn(*given))
        except TypeError:
            raise FormulaError(f"{node.func.id}() can't take {len(given)} values") from None
        except (ValueError, OverflowError):
            raise FormulaError(f"{node.func.id}({', '.join(f'{v:g}' for v in given)}) has no value") from None
    raise FormulaError("use numbers, names, + - * / % ^, comparisons, a if b else c, and functions "
                       f"such as {', '.join(sorted(_FUNCTIONS)[:6])}")


def read_params(raw, known: dict | None = None) -> dict:
    """A recipe's ``params``, worked out from each other, in whatever order they come, and from
    *known*. (JSON objects have no order, and a program that passes a recipe on may change it.)

    Text that isn't a formula stays as it is, so that ``{"screw": "M5"}`` can be a hole's
    ``"thread": "=screw"``."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise FormulaError("\"params\" must be an object of names and sizes, e.g. {\"w\": 80}")
    if len(raw) > MAX_PARAMS:
        raise FormulaError(f"\"params\" can have at most {MAX_PARAMS} names")
    given = {_checked_name(key, "a parameter name"): (key, v) for key, v in raw.items()}
    names: dict = {}
    under_way: list[str] = []

    def work_out(name: str) -> None:
        key, v = given[name]
        if isinstance(v, str):
            under_way.append(name)
            for other in _names_in(v):
                # A name that stands in its own formula is the one from outside: {"w": "=w+2"}.
                if other in given and other not in names and other != name:
                    if other in under_way:
                        round_ = " and ".join(under_way[under_way.index(other):])
                        raise FormulaError(f"{round_} are worked out from each other; give one of them a size")
                    work_out(other)
            under_way.pop()
            names[name] = _text_or_value(v, {**(known or {}), **names})
        elif isinstance(v, (int, float)) and not isinstance(v, bool) and abs(v) < 1e300:
            names[name] = v
        else:
            raise FormulaError(f"parameter {key!r} must be a number or a formula such as \"=w/2\"")

    for name in given:
        if name not in names:
            work_out(name)
    return {name: names[name] for name in given}


def _names_in(text: str) -> list[str]:
    """The names a formula uses; none if it is plain text, or can't be read (which is told when
    it is worked out)."""
    source = text.strip()
    if not source.startswith("=") or len(source) > MAX_FORMULA:
        return []
    try:
        return [n.id for n in ast.walk(_parsed(source.lstrip("=").strip())) if isinstance(n, ast.Name)]
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return []


def _text_or_value(text: str, names: dict):
    if text.lstrip().startswith("="):
        return _worked_out(text, names)
    try:
        value = float(text)
    except ValueError:
        if not text.strip() or len(text) > MAX_FORMULA:
            raise FormulaError("a parameter's text can't be empty or very long") from None
        return text.strip()
    if not math.isfinite(value):
        raise FormulaError(f"{text.strip()!r} is not a size")
    return value


def _worked_out(text: str, names: dict):
    """A formula's value; the name of a parameter that is text gives that text."""
    alone = normalize("NFKC", text.strip().lstrip("=").strip())
    return names[alone] if isinstance(names.get(alone), str) else evaluate(text, names)


def _checked_name(key, what: str) -> str:
    """*key* as a formula would spell it, if a formula could use it at all."""
    name = normalize("NFKC", key) if isinstance(key, str) else ""
    if not name.isidentifier() or iskeyword(name) or name in _FUNCTIONS or name in _CONSTANTS:
        raise FormulaError(f"{key!r} can't be {what}: use letters, digits and _, and not a word formulas "
                           f"already use")
    return name


def instances(step: dict, names: dict) -> list[dict]:
    """A step with its formulas worked out: one copy, or one per value of its ``repeat``."""
    work = _Work()
    try:
        repeat = step.get("repeat")
        if repeat is None:
            return [resolve(step, names, work=work)]
        body = {k: v for k, v in step.items() if k != "repeat"}
        return [resolve(body, n, work=work) for n in _counters(repeat, names)]
    except RecursionError:
        raise FormulaError("the lists in it are nested too deeply") from None


class _Work:
    """How many formulas a step has needed so far. Repeats inside repeats multiply, and it is
    better to say so than to leave someone waiting."""

    def __init__(self):
        self.done = 0

    def add(self) -> None:
        self.done += 1
        if self.done > MAX_WORK:
            raise FormulaError(f"its repeats need more than {MAX_WORK:,} formulas worked out; use fewer "
                               f"points or fewer copies")


def resolve(value, names: dict, key: str | None = None, work: _Work | None = None):
    """*value* with every formula in it replaced by its number."""
    work = work or _Work()
    if isinstance(value, str):
        if key not in _PLAIN and value.lstrip().startswith("="):
            work.add()
            value = _worked_out(value, names)
            return value if isinstance(value, str) else _tidy(value)
        return value
    if isinstance(value, dict):
        return {k: resolve(v, names, k, work) for k, v in value.items()}
    if isinstance(value, list):
        out = []
        for item in value:
            if isinstance(item, dict) and "repeat" in item and "point" in item:
                if set(item) != {"repeat", "point"}:
                    raise FormulaError("a run of points is {\"repeat\": {\"k\": 40}, \"point\": [\"=…\", \"=…\"]}")
                out += [resolve(item["point"], n, None, work) for n in _counters(item["repeat"], names)]
            else:
                out.append(resolve(item, names, key, work))
        return out
    return value


def _tidy(v: float):
    """A whole number as an int, so a formula can be a count; float noise around one removed."""
    if abs(v) > 1e15:
        return v
    nearest = round(v)
    return nearest if abs(v - nearest) < 1e-9 * max(1.0, abs(v)) else v


def _counters(repeat, names: dict) -> list[dict]:
    """The names in scope for each turn of a repeat (several counters nest, the last fastest)."""
    if not isinstance(repeat, dict) or not repeat:
        raise FormulaError("\"repeat\" names a counter and how many, e.g. {\"i\": 6} for i = 0…5, "
                           "or {\"i\": [1, 6]} for i = 1…6")
    runs = [dict(names)]
    for key, span in repeat.items():
        name = _checked_name(key, "a counter's name")
        span = resolve(span, names)
        if isinstance(span, int) and not isinstance(span, bool):
            first, last = 0, span - 1
        elif (isinstance(span, list) and len(span) == 2
              and all(isinstance(v, int) and not isinstance(v, bool) for v in span)):
            first, last = span
        else:
            raise FormulaError(f"\"repeat\" counter {key!r} must be a whole number or [first, last]")
        if not 1 <= (last - first + 1) * len(runs) <= MAX_REPEAT:
            raise FormulaError(f"a \"repeat\" must run between 1 and {MAX_REPEAT} times")
        runs = [{**n, name: v} for n in runs for v in range(first, last + 1)]
    return runs
