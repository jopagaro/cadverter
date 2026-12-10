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

MAX_REPEAT = 500           # values one repeat may run through, over all its counters
MAX_FORMULA = 500          # characters
MAX_PARAMS = 200

_FUNCTIONS = {
    # Angles are degrees, like every other angle in a recipe.
    "sin": lambda a: math.sin(math.radians(a)),
    "cos": lambda a: math.cos(math.radians(a)),
    "tan": lambda a: math.tan(math.radians(a)),
    "asin": lambda a: math.degrees(math.asin(a)),
    "acos": lambda a: math.degrees(math.acos(a)),
    "atan": lambda a: math.degrees(math.atan(a)),
    "atan2": lambda y, x: math.degrees(math.atan2(y, x)),
    "sqrt": math.sqrt, "abs": abs, "min": min, "max": max, "exp": math.exp, "log": math.log,
    "floor": math.floor, "ceil": math.ceil, "round": round, "hypot": math.hypot,
}
_CONSTANTS = {"pi": math.pi}
_BINARY = {
    ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b, ast.Mod: lambda a, b: a % b, ast.Pow: lambda a, b: a ** b,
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
        tree = ast.parse(source.replace("^", "**"), mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        raise FormulaError(f"can't read the formula \"={source}\"") from None
    try:
        value = float(_value(tree.body, names))
    except FormulaError as exc:
        raise FormulaError(f"\"={source}\": {exc}") from None
    except ZeroDivisionError:
        raise FormulaError(f"\"={source}\" divides by zero") from None
    except (ValueError, OverflowError, TypeError, RecursionError):
        raise FormulaError(f"\"={source}\" has no value") from None
    if not math.isfinite(value):
        raise FormulaError(f"\"={source}\" has no value")
    return value


def _value(node, names: dict):
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise FormulaError("only numbers are allowed")
        return float(node.value)            # floats overflow; whole numbers would grow for ever
    if isinstance(node, ast.Name):
        if node.id in names:
            return names[node.id]
        if node.id in _CONSTANTS:
            return _CONSTANTS[node.id]
        known = ", ".join(sorted(names)) or "none are defined"
        raise FormulaError(f"unknown name {node.id!r} (names: {known})")
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        return _BINARY[type(node.op)](_value(node.left, names), _value(node.right, names))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _value(node.operand, names)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.IfExp):
        return _value(node.body if _value(node.test, names) else node.orelse, names)
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _COMPARE:
        return _COMPARE[type(node.ops[0])](_value(node.left, names), _value(node.comparators[0], names))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        fn = _FUNCTIONS.get(node.func.id)
        if fn is None:
            raise FormulaError(f"unknown function {node.func.id!r}; use {', '.join(sorted(_FUNCTIONS))}")
        return fn(*[_value(a, names) for a in node.args])
    raise FormulaError("use numbers, names, + - * / % ^, comparisons, a if b else c, and functions "
                       f"such as {', '.join(sorted(_FUNCTIONS)[:6])}")


def read_params(raw, known: dict | None = None) -> dict:
    """A recipe's ``params``, each worked out from the ones before it (and from *known*)."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise FormulaError("\"params\" must be an object of names and numbers, e.g. {\"w\": 80}")
    if len(raw) > MAX_PARAMS:
        raise FormulaError(f"\"params\" can have at most {MAX_PARAMS} names")
    names: dict = {}
    for key, v in raw.items():
        if not isinstance(key, str) or not key.isidentifier() or key in _FUNCTIONS or key in _CONSTANTS:
            raise FormulaError(f"{key!r} can't be a parameter name")
        if isinstance(v, str):
            names[key] = evaluate(v, {**(known or {}), **names})
        elif isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
            names[key] = v
        else:
            raise FormulaError(f"parameter {key!r} must be a number or a formula such as \"=w/2\"")
    return names


def instances(step: dict, names: dict) -> list[dict]:
    """A step with its formulas worked out: one copy, or one per value of its ``repeat``."""
    repeat = step.get("repeat")
    if repeat is None:
        return [resolve(step, names)]
    body = {k: v for k, v in step.items() if k != "repeat"}
    return [resolve(body, n) for n in _counters(repeat, names)]


def resolve(value, names: dict, key: str | None = None):
    """*value* with every formula in it replaced by its number."""
    if isinstance(value, str):
        if key not in _PLAIN and value.lstrip().startswith("="):
            return _tidy(evaluate(value, names))
        return value
    if isinstance(value, dict):
        return {k: resolve(v, names, k) for k, v in value.items()}
    if isinstance(value, list):
        out = []
        for item in value:
            if isinstance(item, dict) and "repeat" in item and "point" in item:
                if set(item) != {"repeat", "point"}:
                    raise FormulaError("a run of points is {\"repeat\": {\"k\": 40}, \"point\": [\"=…\", \"=…\"]}")
                out += [resolve(item["point"], n) for n in _counters(item["repeat"], names)]
            else:
                out.append(resolve(item, names, key))
        return out
    return value


def _tidy(v: float):
    """A whole number as an int, so a formula can be a count; float noise around one removed."""
    nearest = round(v)
    return nearest if abs(v - nearest) < 1e-9 * max(1.0, abs(v)) else v


def _counters(repeat, names: dict) -> list[dict]:
    """The names in scope for each turn of a repeat (several counters nest, the last fastest)."""
    if not isinstance(repeat, dict) or not repeat:
        raise FormulaError("\"repeat\" names a counter and how many, e.g. {\"i\": 6} for i = 0…5, "
                           "or {\"i\": [1, 6]} for i = 1…6")
    runs = [dict(names)]
    for key, span in repeat.items():
        if not isinstance(key, str) or not key.isidentifier() or key in _FUNCTIONS:
            raise FormulaError(f"{key!r} can't be a counter's name")
        span = resolve(span, names)
        if isinstance(span, int) and not isinstance(span, bool):
            values = range(span)
        elif (isinstance(span, list) and len(span) == 2
              and all(isinstance(v, int) and not isinstance(v, bool) for v in span)):
            values = range(span[0], span[1] + 1)
        else:
            raise FormulaError(f"\"repeat\" counter {key!r} must be a whole number or [first, last]")
        if not 1 <= len(values) * len(runs) <= MAX_REPEAT:
            raise FormulaError(f"a \"repeat\" must run between 1 and {MAX_REPEAT} times")
        runs = [{**n, key: v} for n in runs for v in values]
    return runs
