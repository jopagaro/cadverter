"""Changing a long recipe without writing it all again.

An assembly or a set of plans can run to thousands of words of recipe, and a model that has to
repeat all of it to move one door takes minutes over it, costs its owner money, and tends to
lose something on the way. So the tools that take recipes also take a change::

    {"update": true, "place": [{"part": "lid", "at": [0, 0, 42]}]}
    {"update": true, "sheets": [{"number": "A-301", "view": "section", "axis": "x", "at": 4200}],
     "remove": ["A-501"]}
    {"update": true, "params": {"w": 90}, "steps": [{"id": "ribs", "op": "box", …}]}
    {"update": true, "parts": {"lid": {"update": true, "steps": [{"id": "holes", "op": "hole", …}]}}}

Everything it doesn't mention stays as it was.
"""

from __future__ import annotations

import copy

from .build import RecipeError

# Objects merged name by name; null takes a name out again.
_MERGED = ("params", "shapes", "project", "parts")


def revise(current: dict | None, change: dict) -> dict:
    """The recipe that *change* asks for: itself, or *current* with its changes made."""
    if not isinstance(change, dict):
        raise RecipeError("The recipe must be a JSON object")
    if not change.get("update"):
        return {k: v for k, v in change.items() if k not in ("update", "remove")}
    if not current:
        raise RecipeError("There is nothing to update yet: send the whole recipe, without \"update\"")
    out = copy.deepcopy(current)
    for name in _names(change.get("remove")):
        _remove(out, name)
    for key, value in change.items():
        if key in ("update", "remove"):
            continue
        if key in _MERGED:
            out[key] = _merge(out.get(key), _parts(out.get(key), value) if key == "parts" else value, key)
        elif key == "steps":
            out[key] = _steps(out.get(key), value)
        elif key == "building":
            out[key] = _building(out.get(key), value)
        elif key == "sheets":
            out[key] = _entries(out.get(key), _changed_sheets(out.get(key), value), key, _sheet)
        elif key == "place":
            out[key] = _entries(out.get(key), value, key, _placing)
        else:
            out[key] = value
    return out


def _parts(old, new):
    """Parts that are changes themselves ("update": true), made to the part of that name."""
    if not isinstance(new, dict):
        return new
    old = old if isinstance(old, dict) else {}
    out = {}
    for name, part in new.items():
        if isinstance(part, dict) and part.get("update"):
            if not isinstance(old.get(name), dict):
                raise RecipeError(f"can't update the part {name!r}: there is none with that name "
                                  f"(there is {', '.join(map(str, old)) or 'nothing'})")
            part = revise(old[name], part)
        out[name] = part
    return out


def _changed_sheets(old, new):
    """Sheets that are changes themselves ("update": true), made to the sheet with that number."""
    if not isinstance(new, list):
        return new
    old = [s for s in old if isinstance(s, dict)] if isinstance(old, list) else []
    out = []
    for sheet in new:
        if isinstance(sheet, dict) and sheet.get("update"):
            was = next((s for s in old if str(s.get("number")) == str(sheet.get("number"))), None)
            if was is None:
                raise RecipeError(f"can't update the sheet {sheet.get('number')!r}: there is none with that number "
                                  f"(there is {', '.join(str(s.get('number')) for s in old) or 'nothing'})")
            sheet = revise(was, sheet)
        out.append(sheet)
    return out


def _steps(old, new) -> list:
    """Steps are told apart by "id"; a new one goes at the end, or in front of the step named by
    its "before"."""
    if not isinstance(new, list):
        raise RecipeError("\"steps\" must be a list")
    out = list(old) if isinstance(old, list) else []

    def find(name) -> int | None:
        return next((i for i, s in enumerate(out) if isinstance(s, dict) and s.get("id") == name), None)

    for step in new:
        before = None
        if isinstance(step, dict) and "before" in step:
            before, step = step["before"], {k: v for k, v in step.items() if k != "before"}
        at = find(step["id"]) if isinstance(step, dict) and step.get("id") is not None else None
        if at is not None:
            out[at] = step
            continue
        place = len(out) if before is None else find(before)
        if place is None:
            raise RecipeError(f"no step has the id {before!r} to put another before (there is "
                              f"{', '.join(str(s['id']) for s in out if isinstance(s, dict) and s.get('id')) or 'none with an id'})")
        out.insert(place, step)
    return out


def _names(value) -> list[str]:
    if value is None:
        return []
    names = value if isinstance(value, list) else [value]
    if not all(isinstance(n, str) for n in names):
        raise RecipeError("\"remove\" is a list of names: parts, placements or steps by \"id\", or sheet numbers")
    return names


def _remove(recipe: dict, name: str) -> None:
    """Take out the part (and wherever it is placed), the placement, step or sheet called *name*."""
    parts, place, sheets, steps = (recipe.get(k) for k in ("parts", "place", "sheets", "steps"))
    found = False
    if isinstance(parts, dict) and name in parts:
        del parts[name]
        found = True
    for key, entries, fields in (("place", place, ("id", "part")), ("sheets", sheets, ("number", "title")),
                                 ("steps", steps, ("id",))):
        if isinstance(entries, list):
            kept = [e for e in entries if not (isinstance(e, dict) and name in [e.get(f) for f in fields])]
            found = found or len(kept) < len(entries)
            recipe[key] = kept
    if not found:
        known = [*(parts or {}), *(e.get("id") for e in place or [] if isinstance(e, dict)),
                 *(e.get("number") for e in sheets or [] if isinstance(e, dict)),
                 *(e.get("id") for e in steps or [] if isinstance(e, dict))]
        raise RecipeError(f"can't remove {name!r}: there is nothing with that name "
                          f"(there is {', '.join(str(k) for k in known if k) or 'nothing'})")


def _merge(old, new, key: str) -> dict:
    if not isinstance(new, dict):
        raise RecipeError(f"\"{key}\" must be an object")
    out = {**(old if isinstance(old, dict) else {}), **new}
    return {k: v for k, v in out.items() if v is not None}


def _building(old, new) -> dict:
    """A building's parts are replaced one by one; its levels, by name, the same way."""
    if not isinstance(new, dict):
        raise RecipeError("\"building\" must be an object")
    old = old if isinstance(old, dict) else {}
    out = _merge(old, new, "building")
    if isinstance(new.get("levels"), list) and isinstance(old.get("levels"), list):
        levels = list(old["levels"])
        for level in new["levels"]:
            name = level.get("name") if isinstance(level, dict) else None
            at = next((i for i, v in enumerate(levels) if isinstance(v, dict) and v.get("name") == name), None)
            if at is None:
                levels.append(level)
            else:
                levels[at] = _merge(levels[at], level, "levels")
        out["levels"] = levels
    return out


def _entries(old, new, key: str, identity) -> list:
    """Entries of a list that are told apart by a name: each new one takes the place of those
    with its name, or goes at the end."""
    if not isinstance(new, list):
        raise RecipeError(f"\"{key}\" must be a list")
    out = list(old) if isinstance(old, list) else []
    fresh: dict = {}
    for entry in new:
        fresh.setdefault(identity(entry), []).append(entry)
    for name, entries in fresh.items():
        at = [i for i, e in enumerate(out) if identity(e) == name]
        if at:
            out = [e for i, e in enumerate(out) if i not in at]
            out[at[0]:at[0]] = entries
        else:
            out += entries
    return out


def _placing(entry) -> tuple:
    if not isinstance(entry, dict):
        return (repr(entry),)
    return ("id", str(entry["id"])) if entry.get("id") else ("part", str(entry.get("part")))


def _sheet(entry) -> tuple:
    if not isinstance(entry, dict):
        return (repr(entry),)
    if entry.get("number"):
        return ("number", str(entry["number"]))
    return ("view", *(str(entry.get(k)) for k in ("view", "level", "side", "axis", "title")))
