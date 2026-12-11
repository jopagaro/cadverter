"""Several views on one sheet, each with its own scale and title.

A "view" step holds steps of its own, in coordinates of its own, so nobody has to work out where
on the sheet a detail goes or how much larger it is drawn: every view is drawn by itself at its
scale, with its dimensions and its title, and then set beside the others where there is room. The
steps outside of any view are one view more, the main one, which keeps its coordinates and its
true size in the file; the others are enlarged or reduced next to it, and their dimensions say so
(DIMLFAC), so that a CAD program measures them right too.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace
from typing import Any

from .build import RecipeError, _label
from .drafting import item_numbers
from .sheet import MARGIN_MM, clear_of
from .symbols import _VIEWS, laid_out

GAP_MM = 8.0               # between two views, with all that belongs to them
NUDGE_MM = 40.0            # as far as views with a place of their own are moved off the notes, the tables or the title block
_OPPOSITE = {"left": "right", "right": "left", "top": "bottom", "bottom": "top"}
Box = tuple[float, float, float, float]
ON_SHEET = ("sheet", "notes", "table", "north_arrow", "scale_bar")         # steps that belong to the sheet


@dataclass
class _View:
    """One view: its steps, its scale if it names one, and itself drawn at the scales tried."""
    number: float                                # the step that holds it; 0 for the main one
    label: str
    name: str
    steps: list[tuple[float, Any]]
    scale: tuple[float, str] | None              # 5, "1:5"
    at: tuple[float, float] | None = None        # where the middle of its shapes goes on the paper
    id: str = ""
    beside_of: _View | None = None               # the one it lines up with, on a side of that one
    title: str = ""                              # the one of its titles meant, if it has several
    side: str = ""
    detail: dict | None = None                   # {"center", "diameter"} of what it shows enlarged of another view
    source: _View | None = None                  # and that one
    plain: Any = None                            # itself, its shapes alone
    shape: tuple[float, float] = (0.0, 0.0)      # millimetres, without annotation
    beside: tuple[float, float] = (25.0, 35.0)   # what the annotation adds on paper, guessed until it is drawn
    drawn: dict[float, tuple[Any, tuple]] = field(default_factory=dict)        # ratio → it, and the room opened up in it

    def box(self, ratio: float) -> Box:
        """The paper it takes at a scale, from the middle of its shapes: as drawn, or as far as can be told."""
        if ratio in self.drawn:
            from .draw import _union

            d = self.drawn[ratio][0]
            shapes, f = _union(d.view_boxes), d.paper_unit
            x, y = (shapes[0] + shapes[2]) / 2, (shapes[1] + shapes[3]) / 2
            return (d.extents[0] - x) / f, (d.extents[1] - y) / f, (d.extents[2] - x) / f, (d.extents[3] - y) / f
        w, h = (self.shape[k] / ratio + self.beside[k] for k in (0, 1))
        return -w / 2, -h / 2, w / 2, h / 2

    def off_middle(self, ratio: float, title: str) -> tuple[float, float]:
        """How far the middle of one of its titled views is from the middle of them all."""
        from .draw import _union

        d = self.drawn[ratio][0] if ratio in self.drawn else None
        one = d._titled_view(title) if d and len(d.view_boxes) > 1 else None
        if one is None:
            return 0.0, 0.0
        shapes = _union(d.view_boxes)
        return tuple((one[k] + one[k + 2] - shapes[k] - shapes[k + 2]) / 2 / d.paper_unit for k in (0, 1))

    def size(self, ratio: float) -> tuple[float, float]:
        box = self.box(ratio)
        return box[2] - box[0], box[3] - box[1]


class ViewSheet:
    """A sheet of views while it is being drawn."""

    def __init__(self, recipe: dict, numbered: list, name: str, units: str, building: bool):
        from .draw import _UNITS, _draw, _sheet_size

        self.recipe, self.name, self.units, self.building = recipe, name, units, building
        self.mm = _UNITS[units][1]
        self.on_it = [(i, s) for i, s in numbered if isinstance(s, dict) and s.get("op") in ON_SHEET]
        main = [(i, s) for i, s in numbered if not isinstance(s, dict) or s.get("op") not in (*ON_SHEET, "view")]
        sheet = next((s for _, s in self.on_it if s["op"] == "sheet"), None)
        if sheet is None:
            raise RecipeError("\"view\" steps stand on a sheet: add a \"sheet\" step")
        if recipe.get("text_height") is not None:
            raise RecipeError("leave \"text_height\" out on a sheet with \"view\" steps: every view gets the text the paper needs")
        for i, s in numbered:
            if isinstance(s, dict) and s.get("op") == "cover":
                raise RecipeError(f"{_label(int(i), s)}: a cover has no room for \"view\" steps", step=int(i))
        self.on_paper = 3.0 if max(_sheet_size(sheet)) <= 432 else 3.5
        self.host = _draw({**recipe, "steps": self.on_it}, name, units, None, 0, building, finish=False)
        self.projection = sheet.get("projection") if sheet.get("projection") in ("first", "third") else "third" if units in ("in", "ft") else "first"
        self.items = item_numbers(s for _, s in self.on_it if s["op"] == "table")
        self.views = [self._read(i, s) for i, s in numbered if isinstance(s, dict) and s.get("op") == "view"]
        if main:
            given = self._scale_of(sheet) if "scale" in sheet else None
            self.views.insert(0, _View(0, "", name, main, given))
        self._line_up({i: s["align_with"] for i, s in numbered if isinstance(s, dict) and s.get("op") == "view" and "align_with" in s})
        self._find_sources()
        for view in sorted(self.views, key=lambda v: v.source is not None):
            d = view.plain = self._draw(view, None, finish=False)
            self.building |= d.architectural
            view.shape = tuple((box[k + 2] - box[k]) * self.mm for k in (0, 1)) if (box := d.measured()) else (0.0, 0.0)

    def _find_sources(self) -> None:
        """What each enlarged detail is cut out of; it gets a ring there if the recipe has none."""
        wholes = [v for v in self.views if v.detail is None]
        for view in self.views:
            if view.detail is None:
                continue
            name = view.detail.get("view")
            if name is None:
                view.source = wholes[0] if wholes and (not wholes[0].number or len(wholes) == 1) else None
            else:
                view.source = next((v for v in wholes if self._goes_by(v, name)), None)
            if view.source is None:
                raise RecipeError(f"{view.label}: " + (f"no other view has the \"id\" or the title {name!r}" if name is not None else
                                  "say which view it is a detail of: \"detail_of\": {\"view\": its \"id\" or title, \"center\", \"diameter\"}"),
                                  step=int(view.number))
            steps, (x, y), size = view.source.steps, view.detail["center"], view.detail["diameter"]
            label = re.fullmatch(r"DETAIL\s+(\w{1,3})", view.name.strip().upper())
            ringed = any(isinstance(s, dict) and s.get("op") == "detail_mark" and isinstance(s.get("center"), list) and len(s["center"]) == 2
                         and all(isinstance(v, (int, float)) for v in s["center"]) and math.dist(s["center"], (x, y)) < size / 2 for _, s in steps)
            if label and not ringed:
                number = view.number + .4 if not view.source.number else len(steps) + 1.4
                steps.append((number, {"op": "detail_mark", "center": [x, y], "diameter": size, "label": label[1]}))

    @staticmethod
    def _goes_by(view: _View, name) -> bool:
        """Whether a view goes by an id or a title; the main one by those of its own titles."""
        from .drafting import _same_words

        names = [view.id, view.name] if view.number else [
            step.get(key, "") for _, step in view.steps if isinstance(step, dict) and step.get("op") == "view_title" for key in ("id", "text")]
        return isinstance(name, str) and bool(name.strip()) and any(_same_words(name, n) for n in names if n)

    def _line_up(self, wanted: dict[float, Any]) -> None:
        """Find the views that others are to line up with, by id or title; the main one goes by its own title."""
        for view in self.views:
            if view.number not in wanted:
                continue
            name = wanted[view.number]
            view.beside_of = next((v for v in self.views if v is not view and self._goes_by(v, name)), None)
            view.title = name
            if view.beside_of is None:
                raise RecipeError(f"{view.label}: no other view has the \"id\" or the title {name!r} to align with", step=int(view.number))
        for view in self.views:
            other, seen = view.beside_of, {id(view)}
            while other is not None:
                if id(other) in seen:
                    raise RecipeError(f"{view.label}: views can't each be aligned with the other: leave \"align_with\" out of one", step=int(view.number))
                seen.add(id(other))
                other = other.beside_of

    def _read(self, i: float, s: dict) -> _View:
        from .draw import _FIELDS, MAX_STEPS, _COMMON, _text, _xy

        label = _label(int(i), s)
        try:
            bad = set(s) - _FIELDS["view"] - _COMMON
            if bad:
                raise RecipeError(f"unknown field(s) {', '.join(sorted(bad))}; view takes {', '.join(sorted(_FIELDS['view']))}")
            title, steps = _text(s, "title").replace("\n", " "), s.get("steps")
            detail = _detail(s) if "detail_of" in s else None
            if detail and steps is None:
                steps = []
            if not isinstance(steps, list) or not steps and not detail:
                raise RecipeError("a view needs \"steps\" of its own, in its own coordinates, or \"detail_of\": a circle of another view to enlarge")
            if len(steps) > MAX_STEPS:
                raise RecipeError(f"a view can have at most {MAX_STEPS} steps")
            for n, step in steps:
                if isinstance(step, dict) and step.get("op") in (*ON_SHEET, "cover", "view"):
                    raise RecipeError(f"its step {int(n)}: \"{step['op']}\" goes on the sheet, not in a view")
            named = {"op": "view_title", "text": title, **({"number": s["number"]} if "number" in s else {})}
            titled = any(isinstance(step, dict) and step.get("op") == "view_title" for _, step in steps)
            if "side" in s and ("align_with" not in s or s["side"] not in _OPPOSITE):
                raise RecipeError("\"side\" is the side of the view named in \"align_with\" on which this one stands: \"left\", \"right\", "
                                  "\"top\" or \"bottom\"")
            return _View(i, f"{label} \"{title}\"", title, [*steps, *([] if titled else [(len(steps) + 1, named)])],
                         self._scale_of(s) if "scale" in s else None, _xy(s, "at") if "at" in s else None, str(s.get("id", "")),
                         side=s.get("side", ""), detail=detail)
        except RecipeError as exc:
            raise RecipeError(f"{label}: {exc}", step=int(i)) from None

    def _scale_of(self, s: dict) -> tuple[float, str]:
        from .draw import _scale
        from .drafting import IMPERIAL_SCALES

        paper, real = _scale(s["scale"])
        label = next((name for p, r, name in IMPERIAL_SCALES if self.units in ("ft", "in") and paper * r == p * real), f"{paper:g}:{real:g}")
        return real / paper, label

    def _draw(self, view: _View, scale: tuple[float, str] | None, finish: bool = True, room=((), ()), doc=None, at: int = 0):
        """The view by itself, in a document of its own or the sheet's."""
        from .drafting import spread
        from .draw import _draw

        try:
            return _draw({**self.recipe, "steps": spread(view.steps, room)}, view.name, self.units, None, 0, self.building,
                         by_itself=(scale, self.on_paper, at, self.items), doc=doc, finish=finish,
                         before=(lambda d: cut_out(view.source.plain, d, view.detail)) if view.source else None)
        except RecipeError as exc:
            if not view.number:
                raise
            raise RecipeError(f"{view.label}: {_its(str(exc))}", step=int(view.number)) from None

    def _try(self, view: _View, scale: tuple[float, str]) -> None:
        """Draw a view to see how much paper it takes, its parts moved apart until they are clear of each other."""
        from .draw import settled

        if scale[0] in view.drawn:
            return
        view.drawn[scale[0]] = settled(self._draw(view, scale), ([], []), lambda room: self._draw(view, scale, room=room))
        view.beside = tuple(max(view.size(scale[0])[k] - view.shape[k] / scale[0], 0.0) for k in (0, 1))

    # ── scales and places ─────────────────────────────────────────────────────

    def _scales(self) -> list[tuple[float, str]]:
        from .draw import _SCALES
        from .drafting import IMPERIAL_SCALES

        feet = self.units == "ft" or (self.units == "in" and self.building)
        return [(r / p, name) for p, r, name in (IMPERIAL_SCALES if feet else [(p, r, f"{p}:{r}") for p, r in _SCALES])]

    def _side(self, view: _View) -> str:
        """On which side of the one it lines up with a view stands: where the recipe says, or where
        the projection has it; a view as wide as the other is above or below it."""
        if view.side:
            return view.side
        (w, h), (wide, high) = view.shape, view.beside_of.shape
        word = next((side for side in _OPPOSITE if re.fullmatch(_VIEWS[side], " ".join(view.name.upper().split()))), None)
        if word:
            return word if self.projection == "third" else _OPPOSITE[word]
        return "bottom" if abs(w - wide) < abs(h - high) else "right"

    def _groups(self, shared: tuple[float, str] | None) -> list[dict[int, Box]]:
        """The views with what they take up, each from the middle of its shapes, those that line up
        with one another together: that middle is where the other's is, across or up the page."""
        boxes = [v.box((v.scale or shared)[0]) for v in self.views]
        middle: dict[int, tuple[float, float]] = {}
        group: dict[int, dict[int, Box]] = {}
        waiting = list(range(len(self.views)))
        while waiting:
            k = waiting.pop(0)
            view, box = self.views[k], boxes[k]
            if view.beside_of is None:
                middle[k], group[k] = view.at or (0.0, 0.0), {}
            else:
                other = next(n for n, v in enumerate(self.views) if v is view.beside_of)
                if other not in middle:
                    waiting.append(k)
                    continue
                group[k] = group[other]
                (x, y), along = middle[other], boxes[other]
                dx, dy = view.beside_of.off_middle((view.beside_of.scale or shared)[0], view.title)
                x, y = x + dx, y + dy
                along = _moved(along, (-dx, -dy))
                if view.at and self._fixed(view.beside_of):
                    x, y = (x, view.at[1]) if abs(view.at[0] - x) < abs(view.at[1] - y) else (view.at[0], y)
                else:
                    side = self._side(view)
                    n, up = (0, False) if side in ("left", "right") else (1, True)
                    sign = 1 if side in ("right", "top") else -1
                    out = (along[n + 2] + GAP_MM - box[n]) if sign > 0 else (along[n] - GAP_MM - box[n + 2])
                    while True:                  # past others on that side
                        at = (x, y + out) if up else (x + out, y)
                        here = _moved(box, at)
                        hit = [b for b in group[k].values() if _near(here, b)]
                        if not hit:
                            break
                        out += (max(b[n + 2] for b in hit) + GAP_MM - here[n]) if sign > 0 else (min(b[n] for b in hit) - GAP_MM - here[n + 2])
                    x, y = at
                middle[k] = x, y
            group[k][k] = _moved(box, middle[k])
        return [g for k, g in group.items() if self.views[k].beside_of is None]

    @staticmethod
    def _fixed(view: _View) -> bool:
        """Whether a view's place on the paper is given, its own or that of the one it lines up with."""
        while view.beside_of is not None:
            view = view.beside_of
        return view.at is not None

    def _places(self, shared: tuple[float, str] | None, pages: list, anyway: bool = False) -> tuple[Any, list[Box]] | None:
        """The part of the sheet the views fit, and what each takes up there, in paper millimetres."""
        groups = self._groups(shared)
        fixed = [g for g in groups if self._fixed(self.views[min(g)])]
        loose = [g for g in groups if g not in fixed]
        best = None
        for page in pages:
            x0, y0, x1, y1 = page.area
            there, far = self._off_the_rest(page, fixed)
            placed: dict[int, Box] | None = None if loose else {}
            if loose and not page.blocked and all(len(g) == 1 for g in loose):
                sizes = [(b[2] - b[0], b[3] - b[1]) for g in loose for b in g.values()]
                corners = packed(sizes, (x1 - x0 - 2 * GAP_MM, y1 - y0 - 2 * GAP_MM), anyway)
                if corners is not None:
                    placed = {k: (x0 + GAP_MM + x, y0 + GAP_MM + y, x0 + GAP_MM + x + w, y0 + GAP_MM + y + h)
                              for k, (x, y), (w, h) in zip((k for g in loose for k in g), corners, sizes)}
                    if not anyway and any(_near(a, b) for a in placed.values() for b in there.values()):
                        placed = None
            if placed is None:
                placed = fitted(loose, page.area, [*page.blocked, *there.values()])
            if placed is None and anyway:
                placed = {k: _moved(b, (x0 + GAP_MM - min(o[0] for o in g.values()), y1 - GAP_MM - max(o[3] for o in g.values())))
                          for g in loose for k, b in g.items()}
            if placed is not None:
                if best is None or far < best[0] - 1e-9:
                    best = far, page, [{**placed, **there}[k] for k in range(len(self.views))]
                if not far:
                    break
        return best and best[1:]

    def _off_the_rest(self, page, groups: list[dict[int, Box]]) -> tuple[dict[int, Box], float]:
        """The views with a place of their own, moved a little if that gets them off what else is on
        the sheet, all together or else one by one; and how far. What stays in the way is told."""
        w, h = page.paper
        frame, rest = (MARGIN_MM, MARGIN_MM, w - MARGIN_MM, h - MARGIN_MM), [box for _, box in self.host.occupied(page)]
        there = {k: box for g in groups for k, box in g.items()}
        if not there:
            return there, 0.0

        def nudge(boxes: list[Box], taken: list[Box]) -> tuple[float, float] | None:
            """The shortest way clear, with some air if there is room for it."""
            ways = (clear_of(boxes, frame, taken, air, (0.0, 0.0)) for air in (3.0, 1.0))
            return next((way for way in ways if way and abs(way[0]) + abs(way[1]) <= NUDGE_MM), None)

        off = nudge(list(there.values()), rest)
        if off:
            return {k: _moved(box, off) for k, box in there.items()}, abs(off[0]) + abs(off[1])
        far = 0.0
        for group in groups:
            others = [box for k, box in there.items() if k not in group]
            off = nudge(list(group.values()), [*rest, *others])
            if off:
                there.update({k: _moved(box, off) for k, box in group.items()})
                far += abs(off[0]) + abs(off[1])
            else:
                far += 10 * NUDGE_MM
        return there, far

    def arrange(self, pages: list) -> tuple[Any, list[Box], tuple[float, str] | None, bool]:
        """Draw the views, those without a scale at the largest at which all fit: the way of laying
        out the sheet, what each view takes up there, that scale, and whether everything fits."""
        open_ones = [v for v in self.views if v.scale is None]
        for view in self.views:
            if view.scale is not None:
                self._try(view, view.scale)
        scales = self._scales() if open_ones else [None]
        last = None
        for shared in scales:
            if shared is not None and self._places(shared, pages) is None:
                continue                         # it wouldn't fit even if its annotation took no more than it does elsewhere
            for view in open_ones:
                self._try(view, shared)
            last = shared
            found = self._places(shared, pages)
            if found:
                return *found, shared, True
        if open_ones and last is None:
            area = pages[0].area
            last = next((s for s in scales if all(v.shape[k] / s[0] < area[k + 2] - area[k] for v in open_ones for k in (0, 1))), scales[-1])
            for view in open_ones:
                self._try(view, last)
        return *self._places(last, pages[:1], True), last, False

    # ── the sheet ─────────────────────────────────────────────────────────────

    def build(self) -> Any:
        from .draw import DrawingResult, _sheet_name, _sheet_size

        host = self.host
        host.architectural, host.on_paper = self.building, self.on_paper
        _, sheet = host.sheet
        host.sheet_label = _sheet_name(sheet)
        for attempt in range(2):
            host.layout = host.plan_sheet(sheet, self.on_paper)
            pages = [host.layout, *([replace(host.layout, area=host.layout.below)] if host.layout.below else []),
                     *([host.layout.around] if host.layout.around else [])]
            page, took, shared, fits = self.arrange(pages)
            scales = [v.scale or shared for v in self.views]
            main = next((v for v in self.views if not v.number), None)
            f = scales[0][0] / self.mm                          # drawing units per paper millimetre
            host.ratio = scales[0][0]
            host.scale_label = scales[0][1] if main or len({r for r, _ in scales}) == 1 else "AS SHOWN"
            if host.scale_label != "AS SHOWN" or not any(s["op"] == "scale_bar" for _, s in self.on_it):
                break
            host.warnings.append("There is no scale bar, as the views have different scales.")
            host.late = [job for job in host.late if job[1] != "scale_bar"]
        host.paper_unit, host.text_height, host.layout, host.fits = f, self.on_paper * f, page, fits
        area = page.area

        x0, y0 = 0.0, 0.0
        if main:                                                # it stays where it is, and the sheet goes round it
            box = main.drawn[scales[0][0]][0].extents
            x0, y0 = box[0] - took[0][0] * f, box[1] - took[0][1] * f
        host.laid_out = laid_out([(v.name, box) for v, box in zip(self.views, took)])
        steps, moved = [], []
        for k, (view, scale, spot) in enumerate(zip(self.views, scales, took)):
            tried, room = view.drawn[scale[0]]
            d = self._draw(view, scale, room=room, doc=host.doc, at=k + 1)
            steps += [s for s in d.step_summaries() if s["step"] not in {int(v.number) for v in self.views}] if not view.number else []
            box, nested = d.extents, d.step_summaries() if view.number else []
            middle = tuple(spot[n] - view.box(scale[0])[n] for n in (0, 1))
            d.put(f / d.paper_unit, (x0 + spot[0] * f - box[0] * f / d.paper_unit, y0 + spot[1] * f - box[1] * f / d.paper_unit))
            if view.number:
                made = [e for es in d.made.values() for e in es]
                host.made[view.number], host.ops[view.number] = made, {"op": "view"}
                steps.append({"step": int(view.number), "op": "view", "title": view.name, "scale": scale[1], "entities": len(made),
                              "extents": [round(v, 4) for v in box], "steps": nested,
                              "at": [round(v, 1) for v in middle]})
                if view.at and max(abs(a - b) for a, b in zip(view.at, middle)) > 3:
                    moved.append(f"\"{view.name}\" to {[round(v) for v in middle]}")
                host.warnings += [f"{view.label}: {_its(w)}" for w in d.warnings]
            else:
                host.made.update(d.made)
                host.ops.update(d.ops)
                host.laid_out = d._as_laid_out() or host.laid_out
                host.warnings += d.warnings
        host.corner = (x0, y0)
        host.finish_sheet(f)
        host.warnings += self._remarks(took, scales, fits, area, sheet)
        steps += host.step_summaries({int(i) for i, _ in self.on_it})
        room = (area[2] - area[0] - 2 * GAP_MM, area[3] - area[1] - 2 * GAP_MM)
        fill = max(max(b[k + 2] for b in took) - min(b[k] for b in took) for k in (0, 1) if room[k]) / max(room)
        return DrawingResult(doc=host.doc, name=self.name, units=self.units, warnings=host.warnings, steps=sorted(steps, key=lambda s: s["step"]),
                             extents=host.extents, scale=host.scale_label, ratio=host.ratio, fits=fits, fill=fill,
                             sheet=host.sheet_label, paper=_sheet_size(sheet), sheet_box=host.sheet_box,
                             entity_count=len(host.doc.modelspace()), projection=host.projection, moved=moved)

    def _remarks(self, took: list, scales: list, fits: bool, area, sheet: dict) -> list[str]:
        from .drafting import _overlap
        from .draw import _sheet_name

        out = []
        if not fits:
            given = "at the scales given" if any(v.scale for v in self.views) else "at any standard scale"
            out.append(f"The views don't fit a {_sheet_name(sheet)} sheet {given}: use a larger \"size\", smaller scales, or put some of them on "
                       "another sheet.")
        for k, (view, a) in enumerate(zip(self.views, took)):
            for other, b in zip(self.views[k + 1:], took[k + 1:]):
                if fits and (view.at or other.at) and _overlap(a, b):
                    out.append(f"\"{view.name}\" and \"{other.name}\" overlap on the sheet: give them another \"at\", or leave it out.")
        w, h = self.host.layout.paper
        for view, (x0, y0, x1, y1) in zip(self.views, took):
            if not self._fixed(view):
                continue
            hit = [name for name, box in self.host.occupied(self.host.layout) if _overlap((x0, y0, x1, y1), box)]
            if min(x0, y0) < MARGIN_MM - 1e-6 or x1 > w - MARGIN_MM + 1e-6 or y1 > h - MARGIN_MM + 1e-6:
                hit.append("the edge of the sheet")
            if hit:
                out.append(f"\"{view.name}\", with its dimensions and its title, takes up x {x0:.0f} to {x1:.0f} and y {y0:.0f} to {y1:.0f} mm "
                           f"of the {w:g} x {h:g} sheet and runs over {' and '.join(hit)}: give it another \"at\", or leave it out.")
        free = (area[2] - area[0]) * (area[3] - area[1])
        used = sum((b[2] - b[0]) * (b[3] - b[1]) for b in took) / free
        given = [k for k, v in enumerate(self.views) if v.scale]
        if fits and used < 0.3 and given and not any(v.at for v in self.views):
            larger = self._larger(scales, given, area)
            if larger:
                out.append(f"The views take up {round(used * 100)} % of the room on the sheet: "
                           + ", ".join(f"\"{self.views[k].name or 'the main view'}\" fits at {name}" for k, name in larger) + " as well.")
        return out

    def _larger(self, scales: list, given: list[int], area) -> list[tuple[int, str]]:
        """Which views could be drawn at the next larger scale, all at once."""
        out, sizes = [], [v.size(r) for v, (r, _) in zip(self.views, scales)]
        for k in given:
            up = next((s for s in reversed(self._scales()) if s[0] < scales[k][0] * (1 - 1e-9)), None)
            if up is None:
                continue
            view = self.views[k]
            size = tuple(view.shape[n] / up[0] + view.beside[n] for n in (0, 1))
            trial = [*sizes[:k], size, *sizes[k + 1:]]
            if packed(trial, (area[2] - area[0] - 2 * GAP_MM, area[3] - area[1] - 2 * GAP_MM)):
                sizes = trial
                out.append((k, up[1]))
        return out


# ── details cut out of another view ───────────────────────────────────────────

# What is drawn for the shapes themselves and not about them.
_WRITTEN = ("text", "dimension", "leader", "section_line", "elevation_mark", "detail_mark", "level_mark", "grid_line", "view_title",
            "surface_finish", "datum", "geometric_tolerance", "weld", "centre_hole")
_LOOK = ("layer", "color", "true_color", "linetype", "lineweight", "ltscale")


def _detail(s: dict) -> dict:
    """The circle that a detail enlarges."""
    from .draw import _positive, _xy

    of = s["detail_of"]
    if not isinstance(of, dict) or set(of) - {"center", "diameter", "view"}:
        raise RecipeError("\"detail_of\" is {\"center\": [x, y], \"diameter\": d}, a circle of the main view to enlarge, or of the one named in \"view\"")
    if "scale" not in s:
        raise RecipeError("a detail needs a \"scale\" of its own, larger than that of the view it is cut out of: \"5:1\"")
    return {**of, "center": _xy(of, "center"), "diameter": _positive(of, "diameter")}


def cut_out(source, d, detail: dict) -> None:
    """Copy into a drawing what another has inside a circle, in the same place and cut off at the
    circle, with a thin ring round it."""
    from .drafting import _outline

    c, r = detail["center"], detail["diameter"] / 2
    source.join_walls()
    ring = [(c[0] + r * math.cos(k * math.pi / 60), c[1] + r * math.sin(k * math.pi / 60)) for k in range(120)]
    patterns = {id(hatch): rest for hatch, *rest in source.hatches}
    made: list = []
    for i, op in source.ops.items():
        for e in source.made.get(i, []) if op["op"] not in _WRITTEN else ():
            look = {k: e.dxf.get(k) for k in _LOOK if e.dxf.hasattr(k)}
            d._layer(look.get("layer", "0"))
            if e.dxftype() == "HATCH":
                loops = [loop for loop in (_shared(loop, ring) for loop in _outline(e)) if len(loop) > 2]
                if loops:
                    hatch = d.msp.add_hatch(color=e.dxf.color, dxfattribs=look)
                    for loop in loops:
                        hatch.paths.add_polyline_path(loop, is_closed=True)
                    if id(e) in patterns:
                        pattern, scale, angle = patterns[id(e)]
                        hatch.set_pattern_fill(pattern, color=e.dxf.color, scale=1.0, angle=angle)
                        d.hatches.append((hatch, pattern, scale, angle))
                    made.append(hatch)
                continue
            for kind, *v in (part for one in _simple(e) for part in _inside_circle(one, c, r)):
                if kind == "line":
                    made.append(d.msp.add_line(*v, dxfattribs=look))
                elif kind == "circle":
                    made.append(d.msp.add_circle(*v, dxfattribs=look))
                else:
                    made.append(d.msp.add_arc(*v, dxfattribs=look))
    if not made:
        raise RecipeError(f"there is nothing inside the circle of \"detail_of\", {detail['diameter']:g} across, at [{c[0]:g}, {c[1]:g}]")
    d.made[.5], d.ops[.5] = made, {"op": "detail"}
    d.made[.6], d.ops[.6] = [d.msp.add_circle(c, r, dxfattribs={"layer": d._layer("THIN"), "lineweight": 18})], {"op": "detail_ring"}


def _simple(e) -> list:
    """What an entity is made of, as ("line", from, to), ("arc", centre, radius, start, end) and ("circle", centre, radius)."""
    from ezdxf.path import make_path

    kind = e.dxftype()
    if kind == "LINE":
        return [("line", tuple(e.dxf.start)[:2], tuple(e.dxf.end)[:2])]
    if kind == "CIRCLE":
        return [("circle", tuple(e.dxf.center)[:2], e.dxf.radius)]
    if kind == "ARC":
        return [("arc", tuple(e.dxf.center)[:2], e.dxf.radius, e.dxf.start_angle, e.dxf.end_angle)]
    if kind == "LWPOLYLINE":
        return [one for part in e.virtual_entities() for one in _simple(part)]
    if kind not in ("ELLIPSE", "SPLINE"):
        return []
    path = make_path(e)
    points = [(p.x, p.y) for p in path.flattening(max(math.dist(tuple(path.start)[:2], tuple(v)[:2]) for v in path.control_vertices()) / 2000 + 1e-9)]
    return [("line", p, q) for p, q in zip(points, points[1:])]


def _inside_circle(part: tuple, c, r: float) -> list[tuple]:
    """What lies in a circle of a line, an arc or another circle."""
    if part[0] == "line":
        _, p, q = part
        dx, dy, fx, fy = q[0] - p[0], q[1] - p[1], p[0] - c[0], p[1] - c[1]
        a, b, k = dx * dx + dy * dy, fx * dx + fy * dy, fx * fx + fy * fy - r * r
        if a < 1e-18 or b * b - a * k <= 0:
            return []
        root = math.sqrt(b * b - a * k)
        t0, t1 = max((-b - root) / a, 0.0), min((-b + root) / a, 1.0)
        return [("line", (p[0] + dx * t0, p[1] + dy * t0), (p[0] + dx * t1, p[1] + dy * t1))] if t1 - t0 > 1e-9 else []
    _, m, radius = part[:3]
    start, sweep = (0.0, 360.0) if part[0] == "circle" else (part[3], (part[4] - part[3]) % 360 or 360.0)
    off = math.dist(m, c)
    if off + radius <= r:
        return [part]
    if off >= r + radius or radius >= off + r:
        return []
    middle = math.degrees(math.atan2(c[1] - m[1], c[0] - m[0]))
    half = math.degrees(math.acos(max(-1.0, min(1.0, (off * off + radius * radius - r * r) / (2 * off * radius)))))
    low = (middle - half - start) % 360                 # where the part inside begins, from the start of the arc
    out = []
    for a, b in ((low, low + 2 * half), (low - 360, low - 360 + 2 * half)):
        a, b = max(a, 0.0), min(b, sweep)
        if b - a > 1e-6:
            out.append(("arc", m, radius, start + a, start + b))
    return out


def _shared(loop: list, ring: list) -> list:
    """The part of a closed shape inside a round one, its points going round counter-clockwise."""
    points = loop[:-1] if len(loop) > 1 and loop[0] == loop[-1] else loop
    for a, b in zip(ring, ring[1:] + ring[:1]):
        def side(p) -> float:
            return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])

        kept = []
        for p, q in zip(points, points[1:] + points[:1]):
            here, there = side(p), side(q)
            if here >= 0:
                kept.append(p)
            if (here >= 0) != (there >= 0):
                t = here / (here - there)
                kept.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
        points = kept
    return points


# ── places on the paper ───────────────────────────────────────────────────────

def _its(message: str) -> str:
    """What is said about a step, as about a step of a view."""
    return message.replace("Step ", "its step ")


def _moved(box: Box, by: tuple[float, float]) -> Box:
    return box[0] + by[0], box[1] + by[1], box[2] + by[0], box[3] + by[1]


def _near(a: Box, b: Box, gap: float = GAP_MM - 1e-6) -> bool:
    return a[0] < b[2] + gap and b[0] < a[2] + gap and a[1] < b[3] + gap and b[1] < a[3] + gap


def fitted(groups: list[dict[int, Box]], area: Box, shut: list[Box]) -> dict[int, Box] | None:
    """Where views go on a sheet with other things on it, those that line up together: each as far
    up, and then as far to the left, as there is room, and then all of them toward the middle. None
    if they don't fit."""
    def size(group) -> float:
        return sum((b[2] - b[0]) * (b[3] - b[1]) for b in group.values())

    for order in (groups, sorted(groups, key=size, reverse=True)):
        placed: dict[int, Box] = {}
        for group in order:
            best = None
            walls = [*((b, 0.0) for b in shut), *((b, GAP_MM) for b in placed.values())]
            lo = [area[k] + GAP_MM / 2 - min(b[k] for b in group.values()) for k in (0, 1)]
            hi = [area[k + 2] - GAP_MM / 2 - max(b[k + 2] for b in group.values()) for k in (0, 1)]
            spots = [{lo[k], hi[k], *(w[k + 2] + g + GAP_MM / 2 - b[k] for w, g in walls for b in group.values()),
                      *(w[k] - g - GAP_MM / 2 - b[k + 2] for w, g in walls for b in group.values())} for k in (0, 1)]
            for y in sorted((v for v in spots[1] if lo[1] - 1e-6 <= v <= hi[1] + 1e-6), reverse=True):
                for x in sorted(v for v in spots[0] if lo[0] - 1e-6 <= v <= hi[0] + 1e-6):
                    here = [_moved(b, (x, y)) for b in group.values()]
                    if not any(_near(b, w, g + GAP_MM / 2 - 1e-6) for b in here for w, g in walls):
                        best = x, y
                        break
                if best:
                    break
            if best is None:
                break
            placed.update({k: _moved(b, best) for k, b in group.items()})
        else:
            off = clear_of(list(placed.values()), area, shut, GAP_MM / 2) or (0.0, 0.0)
            return {k: _moved(b, off) for k, b in placed.items()}
    return None


def packed(sizes: list[tuple[float, float]], room: tuple[float, float], anyway: bool = False) -> list[tuple[float, float]] | None:
    """Where boxes go in a room, from its lower left corner: side by side in rows from the top, in
    the order given, a low one below another where there is height to spare beside a tall one, and
    the air shared out between them. Failing that, the tallest first. None if they don't fit, or if
    they are to be placed ``anyway``, running over the edge."""
    if not sizes:
        return []
    tallest = sorted(range(len(sizes)), key=lambda k: -sizes[k][1])
    for order in (range(len(sizes)), tallest):
        for deep in (False, True):
            rows = _rows([(k, *sizes[k]) for k in order], room, deep)
            height = sum(max(_height(column) for column in row) for row in rows) + GAP_MM * (len(rows) - 1)
            width = max(sum(_width(column) for column in row) + GAP_MM * (len(row) - 1) for row in rows)
            if width <= room[0] + 1e-6 and height <= room[1] + 1e-6:
                return _set_out(rows, room, len(sizes))
    return _set_out(_rows([(k, *size) for k, size in enumerate(sizes)], room, False), room, len(sizes)) if anyway else None


def _rows(boxes: list, room: tuple[float, float], deep: bool) -> list[list[list]]:
    """Rows of columns of boxes."""
    rows: list[list[list]] = []
    for box in boxes:
        row = rows[-1] if rows else None
        if row is not None:
            high = max(_height(column) for column in row)
            if deep and len(rows) == 1:                          # a first row as high as the room
                high = max(high, room[1])
            under = row[-1]
            if _height(under) + GAP_MM + box[2] <= high and max(_width(under), box[1]) - _width(under) + sum(
                    _width(column) for column in row) + GAP_MM * (len(row) - 1) <= room[0]:
                under.append(box)
                continue
            if sum(_width(column) for column in row) + GAP_MM * len(row) + box[1] <= room[0]:
                row.append([box])
                continue
        rows.append([[box]])
    return rows


def _width(column: list) -> float:
    return max(w for _, w, _ in column)


def _height(column: list) -> float:
    return sum(h for *_, h in column) + GAP_MM * (len(column) - 1)


def _set_out(rows: list, room: tuple[float, float], n: int) -> list[tuple[float, float]]:
    """The boxes of rows with the spare room shared out, the last of each column on one line."""
    out = [(0.0, 0.0)] * n
    heights = [max(_height(column) for column in row) for row in rows]
    above, between = _air(room[1] - sum(heights), len(rows))
    top = room[1] - above
    for row, high in zip(rows, heights):
        wide = [_width(column) for column in row]
        x, beside = _air(room[0] - sum(wide), len(row))
        for column, w in zip(row, wide):
            apart = GAP_MM if len(column) == 1 else GAP_MM + (high - _height(column)) / (len(column) - 1)
            y = top - high
            for k, bw, bh in reversed(column):
                out[k] = (x + (w - bw) / 2, y)
                y += bh + apart
            x += w + beside
        top -= high + between
    return out


def _air(spare: float, n: int) -> tuple[float, float]:
    """Spare room shared out before, between and after some boxes, or only between them if there is little."""
    even = spare / (n + 1)
    return (even, even) if even >= GAP_MM else (max(even, 0.0), 0.0) if n == 1 else (0.0, max(spare / (n - 1), GAP_MM))
