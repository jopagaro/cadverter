"""Several views on one sheet, each with its own scale and title.

A "view" step holds steps of its own, in coordinates of its own, so nobody has to work out where
on the sheet a detail goes or how much larger it is drawn: every view is drawn by itself at its
scale, with its dimensions and its title, and then set beside the others where there is room. The
steps outside of any view are one view more, the main one, which keeps its coordinates and its
true size in the file; the others are enlarged or reduced next to it, and their dimensions say so
(DIMLFAC), so that a CAD program measures them right too.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .build import RecipeError, _label

GAP_MM = 8.0               # between two views, with all that belongs to them
ON_SHEET = ("sheet", "notes", "table", "north_arrow", "scale_bar")         # steps that belong to the sheet


@dataclass
class _View:
    """One view: its steps, its scale if it names one, and itself drawn at the scales tried."""
    number: float                                # the step that holds it; 0 for the main one
    label: str
    name: str
    steps: list[tuple[float, Any]]
    scale: tuple[float, str] | None              # 5, "1:5"
    at: tuple[float, float] | None = None        # its middle on the paper
    shape: tuple[float, float] = (0.0, 0.0)      # millimetres, without annotation
    beside: tuple[float, float] = (25.0, 35.0)   # what the annotation adds on paper, guessed until it is drawn
    drawn: dict[float, tuple[Any, tuple]] = field(default_factory=dict)        # ratio → it, and the room opened up in it

    def size(self, ratio: float) -> tuple[float, float]:
        """The paper it takes at a scale: as drawn, or as far as can be told."""
        if ratio in self.drawn:
            box, f = self.drawn[ratio][0].extents, self.drawn[ratio][0].paper_unit
            return (box[2] - box[0]) / f, (box[3] - box[1]) / f
        return self.shape[0] / ratio + self.beside[0], self.shape[1] / ratio + self.beside[1]


class ViewSheet:
    """A sheet of views while it is being drawn."""

    def __init__(self, recipe: dict, numbered: list, name: str, units: str, building: bool):
        from .draw import _UNITS, _sheet_size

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
            if not main and isinstance(s, dict) and s.get("op") in ON_SHEET and "at" in s:
                raise RecipeError(f"{_label(int(i), s)}: leave \"at\" out: on a sheet of views it finds its own place", step=int(i))
        self.on_paper = 3.0 if max(_sheet_size(sheet)) <= 432 else 3.5
        self.views = [self._read(i, s) for i, s in numbered if isinstance(s, dict) and s.get("op") == "view"]
        if main:
            given = self._scale_of(sheet) if "scale" in sheet else None
            self.views.insert(0, _View(0, "", name, main, given))
        for view in self.views:
            d = self._draw(view, None, finish=False)
            self.building |= d.architectural
            view.shape = tuple((box[k + 2] - box[k]) * self.mm for k in (0, 1)) if (box := d.measured()) else (0.0, 0.0)

    def _read(self, i: float, s: dict) -> _View:
        from .draw import _FIELDS, MAX_STEPS, _COMMON, _text, _xy

        label = _label(int(i), s)
        try:
            bad = set(s) - _FIELDS["view"] - _COMMON
            if bad:
                raise RecipeError(f"unknown field(s) {', '.join(sorted(bad))}; view takes {', '.join(sorted(_FIELDS['view']))}")
            title, steps = _text(s, "title").replace("\n", " "), s.get("steps")
            if not isinstance(steps, list) or not steps:
                raise RecipeError("a view needs \"steps\" of its own, in its own coordinates")
            if len(steps) > MAX_STEPS:
                raise RecipeError(f"a view can have at most {MAX_STEPS} steps")
            for n, step in steps:
                if isinstance(step, dict) and step.get("op") in (*ON_SHEET, "cover", "view"):
                    raise RecipeError(f"its step {int(n)}: \"{step['op']}\" goes on the sheet, not in a view")
            named = {"op": "view_title", "text": title, **({"number": s["number"]} if "number" in s else {})}
            titled = any(isinstance(step, dict) and step.get("op") == "view_title" for _, step in steps)
            return _View(i, f"{label} \"{title}\"", title, [*steps, *([] if titled else [(len(steps) + 1, named)])],
                         self._scale_of(s) if "scale" in s else None, _xy(s, "at") if "at" in s else None)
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
                         by_itself=(scale, self.on_paper, at), doc=doc, finish=finish)
        except RecipeError as exc:
            if not view.number:
                raise
            raise RecipeError(f"{view.label}: {_its(str(exc))}", step=int(view.number)) from None

    def _try(self, view: _View, scale: tuple[float, str]) -> None:
        """Draw a view to see how much paper it takes, its parts moved apart until they are clear of each other."""
        if scale[0] in view.drawn:
            return
        room = ([], [])
        for _ in range(8):
            d = self._draw(view, scale, room=room)
            more = d.more_room(room, d.paper_unit)
            if not more:
                break
            room = more
        view.drawn[scale[0]] = (d, room)
        view.beside = tuple(max(view.size(scale[0])[k] - view.shape[k] / scale[0], 0.0) for k in (0, 1))

    # ── scales and places ─────────────────────────────────────────────────────

    def _scales(self) -> list[tuple[float, str]]:
        from .draw import _SCALES
        from .drafting import IMPERIAL_SCALES

        feet = self.units == "ft" or (self.units == "in" and self.building)
        return [(r / p, name) for p, r, name in (IMPERIAL_SCALES if feet else [(p, r, f"{p}:{r}") for p, r in _SCALES])]

    def _places(self, shared: tuple[float, str] | None, areas: list) -> tuple[Any, list] | None:
        """The part of the sheet the views fit, and where each stands in it."""
        free = [v for v in self.views if v.at is None]
        sizes = [v.size((v.scale or shared)[0]) for v in free]
        for area in areas:
            room = (area[2] - area[0] - 2 * GAP_MM, area[3] - area[1] - 2 * GAP_MM)
            placed = packed(sizes, room)
            if placed is not None:
                return area, placed
        return None

    def arrange(self, areas: list) -> tuple[Any, list, tuple[float, str] | None, bool]:
        """Draw the views, those without a scale at the largest at which all fit: the area used, the
        lower left corners in it, that scale, and whether everything fits."""
        open_ones = [v for v in self.views if v.scale is None]
        for view in self.views:
            if view.scale is not None:
                self._try(view, view.scale)
        scales = self._scales() if open_ones else [None]
        last = None
        for shared in scales:
            if shared is not None and self._places(shared, areas) is None:
                continue                         # it wouldn't fit even if its annotation took no more than it does elsewhere
            for view in open_ones:
                self._try(view, shared)
            last = shared
            found = self._places(shared, areas)
            if found:
                return *found, shared, True
        if open_ones and last is None:
            last = next((s for s in scales if all(v.shape[k] / s[0] < areas[0][k + 2] - areas[0][k] for v in open_ones for k in (0, 1))), scales[-1])
            for view in open_ones:
                self._try(view, last)
        sizes = [v.size((v.scale or last)[0]) for v in self.views if v.at is None]
        area = areas[0]
        return area, packed(sizes, (area[2] - area[0] - 2 * GAP_MM, area[3] - area[1] - 2 * GAP_MM), True), last, False

    # ── the sheet ─────────────────────────────────────────────────────────────

    def build(self) -> Any:
        from .draw import DrawingResult, _draw, _sheet_name, _sheet_size

        host = _draw({**self.recipe, "steps": self.on_it}, self.name, self.units, None, 0, self.building, finish=False)
        host.architectural, host.on_paper = self.building, self.on_paper
        number, sheet = host.sheet
        host.sheet_label = _sheet_name(sheet)
        for attempt in range(2):
            host.layout = host.plan_sheet(sheet, self.on_paper)
            areas = [a for a in (host.layout.area, host.layout.below) if a]
            area, corners, shared, fits = self.arrange(areas)
            scales = [v.scale or shared for v in self.views]
            main = next((v for v in self.views if not v.number), None)
            f = scales[0][0] / self.mm                          # drawing units per paper millimetre
            host.ratio = scales[0][0]
            host.scale_label = scales[0][1] if main or len({r for r, _ in scales}) == 1 else "AS SHOWN"
            if host.scale_label != "AS SHOWN" or not any(s["op"] == "scale_bar" for _, s in self.on_it):
                break
            host.warnings.append("There is no scale bar, as the views have different scales.")
            host.late = [job for job in host.late if job[1] != "scale_bar"]
        host.paper_unit, host.text_height, host.layout.area, host.fits = f, self.on_paper * f, area, fits

        corners, spots = iter(corners), []
        for view, (ratio, _) in zip(self.views, scales):
            w, h = view.size(ratio)
            spots.append((view.at[0] - w / 2, view.at[1] - h / 2) if view.at else tuple(
                a + GAP_MM + c for a, c in zip(area, next(corners))))
        x0, y0 = 0.0, 0.0
        if main:                                                # it stays where it is, and the sheet goes round it
            box = main.drawn[scales[0][0]][0].extents
            x0, y0 = box[0] - spots[0][0] * f, box[1] - spots[0][1] * f
        steps, took = [], []
        for k, (view, scale, spot) in enumerate(zip(self.views, scales, spots)):
            tried, room = view.drawn[scale[0]]
            d = self._draw(view, scale, room=room, doc=host.doc, at=k + 1)
            steps += d.step_summaries() if not view.number else []
            box, nested = d.extents, d.step_summaries() if view.number else []
            d.put(f / d.paper_unit, (x0 + spot[0] * f - box[0] * f / d.paper_unit, y0 + spot[1] * f - box[1] * f / d.paper_unit))
            w, h = view.size(scale[0])
            took.append((*spot, spot[0] + w, spot[1] + h))
            if view.number:
                made = [e for es in d.made.values() for e in es]
                host.made[view.number], host.ops[view.number] = made, {"op": "view"}
                steps.append({"step": int(view.number), "op": "view", "title": view.name, "scale": scale[1], "entities": len(made),
                              "extents": [round(v, 4) for v in box], "steps": nested})
                host.warnings += [f"{view.label}: {_its(w)}" for w in d.warnings]
            else:
                host.made.update(d.made)
                host.ops.update(d.ops)
                host.laid_out = d._as_laid_out()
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
                             entity_count=len(host.doc.modelspace()), projection=host.projection)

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


def _its(message: str) -> str:
    """What is said about a step, as about a step of a view."""
    return message.replace("Step ", "its step ")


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
