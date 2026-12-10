"""Sets of drawings: many numbered sheets made from one recipe.

    recipe = {"name": "Lakeside cabin", "units": "mm", "size": "A3",
              "project": {"project": "Lakeside cabin", "address": "12 Shore Road", "revision": "A"},
              "building": {…},                                        # described once, for every view
              "sheets": [{"view": "cover", "notes": ["DO NOT SCALE"]},
                         {"view": "floor_plan", "level": "Ground"},
                         {"title": "EAVES DETAIL", "steps": [ …make_drawing steps… ]}]}
    result = build_set(recipe)
    for name, data in set_files(result): …

A sheet is drawn from steps of its own (the vocabulary of draw.py), or is a view of the set's
building, whose steps building.py works out. What goes for the whole set is done here: numbering
the sheets, one title block for all of them, the same scale for drawings of one kind, a cover
with the list of sheets, and checking that a sheet that another refers to is there. A sheet that
can't be drawn is left out and reported; it doesn't take the others with it.

Requires ezdxf, like draw.py.
"""

from __future__ import annotations

import re
import traceback
from dataclasses import dataclass, field
from typing import Any

from .build import RecipeError

MAX_SHEETS = 60
MAX_VIEW_STEPS = 1500      # steps a sheet worked out from a building may take

# What a title block says: the same on every sheet unless one says otherwise.
_SHARED = {"project", "company", "address", "drawn_by", "checked_by", "date", "revision", "material", "finish", "tolerances",
           "projection", "surface_finish"}
_PAPER = {"size", "orientation", "scale", "title_block"}
_PLAIN = {"number", "title", "view", "steps", "layers", "text_height", "note", "id", "params", "notes"}
_COVER = {"picture", "lines"}

# How the sheets of a building are numbered, by what is on them; the first that fits counts.
# The kind says which belong together: those are drawn at one scale.
_SERIES: list[tuple[str, str, int, str]] = [
    (r"COVER|INDEX|TITLE (SHEET|PAGE)", "A", 1, ""),
    (r"\bSITE|LOCATION|BLOCK PLAN|LANDSCAP|PLOT PLAN", "A", 100, ""),
    (r"SCHEDULE|FINISHES|PARTS LIST", "A", 601, ""),
    (r"DETAIL", "A", 501, ""),
    (r"INTERIOR|ENLARGED", "A", 401, ""),
    (r"FOUNDATION|FOOTING|FRAMING|STRUCTUR|RAFTER|JOIST", "S", 101, "plan"),
    (r"ELECTRIC|LIGHTING|POWER|SOCKET", "E", 101, "plan"),
    (r"PLUMB|DRAIN|WATER", "P", 101, "plan"),
    (r"HEATING|VENTILATION|MECHANICAL|HVAC", "M", 101, "plan"),
    (r"SECTION", "A", 301, ""),
    (r"ELEVATION", "A", 201, "elevation"),
    (r"PLAN|LEVEL|FLOOR|STOREY|STORY|LAYOUT", "A", 101, "plan"),
    (r"", "A", 901, ""),
]
# Steps left off a cover's picture: it is there to be looked at.
_NOT_IN_PICTURES = {"dimension", "leader", "text", "section_line", "detail_mark", "elevation_mark", "level_mark", "grid_line",
                    "view_title", "notes", "table", "north_arrow", "scale_bar", "center_mark", "sheet"}


@dataclass
class SheetResult:
    number: str
    title: str
    drawing: Any                               # draw.DrawingResult
    size: str                                  # "A3"
    scale: str                                 # "1:50"; empty on a cover or a sheet of tables


@dataclass
class SetResult:
    name: str
    units: str
    sheets: list[SheetResult]
    warnings: list[str] = field(default_factory=list)          # each names its sheet: "A-201: …"
    failed: list[dict] = field(default_factory=list)           # {"number", "title", "error", "step"} of sheets left out


@dataclass
class _Sheet:
    """A sheet of the recipe on its way to a drawing."""
    raw: dict
    place: int                                 # which page of the set it is, from 1
    number: str
    series: tuple[str, int, str]               # letter, first number, kind
    title: str = ""
    steps: list = field(default_factory=list)  # all it was drawn from
    drawing: Any = None
    error: RecipeError | None = None
    notes: list[str] = field(default_factory=list)             # warnings from working out its view

    @property
    def view(self) -> str:
        return str(self.raw.get("view") or "").strip().lower()


def build_set(recipe: dict) -> SetResult:
    """Draw every sheet of a recipe. Raises RecipeError when nothing can be drawn at all. Sheets
    without a "number" are given one, in the recipe too, so that a later change can name them."""
    if not isinstance(recipe, dict):
        raise RecipeError("The recipe must be a JSON object with a \"sheets\" list")
    unknown = set(recipe) - {"name", "units", "size", "orientation", "project", "params", "building", "sheets", "note", "description"}
    if unknown:
        raise RecipeError(f"unknown recipe field(s) {', '.join(sorted(unknown))}; a set has name, units, size, orientation, "
                          "project, params, building and sheets")
    raw = recipe.get("sheets")
    if not isinstance(raw, list) or not raw or not all(isinstance(s, dict) for s in raw):
        raise RecipeError("A set needs \"sheets\": a list of sheets, each with \"steps\" or a \"view\"")
    if len(raw) > MAX_SHEETS:
        raise RecipeError(f"A set can have at most {MAX_SHEETS} sheets")
    return _Set(recipe, raw).build()


class _Set:
    def __init__(self, recipe: dict, raw: list[dict]):
        from .draw import _UNITS, _named

        self.recipe = recipe
        self.names = _named(recipe)             # sizes that every sheet can use
        self.units = str(recipe.get("units", "mm")).strip().lower()
        if self.units not in _UNITS:
            raise RecipeError(f"\"units\" must be one of {', '.join(_UNITS)}")
        self.name = str(recipe.get("name") or "Drawings").strip()[:80] or "Drawings"
        self.project = self._project(recipe.get("project"))
        self.warnings: list[str] = []
        self.building = None
        self.views: Any = None                  # the building module, when the set has a building
        if recipe.get("building") is not None:
            self._read_building(recipe["building"])
        # Sets of plans are numbered and laid out as architects do it, whoever wrote the steps.
        self.architectural = self.building is not None or any(
            isinstance(step, dict) and step.get("op") == "wall" for s in raw if isinstance(s.get("steps"), list) for step in s["steps"])
        self.size = recipe.get("size") or self._usual_size()
        self.sheets = self._numbered(raw)

    def _project(self, raw) -> dict:
        if raw is None:
            raw = {}
        if isinstance(raw, str):
            raw = {"project": raw}
        if not isinstance(raw, dict):
            raise RecipeError("\"project\" must be an object: project, address, company, drawn_by, checked_by, date, revision")
        raw = {("project" if k == "name" else k): v for k, v in raw.items() if v not in (None, "")}
        bad = set(raw) - _SHARED
        if bad:
            raise RecipeError(f"unknown field(s) {', '.join(sorted(bad))} in \"project\"; it takes {', '.join(sorted(_SHARED))}")
        for key, value in raw.items():
            if not isinstance(value, (str, int, float)):
                raise RecipeError(f"\"{key}\" in \"project\" must be text")
        return {"project": self.name, **raw}

    def _usual_size(self) -> str:
        if self.units in ("ft", "in"):
            return "ARCH D" if self.architectural else "ANSI B"
        return "A3"

    def _read_building(self, raw) -> None:
        from . import building as views

        self.views = views
        if self.names and isinstance(raw, dict) and isinstance(raw.get("params", {}), dict):
            raw = {**raw, "params": {**self.names, **raw.get("params", {})}}
        try:
            self.building = views.read_building(raw, self.units)
        except RecipeError as exc:
            raise RecipeError(f"The building: {exc}", step=exc.step) from None
        self.warnings += [f"Building: {w}" for w in getattr(self.building, "warnings", [])]

    # ── numbers ───────────────────────────────────────────────────────────────

    def _numbered(self, raw: list[dict]) -> list[_Sheet]:
        """The sheets with a number each: their own, or the next one free in the series for what
        is on them ("A-102" after "A-101"); 1, 2, 3 for anything but a building."""
        taken: dict[str, str] = {}
        sheets = []
        for k, s in enumerate(raw, start=1):
            number = _words(s.get("number"))
            what = _words(s.get("view")).replace("_", " ") or _words(s.get("title")) or _own_sheet(s).get("title", "")
            letter, first, kind = next((a, n, kind) for words, a, n, kind in _SERIES if re.search(words, str(what).upper()))
            sheet = _Sheet(s, k, number, (letter, first, kind), _words(s.get("title")))
            if number and number.upper() in taken:
                self.warnings.append(f"{number}: two sheets have this number; the one called "
                                     f"{sheet.title or sheet.view or 'sheet ' + str(k)!r} got the next free one.")
                sheet.number = ""
            elif number:
                taken[number.upper()] = number
            sheets.append(sheet)
        for sheet in sheets:
            if not sheet.number:
                letter, n, _ = sheet.series if self.architectural else ("", sheet.place, "")
                form = f"{letter}-{{:03d}}" if letter else "{}"
                while form.format(n) in taken:
                    n += 1
                sheet.number = taken[form.format(n)] = form.format(n)
                sheet.raw["number"] = sheet.number
        return self._in_order(sheets)

    @staticmethod
    def _in_order(sheets: list[_Sheet]) -> list[_Sheet]:
        """By number within each series, so that a sheet added later lands among its own; the series
        ("A-", "S-") in the order the recipe brings them up."""
        def parts(number: str) -> tuple[str, list]:
            series = re.match(r"\D*", number.upper()).group()
            return series, [(0, int(v), "") if v.isdigit() else (1, 0, v) for v in re.findall(r"\d+|\D+", number.upper()[len(series):])]

        series = list(dict.fromkeys(parts(s.number)[0] for s in sheets))
        ordered = sorted(sheets, key=lambda s: (series.index(parts(s.number)[0]), parts(s.number)[1]))
        for k, sheet in enumerate(ordered, start=1):
            sheet.place = k
        return ordered

    # ── drawing them ──────────────────────────────────────────────────────────

    def build(self) -> SetResult:
        if self.building is not None and hasattr(self.views, "plan_sheets"):
            self.views.plan_sheets(self.building, [{**s.raw, "number": s.number} for s in self.sheets if s.view and s.view != "cover"])
        for sheet in self.sheets:
            if sheet.view != "cover":
                self._attempt(sheet, self._draw)
        self._same_scales()
        for sheet in self.sheets:              # last: it lists the others, with their scales
            if sheet.view == "cover":
                self._attempt(sheet, self._draw_cover)

        done = [s for s in self.sheets if s.drawing is not None]
        if not done:
            first = self.sheets[0]
            more = "" if len(self.sheets) == 1 else f" (nor could any of the other {len(self.sheets) - 1} sheets)"
            raise RecipeError(f"Sheet {first.number} couldn't be drawn: {first.error}{more}", step=first.error.step)
        failed = [{"number": s.number, "title": s.title, "error": str(s.error), "step": s.error.step}
                  for s in self.sheets if s.error is not None]
        self.warnings += [f"{f['number']}: NOT DRAWN, so it is missing from the set. {f['error']}" for f in failed]
        for s in done:
            if s.view:
                own = len(s.steps) - len(self._own_steps(s)) - 1           # the rest, but for the sheet, are the view's
                s.drawing.warnings[:] = [w for w in (_unstepped(w, own) for w in s.drawing.warnings) if w]
            self.warnings += [f"{s.number}: {w}" for w in [*s.notes, *s.drawing.warnings]]
        self._check_references()
        return SetResult(self.name, self.units,
                         [SheetResult(s.number, s.title, s.drawing, (s.drawing.sheet or "").split()[0].replace("_", " "),
                                      s.drawing.scale or "") for s in done], self.warnings, failed)

    @staticmethod
    def _attempt(sheet: _Sheet, draw, *args) -> None:
        sheet.error = None
        try:
            sheet.drawing = draw(sheet, *args)
        except RecipeError as exc:
            sheet.drawing, sheet.error = None, exc
        except Exception:                       # a mistake in here must not lose the other sheets either
            traceback.print_exc()
            sheet.drawing, sheet.error = None, RecipeError("this is a fault in the drawing engine, not in the recipe; the rest "
                                                           "of the set is drawn. Describe the sheet another way to get it")

    def _draw(self, sheet: _Sheet, scale: str | None = None) -> Any:
        """One sheet, at a scale if one is given, else at the one it asks for or that fits."""
        self._check_fields(sheet)
        steps = self._own_steps(sheet)
        if not sheet.view:
            if not steps:
                raise RecipeError("a sheet needs \"steps\" to draw, or a \"view\" of the set's \"building\"")
            return self._finish(sheet, steps, scale)

        asked = sheet.raw.get("scale") or _own_sheet(sheet.raw).get("scale")
        view, fixed = self._view(sheet, scale), scale
        if scale is None and not asked:
            scale = view.scale_hint
        first = drawing = self._finish(sheet, steps, scale, view)
        while not asked and scale is not None and fixed is None and drawing.ratio:
            # More room to spare than the building reckoned with: even enlarged as a whole it fits.
            larger = _next_scale(drawing.ratio, self.units, up=True, usual=sheet.view == "site_plan")
            if larger is None or drawing.fill * drawing.ratio > _ratio(larger):
                break
            first = drawing = self._finish(sheet, steps, larger, self._view(sheet, larger))
        # With its dimensions a drawing can take more room than the building reckoned with. What
        # doesn't fit three scales further down is not too large but too much, such as tables.
        for _ in range(3):
            if drawing.fits or asked or not drawing.ratio:
                return drawing
            scale = _next_scale(drawing.ratio, self.units)
            if scale is None:
                break
            drawing = self._finish(sheet, steps, scale, self._view(sheet, scale))
        if drawing.fits:
            return drawing
        first.warnings[:] = [w for w in first.warnings if "the drawing doesn't fit" not in w]
        first.warnings.append(f"there is more on this sheet than fits {self._paper(sheet)['size']}: give it a larger \"size\", or share "
                              "it out over two sheets")
        return first

    def _view(self, sheet: _Sheet, scale: str | None = None) -> Any:
        """What building.py makes of a sheet: its steps, title and scale."""
        if self.building is None:
            raise RecipeError("a \"view\" needs the set's \"building\"; without one, give the sheet \"steps\" (only \"view\": "
                              "\"cover\" goes without)")
        if sheet.view not in self.views.VIEWS:
            raise RecipeError(f"unknown view {sheet.raw.get('view')!r}; there are cover, {', '.join(self.views.VIEWS)}")
        asked = {k: v for k, v in sheet.raw.items() if k not in ("steps", "params")}
        asked.update(number=sheet.number, size=self._paper(sheet)["size"])
        if scale is not None:
            asked["scale"] = scale
        view = self.views.view_steps(self.building, asked)
        sheet.notes = list(getattr(view, "warnings", None) or [])
        return view

    def _finish(self, sheet: _Sheet, steps: list, scale: str | None, view: Any = None) -> Any:
        """Put steps on the sheet, with the set's title block, and draw them."""
        from .draw import _filled, _named, build_drawing

        before = list(view.steps) if view is not None else []
        names = _named(sheet.raw, self.names)
        sheet.title = (_filled(_words(sheet.raw.get("title")) or _words(_own_sheet(sheet.raw).get("title")), names)
                       or (view.title if view else "") or sheet.title or self.name)
        paper = self._paper(sheet)
        if scale is not None:
            paper["scale"] = scale
        sheet.steps = [*before, *steps, {"op": "sheet", **paper}]
        whole = {"name": sheet.title, "units": self.units, "params": names, "steps": sheet.steps,
                 **{k: sheet.raw[k] for k in ("layers", "text_height") if sheet.raw.get(k) is not None}}
        try:
            drawing = build_drawing(whole, MAX_VIEW_STEPS, self.architectural)
        except RecipeError as exc:
            raise _renumbered(exc, len(before), len(steps)) from None
        # A scale picked here, for the set's sake, can't be left out; what a view of the building shows is settled.
        settled = [words for words, so in (("at the \"scale\" given", scale is not None), ("there is room for another view", view is not None)) if so]
        drawing.warnings[:] = [w for w in drawing.warnings if not any(words in w for words in settled)]
        return drawing

    def _own_steps(self, sheet: _Sheet) -> list:
        """The steps the recipe gives a sheet, without a "sheet" step: that is put there for it. Its
        "notes" are a step too, unless the building or the cover sees to them."""
        from .draw import MAX_STEPS

        steps = [] if sheet.raw.get("steps") is None else sheet.raw["steps"]
        if not isinstance(steps, list):
            raise RecipeError("\"steps\" must be a list of make_drawing steps")
        if len(steps) > MAX_STEPS:
            raise RecipeError(f"a sheet can have at most {MAX_STEPS} steps of its own")
        steps = [s for s in steps if not (isinstance(s, dict) and s.get("op") == "sheet")]
        notes = sheet.raw.get("notes")
        if sheet.view or not steps or notes in (None, [], ""):
            return steps
        return [*steps, {"op": "notes", "items": notes if isinstance(notes, list) else [notes]}]

    def _check_fields(self, sheet: _Sheet) -> None:
        allowed = _PLAIN | _PAPER | _SHARED | (_COVER if sheet.view == "cover" else set())
        if sheet.view and sheet.view != "cover":
            return                              # the building knows what its views take
        bad = set(sheet.raw) - allowed
        if bad:
            raise RecipeError(f"unknown field(s) {', '.join(sorted(bad))}; a sheet takes {', '.join(sorted(allowed - {'note', 'id'}))}")

    def _paper(self, sheet: _Sheet) -> dict:
        """The sheet step: the set's title block, with what this sheet says differently."""
        from .draw import _FIELDS, _sheet_size

        own = {k: v for k, v in _own_sheet(sheet.raw).items() if k in _FIELDS["sheet"]}
        paper = {"size": self.size, **({"orientation": self.recipe["orientation"]} if self.recipe.get("orientation") else {}),
                 **self.project, **own,
                 **{k: sheet.raw[k] for k in _SHARED | _PAPER if sheet.raw.get(k) not in (None, "")},
                 "title": sheet.title, "number": sheet.number, "page": f"{sheet.place} of {len(self.sheets)}"}
        if "title_block" not in paper and self.architectural:
            w, h = _sheet_size({k: v for k, v in paper.items() if k in ("size", "orientation")})
            paper["title_block"] = "strip" if w > h and w >= 400 else "corner"
        return paper

    def _same_scales(self) -> None:
        """Draw the sheets of one kind (every floor plan, say) at one scale, the smallest any of
        them needs, so that one can be laid over another. Sheets of steps join in where they fit, but
        two framing plans on one sheet don't make every floor plan half the size."""
        if not self.architectural:
            return
        groups: dict[tuple, list[_Sheet]] = {}
        for s in self.sheets:
            if s.drawing is not None and s.drawing.ratio and s.series[2]:
                groups.setdefault((s.series[2], self._paper(s)["size"]), []).append(s)
        for group in groups.values():
            ratio = max(s.drawing.ratio for s in [v for v in group if v.view] or group)
            for s in group:
                if s.drawing.ratio > ratio:
                    continue
                fixed = s.raw.get("scale") or _own_sheet(s.raw).get("scale")
                if not fixed and abs(s.drawing.ratio - ratio) > 1e-9 * ratio:
                    self._attempt(s, self._draw, f"1:{ratio:g}")

    # ── the cover ─────────────────────────────────────────────────────────────

    def _draw_cover(self, sheet: _Sheet) -> Any:
        """The project's name, a picture of it, the list of sheets and the general notes."""
        self._check_fields(sheet)
        s, about = sheet.raw, {**self.project, **{k: sheet.raw[k] for k in _SHARED if sheet.raw.get(k)}}
        sheet.title = sheet.title or "COVER SHEET"
        lines = s.get("lines")
        if lines is None:
            lines = [", ".join(str(about.get("address", "")).split("\n")), str(about.get("company", "")),
                     "   ·   ".join(v for v in (f"REVISION {about['revision']}" if about.get("revision") else "",
                                                str(about.get("date", ""))) if v)]
            lines = [v for v in lines if v.strip()]
        steps = [{"op": "cover", "title": str(about["project"]).upper(), "lines": lines},
                 {"op": "table", "title": "DRAWING INDEX", "columns": ["SHEET", "TITLE", "SCALE"],
                  "rows": [[o.number, o.title or o.view.replace("_", " ").upper(), (o.drawing.scale if o.drawing else "") or "—"]
                           for o in self.sheets]}]
        if s.get("notes"):
            notes = s["notes"] if isinstance(s["notes"], list) else [s["notes"]]
            steps.append({"op": "notes", "title": "GENERAL NOTES", "items": notes})
        own = self._own_steps(sheet)
        return self._finish(sheet, [*steps, *own, *self._picture(sheet, own)], None)

    def _picture(self, sheet: _Sheet, own: list) -> list:
        """The steps of a cover's picture: a view it names or its own steps, without the annotation.
        Left out, a building shows its front; "picture": false is none at all."""
        wanted = sheet.raw.get("picture")
        if wanted is False or (wanted is None and (self.building is None or any(
                isinstance(s, dict) and s.get("op") not in _NOT_IN_PICTURES for s in own))):
            return []
        if wanted is None:
            try:
                return self._picture_steps(sheet, {"view": "elevation"})
            except RecipeError:                 # nobody asked for it
                return []
        if isinstance(wanted, str):
            wanted = {"view": wanted}
        if not isinstance(wanted, dict) or not ("view" in wanted or isinstance(wanted.get("steps"), list)):
            raise RecipeError("\"picture\" must be a view, such as {\"view\": \"elevation\", \"side\": \"south\"}, {\"steps\": […]} "
                              "or false")
        return self._picture_steps(sheet, wanted)

    def _picture_steps(self, sheet: _Sheet, wanted: dict) -> list:
        steps = wanted.get("steps")
        if "view" in wanted:
            steps = self._view(_Sheet(wanted, 0, sheet.number, ("", 0, ""))).steps
        plain = [s for s in steps if isinstance(s, dict) and s.get("op") not in _NOT_IN_PICTURES]
        return [{k: v for k, v in s.items() if k not in ("callout", "center_mark")} if s["op"] != "bolt_circle" else {**s, "callout": False}
                for s in plain]

    # ── sheets that refer to one another ──────────────────────────────────────

    def _check_references(self) -> None:
        """Warn about a mark or a note that points at a sheet that isn't in the set, or at a detail
        that isn't on the sheet it names."""
        numbers = {s.number.upper(): s for s in self.sheets}
        titled = {s.number.upper(): [f"{_words(step.get('number'))} {_words(step.get('text') or step.get('title'))}".upper()
                                     for step in _flat(s.steps) if step.get("op") in ("view_title", "view")] for s in self.sheets}
        for s in self.sheets:
            if s.drawing is None or s.view == "cover":
                continue
            missing: dict[str, None] = {}
            for step in _flat(s.steps):
                number = _words(step.get("sheet")).upper()
                if number and number not in numbers:
                    missing[number] = None
                elif number and step["op"] in ("detail_mark", "section_line") and numbers[number].drawing is not None:
                    label = _words(step.get("label")).upper()
                    if label and titled[number] and not any(label in re.findall(r"\w+", words) for words in titled[number]):
                        self.warnings.append(f"{s.number}: the {step['op'].replace('_', ' ')} {label} refers to {number}, but no view "
                                             f"there is called {label}: give its title \"number\": \"{label}\".")
                for text in _texts(step):
                    missing.update({number.upper(): None for number in _mentioned(text, self.architectural) if number.upper() not in numbers})
            for number in missing:
                self.warnings.append(f"{s.number}: refers to sheet {number}, which isn't in the set: add it, or correct the number.")


def set_files(result: SetResult) -> list[tuple[str, bytes]]:
    """Every sheet as a DXF file: ("A-101 GROUND FLOOR PLAN.dxf", its bytes). The names are safe on
    Windows and macOS, no two are the same, and they sort in the order of the numbers."""
    from .draw import dxf_bytes

    digits = max((len(s.number) for s in result.sheets if s.number.isdigit()), default=0)
    files, used = [], set()
    for s in result.sheets:
        number = s.number.zfill(digits) if s.number.isdigit() else s.number
        stem = re.sub(r"[\\/:*?\"<>|\x00-\x1f]+", "-", f"{number} {s.title}")
        stem = " ".join(stem.split())[:100].strip(" .-") or "Sheet"
        if re.fullmatch(r"CON|PRN|AUX|NUL|(COM|LPT)\d", stem.split(".")[0], re.I):
            stem = f"Sheet {stem}"              # Windows keeps these names for itself
        name, k = stem, 2
        while name.lower() in used:
            name, k = f"{stem} ({k})", k + 1
        used.add(name.lower())
        files.append((f"{name}.dxf", dxf_bytes(s.drawing.doc)))
    return files


def _words(v) -> str:
    """A field as one line of text; nothing for what isn't text or a number."""
    return " ".join(str(v).split()) if isinstance(v, (str, int, float)) and not isinstance(v, bool) else ""


def _own_sheet(s: dict) -> dict:
    """The "sheet" step among a sheet's own steps, if someone put one there."""
    steps = s.get("steps")
    return next((step for step in steps if isinstance(step, dict) and step.get("op") == "sheet"), {}) if isinstance(steps, list) else {}


def _ratio(scale: str) -> float:
    part, whole = scale.split(":")
    return float(whole) / float(part)


def _next_scale(ratio: float, units: str, up: bool = False, usual: bool = False) -> str | None:
    """The next smaller scale people use (1:100 after 1:50), or the next larger one."""
    from .draw import _SCALES
    from .drafting import IMPERIAL_SCALES

    if units in ("ft", "in"):
        scales = [(p, r) for p, r, *_ in IMPERIAL_SCALES]
    else:                                      # buildings are drawn at some more than other things, sites are not
        scales = sorted([*_SCALES, *([] if usual else [(1, 75), (1, 125), (1, 150)])], key=lambda s: s[1] / s[0])
    if up:
        return next((f"{p}:{r}" for p, r in reversed(scales) if r / p < ratio * (1 - 1e-9)), None)
    return next((f"{p}:{r}" for p, r in scales if r / p > ratio * (1 + 1e-9)), None)


def _renumbered(exc: RecipeError, before: int, own: int) -> RecipeError:
    """An error with the step's number as the recipe counts it: the steps of a view come first."""
    if not before or not exc.step:
        return exc
    if before < exc.step <= before + own:
        step = exc.step - before
        return RecipeError(re.sub(r"^Step \d+", f"Step {step}", str(exc)), step=step)
    return RecipeError(f"drawing this view failed, which is not the recipe's fault: {exc}")


def _unstepped(warning: str, before: int) -> str:
    """A warning about a sheet with a view on it: the steps of its own go by their own numbers, and
    the view's by none, as nobody but us has seen them. Nor can anyone move a line of a view."""
    def named(found) -> str:
        n, after = int(found[1]), found[3] or ""
        return f"Step {n - before} ({found[2]}){after}" if n > before else "" if after else "a line of the view"

    warning = re.sub(r"Step (\d+) \(([^()]*)\)(: |'s )?", named, warning)
    if re.search(r"Step \d", warning):
        return warning
    return "" if re.search(r"running through it|^The lines of", warning) else warning.replace(" — move one of them.", ".")


def _flat(steps: list) -> list[dict]:
    """The steps of a sheet with those inside its views."""
    return [one for s in steps if isinstance(s, dict)
            for one in (s, *_flat(s["steps"] if s.get("op") == "view" and isinstance(s.get("steps"), list) else []))]


def _texts(step: dict) -> list[str]:
    """What a step prints, as far as someone wrote it."""
    cells = [v for row in step.get("rows") or [] if isinstance(row, list) for v in row]
    return [str(v) for v in (step.get("text"), step.get("callout"), *(step.get("items") or []), *cells) if isinstance(v, str)]


def _mentioned(text: str, architectural: bool) -> list[str]:
    """The sheets a text sends its reader to: "SEE A-501", "2/A-501", "SEE SHEET 4"."""
    found = re.findall(r"\b\w{1,3}\s?/\s?([A-Z]{1,2}-\d{3}(?:\.\d+)?)\b", text, re.I)
    lead = r"\b(?:SEE|REFER TO|ON|SHEET|SHEETS|DRAWING|DWG\.?|REF\.?)\s+(?:(?:SHEET|DRAWING|DWG\.?|NO\.?|ALSO)\s+)*"
    found += re.findall(lead + r"([A-Z]{1,2}-\d{3}(?:\.\d+)?)\b", text, re.I)
    if not architectural:
        found += re.findall(r"\b(?:SHEET|DRAWING|DWG\.?)\s+(?:NO\.?\s+)?(\d{1,3})\b(?!\s*(?:OF|MM|X)\b)", text, re.I)
    return found
