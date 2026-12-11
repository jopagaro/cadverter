"""The sheet a drawing stands on: its frame, its title block, and what is fitted in around the drawing.

Everything here is worked out in millimetres on paper first (``plan_sheet``), so a scale can be
chosen for the room that is really left, and then drawn around the drawing at that scale. A sheet
has its title block in the lower right corner, or as a strip down the right-hand side, the way
sets of building drawings have it. Tables and notes find their own places; a sheet with nothing
but tables and notes (a schedule, a parts list) is laid out as a page of its own, and so is a
cover. ``Sheet`` is mixed into the recipe drawer, like ``drafting.Drafting``.
"""

from __future__ import annotations

import datetime
import math
from dataclasses import dataclass, field
from typing import Any

from .build import RecipeError, _number

MARGIN_MM = 10.0           # between the paper's edge and the frame
TITLE_W_MM, TITLE_H_MM = 180.0, 36.0
STRIP_MM = 58.0            # a title strip's width on A3; wider on larger paper
_BOLD_CELLS = ("TITLE", "DRAWING NO.")
SMALL_MM = 0.75            # the size of notes and tables, next to the drawing's text
_AIR = 5.0                 # kept clear inside the frame
_GAP = 6.0                 # between tables
TITLE_BLOCKS = ("corner", "strip")
FINISH_MM = 11.5           # the height of a box with the symbol of a surface finish
# Paper of one family, the smallest first.
_SERIES = (["A4", "A3", "A2", "A1", "A0"], ["LETTER", "TABLOID", "ANSI_C", "ANSI_D", "ANSI_E"],
           ["ANSI_A", "ANSI_B", "ANSI_C", "ANSI_D", "ANSI_E"], ["ARCH_A", "ARCH_B", "ARCH_C", "ARCH_D", "ARCH_E"])


@dataclass
class _Table:
    """A table ready to draw, in paper millimetres: the size of its text, the widths of its
    columns and the heights of its rows, the first being the headings."""
    title: list[str]
    cells: list[list[list[str]]]
    size: float
    widths: list[float]
    heights: list[float]

    @property
    def top(self) -> float:
        return self.size * (0.8 + 1.6 * len(self.title)) if self.title else 0.0

    @property
    def extent(self) -> tuple[float, float]:
        return sum(self.widths), self.top + sum(self.heights)


@dataclass
class _Cell:
    """One box of a title block: its heading, and its words broken into lines of a height, or a symbol."""
    label: str
    width: float
    size: float
    lines: list[str]
    bold: bool = False
    symbol: str = ""


@dataclass
class _Layout:
    """Where things go on the paper, in millimetres from its lower left corner."""
    paper: tuple[float, float]
    area: tuple[float, float, float, float]                  # left for the drawing, beside the tables
    block: tuple[float, float]                               # the title block's width and height
    below: tuple[float, float, float, float] | None = None   # or left for it below the tables, where there are any
    tables: list[tuple[int, _Table, float, float]] = field(default_factory=list)   # (step, table, left, top)
    notes: tuple[float, float, float, float] | None = None   # (left, top, width, size)
    bar: tuple[float, float] = (0.0, 0.0)
    band: float = 0.0                                        # a cover's title, at the top
    short: bool = False                                      # the tables didn't fit
    blocked: list[tuple] = field(default_factory=list)       # where nothing can be drawn, if views may stand all round these
    all_round: bool = False                                  # they may: the area goes down to the frame beside the title block
    around: _Layout | None = None                            # that way of using the sheet, for one with several views


class Sheet:
    """Mixed into draw._Drawing."""

    # ── measuring ─────────────────────────────────────────────────────────────

    def _text_width(self, text: str, height: float, bold: bool = False) -> float:
        from .draw import _extents

        known = self.text_widths.get((text, bold))
        if known is None:
            probe = self.msp.add_text(text, height=1.0, dxfattribs={"style": "CADVERT-BOLD"} if bold else None)
            box = _extents([probe])
            self.msp.delete_entity(probe)
            known = self.text_widths[(text, bold)] = box[2] - box[0] if box else len(text) * 0.7
        return known * height

    def _wrapped(self, text: str, width: float, height: float, bold: bool = False, hang: str = "") -> list[str]:
        """Text broken into lines of a width; those after the first start with ``hang``."""
        lines = []
        for part in text.split("\n"):
            line = ""
            for word in part.split():
                longer = f"{line} {word}" if line.strip() else line + word
                if line.strip() and self._text_width(longer, height, bold) > width:
                    lines.append(line)
                    longer = hang + word
                line = longer
            lines.append(line)
        return lines

    def _fit(self, text: str, width: float, height: float, most: int = 1, least: float = 1.8,
             bold: bool = False) -> tuple[float, list[str]]:
        """Text at a height it fits a box at, on ``most`` lines: smaller if need be, then cut short."""
        while True:
            lines = self._wrapped(text, width, height, bold) if most > 1 else [" ".join(text.split())]
            wide = max(self._text_width(ln, height, bold) for ln in lines)
            if len(lines) <= most and wide <= width:
                return height, lines
            if height <= least:
                break
            height = max(height * (max(width / wide, 0.5) if most == 1 else 0.92), least)
        self.cut_short[" ".join(text.split())] = None
        if len(lines) > most:
            lines = [*lines[:most - 1], lines[most - 1] + " …"]
        for k, line in enumerate(lines):
            while len(line) > 4 and self._text_width(line, height, bold) > width:
                line = line[:-2].rstrip() + "…"
            lines[k] = line
        return height, lines

    # ── working out the sheet ─────────────────────────────────────────────────

    def plan_sheet(self, s: dict, size: float) -> _Layout:
        """Where everything but the drawing goes on the paper. ``size`` is the height of the
        drawing's text there."""
        from .draw import _sheet_size

        w, h = _sheet_size(s)
        free = [(i, op, step) for i, op, step in self.late if "at" not in step]
        wanted = {op: step for _, op, step in free}
        tables = [(i, step) for i, op, step in free if op == "table"]
        notes = wanted.get("notes")
        block = self.block_size(s)
        left, low, right, high = MARGIN_MM, MARGIN_MM + block[1], w - MARGIN_MM - block[0], h - MARGIN_MM
        out = _Layout((w, h), (left, low, right, high), block)
        small = SMALL_MM * size
        if "cover" in wanted:
            return self._plan_cover(out, tables, notes, size)

        if notes is not None:
            gap = self.strip_gap(s) if self.is_strip(s) else None
            if gap and self._notes_height(notes, block[0] - 5, small) <= gap[1] - gap[0] - 3:
                out.notes = (right + 2.5, gap[1] - 2.5, block[0] - 5, small)
            else:
                # Left of the title block, or above it on a narrow sheet.
                beside = w - 2 * MARGIN_MM - (0 if self.is_strip(s) else TITLE_W_MM)
                narrow = beside < 70
                width = (w - 2 * MARGIN_MM if narrow else beside) - 10
                tall = self._notes_height(notes, width, small) + 4
                low = MARGIN_MM + (block[1] + tall if narrow else max(block[1], tall))
                out.notes = (MARGIN_MM + 5, low - 3, width, small)
        if "scale_bar" in wanted:
            low += 12
            out.bar = (MARGIN_MM + 8, low - 7)
        if tables:
            # A table stands in the upper right corner, the next below it, or on a page without a
            # drawing from the upper left, in columns.
            page = self.words_only
            room = (right - left - 2 * _GAP, high - MARGIN_MM - block[1] - 2 * _AIR) if not page else (
                right - left - 2 * _GAP, high - low - 2 * _GAP)
            for factor in (1.0, 0.87, 0.75, 0.65) if page else (1.0,):
                text = factor * (size if page else small)
                placed, used = self._flow([(i, self.table_plan(step, text, room[0] if page else room[0] * .55))
                                           for i, step in tables], room)
                if used <= room[0]:
                    break
            out.short = used > room[0] + 1e-6
            x0 = left + _GAP if page else right - used - 4
            top = high - (_GAP if page else 4)
            out.tables = [(i, table, x0 + x, top - y) for i, table, x, y in placed]
            if not page:
                foot = min(top - y - table.extent[1] for _, table, _, y in placed) - _GAP
                if foot - low > (high - low) / 3:
                    out.below = (left, low, right, foot)
                right -= used + 6
        out.area = (left, low, right, high)
        out.blocked = [box for _, box in self._placed(out, small)]
        if not self.is_strip(s) and "north_arrow" not in wanted and w - 2 * MARGIN_MM - TITLE_W_MM >= 70:
            out.around = self._plan_around(out, tables, notes, small, "scale_bar" in wanted)
        return out

    def _plan_around(self, plain: _Layout, tables: list, notes, small: float, bar: bool) -> _Layout | None:
        """The same sheet with the tables and the notes in one column above the title block, so that
        views can stand beside the block too, down to the frame. None if they are too long for that."""
        (w, h), block, m = plain.paper, plain.block, MARGIN_MM
        out = _Layout(plain.paper, (m, m, w - m, h - m), block, all_round=True, blocked=[*plain.blocked, (w - m - TITLE_W_MM, m, w - m, m + block[1])])
        top, foot, right = h - m - 4, m + block[1] + 4, w - m - 4
        blocks = [(i, self.table_plan(step, small, (w - 2 * m) * .4)) for i, step in tables]
        wide = max([table.extent[0] for _, table in blocks], default=0.0)
        for i, table in blocks:
            out.tables.append((i, table, right - wide, top))
            top -= table.extent[1] + _GAP
        if notes is not None:
            wide = max(wide, 75.0)
            out.notes = (right - wide, top, wide, small)
            out.tables = [(i, table, right - wide, y) for i, table, _, y in out.tables]
            top -= self._notes_height(notes, wide, small) + 2
        if top < foot:
            return None
        if out.tables or out.notes:
            out.blocked.append((right - wide - 3, top, w - m, h - m))
        if bar:
            out.bar = (m + 8, m + 5)
            out.blocked.append((m, m, m + 64, m + 12))
        return out

    def _placed(self, page: _Layout, small: float) -> list[tuple[str, tuple]]:
        """What the recipe has put in a place of its own on the sheet, its "at" being the upper left
        corner in paper millimetres, and the box it takes up there."""
        from .draw import _xy

        out = []
        for _, op, s in self.late:
            if "at" not in s or op not in ("notes", "table", "north_arrow", "scale_bar"):
                continue
            x, y = _xy(s, "at")
            if op == "notes":
                wide = self._notes_width(page, x)
                out.append(("the notes", (x, y - self._notes_height(s, wide, small), x + wide, y)))
            elif op == "table":
                w, h = self.table_plan(s, small, math.inf).extent
                out.append(("a table", (x, y - h, x + w, y)))
            else:
                w, h = (16, 20) if op == "north_arrow" else (56, 7)
                out.append((f"the {op.replace('_', ' ')}", (x, y - h, x + w, y)))
        return out

    @staticmethod
    def _notes_width(page: _Layout, x: float) -> float:
        """How wide notes are that start at a place of their own."""
        return min(110.0, max(page.paper[0] - MARGIN_MM - page.block[0] - x - 3, 30.0))

    def occupied(self, page: _Layout) -> list[tuple[str, tuple]]:
        """What stands on a sheet besides the drawing, and where, in paper millimetres."""
        (w, _), m = page.paper, MARGIN_MM
        strip = page.block[0]
        out = [("the title block", (w - m - (strip or TITLE_W_MM), m, w - m, page.paper[1] - m if strip else m + page.block[1]))]
        out += [("a table", (x, top - table.extent[1], x + table.extent[0], top)) for _, table, x, top in page.tables]
        if page.notes:
            notes = next(s for _, op, s in self.late if op == "notes" and "at" not in s)
            x, top, width, size = page.notes
            wide = max(self._text_width(line, size) for line in self._note_lines(notes, width, size))
            out.append(("the notes", (x, top - self._notes_height(notes, width, size), x + wide, top)))
        if any(page.bar) and any(op == "scale_bar" for _, op, _ in self.late):
            out.append(("the scale bar", (page.bar[0], page.bar[1], page.bar[0] + 56, page.bar[1] + 7)))
        return out + self._placed(page, SMALL_MM * self.on_paper)

    def _plan_cover(self, out: _Layout, tables: list, notes, size: float) -> _Layout:
        """A cover: the project's name across the top; below it the picture, with the list of
        sheets, other tables and the notes beside it."""
        left, low, right, high = out.area
        k = _bigger(out.paper)
        out.band = self._cover_band(k)
        high -= out.band
        small = SMALL_MM * size * (1.25 if self.words_only else 1.0 if k == 1 else 1.1)
        share = 1.0 if self.words_only else 0.46
        room = (share * (right - left) - 2 * _GAP, high - low - 2 * _GAP)
        blocks = [(i, self.table_plan(step, small, room[0])) for i, step in tables]
        placed, used = self._flow(blocks, room)
        column = max(used, min(room[0], 105 * k))
        if self.words_only:
            x0 = left + _GAP + 2 * k
        else:
            x0 = right - column - _GAP
        top = high - _GAP
        out.tables = [(i, table, x0 + x, top - y) for i, table, x, y in placed]
        if notes is not None:
            below = max((y + table.extent[1] for _, table, x, y in placed), default=-_GAP) + _GAP
            beside = right - (x0 + used) - 3 * _GAP
            tall = self._notes_height(notes, column, small)
            if self.words_only and tables and beside >= 80:
                out.notes = (x0 + used + 2 * _GAP, top, min(beside, 170 * k), small)
            elif below + tall <= room[1]:
                out.notes = (x0, top - below, column, small)
            else:                                     # under the picture
                width = (right if self.words_only else x0) - left - 3 * _GAP
                tall = self._notes_height(notes, width, small)
                low += tall + _GAP
                out.notes = (left + _GAP + 2 * k, low, width, small)
        out.short = used > room[0] + 1e-6
        out.area = (left, low, right if self.words_only else x0 - _GAP, high)
        return out

    def _cover_band(self, k: float) -> float:
        s = next(step for _, op, step in self.late if op == "cover")
        return (10 + 13 * 1.35 + 5.4 * len(s.get("lines") or []) + 5) * k

    def _flow(self, tables: list, room: tuple[float, float]) -> tuple[list, float]:
        """Tables set one below the other in columns of a height: (step, table, across, down)
        each, and the width they take. One too tall for a column goes on in the next."""
        placed, x, y, widest = [], 0.0, 0.0, 0.0
        waiting = list(tables)
        while waiting:
            i, table = waiting.pop(0)
            if table.extent[1] > room[1]:
                table, rest = _split(table, room[1] - y if room[1] - y > room[1] / 3 else room[1])
                if rest is not None:
                    waiting.insert(0, (i, rest))
            w, h = table.extent
            if y and y + h > room[1] + 1e-6:
                x, y, widest = x + widest + _GAP, 0.0, 0.0
            placed.append((i, table, x, y))
            y, widest = y + h + _GAP, max(widest, w)
        return placed, x + widest

    def _sheet_scale(self, box) -> float:
        """Drawing units per paper millimetre, from the sheet's scale or the best one that fits."""
        from .drafting import FIRST_ROW_MM, IMPERIAL_SCALES, ROW_MM
        from .draw import _SCALES, MIN_SIZE, _scale, _sheet_name, _sheet_size

        _, s = self.sheet
        self.sheet_label = _sheet_name(s)
        self.layout = self.plan_sheet(s, self.on_paper)
        if self.words_only:
            return 1 / self.mm_per_unit
        areas = [a for a in (self.layout.area, self.layout.below) if a]
        self.shape = [(box[k + 2] - box[k]) * self.mm_per_unit for k in (0, 1)]
        if self.layout.band:                    # a cover's picture fills its room, at no scale in particular
            return max(max(self.shape[k], MIN_SIZE) / (areas[0][k + 2] - areas[0][k] - 2 * _AIR - 4) for k in (0, 1)) / self.mm_per_unit
        feet = self.units == "ft" or (self.units == "in" and self.architectural)
        self.scale_given = "scale" in s
        if self.scale_given:
            paper, real = _scale(s["scale"])
            label = next((name for p, r, name in IMPERIAL_SCALES if feet and p * real == r * paper), f"{paper}:{real}")
            scales = [(paper, real, label)]
        else:
            scales = IMPERIAL_SCALES if feet else [(p, r, f"{p}:{r}") for p, r in _SCALES]
        # The least room the dimension rows need, whatever the scale; what they really take is
        # checked once they are drawn.
        rows = {side: FIRST_ROW_MM + (n - 1) * ROW_MM + (0 if not self.tagged else 4 if side in ("top", "bottom") else 7)
                for side, n in self.row_counts.items() if n}
        around = self.layout.around if sum(op == "view_title" for _, op, _ in self.late) > 1 else None
        options = [(scale, area) for scale in scales for area in [*areas, *([None] if around else [])]]
        least = self._least(box)

        def could_fit(k: int) -> bool:
            (paper, real, _), area = options[k]
            avail = [area[n + 2] - area[n] - 2 * _AIR if area else around.paper[n] - 2 * MARGIN_MM for n in (0, 1)]
            return self.scale_given or all(least[n] * paper / real + rows.get(a, 0) + rows.get(b, 0) <= avail[n]
                                           for n, a, b in ((0, "left", "right"), (1, "top", "bottom")))

        k = self.first_option if self.there else next((k for k in range(self.first_option, len(options)) if could_fit(k)), None)
        if k is not None:
            (paper, real, label), area = options[k]
            self.option, self.next_option = k, next((n for n in range(k + 1, len(options)) if could_fit(n)), None)
            self.next_alike = self.next_option is not None and options[self.next_option][0] == options[k][0]
            self.scale_label, self.ratio = label, real / paper
            if area is None:
                self.layout = around
            else:
                self.layout.area = area
            return real / paper / self.mm_per_unit
        if sum(rows.values()) > min(around.paper if around else _sheet_size(s)) / 2:
            raise RecipeError(f"there is no room for so many rows of dimensions on {_a(_sheet_name(s))} sheet at any standard scale: use a "
                              "larger \"size\", leave some out, or put dimensions end to end in a \"chain\"")
        raise RecipeError(f"the drawing is too big for {_a(_sheet_name(s))} sheet at any "
                          "standard scale; give \"scale\" yourself")

    def _least(self, box) -> list[float]:
        """How small the drawing could be, in millimetres across and up: without the room between
        its titled views, which can be brought closer together."""
        from .draw import MIN_SIZE

        out = []
        for k in (0, 1):
            size, reach = max(box[k + 2] - box[k], MIN_SIZE), None
            for view in sorted(self.view_boxes, key=lambda v: v[k]) if sum(op == "view_title" for _, op, _ in self.late) > 1 else ():
                if reach is not None and view[k] > reach:
                    size -= view[k] - reach
                reach = view[k + 2] if reach is None else max(reach, view[k + 2])
            out.append(size * self.mm_per_unit)
        return out

    def _beside_the_block(self, f: float) -> tuple[float, float] | None:
        """Where the paper's corner goes for the views to stand clear of everything on a sheet that
        is used all round its title block; None if there is no such place."""
        from .draw import _extents

        views = self._full_views()
        boxes = [tuple(v / f for v in b) for b in views]
        for made in self.made.values():
            box = _extents(made)
            if box and not any(v[0] - 1e-6 <= box[0] and v[1] - 1e-6 <= box[1] and box[2] <= v[2] + 1e-6 and box[3] <= v[3] + 1e-6 for v in views):
                boxes.append(tuple(v / f for v in box))
        by = clear_of(boxes, self.layout.area, self.layout.blocked)
        return (-by[0] * f, -by[1] * f) if by else None

    def _draw_sheet(self, s: dict, f: float, th: float) -> list:
        """The paper, its frame and the title block, in drawing units, around the drawing."""
        from .draw import _extents, _sheet_name

        if abs(th / f - self.on_paper) > 1e-9 * self.on_paper:         # the recipe named a text height
            area, all_round = self.layout.area, self.layout.all_round
            self.layout = self.plan_sheet(s, th / f)
            if all_round and self.layout.around:
                self.layout = self.layout.around
            elif area != self.layout.area and self.layout.below and area[2] >= self.layout.below[2]:
                self.layout.area = self.layout.below
        page = self.layout
        (w, h), (left, low, right, high) = page.paper, page.area
        if self.words_only or self.corner:
            x0, y0 = self.corner or (0.0, 0.0)
        else:
            box = _extents(self._everything()) or (0.0, 0.0, 0.0, 0.0)
            room = (right - left - 2 * _AIR) * f, (high - low - 2 * _AIR) * f
            self.drawn = [(box[k + 2] - box[k]) / f for k in (0, 1)]
            self.over = [max(box[k + 2] - box[k] - room[k], 0.0) for k in (0, 1)]
            self.overflow = any(v > 1e-9 * f for v in self.over)
            # Short of air is not yet over the edge.
            spare = 2 * (_AIR - 2) * f
            self.fill = max((box[k + 2] - box[k]) / room[k] for k in (0, 1))
            self.fits = box[2] - box[0] <= room[0] + spare and box[3] - box[1] <= room[1] + spare
            x0 = (box[0] + box[2]) / 2 - (left + right) / 2 * f
            y0 = (box[1] + box[3]) / 2 - (low + high) / 2 * f
            if page.blocked:
                corner = self._beside_the_block(f)
                self.fits = corner is not None
                self.overflow = corner is None
                x0, y0 = corner or (x0, y0)
            if not self.fits and self.scale_given and not page.band:
                held = any(op in ("notes", "table") and "at" in step for _, op, step in self.late)
                self.warnings.append(f"At {self.scale_label} the drawing doesn't fit {_a(self.sheet_label)} sheet: leave \"scale\" "
                                     "out to have one chosen, or use a larger \"size\"" + (
                                         ", or leave out the \"at\" of the notes and tables" if held else "") + ".")
        if page.short:
            self.warnings.append(f"The tables don't fit {_a(self.sheet_label)} sheet: use a larger \"size\", or share them out "
                                 "over two sheets.")

        def P(u, v):     # paper millimetres from the paper's corner → drawing units
            return (x0 + u * f, y0 + v * f)

        self.on_sheet = P
        self.sheet_box = (*P(0, 0), *P(w, h))
        self.frame = (*P(MARGIN_MM, MARGIN_MM), *P(w - MARGIN_MM, h - MARGIN_MM))
        self.scale_bar_at = P(*page.bar)
        made = self.draw_frame(P, w, h, f)
        name = _sheet_name(s).split()[0].replace("_", " ")
        self.cut_short.clear()
        made += (self.draw_strip if self.is_strip(s) else self.draw_title_block)(s, P, f, name, self.scale_label or "")
        self.warnings += [f"The title block has no room for all of \"{text[:60]}\": say it in fewer words, and put the rest in the notes."
                          for text in self.cut_short]
        return made

    # ── what the sheet has room for ───────────────────────────────────────────

    def sheet_advice(self) -> list[str]:
        """Whether the drawing would be better off on other paper: the next size if that lets a part
        be drawn full size, a smaller one if most of this is empty."""
        from .draw import _sheet_size, _SHEETS

        if self.sheet is None or self.words_only or self.layout.band or not self.ratio or not self.fits:
            return []
        _, s = self.sheet
        left, low, right, high = self.layout.area
        room = (right - left - 2 * _AIR, high - low - 2 * _AIR)
        beside = [self.drawn[k] - self.shape[k] / self.ratio for k in (0, 1)]          # paper taken by all but the shapes
        w, h = _sheet_size(s)

        def other(size: tuple[float, float]) -> tuple[float, float]:
            wide, tall = max(size), min(size)
            wide, tall = (wide, tall) if w > h else (tall, wide)
            return room[0] + wide - w, room[1] + tall - h

        def holds(size: tuple[float, float], ratio: float) -> bool:
            return all(self.shape[k] / ratio + beside[k] <= other(size)[k] for k in (0, 1))

        name = str(s.get("size", "A3")).strip().upper().replace(" ", "_").replace("-", "_")
        series = next((run for run in _SERIES if name in run), [name])
        at = series.index(name)
        larger, smaller = series[at + 1:at + 2], series[:at]
        used = self.drawn[0] * self.drawn[1] / (room[0] * room[1])
        if not self.architectural and self.ratio > 1 and larger and holds(_SHEETS[larger[0]], 1.0):
            return [f"Drawn at {self.scale_label} on {_paper_name(name)}; it would fit {_paper_name(larger[0])} full size (1:1)."]
        if used >= 0.5 or self.layout.all_round:
            return []
        said = f"The drawing takes up {max(round(used * 100), 1)} % of the room on this {_paper_name(name)} sheet"
        if self.scale_given and self._larger_scale(room, beside):
            return [f"{said} at the \"scale\" given: {self._larger_scale(room, beside)} fits too. Leave \"scale\" out to have the largest "
                    "that fits."]
        if not self.architectural:
            for size in smaller:
                if holds(_SHEETS[size], self.ratio):
                    return [f"{said}: \"size\": \"{_paper_name(size)}\" holds it at the same scale."]
        return [] if used >= 0.25 else [f"{said}: there is room for another view, a section or a detail at a larger scale (a \"view\" step)."]

    def _larger_scale(self, room, beside) -> str:
        """The largest standard scale that fits, where that is larger than the one used."""
        from .drafting import IMPERIAL_SCALES
        from .draw import _SCALES

        feet = self.units == "ft" or (self.units == "in" and self.architectural)
        scales = IMPERIAL_SCALES if feet else [(p, r, f"{p}:{r}") for p, r in _SCALES]
        return next((label for paper, real, label in scales if real / paper < self.ratio * (1 - 1e-9)
                     and all(self.shape[k] * paper / real + beside[k] <= room[k] for k in (0, 1))), "")

    # ── frame ─────────────────────────────────────────────────────────────────

    def draw_frame(self, P, w: float, h: float, f: float) -> list:
        """The paper's edge, a frame, and the letters and numbers along it that name its zones."""
        m = MARGIN_MM
        edge = {"layer": self._layer("BORDER"), "lineweight": 13}
        frame = {"layer": self._layer("BORDER")}
        label = {"layer": self._layer("TITLE")}
        made = [self.msp.add_lwpolyline([P(0, 0), P(w, 0), P(w, h), P(0, h)], close=True, dxfattribs=edge),
                self.msp.add_lwpolyline([P(m, m), P(w - m, m), P(w - m, h - m), P(m, h - m)], close=True, dxfattribs=frame)]
        for length, across in ((w, True), (h, False)):
            n = max(2, 2 * round((length - 2 * m) / 100))
            for k in range(n + 1):
                t = m + (length - 2 * m) * k / n
                middle = 2 * k == n
                for near, far in ((m, m - (6 if middle else 4)), ((h if across else w) - m, (h if across else w) - m + (6 if middle else 4))):
                    a, b = (P(t, near), P(t, far)) if across else (P(near, t), P(far, t))
                    if 0 < k < n:
                        made.append(self.msp.add_line(a, b, dxfattribs={**edge, "lineweight": 50 if middle else 13}))
                if k < n:
                    c = t + (length - 2 * m) / n / 2
                    name = str(k + 1) if across else "ABCDEFGHJKLMNPQRSTUVWXYZ"[(n - 1 - k) % 24]
                    for side in (m / 2 + 1, (h if across else w) - m / 2 - 1):
                        at = P(c, side) if across else P(side, c)
                        made.append(self._sheet_text(name, at, 2.2 * f, "middle_center", label))
        return made

    # ── title blocks ──────────────────────────────────────────────────────────

    @staticmethod
    def is_strip(s: dict) -> bool:
        return s.get("title_block", "corner") == "strip"

    def block_size(self, s: dict) -> tuple[float, float]:
        """The width a title strip takes off the sheet and the height a corner block does."""
        from .draw import _sheet_size

        if self.is_strip(s):
            return STRIP_MM * _bigger(_sheet_size(s)), 0.0
        return 0.0, sum(height for _, height in self._block_rows(s, "1:1", "A3"))

    def _given(self, s: dict, key: str, default: Any = "") -> str:
        from .draw import _clean

        return _clean(str(s.get(key, default) or ""))

    def _date(self, s: dict) -> str:
        today = datetime.date.today()
        return self._given(s, "date", f"{today:%Y-%m-%d}" if self.units not in ("in", "ft") else f"{today:%m/%d/%Y}")

    def _measured_in(self) -> str:
        return {"in": "INCHES", "ft": "FEET AND INCHES", "m": "METRES", "cm": "CENTIMETRES"}.get(self.units, "MILLIMETRES")

    def _block_rows(self, s: dict, scale: str, sheet: str) -> list[tuple[list[_Cell], float]]:
        """A corner block's rows from the bottom, each with its height. Only what is known gets a box."""
        def given(key: str) -> str:
            return self._given(s, key)

        bottom = [("SCALE", scale, 30), ("SIZE", sheet, 18), ("DATE", self._date(s), 26), ("DRAWN BY", given("drawn_by"), 30),
                  ("CHECKED BY", given("checked_by"), 28), ("DRAWING NO.", given("number"), 36), ("REV", given("revision"), 14),
                  ("SHEET", given("page").upper(), 22)]
        middle = [c for c in (("MATERIAL", given("material"), 50), ("FINISH", given("finish"), 40),
                              ("TOLERANCES", given("tolerances"), 45), ("SURFACE FINISH", given("surface_finish"), 26),
                              ("PROJECT", given("project"), 50), ("ADDRESS", given("address").replace("\n", ", "), 60),
                              ("DIMENSIONS IN", "" if self.words_only else self._measured_in(), 36),
                              ("PROJECTION", self.projection_of(s) or "", 22)) if c[1]]
        top = [("TITLE", given("title") or self.name, 120), ("COMPANY", given("company"), 60)]
        # In one row as long as nothing in it is squeezed: the longest can take two lines.
        need = self._block_needs(middle, [2.8] * len(middle))
        one = len(middle) <= 4 or sum(need) - max(need) * .45 <= TITLE_W_MM
        half = len(middle) if one else math.ceil(len(middle) / 2)
        rows = [self._block_row(bottom, 2.8, 10.5)]
        rows += [self._block_row(part, 2.8, 10.5) for part in (middle[half:], middle[:half]) if part]
        return [*rows, self._block_row(top, 5.0, 15.0)]

    def _block_needs(self, cells: list, sizes: list[float]) -> list[float]:
        """How wide the boxes of a row must be for their words to stand on one line."""
        return [3.2 + max(self._text_width(label, 1.6), 14.0 if label == "PROJECTION" else self.finish_width(value) if label == "SURFACE FINISH"
                          else self._text_width(value, high, label in _BOLD_CELLS)) for (label, value, _), high in zip(cells, sizes)]

    def _block_row(self, cells: list, size: float, height: float) -> tuple[list[_Cell], float]:
        """A row of boxes over the width of the block, the long words with more of it than usual, and
        then on more lines, before they are printed any smaller than people can read."""
        cells = [c for c in cells if c[1]]
        sizes = [3.5 if label == "COMPANY" else size for label, *_ in cells]
        need = self._block_needs(cells, sizes)
        whole = sum(c[2] for c in cells)
        widths = [TITLE_W_MM * c[2] / whole for c in cells]
        if any(n > w for n, w in zip(need, widths)):
            spare = TITLE_W_MM - sum(need)
            if spare >= 0:
                widths = [n + spare * c[2] / whole for n, c in zip(need, cells)]
            else:
                cap = _share(need, TITLE_W_MM, 20.0)
                widths = [min(n, cap) for n in need]
                widths = [w * TITLE_W_MM / sum(widths) for w in widths]
        out = []
        for (label, value, _), high, wide in zip(cells, sizes, widths):
            if label in ("PROJECTION", "SURFACE FINISH"):
                out.append(_Cell(label, wide, 2.5, [value], symbol=label))
                height = max(height, FINISH_MM if label == "SURFACE FINISH" else 0.0)
                continue
            bold, room = label in _BOLD_CELLS, wide - 3
            if self._text_width(value, high * .8, bold) <= room:
                high, lines = self._fit(value, room, high, bold=bold)
            else:
                high, lines = self._fit(value, room, min(high, 2.6 if high < 4 else 4.0), 3, 2.0, bold)
                height = max(height, (6.6 if size > 4 else 5.5) + high * (1 + 1.5 * (len(lines) - 1)) + high * .35 + .4)
            out.append(_Cell(label, wide, high, lines, bold))
        return out, height

    def draw_title_block(self, s: dict, P, f: float, sheet: str, scale: str) -> list:
        """The title block in the lower right corner."""
        rows = self._block_rows(s, scale, sheet)
        tall = sum(height for _, height in rows)
        frame, thin = {"layer": self._layer("BORDER")}, {"layer": self._layer("BORDER"), "lineweight": 18}
        bx, y = self.layout.paper[0] - MARGIN_MM - TITLE_W_MM, MARGIN_MM
        made = [self.msp.add_lwpolyline([P(bx, y), P(bx + TITLE_W_MM, y), P(bx + TITLE_W_MM, y + tall), P(bx, y + tall)],
                                        close=True, dxfattribs=frame)]
        for row, (cells, height) in enumerate(rows):
            x = bx
            for k, cell in enumerate(cells):
                if k:
                    made.append(self.msp.add_line(P(x, y), P(x, y + height), dxfattribs=thin))
                made.append(self._title_text(cell.label, P(x + 1.5, y + height - 1.3), 1.6 * f, "top_left"))
                top = y + height - (5.5 if row < len(rows) - 1 else 6.6)
                if cell.symbol:
                    low, high = (y + 1.0, y + height - 4.5) if cell.symbol == "SURFACE FINISH" else (top - 3.9, top + 1.7)
                    made += self.title_symbol(cell, (x + 1.5, low, x + cell.width - 1, high), P, f)
                for j, line in enumerate(cell.lines if not cell.symbol else ()):
                    made.append(self._title_text(line, P(x + 1.5, top - cell.size * (1 + 1.5 * j)), cell.size * f, "left", cell.bold))
                x += cell.width
            y += height
            if row < len(rows) - 1:
                made.append(self.msp.add_line(P(bx, y), P(bx + TITLE_W_MM, y), dxfattribs=thin))
        return made

    def _strip_cells(self, s: dict, scale: str, sheet: str) -> tuple[list, list]:
        """What stands in a title strip, at its top and at its bottom, each from the top down:
        (height, [(label, value, share of the width, text size, lines, bold), …])."""
        def given(key: str) -> str:
            return self._given(s, key)

        k = _bigger(self._paper(s))
        wide = STRIP_MM * k - 5 * k

        def tall(label: str, value: str, size: float, lines: int, extra: float = 0.0):
            """A cell across the strip, as high as its words need."""
            size, rows = self._fit(value, wide, size * k, lines, 2.0 * k, True)
            return (6.5 * k + size * (1.0 + 1.5 * (len(rows) - 1)) + extra + 3.5 * k, [(label, value, 1, size, lines, True)])

        top = []
        if given("company"):
            top.append(tall("", given("company"), 4.6, 3, -2.5 * k))
        if given("project"):
            address = [ln for part in given("address").split("\n") if part for ln in self._wrapped(part, wide, 2.4 * k)][:4]
            height, cells = tall("PROJECT", given("project"), 4.2, 3, (3.9 * len(address) + 1.2) * k if address else 0.0)
            top.append((height, cells + [("", address, 0, 2.4 * k, 4, False)]))
        pairs = [[("MATERIAL", given("material")), ("FINISH", given("finish"))], [("TOLERANCES", given("tolerances"))],
                 [("DRAWN BY", given("drawn_by")), ("CHECKED BY", given("checked_by"))], [("DATE", self._date(s)), ("REVISION", given("revision"))],
                 [("SCALE", scale), ("SIZE", sheet)], [("DIMENSIONS IN", "" if self.words_only else self._measured_in())],
                 [("SURFACE FINISH", given("surface_finish")), ("PROJECTION", self.projection_of(s) or "")]]
        bottom = [tall("TITLE", given("title") or self.name, 4.6, 3)]
        for pair in pairs:
            pair = [(label, value) for label, value in pair if value]
            if all(self._text_width(value, 2.2 * k) <= STRIP_MM * k / len(pair) - 4.5 * k for _, value in pair):
                tall_one = FINISH_MM if any(label == "SURFACE FINISH" for label, _ in pair) else 10
                bottom += [(tall_one * k, [(label, value, 1, 2.8 * k, 1, False) for label, value in pair])] if pair else []
            else:                               # words too long to share a line get one or more each
                for label, value in pair:
                    size, lines = self._fit(value, STRIP_MM * k - 4.5 * k, 2.8 * k, 4, 2.0 * k)
                    bottom.append((6.5 * k + size * (1.0 + 1.5 * (len(lines) - 1)) + 1.2 * k, [(label, value, 1, size, 4, False)]))
        if given("number"):
            bottom.append((24 * k, [("SHEET", given("number"), 1, 10 * k, 1, True)]))
        return top, bottom

    @staticmethod
    def _paper(s: dict) -> tuple[float, float]:
        from .draw import _sheet_size

        return _sheet_size(s)

    def strip_gap(self, s: dict) -> tuple[float, float]:
        """The free part of a title strip: from how high to how high."""
        top, bottom = self._strip_cells(s, "1:1", "A3")
        return MARGIN_MM + sum(h for h, _ in bottom), self._paper(s)[1] - MARGIN_MM - sum(h for h, _ in top)

    def draw_strip(self, s: dict, P, f: float, sheet: str, scale: str) -> list:
        """A title block down the right-hand side of the sheet: whose drawing it is and for what at the
        top, what it shows at the bottom, its number in the corner that shows in a stack of prints."""
        (w, h), k = self.layout.paper, _bigger(self.layout.paper)
        frame, thin = {"layer": self._layer("BORDER")}, {"layer": self._layer("BORDER"), "lineweight": 25}
        wide = STRIP_MM * k
        x0, x1 = w - MARGIN_MM - wide, w - MARGIN_MM
        top, bottom = self._strip_cells(s, scale, sheet)
        made = [self.msp.add_line(P(x0, MARGIN_MM), P(x0, h - MARGIN_MM), dxfattribs=frame)]

        def cell(x: float, y: float, cw: float, height: float, label: str, value, size: float, lines: int, bold: bool) -> None:
            """One box, its upper left corner at x, y."""
            if label:
                made.append(self._title_text(label, P(x + 1.8 * k, y - 1.8 * k), 1.6 * k * f, "top_left"))
            if label == "SHEET":
                size, text = self._fit(value, cw - 8 * k, size, bold=True)
                page = self._given(s, "page").upper()
                at = P(x + cw / 2, y - height * (.5 if page else .56))
                made.append(self._title_text(text[0], at, size * f, "middle_center", True))
                if page:
                    made.append(self._title_text(page, P(x + cw / 2, y - height + 2.2 * k), 2.2 * k * f, "bottom_center"))
                return
            if label in ("PROJECTION", "SURFACE FINISH"):
                low, high = (y - height + 1.2 * k, y - 5.0 * k) if label == "SURFACE FINISH" else (y - 8.8 * k, y - 3.9 * k)
                made.extend(self.title_symbol(_Cell(label, cw, 2.5 * k, [value], symbol=label), (x + 1.8 * k, low, x + cw - k, high), P, f))
                return
            size, text = self._fit(value, cw - 4.5 * k, size, lines, 1.8 * k, bold)
            down = (6.3 if lines > 1 and label else 5.0 if label else 4.0) * k
            for n, line in enumerate(text):
                made.append(self._title_text(line, P(x + 1.8 * k, y - down - size * (1 + 1.5 * n)), size * f, "left", bold))

        y = h - MARGIN_MM
        for height, cells in top:
            label, value, _, size, lines, bold = cells[0]
            cell(x0, y, wide, height, label, value, size, lines, bold)
            if len(cells) > 1:
                for n, line in enumerate(cells[1][1]):           # the address, under the project's name
                    up = y - height + (3.2 + 3.9 * (len(cells[1][1]) - 1 - n)) * k
                    made.append(self._title_text(line, P(x0 + 1.8 * k, up), 2.4 * k * f, "left"))
            y -= height
            made.append(self.msp.add_line(P(x0, y), P(x1, y), dxfattribs=thin))
        y = MARGIN_MM + sum(height for height, _ in bottom)
        for n, (height, cells) in enumerate(bottom):
            made.append(self.msp.add_line(P(x0, y), P(x1, y), dxfattribs=frame if n == 0 else thin))
            cw = wide / len(cells)
            for c, (label, value, _, size, lines, bold) in enumerate(cells):
                if c:
                    made.append(self.msp.add_line(P(x0 + c * cw, y), P(x0 + c * cw, y - height), dxfattribs=thin))
                cell(x0 + c * cw, y, cw, height, label, value, size, lines, bold)
            y -= height
        return made

    def _title_text(self, text: str, at, height: float, align: str, bold: bool = False, layer: str = "TITLE"):
        return self._sheet_text(text, at, height, align, {"layer": self._layer(layer), **({"style": "CADVERT-BOLD"} if bold else {})})

    # ── a cover ───────────────────────────────────────────────────────────────

    def _op_cover(self, s: dict) -> list:
        from .draw import _text

        _text(s, "title")
        lines = s.get("lines", [])
        if not isinstance(lines, list) or len(lines) > 6 or not all(isinstance(v, str) for v in lines):
            raise RecipeError("\"lines\" must be a list of up to 6 texts to print under the title")
        self.late.append((self.step, "cover", s))
        return []

    def _late_cover(self, s: dict, th: float, f: float) -> list:
        from .draw import _clean, _text

        if self.layout is None:
            raise RecipeError("a cover needs a \"sheet\" step")
        P, page = self.on_sheet, self.layout
        k = _bigger(page.paper)
        left, _, _, high = page.area
        right, high = page.paper[0] - MARGIN_MM - page.block[0], high + page.band
        x, y = left + (_GAP + 2) * k, high - 10 * k
        size, rows = self._fit(_text(s, "title"), right - x - 8 * k, 13 * k, 1, 5 * k, True)
        made = [self._title_text(rows[0], P(x, y - size), size * f, "left", True)]
        y -= size + 4.5 * k
        for n, line in enumerate(s.get("lines", [])):
            height, text = self._fit(_clean(line), right - x - 8 * k, 3.4 * k, 1)
            if text[0]:
                made.append(self._title_text(text[0], P(x, y - height), height * f, "left"))
            y -= 5.4 * k
        rule = high - page.band
        made.append(self.msp.add_line(P(left, rule), P(right, rule), dxfattribs={"layer": self._layer("BORDER")}))
        return made

    # ── notes and tables ──────────────────────────────────────────────────────

    def _op_notes(self, s: dict) -> list:
        items = s.get("items")
        if not isinstance(items, list) or not items or not all(isinstance(v, str) and v.strip() for v in items):
            raise RecipeError("\"items\" must be a list of notes, e.g. [\"BREAK SHARP EDGES\"]")
        if len(items) > 30:
            raise RecipeError("a list of notes can have at most 30 items")
        if "at" not in s:                       # a sheet has one list of them, whoever adds to it
            for k, (i, op, first) in enumerate(self.late):
                if op == "notes" and "at" not in first:
                    self.late[k] = (i, op, {**first, "items": [*first["items"], *items]})
                    return []
        self.late.append((self.step, "notes", s))
        return []

    def _note_lines(self, s: dict, width: float, height: float) -> list[str]:
        """The numbered notes, wrapped to a width."""
        from .draw import _clean

        hang = "    "
        return [line for k, item in enumerate(s["items"], start=1)
                for line in self._wrapped(f"{k}. " + " ".join(_clean(item).split()), width, height, hang=hang)]

    def _notes_height(self, s: dict, width: float, size: float) -> float:
        return size * (2.2 + 1.65 * len(self._note_lines(s, width, size)))

    def _late_notes(self, s: dict, th: float, f: float) -> list:
        from .draw import _clean, _xy

        size, page = SMALL_MM * th, self.layout
        if "at" in s:
            x, y = self._place_of(s)
            width = self._notes_width(page, _xy(s, "at")[0]) * f if page is not None else 110 * f
        elif page is not None and page.notes:
            x, y = self.on_sheet(*page.notes[:2])
            width, size = page.notes[2] * f, page.notes[3] * f
        else:
            box = self.so_far()
            x, y, width = box[0], box[1] - 3 * th, max(box[2] - box[0], 60 * f)
        made = [self._title_text(_clean(str(s.get("title", "NOTES"))), (x, y), size * 1.15, "top_left", True, "TEXT")]
        for k, line in enumerate(self._note_lines(s, width, size), start=1):
            at = (x + (len(line) - len(line.lstrip())) * size * .28, y - size * (0.5 + 1.65 * k))
            made.append(self._title_text(line.strip(), at, size, "top_left", layer="TEXT"))
        return made

    def _op_table(self, s: dict) -> list:
        columns, rows = s.get("columns"), s.get("rows")
        if not isinstance(columns, list) or not 1 <= len(columns) <= 12:
            raise RecipeError("\"columns\" must list 1 to 12 headings")
        if not isinstance(rows, list) or not 1 <= len(rows) <= 200 or not all(isinstance(r, list) and len(r) == len(columns) for r in rows):
            raise RecipeError(f"\"rows\" must be 1 to 200 lists of {len(columns)} values, one for each column")
        self.late.append((self.step, "table", s))
        return []

    def table_plan(self, s: dict, size: float, most: float) -> _Table:
        """A table at a text size, no wider than ``most``: the widest columns are wrapped."""
        from .draw import _clean

        cells = [[_clean("" if v is None else f"{v:g}" if isinstance(v, float) else str(v)) for v in r]
                 for r in [s["columns"], *s["rows"]]]
        air = size * 1.6
        widths = [max(max(self._text_width(ln or " ", size, k == 0) for ln in r[c].split("\n")) for k, r in enumerate(cells)) + air
                  for c in range(len(cells[0]))]
        if sum(widths) > most:
            cap = _share(widths, most, size * 8)
            widths = [min(w, cap) for w in widths]
        wrapped = [[self._wrapped(v, w - air + 1e-6, size, k == 0) if v else [""] for v, w in zip(r, widths)]
                   for k, r in enumerate(cells)]
        widths = [max(w, max(self._text_width(ln or " ", size, k == 0) for k, r in enumerate(wrapped) for ln in r[c]) + air)
                  for c, w in enumerate(widths)]                # a single word can be wider than its column
        title = []
        if s.get("title"):
            title = self._wrapped(_clean(str(s["title"])), max(most, sum(widths)), size * 1.2, True)
            widths[-1] += max(max(self._text_width(ln, size * 1.2, True) for ln in title) - sum(widths), 0.0)
        heights = [size * (2.1 + 1.5 * (max(len(v) for v in r) - 1)) for r in wrapped]
        return _Table(title, wrapped, size, widths, heights)

    def _place_of(self, s: dict, across: float = 0.0, down: float = 0.0) -> tuple[float, float]:
        """Where something with an "at" goes: on a sheet that is a place on the paper, its upper left
        corner in millimetres, from where it is drawn so far ``across`` and ``down``; without a sheet
        it is a point of the drawing."""
        from .draw import _xy

        x, y = _xy(s, "at")
        return self.on_sheet(x + across, y - down) if self.on_sheet else (x, y)

    def _late_table(self, s: dict, th: float, f: float) -> list:
        if "at" not in s and self.layout is not None:
            return [e for i, table, x, y in self.layout.tables if i == self._step_of(s)
                    for e in self._draw_table(table, *self.on_sheet(x, y), f)]
        table = self.table_plan(s, SMALL_MM * th / f, math.inf)
        if "at" in s:
            x, y = self._place_of(s)
        else:
            box = self.so_far()
            x, y = box[2] + 4 * th, box[3]
        return self._draw_table(table, x, y, f)

    def _step_of(self, s: dict) -> int:
        return next(i for i, _, step in self.late if step is s)

    def _draw_table(self, table: _Table, x: float, y: float, f: float) -> list:
        text, size = {"layer": self._layer("TEXT")}, table.size * f
        widths, heights = [w * f for w in table.widths], [h * f for h in table.heights]
        total, height = sum(widths), sum(heights)
        made = []
        for n, line in enumerate(table.title):
            made.append(self._title_text(line, (x, y - size * 1.6 * n), size * 1.2, "top_left", True, "TEXT"))
        y -= table.top * f
        made.append(self.msp.add_lwpolyline([(x, y), (x + total, y), (x + total, y - height), (x, y - height)], close=True,
                                            dxfattribs={**text, "lineweight": 35}))
        at = y
        for k, (row, tall) in enumerate(zip(table.cells, heights)):
            if k:
                made.append(self.msp.add_line((x, at), (x + total, at), dxfattribs={**text, "lineweight": 35 if k == 1 else 13}))
            left = x
            for lines, wide in zip(row, widths):
                up = at - tall / 2 + size * 0.75 * (len(lines) - 1)
                for n, line in enumerate(lines):
                    if line:
                        made.append(self._title_text(line, (left + size * .8, up - size * 1.5 * n), size, "middle_left", k == 0, "TEXT"))
                left += wide
            at -= tall
        left = x
        for wide in widths[:-1]:
            left += wide
            made.append(self.msp.add_line((left, y), (left, y - height), dxfattribs={**text, "lineweight": 13}))
        return made

    # ── north arrow and scale bar ─────────────────────────────────────────────

    def _op_north_arrow(self, s: dict) -> list:
        self.late.append((self.step, "north_arrow", s))
        return []

    def _late_north_arrow(self, s: dict, th: float, f: float) -> list:
        r = 8 * f
        if "at" in s:
            x, y = self._place_of(s, 8, 12)
        elif self.frame:
            x, y = self._free_corner(r, f)
        else:
            box = self.so_far()
            x, y = box[2] + r * 2, box[3] - r
        a = math.radians(90 + _number(s, "angle", default=0.0))
        attribs = {"layer": self._layer("TEXT")}

        def Q(along: float, out: float) -> tuple[float, float]:
            return x + r * (along * math.cos(a) + out * math.sin(a)), y + r * (along * math.sin(a) - out * math.cos(a))

        return [self.msp.add_circle((x, y), r, dxfattribs=attribs),
                self.msp.add_solid([Q(1, 0), Q(-.72, -.55), Q(-.4, 0)], dxfattribs=attribs),
                self.msp.add_lwpolyline([Q(1, 0), Q(-.4, 0), Q(-.72, .55)], close=True, dxfattribs=attribs),
                self._sheet_text("N", Q(1.42, 0), th * 1.2, "middle_center", attribs)]

    def _free_corner(self, r: float, f: float) -> tuple[float, float]:
        """The corner of the drawing's part of the sheet with the least in it for a north arrow."""
        from .drafting import _Obstacles, _overlap

        left, low, right, high = self.layout.area
        (x0, y0), (x1, y1) = self.on_sheet(left, low), self.on_sheet(right, high)
        lines, labels = _Obstacles(self._everything()), [box for _, _, box in self._labels()]

        def filled(at) -> int:
            box = (at[0] - r * 1.5, at[1] - r * 1.5, at[0] + r * 1.5, at[1] + r * 1.9)
            return lines.in_box(box) + sum(5 for b in labels if _overlap(b, box))

        return min(((x0 + r * 2, y1 - r * 2.2), (x1 - r * 2, y1 - r * 2.2), (x1 - r * 2, y0 + r * 1.8), (x0 + r * 2, y0 + r * 1.8)),
                   key=filled)

    def _op_scale_bar(self, s: dict) -> list:
        self.late.append((self.step, "scale_bar", s))
        return []

    def _late_scale_bar(self, s: dict, th: float, f: float) -> list:
        from .drafting import _trim

        size = 12 * f                                # each of its four parts: a round number near 12 mm
        ten = 10 ** math.floor(math.log10(size))
        step = min((m * ten for m in (1, 2, 2.5, 5, 10)), key=lambda v: abs(math.log(v / size)))
        height = 1.8 * f
        unit = {"ft": "'", "in": "\""}.get(self.units, f" {self.units}")
        shown, label = step, unit
        if self.units == "mm" and step >= 250:                  # people read plans in metres
            shown, label = step / 1000, " m"
        if "at" in s:
            x, y = self._place_of(s, 2, 7)
        elif self.frame:
            x, y = self.scale_bar_at
        else:
            box = self.so_far()
            x, y = box[0], box[1] - 4 * th
        attribs = {"layer": self._layer("TEXT"), "lineweight": 18}
        made = [self.msp.add_lwpolyline([(x, y), (x + 4 * step, y), (x + 4 * step, y + height), (x, y + height)], close=True,
                                        dxfattribs=attribs)]
        for k in (0, 2):
            made.append(self.msp.add_solid([(x + k * step, y), (x + (k + 1) * step, y), (x + k * step, y + height),
                                            (x + (k + 1) * step, y + height)], dxfattribs=attribs))
        for k in range(5):
            made.append(self._sheet_text(_trim(shown * k) + (label if k == 4 else ""), (x + k * step, y + height + th * .3),
                                         th * .65, "bottom_center", attribs))
        return made


def _a(sheet: str) -> str:
    return f"{'an' if sheet[0] in 'AE' else 'a'} {sheet}"


def _paper_name(size: str) -> str:
    return size.replace("_", " ")


def _bigger(paper: tuple[float, float]) -> float:
    """How much larger than on A3 the words of a title strip are: a large sheet is read from further off."""
    longest = max(paper)
    return 1.0 if longest <= 460 else 1.25 if longest <= 620 else 1.5


def _share(widths: list[float], most: float, least: float) -> float:
    """The width the widest columns are cut down to for all of them to fit ``most``."""
    left, narrow = most, sorted(widths)
    for k, w in enumerate(narrow):
        cap = left / (len(narrow) - k)
        if w > cap:
            return max(cap, least)
        left -= w
    return narrow[-1]


def _split(table: _Table, height: float) -> tuple[_Table, _Table | None]:
    """A table cut to fit a height, and the rest of it, with the same headings."""
    used, n = table.top + table.heights[0], 1
    while n < len(table.heights) and used + table.heights[n] <= height:
        used, n = used + table.heights[n], n + 1
    n = max(n, 2)
    if n >= len(table.heights):
        return table, None
    title = table.title if not table.title or table.title[-1].endswith("(CONTINUED)") else [*table.title[:-1], f"{table.title[-1]} (CONTINUED)"]
    return (_Table(table.title, table.cells[:n], table.size, table.widths, table.heights[:n]),
            _Table(title, [table.cells[0], *table.cells[n:]], table.size, table.widths, [table.heights[0], *table.heights[n:]]))


def clear_of(boxes: list[tuple], frame: tuple, blocked: list[tuple], air: float = 3.0,
             want: tuple[float, float] | None = None) -> tuple[float, float] | None:
    """How far to move some boxes, all together, so that they stand inside a frame and off what is
    blocked in it: as near as can be to the move wanted, or to the middle of what is free. None if
    there is no such place."""
    lo = [frame[k] + air - min(b[k] for b in boxes) for k in (0, 1)]
    hi = [frame[k + 2] - air - max(b[k + 2] for b in boxes) for k in (0, 1)]
    if any(a > b + 1e-9 for a, b in zip(lo, hi)):
        return None
    # A box is on something blocked while the move lies in here.
    shut = [(o[0] - b[2] - air, o[1] - b[3] - air, o[2] - b[0] + air, o[3] - b[1] + air) for b in boxes for o in blocked]
    best, aim = None, want or ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2)
    for x in sorted({lo[0], min(max(aim[0], lo[0]), hi[0]), hi[0], *(v for s in shut for v in (s[0], s[2]) if lo[0] < v < hi[0])}):
        # Up and down, what is left at this place across.
        runs, at = [], lo[1]
        for low, high in sorted((s[1], s[3]) for s in shut if s[0] + 1e-9 < x < s[2] - 1e-9):
            if low > at - 1e-9:
                runs.append((at, min(low, hi[1])))
            at = max(at, high)
        runs += [(at, hi[1])] if at <= hi[1] + 1e-9 else []
        for a, b in runs:
            if b < a - 1e-9 or a > hi[1] + 1e-9:
                continue
            y = min(max(want[1], a), b) if want else (a + b) / 2
            off = abs(x - aim[0]) + abs(y - aim[1])
            if best is None or off < best[0] - 1e-9:
                best = off, x, y
    return (best[1], best[2]) if best else None
