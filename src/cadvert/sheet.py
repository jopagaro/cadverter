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
SMALL_MM = 0.75            # the size of notes and tables, next to the drawing's text
_AIR = 5.0                 # kept clear inside the frame
_GAP = 6.0                 # between tables
TITLE_BLOCKS = ("corner", "strip")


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
class _Layout:
    """Where things go on the paper, in millimetres from its lower left corner."""
    paper: tuple[float, float]
    area: tuple[float, float, float, float]                  # left for the drawing
    block: tuple[float, float]                               # the title block's width and height
    tables: list[tuple[int, _Table, float, float]] = field(default_factory=list)   # (step, table, left, top)
    notes: tuple[float, float, float, float] | None = None   # (left, top, width, size)
    bar: tuple[float, float] = (0.0, 0.0)
    band: float = 0.0                                        # a cover's title, at the top
    short: bool = False                                      # the tables didn't fit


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
        lines = lines[:most]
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
                right -= used + 6
        out.area = (left, low, right, high)
        return out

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
        from .draw import _SCALES, MIN_SIZE, _scale, _sheet_name

        _, s = self.sheet
        self.sheet_label = _sheet_name(s)
        self.layout = self.plan_sheet(s, self.on_paper)
        if self.words_only:
            return 1 / self.mm_per_unit
        area = self.layout.area
        avail_w, avail_h = (area[k + 2] - area[k] - 2 * _AIR for k in (0, 1))
        span_w = max(box[2] - box[0], MIN_SIZE) * self.mm_per_unit
        span_h = max(box[3] - box[1], MIN_SIZE) * self.mm_per_unit
        if self.layout.band:                    # a cover's picture fills its room, at no scale in particular
            return max(span_w / (avail_w - 4), span_h / (avail_h - 4)) / self.mm_per_unit
        feet = self.units == "ft" or (self.units == "in" and self.architectural)
        if "scale" in s:
            paper, real = _scale(s["scale"])
            self.ratio = real / paper
            self.scale_label = next((name for p, r, name in IMPERIAL_SCALES if feet and p * real == r * paper), f"{paper}:{real}")
            return real / paper / self.mm_per_unit
        # The least room the dimension rows need, whatever the scale; what they really take is
        # checked once they are drawn.
        rows = {side: FIRST_ROW_MM + (n - 1) * ROW_MM + (0 if not self.tagged else 4 if side in ("top", "bottom") else 7)
                for side, n in self.row_counts.items() if n}
        scales = IMPERIAL_SCALES if feet else [(p, r, f"{p}:{r}") for p, r in _SCALES]
        for k, (paper, real, label) in enumerate(scales):
            if (k >= self.first_scale and span_w * paper / real + rows.get("left", 0) + rows.get("right", 0) <= avail_w
                    and span_h * paper / real + rows.get("top", 0) + rows.get("bottom", 0) <= avail_h):
                self.scale_index, self.scale_label, self.ratio = k, label, real / paper
                return real / paper / self.mm_per_unit
        raise RecipeError(f"the drawing is too big for a {_sheet_name(s)} sheet at any "
                          "standard scale; give \"scale\" yourself")

    def _draw_sheet(self, s: dict, f: float, th: float) -> list:
        """The paper, its frame and the title block, in drawing units, around the drawing."""
        from .draw import _extents, _sheet_name

        if abs(th / f - self.on_paper) > 1e-9 * self.on_paper:         # the recipe named a text height
            self.layout = self.plan_sheet(s, th / f)
        page = self.layout
        (w, h), (left, low, right, high) = page.paper, page.area
        if self.words_only:
            x0, y0 = 0.0, 0.0
        else:
            box = _extents(self._everything()) or (0.0, 0.0, 0.0, 0.0)
            room = (right - left - 2 * _AIR) * f, (high - low - 2 * _AIR) * f
            self.overflow = (box[2] - box[0] > room[0] + 1e-9 * f or box[3] - box[1] > room[1] + 1e-9 * f)
            # Short of air is not yet over the edge.
            spare = 2 * (_AIR - 2) * f
            self.fill = max((box[k + 2] - box[k]) / room[k] for k in (0, 1))
            self.fits = box[2] - box[0] <= room[0] + spare and box[3] - box[1] <= room[1] + spare
            if not self.fits and self.scale_index is None and not page.band:
                self.warnings.append(f"At {self.scale_label} the drawing doesn't fit a {self.sheet_label} sheet: leave \"scale\" "
                                     "out to have one chosen, or use a larger \"size\".")
            x0 = (box[0] + box[2]) / 2 - (left + right) / 2 * f
            y0 = (box[1] + box[3]) / 2 - (low + high) / 2 * f
        if page.short:
            self.warnings.append(f"The tables don't fit a {self.sheet_label} sheet: use a larger \"size\", or share them out "
                                 "over two sheets.")

        def P(u, v):     # paper millimetres from the paper's corner → drawing units
            return (x0 + u * f, y0 + v * f)

        self.on_sheet = P
        self.sheet_box = (*P(0, 0), *P(w, h))
        self.frame = (*P(MARGIN_MM, MARGIN_MM), *P(w - MARGIN_MM, h - MARGIN_MM))
        self.scale_bar_at = P(*page.bar)
        made = self.draw_frame(P, w, h, f)
        name = _sheet_name(s).split()[0].replace("_", " ")
        draw = self.draw_strip if self.is_strip(s) else self.draw_title_block
        return made + draw(s, P, f, name, self.scale_label or "")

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
        return 0.0, sum(height for _, height, _ in self._block_rows(s, "1:1", "A3"))

    def _given(self, s: dict, key: str, default: Any = "") -> str:
        from .draw import _clean

        return _clean(str(s.get(key, default) or ""))

    def _date(self, s: dict) -> str:
        today = datetime.date.today()
        return self._given(s, "date", f"{today:%Y-%m-%d}" if self.units not in ("in", "ft") else f"{today:%m/%d/%Y}")

    def _measured_in(self) -> str:
        return {"in": "INCHES", "ft": "FEET AND INCHES", "m": "METRES", "cm": "CENTIMETRES"}.get(self.units, "MILLIMETRES")

    def _block_rows(self, s: dict, scale: str, sheet: str) -> list[tuple[list, float, float]]:
        """A corner block's rows from the bottom: ((label, value, share of the width), …), height, text size."""
        def given(key: str) -> str:
            return self._given(s, key)

        bottom = [("SCALE", scale, 30), ("SIZE", sheet, 18), ("DATE", self._date(s), 26), ("DRAWN BY", given("drawn_by"), 30),
                  ("CHECKED BY", given("checked_by"), 28), ("DRAWING NO.", given("number"), 36), ("REV", given("revision"), 14),
                  ("SHEET", given("page").upper(), 22)]
        middle = [c for c in (("MATERIAL", given("material"), 50), ("FINISH", given("finish"), 40),
                              ("TOLERANCES", given("tolerances"), 45), ("PROJECT", given("project"), 50),
                              ("ADDRESS", given("address").replace("\n", ", "), 60),
                              ("DIMENSIONS IN", "" if self.words_only else self._measured_in(), 36)) if c[1]]
        top = [("TITLE", given("title") or self.name, 120), ("COMPANY", given("company"), 60)]
        half = math.ceil(len(middle) / 2) if len(middle) > 4 else len(middle)
        parts = [part for part in (middle[half:], middle[:half]) if part]
        return [(bottom, 10.5, 2.8), *((part, 10.5, 2.8) for part in parts), (top, 15.0, 5.0)]

    def draw_title_block(self, s: dict, P, f: float, sheet: str, scale: str) -> list:
        """The title block in the lower right corner. Only what is known gets a box."""
        rows = self._block_rows(s, scale, sheet)
        tall = sum(height for _, height, _ in rows)
        frame, thin = {"layer": self._layer("BORDER")}, {"layer": self._layer("BORDER"), "lineweight": 18}
        bx, y = self.layout.paper[0] - MARGIN_MM - TITLE_W_MM, MARGIN_MM
        made = [self.msp.add_lwpolyline([P(bx, y), P(bx + TITLE_W_MM, y), P(bx + TITLE_W_MM, y + tall), P(bx, y + tall)],
                                        close=True, dxfattribs=frame)]
        for row, (cells, height, size) in enumerate(rows):
            cells = [c for c in cells if c[1]]
            whole, x = sum(c[2] for c in cells), bx
            for k, (label, value, share) in enumerate(cells):
                cw = TITLE_W_MM * share / whole
                if k:
                    made.append(self.msp.add_line(P(x, y), P(x, y + height), dxfattribs=thin))
                made.append(self._title_text(label, P(x + 1.5, y + height - 1.3), 1.6 * f, "top_left"))
                bold = label in ("TITLE", "DRAWING NO.")
                value_h, lines = self._fit(value, cw - 3, 3.5 if label == "COMPANY" else size, bold=bold)
                made.append(self._title_text(lines[0], P(x + 1.5, y + (2.2 if height < 12 else 3.4)), value_h * f, "left", bold))
                x += cw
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
                 [("SCALE", scale), ("SIZE", sheet)], [("DIMENSIONS IN", "" if self.words_only else self._measured_in())]]
        bottom = [tall("TITLE", given("title") or self.name, 4.6, 3)]
        bottom += [(10 * k, [(label, value, 1, 2.8 * k, 1, False) for label, value in pair if value])
                   for pair in pairs if any(value for _, value in pair)]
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
            (x, y), width = _xy(s, "at"), 110 * f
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

    def _late_table(self, s: dict, th: float, f: float) -> list:
        from .draw import _xy

        if "at" not in s and self.layout is not None:
            return [e for i, table, x, y in self.layout.tables if i == self._step_of(s)
                    for e in self._draw_table(table, *self.on_sheet(x, y), f)]
        table = self.table_plan(s, SMALL_MM * th / f, math.inf)
        if "at" in s:
            x, y = _xy(s, "at")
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
        from .draw import _xy

        r = 8 * f
        if "at" in s:
            x, y = _xy(s, "at")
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
        from .draw import _xy

        size = 12 * f                                # each of its four parts: a round number near 12 mm
        ten = 10 ** math.floor(math.log10(size))
        step = min((m * ten for m in (1, 2, 2.5, 5, 10)), key=lambda v: abs(math.log(v / size)))
        height = 1.8 * f
        unit = {"ft": "'", "in": "\""}.get(self.units, f" {self.units}")
        shown, label = step, unit
        if self.units == "mm" and step >= 250:                  # people read plans in metres
            shown, label = step / 1000, " m"
        if "at" in s:
            x, y = _xy(s, "at")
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
