"""Drawings as a PDF to print or send: every line and letter sharp at any size, one page a sheet.

Written out directly from the 2D view's data (``draw.drawing_preview``), so it needs no PDF
library. A drawing on a sheet gets a page of exactly that paper, with the pens the drawing names;
one without a sheet gets a standard page it fits on, at full size if it can. The letters are drawn
as shapes, as CAD programs do, with the same words lying over them unseen: they can be searched,
selected and copied, and a sheet number that a drawing refers to can be clicked.

    data = drawing_pdf([page(preview, "A-101", "GROUND FLOOR PLAN"), …], title="Lakeside cabin")
"""

from __future__ import annotations

import datetime
import hashlib
import math
import re
import zlib
from dataclasses import dataclass

from .raster import _ink

_MM = 72 / 25.4            # points in a millimetre
_MARGIN_MM = 10.0          # round a drawing that brings no sheet of its own
_HAIRLINE_MM = 0.09        # the thinnest line a printer still shows
_REDUCED = {"iso": "A3", "ansi": "ANSI_B"}     # the paper for what has to be drawn smaller
_PAPERS = {"iso": ("A4", "A3", "A2", "A1", "A0"), "ansi": ("ANSI_A", "ANSI_B", "ANSI_C", "ANSI_D", "ANSI_E")}
# The unseen words are in Courier, every letter of which is this wide, so they can be stretched to
# the exact length of the words on the drawing.
_COURIER = 0.6
_CAP = 0.716               # a capital's height in Arial, next to the size of the type


@dataclass
class Page:
    """One page: what is drawn on it, and the paper."""
    preview: dict
    label: str                                 # the sheet's number, shown by PDF readers as the page's
    title: str
    size: tuple[float, float]                  # the paper, in millimetres
    origin: tuple[float, float]                # its lower left corner on the drawing
    scale: float                               # millimetres of paper to a drawing unit


def page(preview: dict, label: str = "", title: str = "") -> Page:
    """A drawing as a page: its own sheet (``preview["sheet"]``: the paper's "box" on the drawing
    and its width in "mm"), or the smallest standard page it fits."""
    sheet = preview.get("sheet")
    if sheet:
        x0, y0, x1, y1 = sheet["box"]
        scale = sheet["mm"] / (x1 - x0)
        return Page(preview, label, title, (sheet["mm"], (y1 - y0) * scale), (x0, y0), scale)
    x0, y0, x1, y1 = preview["bounds"]
    (w, h), scale = _paper(x1 - x0, y1 - y0, preview.get("units", "mm"))
    middle = (x0 + x1) / 2, (y0 + y1) / 2
    return Page(preview, label, title, (w, h), (middle[0] - w / 2 / scale, middle[1] - h / 2 / scale), scale)


def _paper(wide: float, high: float, units: str) -> tuple[tuple[float, float], float]:
    """The page for a drawing of a size, and the millimetres on it of one drawing unit: full size
    where a standard page is large enough, otherwise a standard scale on a page people can print."""
    from .draw import _SCALES, _SHEETS, _UNITS
    from .drafting import IMPERIAL_SCALES

    mm = _UNITS.get(units, (4, 1.0))[1]
    kind = "ansi" if units in ("in", "ft") else "iso"

    def turned(name: str) -> tuple[float, float]:
        w, h = _SHEETS[name]
        return (w, h) if wide >= high else (h, w)

    def fits(paper: tuple[float, float], scale: float) -> bool:
        return all(size * scale <= room - 2 * _MARGIN_MM for size, room in ((wide, paper[0]), (high, paper[1])))

    for name in _PAPERS[kind]:
        if fits(turned(name), mm):
            return turned(name), mm
    paper = turned(_REDUCED[kind])
    for part, whole, *_ in IMPERIAL_SCALES if units == "ft" else _SCALES:
        if fits(paper, mm * part / whole):
            return paper, mm * part / whole
    return paper, min((room - 2 * _MARGIN_MM) / size for size, room in ((wide, paper[0]), (high, paper[1])) if size > 0)


def drawing_pdf(pages: list[Page], title: str = "") -> bytes:
    """The pages as a PDF file, with bookmarks and page numbers from their labels and titles."""
    if not pages:
        raise ValueError("a PDF needs at least one page")
    out, words = _File(), _Words()
    root, tree, info = out.reserve(), out.reserve(), out.reserve()
    sheets = [out.reserve() for _ in pages]
    fonts = out.reserve()

    for k, one in enumerate(pages):
        content = out.add(b"", _drawn(one) + _written(one, words))
        links = [out.add(f"<< /Type /Annot /Subtype /Link /Rect [{_nums(box)}] /Border [0 0 0] /H /I "
                         f"/Dest [{sheets[to]} 0 R /Fit] >>") for box, to in _links(one, k, pages)]
        size = _nums((one.size[0] * _MM, one.size[1] * _MM))
        out.put(sheets[k], f"<< /Type /Page /Parent {tree} 0 R /MediaBox [0 0 {size}] /Resources << /Font {fonts} 0 R >> "
                           f"/Contents {content} 0 R" + (f" /Annots [{' '.join(f'{n} 0 R' for n in links)}]" if links else "") + " >>")

    out.put(fonts, words.resources(out))
    out.put(tree, f"<< /Type /Pages /Count {len(pages)} /Kids [{' '.join(f'{n} 0 R' for n in sheets)}] >>")
    extra = ""
    if any(p.label for p in pages):
        extra += " /PageLabels << /Nums [" + " ".join(f"{k} << /P {_string(p.label or str(k + 1))} >>" for k, p in enumerate(pages)) + "] >>"
    if len(pages) > 1:
        marks, top = [out.reserve() for _ in pages], out.reserve()
        for k, one in enumerate(pages):
            beside = (f" /Prev {marks[k - 1]} 0 R" if k else "") + (f" /Next {marks[k + 1]} 0 R" if k + 1 < len(pages) else "")
            name = f"{one.label}  {one.title}".strip() or f"Page {k + 1}"
            out.put(marks[k], f"<< /Title {_string(name)} /Parent {top} 0 R{beside} /Dest [{sheets[k]} 0 R /Fit] >>")
        out.put(top, f"<< /Type /Outlines /First {marks[0]} 0 R /Last {marks[-1]} 0 R /Count {len(pages)} >>")
        extra += f" /Outlines {top} 0 R /PageMode /UseOutlines"
    out.put(root, f"<< /Type /Catalog /Pages {tree} 0 R{extra} /ViewerPreferences << /DisplayDocTitle true >> >>")
    now = datetime.datetime.now(datetime.timezone.utc)
    out.put(info, f"<< /Title {_string(title or pages[0].title or 'Drawing')} /Creator (CADVERT) /Producer (CADVERT) "
                  f"/CreationDate (D:{now:%Y%m%d%H%M%S}Z) >>")
    return out.finish(root, info)


# ── what is on a page ─────────────────────────────────────────────────────────

def _drawn(one: Page) -> bytes:
    """The fills, then the lines, as PDF drawing operators."""
    x0, y0 = one.origin
    k = one.scale * _MM

    def path(flat: list[float], close: bool) -> str:
        n = len(flat) - 1
        pts = [f"{(flat[i] - x0) * k:.2f} {(flat[i + 1] - y0) * k:.2f}" for i in range(0, n, 2)]
        if len(pts) > 2 and pts[0] == pts[-1]:
            pts.pop()
            close = True
        return f"{pts[0]} m {' l '.join(pts[1:])} l{' h' if close else ''}" if len(pts) > 1 else ""

    parts, color = ["1 J 1 j"], None
    for fill in one.preview["fills"]:
        ink = _rgb(fill["c"])
        if ink != color:
            parts.append(f"{ink} rg")
            color = ink
        parts.append(" ".join(path(ring, True) for ring in fill["p"]) + " f*")       # even-odd: a ring in another is a hole
    # The edge of the paper, which a drawing shows as a line, is here the edge of the page.
    x1, y1 = x0 + one.size[0] / one.scale, y0 + one.size[1] / one.scale
    near = max(one.size) / one.scale * 1e-4
    for stroke in one.preview["strokes"]:
        lines = [line for line in stroke["p"] if len(line) >= 4 and not _on_edge(line, (x0, y0, x1, y1), near)]
        if lines:
            parts.append(f"{_rgb(stroke['c'])} RG {max(stroke['w'], _HAIRLINE_MM) * _MM:.3f} w")
            parts += [f"{path(line, False)} S" for line in lines]
    return "\n".join(parts).encode("ascii")


def _on_edge(line: list[float], box: tuple, near: float) -> bool:
    x0, y0, x1, y1 = box
    return all(min(abs(x - x0), abs(x - x1)) < near and min(abs(y - y0), abs(y - y1)) < near for x, y in zip(line[0::2], line[1::2]))


def _rgb(color: str) -> str:
    return " ".join(f"{c / 255:.3g}" for c in _ink(color))


def _written(one: Page, words: _Words) -> bytes:
    """The words of the drawing, unseen, over the shapes of their letters."""
    parts = [b"\nBT 3 Tr"]
    for text, x, y, w, h, angle in one.preview.get("texts") or []:
        size, wide = h * one.scale * _MM / _CAP, w * one.scale * _MM
        if size < 0.5 or wide <= 0:
            continue
        font, code = words.encode(text)
        c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        at = (x - one.origin[0]) * one.scale * _MM, (y - one.origin[1]) * one.scale * _MM
        stretch = 100 * wide / (len(text) * _COURIER * size)
        parts.append(f"/{font} {size:.2f} Tf {stretch:.1f} Tz {c:.5f} {s:.5f} {-s:.5f} {c:.5f} {at[0]:.2f} {at[1]:.2f} Tm".encode()
                     + b" <" + code.hex().encode() + b"> Tj")
    return b"\n".join([*parts, b"ET"]) if len(parts) > 1 else b""


def _links(one: Page, here: int, pages: list[Page]) -> list[tuple[tuple, int]]:
    """Where a page names another one: its number ("A-501", "SEE SHEET 3") or its title."""
    numbers = {p.label.upper(): k for k, p in enumerate(pages) if p.label and k != here}
    titles = {p.title.upper(): k for k, p in enumerate(pages) if len(p.title) > 2 and k != here}
    found = []
    for text, x, y, w, h, angle in one.preview.get("texts") or []:
        said = " ".join(text.upper().split())
        to = titles.get(said)
        if to is None:
            # A bare "3" is a size more often than a sheet.
            named = re.findall(r"[A-Z]{1,3}-?\d[\w.-]*\w|(?<=SHEET )\d+|(?<=DRAWING )\d+", said)
            to = next((numbers[n] for n in named if n in numbers), None)
        if to is None:
            continue
        corners = [(0, 0), (w, 0), (w, h), (0, h)]
        c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        xs = [(x + u * c - v * s - one.origin[0]) * one.scale * _MM for u, v in corners]
        ys = [(y + u * s + v * c - one.origin[1]) * one.scale * _MM for u, v in corners]
        found.append(((min(xs) - 2, min(ys) - 2, max(xs) + 2, max(ys) + 2), to))
    return found


class _Words:
    """The fonts of the unseen words. Western text is in the encoding every reader knows; other
    letters get codes of their own in further fonts, with a table that says which they are."""

    def __init__(self):
        self.western = False
        self.others: list[dict[str, int]] = []           # letter → code, for each further font

    def encode(self, text: str) -> tuple[str, bytes]:
        try:
            code = text.encode("cp1252")
            self.western = True
            return "F0", code
        except UnicodeEncodeError:
            pass
        letters = set(text)
        if not self.others or len(self.others[-1]) + len(letters - set(self.others[-1])) > 250:
            self.others.append({})
        table = self.others[-1]
        for ch in text:
            if ch not in table and len(table) < 250:
                table[ch] = len(table) + 1
        return f"F{len(self.others)}", bytes(table.get(ch, 1) for ch in text)

    def resources(self, out: _File) -> str:
        fonts = []
        if self.western or not self.others:
            fonts.append(("F0", out.add("<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>")))
        for k, table in enumerate(self.others, start=1):
            rows = [f"<{code:02x}> <{ch.encode('utf-16-be').hex()}>" for ch, code in table.items()]
            blocks = "\n".join(f"{len(rows[n:n + 100])} beginbfchar\n" + "\n".join(rows[n:n + 100]) + "\nendbfchar"
                               for n in range(0, len(rows), 100))
            cmap = out.add(b"", ("/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n/CIDSystemInfo << /Registry (Adobe) "
                                 "/Ordering (UCS) /Supplement 0 >> def\n/CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n"
                                 f"1 begincodespacerange\n<00> <ff>\nendcodespacerange\n{blocks}\nendcmap\n"
                                 "CMapName currentdict /CMap defineresource pop\nend\nend").encode("ascii"))
            about = out.add("<< /Type /FontDescriptor /FontName /Courier /Flags 33 /FontBBox [-23 -250 715 805] /ItalicAngle 0 "
                            "/Ascent 629 /Descent -157 /CapHeight 562 /StemV 51 >>")
            fonts.append((f"F{k}", out.add(f"<< /Type /Font /Subtype /Type1 /BaseFont /Courier /FirstChar 1 /LastChar {len(table)} "
                                           f"/Widths [{' '.join(['600'] * len(table))}] /FontDescriptor {about} 0 R "
                                           f"/ToUnicode {cmap} 0 R >>")))
        return "<< " + " ".join(f"/{name} {n} 0 R" for name, n in fonts) + " >>"


# ── the file ──────────────────────────────────────────────────────────────────

def _nums(values) -> str:
    return " ".join(f"{v:.2f}" for v in values)


def _string(text: str) -> str:
    """A text for a reader to show, in hexadecimal so that nothing in it needs escaping."""
    return "<" + (b"\xfe\xff" + text.encode("utf-16-be", "replace")).hex() + ">"


class _File:
    """Numbered objects, and the table at the end that says where each starts."""

    def __init__(self):
        self.objects: list[bytes] = []

    def reserve(self) -> int:
        self.objects.append(b"")
        return len(self.objects)

    def put(self, number: int, body: str | bytes) -> None:
        self.objects[number - 1] = body.encode("ascii") if isinstance(body, str) else body

    def add(self, body: str | bytes, stream: bytes | None = None) -> int:
        number = self.reserve()
        if stream is not None:
            packed = zlib.compress(stream)
            body = b"<< /Filter /FlateDecode /Length %d >>\nstream\n" % len(packed) + packed + b"\nendstream"
        self.put(number, body)
        return number

    def finish(self, root: int, info: int) -> bytes:
        out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        starts = []
        for number, body in enumerate(self.objects, start=1):
            starts.append(len(out))
            out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
        table, name = len(out), hashlib.sha256(bytes(out)).hexdigest()[:32]
        out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(starts) + 1)
        out += b"".join(b"%010d 00000 n \n" % start for start in starts)
        out += (f"trailer\n<< /Size {len(starts) + 1} /Root {root} 0 R /Info {info} 0 R /ID [<{name}> <{name}>] >>\n"
                f"startxref\n{table}\n%%EOF\n").encode("ascii")
        return bytes(out)
