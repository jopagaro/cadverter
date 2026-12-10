"""Drawings as PDF: a file any reader accepts, true to scale, with the sheets' names and words."""
import re
import zlib

import pytest

pytest.importorskip("ezdxf")

from cadvert.draw import build_drawing, drawing_preview  # noqa: E402
from cadvert.pdf import drawing_pdf, page  # noqa: E402

MM = 72 / 25.4
PLATE = {"op": "rect", "corner": [0, 0], "size": [120, 80]}


def preview(*steps, **recipe):
    d = build_drawing({**recipe, "steps": list(steps)})
    found = drawing_preview(d.doc)
    if d.sheet_box:
        found["sheet"] = {"box": list(d.sheet_box), "mm": d.paper[0]}
    return found


class Reader:
    """Reads a file the strict way: by the table at its end, trusting nothing else."""

    def __init__(self, data: bytes):
        assert data.startswith(b"%PDF-1.4\n") and data.endswith(b"%%EOF\n")
        table = int(re.search(rb"startxref\n(\d+)\n%%EOF\n$", data).group(1))
        head = re.match(rb"xref\n0 (\d+)\n0000000000 65535 f \n", data[table:])
        rows = data[table + head.end():][:20 * (int(head.group(1)) - 1)]
        self.objects = {}
        for number in range(1, int(head.group(1))):
            row = rows[20 * (number - 1):20 * number]
            assert re.fullmatch(rb"\d{10} 00000 n \n", row)
            start = int(row[:10])
            assert data[start:].startswith(b"%d 0 obj\n" % number)
            self.objects[number] = self._body(data, start + len(b"%d 0 obj\n" % number))
        self.trailer = data[data.rindex(b"trailer"):].decode("ascii")
        self.root = self.ref(self.trailer, "Root")
        self.info = self.ref(self.trailer, "Info")
        for body, _ in self.objects.values():                  # nothing points at what isn't there
            assert all(int(n) in self.objects for n in re.findall(r"(\d+) 0 R", body))

    @staticmethod
    def _body(data, start):
        stream = re.match(rb"<<[^\n]*/Length (\d+) >>\nstream\n", data[start:start + 200])
        if not stream:
            return data[start:data.index(b"\nendobj\n", start)].decode("ascii"), None
        end = start + stream.end() + int(stream.group(1))
        assert data[end:].startswith(b"\nendstream\nendobj\n")
        return stream.group().decode("ascii"), zlib.decompress(data[start + stream.end():end])

    def ref(self, body, key):
        return self.objects[int(re.search(rf"/{key} (\d+) 0 R", body).group(1))][0]

    def pages(self):
        kids = re.search(r"/Kids \[([^]]*)\]", self.ref(self.root, "Pages")).group(1)
        return [self.objects[int(n)][0] for n in re.findall(r"(\d+) 0 R", kids)]

    def content(self, body):
        return self.objects[int(re.search(r"/Contents (\d+) 0 R", body).group(1))][1].decode("ascii")

    @staticmethod
    def size(body):
        return tuple(float(v) / MM for v in re.search(r"/MediaBox \[0 0 (\S+) (\S+)\]", body).groups())


def text(hexed):
    return bytes.fromhex(hexed)[2:].decode("utf-16-be")


def lines(content):
    """Every line drawn: its points in millimetres, and its pen."""
    found, pen = [], None
    for row in content.split("\n"):
        if row.endswith(" w"):
            pen = float(row.split()[-2]) / MM
        elif row.endswith(" S"):
            found.append((pen, [(float(x) / MM, float(y) / MM) for x, y in re.findall(r"(\S+) (\S+) [ml]", row)]))
    return found


def test_a_sheet_is_a_page_of_its_paper_drawn_to_scale():
    one = preview({"op": "rect", "id": "r", "corner": [0, 0], "size": [1200, 800]}, {"op": "sheet", "size": "A3", "scale": "1:10"})
    read = Reader(drawing_pdf([page(one, "A-101", "PLAN")]))
    body, = read.pages()
    assert read.size(body) == pytest.approx((420, 297), abs=0.01)
    rect = next(pts for pen, pts in lines(read.content(body)) if pen == pytest.approx(0.5, abs=.01) and len(pts) == 4
                and abs(max(x for x, _ in pts) - min(x for x, _ in pts) - 120) < .05)
    assert max(y for _, y in rect) - min(y for _, y in rect) == pytest.approx(80, abs=.05)


def test_the_edge_of_the_paper_is_the_edge_of_the_page():
    one = preview(PLATE, {"op": "sheet", "size": "A4"})
    read = Reader(drawing_pdf([page(one)]))
    for _, pts in lines(read.content(read.pages()[0])):
        assert not all(min(abs(x), abs(x - 297)) < .1 and min(abs(y), abs(y - 210)) < .1 for x, y in pts)


@pytest.mark.parametrize("size,units,paper,scale", [
    ((120, 80), "mm", (297, 210), 1),                          # full size on the smallest paper it fits
    ((80, 250), "mm", (210, 297), 1),                          # upright
    ((390, 100), "mm", (420, 297), 1),
    ((9000, 7000), "mm", (420, 297), 1 / 50),                  # too large for any: a standard scale
    ((8, 5), "in", (279.4, 215.9), 25.4),
    ((40, 30), "ft", (431.8, 279.4), 304.8 / 48),              # 1/4" = 1'-0"
])
def test_a_drawing_without_a_sheet_gets_a_page_it_fits(size, units, paper, scale):
    one = page(preview({"op": "rect", "corner": [5, 5], "size": list(size)}, units=units))
    assert one.size == pytest.approx(paper)
    assert one.scale == pytest.approx(scale)
    (x0, y0, x1, y1), (ox, oy) = one.preview["bounds"], one.origin
    assert ox < x0 and oy < y0 and (x1 - ox) * one.scale < paper[0] and (y1 - oy) * one.scale < paper[1]


def test_nothing_and_next_to_nothing_still_make_a_page():
    empty = {"units": "mm", "bounds": [0, 0, 1, 1], "strokes": [], "fills": []}
    dot = {"units": "mm", "bounds": [5, 5, 5, 5], "strokes": [{"c": "#ffffff", "w": 0.25, "p": [[5, 5, 5, 5]]}], "fills": []}
    assert len(Reader(drawing_pdf([page(empty), page(dot)])).pages()) == 2


def test_white_is_printed_black_and_fills_keep_their_holes():
    one = preview({**PLATE, "hatch": {"pattern": "solid", "color": 7}, "holes": [{"op": "circle", "center": [60, 40], "diameter": 20}], "color": 7})
    read = Reader(drawing_pdf([page(one)]))
    content = read.content(read.pages()[0])
    assert "\n0 0 0 RG " in content and "\n0 0 0 rg\n" in content
    assert "1 1 1 RG" not in content and "1 1 1 rg" not in content
    assert [row.count(" m ") for row in content.split("\n") if row.endswith(" f*")] == [2]       # the hole in the same path


def test_the_sheets_are_named_for_the_reader():
    plate = preview(PLATE)
    read = Reader(drawing_pdf([page(plate, "A-101", "GROUND FLOOR PLAN"), page(plate, "A-201", "ANSICHT SÜD")], "Lakeside cabin"))
    labels = re.search(r"/PageLabels << /Nums \[(.*?)\] >>", read.root).group(1)
    assert [text(h) for h in re.findall(r"/P <(\w+)>", labels)] == ["A-101", "A-201"]
    top = read.ref(read.root, "Outlines")
    first, last = read.ref(top, "First"), read.ref(top, "Last")
    assert [text(re.search(r"/Title <(\w+)>", b).group(1)) for b in (first, last)] == ["A-101  GROUND FLOOR PLAN", "A-201  ANSICHT SÜD"]
    assert text(re.search(r"/Title <(\w+)>", read.info).group(1)) == "Lakeside cabin"


def test_words_can_be_searched_where_they_stand():
    one = preview(PLATE, {"op": "text", "at": [10, 20], "text": "Ø8 H7 THRU", "height": 5},
                  {"op": "text", "at": [10, 50], "text": "ПЛАН", "height": 5})
    assert [t[0] for t in one["texts"]] == ["Ø8 H7 THRU", "ПЛАН"]
    read = Reader(drawing_pdf([page(one)]))
    body, = read.pages()
    content = read.content(body)
    shown = re.findall(r"/(F\d) (\S+) Tf (\S+) Tz 1.00000 0.00000 -0.00000 1.00000 (\S+) (\S+) Tm <(\w+)> Tj", content)
    assert "BT 3 Tr" in content                                             # there, and not seen
    western = next(s for s in shown if s[0] == "F0")
    assert bytes.fromhex(western[5]).decode("cp1252") == "Ø8 H7 THRU"
    scale = 1.0
    assert float(western[3]) / MM == pytest.approx((10 - page(one).origin[0]) * scale, abs=.3)
    # As long as the words on the drawing.
    size, stretch = float(western[1]), float(western[2])
    wide = next(t for t in one["texts"] if t[0].startswith("Ø"))[3]
    assert len("Ø8 H7 THRU") * .6 * size * stretch / 100 / MM == pytest.approx(wide, rel=.01)
    # Letters outside the usual ones say what they are in a table of their own.
    other = next(s for s in shown if s[0] == "F1")
    fonts = read.ref(body, "Font")
    cmap = read.objects[int(re.search(r"/ToUnicode (\d+) 0 R", read.ref(fonts, "F1")).group(1))][1].decode()
    table = {int(a, 16): bytes.fromhex(b).decode("utf-16-be") for a, b in re.findall(r"<(\w\w)> <(\w{4,})>", cmap)}
    assert "".join(table[c] for c in bytes.fromhex(other[5])) == "ПЛАН"


def test_turned_words_are_turned():
    one = preview(PLATE, {"op": "dimension", "from": [0, 0], "to": [0, 80], "side": "left"})
    words, x, y, w, h, angle = one["texts"][0]
    assert (words, angle) == ("80", 90.0)
    read = Reader(drawing_pdf([page(one)]))
    assert re.search(r"Tz 0.00000 1.00000 -1.00000 0.00000 ", read.content(read.pages()[0]))


def test_a_reference_to_a_sheet_can_be_clicked():
    plan = preview(PLATE, {"op": "text", "at": [10, 20], "text": "SEE A-501", "height": 5}, {"op": "text", "at": [10, 40], "text": "3", "height": 5})
    detail = preview(PLATE)
    read = Reader(drawing_pdf([page(plan, "A-101", "PLAN"), page(detail, "A-501", "DETAIL"), page(detail, "3", "MORE")]))
    plan_page, detail_page, _ = read.pages()
    link, = re.findall(r"(\d+) 0 R", re.search(r"/Annots \[([^]]*)\]", plan_page).group(1))
    target = int(re.search(r"/Dest \[(\d+) 0 R /Fit\]", read.objects[int(link)][0]).group(1))
    assert read.objects[target][0] == detail_page
    assert "/Annots" not in detail_page


def test_there_must_be_a_page():
    with pytest.raises(ValueError):
        drawing_pdf([])


def test_limits_stand_one_above_the_other_on_the_page():
    size = {"op": "dimension", "from": [0, 0], "to": [120, 0], "side": "bottom"}
    read = Reader(drawing_pdf([page(preview(PLATE, {**size, "tolerance": [0.1, 0]}))]))
    shown = re.findall(r"/F0 (\S+) Tf \S+ Tz 1.00000 0.00000 -0.00000 1.00000 (\S+) (\S+) Tm <(\w+)> Tj", read.content(read.pages()[0]))
    words = {bytes.fromhex(t).decode("cp1252"): (float(height), float(y)) for height, _, y, t in shown}
    assert words["+0.1"][1] > words["0"][1] and words["+0.1"][0] < words["120"][0]
