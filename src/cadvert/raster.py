"""A drawing as a picture: the 2D view's lines and fills (``draw.drawing_preview``) as a PNG.

The model that makes a drawing is shown this after every ``make_drawing``, so it can catch what
numbers don't tell it: a label on a line, a door that opens into a bed, an empty half of a sheet.

Requires Pillow, which ezdxf's drawing add-on needs too.
"""

from __future__ import annotations

import io

_OVERSAMPLE = 2


def drawing_png(preview: dict, max_px: int = 1500, margin: int = 16) -> bytes:
    """Dark lines on white, pen widths as they print, with the longer side ``max_px`` at most."""
    from PIL import Image, ImageChops, ImageDraw

    x0, y0, x1, y1 = preview["bounds"]
    w, h = max(x1 - x0, 1e-9), max(y1 - y0, 1e-9)
    k = _OVERSAMPLE
    scale = (max_px - 2 * margin) * k / max(w, h)
    size = (max(round(w * scale), k) + 2 * margin * k, max(round(h * scale), k) + 2 * margin * k)
    image = Image.new("RGB", size, "white")
    canvas = ImageDraw.Draw(image)

    def pixels(flat: list[float]) -> list[tuple[float, float]]:
        return [((flat[i] - x0) * scale + margin * k, size[1] - margin * k - (flat[i + 1] - y0) * scale)
                for i in range(0, len(flat) - 1, 2)]

    for fill in preview["fills"]:
        rings = [pixels(ring) for ring in fill["p"]]
        xs, ys = [p[0] for r in rings for p in r], [p[1] for r in rings for p in r]
        left, top = int(min(xs)), int(min(ys))
        box = (int(max(xs)) - left + 2, int(max(ys)) - top + 2)
        mask = Image.new("1", box)
        for ring in rings:                   # even-odd: a ring inside another is a hole
            one = Image.new("1", box)
            ImageDraw.Draw(one).polygon([(x - left, y - top) for x, y in ring], fill=1)
            mask = ImageChops.logical_xor(mask, one)
        image.paste(_ink(fill["c"]), (left, top), mask)
    for stroke in preview["strokes"]:
        width = max(1, round(min(max(stroke["w"] * 4, 0.8), 3.2) * k))
        for line in stroke["p"]:
            points = pixels(line)
            canvas.line(points, fill=_ink(stroke["c"]), width=width, joint="curve")

    image = image.resize((size[0] // k, size[1] // k), Image.Resampling.LANCZOS)
    out = io.BytesIO()
    image.quantize(64).save(out, "PNG", optimize=True)
    return out.getvalue()


def _ink(color: str) -> tuple[int, int, int]:
    """A drawing colour on white paper: white is black, and pale colours are darkened."""
    if color == "#ffffff":
        return 0, 0, 0
    r, g, b = (int(color[i:i + 2], 16) for i in (1, 3, 5))
    light = (0.299 * r + 0.587 * g + 0.114 * b) / 255
    if light > 0.6:
        r, g, b = (round(c * 0.6 / light) for c in (r, g, b))
    return r, g, b
