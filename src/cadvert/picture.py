"""A part as a picture: the 3D view's mesh (``viewmesh``) from five sides and cut open, as a PNG.

The model that designs a part is shown this after every build, so it can catch what numbers
don't tell it: a lumpy body, a handle on the wrong side, a lid floating above its box. It is
drawn here rather than by VTK, which takes seconds to load and is mostly left out of the apps.

The renderer is a plain depth buffer in numpy, filled a row of a triangle at a time with every
triangle worked on together, which keeps a busy part to about a second.

Requires Pillow.
"""

from __future__ import annotations

import io
import math
import struct

import numpy as np

_OVERSAMPLE = 2
_PLAIN = (0.60, 0.67, 0.75)
_BACKGROUND = 255
_MARGIN = 0.07                  # of a view, kept clear around the part
_CHUNK = 4_000_000              # pixel samples worked on at once

# What each view is called, where the eye is, and which way is up.
_VIEWS = (
    ("FROM FRONT RIGHT, ABOVE", (0.62, -0.62, 0.48), (0, 0, 1)),
    ("FROM BACK LEFT, BELOW", (-0.62, 0.62, -0.48), (0, 0, 1)),
    ("FRONT (looking +Y)", (0, -1, 0), (0, 0, 1)),
    ("TOP (looking -Z)", (0, 0, 1), (0, 1, 0)),
    ("RIGHT (looking -X)", (1, 0, 0), (0, 0, 1)),
)
# The last view is cut open: what is kept, seen from where the rest was taken away.
_CUTS = {"x": ((1, 0, 0), (0, 0, 1), "-X"), "y": ((0, -1, 0), (0, 0, 1), "+Y"), "z": ((0, 0, 1), (0, 1, 0), "-Z")}
_CUT_FACE = np.array([0.86, 0.36, 0.22])    # mixed into the part's colour where it is cut through


def part_png(mesh: bytes, width: int = 1500, cut: tuple[str, float] | None = None, look: dict | None = None) -> bytes:
    """The part in a packed view mesh as one picture of six views: two from a corner above; three
    square-on below, and one cut open. *cut* is the axis the cut is square to and where on it, in
    millimetres, and makes that view one of the large ones; left out, the cut goes through the
    middle, along the part's longer side.

    *look* asks for a large view of its own: "from" a direction, the side the eye is on; "at" a point
    or the name of a component, to come closer to; "size", how many millimetres it then shows. With a
    cut and no "from", the cut is what is seen closer. ValueError if there is no such component."""
    from PIL import Image, ImageDraw

    part = _Mesh(mesh)
    big, small = (width // 2, int(width * 0.36)), (width // 4, int(width * 0.22))
    height = big[1] + small[1]
    sheet = Image.new("RGB", (width, height), "white")
    pen = ImageDraw.Draw(sheet)
    axis, where = cut or part.middle()
    eye, up, way = _CUTS[axis]
    views = [(*view, None, None) for view in _VIEWS]
    near = part.near(look) if look else None
    opened = (f"CUT OPEN at {axis.upper()} = {where:.4g} (looking {way})", eye, up, where * sum(eye), near if cut else None)
    if look and (look.get("from") or not cut):
        eye = np.array(look.get("from") or _VIEWS[0][1], dtype=float)
        steep = abs(eye[2]) > 0.999 * np.linalg.norm(eye)
        views[1] = ("FROM " + " ".join(f"{v:.3g}" for v in eye), eye, (0, 1, 0) if steep else (0, 0, 1), None, near)
        views = [views[1], opened, views[0], *views[2:]] if cut else [*views, opened]
    else:
        views.append(opened)
        if cut:
            views[1], views[-1] = views[-1], views[1]
    for k, (title, eye, up, keep, near) in enumerate(views):
        w, h = big if k < 2 else small
        x, y = (k * w, 0) if k < 2 else ((k - 2) * w, big[1])
        sheet.paste(Image.fromarray(part.view(eye, up, w, h, keep, near)), (x, y))
        pen.rectangle([x, y, x + w - 1, y + h - 1], outline=(205, 208, 212))
        _label(pen, x + 8, y + 6, title)
    sizes = " x ".join(f"{v:.4g}" for v in part.high - part.low)
    _label(pen, 8, big[1] - 18, f"Overall X x Y x Z: {sizes} mm")
    out = io.BytesIO()
    sheet.quantize(128).save(out, "PNG", optimize=True)
    return out.getvalue()


def _label(pen, x: int, y: int, text: str) -> None:
    left, top, right, bottom = pen.textbbox((x, y), text)
    pen.rectangle([left - 3, top - 2, right + 3, bottom + 2], fill="white")
    pen.text((x, y), text, fill=(60, 64, 70))


class _Mesh:
    def __init__(self, data: bytes):
        from .viewmesh import read_header

        header = read_header(data)
        at = 8 + struct.unpack_from("<I", data, 4)[0]

        def take(count: int, kind: str):
            nonlocal at
            a = np.frombuffer(data, dtype=kind, count=count, offset=at)
            at += a.nbytes
            return a

        self.points = take(3 * header["vertices"], "<f4").reshape(-1, 3).astype(np.float64)
        self.normals = take(3 * header["vertices"], "<f4").reshape(-1, 3).astype(np.float64)
        self.triangles = take(3 * header["triangles"], "<u4").reshape(-1, 3).astype(np.int64)
        faces = take(2 * header["faces"], "<u4").reshape(-1, 2)
        self.edge_points = take(3 * header["edge_points"], "<f4").reshape(-1, 3).astype(np.float64)
        self.segments = take(2 * header["edge_segments"], "<u4").reshape(-1, 2).astype(np.int64)
        self.low = self.points.min(axis=0) if len(self.points) else np.zeros(3)
        self.high = self.points.max(axis=0) if len(self.points) else np.ones(3)
        self.colors = np.tile(np.array(_PLAIN), (len(self.triangles), 1))
        self.piece = np.zeros(len(self.triangles), np.int64)        # which component each belongs to
        self.names = [c.get("name", "") for c in header.get("components") or []]
        for n, c in enumerate(header.get("components") or [], start=1):
            mine = faces[c["first"]:c["first"] + c["count"]]
            if len(mine):
                start, stop = int(mine[0, 0]), int(mine[-1].sum())
                self.colors[start:stop] = [int(c["color"][i:i + 2], 16) / 255 for i in (1, 3, 5)]
                self.piece[start:stop] = n

    def middle(self) -> tuple[str, float]:
        """Where a cut shows most: along the longer side, through the middle of the part or, in an
        assembly, of the biggest one, which a handle sticking out at one end doesn't move."""
        low, high = self.low, self.high
        biggest = 0.0
        for n in range(1, int(self.piece.max(initial=0)) + 1):
            points = self.points[self.triangles[self.piece == n]].reshape(-1, 3)
            if len(points) and np.prod(np.ptp(points, axis=0)) > biggest:
                low, high = points.min(axis=0), points.max(axis=0)
                biggest = np.prod(high - low)
        axis = 0 if high[1] - low[1] > (high[0] - low[0]) * 1.001 else 1
        return "xy"[axis], float(low[axis] + high[axis]) / 2

    def near(self, look: dict) -> tuple[np.ndarray, float] | None:
        """What *look* wants to see closer: its middle, and how much of it to show."""
        at, size = look.get("at"), look.get("size")
        whole = float(np.linalg.norm(self.high - self.low))
        if at is None:
            return ((self.low + self.high) / 2, float(size)) if size else None
        if not isinstance(at, str):
            return np.array(at, dtype=float), float(size or whole / 4)
        wanted = at.strip().lower()
        mine = [n for n, name in enumerate(self.names, start=1) if name.lower() == wanted] or \
            [n for n, name in enumerate(self.names, start=1) if name.lower().startswith(wanted)]
        points = self.points[self.triangles[self.piece == mine[0]]].reshape(-1, 3) if mine else ()
        if not len(points):
            raise ValueError(f"there is no part named {at!r} to look at" + (
                f"; there is {', '.join(dict.fromkeys(self.names))}" if self.names else ": give a point [x, y, z]"))
        low, high = points.min(axis=0), points.max(axis=0)
        return (low + high) / 2, float(size or 1.15 * np.linalg.norm(high - low))

    def view(self, eye, up, width: int, height: int, keep: float | None = None,
             near: tuple[np.ndarray, float] | None = None) -> np.ndarray:
        """One view as an image array, in perspective-free projection, filling its frame. With
        *keep*, everything nearer to the eye than that far along its direction is cut away; *near*
        is a point to come closer to and how much to show round it."""
        from PIL import Image

        w, h = width * _OVERSAMPLE, height * _OVERSAMPLE
        toward = np.array(eye, dtype=float) / np.linalg.norm(eye)
        right = np.cross(up, toward)
        right /= np.linalg.norm(right)
        turn = np.array([right, np.cross(toward, right), toward])

        flat = self.points @ turn.T
        if not len(flat):
            return np.full((height, width, 3), _BACKGROUND, np.uint8)
        low, high = flat.min(axis=0), flat.max(axis=0)
        span = np.maximum(high - low, 1e-9)
        scale = (1 - 2 * _MARGIN) * min(w / span[0], h / span[1])
        shift = np.array([w, h]) / 2 - scale * (low[:2] + high[:2]) / 2
        if near is not None:
            scale = min(w, h) / near[1]
            shift = np.array([w, h]) / 2 - scale * (turn @ near[0])[:2]

        def place(points: np.ndarray) -> np.ndarray:
            xy = points[:, :2] * scale + shift
            return np.column_stack([xy[:, 0], h - xy[:, 1], points[:, 2] * scale])

        corners = place(flat)[self.triangles]
        ceiling = np.inf if keep is None else (keep + 1e-5 * span.max()) * scale
        depth, owner = _fill(corners, w, h, ceiling)
        image = np.full((h * w, 3), _BACKGROUND / 255)
        seen = owner >= 0
        mine = owner[seen]

        # Light from over the viewer's left shoulder, with the normals blended across each triangle.
        ys, xs = np.divmod(np.flatnonzero(seen), w)
        weights = _weights(corners[mine], xs + 0.5, ys + 0.5)
        normals = np.einsum("ij,ijk->ik", np.clip(weights, 0, 1), self.normals[self.triangles[mine]]) @ turn.T
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        light = np.array([-0.35, 0.55, 0.76])
        shine = np.abs(normals @ (light / np.linalg.norm(light)))
        image[seen] = np.clip(self.colors[mine] * (0.38 + 0.72 * shine)[:, None] + 0.10 * shine[:, None] ** 12, 0, 1)

        if keep is not None:
            # Where the first surface behind the cut faces away, the cut went through solid.
            a, b, c = (corners[mine][:, k, :2] for k in range(3))
            solid = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]) > 0
            at = np.flatnonzero(seen)[solid]
            hatch = (at % w + at // w) % (7 * _OVERSAMPLE) < _OVERSAMPLE
            tint = 0.2 if self.piece.any() else 0.45
            face = (1 - tint) * self.colors[mine[solid]] + tint * _CUT_FACE
            image[at] = np.where(hatch[:, None], 0.62 * face, np.clip(1.12 * face, 0, 1))
            depth[at] = ceiling
            # An outline round each piece of it, so that two parts that meet can be told apart.
            piece = np.full(h * w, -1, dtype=np.int64)
            piece[at] = self.piece[mine[solid]]
            piece = piece.reshape(h, w)
            line = np.zeros((h, w), bool)
            for a, b in ((np.s_[:, 1:], np.s_[:, :-1]), (np.s_[1:], np.s_[:-1])):
                line[a] |= piece[a] != piece[b]
                line[b] |= piece[a] != piece[b]
            image[line.ravel()] = (0.16, 0.18, 0.21)

        self._ink_edges(image, depth, place(self.edge_points @ turn.T) if len(self.edge_points) else None, w, h, ceiling)
        full = Image.fromarray((image.reshape(h, w, 3) * 255).astype(np.uint8))
        return np.asarray(full.resize((width, height), Image.Resampling.LANCZOS))

    def _ink_edges(self, image: np.ndarray, depth: np.ndarray, points, w: int, h: int,
                   ceiling: float = np.inf) -> None:
        """Darken the pixels under every edge that isn't behind a surface, or cut away."""
        if points is None or not len(self.segments):
            return
        a, b = points[self.segments[:, 0]], points[self.segments[:, 1]]
        steps = np.maximum(np.abs(b - a)[:, :2].max(axis=1).astype(np.int64) + 1, 1)
        which = np.repeat(np.arange(len(a)), steps)
        along = _count_up(steps) / np.repeat(steps, steps)
        p = a[which] + (b - a)[which] * along[:, None]
        p = p[p[:, 2] <= ceiling]
        for dx, dy in ((0, 0), (1, 0), (0, 1)):
            x, y = p[:, 0].astype(np.int64) + dx, p[:, 1].astype(np.int64) + dy
            inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
            at = y[inside] * w + x[inside]
            at = at[p[inside, 2] > depth[at] - 3.0]
            image[at] = (0.16, 0.18, 0.21)


def _fill(corners: np.ndarray, w: int, h: int, ceiling: float = np.inf) -> tuple[np.ndarray, np.ndarray]:
    """The nearest depth at every pixel, not counting what is nearer than *ceiling*, and the
    triangle it belongs to (-1 for none)."""
    depth = np.full(w * h, -np.inf)
    owner = np.full(w * h, -1, dtype=np.int64)
    x, y, z = corners[:, :, 0], corners[:, :, 1], corners[:, :, 2]
    # How depth changes across each triangle, which is flat. Edge-on ones cover no pixel.
    area = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
    flat = np.abs(area) < 1e-9
    area = np.where(flat, 1.0, area)
    dz1, dz2 = z[:, 1] - z[:, 0], z[:, 2] - z[:, 0]
    by_x = (dz1 * (y[:, 2] - y[:, 0]) - dz2 * (y[:, 1] - y[:, 0])) / area
    by_y = (dz2 * (x[:, 1] - x[:, 0]) - dz1 * (x[:, 2] - x[:, 0])) / area

    # Every row of pixels each triangle crosses …
    top = np.clip(np.ceil(y.min(axis=1) - 0.5), 0, h).astype(np.int64)
    rows = np.where(flat, 0, np.maximum(np.clip(np.floor(y.max(axis=1) - 0.5), -1, h - 1).astype(np.int64) - top + 1, 0))
    tri = np.repeat(np.arange(len(corners)), rows)
    row = top[tri] + _count_up(rows)
    middle = row + 0.5
    left, right = np.full(len(tri), np.inf), np.full(len(tri), -np.inf)
    for i, j in ((0, 1), (1, 2), (2, 0)):
        yi, yj = y[tri, i], y[tri, j]
        crosses = (np.minimum(yi, yj) <= middle) & (middle <= np.maximum(yi, yj)) & (yi != yj)
        at = x[tri, i] + (middle - yi) * (x[tri, j] - x[tri, i]) / np.where(yi == yj, 1.0, yj - yi)
        left = np.where(crosses, np.minimum(left, at), left)
        right = np.where(crosses, np.maximum(right, at), right)
    crossed = np.isfinite(left)
    tri, row, left, right = tri[crossed], row[crossed], left[crossed], right[crossed]
    # … and the run of pixels it covers there.
    first = np.clip(np.ceil(left - 0.5), 0, w).astype(np.int64)
    runs = np.maximum(np.clip(np.floor(right - 0.5), -1, w - 1).astype(np.int64) - first + 1, 0)
    ends = np.cumsum(runs)
    start = 0
    while start < len(runs):
        stop = max(start + 1, int(np.searchsorted(ends, (ends[start - 1] if start else 0) + _CHUNK, side="right")))
        n = runs[start:stop]
        mine = np.repeat(tri[start:stop], n)
        column = np.repeat(first[start:stop], n) + _count_up(n)
        line = np.repeat(row[start:stop], n)
        near = (z[mine, 0] + by_x[mine] * (column + 0.5 - x[mine, 0]) + by_y[mine] * (line + 0.5 - y[mine, 0]))
        at = line * w + column
        if ceiling < np.inf:
            left = near <= ceiling
            at, near, mine = at[left], near[left], mine[left]
        np.maximum.at(depth, at, near)
        front = near >= depth[at]
        owner[at[front]] = mine[front]
        start = stop
    return depth, owner


def _count_up(lengths: np.ndarray) -> np.ndarray:
    """0, 1, 2 … for each length in turn: [2, 3] → [0, 1, 0, 1, 2]."""
    total = int(lengths.sum())
    return np.arange(total) - np.repeat(np.cumsum(lengths) - lengths, lengths)


def _weights(corners: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """How much of each corner of its triangle a pixel has; outside, one of them is negative."""
    ax, ay = corners[..., 0, 0], corners[..., 0, 1]
    bx, by = corners[..., 1, 0] - ax, corners[..., 1, 1] - ay
    cx, cy = corners[..., 2, 0] - ax, corners[..., 2, 1] - ay
    area = bx * cy - by * cx
    area = np.where(np.abs(area) < 1e-12, math.inf, area)      # edge-on: no pixel is inside
    px, py = x - ax, y - ay
    v = (px * cy - py * cx) / area
    u = (bx * py - by * px) / area
    one = np.where(np.isinf(area), -1.0, 1 - u - v)
    return np.stack([one, v, u], axis=-1)
