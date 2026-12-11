"""Threads, gears and springs: the steps and solids that wind around an axis.

Steps this module adds to a recipe:

* ``threaded_rod`` — a threaded cylinder, by designation (``"M8"``, ``"1/4-20"``, ``"Tr8x2"``)
  or by diameter and pitch; with ``"mode": "cut"`` it cuts the matching internal thread.
* ``thread``       — a thread on a round face the part already has, outside or inside.
* ``gear``, ``rack`` — involute gears, straight, helical, herringbone or internal (see gears.py).
* ``keyway``, ``circlip_groove`` — the seats a shaft has for a key and a circlip (gears.py too).
* ``spring``       — a compression spring.
* ``helix``        — any profile wound around an axis: an auger, a coiled rail, a spiral groove.

Tapped holes are the ``hole`` step's ``"thread"``, which ``tap`` below cuts.

Why threads are built by hand here. The usual way, sweeping one tooth along a helix and fusing
it to a core, takes the kernel seconds per screw. But unrolled, a thread is simple: every
strip of its outline (root, flank, crest, flank) is a band between two parallel lines, and the
planes and cones that end it cut that band along curves known in closed form. So the faces are
written down directly, already trimmed, and share their edges from the start. A screw takes
milliseconds, and is closed by construction.
"""

from __future__ import annotations

import math
import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from .build import MAX_LENGTH, RecipeError, _direction, _length, _number, _point, _vec
from .utils import each

_TAU = 2 * math.pi
MAX_TURNS = 400            # turns one thread, spring or helix may have

SOLIDS: dict[str, set] = {
    "threaded_rod": {"size", "diameter", "pitch", "length", "base", "axis", "form", "depth",
                     "starts", "hand", "clearance"},
    "helix": {"profile", "pitch", "turns", "height", "base", "axis", "hand"},
    "gear": {"module", "teeth", "width", "pressure_angle", "bore", "keyway", "hub", "helix_angle",
             "herringbone", "internal", "outside_diameter", "backlash", "base", "axis", "angle"},
    "rack": {"module", "teeth", "width", "height", "pressure_angle", "backlash", "base", "along", "facing"},
    "spring": {"wire", "diameter", "inside_diameter", "turns", "length", "pitch", "ends", "base", "axis",
               "hand"},
}
EDITS: dict[str, set] = {
    "thread": {"size", "pitch", "near", "length", "form", "depth", "starts", "hand", "clearance"},
    "keyway": {"near", "length", "offset", "toward", "width", "depth"},
    "circlip_groove": {"near", "offset"},
}


def make(op: str, s: dict):
    with _step(s):
        if op in ("gear", "rack"):
            from . import gears
            return getattr(gears, op)(s)
        return {"threaded_rod": _rod_step, "helix": _helix_step, "spring": _spring_step}[op](s)


def edit(op: str, s: dict, body, warnings: list[str], label: str):
    with _step(s):
        if op == "thread":
            return _thread_step(s, body, warnings, label)
        if op in ("keyway", "circlip_groove"):
            from . import gears
            return getattr(gears, op)(s, body)
    raise RecipeError(f"unknown op {op!r}")


# ── What was made ────────────────────────────────────────────────────────────
# An assembly has to know how a thread winds to turn its mate to fit, and the finished shape no
# longer says so plainly. So everything here that has a mate notes how it stands as it is made, and
# whoever is listening (assemble.py) collects the notes.

_NOTES: ContextVar[list | None] = ContextVar("_NOTES", default=None)
_STEP: ContextVar[dict | None] = ContextVar("_STEP", default=None)
_PLAIN: ContextVar[bool] = ContextVar("_PLAIN", default=False)


@contextmanager
def noting():
    """Collects what is made in the ``with``: Wound, gears.Teeth, gears.RackTeeth, gears.Seat."""
    notes: list = []
    token = _NOTES.set(notes)
    try:
        yield notes
    finally:
        _NOTES.reset(token)


@contextmanager
def left_plain():
    """Threads made in the ``with`` are left as the plain cylinders and holes they are cut in: much
    quicker to measure and to compare."""
    token = _PLAIN.set(True)
    try:
        yield
    finally:
        _PLAIN.reset(token)


@contextmanager
def _step(s: dict):
    token = _STEP.set(s)
    try:
        yield
    finally:
        _STEP.reset(token)


def note(record) -> None:
    """Add *record*, with the step it comes from, to the notes being taken, if any are."""
    notes = _NOTES.get()
    if notes is not None:
        notes.append(replace(record, step=_STEP.get()))


@dataclass(frozen=True)
class Wound:
    """A thread as it stands in the part, in millimetres. In its own frame it winds right-handed
    about +Z with the middle of its root passing through +X at height 0, so two threads fit each
    other when their frames agree, give or take a turn and a lead."""
    frame: np.ndarray          # 4x4: from the thread's own frame to the part's; a reflection if left-handed
    thread: Thread
    strips: list               # its outline, clearance and all
    internal: bool
    low: float                 # from where to where it runs, along its own Z
    high: float
    bore: float                # radius of the plain wall it is cut in
    name: str
    step: dict | None = None

    def moved(self, m: np.ndarray) -> Wound:
        return replace(self, frame=m @ self.frame)


def _note_thread(t: Thread, strips, internal: bool, length: float, origin, axis, hand: str = "right",
                 bore: float | None = None, low: float = 0.0) -> None:
    if _NOTES.get() is None:
        return
    from .build import UNIT_MM
    k = UNIT_MM.get()
    frame = _frame(origin, axis, hand)
    frame[:3, 3] *= k
    mm = replace(t, major=t.major * k, pitch=t.pitch * k)
    s = _STEP.get() or {}
    size = s.get("thread", s.get("size"))
    if bore is None:
        bore = strips[0 if internal else 2][0][0]
    note(Wound(frame, mm, [[(r * k, z * k) for r, z in strip] for strip in strips], internal, low * k, length * k,
               bore * k, str(size) if size else f"{mm.major:.4g} mm across, pitch {mm.pitch:.4g}"))


# ── Thread sizes ─────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Thread:
    """What a designation stands for, in millimetres."""
    major: float
    pitch: float               # from one thread to the next, whatever the number of starts
    form: str = "iso"
    starts: int = 1
    minor: float | None = None  # only where the standard gives it outright (bottle necks)
    play: float = 0.0          # the gap a lead screw's standard leaves between crest and root
    depth: float | None = None  # how deep it is cut, where the step says


# nominal diameter → coarse pitch (ISO 261)
_COARSE = {1: 0.25, 1.2: 0.25, 1.4: 0.3, 1.6: 0.35, 1.8: 0.35, 2: 0.4, 2.5: 0.45, 3: 0.5, 3.5: 0.6,
           4: 0.7, 5: 0.8, 6: 1.0, 7: 1.0, 8: 1.25, 10: 1.5, 12: 1.75, 14: 2.0, 16: 2.0, 18: 2.5,
           20: 2.5, 22: 2.5, 24: 3.0, 27: 3.0, 30: 3.5, 33: 3.5, 36: 4.0, 39: 4.0, 42: 4.5, 45: 4.5,
           48: 5.0, 52: 5.0, 56: 5.5, 60: 5.5, 64: 6.0}
# Unified screw number → (diameter in inches, UNC threads per inch, UNF); #0 is only fine.
_NUMBERED = {0: (0.060, 80, 80), 1: (0.073, 64, 72), 2: (0.086, 56, 64), 3: (0.099, 48, 56),
             4: (0.112, 40, 48), 5: (0.125, 40, 44), 6: (0.138, 32, 40), 8: (0.164, 32, 36),
             10: (0.190, 24, 32), 12: (0.216, 24, 28)}
# diameter in inches → (UNC threads per inch, UNF)
_INCH = {1/4: (20, 28), 5/16: (18, 24), 3/8: (16, 24), 7/16: (14, 20), 1/2: (13, 20), 9/16: (12, 18),
         5/8: (11, 18), 3/4: (10, 16), 7/8: (9, 14), 1: (8, 12), 1.125: (7, 12), 1.25: (7, 12),
         1.375: (6, 12), 1.5: (6, 12), 1.75: (5, None), 2: (4.5, None)}
# Parallel pipe thread (ISO 228, 55°): size in inches → (major diameter mm, threads per inch)
_PIPE = {1/8: (9.728, 28), 1/4: (13.157, 19), 3/8: (16.662, 19), 1/2: (20.955, 14), 5/8: (22.911, 14),
         3/4: (26.441, 14), 1: (33.249, 11), 1.25: (41.910, 11), 1.5: (47.803, 11), 2: (59.614, 11)}
# Bottle necks: name → (thread diameter T, neck diameter E, pitch). The numbered ones are the
# continuous-thread 400 finish of the plastic bottle trade, at the top of their tolerance.
_BOTTLE = {"pco1881": (27.43, 24.94, 2.7), "pco1810": (27.43, 24.94, 3.18),
           "18-400": (17.88, 15.77, 25.4 / 8), "20-400": (19.89, 17.78, 25.4 / 8),
           "22-400": (21.89, 19.79, 25.4 / 8), "24-400": (23.88, 21.77, 25.4 / 8),
           "28-400": (27.64, 25.07, 25.4 / 6), "33-400": (32.13, 29.57, 25.4 / 6),
           "38-400": (37.49, 34.93, 25.4 / 6)}

_HOW_TO_WRITE = ("write it like \"M8\", \"M10x1\", \"1/4-20\", \"#8-32\", \"Tr8x2\" (trapezoidal), "
                 "\"1/2-10 ACME\", \"G1/2\" (pipe) or \"28-400\" (bottle neck); with several starts, "
                 "\"M42x9(P3)\" (lead 9, pitch 3)")


def read_thread(text) -> Thread:
    """The thread a designation names. Raises RecipeError for one that isn't known."""
    if not isinstance(text, str) or len(text) > 40:
        raise RecipeError(f"a thread size is text: {_HOW_TO_WRITE}")
    s = re.sub(r"[\s_]", "", text.strip().lower().replace("×", "x").replace("ø", "").replace("\"", ""))
    if (key := s.replace("pco-", "pco")) in _BOTTLE:
        major, minor, pitch = _BOTTLE[key]
        return Thread(major, pitch, "rounded", minor=minor)

    if m := re.fullmatch(r"m(\d+(?:\.\d+)?)(?:x(?:ph)?(\d*\.?\d+)(?:\(?p(\d*\.?\d+)\)?)?)?", s):
        d = float(m[1])
        if not m[2] and d not in _COARSE:
            raise RecipeError(f"{text!r} has no standard coarse pitch; write it as \"M{d:g}x<pitch>\"")
        lead = float(m[2]) if m[2] else _COARSE[d]
        pitch = float(m[3]) if m[3] else lead
        return _checked(Thread(d, pitch, "iso", _starts(lead, pitch, text)), text)

    # Tr8x2, and Tr8x8(P2): lead 8 made of four starts of pitch 2. "T8" is how printers' lead
    # screws are sold; their pitch is 2 and the number is the lead.
    if m := re.fullmatch(r"tr?(\d+(?:\.\d+)?)x(\d*\.?\d+)(?:\(?p(\d*\.?\d+)\)?)?", s):
        d, lead = float(m[1]), float(m[2])
        pitch = float(m[3]) if m[3] else 2.0 if s.startswith("t8x") else lead
        return _checked(Thread(d, pitch, "trapezoidal", _starts(lead, pitch, text)), text)

    if m := re.fullmatch(r"(?:g|bsp|bspp)(.+?)(?:bsp|bspp)?|(.+?)(?:bsp|bspp)", s):
        d = _inches(m[1] or m[2])
        if d in _PIPE:
            return Thread(_PIPE[d][0], 25.4 / _PIPE[d][1], "whitworth")
        raise RecipeError(f"unknown pipe thread {text!r}; there is " + ", ".join(
            f"G{_fraction(k)}" for k in sorted(_PIPE)))
    if "npt" in s:
        raise RecipeError("tapered pipe threads (NPT) can't be made; use the parallel \"G1/2\" kind")

    if m := re.fullmatch(r"(#?)(.+?)(?:-(\d+(?:\.\d+)?))?(unc|unf|unef|un|acme)?", s):
        tpi = float(m[3]) if m[3] else None
        numbered = _NUMBERED.get(int(m[2])) if m[2].isdigit() else None
        fine = m[4] == "unf"
        if numbered and (m[1] or (tpi and tpi in numbered[1:])):   # "8-32" is a #8 screw, not 8 inches
            return _checked(Thread(numbered[0] * 25.4, 25.4 / (tpi or numbered[2 if fine else 1])), text)
        d = None if m[1] else _inches(m[2])
        if d and not tpi and m[4] != "acme":
            tpi = _INCH.get(d, (None, None))[1 if fine else 0] if ("/" in s or m[4]) else None
        if d and tpi:
            return _checked(Thread(d * 25.4, 25.4 / tpi, "acme" if m[4] == "acme" else "iso"), text)
    raise RecipeError(f"unknown thread size {text!r}; {_HOW_TO_WRITE}")


def _starts(lead: float, pitch: float, text) -> int:
    starts = round(lead / pitch) if pitch > 0 else 0
    if starts < 1 or abs(starts * pitch - lead) > 1e-6:
        raise RecipeError(f"{text!r}: the lead must be a whole number of pitches")
    return starts


def thread_size(text) -> tuple[float, float]:
    """(major diameter, pitch) in millimetres for a thread designation."""
    t = read_thread(text)
    return t.major, t.pitch


def tap_drill(t: Thread) -> float:
    """The hole to drill before tapping: the major diameter less one pitch, as the charts have
    it (M6 → 5.0, M8 → 6.75), and the thread's own minor diameter for the other forms."""
    return t.major - t.pitch if t.form == "iso" and not t.depth else _minor(t, True)


def thread_name(major: float, lead: float) -> str | None:
    """The designation of a thread measured on a part, in millimetres, if it is a usual one. Its
    diameter may be a little out, as a clearance makes it, so the pitch decides between sizes."""
    known = [(f"M{d:g}", d, p) for d, p in _COARSE.items()]
    for d, (tpi, fine) in _INCH.items():
        known += [(f"{_fraction(d)}-{n:g}", d * 25.4, 25.4 / n) for n in (tpi, fine) if n]
    for number, (d, *both) in _NUMBERED.items():
        known += [(f"#{number}-{n}", d * 25.4, 25.4 / n) for n in set(both)]
    known += [(f"G{_fraction(d)}", major_d, 25.4 / n) for d, (major_d, n) in _PIPE.items()]
    known += [(name.upper(), t, p) for name, (t, _, p) in _BOTTLE.items()]
    near = [(abs(major - d), name) for name, d, p in known if abs(p - lead) < 0.004 * p]
    off, name = min(near, default=(math.inf, None))
    if off < 0.3 * lead:
        return name
    whole, pitch = round(major), round(lead, 2)
    if abs(major - whole) < 0.02 and abs(pitch - lead) < 1e-3 and pitch < 0.2 * major:
        return f"M{whole}x{pitch:g}"
    return None


def _checked(t: Thread, text) -> Thread:
    if not (0 < t.major <= 1000 and 0 < t.pitch <= 0.75 * t.major):
        raise RecipeError(f"{text!r} isn't a thread that could be cut: a pitch of {t.pitch:g} mm on a "
                          f"diameter of {t.major:g} mm")
    return replace(t, play=_crest_play(t.form, t.pitch))


def _inches(s: str | None) -> float | None:
    """"1/4", "1-1/2", "0.5" or "1" as inches."""
    if m := re.fullmatch(r"(?:(\d+)-)?(\d+)/(\d+)", s or ""):
        return int(m[1] or 0) + int(m[2]) / int(m[3]) if int(m[3]) else None
    return float(s) if re.fullmatch(r"\d{1,2}(?:\.\d{1,6})?", s or "") else None


def _fraction(d: float) -> str:
    whole, eighths = int(d), round((d - int(d)) * 8)
    if not eighths:
        return str(whole)
    g = math.gcd(eighths, 8)
    return (f"{whole}-" if whole else "") + f"{eighths // g}/{8 // g}"


# ── Thread outlines ──────────────────────────────────────────────────────────

# form → (flank angle from square to the axis in degrees, then in pitches: depth of an outside
# thread, depth of an inside one, and how far below the crest the teeth are half the pitch wide).
# ISO 68-1: H = √3/2·P; outside 17/24 H (to the bottom of the root), inside 5/8 H.
_FORMS = {
    "iso":         (30.0, 0.613435, 0.541266, 0.324760),
    "whitworth":   (27.5, 0.640327, 0.640327, 0.320164),
    "trapezoidal": (15.0, 0.5, 0.5, 0.25),
    "acme":        (14.5, 0.5, 0.5, 0.25),
    "printable":   (45.0, 0.3, 0.3, 0.15),      # no flank steeper than a printer can lay without support
}
FORMS = ("iso", "trapezoidal", "acme", "rounded", "whitworth", "printable")


def _crest_play(form: str, pitch: float) -> float:
    """The gap a lead screw's standard leaves between crest and root (DIN 103, ASME B1.5)."""
    if form == "trapezoidal":
        return 0.15 if pitch <= 1.5 else 0.25 if pitch <= 5 else 0.5 if pitch <= 12 else 1.0
    if form == "acme":
        return 0.254 if pitch >= 2.5 else 0.127
    return 0.0


def _outline(t: Thread, internal: bool, clearance: float, minor: float | None = None) -> list[list]:
    """One pitch of the thread, along the axis: the root flat, the flank up, the crest flat and
    the flank down, each as (radius, height) control points — two for a straight strip, four for
    an S-shaped one.

    *clearance* sets the whole surface back by that much all round: an outside thread shrinks,
    an inside one (whose outline is that of the cutter) grows. *minor* is the hole an inside
    thread is tapped into, when that isn't the standard's own minor diameter.
    """
    p, top = t.pitch, t.major / 2
    gap = clearance if internal else -clearance
    if t.depth:
        steep = 1.0 if t.form == "rounded" else math.tan(math.radians(_FORMS[t.form][0]))
        if not 0.05 * p <= t.depth <= 0.44 * p / steep:
            raise RecipeError(f"a \"depth\" of {t.depth:g} doesn't go with a pitch of {p:g}: with this form it can be "
                              f"{0.05 * p:.3g} to {0.44 * p / steep:.3g}")
    if t.form == "rounded":
        depth = t.depth or ((t.major - t.minor) / 2 if t.minor else 0.25 * p)
        inside = depth / p
        rise = min(1.5 * depth, 0.36 * p)             # at 1.5 the steepest part is 45°
        steepest = 1.5 * depth / rise
        crest = 0.12 * p + 2 * gap * (math.hypot(1, steepest) - steepest)
        crest_r, root_r = top + gap, top - depth + gap
        mate = top if internal else top - depth
    else:
        angle, outside, inside, half = _FORMS[t.form]
        if t.depth:
            outside, inside, half = t.depth / p, t.depth / p, t.depth / p / 2
        slope = math.tan(math.radians(angle))
        crest_r = top + gap + (t.play if internal else 0)
        root_r = top + gap - (inside if internal else outside) * p - (0 if internal else t.play)
        if minor is not None:
            root_r = minor / 2 + gap
        # A tooth is half the pitch wide at the pitch line, and wider below it.
        line, wide = top - half * p, p / 2 + 2 * gap / math.cos(math.radians(angle))
        def width(r):
            return wide + 2 * (line - r) * slope
        # Setting the flanks back sharpens the teeth of whichever part is metal; cut the points off.
        crest_r = min(crest_r, line + (wide - 0.06 * p) / (2 * slope))
        root_r = max(root_r, line - (0.94 * p - wide) / (2 * slope))
        crest = width(crest_r)
        mate = top if internal else top - inside * p
        rise = (width(root_r) - crest) / 2
    root = p - crest - 2 * rise
    # *mate* is how far the standard thread on the other part reaches into this one.
    overlap = mate - root_r if internal else crest_r - mate
    if overlap < min(0.15, 0.6 * inside) * p or crest < 0.02 * p or root < 0.02 * p:
        raise RecipeError(f"a clearance of {clearance:g} is too much for a pitch of {p:g}: the thread would "
                          f"slip over the one it screws into; use less, or a larger or coarser thread")
    if root_r < 0.1 * t.major:
        raise RecipeError(f"a pitch of {p:g} is too coarse for a diameter of {t.major:g}")
    # Heights are from the middle of the root, so a bolt and a nut made alike are in step.
    a, b, c, end = root / 2, root / 2 + rise, root / 2 + rise + crest, p - root / 2
    if t.form == "rounded":
        up = [(root_r, a), (root_r, a + rise / 3), (crest_r, b - rise / 3), (crest_r, b)]
        down = [(crest_r, c), (crest_r, c + rise / 3), (root_r, end - rise / 3), (root_r, end)]
    else:
        up, down = [(root_r, a), (crest_r, b)], [(crest_r, c), (root_r, end)]
    return [[(root_r, -a), (root_r, a)], up, [(crest_r, b), (crest_r, c)], down]


def _minor(t: Thread, internal: bool) -> float:
    """The diameter at the bottom of the teeth of the plain, unrelieved form."""
    return 2 * _outline(t, internal, 0.0)[0][0][0]


# ── Splines ──────────────────────────────────────────────────────────────────
# A helix isn't a rational curve, so it has to be fitted. Degree 7 with ten spans a turn is within
# a ten-millionth of the radius, which is less than the kernel's own idea of "the same point".

_DEGREE, _SPANS = 7, 10
_SAMPLES = np.linspace(0.0, 1.0, 17)


def _basis(knots: np.ndarray, degree: int, at: np.ndarray) -> np.ndarray:
    """Every B-spline basis function (columns) at every parameter (rows)."""
    n = np.zeros((len(at), len(knots) - 1))
    last = int(np.searchsorted(knots, knots[-1])) - 1
    cell = np.clip(np.searchsorted(knots, at, side="right") - 1, degree, last)
    n[np.arange(len(at)), cell] = 1.0
    for q in range(1, degree + 1):
        left, right = knots[:-1 - q], knots[q:-1]
        gap1, gap2 = right - left, knots[q + 1:] - knots[1:-q]
        with np.errstate(divide="ignore", invalid="ignore"):
            a = np.where(gap1 > 0, (at[:, None] - left) / gap1, 0.0)
            b = np.where(gap2 > 0, (knots[q + 1:] - at[:, None]) / gap2, 0.0)
        n = a * n[:, :-1] + b * n[:, 1:]
    return n


@lru_cache(maxsize=64)
def _fitting(spans: int, degree: int):
    """(where to sample, matrix from samples to poles) for a clamped spline on 0…1."""
    knots = np.r_[np.zeros(degree), np.linspace(0, 1, spans + 1), np.ones(degree)]
    at = np.array([knots[i + 1:i + degree + 1].mean() for i in range(len(knots) - degree - 1)])
    return at, np.linalg.inv(_basis(knots, degree, at))


def _fit(f, a: float, b: float, spans: int, degree: int = _DEGREE) -> np.ndarray:
    """The poles of a spline through f(t) for t in a…b."""
    at, solve = _fitting(spans, degree)
    return solve @ f(a + (b - a) * at)


def _fit_closely(f, tolerance: float) -> np.ndarray:
    """The poles of a spline through f(t) for t in 0…1, with as many spans as it takes."""
    at = np.linspace(0.0, 1.0, 63)
    truth, spans = f(at), 2
    while True:
        poles = _fit(f, 0.0, 1.0, spans)
        knots = np.r_[np.zeros(_DEGREE), np.linspace(0, 1, spans + 1), np.ones(_DEGREE)]
        if spans >= 32 or np.abs(_basis(knots, _DEGREE, at) @ poles - truth).max() < tolerance:
            return poles
        spans *= 2


@lru_cache(maxsize=256)
def _turning(a: float, b: float) -> np.ndarray:
    """Poles for (cos t, sin t, t) on a…b: every winding shape is made of these three."""
    return _fit(lambda t: np.c_[np.cos(t), np.sin(t), t], a, b, _spans(b - a))


def _spans(angle: float) -> int:
    return max(1, math.ceil(abs(angle) / _TAU * _SPANS - 1e-9))


def _knots(a: float, b: float, spans: int, degree: int):
    from OCP.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal
    values = TColStd_Array1OfReal(1, spans + 1)
    mults = TColStd_Array1OfInteger(1, spans + 1)
    for i in range(spans + 1):
        values.SetValue(i + 1, a + (b - a) * i / spans)
        mults.SetValue(i + 1, degree + 1 if i in (0, spans) else 1)
    return values, mults


def _spline(poles: np.ndarray, a: float, b: float, degree: int = _DEGREE):
    """A curve in space, or in a face's own (u, v) if the poles have two coordinates."""
    from OCP.Geom import Geom_BSplineCurve
    from OCP.Geom2d import Geom2d_BSplineCurve
    from OCP.gp import gp_Pnt, gp_Pnt2d
    from OCP.TColgp import TColgp_Array1OfPnt, TColgp_Array1OfPnt2d
    flat = poles.shape[1] == 2
    array = (TColgp_Array1OfPnt2d if flat else TColgp_Array1OfPnt)(1, len(poles))
    point = gp_Pnt2d if flat else gp_Pnt
    for i, p in enumerate(poles.tolist(), start=1):
        array.SetValue(i, point(*p))
    return (Geom2d_BSplineCurve if flat else Geom_BSplineCurve)(
        array, *_knots(a, b, len(poles) - degree, degree), degree)


def _patch(poles: np.ndarray, a: float, b: float, degree: int = _DEGREE, across: int | None = None):
    """A surface from poles[along, across, xyz], a…b along and 0…1 across: one Bézier span
    across, unless the degree *across* is given."""
    from OCP.Geom import Geom_BSplineSurface
    from OCP.gp import gp_Pnt
    from OCP.TColgp import TColgp_Array2OfPnt
    n, m, _ = poles.shape
    across = across or m - 1
    array = TColgp_Array2OfPnt(1, n, 1, m)
    for i, row in enumerate(poles.tolist(), start=1):
        for j, p in enumerate(row, start=1):
            array.SetValue(i, j, gp_Pnt(*p))
    u, mu = _knots(a, b, n - degree, degree)
    v, mv = _knots(0.0, 1.0, m - across, across)
    return Geom_BSplineSurface(array, u, v, mu, mv, degree, across)


def _bezier(control, v) -> np.ndarray:
    c, v = np.asarray(control, dtype=float), np.atleast_1d(v)
    n = len(c) - 1
    return sum(math.comb(n, j) * (v ** j * (1 - v) ** (n - j))[:, None] * c[j] for j in range(n + 1))


# ── Topology by hand ─────────────────────────────────────────────────────────

class _Pen:
    """Writes vertices, edges and faces straight into the kernel's data structure."""

    def __init__(self, size: float):
        from OCP.BRep import BRep_Builder
        self.builder = BRep_Builder()
        self.tolerance = max(1e-6, 1e-7 * size)

    def vertex(self, p):
        from OCP.gp import gp_Pnt
        from OCP.TopoDS import TopoDS_Vertex
        v = TopoDS_Vertex()
        self.builder.MakeVertex(v, gp_Pnt(*(float(c) for c in p)), self.tolerance)
        return v

    def edge(self, curve, start, end, a: float, b: float):
        from OCP.TopAbs import TopAbs_FORWARD, TopAbs_REVERSED
        from OCP.TopoDS import TopoDS_Edge
        e = TopoDS_Edge()
        self.builder.MakeEdge(e, curve, self.tolerance)
        self.builder.Add(e, start.Oriented(TopAbs_FORWARD))
        self.builder.Add(e, end.Oriented(TopAbs_REVERSED))
        self.builder.Range(e, float(a), float(b))
        return e

    def line(self, start, end, p, q):
        """A straight edge, its parameter running 0…length."""
        from OCP.Geom import Geom_Line
        from OCP.gp import gp_Dir, gp_Pnt
        p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
        length = float(np.linalg.norm(q - p))
        return self.edge(Geom_Line(gp_Pnt(*p.tolist()), gp_Dir(*((q - p) / length).tolist())),
                         start, end, 0.0, length)

    def face(self, surface):
        from OCP.TopoDS import TopoDS_Face
        f = TopoDS_Face()
        self.builder.MakeFace(f, surface, self.tolerance)
        return f

    def on(self, edge, curve2d, face) -> None:
        """Say where *edge* runs in the face's own (u, v)."""
        self.builder.UpdateEdge(edge, curve2d, face, self.tolerance)

    def wire(self, face, items) -> None:
        """Bound *face* by (edge, forwards?) pairs, anticlockwise seen from outside."""
        from OCP.TopAbs import TopAbs_FORWARD, TopAbs_REVERSED
        from OCP.TopoDS import TopoDS_Wire
        w = TopoDS_Wire()
        self.builder.MakeWire(w)
        for e, forward in items:
            self.builder.Add(w, e.Oriented(TopAbs_FORWARD if forward else TopAbs_REVERSED))
        w.Closed(True)
        self.builder.Add(face, w)

    def shell(self, faces, closed: bool = True):
        from OCP.TopoDS import TopoDS_Shell
        s = TopoDS_Shell()
        self.builder.MakeShell(s)
        for f in faces:
            self.builder.Add(s, f)
        s.Closed(closed)
        return s

    def solid(self, faces):
        from OCP.TopoDS import TopoDS_Solid
        s = TopoDS_Solid()
        self.builder.MakeSolid(s)
        self.builder.Add(s, self.shell(faces))
        return s


def _line2d(u: float, v: float, du: float, dv: float):
    from OCP.Geom2d import Geom2d_Line
    from OCP.gp import gp_Dir2d, gp_Pnt2d
    return Geom2d_Line(gp_Pnt2d(float(u), float(v)), gp_Dir2d(float(du), float(dv)))


def _upright(z: float = 0.0):
    from OCP.gp import gp_Ax3, gp_Dir, gp_Pnt
    return gp_Ax3(gp_Pnt(0, 0, float(z)), gp_Dir(0, 0, 1), gp_Dir(1, 0, 0))


def _circle(r: float, z: float):
    from OCP.Geom import Geom_Circle
    return Geom_Circle(_upright(z).Ax2(), float(r))


# ── Winding a thread ─────────────────────────────────────────────────────────

@dataclass(frozen=True)
class End:
    """How a thread stops: on a cone that meets the plane *z* in a circle of *radius*. The circle
    is inside the thread for a chamfered screw, outside it for a countersunk hole, or exactly on
    its root or crest where a thread runs out into a plain drill hole or shank. *reach* is how
    far a plain cylinder of that radius carries on."""
    z: float
    radius: float
    slope: float = 1.0         # height of the cone for each millimetre of radius
    reach: float = 0.0


@dataclass
class _Rim:
    """One edge of the closed circle a thread ends in, in order of increasing angle."""
    edge: object
    forward: bool              # whether the edge itself runs that way
    start: float
    end: float
    along: bool                # a piece of the thread's own outline, rather than a plain arc


class _Winding:
    """The faces of a right-hand thread about Z, from its outline and its two ends.

    A point of the thread is (θ, v): how far round, and how far across one strip of the outline.
    A strip is at radius r(v) and height z(v) + lead·θ/2π, so a cone of height h(r) cuts it along
    θ(v) = (h(r(v)) − z(v))·2π/lead: one smooth curve per strip.
    """

    # Long strips are cut into pieces of so many turns: the kernel's volume sums and its mesher
    # both go wrong on a face that winds round and round. The joins sit at the back, at 135°.
    PIECE, JOIN = 3, 0.75 * math.pi

    def __init__(self, strips: list[list], pitch: float, starts: int, low: End, high: End):
        self.strips, self.starts, self.count = strips, starts, len(strips)
        self.lead = pitch * starts
        self.per = _TAU / self.lead
        self.ends = (low, high)
        self.pen = _Pen(max(r for strip in strips for r, _ in strip))
        self.faces: list = []
        self._vertices: dict = {}
        self._cuts: dict = {}         # (start, strip) → the angles of its joins
        self._helix: dict = {}        # (start, corner) → [(θ, vertex)], then the edges between
        self._closing: dict = {}      # (start, strip, end) → the edge that ends the strip
        self._lay_out()
        for s in range(starts):
            for k in range(self.count):
                self._strip(s, k)
        self.rims = [self._cone(e) for e in (0, 1)]

    # the same corner of the outline, one start on (with how far its θ is ahead)
    def _corner(self, s: int, k: int):
        return (s, k, 0.0) if k < self.count else ((s + 1) % self.starts, 0, _TAU / self.starts)

    def _turned(self, s: int) -> float:
        return -_TAU * s / self.starts

    def _stop(self, e: int, k: int, v):
        """(θ, radius, height) where end *e* cuts strip *k*, for v across it."""
        end, sign = self.ends[e], (1, -1)[e]
        rz = _bezier(self.strips[k], v)
        r, z = rz[:, 0], rz[:, 1]
        h = end.z + sign * end.slope * np.abs(r - end.radius)
        return (h - z) * self.per, r, h

    def _place(self, s: int, theta, r, z) -> np.ndarray:
        a = theta + self._turned(s)
        return np.array(np.broadcast_arrays(r * np.cos(a), r * np.sin(a), z)).reshape(3, -1).T

    def _lay_out(self) -> None:
        """Where every strip starts, stops and is joined, and the vertices along each corner."""
        marks: dict = {(s, k): set() for s in range(self.starts) for k in range(self.count)}
        self._span = {}
        for k in range(self.count):
            low, high = (self._stop(e, k, _SAMPLES)[0] for e in (0, 1))
            if np.any(high - low < 0.05):
                raise RecipeError("the thread is too short for its pitch: there is no room between "
                                  "its two ends")
            self._span[k] = (float(low.min()), float(low.max()), float(high.min()), float(high.max()))
        for s, k in marks:
            first, last = self._span[k][1] + 0.3, self._span[k][2] - 0.3
            join = self.JOIN - self._turned(s)
            n = math.ceil((first - join) / _TAU / self.PIECE)
            cuts = []
            while (at := join + _TAU * self.PIECE * n) < last:
                cuts.append(at)
                n += 1
            if len(self.strips[k]) > 2 and last - first > 1:    # see _fitted_strip: keep those short
                cuts = [first, *(c for c in cuts if first + 0.5 < c < last - 0.5), last]
            self._cuts[s, k] = cuts
            for corner in (k, k + 1):
                s2, k2, ahead = self._corner(s, corner)
                marks[s2, k2] |= {round(c + ahead, 9) for c in cuts}
        for (s, k), inner in marks.items():
            (low, r, z0), (high, _, z1) = (tuple(float(x[0]) for x in self._stop(e, k, 0.0)) for e in (0, 1))
            z = self.strips[k][0][1]
            nodes = [(low, z0)] + [(t, z + t / self.per) for t in sorted(inner)] + [(high, z1)]
            self._helix[s, k] = [(t, self.pen.vertex(self._place(s, t, r, h)[0])) for t, h in nodes]
        for (s, k), nodes in list(self._helix.items()):
            r, z = self.strips[k][0]
            edges = [self.pen.edge(_spline(self._wound(s, a, b, [(r, z)])[:, 0], a, b), va, vb, a, b)
                     for (a, va), (b, vb) in zip(nodes, nodes[1:])]
            self._helix[s, k] = (nodes, edges)

    def _wound(self, s: int, a: float, b: float, control) -> np.ndarray:
        """Poles [along, across, xyz] of *control* points wound from θ = a to b."""
        cos, sin, turn = _turning(0.0, round(b - a, 12)).T
        start = a + self._turned(s)
        c, d = math.cos(start), math.sin(start)
        out = np.empty((len(turn), len(control), 3))
        for j, (r, z) in enumerate(control):
            out[:, j, 0] = r * (cos * c - sin * d)
            out[:, j, 1] = r * (cos * d + sin * c)
            out[:, j, 2] = z + (turn + a) / self.per
        return out

    def _node(self, s: int, corner: int, e: int):
        s2, k2, _ = self._corner(s, corner)
        return self._helix[s2, k2][0][(0, -1)[e]][1]

    def _side(self, s: int, corner: int, a: float, b: float) -> list:
        """The helical edges along one corner between two joins (or the ends)."""
        s2, k2, ahead = self._corner(s, corner)
        nodes, edges = self._helix[s2, k2]
        return [e for (t0, _), (t1, _), e in zip(nodes, nodes[1:], edges)
                if t0 > a + ahead - 1e-6 and t1 < b + ahead + 1e-6]

    def _strip(self, s: int, k: int) -> None:
        """One band of the outline, in pieces, each trimmed by the joins or ends beside it."""
        pen, control = self.pen, self.strips[k]
        ahead = self._corner(s, k + 1)[2]
        low, _, _, high = self._span[k]
        across = []                             # the edges that cross the band, bottom to top
        across.append(self._close(s, k, 0))
        for c in self._cuts[s, k]:
            ends = [next(v for t, v in self._helix[q[0], q[1]][0] if abs(t - c - q[2]) < 1e-6)
                    for q in (self._corner(s, k), self._corner(s, k + 1))]
            poles = np.vstack([self._place(s, c, r, z + c / self.per) for r, z in control])
            across.append(pen.edge(_spline(poles, 0.0, 1.0, len(control) - 1), *ends, 0.0, 1.0))
        across.append(self._close(s, k, 1))

        stops = [None] + self._cuts[s, k] + [None]
        for n in range(len(stops) - 1):
            a, b = stops[n], stops[n + 1]
            lower = self._side(s, k, -1e9 if a is None else a, 1e9 if b is None else b)
            upper = self._side(s, k + 1, -1e9 if a is None else a, 1e9 if b is None else b)
            if len(control) > 2 and None in (a, b):
                face = self._fitted_strip(s, k, a, b, across[n:n + 2], lower, upper)
            else:
                u0, u1 = low if a is None else a, high if b is None else b
                face = pen.face(_patch(self._wound(s, u0, u1, control), u0, u1))
                for t, e, end in ((a, across[n], 0), (b, across[n + 1], 1)):
                    if t is None:
                        pen.on(e, _spline(_fit(lambda v: np.c_[self._stop(end, k, v)[0], v], 0.0, 1.0, 1),
                                          0.0, 1.0), face)
                    else:
                        pen.on(e, _line2d(t, 0, 0, 1), face)
                for e in lower:
                    pen.on(e, _line2d(0, 0, 1, 0), face)
                for e in upper:
                    pen.on(e, _line2d(-ahead, 1, 1, 0), face)
            pen.wire(face, [(e, True) for e in lower] + [(across[n + 1], True)]
                     + [(e, False) for e in reversed(upper)] + [(across[n], False)])
            self.faces.append(face)

    def _fitted_strip(self, s: int, k: int, a, b, across, lower, upper):
        """An end piece of a curved strip, as a surface that stops where the piece does.

        A straight strip can run past its ends and be trimmed there. With a curved one the kernel
        then measures the part by the surface that was trimmed away, and gets its size wrong.
        """
        pen = self.pen

        def ends(v):
            """Where the piece starts and stops, in θ, at each v across it."""
            return [np.full_like(v, t) if t is not None else self._stop(e, k, v)[0]
                    for e, t in enumerate((a, b))]

        def at(u, v):
            start, stop = ends(v)
            theta = start + u[:, None] * (stop - start)
            r, z = _bezier(self.strips[k], v).T
            turned = theta + self._turned(s)
            return np.stack([r * np.cos(turned), r * np.sin(turned), z + theta / self.per], axis=-1)

        start, stop = ends(_SAMPLES)
        along = _spans(float((stop - start).max()))
        # as many spans across as the closing curves themselves need
        over = max(len(_fit_closely(lambda v: at(np.array([x]), v)[0], 0.3 * pen.tolerance)) for x in (0, 1))
        over -= _DEGREE
        (u, solve_u), (v, solve_v) = _fitting(along, _DEGREE), _fitting(over, _DEGREE)
        poles = np.einsum("iu,uvx,jv->ijx", solve_u, at(u, v), solve_v)
        face = pen.face(_patch(poles, 0.0, 1.0, across=_DEGREE))
        for u, e in enumerate(across):
            pen.on(e, _line2d(u, 0, 0, 1), face)
        start, stop = ends(np.array([0.0, 1.0]))
        for v, side in enumerate((lower, upper)):
            ahead = self._corner(s, k + v)[2]
            for e in side:
                c = _range(e)
                on = [[(t - ahead - start[v]) / (stop[v] - start[v]), v] for t in c]
                pen.on(e, _spline(np.array(on), *c, 1), face)
        return face

    def _close(self, s: int, k: int, e: int):
        poles = _fit_closely(lambda v: self._place(s, *self._stop(e, k, v)), 0.3 * self.pen.tolerance)
        edge = self.pen.edge(_spline(poles, 0.0, 1.0), self._node(s, k, e), self._node(s, k + 1, e), 0.0, 1.0)
        self._closing[s, k, e] = edge
        return edge

    # ── ends ──

    def _cone(self, e: int) -> list[_Rim]:
        """The chamfer, countersink or runout at one end; returns the circle it stops at.

        For each start the cone is two faces: one beside the root flat (or the crest flat, if
        the cone opens outwards), and one beside the rest of the outline. Where the thread runs
        out level with that flat, the first has no height and is left out. Both are splines like
        the rest of the thread: as true cones, the kernel would merge them into one face that
        wraps onto itself, and then fail to cut it.
        """
        end, pen = self.ends[e], self.pen
        radii = [r for strip in self.strips for r, _ in strip]
        inward = end.radius <= min(radii) + 1e-9
        if not inward and end.radius < max(radii) - 1e-9:
            raise RecipeError("a thread can't end part-way up its teeth")
        flat = 0 if inward else 2
        level = abs(self.strips[flat][0][0] - end.radius) < 1e-7
        sign = (1, -1)[e]
        furthest = max(radii) if inward else min(radii)
        rim_v = e                               # the circle is the cone's lower edge, or its upper

        def across(r):                          # how far across the cone, 0…1 going up
            reach = np.abs(r - end.radius) / abs(furthest - end.radius)
            return 1 - reach if e else reach

        def surface(a, b, chain):
            """A cone that covers the angles a…b and everything in *chain* (which may swing out
            past them, where a flank is cut steeply)."""
            angles = [a, b] + [x + shift + self._turned(s) for s, k, shift in chain
                               for x in self._stop(e, k, _SAMPLES)[0]]
            a, b = min(angles) - 0.05, max(angles) + 0.05
            far = (furthest, end.z + sign * end.slope * abs(furthest - end.radius))
            near = (end.radius, end.z)
            cos, sin, _ = _turning(a, b).T
            return pen.face(_patch(np.stack([np.c_[r * cos, r * sin, np.full_like(cos, z)]
                                             for r, z in ((far, near) if e else (near, far))], axis=1), a, b))

        angle, foot, spoke = {}, {}, {}
        for s in range(self.starts):
            for k in (flat, flat + 1):
                theta, r, h = (float(x[0]) for x in self._stop(e, k, 0.0))
                a = theta + self._turned(s)
                angle[s, k] = a
                if level:
                    foot[s, k] = self._node(s, k, e)
                else:
                    foot[s, k] = pen.vertex((end.radius * math.cos(a), end.radius * math.sin(a), end.z))
                    tip = np.array([r * math.cos(a), r * math.sin(a), h])
                    toe = np.array([end.radius * math.cos(a), end.radius * math.sin(a), end.z])
                    spoke[s, k] = (pen.line(self._node(s, k, e), foot[s, k], tip, toe), r,
                                   float(np.linalg.norm(toe - tip)))

        def arc(face, start, stop, a, b):
            c = pen.edge(_circle(end.radius, end.z), start, stop, a, b)
            pen.on(c, _line2d(0, rim_v, 1, 0), face)
            return c

        def beside(face, s, k, offset):
            edge = self._closing[s, k, e]
            def f(v):
                theta, r, _ = self._stop(e, k, v)
                return np.c_[theta + self._turned(s) + offset, across(r)]
            pen.on(edge, _spline(_fit(f, 0.0, 1.0, 1), 0.0, 1.0), face)
            return edge

        def up(face, key, a):
            edge, r, length = spoke[key]
            pen.on(edge, _spline(np.array([[a, float(across(r))], [a, rim_v]]), 0.0, length, 1), face)
            return edge

        def bound(face, chain, left, right, rim):
            """*chain* in order of increasing angle, from spoke *left* to spoke *right*."""
            if e == 1:
                items = [(x, False) for x in chain] + right + [(rim, False)] + [(x, False) for x, _ in left]
            else:
                items = ([(rim, True)] + [(x, False) for x, _ in right]
                         + [(x, True) for x in reversed(chain)] + left)
            pen.wire(face, items)
            self.faces.append(face)

        rims: list[_Rim] = []
        order = [0] + list(range(self.starts - 1, 0, -1))       # increasing angle goes back a start
        turn = 0.0
        for s in order:
            a, b = angle[s, flat + 1], angle[s, flat]
            while a + turn < (rims[-1].end - 1e-6 if rims else -1e9):
                turn += _TAU
            if level:
                rims.append(_Rim(self._closing[s, flat, e], False, a + turn, b + turn, True))
            else:
                face = surface(a, b, [(s, flat, 0.0)])
                rim = arc(face, foot[s, flat + 1], foot[s, flat], a, b)
                bound(face, [beside(face, s, flat, 0.0)], [(up(face, (s, flat + 1), a), True)],
                      [(up(face, (s, flat), b), True)], rim)
                rims.append(_Rim(rim, True, a + turn, b + turn, False))

            back = (s - 1) % self.starts
            gap = _TAU if s == 0 else 0.0       # the start before the first is the last, a turn on
            c = angle[back, flat + 1] + gap
            path = [(s, k, 0.0) for k in range(flat - 1, -1, -1)]
            path += [(back, k, gap) for k in range(self.count - 1, flat, -1)]
            face = surface(b, c, path)
            rim = arc(face, foot[s, flat], foot[back, flat + 1], b, c)
            chain = [beside(face, *piece) for piece in path]
            sides = ([], []) if level else ([(up(face, (s, flat), b), True)],
                                            [(up(face, (back, flat + 1), c), True)])
            bound(face, chain, *sides, rim)
            rims.append(_Rim(rim, True, b + turn, c + turn, False))
        return rims

    # ── closing it ──

    def _sleeve(self, e: int) -> list[_Rim]:
        """A plain cylinder carrying on from the circle the thread ends in."""
        from OCP.Geom import Geom_CylindricalSurface
        end, pen, rims = self.ends[e], self.pen, self.rims[e]
        z = end.z + (end.reach if e else -end.reach)
        a, b, r = rims[0].start, rims[0].start + _TAU, end.radius
        near = self._first_vertex(rims[0])
        x, y = r * math.cos(a), r * math.sin(a)
        far = pen.vertex((x, y, z))
        face = pen.face(Geom_CylindricalSurface(_upright(), r))
        seam = pen.line(near, far, (x, y, end.z), (x, y, z))
        step = 1 if e else -1
        right, left = _line2d(b, end.z, 0, step), _line2d(a, end.z, 0, step)
        pen.builder.UpdateEdge(seam, *((right, left) if e else (left, right)), face, pen.tolerance)
        circle = pen.edge(_circle(r, z), far, far, a, b)
        pen.on(circle, _line2d(0, z, 1, 0), face)
        for rim in rims:
            if rim.along:
                ends = np.array([[rim.end, end.z], [rim.start, end.z]])
                pen.on(rim.edge, _spline(ends, 0.0, 1.0, 1), face)
            else:
                first = _range(rim.edge)[0]
                pen.on(rim.edge, _line2d(rim.start - first, end.z, 1, 0), face)
        chain = [(q.edge, q.forward) for q in rims]
        if e:
            pen.wire(face, chain + [(seam, True), (circle, False), (seam, False)])
        else:
            pen.wire(face, [(circle, True), (seam, False)] + [(x, not f) for x, f in reversed(chain)]
                     + [(seam, True)])
        self.faces.append(face)
        return [_Rim(circle, True, a, b, False)]

    def _first_vertex(self, rim: _Rim):
        from OCP.TopExp import TopExp
        return TopExp.FirstVertex_s(rim.edge) if rim.forward else TopExp.LastVertex_s(rim.edge)

    def finish(self, low: bool = True, high: bool = True):
        """The thread with its ends closed off, as a solid; or with an end left open, as a shell
        to be set into a part."""
        from OCP.Geom import Geom_Plane
        from OCP.TopoDS import TopoDS
        from OCP.gp import gp_Dir, gp_Pnt
        for e, closed in ((0, low), (1, high)):
            end, rims, z = self.ends[e], self.rims[e], self.ends[e].z
            if end.reach > 0:
                rims = self._sleeve(e)
                z += end.reach if e else -end.reach
            if not closed:
                continue
            face = self.pen.face(Geom_Plane(gp_Pnt(0, 0, float(z)), gp_Dir(0, 0, 1)))
            self.pen.wire(face, [(q.edge, q.forward) for q in rims])
            self.faces.append(face if e else TopoDS.Face_s(face.Reversed()))
        return self.pen.solid(self.faces) if low and high else self.pen.shell(self.faces, closed=False)


def _range(edge) -> tuple[float, float]:
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    curve = BRepAdaptor_Curve(edge)
    return curve.FirstParameter(), curve.LastParameter()


# ── Threaded solids ──────────────────────────────────────────────────────────

def _cone_end(strips, z: float, outward: bool) -> End:
    """The chamfer that ends a thread at height *z*: about 45°, and flatter where the flanks are
    so steep that the cut would double back past itself on its way round."""
    root_r, crest_r = strips[0][0][0], strips[2][0][0]
    root, rise, crest, _ = (strip[-1][1] - strip[0][1] for strip in strips)
    pitch = strips[3][-1][1] - strips[0][0][1]
    slope = min(1.0, (rise + 0.8 * (crest if outward else root)) / (crest_r - root_r))
    radius = crest_r + 0.04 * pitch if outward else root_r - min(0.04 * pitch, 0.2 * root_r)
    return End(z, radius, slope)


def threaded_rod(t: Thread, length: float, origin=(0, 0, 0), axis=(0, 0, 1), internal: bool = False,
                 hand: str = "right", clearance: float = 0.0):
    """A threaded rod from *origin* along *axis*, chamfered at both ends.

    With *internal* it is the cutter for a threaded hole: the thread is the inside form, and both
    its ends are countersunk and a hair proud, so that a nut as long as the cutter opens cleanly at
    both faces, and a hole that ends inside the part has its last thread whole.
    """
    strips = _outline(t, internal, clearance)
    _check_turns(length, t)
    ends = _cone_end(strips, 0.0, internal), _cone_end(strips, length, internal)
    if internal:
        ends = tuple(_proud(e, way) for e, way in zip(ends, (-1, 1)))
    _note_thread(t, strips, internal, length, origin, axis, hand)
    return _placed(_wind(strips, t, *ends), origin, axis, hand)


def _proud(end: End, way: int) -> End:
    """A countersunk end carried a hair past the surface, along Z or against it."""
    return replace(end, z=end.z + 0.01 * way, radius=end.radius + 0.01 / end.slope)


def shank(t: Thread, length: float, plain: float, origin=(0, 0, 0), axis=(0, 0, -1)):
    """A screw's shank from *origin* along *axis*: smooth for *plain*, then threaded to a
    chamfered tip. With no smooth part the thread starts from a narrow neck, so that the screw goes
    into a tapped hole right up to its head."""
    strips = _outline(t, False, 0.0)
    neck = plain < 0.6 * t.pitch
    plain = max(plain, 0.6 * t.pitch)
    _check_turns(length - plain, t)
    run_out = replace(_cone_end(strips, plain, not neck), radius=strips[0 if neck else 2][0][0], reach=plain)
    _note_thread(t, strips, False, length, origin, axis, low=plain)
    return _placed(_wind(strips, t, run_out, _cone_end(strips, length, False)), origin, axis)


def _check_turns(length: float, t: Thread) -> None:
    if length / (t.pitch * t.starts) > MAX_TURNS:
        raise RecipeError(f"{length:g} mm of thread at a pitch of {t.pitch:g} mm is more than "
                          f"{MAX_TURNS} turns; make it shorter or coarser")


def _wind(strips, t: Thread, low: End, high: End):
    return _Winding(strips, t.pitch, t.starts, low, high).finish()


def _placed(shape, origin, axis, hand: str = "right", turn: float = 0.0):
    """A shape made about +Z turned by *turn* radians and moved to stand on *origin* along
    *axis*; mirrored for a left hand."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    return BRepBuilderAPI_Transform(shape, _standing(origin, axis, hand, turn), True).Shape()


def _frame(origin, axis, hand: str = "right", turn: float = 0.0) -> np.ndarray:
    """The same move as a matrix."""
    move = _standing(origin, axis, hand, turn)
    return np.array([[move.Value(i, j) for j in range(1, 5)] for i in range(1, 4)] + [[0.0, 0.0, 0.0, 1.0]])


def _standing(origin, axis, hand: str, turn: float):
    from OCP.gp import gp_Ax1, gp_Ax2, gp_Ax3, gp_Dir, gp_Pnt, gp_Trsf
    move = gp_Trsf()
    move.SetTransformation(gp_Ax3(gp_Ax2(gp_Pnt(*(float(c) for c in origin)),
                                         gp_Dir(*(float(c) for c in axis)))), gp_Ax3())
    if hand == "left":
        flip = gp_Trsf()
        flip.SetMirror(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 1, 0)))
        move = move.Multiplied(flip)
    if turn:
        spin = gp_Trsf()
        spin.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), turn)
        move = move.Multiplied(spin)
    return move


# ── Setting a thread into a part ─────────────────────────────────────────────
# Cutting a thread out of a part with a boolean works, but costs a tenth of a second a hole. A
# plain cylinder is quick to cut, though, and the circles it leaves are circles the thread's own
# faces can end in. So the part is cut with plain cylinders and their walls are then swapped for
# threads. Where a wall isn't a plain tube between flat faces (a sloping surface, another hole
# breaking in), the boolean does it after all.

@dataclass
class _Tube:
    """A round wall of a part: its axis, and the two circles that bound it."""
    face: object
    origin: np.ndarray         # on the axis, level with the first circle
    axis: np.ndarray           # unit, from the first circle to the second
    radius: float
    length: float
    circles: tuple             # the two edges
    inside: bool               # the wall of a hole, not of a boss

    def flipped(self) -> _Tube:
        return replace(self, origin=self.origin + self.axis * self.length, axis=-self.axis,
                       circles=self.circles[::-1])


def _tubes(body, broken: bool = False) -> list[_Tube]:
    """Every full cylinder in *body* that ends in two whole circles square to its axis; with
    *broken*, also those with a piece missing (a flat, a slot, a hole in the side), which have no
    circles."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Circle, GeomAbs_Cylinder
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopoDS import TopoDS

    out, pieces = [], []
    for f in _explore(body, TopAbs_FACE):
        face = TopoDS.Face_s(f)
        surface = BRepAdaptor_Surface(face, False)
        if surface.GetType() != GeomAbs_Cylinder:
            continue
        cylinder = surface.Cylinder()
        axis = _xyz(cylinder.Axis().Direction())
        # A cylinder's surface faces away from its axis; a hole's wall is turned over.
        hole = (face.Orientation() == TopAbs_REVERSED) == cylinder.Direct()
        circles, other = [], False
        for e in _explore(face, TopAbs_EDGE):
            edge = TopoDS.Edge_s(e)
            if BRep_Tool.IsClosed_s(edge, face):
                continue                        # the seam
            curve = BRepAdaptor_Curve(edge)
            whole = (curve.GetType() == GeomAbs_Circle
                     and abs(curve.LastParameter() - curve.FirstParameter() - _TAU) < 1e-6)
            if not whole or abs(abs(_xyz(curve.Circle().Axis().Direction()) @ axis) - 1) > 1e-9:
                other = True
                break
            circles.append((edge, _xyz(curve.Circle().Location())))
        if other or len(circles) != 2:
            if broken:
                pieces.append((face, _xyz(cylinder.Location()), axis, cylinder.Radius(), hole))
            continue
        (a, p), (b, q) = sorted(circles, key=lambda c: float(c[1] @ axis))
        length = float((q - p) @ axis)
        if length > 1e-6:
            out.append(_Tube(face, p, axis, cylinder.Radius(), length, (a, b), hole))
    return out + _pieced(pieces)


def _pieced(pieces: list[tuple]) -> list[_Tube]:
    """Cylinders from what is left of them: faces on one axis, of one radius, that go more than
    half way round. A rounded corner doesn't."""
    from OCP.BRepTools import BRepTools
    groups: list[list] = []
    for face, at, axis, radius, hole in pieces:
        u0, u1, v0, v1 = BRepTools.UVBounds_s(face)
        z0, z1 = float(at @ axis) + v0, float(at @ axis) + v1
        foot = at - (at @ axis) * axis
        for g in groups:
            if (g[4] == hole and abs(g[3] - radius) < 1e-6 and abs(abs(g[2] @ axis) - 1) < 1e-9
                    and np.linalg.norm(g[1] - foot) < 1e-6):
                if g[2] @ axis < 0:
                    z0, z1 = -z1, -z0
                g[5].append((u1 - u0, z0, z1))
                break
        else:
            groups.append([face, foot, axis, radius, hole, [(u1 - u0, z0, z1)]])
    out = []
    for face, foot, axis, radius, hole, spans in groups:
        low, high = min(z for _, z, _ in spans), max(z for _, _, z in spans)
        if high - low > 1e-6 and sum(u * (z1 - z0) for u, z0, z1 in spans) > 0.55 * _TAU * (high - low):
            out.append(_Tube(face, foot + low * axis, axis, radius, high - low, (), hole))
    return out


def _explore(shape, kind) -> list:
    from OCP.TopExp import TopExp_Explorer
    out, ex = [], TopExp_Explorer(shape, kind)
    while ex.More():
        out.append(ex.Current())
        ex.Next()
    return out


def _xyz(p) -> np.ndarray:
    return np.array([p.X(), p.Y(), p.Z()])


class _ShapeMap:
    """A dictionary from shapes, whichever way round they are used."""

    def __init__(self):
        from OCP.TopTools import TopTools_IndexedMapOfShape
        self.index, self.values = TopTools_IndexedMapOfShape(), {}

    def get(self, shape, default=None):
        return self.values.get(self.index.FindIndex(shape), default)

    def put(self, shape, value) -> None:
        self.values[self.index.Add(shape)] = value

    def items(self):
        return [(self.index.FindKey(i), v) for i, v in self.values.items()]


class _Setting:
    """A part whose round walls are being swapped for threads."""

    def __init__(self, body):
        from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
        from OCP.TopExp import TopExp
        from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape
        self.body = body
        self.beside = TopTools_IndexedDataMapOfShapeListOfShape()
        TopExp.MapShapesAndAncestors_s(body, TopAbs_EDGE, TopAbs_FACE, self.beside)
        self.faces = _ShapeMap()      # face → the faces that take its place
        self.circles = _ShapeMap()    # circle → the edges that take its place

    def flat_beside(self, circle, wall):
        """The flat face across *circle* from *wall*, or None if what is there isn't flat."""
        from OCP.BRepAdaptor import BRepAdaptor_Surface
        from OCP.GeomAbs import GeomAbs_Plane
        from OCP.TopoDS import TopoDS
        others = [f for f in each(self.beside.FindFromKey(circle)) if not f.IsSame(wall)]
        if len(others) != 1:
            return None
        face = TopoDS.Face_s(others[0])
        return face if BRepAdaptor_Surface(face, False).GetType() == GeomAbs_Plane else None

    def swap(self, tube: _Tube, faces: list, floor=None) -> None:
        """Put *faces* where a tube's wall was (and the *floor* of a blind hole, if given). The
        faces' loose edges lie in the planes of the tube's two circles, and take their place."""
        self.faces.put(tube.face, faces)
        loose = [(e, float((_middle(e) - tube.origin) @ tube.axis)) for e in _loose_edges(faces)]
        for circle, at in zip(tube.circles, (0.0, tube.length)):
            here = [e for e, z in loose if abs(z - at) < 1e-5]
            if here:
                self.circles.put(circle, here)
        if floor is not None:
            self.faces.put(floor, [])

    def finish(self):
        """The part again with everything swapped."""
        from OCP.BRep import BRep_Builder
        from OCP.TopAbs import TopAbs_SHELL, TopAbs_SOLID
        from OCP.TopoDS import TopoDS_Compound, TopoDS_Shell, TopoDS_Solid

        for circle, _ in self.circles.items():
            for f in each(self.beside.FindFromKey(circle)):
                if self.faces.get(f) is None:
                    self.faces.put(f, [self._rebounded(f)])
        b, solids = BRep_Builder(), []
        for solid in _explore(self.body, TopAbs_SOLID):
            made = TopoDS_Solid()
            b.MakeSolid(made)
            for shell in _explore(solid, TopAbs_SHELL):
                fresh = TopoDS_Shell()
                b.MakeShell(fresh)
                for f in _faces(shell):
                    swapped = self.faces.get(f)
                    for g in [f] if swapped is None else swapped:
                        b.Add(fresh, g)
                fresh.Closed(True)
                b.Add(made, fresh)
            solids.append(made)
        if len(solids) == 1:
            return solids[0]
        out = TopoDS_Compound()
        b.MakeCompound(out)
        for made in solids:
            b.Add(out, made)
        return out

    def _rebounded(self, face):
        """A flat face with its replaced circles, each the whole of one loop, drawn again in the
        edges that replace them, run the other way from how the new faces run them."""
        from OCP.BRep import BRep_Builder
        from OCP.TopAbs import TopAbs_EDGE, TopAbs_FORWARD, TopAbs_WIRE
        from OCP.TopoDS import TopoDS, TopoDS_Wire
        b = BRep_Builder()
        out = TopoDS.Face_s(face.EmptyCopied().Oriented(TopAbs_FORWARD))
        for wire in _explore(face.Oriented(TopAbs_FORWARD), TopAbs_WIRE):
            edges = _explore(wire, TopAbs_EDGE)
            fresh = self.circles.get(edges[0]) if len(edges) == 1 else None
            if fresh is not None:
                wire = TopoDS_Wire()
                b.MakeWire(wire)
                for e in fresh:
                    # reversed against the new faces, and again if this face itself is turned over
                    b.Add(wire, e.Reversed() if face.Orientation() == TopAbs_FORWARD else e)
                wire.Closed(True)
            b.Add(out, wire)
        return out.Oriented(face.Orientation())


def _faces(shape) -> list:
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopoDS import TopoDS
    return [TopoDS.Face_s(f) for f in _explore(shape, TopAbs_FACE)]


def _loose_edges(faces) -> list:
    """The edges only one of *faces* uses, each the way round that face uses it."""
    from OCP.TopAbs import TopAbs_EDGE
    seen = _ShapeMap()
    for f in faces:
        for e in _explore(f, TopAbs_EDGE):
            seen.put(e, seen.get(e, []) + [e])
    return [uses[0] for _, uses in seen.items() if len(uses) == 1]


def _middle(edge) -> np.ndarray:
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.TopoDS import TopoDS
    c = BRepAdaptor_Curve(TopoDS.Edge_s(edge))
    return _xyz(c.Value((c.FirstParameter() + c.LastParameter()) / 2))


# ── Tapped holes ─────────────────────────────────────────────────────────────

MAX_TAPPED_TURNS = 600     # turns of modelled thread a part's tapped holes may have in all


def hole_thread(s: dict, through: float) -> tuple[Thread, float | None, float, float, str]:
    """What a hole step asks for: (thread, depth or None for through, thread depth, clearance,
    hand). *through* is how far a through hole might go."""
    t = _in_recipe_units(read_thread(s["thread"]))
    if "diameter" in s or "radius" in s:
        raise RecipeError("with \"thread\" the hole's size is worked out from the thread; leave out "
                          "\"diameter\"")
    depth = _length(s, "depth") if s.get("depth") is not None else None
    if "thread_depth" in s:
        wanted = _length(s, "thread_depth")
        if depth is not None and wanted > depth + 1e-9:
            raise RecipeError(f"\"thread_depth\" {wanted:g} is deeper than the hole, {depth:g}")
    elif depth is None:
        wanted = through
    else:
        # A tap can't cut to the bottom of a blind hole: leave it two pitches, if there is room.
        wanted = depth - min(2 * t.pitch * t.starts, 0.25 * depth)
    return t, depth, wanted, *_fit_options(s)


def modelled(s: dict, body) -> bool:
    """Whether a hole step's thread is to be cut for real, rather than only drilled for."""
    if s.get("thread") is None or _PLAIN.get():
        return False
    kind = s.get("threads", "modelled")
    if kind not in ("modelled", "cosmetic"):
        raise RecipeError("\"threads\" must be \"modelled\" (real threads) or \"cosmetic\" (only the tap "
                          "drill's hole)")
    return kind == "modelled" and _tapped_turns(s, body) <= MAX_TAPPED_TURNS


def drill_for(s: dict, body, warnings: list[str], label: str) -> float:
    """The diameter to drill for a hole step's thread; warns if the thread itself will be left
    out because the part would have too many."""
    if s.get("threads") != "cosmetic" and not _PLAIN.get() and not modelled(s, body):
        warnings.append(f"{label}: this many tapped holes would make the part slow to build and to view, so "
                        f"they are drilled at the tap drill size without their threads. Use fewer or "
                        f"shorter threads (\"thread_depth\"), or \"threads\": \"cosmetic\" to say it is "
                        f"meant.")
    return tap_drill(hole_thread(s, 1.0)[0])


def _tapped_turns(s: dict, body) -> float:
    """Turns of thread the part would have with this step's holes tapped as well."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_BSplineSurface

    from .build import _bounds
    lo, hi = _bounds(body)
    along = np.abs(_direction(s.get("direction", "-z"), "direction"))
    t, _, thread_depth, _, _ = hole_thread(s, float((hi - lo) @ along))
    at = s.get("at")
    holes = len(at) if isinstance(at, list) and at and isinstance(at[0], list) else 1
    pattern = s.get("pattern")
    if isinstance(pattern, dict):
        for key in ("count", "count2"):
            if isinstance(pattern.get(key), int):
                holes *= max(1, pattern[key])
    there = sum(1 for f in _faces(body)
                if BRepAdaptor_Surface(f, False).GetType() == GeomAbs_BSplineSurface) / 4
    return there + holes * thread_depth / (t.pitch * t.starts)


def _mouth(strips, s: dict, z: float) -> End:
    """How a tapped hole opens: a light countersink just past the thread's crests, or the one the
    step asks for if it is wider than that."""
    plain, sink = _cone_end(strips, z, True), s.get("countersink")
    if sink and sink["diameter"] / 2 > plain.radius:
        return End(z, sink["diameter"] / 2, 1 / math.tan(math.radians(sink.get("angle", 90.0)) / 2))
    return plain


def tap(body, groups: list[list], s: dict):
    """*body* with a hole step's tapped holes in it. *groups* are the step's tools, one list for
    each hole: the tap drill, which says where the hole is, and anything else (a counterbore)."""
    with _step(s):
        t, depth, thread_depth, clearance, hand = hole_thread(s, MAX_LENGTH)
        drill = tap_drill(t)
        strips = _outline(t, True, clearance, drill)
        for core in (_tubes(g[0])[0] for g in groups):
            _note_thread(t, strips, True, min(thread_depth, core.length), core.origin, core.axis, hand, drill / 2)
    tapped, cut = _tap(body, groups, s, 0.0)
    if not cut or _watertight(tapped) or not _watertight(body):
        return tapped
    # A thread whose crest just grazes another hole leaves slivers the mesher can't close. A
    # hundredth of the pitch more room, far less than any tap or printer holds, moves it clear.
    for spare in (0.01, 0.02):
        again, _ = _tap(body, groups, s, spare)
        if _watertight(again):
            return again
    return tapped


def _watertight(shape) -> bool:
    """Whether the part closes when it is exported as triangles."""
    from .export import open_edges, tessellate, weld
    return all(open_edges(weld(b).triangles) == 0 for b in tessellate(shape))


def _tap(body, groups: list[list], s: dict, spare: float):
    """What :func:`tap` makes, with *spare* pitches more clearance, and whether any hole had to be
    cut as a solid thread."""
    from .build import _boolean, _bounds
    cores = [_tubes(g[0])[0] for g in groups]
    t, depth, thread_depth, clearance, hand = hole_thread(s, MAX_LENGTH)
    strips = _outline(t, True, clearance + spare * t.pitch, tap_drill(t))
    mouth = _mouth(strips, s, 0.0)
    wide = max(mouth.radius, _cone_end(strips, 0.0, True).radius)
    corners = np.array(np.meshgrid(*zip(*_bounds(body)))).reshape(3, -1).T
    shells: dict = {}

    def wind(low: End, threaded: float, length: float) -> _Winding:
        """The thread of a hole *length* deep: plain below *threaded*, at the drill's size."""
        high = replace(_cone_end(strips, min(threaded, length), False), radius=strips[0][0][0],
                       reach=max(0.0, length - threaded))
        return _Winding(strips, t.pitch, t.starts, low, high)

    def fitted(setting: _Setting, core: _Tube):
        """Threads for one hole's walls, [(wall, faces, floor)]; None if they don't suit."""
        mine = [w for w in _tubes(setting.body) if w.inside and abs(w.radius - wide) < 1e-6
                and _in_line(w, core)]
        if not mine or ((depth is not None or "thread_depth" in s) and len(mine) > 1):
            return None
        out = []
        for w in mine:
            w = w if w.axis @ core.axis > 0 else w.flipped()
            near, far = (setting.flat_beside(c, w.face) for c in w.circles)
            blind = depth is not None
            if near is None or far is None or (blind and len(_loose_edges([far])) > 1):
                return None
            start = float((w.origin - core.origin) @ core.axis)
            left = thread_depth - start
            key = (round(w.length, 7), None if not blind and left >= w.length else round(left, 7))
            if key not in shells:               # a row of holes is one thread, copied
                shells[key] = (wind(mouth, left, w.length).finish(False, blind) if key[1] is not None
                               else _Winding(strips, t.pitch, t.starts, mouth,
                                             _cone_end(strips, w.length, True)).finish(False, False))
            # Turned so that a screw going through two walls meets one thread, not two.
            faces = [f.Reversed() for f in _faces(_placed(shells[key], w.origin, w.axis, hand,
                                                          start * _TAU / (t.pitch * t.starts)))]
            out.append((w, faces, far if blind else None))
        return out

    def cutter(core: _Tube):
        """The whole hole as one solid, for the holes whose walls don't suit."""
        length = min(core.length, max(t.pitch, float(((corners - core.origin) @ core.axis).max())) + 2 * t.pitch
                     if depth is None else depth)
        low = _proud(mouth, -1)
        _check_turns(min(thread_depth, length), t)
        return _placed(wind(low, thread_depth, length).finish(), core.origin, core.axis, hand)

    misfits: set[int] = set()
    while True:
        tools = []
        for n, (core, group) in enumerate(zip(cores, groups)):
            tools.append(cutter(core) if n in misfits else _cylinder(core, wide))
            if s.get("counterbore"):
                tools += group[1:]
        setting = _Setting(_boolean("cut", body, tools))
        plans = {n: fitted(setting, core) for n, core in enumerate(cores) if n not in misfits}
        if all(plan is not None for plan in plans.values()):
            break
        misfits |= {n for n, plan in plans.items() if plan is None}
    for plan in plans.values():
        for w, faces, floor in plan:
            setting.swap(w, faces, floor)
    return setting.finish() if plans else setting.body, bool(misfits)


def _cylinder(core: _Tube, radius: float):
    """A cylinder round a hole's axis, from a hair above its mouth to its bottom."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder

    from .build import _EPS, _ax2
    return BRepPrimAPI_MakeCylinder(_ax2(core.origin - _EPS * core.axis, core.axis), radius,
                                    core.length + _EPS).Shape()


def _in_line(a: _Tube, b: _Tube) -> bool:
    """Whether *a* lies on *b*'s axis, somewhere along *b*."""
    gap = a.origin - b.origin
    along = float(gap @ b.axis)
    return (abs(abs(float(a.axis @ b.axis)) - 1) < 1e-9
            and float(np.linalg.norm(gap - along * b.axis)) < 1e-6
            and -a.length - 0.1 < along < b.length + 0.1 + a.length)


# ── The steps ────────────────────────────────────────────────────────────────

def _in_recipe_units(t: Thread) -> Thread:
    from .build import UNIT_MM
    k = 1 / UNIT_MM.get()
    return t if k == 1 else replace(t, major=t.major * k, pitch=t.pitch * k, play=t.play * k,
                                    minor=None if t.minor is None else t.minor * k)


def _fit_options(s: dict) -> tuple[float, str]:
    clearance = _number(s, "clearance", default=0.0)
    if clearance < 0:
        raise RecipeError("\"clearance\" can't be negative")
    hand = s.get("hand", "right")
    if hand not in ("right", "left"):
        raise RecipeError("\"hand\" must be \"right\" or \"left\"")
    return clearance, hand


def _step_thread(s: dict, diameter: float | None = None) -> Thread:
    """The thread a step asks for: a "size", or a diameter (the step's, or the round face it goes
    on) and "pitch"; with its "form" and "starts"."""
    from .build import UNIT_MM, _count
    unit = UNIT_MM.get()
    form = s.get("form")
    if form is not None and form not in FORMS:
        raise RecipeError(f"\"form\" must be one of {', '.join(FORMS)}")
    if "size" in s:
        if "pitch" in s or "diameter" in s:
            raise RecipeError("give \"size\", or \"diameter\" and \"pitch\", not both")
        t = _in_recipe_units(read_thread(s["size"]))
        if "depth" in s and not form and t.form != "rounded":
            form = "printable"
        if form and form != t.form:
            t = replace(t, form=form, minor=None, play=_crest_play(form, t.pitch * unit) / unit)
    else:
        d = _length(s, "diameter") if diameter is None else diameter
        if "pitch" not in s:
            raise RecipeError("say which thread: \"size\", or \"pitch\" alone for a thread on this diameter; for a "
                              f"size, {_HOW_TO_WRITE}")
        pitch = _length(s, "pitch")
        form = form or ("printable" if "depth" in s else "iso")
        t = Thread(d, pitch, form, play=_crest_play(form, pitch * unit) / unit)
    if "starts" in s:
        if _count(s, "starts") > 12:
            raise RecipeError("\"starts\" can be at most 12")
        if t.starts not in (1, s["starts"]):
            raise RecipeError(f"{s['size']!r} already has {t.starts} starts; leave out \"starts\"")
        t = replace(t, starts=s["starts"])
    if "depth" in s:
        t = replace(t, depth=_length(s, "depth"), minor=None)
    return t


def _rod_step(s: dict):
    t = _step_thread(s)
    clearance, hand = _fit_options(s)
    inside = s.get("mode") == "cut"
    if _PLAIN.get():
        from .build import _primitive
        r = _outline(t, inside, clearance)[0 if inside else 2][0][0]
        return _primitive("cylinder", {"radius": r, "height": s.get("length"), "base": s.get("base", [0, 0, 0]),
                                       "axis": s.get("axis", "+z")})
    return threaded_rod(t, _length(s, "length"), _point(s, "base"), _direction(s.get("axis", "+z"), "axis"),
                        internal=inside, hand=hand, clearance=clearance)


def _thread_step(s: dict, body, warnings: list[str], label: str):
    """Cut a thread on a round face the part already has.

    It runs over a chamfer or rounding at the end it starts from. A rest of the face shorter than
    the pitch is threaded too: it would only be a ring that the mate runs into.
    """
    tube = _round_face(s, body)
    d = 2 * tube.radius
    t = _step_thread(s, d)
    clearance, hand = _fit_options(s)
    kind = "hole" if tube.inside else "cylinder"
    if tube.inside:
        if "size" not in s:                     # the bore is the tap drill's, not the major diameter
            larger = replace(t, major=d + t.pitch)
            t = replace(t, major=d + larger.major - tap_drill(larger))
        drill = tap_drill(t)
        if not 0.6 * drill < d < drill + 0.7 * (t.major - drill):
            raise RecipeError(f"the hole there is {d:.4g} across; {_called(s, t)} needs one of {drill:.4g}")
        strips = _outline(t, True, clearance, max(d, drill))
    else:
        if not t.major - 0.1 * t.pitch < d < t.major + 0.5 * t.pitch:
            raise RecipeError(f"the cylinder there is {d:.4g} across; {_called(s, t)} needs one of {t.major:.4g}")
        strips = _outline(t, False, clearance)

    setting = _Setting(body)
    most = max(2 * t.pitch, 0.2 * d)
    eases = _ease(setting, tube, most), _ease(setting, tube.flipped(), most)
    before, after = (e.reach for e in eases)
    whole = before + tube.length + after
    length = _length(s, "length") if "length" in s else whole
    if length > whole + 1e-6:
        raise RecipeError(f"\"length\" {length:g} is longer than the {kind}, which is {whole:.4g} from end to end")
    if before + tube.length - length < t.pitch:
        length = whole
    _check_turns(length, t)
    place = replace(tube, origin=tube.origin - before * tube.axis, length=length)
    _check_wall(body, tube, strips, min(length - before, tube.length), kind)
    _note_thread(t, strips, tube.inside, length, place.origin, place.axis, hand, tube.radius)
    if _PLAIN.get():
        return body

    # A chamfer wider than the thread's own takes its place, and stays as it was.
    ends = [_cone_end(strips, z, tube.inside) for z in (0.0, length)]
    for k, ease in enumerate(eases):
        wider = ease.radius > ends[k].radius if tube.inside else ease.radius < ends[k].radius
        if ease.slope and wider and (k == 0 or length == whole):
            ends[k] = End(ends[k].z, ease.radius, ease.slope)
    # (A face that is cut into can't be turned down to a plain one first: the cut would be lost.)
    result = _swapped(body, place, strips, ends, t, hand) if tube.circles else None
    if result is None:
        result = _carved(body, place, strips, t, hand)
    if result is None:
        raise RecipeError(f"couldn't cut the thread into the {kind} there: its faces meet those beside it in a way "
                          f"the kernel can't work out. Thread it before the steps that shape it, or change the "
                          f"\"length\" a little")
    return result


def _swapped(body, place: _Tube, strips, ends: list[End], t: Thread, hand: str):
    """The quick way, for a round face between flat or chamfered ends; None if this isn't."""
    from .build import _EPS, _boolean, _is_valid
    # First plain: a hole opened out to the thread's mouth, or a boss turned down to its tip.
    radius = (max if place.inside else min)(e.radius for e in ends)
    if place.inside:
        tool = _cylinder(place, radius)
    else:
        longer = replace(place, origin=place.origin - place.axis, length=place.length + 2)
        tool = _boolean("cut", _cylinder(place, place.radius + _EPS), [_cylinder(longer, radius)])
    setting = _Setting(_boolean("cut", body, [tool]))
    wall = next((w for w in _tubes(setting.body) if w.inside == place.inside and abs(w.radius - radius) < 1e-6
                 and _in_line(w, place) and abs(w.length - place.length) < 1e-5), None)
    if wall is None or any(setting.flat_beside(c, wall.face) is None for c in wall.circles):
        return None
    wall = wall if wall.axis @ place.axis > 0 else wall.flipped()
    shell = _Winding(strips, t.pitch, t.starts, *ends).finish(False, False)
    faces = _faces(_placed(shell, wall.origin, wall.axis, hand))
    setting.swap(wall, [f.Reversed() for f in faces] if place.inside else faces)
    result = setting.finish()
    return result if _is_valid(result) else None


def _carved(body, place: _Tube, strips, t: Thread, hand: str):
    """The slow way, for a face with a wide chamfer, a rounding or something cut into it: the
    thread as a solid, taken from the part. None if what comes out isn't sound."""
    from .build import _boolean, _count_solids, _is_valid
    pieces = _count_solids(body)
    # A hair of the pitch wider or narrower, where the thread only grazes an edge that is there.
    for spare in (0.0, 0.004, 0.011):
        strips = [[(r + (spare if place.inside else -spare) * t.pitch, z) for r, z in strip] for strip in strips]
        ends = _cone_end(strips, 0.0, place.inside), _cone_end(strips, place.length, place.inside)
        if place.inside:
            ends = tuple(_proud(e, way) for e, way in zip(ends, (-1, 1)))
            tool = _placed(_wind(strips, t, *ends), place.origin, place.axis, hand)
        else:
            rod = _placed(_wind(strips, t, *ends), place.origin, place.axis, hand)
            tool = _boolean("cut", _cylinder(place, place.radius + 0.1 * t.pitch), [rod])
        result = _boolean("cut", body, [tool])
        if _is_valid(result) and _count_solids(result) == pieces and _watertight(result):
            return result
    return None


def _check_wall(body, tube: _Tube, strips, length: float, kind: str) -> None:
    """Raises RecipeError if the thread would come out through a wall too thin for it, saying where."""
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.gp import gp_Pnt
    from OCP.TopAbs import TopAbs_OUT

    solid = BRepClass3d_SolidClassifier(body)
    if not tube.circles:
        return                                  # what cuts into it already isn't a thin wall
    deepest = strips[2 if tube.inside else 0][0][0]
    side = np.cross(tube.axis, [1.0, 0, 0] if abs(tube.axis[0]) < 0.9 else [0, 1.0, 0])
    side /= np.linalg.norm(side)
    across = np.cross(tube.axis, side)

    def empty(r: float, angle: float, z: float) -> bool:
        p = tube.origin + z * tube.axis + r * (math.cos(angle) * side + math.sin(angle) * across)
        solid.Perform(gp_Pnt(*p.tolist()), 1e-7)
        return solid.State() == TopAbs_OUT

    inwards = 1 if tube.inside else -1
    skin = tube.radius + inwards * 0.02 * abs(deepest - tube.radius)
    for z in (0.08 * length, 0.5 * length, 0.92 * length):
        for angle in np.linspace(0, _TAU, 24, endpoint=False):
            if empty(deepest, angle, z) and not empty(skin, angle, z):
                solid_to, hollow = skin, deepest
                for _ in range(20):
                    mid = (solid_to + hollow) / 2
                    solid_to, hollow = (solid_to, mid) if empty(mid, angle, z) else (mid, hollow)
                at = tube.origin + z * tube.axis + hollow * (math.cos(angle) * side + math.sin(angle) * across)
                raise RecipeError(
                    f"the wall of the {kind} there is too thin: the thread goes {abs(deepest - tube.radius):.3g} deep, "
                    f"and near [{', '.join(f'{c + 0.0:.4g}' for c in at.round(3))}] the wall is only "
                    f"{abs(solid_to - tube.radius):.3g} thick. Make it thicker, or use a finer pitch or a smaller "
                    f"\"depth\"")


def _called(s: dict, t: Thread) -> str:
    return str(s["size"]) if "size" in s else f"a thread of pitch {t.pitch:g}"


def _round_face(s: dict, body) -> _Tube:
    """The cylinder a thread step means, turned to start from the end a tool could come from."""
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.gp import gp_Pnt
    from OCP.TopAbs import TopAbs_IN
    near = _vec(s["near"], 3, "near") if "near" in s else None
    tubes = _tubes(body, broken=near is not None) or _tubes(body, broken=True)
    if not tubes:
        raise RecipeError("the part has no round face: that needs a cylinder or a hole")
    if near is None and len(tubes) > 1:
        raise RecipeError(f"the part has {len(tubes)} round faces; say which one with \"near\": "
                          "[x, y, z], a point on it at the end to start from")

    def away(tube: _Tube) -> float:
        along = float((near - tube.origin) @ tube.axis)
        out = float(np.linalg.norm(near - tube.origin - along * tube.axis)) - tube.radius
        return math.hypot(out, max(0.0, -along, along - tube.length))

    tube = tubes[0] if near is None else min(tubes, key=away)
    if near is not None and away(tube) > max(1.0 * tube.radius, 1.0):
        raise RecipeError("no plain round face is near that point; \"near\" is a point on the cylinder or "
                          "hole meant")

    inside = BRepClass3d_SolidClassifier(body)
    side = np.cross(tube.axis, [1.0, 0, 0] if abs(tube.axis[0]) < 0.9 else [0, 1.0, 0])
    side *= tube.radius * (1.03 if tube.inside else 0.97) / np.linalg.norm(side)

    def open_end(q: _Tube) -> bool:
        inside.Perform(gp_Pnt(*(q.origin - 0.02 * q.radius * q.axis + side).tolist()), 1e-7)
        return inside.State() != TopAbs_IN

    ends = [tube, tube.flipped()]
    ends = [q for q in ends if open_end(q)] or ends
    return ends[0] if near is None else min(ends, key=lambda q: float((near - q.origin) @ q.axis))


@dataclass(frozen=True)
class _Ease:
    """The chamfer or rounding a cylinder starts with: how far it carries on past it, the radius it
    ends at, and for a chamfer its height for each millimetre of radius."""
    reach: float = 0.0
    radius: float = 0.0
    slope: float | None = None


def _ease(setting: _Setting, tube: _Tube, most: float) -> _Ease:
    """What eases the way on to the start of a cylinder; nothing if what is there doesn't, or is
    longer than *most*: a tapered body, say."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Cone, GeomAbs_Cylinder, GeomAbs_Plane
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_VERTEX
    from OCP.TopoDS import TopoDS
    best = _Ease()
    for edge in tube.circles[:1] or _explore(tube.face, TopAbs_EDGE):
        for f in each(setting.beside.FindFromKey(edge)):
            kind = BRepAdaptor_Surface(TopoDS.Face_s(f), False).GetType()
            if f.IsSame(tube.face) or kind in (GeomAbs_Plane, GeomAbs_Cylinder):
                continue
            for v in _explore(f, TopAbs_VERTEX):
                off = _xyz(BRep_Tool.Pnt_s(TopoDS.Vertex_s(v))) - tube.origin
                along = float(off @ tube.axis)
                radius = float(np.linalg.norm(off - along * tube.axis))
                clear = radius - tube.radius if tube.inside else tube.radius - radius
                if along < -1e-6 and clear > 1e-6 and best.reach < -along <= most:
                    best = _Ease(-along, radius, -along / clear if kind == GeomAbs_Cone else None)
    return best


# ── Winding a profile ────────────────────────────────────────────────────────
# A helical gear, a spring and an auger are all one outline carried along by a moving frame: an
# origin and two directions, each a smooth function of time. A point (a, b) of the outline goes
# to O(t) + a·X(t) + b·Y(t), which is again simple enough to write down as splines.

@dataclass(frozen=True)
class _Piece:
    """One edge of an outline: a spline in the frame's own (a, b)."""
    poles: np.ndarray
    degree: int

    def back(self) -> _Piece:
        return _Piece(self.poles[::-1], self.degree)


def _sweep(loops: list[list[_Piece]], legs: list, size: float):
    """The solid *loops* make when carried along *legs*.

    The first loop is the outside, anticlockwise about the way it moves; the rest are holes,
    clockwise. A leg is (frame, spans): frame(t) gives the arrays (O, X, Y) for t in 0…1, and the
    next leg starts where the last one ended.
    """
    from OCP.gp import gp_Dir, gp_Pnt
    from OCP.Geom import Geom_Plane
    from OCP.TopoDS import TopoDS

    pen, faces = _Pen(size), []
    frames = [[_fit(lambda t, i=i: frame(t)[i], 0.0, 1.0, spans) for i in range(3)] for frame, spans in legs]
    stops = [tuple(f[0] for f in frames[0])] + [tuple(f[-1] for f in leg) for leg in frames]

    def at(stop, poles):
        o, x, y = stop
        return o + poles[:, :1] * x + poles[:, 1:] * y

    caps: list[list] = [[], []]
    for loop in loops:
        n = len(loop)
        corners = [[pen.vertex(at(stop, piece.poles[:1])[0]) for piece in loop] for stop in stops]
        rings = [[pen.edge(_spline(at(stop, piece.poles), 0.0, 1.0, piece.degree),
                           corners[i][k], corners[i][(k + 1) % n], 0.0, 1.0) for k, piece in enumerate(loop)]
                 for i, stop in enumerate(stops)]
        for i, (o, x, y) in enumerate(frames):
            rails = [pen.edge(_spline(o + p.poles[0, 0] * x + p.poles[0, 1] * y, 0.0, 1.0),
                              corners[i][k], corners[i + 1][k], 0.0, 1.0) for k, p in enumerate(loop)]
            for k, piece in enumerate(loop):
                a, b = piece.poles[:, :1], piece.poles[:, 1:]
                grid = o[None] + a[:, :, None] * x[None] + b[:, :, None] * y[None]
                face = pen.face(_patch(grid, 0.0, 1.0, piece.degree, across=_DEGREE))
                low, high, left, right = rings[i][k], rings[i + 1][k], rails[k], rails[(k + 1) % n]
                pen.on(low, _line2d(0, 0, 1, 0), face)
                pen.on(high, _line2d(0, 1, 1, 0), face)
                pen.on(left, _line2d(0, 0, 0, 1), face)
                pen.on(right, _line2d(1, 0, 0, 1), face)
                pen.wire(face, [(low, True), (right, True), (high, False), (left, False)])
                faces.append(face)
        caps[0].append(rings[0])
        caps[1].append(rings[-1])
    for (o, x, y), rings, last in ((stops[0], caps[0], False), (stops[-1], caps[1], True)):
        normal = np.cross(x, y)
        face = pen.face(Geom_Plane(gp_Pnt(*o.tolist()), gp_Dir(*normal.tolist())))
        for ring in rings:
            pen.wire(face, [(e, True) for e in ring])
        faces.append(face if last else TopoDS.Face_s(face.Reversed()))
    return pen.solid(faces)


def _curve_piece(f, size: float) -> _Piece:
    """A piece through f(t), t in 0…1, where f gives (a, b)."""
    return _Piece(_fit_closely(f, 3e-8 * max(size, 10.0)), _DEGREE)


def _line_piece(p, q) -> _Piece:
    return _Piece(np.array([p, q], dtype=float), 1)


def _helix_step(s: dict):
    """Any profile wound round an axis: [distance from the axis, height along it]."""
    from .build import _profile_face
    face = _profile_face(s.get("profile"), "XZ", 0.0)
    pitch = _length(s, "pitch")
    if "turns" in s and "height" in s:
        raise RecipeError("give \"turns\" or \"height\", not both")
    turns = _length(s, "turns") if "turns" in s else _length(s, "height") / pitch
    if turns > MAX_TURNS:
        raise RecipeError(f"{turns:g} turns is more than the {MAX_TURNS} allowed")
    hand = _fit_options(s)[1]
    loops = _outlines(face)
    points = np.vstack([p.poles for loop in loops for p in loop])
    if points[:, 1].min() < 1e-6:
        raise RecipeError("the profile must be on one side of the axis: its first coordinate is the "
                          "distance from the axis, and must be more than zero")
    tall = float(np.ptp(points[:, 0]))
    if turns > 1 and tall > pitch * (1 - 1e-6):
        raise RecipeError(f"the profile is {tall:.4g} tall but climbs only {pitch:g} a turn, so each turn would "
                          f"run into the next; use a larger \"pitch\" or a flatter profile")
    size = float(points[:, 1].max())

    def leg(a: float, b: float):
        def frame(t):
            angle, zero = a + (b - a) * t, np.zeros_like(t)
            return (np.c_[zero, zero, pitch * angle / _TAU], np.c_[zero, zero, zero + 1],
                    np.c_[np.cos(angle), np.sin(angle), zero])
        return frame, _spans(b - a)

    solid = _sweep(loops, [leg(a, b) for a, b in _stretches(turns)], size)
    return _placed(solid, _point(s, "base"), _direction(s.get("axis", "+z"), "axis"), hand)


def _stretches(turns: float, most: float = 2.0) -> list[tuple[float, float]]:
    """0…turns in stretches of at most so many turns each, in radians."""
    n = max(1, math.ceil(turns / most - 1e-9))
    stops = np.linspace(0.0, turns * _TAU, n + 1).tolist()
    return list(zip(stops, stops[1:]))


def _outlines(face) -> list[list[_Piece]]:
    """A flat profile's loops as pieces in (height, radius): the outside first, anticlockwise,
    then its holes, clockwise."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepTools import BRepTools, BRepTools_WireExplorer
    from OCP.GeomAbs import GeomAbs_Line
    from OCP.TopAbs import TopAbs_REVERSED, TopAbs_WIRE
    from OCP.TopoDS import TopoDS
    flats = _faces(face)
    if len(flats) != 1:
        raise RecipeError("the profile must be one piece")
    size = 10.0
    loops = []
    outside = BRepTools.OuterWire_s(flats[0])
    for w in _explore(flats[0], TopAbs_WIRE):
        pieces, ex = [], BRepTools_WireExplorer(TopoDS.Wire_s(w))
        while ex.More():
            edge = ex.Current()
            curve = BRepAdaptor_Curve(edge)
            a, b = curve.FirstParameter(), curve.LastParameter()
            if edge.Orientation() == TopAbs_REVERSED:
                a, b = b, a

            def f(t, a=a, b=b, curve=curve):
                points = [curve.Value(float(a + (b - a) * x)) for x in np.atleast_1d(t)]
                return np.array([[p.Z(), p.X()] for p in points])

            ends = f(np.array([0.0, 1.0]))
            if curve.GetType() == GeomAbs_Line:
                pieces.append(_line_piece(*ends))
            elif np.allclose(*ends):            # a closed curve has to be two edges here
                pieces += [_curve_piece(lambda t: f(t / 2), size), _curve_piece(lambda t: f((1 + t) / 2), size)]
            else:
                pieces.append(_curve_piece(f, size))
            ex.Next()
        ring = np.vstack([_bezier_points(p) for p in pieces])
        area = float(np.sum(ring[:, 0] * np.roll(ring[:, 1], -1) - np.roll(ring[:, 0], -1) * ring[:, 1]))
        if (area > 0) != w.IsSame(outside):
            pieces = [p.back() for p in reversed(pieces)]
        loops.insert(0, pieces) if w.IsSame(outside) else loops.append(pieces)
    return loops


def _bezier_points(piece: _Piece) -> np.ndarray:
    """A few points along a piece, leaving out its end."""
    spans = len(piece.poles) - piece.degree
    knots = np.r_[np.zeros(piece.degree), np.linspace(0, 1, spans + 1), np.ones(piece.degree)]
    return _basis(knots, piece.degree, np.linspace(0, 1, 24, endpoint=False)) @ piece.poles


# ── Springs ──────────────────────────────────────────────────────────────────

def _spring_step(s: dict):
    """A compression spring of round wire, standing on its base."""
    wire = _length(s, "wire")
    if ("diameter" in s) == ("inside_diameter" in s):
        raise RecipeError("give the coil's outside \"diameter\", or its \"inside_diameter\"")
    mean = _length(s, "diameter") - wire if "diameter" in s else _length(s, "inside_diameter") + wire
    if mean < 1.5 * wire:
        raise RecipeError(f"{wire:g} wire is too thick to coil that tightly; the coil's outside diameter must be "
                          f"at least {2.5 * wire:g}")
    ends = s.get("ends", "closed")
    if ends not in ("closed", "ground", "open"):
        raise RecipeError("\"ends\" must be \"closed\", \"ground\" (closed and ground flat) or \"open\"")
    turns = _length(s, "turns")
    if turns > MAX_TURNS:
        raise RecipeError(f"{turns:g} turns is more than the {MAX_TURNS} allowed")
    if ends != "open" and turns < 3:
        raise RecipeError("a spring with closed ends needs at least 3 turns in all: one at each end lies flat")
    if ("length" in s) == ("pitch" in s):
        raise RecipeError("give the spring's free \"length\", or the \"pitch\" between its coils")

    # Coils at the ends lie against each other (with a hair between, so the solid never touches
    # itself); the climb then eases in and out over half a turn.
    tight = 1.05 * wire if ends != "open" else 0.0
    ease = 0.5
    active = turns - 2 - ease if ends != "open" else turns
    flat = wire if ends != "ground" else 0.0    # ground ends cut the wire at its middle
    if "pitch" in s:
        pitch = _length(s, "pitch")
    else:
        climb = _length(s, "length") - flat
        pitch = (climb - (2 + ease) * tight) / active if ends != "open" else climb / turns
    if pitch < 1.05 * wire - 1e-9:
        solid = flat + 1.05 * wire * turns
        raise RecipeError(f"the coils would touch: {turns:g} turns of {wire:g} wire need a length of more than "
                          f"{solid:.4g}, or a \"pitch\" of more than {1.05 * wire:.4g}")

    def climbed(turn):
        """Height of the wire's middle after so many turns."""
        if ends == "open":
            return pitch * turn
        def eased(x):                           # the integral of a smooth step from 0 to 1
            x = np.clip(x, 0.0, 1.0)
            return x ** 4 * (2.5 - 3 * x + x ** 2)
        start, stop = 1.0, turns - 1.0 - ease
        extra = ease * (eased((turn - start) / ease) - eased((turn - stop) / ease))
        extra = extra + np.clip(turn - start - ease, 0, None) - np.clip(turn - stop - ease, 0, None)
        return tight * turn + (pitch - tight) * extra

    r, size = mean / 2, mean / 2 + wire

    def leg(a: float, b: float):
        step = 1e-4
        def frame(t):
            angle = a + (b - a) * t
            turn = angle / _TAU
            rise = (climbed(turn + step) - climbed(turn - step)) / (2 * step * _TAU)
            cos, sin = np.cos(angle), np.sin(angle)
            zero = np.zeros_like(t)
            lean = np.hypot(r, rise)
            # away from the axis, and square to both that and the wire
            return (np.c_[r * cos, r * sin, climbed(turn) + flat / 2], np.c_[cos, sin, zero],
                    np.c_[-rise * sin, rise * cos, zero - r] / lean[:, None])
        return frame, 2 * _spans(b - a)

    half = wire / 2
    circle = [_curve_piece(lambda t, k=k: half * np.c_[np.cos(math.pi * (t + k)), np.sin(math.pi * (t + k))], size)
              for k in (0, 1)]
    solid = _sweep([circle], [leg(a, b) for a, b in _stretches(turns)], size)
    if ends == "ground":
        from .build import _ax2, _boolean
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
        tall = float(climbed(np.array(turns)))
        slab = BRepPrimAPI_MakeCylinder(_ax2([0, 0, 0], [0, 0, 1]), 2 * size, tall).Shape()
        solid = _boolean("intersect", solid, [slab])
    return _placed(solid, _point(s, "base"), _direction(s.get("axis", "+z"), "axis"), _fit_options(s)[1])
