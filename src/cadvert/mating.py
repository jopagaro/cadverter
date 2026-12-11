"""Mating: how two threads, or two sets of teeth, stand to each other in an assembly.

A bolt goes into its nut at one turn only, and a gear's teeth into its neighbour's: half a pitch
out and the metal of one is where the other's is. The shapes themselves are a poor way to find
the turn that fits (overlapping two threads takes the kernel seconds and is often wrong), but how
each was wound is known exactly, so it is worked out from that: from the notes threads.py and
gears.py take as they make things.

``fit`` compares two, placed in the assembly, and says what is wrong, if anything, and how far to
turn the second so that it fits; ``miss`` says how far two are from being a pair at all.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from .gears import RackTeeth, Teeth
from .threads import _TAU, Wound, _bezier

_SAMPLES = 1440          # round one pitch of a thread


@dataclass(frozen=True)
class Fit:
    """How the second of two stands to the first."""
    problem: str = ""          # what keeps them from going together, or ""
    off: float = 0.0           # how far out of step they are, in mm along the thread or round the teeth
    turn: float = 0.0          # degrees about *axis* through *at* that would bring the second into step
    axis: np.ndarray | None = None
    at: np.ndarray | None = None
    slide: np.ndarray | None = None    # or, for a rack, how far to move it
    volume: float = 0.0        # mm³ they share as they are (threads only)
    middle: np.ndarray | None = None
    fits: bool = True          # whether a turn can do it
    teeth: bool = False        # whether it is gears this is about

    def moved(self, m: np.ndarray) -> Fit:
        """The same seen from where *m*, a rigid move, takes both."""
        def way(v):
            return None if v is None else m[:3, :3] @ v

        def place(v):
            return None if v is None else m[:3, :3] @ v + m[:3, 3]
        return replace(self, axis=way(self.axis), at=place(self.at), slide=way(self.slide), middle=place(self.middle))


def fit(a, b) -> Fit | None:
    """How *b* stands to *a*, two of what threads.py and gears.py note; None if they aren't a pair."""
    if isinstance(a, Wound) and isinstance(b, Wound):
        return thread_fit(a, b)
    if isinstance(a, (Teeth, RackTeeth)) and isinstance(b, (Teeth, RackTeeth)):
        found = teeth_fit(a, b)
        return found and replace(found, teeth=True)
    return None


def miss(a, b, name: str) -> tuple[float, str] | None:
    """How far, in mm, *b* is from pairing with *a* of the part called *name*, and what is in the
    way; None where there is no telling."""
    if isinstance(a, Wound) and isinstance(b, Wound):
        if a.internal == b.internal:
            return None
        off, height = _aside(a.frame, b.frame)
        if off is None:
            return None
        if off > 0.05 * a.thread.pitch + 0.02:
            return off, f"the thread of {name}, whose axis is {off:.3g} mm to the side of this one's"
        ends = sorted(height + way * z for z in (b.low, b.high)
                      for way in [1 if a.frame[:3, 2] @ b.frame[:3, 2] > 0 else -1])
        gap = max(ends[0] - a.high, a.low - ends[1])
        if gap > -0.25 * min(a.thread.pitch, b.thread.pitch):
            return max(gap, 0), (f"the thread of {name}, in line with this one" +
                                 (f" but {gap:.3g} mm short of it" if gap > 0 else ", which only just reaches it"))
        return 0.0, (f"the thread of {name}, {a.name}, which is not for this one, {b.name}: one passes the other "
                     "freely, or is far too big for it")
    if isinstance(a, Teeth) and isinstance(b, Teeth):
        off, _ = _aside(a.frame, b.frame)
        if off is None or (a.internal and b.internal):
            return None
        right = abs(a.radius - b.radius) if a.internal or b.internal else a.radius + b.radius
        low, high = _both(a, b, _unit(a.frame[:3, 2]))
        if abs(off - right) < 2 * max(a.module, b.module) and high - low < 1e-3:
            return low - high, f"the gear {name}, which is the right distance away but not level with this one"
        return abs(off - right), f"the gear {name}: {_distance_text(a, b, off, right)}"
    rack, gear = (a, b) if isinstance(a, RackTeeth) else (b, a)
    if isinstance(rack, RackTeeth) and isinstance(gear, Teeth):
        apart = float((gear.frame[:3, 3] - rack.frame[:3, 3]) @ _unit(rack.frame[:3, 2]))
        return abs(apart - gear.radius), (f"{name}: a gear's centre should be half its pitch circle, "
                                          f"{gear.radius:.2f} mm, from a rack's pitch line, and this is {apart:.2f}; "
                                          "its axis has to be square to the rack, and within its width and length")
    return None


def _aside(a: np.ndarray, b: np.ndarray) -> tuple[float | None, float]:
    """How far b's axis is from a's, and how far along; None if they aren't parallel."""
    axis, off = _unit(a[:3, 2]), b[:3, 3] - a[:3, 3]
    if abs(abs(axis @ _unit(b[:3, 2])) - 1) > 1e-4:
        return None, 0.0
    along = float(off @ axis)
    return float(np.linalg.norm(off - along * axis)), along


# ── Threads ──────────────────────────────────────────────────────────────────

def thread_fit(a: Wound, b: Wound) -> Fit | None:
    """How *b* sits in or on *a*; None if they aren't a pair: not one inside the other, on one
    axis and over the same length."""
    if a.internal == b.internal:
        return None
    # b in a's own frame, where a winds right-handed about +Z
    between = np.linalg.inv(a.frame) @ b.frame
    way = between[:3, 2]
    if abs(abs(way[2]) - 1) > 1e-4 or math.hypot(*between[:2, 3]) > 0.05 * a.thread.pitch + 0.02:
        return None
    ends = sorted((between @ [0, 0, z, 1])[2] for z in (b.low, b.high))
    low, high = max(a.low, ends[0]), min(a.high, ends[1])
    if high - low < 0.25 * min(a.thread.pitch, b.thread.pitch):
        return None
    screw, nut = (b, a) if a.internal else (a, b)
    tip, hole = _outside(screw), nut.strips[0][0][0]
    if tip <= hole + 1e-6 or nut.strips[2][0][0] <= screw.strips[0][0][0]:
        return None             # it passes freely, or is far too big to be meant for it

    # How far along a the middle of b's root is from a's. Both outlines are the same seen from
    # either end, so it makes no difference if b faces the other way.
    start = between @ [1, 0, 0, 1]
    pitch, lead = a.thread.pitch, a.thread.pitch * a.thread.starts
    off = _wrapped(start[2] - lead * math.atan2(start[1], start[0]) / _TAU, pitch)
    middle = (a.frame @ [0, 0, (low + high) / 2, 1])[:3]
    problem = _unlike(screw, nut, np.linalg.det(between[:3, :3]) < 0, high - low)
    if problem:
        shifts = np.linspace(0, pitch, 24, endpoint=False)
        shared = float(np.mean([_shared(screw, nut, x) for x in shifts])) * (high - low)
        return Fit(problem, volume=shared, middle=middle, fits=False) if shared > 1e-6 else None
    tight = _shared(screw, nut, 0.0) * (high - low)
    if tight > 1e-3 * pitch ** 2 * (high - low):
        return Fit("too tight", volume=tight, middle=middle, fits=False)
    sign = 1.0 if np.linalg.det(a.frame[:3, :3]) > 0 else -1.0
    shared = _shared(screw, nut, off) * (high - low)
    clash = shared > 2e-3 * pitch ** 2 * (high - low)
    return Fit("out of step" if clash else "", off, sign * 360 * off / lead, _unit(a.frame[:3, 2]), b.frame[:3, 3],
               volume=shared, middle=middle)


def _outside(w: Wound) -> float:
    return w.strips[2][0][0]


def _unlike(screw: Wound, nut: Wound, other_hand: bool, length: float) -> str:
    s, n = screw.thread, nut.thread
    if other_hand:
        return "one is left-handed and the other right-handed"
    leads = s.pitch * s.starts, n.pitch * n.starts
    if abs(leads[0] - leads[1]) / leads[0] * length > 0.03 * s.pitch or s.starts != n.starts:
        def said(t):
            return f"a pitch of {t.pitch:.4g}" + (f" with {t.starts} starts" if t.starts > 1 else "")
        return f"one has {said(s)} and the other {said(n)}" if said(s) != said(n) else \
            f"their pitches differ a little, {s.pitch:.6g} and {n.pitch:.6g}"
    return ""


def _profile(strips, pitch: float) -> np.ndarray:
    """The radius of an outline at even steps along one pitch, from the middle of its root."""
    r, z = np.vstack([_bezier(s, np.linspace(0, 1, 60 if len(s) > 2 else 2)) for s in strips]).T
    at = np.arange(_SAMPLES) * pitch / _SAMPLES
    return np.interp((at - z[0]) % pitch + z[0], z, r)


def _shared(screw: Wound, nut: Wound, off: float) -> float:
    """mm³ of each mm of length that the screw's metal and the nut's share, the nut *off* out of step."""
    pitch = screw.thread.pitch
    outer, inner = _profile(screw.strips, pitch), _profile(nut.strips, nut.thread.pitch)
    inner = np.interp((np.arange(_SAMPLES) - off / pitch * _SAMPLES) % _SAMPLES, np.arange(_SAMPLES + 1),
                      np.append(inner, inner[0]))
    return float(np.mean(np.maximum(outer ** 2 - inner ** 2, 0))) * math.pi


# ── Teeth ────────────────────────────────────────────────────────────────────

def teeth_fit(a: Teeth | RackTeeth, b: Teeth | RackTeeth) -> Fit | None:
    """How *b*'s teeth mesh with *a*'s; None if they are nowhere near each other, or on shafts that
    aren't parallel."""
    if isinstance(a, RackTeeth):
        return None if isinstance(b, RackTeeth) else _on_rack(a, b, turn_gear=True)
    if isinstance(b, RackTeeth):
        return _on_rack(b, a, turn_gear=False)
    if a.internal and b.internal:
        return None
    axis = _unit(a.frame[:3, 2])
    if abs(abs(axis @ _unit(b.frame[:3, 2])) - 1) > 1e-4:
        return None
    low, high = _both(a, b, axis)
    if high - low < 1e-3:
        return None
    gap = b.frame[:3, 3] - a.frame[:3, 3]
    gap = gap - (gap @ axis) * axis
    apart = float(np.linalg.norm(gap))
    module = max(a.module, b.module)
    ring = a.internal or b.internal
    right = abs(a.radius - b.radius) if ring else a.radius + b.radius
    # Two gears that mesh overlap by their teeth. Nearer than that they run into each other, which
    # is a mesh gone wrong; a gear inside a ring is clear of it when it is nearer its middle.
    if apart > right + 2 * module or apart < 1e-6 or (ring and apart < right - 2.5 * module):
        return None
    if problem := _misfit(a, b, ring, apart, right):
        return Fit(problem, fits=abs(apart - right) < 0.5 * module and "centres" in problem,
                   **_turned(a, b, gap / apart, axis, ring, (low + high) / 2))
    at = [_turned(a, b, gap / apart, axis, ring, low + (high - low) * k) for k in (0.1, 0.5, 0.9)]
    spread = max(abs(_wrapped(x["off"] - at[1]["off"], _round_pitch(b))) for x in at)
    if spread > 0.05 * module + (a.backlash + b.backlash) / 2:
        return Fit("the slant of their teeth doesn't match along the width: both must be herringbone, or neither, and "
                   "level with each other", fits=False)
    # what play there is: the backlash, and what a wider centre distance adds
    wider = right - apart if ring else apart - right
    play = (a.backlash + b.backlash) / 2 + wider * math.tan(math.radians(a.pressure_angle))
    out = abs(at[1]["off"]) > play + 0.02 * module
    return Fit("out of step" if out else "", **at[1])


def _misfit(a: Teeth, b: Teeth, ring: bool, apart: float, right: float) -> str:
    if abs(a.module - b.module) > 0.005 * a.module:
        return f"their modules are {a.module:.4g} and {b.module:.4g}; gears that mesh have the same one"
    if abs(a.pressure_angle - b.pressure_angle) > 0.1:
        return f"their pressure angles are {a.pressure_angle:g} and {b.pressure_angle:g}; they must be the same"
    slants = [g.helix * (1 if np.linalg.det(g.frame[:3, :3]) > 0 else -1) for g in (a, b)]
    if abs(slants[0] - slants[1] if ring else slants[0] + slants[1]) > 0.05:
        return (f"their teeth slant by {slants[0]:g} and {slants[1]:g} degrees; " +
                ("a gear inside a ring needs the ring's own \"helix_angle\"" if ring else
                 "side by side, one \"helix_angle\" must be the other's opposite"))
    play = (a.backlash + b.backlash) / 2 / math.tan(math.radians(a.pressure_angle))
    closer = (apart - right) if ring else (right - apart)           # how much too deep in mesh
    if closer > play + 0.01 * a.module or -closer > 0.25 * a.module:
        return _distance_text(a, b, apart, right)
    return ""


def _distance_text(a: Teeth, b: Teeth, apart: float, right: float) -> str:
    how = "module × teeth / cos(helix angle)" if a.helix or b.helix else "module × teeth"
    return (f"their pitch circles are {2 * a.radius:.2f} and {2 * b.radius:.2f} mm across ({how}), so their centres "
            f"should be {right:.2f} mm apart, not {apart:.2f}")


def _both(a: Teeth, b: Teeth, axis: np.ndarray) -> tuple[float, float]:
    """The stretch along *axis*, from a's foot, that both gears' widths cover."""
    def span(g):
        ends = [float(((g.frame @ [0, 0, z, 1])[:3] - a.frame[:3, 3]) @ axis) for z in (0, g.width)]
        return min(ends), max(ends)
    (a0, a1), (b0, b1) = span(a), span(b)
    return max(a0, b0), min(a1, b1)


def _tooth_angle(g: Teeth, towards: np.ndarray, axis: np.ndarray, height: float, foot: np.ndarray) -> float:
    """How far round *axis*, from *towards*, the gear's first tooth (or space) is at a level."""
    level = float((np.linalg.inv(g.frame) @ [*(foot + height * axis), 1])[2])
    turn = g.turn_at(level)
    tooth = g.frame[:3, :3] @ [math.cos(turn), math.sin(turn), 0.0]
    return math.atan2(float(axis @ np.cross(towards, tooth)), float(towards @ tooth))


def _round_pitch(g: Teeth) -> float:
    return _TAU * g.radius / g.count


def _turned(a: Teeth, b: Teeth, towards, axis, ring: bool, height: float) -> dict:
    """How far out of step *b* is at one level, and the turn that puts it right.

    Where the pitch circles touch, both gears' teeth pass the same way, along axis × towards. There
    a tooth of one must be in the middle of a space of the other."""
    foot, pitch = a.frame[:3, 3], _round_pitch(b)
    first = _tooth_angle(a, towards if not (ring and b.internal) else -towards, axis, height, foot) * a.radius
    if ring:                                    # they turn the same way, and a ring gives its space
        second = _tooth_angle(b, towards if a.internal else -towards, axis, height, foot) * b.radius
        off, sense = _wrapped(second - first, pitch), -1
    else:
        second = _tooth_angle(b, -towards, axis, height, foot) * b.radius
        off, sense = _wrapped(-second - first - pitch / 2, pitch), 1
    return {"off": off, "turn": sense * math.degrees(off / b.radius), "axis": axis, "at": b.frame[:3, 3]}


def _on_rack(rack: RackTeeth, gear: Teeth, turn_gear: bool) -> Fit | None:
    """A gear on a rack. With *turn_gear* the gear is the one to turn; else the rack slides."""
    along, across, up = (_unit(rack.frame[:3, k]) for k in range(3))
    axis = _unit(gear.frame[:3, 2])
    if gear.internal or abs(abs(axis @ across) - 1) > 1e-4:
        return None
    foot = gear.frame[:3, 3] - rack.frame[:3, 3]
    ends = sorted(float((foot + z * axis) @ across) for z in (0, gear.width))
    apart, x = float(foot @ up), float(foot @ along)
    if (min(ends[1], rack.width / 2) - max(ends[0], -rack.width / 2) < 1e-3
            or not 0 < apart < gear.radius + 2 * rack.module
            or abs(x) > math.pi * rack.module * rack.count / 2 + gear.radius):
        return None
    if abs(rack.module - gear.module) > 0.005 * gear.module:
        return Fit(f"their modules are {gear.module:.4g} and {rack.module:.4g}; they must be the same", fits=False)
    if abs(rack.pressure_angle - gear.pressure_angle) > 0.1:
        return Fit(f"their pressure angles are {gear.pressure_angle:g} and {rack.pressure_angle:g}; they must be the "
                   "same", fits=False)
    if gear.helix:
        return Fit("a rack's teeth are straight, so the gear can't have a \"helix_angle\"", fits=False)
    # Towards the rack, the gear's teeth pass along axis × −up as it turns.
    sense = float(np.cross(axis, -up) @ along)
    pitch = math.pi * rack.module
    tooth = x + sense * _tooth_angle(gear, -up, axis, 0.0, gear.frame[:3, 3]) * gear.radius
    first = pitch / 2 if rack.count % 2 else 0.0            # where a space is, from the middle
    off = _wrapped(tooth - first, pitch)
    step = ({"turn": -sense * math.degrees(off / gear.radius), "axis": axis, "at": gear.frame[:3, 3]} if turn_gear
            else {"slide": off * along})
    play = (gear.backlash + rack.backlash) / 2
    steep = math.tan(math.radians(gear.pressure_angle))
    if gear.radius - apart > play / steep + 0.01 * gear.module or apart - gear.radius > 0.25 * gear.module:
        return Fit(f"the gear's pitch circle is {2 * gear.radius:.2f} mm across, so its centre should be "
                   f"{gear.radius:.2f} mm from the rack's pitch line, which is one module ({rack.module:.4g} mm) below "
                   f"the tips of its teeth, not {apart:.2f}", off, fits=abs(gear.radius - apart) < 0.5 * gear.module,
                   **step)
    out = abs(off) > play + (apart - gear.radius) * steep + 0.02 * gear.module
    return Fit("out of step" if out else "", off, **step)


# ── Small things ─────────────────────────────────────────────────────────────

def _wrapped(x: float, period: float) -> float:
    """*x* less whole periods, between half of one either way."""
    return x - period * round(x / period)


def _unit(v) -> np.ndarray:
    return np.asarray(v) / np.linalg.norm(v)
