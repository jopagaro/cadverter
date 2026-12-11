"""Standard hardware, at its published sizes: screws, nuts, washers, pins, inserts, bearings.

``standard_part`` builds a catalogue part for an assembly, so a design can use a real M6 cap
screw or a 608 bearing instead of having the model guess its dimensions.

Every part stands so that it can be put straight on to the hole it goes with. What goes into a
hole points down: a screw has the underside of its head on Z = 0 and its shank along -Z; a
countersunk screw, a set screw, a dowel pin, a length of threaded rod and a heat-set insert have
their top on Z = 0 and run down -Z. What sits on a surface rises from Z = 0: nuts, washers and
circlips; and a key, which lies along X in its keyway. A bearing is centred on the origin with its
axis along Z. A stepper motor has its mounting face on Z = 0, its body below and its shaft standing up.

Threads are left plain (a shank at the thread's outside diameter, a nut bored to it) unless the
part is asked for with ``"threads": true``, as real ones take longer to draw and export.

Sizes are millimetres for metric parts, from ISO 4762 (socket head), 10642 (countersunk), 7380-1
(button head), 14583 (pan head), 4026 (set screws), 4014 and 4017 (hex bolts), 4032 (nuts), 7040 (nyloc nuts), 7089
(washers), 2338 (dowel pins), 15 (bearings), DIN 127 (spring washers), DIN 471 (circlips) and DIN 6885 (keys); and
inches for inch parts, from ASME B18.3 (socket screws), B18.2.1 (hex bolts), B18.2.2 and B18.6.3
(nuts) and B18.21.1 (washers). Inserts have no standard; theirs are the usual brass ones for
plastic. Where a drawing needs no more, the insides (a bearing's balls, a bolt's fillets) are
only representative.
"""

from __future__ import annotations

import math
import re

from .build import RecipeError, _number
from .gears import KEYS, key_for
from .threads import read_thread, shank, tap_drill, threaded_rod
from .threads import edit as _edit

_INCH = 25.4
MAX_PART = 1000.0          # mm; the longest screw or rod

# ── Sizes ────────────────────────────────────────────────────────────────────
# Each table is keyed by thread diameter: first the metric sizes in mm, then the inch ones in inches.

# head diameter, head height, socket across flats, socket depth
_CAP_SCREW = ({1.6: (3, 1.6, 1.5, 0.7), 2: (3.8, 2, 1.5, 1), 2.5: (4.5, 2.5, 2, 1.1), 3: (5.5, 3, 2.5, 1.3),
               4: (7, 4, 3, 2), 5: (8.5, 5, 4, 2.5), 6: (10, 6, 5, 3), 8: (13, 8, 6, 4), 10: (16, 10, 8, 5),
               12: (18, 12, 10, 6), 14: (21, 14, 12, 7), 16: (24, 16, 14, 8), 20: (30, 20, 17, 10),
               24: (36, 24, 19, 12)},
              {0.086: (0.140, 0.086, 5/64, 0.038), 0.112: (0.183, 0.112, 3/32, 0.051),
               0.125: (0.205, 0.125, 3/32, 0.057), 0.138: (0.226, 0.138, 7/64, 0.064),
               0.164: (0.270, 0.164, 9/64, 0.077), 0.190: (0.312, 0.190, 5/32, 0.090),
               1/4: (0.375, 0.250, 3/16, 0.120), 5/16: (0.469, 0.3125, 1/4, 0.151),
               3/8: (0.562, 0.375, 5/16, 0.182), 7/16: (0.656, 0.4375, 3/8, 0.213),
               1/2: (0.750, 0.500, 3/8, 0.245), 5/8: (0.938, 0.625, 1/2, 0.307),
               3/4: (1.125, 0.750, 5/8, 0.370)})
# the same
_BUTTON = ({3: (5.7, 1.65, 2, 1.04), 4: (7.6, 2.2, 2.5, 1.3), 5: (9.5, 2.75, 3, 1.56), 6: (10.5, 3.3, 4, 2.08),
            8: (14, 4.4, 5, 2.6), 10: (17.5, 5.5, 6, 3.12), 12: (21, 6.6, 8, 4.16), 16: (28, 8.8, 10, 5.2)},
           {0.112: (0.213, 0.059, 1/16, 0.035), 0.138: (0.262, 0.073, 5/64, 0.044),
            0.164: (0.312, 0.087, 3/32, 0.052), 0.190: (0.361, 0.101, 1/8, 0.070),
            1/4: (0.437, 0.132, 5/32, 0.087), 5/16: (0.547, 0.166, 3/16, 0.105),
            3/8: (0.656, 0.199, 7/32, 0.122), 1/2: (0.875, 0.265, 5/16, 0.175)})
# head diameter, head height, six-lobed socket (T6, T8, T10, T20, T25, T30, T45, T50) over its lobes, its depth
_PAN = ({2: (4, 1.6, 1.75, 0.77), 2.5: (5, 2.1, 2.4, 1.04), 3: (5.6, 2.4, 2.8, 1.27), 4: (8, 3.1, 3.95, 1.66),
         5: (9.5, 3.7, 4.5, 1.91), 6: (12, 4.6, 5.6, 2.42), 8: (16, 6, 7.95, 3.18), 10: (20, 7.5, 8.95, 4.02)}, {})
# head diameter if it came to a sharp edge, actual head diameter, socket, socket depth. ISO 10642 starts at
# M3: the two below it have the head that ISO 7046 gives any countersunk screw, and the socket they are sold with.
_COUNTERSUNK = ({2: (4.4, 3.8, 1.3, 0.7), 2.5: (5.5, 4.7, 1.5, 0.9), 3: (6.72, 5.54, 2, 1.1),
                 4: (8.96, 7.53, 2.5, 1.5), 5: (11.2, 9.43, 3, 1.9),
                 6: (13.44, 11.34, 4, 2.2), 8: (17.92, 15.24, 5, 3), 10: (22.4, 19.22, 6, 3.6),
                 12: (26.88, 23.12, 8, 4.3), 16: (33.6, 29.01, 10, 4.8), 20: (40.32, 36.05, 12, 5.6)},
                {0.112: (0.255, 0.218, 1/16, 0.055), 0.138: (0.307, 0.262, 5/64, 0.066),
                 0.164: (0.359, 0.312, 3/32, 0.076), 0.190: (0.411, 0.362, 1/8, 0.087),
                 1/4: (0.531, 0.480, 5/32, 0.111), 5/16: (0.656, 0.600, 3/16, 0.135),
                 3/8: (0.781, 0.720, 7/32, 0.159), 1/2: (0.938, 0.872, 5/16, 0.172)})
# socket across flats
_SET_SCREW = ({2: (0.9,), 2.5: (1.3,), 3: (1.5,), 4: (2,), 5: (2.5,), 6: (3,), 8: (4,), 10: (5,), 12: (6,),
               16: (8,), 20: (10,)},
              {0.112: (0.050,), 0.138: (1/16,), 0.164: (5/64,), 0.190: (3/32,), 1/4: (1/8,), 5/16: (5/32,),
               3/8: (3/16,), 1/2: (1/4,)})
# across flats, bolt head height
_HEX_BOLT = ({1.6: (3.2, 1.1), 2: (4, 1.4), 2.5: (5, 1.7), 3: (5.5, 2.0), 4: (7, 2.8), 5: (8, 3.5), 6: (10, 4.0),
              8: (13, 5.3), 10: (16, 6.4), 12: (18, 7.5), 14: (21, 8.8), 16: (24, 10.0), 20: (30, 12.5),
              24: (36, 15.0), 30: (46, 18.7), 36: (55, 22.5)},
             {1/4: (7/16, 5/32), 5/16: (1/2, 13/64), 3/8: (9/16, 15/64), 7/16: (5/8, 9/32), 1/2: (3/4, 5/16),
              9/16: (13/16, 23/64), 5/8: (15/16, 25/64), 3/4: (1.125, 15/32), 7/8: (1.3125, 35/64),
              1.0: (1.5, 39/64)})
# across flats, height
_HEX_NUT = ({1.6: (3.2, 1.3), 2: (4, 1.6), 2.5: (5, 2.0), 3: (5.5, 2.4), 4: (7, 3.2), 5: (8, 4.7), 6: (10, 5.2),
             8: (13, 6.8), 10: (16, 8.4), 12: (18, 10.8), 14: (21, 12.8), 16: (24, 14.8), 20: (30, 18.0),
             24: (36, 21.5), 30: (46, 25.6), 36: (55, 31.0)},
            {0.086: (3/16, 1/16), 0.112: (1/4, 3/32), 0.125: (5/16, 7/64), 0.138: (5/16, 7/64),
             0.164: (11/32, 1/8), 0.190: (3/8, 1/8), 1/4: (7/16, 7/32), 5/16: (1/2, 17/64), 3/8: (9/16, 21/64),
             7/16: (11/16, 3/8), 1/2: (3/4, 7/16), 9/16: (7/8, 31/64), 5/8: (15/16, 35/64),
             3/4: (1.125, 41/64), 7/8: (1.3125, 3/4), 1.0: (1.5, 55/64)})
# across flats, height of the hexagon, height with the nylon ring
_LOCK_NUT = ({3: (5.5, 2.4, 4.5), 4: (7, 2.9, 6), 5: (8, 4.4, 6.8), 6: (10, 4.9, 8), 8: (13, 6.44, 9.5),
              10: (16, 8.04, 11.9), 12: (18, 10.37, 14.9), 16: (24, 14.1, 19.1), 20: (30, 16.9, 22.8)}, {})
# hole, outside diameter, thickness
_WASHER = ({1.6: (1.7, 4, 0.3), 2: (2.2, 5, 0.3), 2.5: (2.7, 6, 0.5), 3: (3.2, 7, 0.5), 4: (4.3, 9, 0.8),
            5: (5.3, 10, 1.0), 6: (6.4, 12, 1.6), 8: (8.4, 16, 1.6), 10: (10.5, 20, 2.0), 12: (13, 24, 2.5),
            14: (15, 28, 2.5), 16: (17, 30, 3.0), 20: (21, 37, 3.0), 24: (25, 44, 4.0), 30: (31, 56, 4.0),
            36: (37, 66, 5.0)},
           {0.112: (0.125, 0.312, 0.032), 0.138: (0.156, 0.375, 0.049), 0.164: (0.188, 0.438, 0.049),
            0.190: (0.219, 0.500, 0.049), 1/4: (0.281, 0.625, 0.065), 5/16: (0.344, 0.688, 0.065),
            3/8: (0.406, 0.812, 0.065), 7/16: (0.469, 0.922, 0.065), 1/2: (0.531, 1.062, 0.095),
            9/16: (0.594, 1.156, 0.095), 5/8: (0.656, 1.312, 0.095), 3/4: (0.812, 1.469, 0.134),
            7/8: (0.938, 1.750, 0.134), 1.0: (1.062, 2.000, 0.134)})
_SPRING_WASHER = ({2: (2.1, 4.4, 0.5), 2.5: (2.6, 5.1, 0.6), 3: (3.1, 6.2, 0.8), 4: (4.1, 7.6, 0.9),
                   5: (5.1, 9.2, 1.2), 6: (6.1, 11.8, 1.6), 8: (8.1, 14.8, 2.0), 10: (10.2, 18.1, 2.2),
                   12: (12.2, 21.1, 2.5), 16: (16.2, 27.4, 3.5), 20: (20.2, 33.6, 4.0), 24: (24.5, 40, 5.0)},
                  {0.112: (0.114, 0.209, 0.025), 0.138: (0.141, 0.250, 0.031), 0.164: (0.167, 0.293, 0.040),
                   0.190: (0.193, 0.334, 0.047), 1/4: (0.252, 0.487, 0.062), 5/16: (0.314, 0.583, 0.078),
                   3/8: (0.377, 0.680, 0.094), 1/2: (0.502, 0.869, 0.125)})
# length, diameter of the hole it is melted into
_INSERT = ({2: (4.0, 3.2), 2.5: (5.7, 4.0), 3: (5.7, 4.0), 4: (8.1, 5.6), 5: (9.5, 6.4), 6: (12.7, 8.0),
            8: (12.7, 9.7)}, {})
# length of the lead-in at each end, which slopes at 15°
_DOWEL = ({1: (0.2,), 1.5: (0.3,), 2: (0.35,), 2.5: (0.4,), 3: (0.5,), 4: (0.63,), 5: (0.8,), 6: (1.2,),
           8: (1.6,), 10: (2,), 12: (2.5,), 16: (3,), 20: (3.5,)},
          {1/16: (0.016,), 1/8: (0.016,), 3/16: (0.018,), 1/4: (0.02,), 5/16: (0.024,), 3/8: (0.03,),
           1/2: (0.04,)})
# shaft → thickness, diameter of its groove, width of the ring opposite the gap, reach of the lugs,
# and the hole in them
_CIRCLIP = ({3: (0.4, 2.8, 0.8, 1.9, 1.0), 4: (0.4, 3.8, 0.9, 2.2, 1.0), 5: (0.6, 4.8, 1.1, 2.5, 1.0),
             6: (0.7, 5.7, 1.3, 2.7, 1.2), 7: (0.8, 6.7, 1.4, 3.1, 1.2), 8: (0.8, 7.6, 1.5, 3.2, 1.2),
             9: (1.0, 8.6, 1.7, 3.3, 1.2), 10: (1.0, 9.6, 1.8, 3.3, 1.5), 11: (1.0, 10.5, 1.8, 3.3, 1.5),
             12: (1.0, 11.5, 1.8, 3.3, 1.7), 13: (1.0, 12.4, 2.0, 3.4, 1.7), 14: (1.0, 13.4, 2.1, 3.5, 1.7),
             15: (1.0, 14.3, 2.2, 3.6, 1.7), 16: (1.0, 15.2, 2.2, 3.7, 1.7), 17: (1.0, 16.2, 2.3, 3.8, 1.7),
             18: (1.2, 17.0, 2.4, 3.9, 2.0), 19: (1.2, 18.0, 2.5, 3.9, 2.0), 20: (1.2, 19.0, 2.6, 4.0, 2.0),
             21: (1.2, 20.0, 2.7, 4.1, 2.0), 22: (1.2, 21.0, 2.8, 4.2, 2.0), 24: (1.2, 22.9, 3.0, 4.4, 2.0),
             25: (1.2, 23.9, 3.0, 4.4, 2.0), 26: (1.2, 24.9, 3.1, 4.5, 2.0), 28: (1.5, 26.6, 3.2, 4.7, 2.0),
             30: (1.5, 28.6, 3.5, 5.0, 2.0), 32: (1.5, 30.3, 3.6, 5.2, 2.5), 35: (1.5, 33.0, 3.9, 5.6, 2.5),
             36: (1.75, 34.0, 4.0, 5.6, 2.5), 38: (1.75, 36.0, 4.2, 5.8, 2.5), 40: (1.75, 37.5, 4.4, 6.0, 2.5),
             42: (1.75, 39.5, 4.5, 6.5, 2.5), 45: (1.75, 42.5, 4.7, 6.7, 2.5), 48: (1.75, 45.5, 5.0, 6.9, 2.5),
             50: (2.0, 47.0, 5.1, 6.9, 2.5)}, {})

# designation → (bore, outside diameter, width); a shielded or sealed one may be wider
_BEARING = {"683": (3, 7, 2), "684": (4, 9, 2.5), "685": (5, 11, 3), "686": (6, 13, 3.5), "688": (8, 16, 4),
            "693": (3, 8, 3), "694": (4, 11, 4), "695": (5, 13, 4), "696": (6, 15, 5), "698": (8, 19, 6),
            "623": (3, 10, 4), "624": (4, 13, 5), "625": (5, 16, 5), "626": (6, 19, 6), "627": (7, 22, 7),
            "628": (8, 24, 8), "629": (9, 26, 8), "605": (5, 14, 5), "606": (6, 17, 6), "607": (7, 19, 6),
            "608": (8, 22, 7), "609": (9, 24, 7),
            "6800": (10, 19, 5), "6801": (12, 21, 5), "6802": (15, 24, 5), "6803": (17, 26, 5),
            "6804": (20, 32, 7), "6805": (25, 37, 7), "6806": (30, 42, 7),
            "6900": (10, 22, 6), "6901": (12, 24, 6), "6902": (15, 28, 7), "6903": (17, 30, 7),
            "6904": (20, 37, 9), "6905": (25, 42, 9), "6906": (30, 47, 9),
            "6000": (10, 26, 8), "6001": (12, 28, 8), "6002": (15, 32, 9), "6003": (17, 35, 10),
            "6004": (20, 42, 12), "6005": (25, 47, 12), "6006": (30, 55, 13), "6007": (35, 62, 14),
            "6008": (40, 68, 15), "6009": (45, 75, 16), "6010": (50, 80, 16),
            "6200": (10, 30, 9), "6201": (12, 32, 10), "6202": (15, 35, 11), "6203": (17, 40, 12),
            "6204": (20, 47, 14), "6205": (25, 52, 15), "6206": (30, 62, 16), "6207": (35, 72, 17),
            "6208": (40, 80, 18), "6209": (45, 85, 19), "6210": (50, 90, 20),
            "6300": (10, 35, 11), "6301": (12, 37, 12), "6302": (15, 42, 13), "6303": (17, 47, 14),
            "6304": (20, 52, 15), "6305": (25, 62, 17), "6306": (30, 72, 19)}
_SHIELDED_WIDTH = {"684": 4, "685": 5, "686": 5, "688": 5, "693": 4}

# frame → (square, usual body length, hole spacing, hole diameter, hole depth or None for through a
# flange, pilot diameter, pilot height, shaft diameter, shaft length)
_STEPPER = {"14": (35.2, 34, 26, 3, 4, 22, 2, 5, 22), "17": (42.3, 40, 31, 3, 4.5, 22, 2, 5, 24),
            "23": (56.4, 56, 47.14, 5.1, None, 38.1, 1.6, 6.35, 21)}
_FLANGE = 5.0              # thickness of a NEMA 23's

STANDARD = {
    "socket_head_screw": {"size", "length", "threads"},
    "countersunk_screw": {"size", "length", "threads"},
    "button_head_screw": {"size", "length", "threads"},
    "pan_head_screw":    {"size", "length", "threads"},
    "set_screw":         {"size", "length", "threads"},
    "hex_bolt":          {"size", "length", "threads"},
    "threaded_rod":      {"size", "length", "threads"},
    "hex_nut":           {"size", "threads"},
    "lock_nut":          {"size", "threads"},
    "washer":            {"size"},
    "spring_washer":     {"size"},
    "heat_set_insert":   {"size", "threads"},
    "dowel_pin":         {"size", "length"},
    "circlip":           {"size"},
    "key":               {"size", "length"},
    "ball_bearing":      {"size"},
    "stepper_motor":     {"size", "length"},
}
_LABEL = {"countersunk_screw": "Countersunk screw", "button_head_screw": "Button head screw",
          "pan_head_screw": "Pan head screw",
          "lock_nut": "Nyloc nut", "heat_set_insert": "Heat-set insert"}
_TABLES = {"socket_head_screw": _CAP_SCREW, "countersunk_screw": _COUNTERSUNK, "button_head_screw": _BUTTON,
           "pan_head_screw": _PAN,
           "set_screw": _SET_SCREW, "hex_bolt": _HEX_BOLT, "hex_nut": _HEX_NUT, "lock_nut": _LOCK_NUT,
           "washer": _WASHER, "spring_washer": _SPRING_WASHER, "heat_set_insert": _INSERT,
           "dowel_pin": _DOWEL, "circlip": _CIRCLIP}

# The hole a screw passes through freely (ISO 273 medium, ASME B18.2.8 normal), and how wide to
# sink a cap screw's head (DIN 974, and the usual inch practice).
_CLEARANCE = ({1.6: 1.8, 2: 2.4, 2.5: 2.9, 3: 3.4, 4: 4.5, 5: 5.5, 6: 6.6, 8: 9, 10: 11, 12: 13.5, 14: 15.5,
               16: 17.5, 20: 22, 24: 26, 30: 33, 36: 39},
              {0.086: 0.102, 0.112: 0.128, 0.125: 0.141, 0.138: 0.154, 0.164: 0.180, 0.190: 0.206, 1/4: 9/32,
               5/16: 11/32, 3/8: 13/32, 7/16: 15/32, 1/2: 9/16, 9/16: 5/8, 5/8: 11/16, 3/4: 13/16, 7/8: 15/16,
               1: 1.094})
_SUNK = {1.6: 3.5, 2: 4.4, 2.5: 5.5, 3: 6.5, 4: 8, 5: 10, 6: 11, 8: 15, 10: 18, 12: 20, 14: 24, 16: 26, 20: 33, 24: 40}


def screw_hole(s: dict, mm: float) -> dict:
    """A hole step whose "for" names a screw, with the sizes that screw needs written out: its
    clearance hole, and the room for its head if "head" says that is to be sunk. *mm* is how many
    millimetres the recipe's unit is."""
    if "for" not in s and "head" not in s:
        return s
    deeper = s.get("counterbore") if s.get("head", "counterbored") == "counterbored" else None
    if isinstance(deeper, dict) and set(deeper) <= {"diameter", "depth"}:       # the standard one, but for this
        s = {k: v for k, v in s.items() if k != "counterbore"} | {"head": "counterbored"}
    else:
        deeper = {}
    if given := {"diameter", "radius", "thread", "counterbore", "countersink"} & set(s):
        raise RecipeError(f"\"for\" and \"head\" work out the hole's sizes; leave out {', '.join(sorted(given))}" + (
            ". To sink the head of a socket screw deeper, give \"counterbore\": {\"depth\": …} and no other \"head\" than "
            "\"counterbored\"" if "counterbore" in given else ""))
    if s.get("for") in (None, ""):
        raise RecipeError("\"head\" goes with \"for\", the screw's size, e.g. \"for\": \"M5\"")
    d = read_thread(s["for"]).major
    metric, inch = _CLEARANCE
    hole = next((v for k, v in metric.items() if abs(k - d) < 1e-4),
                next((v * _INCH for k, v in inch.items() if abs(k * _INCH - d) < 1e-4), None))
    if hole is None:
        raise RecipeError(f"no standard clearance hole for {s['for']}; give the hole's \"diameter\"")
    out = {k: v for k, v in s.items() if k not in ("for", "head")} | {"diameter": hole / mm}
    head = s.get("head")
    if head == "counterbored":
        wide, high, *_ = _row("socket_head_screw", d)
        wide = next((v for k, v in _SUNK.items() if abs(k - d) < 1e-4), wide + _INCH / 32)
        out["counterbore"] = {"diameter": wide / mm, "depth": (high + (0.4 if d < 7 else 0.6)) / mm, **deeper}
    elif head == "countersunk":
        inches = any(abs(k * _INCH - d) < 1e-4 for k in inch)
        out["countersink"] = {"diameter": _row("countersunk_screw", d)[0] / mm, "angle": 82 if inches else 90}
    elif head is not None:
        raise RecipeError("\"head\" is \"counterbored\" (a socket head sunk flush) or \"countersunk\"")
    return out


def circlip_seat(shaft: float) -> tuple[float, float]:
    """The diameter and width of the groove for a shaft's circlip, in mm."""
    thick, groove, *_ = _row("circlip", shaft)
    return groove, thick + (0.15 if thick >= 2 else 0.1)


def standard_name(spec: dict) -> str:
    """What a parts list calls it: ``Socket head screw M6x20``."""
    kind = spec.get("standard")
    if kind == "key":                           # by its own size, whichever way it was asked for
        spec = {**spec, "size": "{:g}x{:g}".format(*_key_size(spec))}
    size = str(spec.get("size", "")).strip().upper().replace("X", "x").replace("TR", "Tr")
    if isinstance(spec.get("length"), (int, float)) and "length" in STANDARD.get(kind, ()):
        size += f"x{float(spec['length']):g}"
    return f"{_LABEL.get(kind) or str(kind).replace('_', ' ').capitalize()} {size}".strip()


def standard_part(spec: dict):
    """A catalogue part as a solid, in millimetres, standing as the top of this file says."""
    kind = spec.get("standard")
    if not isinstance(kind, str) or kind not in STANDARD:
        raise RecipeError(f"\"standard\" must be one of {', '.join(sorted(STANDARD))}")
    unknown = set(spec) - STANDARD[kind] - {"standard", "color", "note"}
    if unknown:
        raise RecipeError(f"unknown field(s) {', '.join(sorted(map(str, unknown)))}; {kind} takes "
                          f"{', '.join(sorted(STANDARD[kind]))}")
    if spec.get("size") in (None, ""):
        raise RecipeError(f"a {kind.replace('_', ' ')} needs a \"size\"; there is {_sizes(kind)}")
    if not isinstance(spec.get("threads", False), bool):
        raise RecipeError("\"threads\" must be true (real threads) or false")
    return _BUILD[kind](spec)


# ── Sizes, read ──────────────────────────────────────────────────────────────

def _row(kind: str, d: float) -> tuple:
    """The line of *kind*'s table for a thread (or pin, or shaft) *d* mm across, in mm."""
    metric, inch = _TABLES[kind]
    for table, unit in ((metric, 1.0), (inch, _INCH)):
        for size, row in table.items():
            if abs(size * unit - d) < 1e-4:
                return tuple(x * unit for x in row)
    other = "; a \"pan_head_screw\" comes in M2 and M2.5" if kind == "button_head_screw" and d < 3 else ""
    raise RecipeError(f"no standard {kind.replace('_', ' ')} in that size; there is {_sizes(kind)}{other}")


def _sizes(kind: str) -> str:
    """Every size of a part there is, as they are written."""
    if kind == "ball_bearing":
        return ", ".join(_BEARING)
    if kind == "stepper_motor":
        return ", ".join(f"NEMA{k}" for k in _STEPPER)
    if kind == "threaded_rod":
        return "any thread, e.g. \"M8\" or \"1/4-20\""
    if kind == "key":
        return ", ".join(f"{b}x{h}" for _, b, h, *_ in KEYS) + ", or the shaft's diameter as a number"
    metric, inch = _TABLES[kind]
    letter = "" if kind in ("dowel_pin", "circlip") else "M"
    return ", ".join([f"{letter}{d:g}" for d in metric] + [_inch_size(d, letter) for d in inch])


def _inch_size(d: float, threaded) -> str:
    from .threads import _INCH as coarse
    from .threads import _NUMBERED
    for n, (size, tpi, _) in _NUMBERED.items():
        if threaded and abs(size - d) < 1e-9:
            return f"#{n}-{tpi}"
    top, bottom = d.as_integer_ratio()
    text = str(top) if bottom == 1 else f"{top}/{bottom}"
    return f"{text}-{coarse[d][0]}" if threaded else text


def _plain_size(spec: dict) -> float:
    """The diameter in mm of something without a thread: 6, "6", "6 mm" or "1/4" (inches)."""
    size = spec["size"]
    if isinstance(size, (int, float)) and not isinstance(size, bool):
        return float(size)
    text = re.sub(r"\s|mm|ø|\"|in$", "", str(size).lower()).removeprefix("m")
    if m := re.fullmatch(r"(\d{1,3})/(\d{1,3})", text):
        return _INCH * int(m[1]) / int(m[2]) if int(m[2]) else 0.0
    return float(text) if re.fullmatch(r"\d{1,4}(\.\d{1,4})?", text) else 0.0


def _length_of(spec: dict) -> float:
    length = _number(spec, "length")
    if not 0.1 <= length <= MAX_PART:
        raise RecipeError(f"\"length\" must be between 0.1 and {MAX_PART:g} mm")
    return length


# ── Screws ───────────────────────────────────────────────────────────────────

def _cap_screw(spec: dict):
    t, length = read_thread(spec["size"]), _length_of(spec)
    dk, k, s, deep = _row("socket_head_screw", t.major)
    r, c = dk / 2, 0.06 * t.major
    head = _turned([(0, 0), (r, 0), (r, k - c), (r - c, k), (0, k)])
    # ISO 4762 and ASME B18.3: longer screws are threaded for twice the diameter and a bit
    return _screw(spec, t, _socketed(head, s, k, deep), length, 2 * t.major + (12.7 if _is_inch(t) else 12))


def _button_screw(spec: dict):
    t, length = read_thread(spec["size"]), _length_of(spec)
    dk, k, s, deep = _row("button_head_screw", t.major)
    r, rim, top = dk / 2, 0.08 * k, 0.6 * s     # a dome from its rim to a flat round the socket
    centre = (top ** 2 + k ** 2 - r ** 2 - rim ** 2) / (2 * (k - rim))
    dome = math.hypot(top, k - centre)
    a = (math.atan2(rim - centre, r) + math.atan2(k - centre, top)) / 2
    head = _turned([(0, 0), (r, 0), (r, rim), ((dome * math.cos(a), centre + dome * math.sin(a)), (top, k)),
                    (0, k)])
    return _screw(spec, t, _socketed(head, s, k, deep), length, length)


def _pan_screw(spec: dict):
    t, length = read_thread(spec["size"]), _length_of(spec)
    dk, k, lobes, deep = _row("pan_head_screw", t.major)
    r, c, crown = dk / 2, 0.15 * k, 0.8 * dk    # straight sides, a small round and a shallow dome

    def top(x: float) -> float:
        return k - crown + math.sqrt(crown ** 2 - x ** 2)
    head = _turned([(0, 0), (r, 0), (r, top(r) - c), ((r - 0.3 * c, top(r) - 0.2 * c), (r - c, top(r - c))),
                    ((r / 2, top(r / 2)), (0, k))])
    return _screw(spec, t, _cut(head, _six_lobes(lobes, k - deep, deep + 1)), length, length)


def _countersunk_screw(spec: dict):
    t, length = read_thread(spec["size"]), _length_of(spec)
    sharp, dk, s, deep = _row("countersunk_screw", t.major)
    slope = 1 / math.tan(math.radians(41 if _is_inch(t) else 45))
    k = (sharp - t.major) / 2 * slope
    if length < 1.2 * k:
        raise RecipeError(f"a countersunk screw's length is measured over its head, which is {k:.3g} mm deep; "
                          f"{length:g} mm is too short")
    head = _turned([(0, 0), (dk / 2, 0), (dk / 2, -(sharp - dk) / 2 * slope), (t.major / 2, -k), (0, -k)])
    body = _screw(spec, t, head, length - k, length, -k)
    return _cut(body, _prism(6, s, -deep, deep + 1))


def _hex_bolt(spec: dict):
    t, length = read_thread(spec["size"]), _length_of(spec)
    s, k = _row("hex_bolt", t.major)
    head = _common(_prism(6, s, 0, k), _barrel(s, 0, k, top_only=True))
    if _is_inch(t):                             # ASME B18.2.1, then ISO 4014
        more = 6.35 if length <= 152.4 else 12.7
    else:
        more = 6 if length <= 125 else 12 if length <= 200 else 25
    return _screw(spec, t, head, length, 2 * t.major + more)


def _screw(spec: dict, t, head, length: float, threaded: float, z: float = 0.0):
    """A head with its shank from *z* down, the last *threaded* of it with a thread if asked."""
    if spec.get("threads"):
        # a screw that would be left only a short smooth part is threaded up to its head
        smooth = length - threaded if length - threaded > 6 * t.pitch else 0.0
        return _fuse(head, shank(t, length, smooth, (0, 0, z)))
    r, c = t.major / 2, 0.6 * min(t.pitch, length / 3)
    return _fuse(head, _turned([(0, z), (r, z), (r, z - length + c), (r - c, z - length), (0, z - length)]))


def _set_screw(spec: dict):
    t, length = read_thread(spec["size"]), _length_of(spec)
    s, = _row("set_screw", t.major)
    deep = min(0.6 * t.major, 0.6 * length)
    return _cut(_rod(spec, t, length), _prism(6, s, -deep, deep + 1))


def _rod(spec: dict, t=None, length: float = 0.0):
    """A length of thread with no head, its top on Z = 0."""
    t = t or read_thread(spec["size"])
    length = length or _length_of(spec)
    if spec.get("threads"):
        return threaded_rod(t, length, axis=(0, 0, -1))
    return _pin(t.major / 2, length, 0.6 * min(t.pitch, length / 3))


def _pin(r: float, length: float, c: float, slope: float = 1.0):
    """A plain pin with its ends chamfered over a length *c*, at 45° or as *slope* has it."""
    tip = r - c * slope
    return _turned([(0, 0), (tip, 0), (r, -c), (r, c - length), (tip, -length), (0, -length)])


def _dowel_pin(spec: dict):
    d, length = _plain_size(spec), _length_of(spec)
    c, = _row("dowel_pin", d)
    return _pin(d / 2, length, min(c, length / 3), math.tan(math.radians(15)))


def _is_inch(t) -> bool:
    """Whether a screw's size is an inch one: what else its standard says goes by that."""
    return any(abs(t.major - d * _INCH) < 1e-4 for d in (*_CAP_SCREW[1], *_HEX_BOLT[1]))


def _socketed(head, s: float, top: float, deep: float):
    return _cut(head, _prism(6, s, top - deep, deep + 1))


# ── Nuts, washers, inserts ───────────────────────────────────────────────────

def _hex_nut(spec: dict):
    t = read_thread(spec["size"])
    s, m = _row("hex_nut", t.major)
    return _bored(spec, t, _common(_prism(6, s, 0, m), _barrel(s, 0, m)), 0, m)


def _lock_nut(spec: dict):
    t = read_thread(spec["size"])
    s, m, h = _row("lock_nut", t.major)
    r, c = 0.46 * s, 0.25 * (h - m)
    ring = _turned([(0, 0), (r, 0), (r, h - c), (r - c, h), (0, h)])
    nut = _fuse(_common(_prism(6, s, 0, m), _barrel(s, 0, m)), ring)
    # The nylon is drawn pushed back to where the screw puts it.
    nut = _cut(nut, _cylinder(t.major / 2 + (0.1 * t.pitch if spec.get("threads") else 0), m, h))
    return _bored(spec, t, nut, 0, m)


def _insert(spec: dict):
    """A brass insert for plastic, drawn at the size of the hole it is melted into: the knurls
    bite into the wall, and the plastic that moves fills the grooves between them."""
    t = read_thread(spec["size"])
    length, d = _row("heat_set_insert", t.major)
    r, g = d / 2, 0.06 * d
    body = _turned([(0, 0), (r, 0), (r, -0.42 * length), (r - g, -0.45 * length), (r - g, -0.55 * length),
                    (r, -0.58 * length), (r, -0.85 * length), (r - g, -0.88 * length), (r - g, -length),
                    (0, -length)])
    return _bored(spec, t, body, -length, length)


def _bored(spec: dict, t, body, z: float, h: float):
    """*body* with a hole from *z* up through *h*: plain to the thread's outside, or tapped."""
    if not spec.get("threads"):
        return _cut(body, _cylinder(t.major / 2, z - 1, h + 1.01))
    d = tap_drill(t)
    drilled = _cut(body, _cylinder(d / 2, z - 1, h + 1.01))
    return _edit("thread", {"size": spec["size"], "near": [d / 2, 0, z]}, drilled, [], "")


def _washer(spec: dict):
    hole, outside, h = _row("washer", read_thread(spec["size"]).major)
    return _ring(hole / 2, outside / 2, 0, h)


def _spring_washer(spec: dict):
    """Drawn pressed flat, as it is when the screw is tight."""
    hole, outside, h = _row("spring_washer", read_thread(spec["size"]).major)
    gap, lean = 0.12 * h, 0.35 * h
    slot = _solid("extrude", {"plane": "YZ", "distance": outside, "profile": {"type": "polygon", "points": [
        [-gap - 2 * lean, -h / 2], [gap - 2 * lean, -h / 2], [gap + 2 * lean, 1.5 * h],
        [2 * lean - gap, 1.5 * h]]}})
    return _cut(_ring(hole / 2, outside / 2, 0, h), slot)


def _circlip(spec: dict):
    """An outside circlip as it sits in its groove, the gap between its lugs towards +X."""
    h, groove, wide, lug, eye = _row("circlip", _plain_size(spec))
    r, apart = groove / 2, 1.1 * eye            # from the middle of the gap to the middle of a lug
    lugs = [_solid("box", {"size": [lug + 0.5 * r, 1.8 * eye, h], "corner": [0.5 * r, y - 0.9 * eye, 0]})
            for y in (-apart, apart)]
    ring = _fuse(_cylinder(r + wide, 0, h), *lugs)
    ring = _cut(ring, _solid("box", {"size": [3 * r + lug, 2 * apart - 1.8 * eye, 3 * h],
                                     "corner": [0, 0.9 * eye - apart, -h]}), _cylinder(r, -h, 3 * h))
    return _cut(ring, *[_cylinder(eye / 2, -h, 3 * h, r + lug - 0.8 * eye, y) for y in (-apart, apart)])


def _key(spec: dict):
    """A parallel key with round ends, the way it comes out of the slot cutter's path."""
    (b, h), length = _key_size(spec), _length_of(spec)
    if length < b:
        raise RecipeError(f"a key {b:g} wide is at least that long")
    if length - b < 1e-6:
        return _cylinder(b / 2, 0, h)
    return _solid("extrude", {"plane": "XY", "distance": h, "profile": {"type": "slot", "length": length, "width": b}})


def _key_size(spec: dict) -> tuple[float, float]:
    """(width, height) of a key, asked for as "5x5" or by the diameter of its shaft."""
    size = spec.get("size")
    if isinstance(size, (int, float)) and not isinstance(size, bool):
        return key_for(size)[:2]
    if m := re.fullmatch(r"(\d+)(?:x(\d+))?", re.sub(r"\s|mm", "", str(size).lower().replace("×", "x"))):
        for _, b, h, *_ in KEYS:
            if b == int(m[1]) and m[2] in (None, str(h)):
                return b, h
    raise RecipeError(f"no standard key {size!r}; there is {_sizes('key')}")


# ── Bearings and motors ──────────────────────────────────────────────────────

def _bearing(spec: dict):
    """Two rings and a set of balls in their grooves: the outside dimensions are the standard's,
    the insides are representative."""
    key = re.sub(r"\s", "", str(spec["size"]).lower())
    plain = re.sub(r"-?(2rs1?|rs|2z|zz|z|dd|uu)$", "", key)
    if plain not in _BEARING:
        raise RecipeError(f"unknown bearing {spec['size']!r}; there is {_sizes('ball_bearing')}")
    bore, outside, width = _BEARING[plain]
    if plain != key:
        width = _SHIELDED_WIDTH.get(plain, width)
    gap = (outside - bore) / 2
    ball = min(gap * 0.58, width * 0.8)
    pitch_r = (bore + outside) / 4
    ring = gap * 0.29
    inner = _ring(bore / 2, bore / 2 + ring, -width / 2, width)
    outer = _ring(outside / 2 - ring, outside / 2, -width / 2, width)
    groove = _torus(pitch_r, ball / 2 * 1.03)
    count = max(6, int(math.pi * 2 * pitch_r / (ball * 1.35)))
    balls = [_solid("sphere", {"diameter": ball, "center": [pitch_r * math.cos(a), pitch_r * math.sin(a), 0.0]})
             for a in (2 * math.pi * k / count for k in range(count))]
    return _compound([_cut(inner, groove), _cut(outer, groove)] + balls)


def _stepper(spec: dict):
    """A stepper motor as a block: what matters is its mounting face, its holes and its shaft."""
    frame = re.sub(r"[\s-]|nema", "", str(spec["size"]).lower())
    if frame not in _STEPPER:
        raise RecipeError(f"unknown motor {spec['size']!r}; there is {_sizes('stepper_motor')}")
    side, usual, apart, hole, deep, pilot, rise, d, reach = _STEPPER[frame]
    length = _length_of(spec) if "length" in spec else usual
    if length < 10:
        raise RecipeError("\"length\" of a stepper motor is that of its body, at least 10 mm")
    corners = [(x * apart / 2, y * apart / 2) for x in (-1, 1) for y in (-1, 1)]
    body = _solid("extrude", {"plane": "XY", "offset": -length, "distance": length, "profile": {
        "type": "rect", "size": [side, side], "corner_radius": 0.09 * side}})
    cuts = [_cylinder(hole / 2, -(deep or _FLANGE + 1), (deep or _FLANGE + 1) + 1, x, y) for x, y in corners]
    if deep is None:                            # room for a nut behind the flange
        open_ = side / 2 - apart / 2 + 1.1 * hole
        cuts += [_solid("box", {"size": [open_, open_, length],
                                "corner": [x if x > 0 else x - open_, y if y > 0 else y - open_,
                                           -length - _FLANGE]})
                 for x in (side / 2 - open_, open_ - side / 2) for y in (side / 2 - open_, open_ - side / 2)]
    shaft = _turned([(0, -1), (pilot / 2, -1), (pilot / 2, rise), (d / 2, rise), (d / 2, reach - 0.5),
                     (d / 2 - 0.5, reach), (0, reach)])
    flat = _solid("box", {"size": [d, d, 0.65 * reach], "corner": [0.4 * d, -d / 2, 0.36 * reach]})
    return _fuse(_cut(body, *cuts), _cut(shaft, flat))


# ── Pieces ───────────────────────────────────────────────────────────────────

def _solid(op: str, spec: dict):
    from .build import _primitive
    return _primitive(op, spec)


def _cylinder(r: float, z: float, h: float, x: float = 0.0, y: float = 0.0):
    return _solid("cylinder", {"radius": r, "height": h, "base": [x, y, z]})


def _ring(inside: float, outside: float, z: float, h: float):
    return _turned([(inside, z), (outside, z), (outside, z + h), (inside, z + h)])


def _torus(R: float, r: float):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeTorus

    from .build import _ax2
    return BRepPrimAPI_MakeTorus(_ax2([0, 0, 0], [0, 0, 1]), R, r).Shape()


def _prism(sides: int, across_flats: float, z: float, h: float):
    """A regular prism with a flat towards +X."""
    return _solid("extrude", {"plane": "XY", "offset": z, "distance": h, "profile": {
        "type": "regular_polygon", "sides": sides, "across_flats": across_flats, "angle": 180 / sides}})


def _six_lobes(across: float, z: float, h: float):
    """What a Torx driver leaves room for: ISO 10664, whose hollows are 0.72 as far apart as its lobes."""
    def at(angle: float, d: float) -> list[float]:
        return [d / 2 * math.cos(math.radians(angle)), d / 2 * math.sin(math.radians(angle))]
    outline = [at(-15, 0.86 * across)]
    for a in range(0, 360, 60):
        outline += [{"through": at(a, across), "to": at(a + 15, 0.86 * across)},
                    {"through": at(a + 30, 0.72 * across), "to": at(a + 45, 0.86 * across)}]
    return _solid("extrude", {"plane": "XY", "offset": z, "distance": h,
                              "profile": {"type": "polygon", "points": outline}})


def _turned(points):
    """A solid turned about Z from (radius, z) points; an arc is ((through), (to))."""
    drawn = [p if isinstance(p[0], (int, float)) else {"through": list(p[0]), "to": list(p[1])} for p in points]
    return _solid("revolve", {"plane": "XZ", "axis": "+z", "profile": {
        "type": "polygon", "points": [list(p) if isinstance(p, tuple) else p for p in drawn]}})


def _barrel(s: float, z: float, h: float, top_only: bool = False):
    """What rounds off a hex's corners: a cylinder across them, chamfered at 30°."""
    R = s / 2 / math.cos(math.pi / 6) + 0.01
    r = s / 2 * 0.95
    c = min((R - r) * math.tan(math.radians(30)), h * 0.45)
    low = [(0, z), (R, z)] if top_only else [(0, z), (r, z), (R, z + c)]
    return _turned(low + [(R, z + h - c), (r, z + h), (0, z + h)])


def _cut(a, *tools):
    from .build import _boolean
    return _boolean("cut", a, list(tools))


def _common(a, b):
    from .build import _boolean
    return _boolean("intersect", a, [b])


def _fuse(a, *others):
    from .build import _boolean
    return _boolean("add", a, list(others))


def _compound(shapes):
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Compound
    builder, out = BRep_Builder(), TopoDS_Compound()
    builder.MakeCompound(out)
    for s in shapes:
        builder.Add(out, s)
    return out


_BUILD = {"socket_head_screw": _cap_screw, "countersunk_screw": _countersunk_screw,
          "button_head_screw": _button_screw, "pan_head_screw": _pan_screw, "set_screw": _set_screw,
          "hex_bolt": _hex_bolt,
          "threaded_rod": _rod, "hex_nut": _hex_nut, "lock_nut": _lock_nut, "washer": _washer,
          "spring_washer": _spring_washer, "heat_set_insert": _insert, "dowel_pin": _dowel_pin,
          "circlip": _circlip, "key": _key, "ball_bearing": _bearing, "stepper_motor": _stepper}
