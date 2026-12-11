"""CADVERT web server.

Endpoints:
  GET  /                        → UI (index.html)
  GET  /app/                    → the desktop client: 3D view, part design, 2D drawings (static/app)
  POST /convert                 → upload CAD file, run full pipeline, return Tier 0 + images
                                  (a DXF opens as a 2D drawing)
  POST /design                  → start a design session: the model builds a part (or, with
                                  {"kind": "drawing"}, draws a 2D drawing) from a recipe
  GET  /drawing/{session_id}    → a drawing session's drawing as lines and fills, for a 2D view
  POST /chat/{session_id}       → stream an LLM response (OpenAI or Claude) with Tier 0 context + tool calling
  POST /tool/{session_id}       → run one geometry tool directly (for clients running their own LLM)
  GET  /tools                   → tool definitions
  DELETE /session/{session_id}  → clean up temp files
"""

from __future__ import annotations
import asyncio
import base64
import io
import json
import math
import mimetypes
import os
import re
import shutil
import sys
import tempfile
import time
import uuid
import zipfile

# Load .env file from project root if it exists (stdlib only, no dotenv needed)
_env_path = os.path.join(os.path.dirname(__file__), "..", "..", ".env")
if os.path.exists(_env_path):
    with open(_env_path, encoding="utf-8") as _f:
        for _line in _f:
            _line = _line.strip()
            if _line and not _line.startswith("#") and "=" in _line:
                _k, _v = _line.split("=", 1)
                os.environ.setdefault(_k.strip(), _v.strip())
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional
from urllib.parse import quote

from fastapi import FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .build import step_names
from .drafting import SYMBOLS
from .utils import extent, file_stem, surface_area, volume_properties
from .worker import Worker

# Type files by Python's built-in table only. By default mimetypes also reads system tables
# such as /etc/apache2/mime.types; the Mac App Sandbox denies that read, and the PermissionError
# turned every rendered view served from /sessions into a 500.
mimetypes.knownfiles = []
mimetypes.init()
# On Windows init() also reads the registry, where another program may have registered .js as
# text/plain; a browser then refuses to run the page's scripts. Say what our own files are.
for _type, _ext in (("text/javascript", ".js"), ("text/css", ".css"), ("text/html", ".html"),
                    ("image/svg+xml", ".svg"), ("image/png", ".png")):
    mimetypes.add_type(_type, _ext)

# ── Paths ─────────────────────────────────────────────────────────────────────

STATIC_DIR = Path(__file__).parent / "static"
# Where uploads and rendered views live. Everything here is regenerable from the user's
# own CAD file, so it belongs in a cache: the desktop app points CADVERT_DATA_DIR at its
# sandbox Caches directory, and the CLI falls back to the system temp folder.
UPLOAD_DIR = Path(os.environ.get("CADVERT_DATA_DIR") or (Path(tempfile.gettempdir()) / "cadvert_sessions"))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# ── Limits ────────────────────────────────────────────────────────────────────
# The engine runs on the machine that owns the file — there is no hosted service and
# no accounts. These are sanity bounds, not a business model.

# Max upload size
MAX_FILE_MB = int(os.environ.get("MAX_FILE_MB", "500"))
# Max messages in chat history accepted from client
MAX_HISTORY_MESSAGES = int(os.environ.get("MAX_HISTORY_MESSAGES", "30"))
# Max length of a single user message
MAX_MESSAGE_CHARS = int(os.environ.get("MAX_MESSAGE_CHARS", "4000"))
# Suggested models, newest first. These are only defaults for the picker — the engine
# does not gate on them. A hardcoded allow-list goes stale the moment a provider ships
# something new, and the old behaviour (silently swapping in a cheaper default) meant a
# user could ask for their best model and be answered by a different one without being
# told. The app fetches the live list from the provider when a key is present.
SUGGESTED_OPENAI_MODELS = [
    ("gpt-6-astra",   "GPT-6 Astra"),
    ("gpt-5.6-sol",   "GPT-5.6 Sol"),
    ("gpt-5.6-terra", "GPT-5.6 Terra"),
    ("gpt-5.6-luna",  "GPT-5.6 Luna"),
    ("gpt-5.5",       "GPT-5.5"),
    ("gpt-5.4",       "GPT-5.4"),
]
SUGGESTED_ANTHROPIC_MODELS = [
    ("claude-fable-5-1", "Claude Fable 5.1"),
    ("claude-opus-5",    "Claude Opus 5"),
    ("claude-opus-4-8",  "Claude Opus 4.8"),
    ("claude-sonnet-5",  "Claude Sonnet 5"),
    ("claude-haiku-4-5", "Claude Haiku 4.5"),
]
ALLOWED_MODELS = {m for m, _ in SUGGESTED_OPENAI_MODELS}            # kept for callers
ALLOWED_ANTHROPIC_MODELS = {m for m, _ in SUGGESTED_ANTHROPIC_MODELS}

# Keys come from the environment the app starts the engine with, or from a request
# header. They are the user's own; nothing is billed centrally.
SERVER_OPENAI_KEY: Optional[str] = os.environ.get("OPENAI_API_KEY")

# Whether an opened file gets its seven standard views drawn as images. A client with its own
# 3D view can turn them off (CADVERT_RENDER_VIEWS=0): they take a few seconds, and they need
# OpenGL 3.2, which a Windows PC on a remote desktop or a basic graphics driver doesn't have.
RENDER_VIEWS = os.environ.get("CADVERT_RENDER_VIEWS", "1").strip().lower() not in ("0", "false", "no")

# ── App ───────────────────────────────────────────────────────────────────────

_ALLOWED_ORIGINS = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "*").split(",")]

app = FastAPI(title="CADVERT")
app.add_middleware(
    CORSMiddleware,
    allow_origins=_ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/sessions", StaticFiles(directory=str(UPLOAD_DIR)), name="sessions")


class _ClientFiles(StaticFiles):
    """The desktop client's files, checked for changes on every load: without this a web view
    may keep running the old scripts after an update."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


app.mount("/app", _ClientFiles(directory=str(STATIC_DIR / "app"), html=True), name="app")

_executor = ThreadPoolExecutor(max_workers=2)
# Parts and assemblies are built in a process of their own (worker.py).
_worker = Worker()

# Session store with timestamps for TTL cleanup
_sessions: dict[str, dict] = {}
_session_timestamps: dict[str, float] = {}
SESSION_TTL_HOURS = int(os.environ.get("SESSION_TTL_HOURS", "24"))


@app.on_event("startup")
async def _start_cleanup_task():
    # Sweep once at startup: sessions left behind by a previous run are not in memory,
    # so a memory-only sweep never sees them and they live forever.
    _sweep_expired(startup=True)
    asyncio.create_task(_cleanup_loop())


def _sweep_expired(startup: bool = False) -> int:
    """Delete expired sessions from memory and disk. Returns how many went.

    Walks the directory rather than the in-memory table, so orphans from earlier runs
    are collected too — that is the difference between a cache with a limit and one that
    only grows.
    """
    cutoff = time.time() - SESSION_TTL_HOURS * 3600
    removed = 0

    for sid, ts in list(_session_timestamps.items()):
        if ts < cutoff:
            _sessions.pop(sid, None)
            _session_timestamps.pop(sid, None)
            shutil.rmtree(UPLOAD_DIR / sid, ignore_errors=True)
            removed += 1

    try:
        for entry in UPLOAD_DIR.iterdir():
            if not entry.is_dir() or entry.name in _sessions:
                continue
            try:
                if entry.stat().st_mtime < cutoff:
                    shutil.rmtree(entry, ignore_errors=True)
                    removed += 1
            except OSError:
                continue
    except OSError:
        pass

    if removed:
        print(f"[cleanup] removed {removed} expired session(s){' at startup' if startup else ''}")
    return removed


async def _cleanup_loop():
    """Sweep expired sessions every hour."""
    while True:
        await asyncio.sleep(3600)
        _sweep_expired()


def _cache_usage() -> dict:
    """Size and session count on disk, for the app's cache control."""
    total = files = sessions = 0
    try:
        for entry in UPLOAD_DIR.iterdir():
            if not entry.is_dir():
                continue
            sessions += 1
            for root, _dirs, names in os.walk(entry):
                for n in names:
                    try:
                        total += os.path.getsize(os.path.join(root, n))
                        files += 1
                    except OSError:
                        continue
    except OSError:
        pass
    return {
        "path": str(UPLOAD_DIR),
        "sessions": sessions,
        "files": files,
        "bytes": total,
        "megabytes": round(total / (1024 * 1024), 1),
        "active_sessions": len(_sessions),
        "ttl_hours": SESSION_TTL_HOURS,
    }


# _sessions and _session_timestamps declared above near app startup


# ── OpenAI tool definitions ───────────────────────────────────────────────────

CADVERT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_feature",
            "description": (
                "Get full geometric detail for a specific feature (hole, boss, fillet, "
                "countersink, pattern, etc.) including all constituent faces with exact "
                "surface parameters, boundary edges, and measurements."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "feature_id": {
                        "type": "string",
                        "description": "Feature ID from the part summary, e.g. 'hole_1', 'fillet_3', 'pattern_1'",
                    }
                },
                "required": ["feature_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_face",
            "description": (
                "Get exact geometry for a specific B-REP face including surface type, "
                "parameters (normal, radius, axis, etc.), area, and all boundary edges "
                "with their dihedral angles."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "face_id": {
                        "type": "string",
                        "description": "Face ID, e.g. 'F12' or '12'",
                    }
                },
                "required": ["face_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_edge",
            "description": (
                "Get exact geometry for a specific edge: curve type, length, "
                "the two faces it connects, and the dihedral angle between them."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "edge_id": {
                        "type": "string",
                        "description": "Edge ID, e.g. 'E5' or '5'",
                    }
                },
                "required": ["edge_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "measure_distance",
            "description": (
                "Compute the exact minimum distance between two geometric entities "
                "using OCC's BRepExtrema. Returns distance and the closest points on each entity."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "entity_a": {
                        "type": "string",
                        "description": "First entity: face ID like 'F12', feature like 'hole_1', or point 'x,y,z'",
                    },
                    "entity_b": {
                        "type": "string",
                        "description": "Second entity: same format as entity_a",
                    },
                },
                "required": ["entity_a", "entity_b"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_neighbors",
            "description": (
                "Get all faces adjacent to a given face within N edge hops, "
                "with their geometry and the connecting edge info."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "face_id": {
                        "type": "string",
                        "description": "Starting face ID, e.g. 'F12'",
                    },
                    "depth": {
                        "type": "integer",
                        "description": "Number of edge hops to traverse (default 1 = immediate neighbors)",
                        "default": 1,
                    },
                },
                "required": ["face_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_component",
            "description": (
                "Get one named assembly component: how many are fitted, its volume and "
                "bounding box, its face IDs and the features detected in it. Use the part "
                "name exactly as listed in the ASSEMBLY table of the summary."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Component name, e.g. 'Belt S5M-300' or 'ISO 4762 - M8 x 20'. Partial names match.",
                    }
                },
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compute_mass",
            "description": (
                "Compute mass from the modelled geometry for a given material density. "
                "Returns per-part and total mass in g, kg, oz and lb. Optionally restrict "
                "to parts whose name contains a filter, e.g. 'ISO 4762' for screws. "
                "Always use this rather than multiplying volumes yourself."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "density_g_cm3": {
                        "type": "number",
                        "description": "Material density in g/cm³ (steel 7.85, aluminium 2.70, brass 8.50, ABS 1.04). Default 7.85.",
                    },
                    "name_filter": {
                        "type": "string",
                        "description": "Only include parts whose name contains this text. Omit for the whole assembly.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_faces",
            "description": "Find faces matching geometric criteria (type, radius range, area range).",
            "parameters": {
                "type": "object",
                "properties": {
                    "surface_type": {
                        "type": "string",
                        "enum": ["plane", "cylinder", "cone", "sphere", "torus", "nurbs"],
                        "description": "Filter by surface type",
                    },
                    "radius_min": {"type": "number", "description": "Minimum radius in part units"},
                    "radius_max": {"type": "number", "description": "Maximum radius in part units"},
                    "area_min":   {"type": "number", "description": "Minimum face area in part units²"},
                    "area_max":   {"type": "number", "description": "Maximum face area in part units²"},
                },
            },
        },
    },
]


# Offered only to clients with a 3D view (the app sends "viewer": true). It changes what the
# user sees, not what the model knows, so the web page and /tools never list it.
SHOW_TOOL = {
    "type": "function",
    "function": {
        "name": "show_in_viewer",
        "description": (
            "Highlight part of the model in the user's 3D view and turn the view to it. Use it "
            "only when the question is about finding or identifying something on the part — "
            "which or where something is ('which wall is thinnest', 'where is hole_3', 'what's "
            "the biggest hole') — or when the user asks to see, show or highlight it. Not for "
            "general questions such as overall size, mass, counts or advice. Call it once, as soon "
            "as you know what to show, before writing your answer."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "targets": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "What to highlight: face IDs (F12), edge IDs (E5 shows the two faces it "
                        "joins), feature IDs (hole_3, fillet_1, pattern_2), a feature type for "
                        "every feature of that type (fillet, through_hole), or component names "
                        "from the ASSEMBLY table."
                    ),
                },
                "label": {
                    "type": "string",
                    "description": "A few words naming what is shown, with its key value, e.g. 'Thinnest wall · 1.6 mm'.",
                },
            },
            "required": ["targets"],
        },
    },
}
SHOW_TOOL_NAME = SHOW_TOOL["function"]["name"]


# Offered only in a design session (POST /design): the model makes the part. Recipes are JSON
# carried out by build.py — nothing the model writes is run as code.
_UPDATE = {
    "update": {"type": "boolean", "description": "true to change the current one: send only what is different"},
    "remove": {"type": "array", "items": {"type": "string"}, "description": "With update: steps to take out, by id"},
}
_CUT = {"type": "object", "description": (
    "Where to cut the picture open, to see inside: {\"x\": 30} (or y, z) cuts square to that axis, there, and "
    "shows that view large. Left out, the cut goes through the middle. A call with nothing but a cut or a look "
    "looks at the current one again, without building it.")}
_LOOK = {"type": "object", "description": (
    "A large view of your own: {\"from\": \"+y\"} or [x, y, z], the side the eye is on; \"at\": a point [x, y, z] or "
    "the name of a part, to come closer to; \"size\": how many millimetres to show there. With a cut and no "
    "\"from\", it is the cut that is seen closer.")}

_RECIPE_GUIDE = """\
Build, or rebuild, the part from a recipe: an ordered list of steps that add material, cut it \
away or finish edges. Returns a picture from five sides and cut open, the analysis of what was built \
(size, faces, detected features) and warnings, or the step that failed and why.

TO CHANGE the current part, send "update": true with only what is different: "params" are merged, a step \
replaces the one with its "id", a new one goes at the end (or before the step whose id is its "before"), \
"remove" takes steps out by id. So give an "id" to every step that may change.

CONVENTIONS: millimetres (or "units": "in"), Z is up. Points are [x, y, z]. Directions are "+x", \
"-x", "+y", "-y", "+z", "-z" or [dx, dy, dz]. The pictures look from +X and -Y above, so let the front of \
a thing, such as a car's nose, point to +X.

NAMED SIZES AND FORMULAS: "params": {"w": 80, "wall": 3, "inside": "=w - 2*wall", "screw": "M5"}, and then \
any number may be a formula: "=w/2 - 8". They know + - * / % ^, comparisons, "a if b else c", sqrt, abs, \
min, max, round, floor, ceil, hypot, pi, and sin, cos, tan, atan2… in DEGREES. Name the sizes a user \
may want to change and everything that depends on them, so that a change is one number.
"repeat": {"i": 6} on a step makes it once for each i = 0…5 ({"i": [1, 6]}: 1…6), for what a pattern can't \
say; in a list of points, {"repeat": {"k": 40}, "point": ["=30*cos(9*k)", "=20*sin(9*k)"]} stands for 40 \
points, for a curve given by an equation.

SOLID STEPS — each takes "mode": "add" (default), "cut" or "intersect", and an optional "pattern":
- box: "size" [x, y, z]; placed by "center" [x, y, z] or "corner" (its minimum corner). Default: \
centred on X and Y, sitting on Z = 0.
- cylinder: "diameter" (or "radius"), "height", "base" [x, y, z] (centre of the starting circle, \
default origin), "axis" (default "+z").
- cone: "diameter1" at the base, "diameter2" at the far end (0 for a point), "height", "base", "axis".
- sphere: "diameter", "center".
- extrude: a 2D "profile" drawn on "plane" "XY", "XZ" or "YZ" at "offset" (the coordinate along \
the plane's third axis), pushed "distance" along that third axis (+Z, +Y or +X; negative goes the \
other way); "symmetric": true centres it on the plane. Profile points use the plane's two axes in \
order: XY → [x, y], XZ → [x, z], YZ → [y, z].
- revolve: a "profile" on "plane"/"offset" turned about "axis" ("x", "y" or "z", lying in that \
plane) through "axis_point" (default origin) by "angle" degrees (default 360). Keep the profile on \
one side of the axis — e.g. plane "XZ" with every x ≥ 0, axis "z", for a turned part.

PROFILES: {"type": "rect", "size": [w, h], "center": [u, v], "corner_radius": r} · \
{"type": "circle", "diameter": d, "center": [u, v]} · {"type": "slot", "length": end to end, \
"width": w, "center": [u, v], "angle": degrees} · {"type": "regular_polygon", "sides": n, \
"across_flats": f (or "diameter" across corners), "center", "angle"} · {"type": "polygon", \
"points": [[u, v], …], "corner_radius": r} where a point may instead be \
{"to": [u, v], "through": [u, v]} for an arc from the previous point · {"type": "spline", "points": \
[[u, v], …]}, a smooth closed curve through them, where {"corner": [u, v]} is a sharp point and {"line": \
[u, v]} is reached by a straight line · {"type": "ellipse", "size"} · {"type": "superellipse", "size", \
"exponent": 2 an ellipse … 4 a soft-cornered box} · {"type": "airfoil", "naca": "4412", "chord"}. Any \
profile may have "holes": [profiles] cut out of it. "center" defaults to [0, 0].

HOLE: {"op": "hole", "at": [x, y, z] or a list of points, each ON the surface where the drill enters, \
"direction": into the material (default "-z"), "depth": leave it out to go through everything in line, \
and one of:
- "for": "M5" — for a screw to pass through; "head": "counterbored" sinks a socket head, "countersunk" a \
flat one, at the right sizes. "counterbore": {"depth": 8} with it sinks the head deeper, as it must where the \
surface curves away. On a curved surface "at" may lie outside the part; depths count from "at".
- "thread": "M5" — tapped, to be screwed into, with a real thread ("threads": "cosmetic" for the tap drill \
only); "thread_depth" if not to the end.
- "diameter", optionally with "counterbore": {"diameter", "depth"} or "countersink": {"diameter", "angle": 90}.

THREADS are written "M8", "M10x1", "1/4-20", "#8-32", "Tr8x2" or "Tr8x8(P2)" (lead screws, here four starts), \
"1/2-10 ACME", "G1/2" (pipe), "PCO-1881" or "28-400" (bottles). All take "hand": "left", "starts": 3, and \
"clearance": the room on the radius, about 0.1–0.2 on each part when printed.
- threaded_rod: "size", "length", "base", "axis"; "mode": "cut" cuts the matching inside thread, exactly as \
long as the hole.
- thread: cuts one on a round boss or in a bore that is there, so it comes last: "size" (the boss has its \
outside diameter, the bore its tap drill's), "near" [x, y, z] on that round face at the end to start from, \
"length" from the part's end. Or give "pitch" alone, for a thread on any diameter, such as a jar and its lid; \
"depth" (measured on the radius, 0.05–0.44 × pitch) makes it shallower, with flanks that print without \
support, and "form": "rounded" like a bottle's.
- keyway: the slot for a key in a shaft, at the standard size: "near" [x, y, z] on the round face at the end to \
measure from, "length", "offset" from that end, "toward" (default +X).
- circlip_groove: on a shaft, at the standard size: "near", "offset".

GEARS AND SPRINGS:
- gear: "module", "teeth", "width", and "bore", "keyway": true (at +X, in line with a tooth), "hub": \
{"diameter", "height"} (its height adds to the width), "helix_angle", "herringbone": true, "internal": true \
(a ring), "backlash" (0.05–0.1 × module), "base", "axis", "angle". Pitch diameter = module × teeth / \
cos(helix_angle); two that mesh stand half the sum of theirs apart, with opposite helix angles. Make them as \
parts of an assembly, where "spin": "fit" sets their teeth between each other.
- rack: "module", "teeth", "width", "height", "base" (the middle of its back), "along", "facing". Its pitch \
line is one module below the tips.
- spring: "wire", "diameter" (outside), "turns", "length", "ends": "closed" | "ground" | "open", "base", "axis".
- helix: winds a "profile" (x from the axis, y up it) round "axis": "pitch", "turns" or "height", "base"; with \
"mode": "cut" a spiral groove.

FLOWING SHAPES, solid steps too; never build a curved body out of boxes and fillets:
- freeform: a body drawn by its silhouettes, for a mouse, a car, a hull, a handle, a bottle. "axis": "x" (the \
way it runs), and along it, each a number or [position, value] points joined by a smooth curve: "top" and \
"bottom" (heights) and "width"; along "z": "width" and "depth", or "width" alone for a round body. "center" \
moves the middle sideways, or give "left" and "right" instead of "width" where the two sides differ, and \
"crest", how far sideways the highest line is. "shape": 2 sections are ellipses, 2.5 fuller, 4–6 nearly \
boxes, or {"top": 2.5, "bottom": 5}, or points along it. "waist": 0–1, how far up the widest line is; "flat": \
"bottom" makes it stand, {"bottom": 2} with that edge rounded (its rounded ends then come down to that floor). "start" and "end": "flat", "round", "point", \
{"round": 12} (the length that closes it) or {"edge": 2}, all inside its length. "wall": 2 makes it hollow, with \
"open": ["end"] or ["bottom"]. Take 4–8 points for each curve from how the thing looks from the side and from \
above.
- loft: a solid through "sections", each {"profile", "plane", "offset"} or {"profile", "at": [x, y, z], \
"normal"}, with "angle" and "scale"; the first or last may be {"point": [x, y, z]}. "smooth": false for \
straight sides, "square_ends": true to leave the end planes at right angles; "start", "end", "wall", "open" as \
above. For ducts, blades, adapters, and for a body whose sections have lines of their own, such as a car's \
fenders: spline profiles with the same number of points.
A CAR and the like: a freeform hull, a freeform cabin sunk at least two walls into it, then the cuts (wheel \
arches), then one shell, then windows and lamps:
[{"op": "freeform", "axis": "x", "top": [[0, 30], [40, 42], [90, 44], [150, 38], [190, 26]], "bottom": 8, "width": \
[[0, 66], [60, 78], [130, 76], [190, 62]], "flat": {"bottom": 2}, "shape": 3, "waist": 0.4, "start": {"round": 10}, \
"end": {"round": 14}},
 {"op": "freeform", "axis": "x", "top": [[38, 44], [65, 62], [110, 62], [150, 40]], "bottom": 34, "width": [[38, 58], \
[90, 62], [150, 54]], "flat": "bottom", "shape": 2.8, "start": {"round": 8}, "end": {"round": 8}},
 {"op": "cylinder", "mode": "cut", "diameter": 36, "height": 24, "base": [40, -45, 12], "axis": "+y", "mirror": "XZ", \
"pattern": {"type": "linear", "direction": "+x", "spacing": 110, "count": 2}},
 {"op": "shell", "thickness": 2.4, "open": ["-z"]},
 {"op": "emboss", "from": ["-y", "+y"], "depth": 0.8, "profile": {"type": "polygon", "corner_radius": 3, "points": \
[[56, 46], [66, 57], [112, 57], [128, 46]]}}]
- sweep: a "profile" (drawn round [0, 0]) carried along a "path" of [x, y, z] points, corners turned at radius \
"bend", or "smooth": true for a curve through them; {"to", "through"} is an arc; ending where it starts closes \
it. "wall" makes a pipe ("open": ["start", "end"]); "scale" and "twist": [[0, 1], [1, 0.5]] along it; "up" fixes which way the profile's \
second axis points.
- twisted_extrude: an extrude with "taper" (degrees), "twist" (degrees), "scale" (as in sweep) or "crown" \
(a domed top, this high); "wall", "open".
- surface: the block below a curved surface, to "intersect" a part with and so crown its top, or above it \
("side": "above") to "cut" a dish: "size", "center", and "heights": rows of heights on an even grid, or \
"along" and "across": [position, height] curves.
- text: raised letters, or with "mode": "cut" sunk ones, on a flat face: "text", "size" (letter height), "depth", \
"at" (their middle, on the surface), "direction" (out of it), "up".
These work on the part as it is, following its curves:
- emboss: "from": "-y" (the side it is seen from, or a list of sides), a "profile" in that view's own \
coordinates ([x, z] from a y side) or "text" with "size" and "at", and "depth" to sink it or "height" to raise \
it; "line": 0.5 does only its outline. For windows, lights, buttons, badges, grips, door gaps.
- groove: a line all round where a plane crosses the part: "plane", "offset", "width", "depth", "within": \
{"min", "max"}. For split lines.

NAMED SHAPES, for what is used more than once, such as the outside of a product: "shapes": {"outer": a step or a \
list of steps} beside "steps", and then:
- shape: "name", as it is, or "inset": 2 (smaller by that all round) or "outset": 0.3. The shell of a product: \
{"op": "shape", "name": "outer"}, {"op": "shape", "name": "outer", "inset": 2, "open": ["bottom"], "mode": "cut"}; \
"intersect" keeps what lies inside it.
- panel: a piece of its skin, such as a button or a hatch: "of": "outer", "from": "+z", "profile" as for emboss, \
"thickness", "gap" (the room all round, so that it fits the opening an emboss of the same profile cut).

MIRROR: "mirror": "XZ" (or {"plane": "XZ", "offset": 20}) on a solid step, a hole, a groove or an emboss without \
letters makes its mirrored copy too.

PATTERN (on a solid step or a hole; the first copy is the original): {"type": "linear", \
"direction": "+x", "count": n, "spacing": s, optional "direction2", "count2", "spacing2"} · \
{"type": "polar", "count": n, "axis": "+z", "center": [x, y, z], "angle": 360}.

FINISHING:
- fillet ("radius") and chamfer ("distance") take "edges": "all", a selector whose keys must all \
match, or a list of selectors (any may match). Keys: "on_face": "+z" (edges of the outermost flat \
face facing +Z — the top), "parallel_to": "z" (straight edges along Z, e.g. vertical corners), \
"type": "line" | "circle", "radius": r (circular edges of that radius), "within": {"min": [x, y, z], \
"max": [x, y, z]}, "near": [[x, y, z], …] (the one edge closest to each point).
- shell: hollow the part with walls "thickness" thick, leaving the "open" faces open: ["+z"] for an \
open top, or {"near": [x, y, z]}. Shell before adding small fillets. It also hollows a body joined from freeform and \
loft solids.
- mirror: mirror the whole part across "plane" at "offset" ("YZ" mirrors X → -X) and join the copy.

Any step may carry an "id" (errors name it) and a "note".

GOOD PRACTICE: work out the layout and every coordinate before writing steps; start holes exactly \
on the surface they enter; fillets and chamfers go after the solids, and before small holes whose rims \
they should leave alone; tapped holes and threads last. Break outside edges a little, and leave inside \
corners a radius a tool can cut. Wall thickness: 2–3 mm for printed or moulded plastic, the same all round."""

BUILD_TOOL = {
    "type": "function",
    "function": {
        "name": "build_part",
        "description": _RECIPE_GUIDE,
        "parameters": {
            "type": "object",
            "properties": {
                "name":  {"type": "string", "description": "Short name for the part, e.g. 'Motor mount plate'"},
                "units": {"type": "string", "enum": ["mm", "in"], "description": "Default mm"},
                "params": {"type": "object", "description": "Named sizes for formulas (optional)"},
                "shapes": {"type": "object", "description": "Named shapes: name → a step, or a list of steps (optional)"},
                "steps": {
                    "type": "array",
                    "description": "The steps, in order",
                    "items": {
                        "type": "object",
                        "properties": {
                            "op": {"type": "string", "enum": step_names()},
                        },
                        "required": ["op"],
                    },
                },
                **_UPDATE,
                "cut": _CUT,
                "look": _LOOK,
            },
        },
    },
}
BUILD_TOOL_NAME = BUILD_TOOL["function"]["name"]

_ASSEMBLY_GUIDE = """\
Build, or rebuild, an assembly: several parts put together, each with a name and a colour of its \
own. Returns a picture of it from five sides and cut open, the analysis, the parts list and warnings (parts that run \
into each other, that nothing holds, or that were never placed) — or what failed and why.

TO CHANGE the current assembly, send "update": true with only what is different: a part in "parts" \
replaces the one of that name, or with "update": true in it changes only those of its steps that have \
the same "id" ({"parts": {"lid": {"update": true, "steps": [{"id": "holes", …}]}}}; "before" and "remove" work \
there as in build_part), an entry in "place" replaces the entries with the same "id" (or, \
without one, of the same "part"), "params" and "shapes" are merged, and "remove" takes names out. Everything \
else stays. Send the whole recipe only the first time.

"parts" — each DIFFERENT part once, by a short name (letters, digits, _). A part is one of:
- "steps": a part recipe exactly as for build_part, in the part's own coordinates. Make it where it \
is easy to make, e.g. standing on Z = 0 and centred; "place" puts it where it belongs.
- "standard": a catalogue part at its real size, so never model these yourself. With "size" ("M6", \
"1/4-20") and "length": "socket_head_screw", "button_head_screw", "hex_bolt" (length without the head), \
"pan_head_screw" (M2 up), "countersunk_screw" (length with it), "set_screw", "threaded_rod"; "dowel_pin" (size \
in mm); "key" ("size": the shaft's diameter, or "5x5"). With "size": "hex_nut", "lock_nut", "washer", "spring_washer", \
"heat_set_insert" (M3: a 4 mm hole, 5.7 long; M4: 5.6, 8.1 long; M5: 6.4, 9.5 long; its hole about 1 deeper), \
"ball_bearing" ("608", "6201"), "circlip" (by shaft diameter, 3–50), "stepper_motor" ("NEMA17"; its shaft is up \
and its face on Z = 0). "threads": true models a screw's or nut's thread; leave it out unless it is to be \
printed or looked at closely.
- "place": a sub-assembly, with its own list of placements of parts from the same "parts".
With it, optional "name" (as the parts list should say it), "color" ("#8aa0b4"; left out, each part \
gets one that stands apart), "material", and "points": places where others join it, \
{"seat": {"at": [x, y, z], "axis": "+z"}}, whose axis points OUT of the part.

"params" — named sizes that formulas in every part and placement can use: {"bore": 22}, then "=bore/2". \
Use them for every size two parts share, so that they always fit. "shapes" — named shapes, likewise, as in \
build_part: the body that the shell, the lid and the buttons are all cut from.

"place" — where each copy goes. {"part": "base"} puts a part down as it was made. Every other part is \
best put TO a point of one that is already there, which needs no arithmetic:
- "to": "base.bolts" — every part has the points top, bottom, left (-X), right (+X), front (-Y), back \
(+Y) (the middles of the sides of its box, which are NOT the centre of a hole or a hub: give that a \
point of its own), center and origin; its own "points"; and each hole, keyway or circlip_groove step that has an \
"id", by that id. Give such ids to every hole that takes something. A point that stands for several \
places (a hole step with four positions) gets ONE COPY AT EACH: {"part": "screw", "to": "lid.holes"}.
- How they meet: face to face. The part's origin and +Z go to the point, pointing outwards, so a screw \
stands head up in its hole, a lid the right way up on its box. "from" meets it with another point of \
the part instead ("from": "bottom"). A part whose end fits a hole goes in until its head or shoulder \
stops it, or to the bottom.
- A hole's point is where it is entered (a counterbore's floor, if it has one); "base.bolts.far" is \
the other end of a through hole, where the nut goes; ".bottom" and ".middle" also work, and \
"base.bolts.2" is the second one. "from" takes them too: "from": "holes.far" puts a counterbored plate on \
by the side its screws come out. A point of a part in a sub-assembly is "hinge.leaf.holes".
- "from" and "to" that name the same number of holes line up ONE part by all of them: \
{"part": "lid", "to": "box.posts", "from": "screws"}.
- then "offset": a number along the point's axis, or [x, y, z]; "spin": degrees about it; "flip": true \
turns the part end for end. "spin": "fit" turns it about its own axis until its thread engages the one it sits \
in or on, or its teeth mesh with the gear or rack beside it: put it on the part that is free to turn, placed \
AFTER its mate. The part is turned the shortest way: put to a point facing +X, its own +X \
ends up facing -Z, and "spin" turns it on from there.
- Or by coordinates: "at" [x, y, z] (or a list of them), with "axis": where the part's +Z points, and \
"spin" or "x_axis"; or "rotate" [rx, ry, rz].
- "pattern" as in build_part, "mirror": "YZ" for a mirrored copy as well, "repeat".
- "id" names a placement, to put others to it ("left_leg.top") or to change it later.

EXAMPLE — a cover screwed to a base:
{"name": "Cover plate", "params": {"w": 80, "d": 50, "x": 30},
 "parts": {
  "base": {"material": "aluminium", "steps": [{"op": "box", "size": ["=w", "=d", 12]},
    {"op": "hole", "id": "taps", "thread": "M6", "depth": 11, "at": [["=-x", 0, 12], ["=x", 0, 12]]}]},
  "cover": {"steps": [{"op": "box", "size": ["=w", "=d", 4]},
    {"op": "hole", "id": "holes", "for": "M6", "at": [["=-x", 0, 4], ["=x", 0, 4]]}]},
  "screw": {"standard": "socket_head_screw", "size": "M6", "length": 12}},
 "place": [{"part": "base"}, {"part": "cover", "to": "base.top"}, {"part": "screw", "to": "cover.holes"}]}
More placements: a washer, bolt and nut through a plate: [{"part": "washer", "to": "plate.holes"}, \
{"part": "bolt", "to": "washer.top"}, {"part": "nut", "to": "plate.holes.far"}]. A shaft through a \
bearing in its seat: [{"part": "bearing", "to": "block.seat"}, {"part": "shaft", "to": \
"bearing.center", "from": "center"}].

EXAMPLE — a moulded case: both halves cut from one outside, a lip that locates them, screws from below into inserts:
{"name": "Handheld case", "params": {"wall": 2}, "shapes": {
  "outer": {"op": "freeform", "axis": "x", "top": [[0, 9], [40, 11], [85, 9]], "bottom": -8, "width": [[0, 34], \
[40, 40], [85, 34]], "shape": 3, "start": {"round": 14}, "end": {"round": 14}},
  "skin": [{"op": "shape", "name": "outer"}, {"op": "shape", "name": "outer", "inset": "=wall", "mode": "cut"},
    {"op": "cylinder", "diameter": 9, "height": 40, "base": [13, 0, -20], "pattern": {"type": "linear", "direction": \
"+x", "count": 2, "spacing": 59}},
    {"op": "shape", "name": "outer", "mode": "intersect"}],
  "lip": [{"op": "shape", "name": "outer", "inset": "=wall/2"}, {"op": "shape", "name": "outer", "inset": "=wall", \
"mode": "cut"},
    {"op": "box", "mode": "intersect", "size": [200, 100, 1.5], "center": [0, 0, 0.75]}]},
 "parts": {
  "base": {"steps": [{"op": "shape", "name": "skin"}, {"op": "box", "mode": "intersect", "size": [200, 100, 50], \
"center": [0, 0, -25]}, {"op": "shape", "name": "lip"},
    {"op": "hole", "id": "screws", "for": "M3", "head": "counterbored", "at": [[13, 0, -8], [72, 0, -8]], "direction": "+z"}]},
  "lid": {"steps": [{"op": "shape", "name": "skin"}, {"op": "box", "mode": "intersect", "size": [200, 100, 50], \
"center": [0, 0, 25]}, {"op": "shape", "name": "lip", "outset": 0.15, "mode": "cut"},
    {"op": "hole", "id": "inserts", "diameter": 4, "depth": 6.5, "at": [[13, 0, 0], [72, 0, 0]], "direction": "+z"}]},
  "insert": {"standard": "heat_set_insert", "size": "M3"},
  "screw": {"standard": "socket_head_screw", "size": "M3", "length": 10}},
 "place": [{"part": "base"}, {"part": "lid"}, {"part": "insert", "to": "lid.inserts"}, {"part": "screw", "to": "base.screws"}]}

MOVING PARTS are shown in one position: make it a param ({"open": 30}), build once at each end of the \
travel to see that nothing collides, then leave it where it shows best. What a handle or a lid sweeps \
on the way isn't checked, so work that out.

GOOD PRACTICE: leave real clearance where parts slide or turn (0.1–0.3 mm on a diameter machined, \
0.3–0.5 mm printed) and none where they are pressed; screws long enough to grip 1–1.5 diameters and not \
bottom out; a screw needs a hole "for" it in what it holds, and a "thread" or a nut beyond; model a \
gasket as thick as it is when squeezed. Meshing gears stand half the sum of their pitch diameters apart, the \
later one with "spin": "fit". Overlap warnings are real: fix them."""

ASSEMBLE_TOOL = {
    "type": "function",
    "function": {
        "name": "build_assembly",
        "description": _ASSEMBLY_GUIDE,
        "parameters": {
            "type": "object",
            "properties": {
                "update": {"type": "boolean", "description": "true to change the current assembly: send only what is different"},
                "remove": {"type": "array", "items": {"type": "string"},
                           "description": "With update: parts (and where they are placed) or placement ids to take out"},
                "name":   {"type": "string", "description": "Short name for the assembly, e.g. 'Pillow block'"},
                "units":  {"type": "string", "enum": ["mm", "in"], "description": "Default mm"},
                "params": {"type": "object", "description": "Named sizes every part and placement can use in formulas"},
                "shapes": {"type": "object", "description": "Named shapes every part can use: name → a step, or a list of steps"},
                "parts":  {"type": "object", "description": "Each distinct part, by name",
                           "additionalProperties": {"type": "object"}},
                "place":  {"type": "array", "description": "Where each copy goes", "items": {"type": "object"}},
                "cut":    _CUT,
                "look":   _LOOK,
            },
        },
    },
}
ASSEMBLE_TOOL_NAME = ASSEMBLE_TOOL["function"]["name"]

_DRAWING_GUIDE = """\
Draw, or redraw, the 2D drawing from a recipe: an ordered list of steps. To change a long one, send \
"update": true with only what is different: a step replaces the one with its "id", a new one goes at \
the end (or before the step whose id is its "before"), "remove" takes steps out by id. Returns a picture of the drawing, an analysis of what \
was drawn (extents, layers, every dimension's measured value, the texts, circles), where each step \
drew, and warnings — or the step that failed and why.

CONVENTIONS: "units": "mm" (default), "cm", "m", "in" or "ft". Every coordinate and size is in \
those units at FULL SIZE — never pre-scale; the sheet's scale takes care of printing. Points are \
[x, y], X to the right, Y up. Angles are degrees, counter-clockwise from +X.

NAMED SIZES: "params": {"w": 120, "h": "=w/2"}; then any number in a step can be a formula, \
"size": ["=w", "=h"], and a text can print one: "PLATE {w} x {h}". "repeat": {"i": 4} on a step makes \
it once for i = 0, 1, 2, 3 ([1, 4]: for 1 to 4; "=n": a count that is a formula): \
{"op": "circle", "center": ["=20*i", 0], "diameter": 8, "repeat": {"i": 4}}.

LOOKS ARE AUTOMATIC. Each layer gets the pen, line type and colour a drafter would use, text and \
arrows are sized for the sheet, and dimensions, callouts, notes and titles find their own places. \
So leave out "height", "offset", "color", "lineweight" and "linetype" unless the user asks for \
something special. Steps land on the right layer by themselves; give "layer" where the meaning \
differs: OUTLINE (visible edges, the default), HIDDEN, CENTER, THIN, WALLS, DOORS, WINDOWS, \
FURNITURE, FIXTURES, STAIRS, PROPERTY (plot boundaries), BUILDING, ROAD, PAVING, SETBACK, \
LANDSCAPE, TEXT, DIMENSIONS, and for elevations and details SIDING, TILES, INSULATION, FRAMING, \
FOUNDATION, GROUND — or a name of your own.

SHAPES:
- line: "from", "to".
- polyline: "points" [[x, y], …], where a point may instead be {"to": [x, y], "through": [x, y]} — \
an arc from the previous point; "closed": true; "corner_radius": r rounds the corners between \
straight segments.
- rect: "size" [w, h], placed by "corner" (lower-left) or "center"; "corner_radius"; "angle".
- circle: "center", "diameter" (or "radius"); "center_mark": true adds centre lines; "callout": \
true labels it with its diameter and how many copies its pattern makes ("4x Ø6.6"), or your own \
text, "<>" being the diameter: "4x Ø<> THRU\\nM6 CLEARANCE"; "countersink": true (or {"diameter", "angle"}) \
and "counterbore": true (or {"diameter", "depth"}) draw the second circle and add it to the callout.
- arc: "center", "radius", "start_angle", "end_angle" (counter-clockwise) — or "from", "through", "to".
- ellipse: "center", "size" [w, h], "angle".
- slot: "center", "length" (end to end), "width", "angle"; "center_mark": true adds its centre lines.
- polygon (regular): "center", "sides", "across_flats" (or "diameter" across corners), "angle".
- bolt_circle: holes on a circle, with its centre line, hole marks and callout: "center", \
"diameter" (of the circle), "count", "hole" (diameter), "start_angle" (90 = first hole at the \
top), "callout" (your own text, or false for none).
- center_mark: "center", "size" (the diameter it marks).
- hardware: a bought part at its true size, never drawn by hand from lines and circles: "standard": \
"socket_head_screw" | "button_head_screw" | "countersunk_screw" | "set_screw" | "hex_bolt" | \
"threaded_rod" | "hex_nut" | "lock_nut" | "washer" | "spring_washer" | "heat_set_insert" | "dowel_pin" | \
"circlip" | "ball_bearing"; "size": "M6" or "608"; "length" of a screw or pin; "at"; "view": "side" \
(default) | "end" | "section"; "angle": the way it points seen from the side, -90 (down, the default), 0 \
right. "at" is under the head of a screw (the top of a pin, a set screw or a countersunk screw), the \
middle of a bearing, and the surface a nut, a washer or a circlip lies on. Those lie on the side where \
the head of a screw with the same "angle" is: -90 on top of the surface, 90 under it, 0 to its left, \
180 to its right.
- thread: a tapped hole, or with "external": true a thread on a shaft: "size": "M8", "at", "view": \
"end" (default) | "side" | "section" (these two need "depth"), "angle", "drill_depth", "through": \
true, "callout": true seen from the end ("4x M8 DEPTH 12").
- break_line: the zigzag where something long is cut off: "from", "to".
Closed shapes (rect, circle, ellipse, slot, polygon, a closed polyline) take "hatch": a pattern \
("ANSI31" for cut faces in a section, "ANSI37" crosshatch, "AR-CONC" concrete, "AR-SAND", "EARTH", \
"BRICK", "STEEL", …), "solid", or {"pattern", "angle", "color"}; its spacing is right for the scale \
and the units by itself. They also take "holes": [shapes, each with its own "op"] — \
drawn, and left out of the hatch — and "outline": false to draw only the hatch.

BUILDINGS:
- wall: "points" along a run of wall, "thickness", "closed": true for a ring, "justify": "center" \
| "left" | "right" (the side of the points the wall lies on, walking along them: for a ring drawn \
counter-clockwise on the rooms' inside faces use "right", on the outside faces "left"). Walls are \
filled grey, and walls that meet join cleanly. Never split a wall or draw a door by hand — cut \
"openings": [{"type": "door" | "double_door" | "sliding_door" | "garage_door" | "window" | \
"opening", "at": [x, y] on the wall, the MIDDLE of the opening, "width", "hinge": "start" | "end" \
(the jamb nearer the start or the end of that stretch, walking along the points), "swing": "left" | "right" (the side it opens to, \
walking along the points), "label": "D1"}].
- symbol: "name", "at", "angle", optional "size" [width, depth]. Its real size is built in. "at" \
is the middle of its BACK edge, which at angle 0 is the top: it stands against a wall above it, \
facing down. Angle 90: against a wall on its left, facing right; 180: against a wall below, facing \
up; -90 (270): against a wall on its right, facing left. Names (default width x depth, mm): \
@SYMBOLS@. A tree's or shrub's "at" is its trunk.
- stairs: "corner" (or "center"), "size", "direction": "up" | "down" | "left" | "right" (the way \
you climb), "steps".

ANNOTATION:
- dimension: with "from" and "to", and "side": "top" | "bottom" | "left" | "right" — it takes a \
row of its own on that side of the view, the shortest nearest. (Give "offset" instead only to put \
one somewhere special, such as inside a room: the distance from the points to the dimension line, \
+ up or right, - down or left.) "type": "chain" with "points" [[x, y], …] measures from each to \
the next in one row — use it for rooms and hole spacings. For a wall's openings use "type": "chain", \
"along": the wall's id, and "side": its points are found for you, from corner to corner. Others: "aligned" (along a \
slope, with "offset"); "radius" or "diameter" ("center" and "radius" or "diameter"; the label \
finds its place); "angular" ("center", "from", "to" — a point on each arm, counter-clockwise). \
"text" replaces the number, "<>" in it being the measured value: "<> TYP", "Ø<> H7". The R or Ø of \
a radius or diameter is already part of "<>". "tolerance": "H7" | 0.1 (±0.1) | [0.1, 0] (upper and \
lower, stacked); "prefix": "Ø"; "suffix": "TYP"; "quantity": 4 ("4x"). It stands beside the titled view its \
points are in; "around": an id or a list of ids puts it close beside only those shapes.
- text: "text" ("\\n" starts a new line), "at", "align": "left" | "center" | "right" | \
"middle_center" | "top_left" | … , "angle", "style": "label" (a room or area: its name larger than \
the lines after it, e.g. "BEDROOM\\n4.0 x 3.0 m" — with "align": "middle_center"), "title" or \
"note".
- leader: "at" (what the arrow points to) and "text"; it finds its own place, or on the "side" you \
name ("left" | "right" | "top" | "bottom"). A text that is an item number in the first column of a \
parts-list table becomes a ringed balloon, in a "view" step too.
- surface_finish: "at" a point on the surface, "value": 1.6 (Ra) or "Rz 10", "machining": \
"required" (default) | "any" | "none". For all of the part: "surface_finish": 3.2 on the sheet step.
- datum: "label": "A", and "at" a point on the edge for that surface, or "dimension": the "id" of a \
dimension for the axis or the middle of what it measures.
- geometric_tolerance: "at" or "dimension" as for a datum, "property": "position" | "perpendicularity" | "parallelism" | "flatness" | \
"straightness" | "circularity" | "cylindricity" | "line_profile" | "surface_profile" | "angularity" | \
"concentricity" | "symmetry" | "runout" | "total_runout", "value": 0.1, "diameter": true for Ø, \
"modifier": "M" | "L", "datums": ["A", "B"]. A surface_finish takes a "dimension" too. All of these stand \
outside the part by themselves; "side": "left" | "right" | "top" | "bottom" says where.
- weld: "at" the joint, "type": "fillet" (default) | "v" | "bevel" | "square" | "plug", "size", \
"length", "pitch", "side": "arrow" (default) | "other" | "both", or with where the symbol stands ["both", \
"left"], "around": true, "site": true, "tail". Drawn to ISO 2553 in metric units and to AWS in inches.
- centre_hole: the sign for one on the end of a shaft, instead of drawing it: "at" the middle of the end \
face, "size": "A2.5/5.3" (ISO 6411), "count": 2 if the other end has the same, "keep": "required" (default) \
| "allowed" | "none".
- section_line: the cutting line of a section: "from", "to" (reaching a little past the shape), \
"label": "A", "looking": "left" | "right" | "up" | "down"; with "sheet": "A-301", the marks of a \
building section that is drawn on that sheet.
- elevation_mark: "looking": "up" | "down" | "left" | "right", "label": "1", "sheet": "A-201" — where \
an elevation on that sheet is seen from ("up" stands below the plan).
- detail_mark: a ring around something drawn larger elsewhere: "center", "diameter" (or "size" \
[w, h] for a box), "label": "1", "sheet": "A-501". A "view" with "detail_of" makes its own.
- level_mark: a height on an elevation or section: "at" (a point on the building at that level), \
"side": "right" | "left", "text": "FIRST FLOOR", "value" (the height; left out: the point's y).
- grid_line: a structural grid line: "from", "to", "label": "A" or "1", "bubble": "to" | "from" | \
"both". From wall to wall is enough.
- view_title: "text" ("SECTION A-A"), "under": the id of a shape in that view, or a point in it, \
optional "number" for the bubble that detail, elevation and section marks refer to. \
Give every view one when a sheet has more than one: views with a title are moved apart as \
far as their dimensions and titles need, staying exactly under, over and beside each other.

DETAILS, cut out for you: {"op": "view", "title": "DETAIL X", "scale": "5:1", "detail_of": {"center": \
[x, y], "diameter": 12}} shows what the main view has inside that circle, hatching included, and rings it \
there with its letter. Never work out or redraw those lines yourself. For a detail of another view add \
"view": its "id" or title. "steps" (optional) are the dimensions and leaders on the detail, in the \
coordinates of the view it is cut out of.

SEVERAL VIEWS ON ONE SHEET, each at its own scale (sections, other things): \
{"op": "view", "id": "a", "title": "DETAIL A", "number": "1", "scale": "5:1", "steps": […]}. Its steps \
have coordinates of their own, at full size, and dimensions say the real size. Views fill the sheet from \
the top left in the order of the steps. Leave "scale" out and the views without one share the largest \
standard scale at which all fit. "align_with": the "id" or title of another view (or of a titled one in the \
main view) lines it up with that: a view titled TOP VIEW, BOTTOM VIEW, LEFT VIEW or RIGHT VIEW on the side \
where the projection has it, others where they match, or on the "side" you name ("left" | "right" | "top" | \
"bottom"). Use it for every projected view and section. To choose the place yourself, "at": [x, y] puts the \
middle of its shapes there, whatever dimensions it has, in paper millimetres from the lower left corner. What stands outside any view is the main view, at the \
sheet's scale. Needs a sheet; "sheet", "notes", "table", "north_arrow" and "scale_bar" stay outside. To \
change a view, send it whole, with its "id".

COPIES (shapes, symbols and text): "pattern": {"type": "linear", "direction": [dx, dy], "count": \
n, "spacing": s, optional "direction2", "count2", "spacing2"} or {"type": "polar", "count": n, \
"center": [x, y], "angle": 360} — the first copy is the original; "mirror": {"x": value} adds a \
copy mirrored across the vertical line x = value ({"y": value}: the horizontal line).

ON THE SHEET (each finds its own place on it; "at": [x, y] puts the upper left corner of notes, a table, a \
north arrow or a scale bar at a place of your own, in paper millimetres from the lower left corner):
- sheet (once): "size": "A4" | "A3" | "A2" | "A1" | "A0" | "letter" | "tabloid" | "ANSI B" … | \
"ARCH D" …, "orientation": "landscape" | "portrait", "scale": leave it out for the largest \
standard scale that fits; "title", "number", "revision", "drawn_by", "checked_by", "date", \
"company", "project", "material", "finish", "tolerances", "surface_finish" — a frame and title block. \
Give only what you know: what is left out gets no box, and the date is today's. "projection": "first" | \
"third" | "none" is the symbol in the title block; left out, it follows where the views titled FRONT \
VIEW, TOP VIEW … stand, or else first angle for metric and third for inches. First angle: the top view \
stands below the front view, the view from the left on its right. Third angle: each stands on the side \
it is seen from.
- notes: "items" ["…", "…"], numbered for you; "title".
- table: "columns" ["NO.", "SIZE"], "rows" [["D1", "900"], …], "title" — schedules, hole tables, \
parts lists.
- north_arrow: "angle" (turned from straight up, counter-clockwise). scale_bar.

Any step may carry an "id" (errors and warnings name it) and a "note".

WHAT MAKES A GOOD DRAWING:
- Work out every coordinate before writing steps, with the origin at a sensible corner or centre.
- Put it on a sheet (A4 for a small part, A3 for most things, ARCH or ANSI sizes for feet and \
inches) with a title, unless the user wants bare geometry, e.g. to cut on a laser, plasma or CNC \
machine: then draw only the cut lines.
- A part: the views needed to make it, lined up with each other, with plenty of space between them \
(a third of a view's width or more, as dimensions go there); centre marks on holes; every size \
needed to make it given once — overall sizes, hole sizes as callouts, hole positions, radii, \
depths; a section for anything that can't be seen from outside; material, finish and tolerances in \
the title block, the rest as notes.
- A floor plan: walls with real openings, furniture and fixtures in every room with room to walk \
and for doors to open, worktops as rects on a FIXTURES layer behind the sink and hob, a "label" in \
the middle of each room clear of the furniture, a chain "along" each outside wall that has openings \
and one overall dimension on two sides, a north arrow and a scale bar.
- A site plan: PROPERTY boundary, buildings with a light hatch or none, setbacks to the boundary, \
road, drive, trees, areas in the labels, a north arrow and a scale bar.
- Capitals for notes and labels on the drawing."""
_DRAWING_GUIDE = _DRAWING_GUIDE.replace("@SYMBOLS@", ", ".join(
    f"{name} {w}x{d}" for name, (w, d, _, _) in SYMBOLS.items()))

DRAW_TOOL = {
    "type": "function",
    "function": {
        "name": "make_drawing",
        "description": _DRAWING_GUIDE,
        "parameters": {
            "type": "object",
            "properties": {
                "name":  {"type": "string", "description": "Short name for the drawing, e.g. 'Kitchen plan'"},
                "units": {"type": "string", "enum": ["mm", "cm", "m", "in", "ft"], "description": "Default mm"},
                "params": {"type": "object", "description": "Named sizes for formulas, e.g. {\"w\": 120}"},
                "layers": {
                    "type": "array",
                    "description": "Layers to set up before drawing (optional)",
                    "items": {"type": "object", "properties": {"name": {"type": "string"}},
                              "required": ["name"]},
                },
                "steps": {
                    "type": "array",
                    "description": "The steps, in order",
                    "items": {
                        "type": "object",
                        "properties": {
                            "op": {"type": "string", "enum": [
                                "line", "polyline", "rect", "circle", "arc", "ellipse", "slot",
                                "polygon", "bolt_circle", "center_mark", "wall", "symbol", "stairs",
                                "dimension", "text", "leader", "section_line", "elevation_mark",
                                "detail_mark", "level_mark", "grid_line", "view_title",
                                "view", "hardware", "thread", "break_line", "surface_finish",
                                "datum", "geometric_tolerance", "weld", "centre_hole",
                                "sheet", "notes", "table", "north_arrow", "scale_bar"]},
                        },
                        "required": ["op"],
                    },
                },
                **_UPDATE,
            },
        },
    },
}
DRAW_TOOL_NAME = DRAW_TOOL["function"]["name"]

_SET_GUIDE = """\
Draw, or redraw, a set of drawings: many numbered sheets in one go, with the same title block, saved \
as one PDF. Returns each sheet's size and scale, warnings, and pictures of the sheets that changed, 8 at \
most. To see others, or a sheet again, call it with only {"show": ["A-601", "S-101"]}. Look at every \
sheet before you say the set is done.

TO CHANGE the current set, send "update": true with only what is different: a sheet replaces the one \
with its "number" (the answer says which number each got), or with "update": true in it changes only the \
fields it has and those of its steps that have the same "id" ({"number": "3", "update": true, "steps": \
[{"id": "outline", …}]}); "project" is merged, "building" is merged \
key by key with its levels matched by "name", so to change a level send its name and the keys that \
change, each whole ({"levels": [{"name": "Ground", "openings": [all of them]}]}), and "remove" takes \
sheets out by number. Send the whole recipe only the first time.

RECIPE: "name"; "units": "mm" (default), "cm", "m", "in" or "ft", full size; "size": paper for all \
sheets ("A3"; ARCH D for a building in feet); "project": {"project", "address", "company", \
"drawn_by", "checked_by", "date", "revision", "material", "finish", "tolerances", "surface_finish", \
"projection"}, only what you know; "params": named sizes for formulas on any sheet; "building"; "sheets".

A SHEET is one of, or both (the steps are drawn on top of the view):
- "steps": make_drawing steps, without a "sheet" step, plus a "title" — details, parts, anything. Put \
several details on one sheet, each a "view" step with its own "number", which a detail_mark's "label" \
refers to.
- "view": a drawing of the "building", worked out for you with walls, openings, room names and sizes, \
dimensions, levels, marks and notes. Never draw by hand what a view gives.
Optional on any: "number" (A-101, A-201… or 1, 2, 3 are given out), "title", "size", "scale" (leave it \
out: it is chosen to fill the paper), "notes", added to those the view writes itself, "params". Steps on a plan \
are placed in the building's own coordinates; on a section or elevation they are [distance along, \
height]. Sheets are put in order by number. Refer to another \
sheet with the "sheet" of a detail_mark, section_line or elevation_mark, or in text ("SEE A-501").

VIEWS: "cover" (title, drawing index, a picture of the front; "notes": general notes) · "site_plan" · \
"floor_plan" ("level") · "roof_plan" · "elevations" (all four, or "sides") · "elevation" ("side": \
"front" | "back" | "left" | "right") · "section" (optional {"axis": "x", "at": 6500}: cut through \
x = 6500 from front to back; "axis": "y" cuts from side to side; left out, it cuts where it shows most, \
through a stair) · "schedules" (doors, windows, rooms) · "foundation_plan" · "electrical_plan" ("level").
A full set for a house is: cover, site_plan if the plot is known, a floor_plan and an \
electrical_plan for each level, roof_plan, elevations, one or two sections, schedules, \
foundation_plan, and a detail or two with steps.

"building" is described once, so every view agrees. X runs right and Y up the plan (so "front" and \
"down" are -Y); lengths are numbers in "units", or text such as "12'-6\\"". Only "levels" with "walls" \
are needed; leave out what you have no reason to set, since the defaults are standard sizes.
- "levels", lowest first: "name", "height" (floor to ceiling), "walls", "openings", "rooms", \
"furniture", "stairs"; "same_as": "Ground" copies another level, less what you give here. "ceiling": \
"open" under a sloping roof, or "knee_wall": 1200 instead of the height for rooms in the roof: windows in \
the gables may then rise into the roof.
- wall: {"type": "exterior" | "interior", "points": [[x, y], …]}. One exterior outline through the \
corners of the house, at its OUTSIDE face, closes by itself; interior walls run on their centre \
lines, from wall to wall, each T and crossing joined for you. Also "thickness", "bearing": true, \
{"same_as": "Ground", "type": "exterior"} to repeat a lower level's outside walls.
- opening: {"type": "door" | "double_door" | "sliding_door" | "garage_door" | "window" | "opening", \
"at": [x, y]}, the MIDDLE of the opening, on its wall: an exterior wall's outside line, an interior \
wall's centre line. Also "width", "height", "sill"; "swing" (a room's name or a direction) and \
"hinge" are worked out if left out; "style" (door: panel, glazed, flush; window: casement, fixed, \
hung, sliding), "panes", "note".
- room: {"name", "at": any point inside it}; its area and size are worked out. One open space with \
two names needs an "outline" for each.
- furniture: {"name", "at": the middle of its BACK edge, on the wall it stands against; "angle" only \
for what stands free}. Names: bed_single, bed_double, nightstand, wardrobe, chest, desk, chair, sofa, \
armchair, coffee_table, tv_unit, bookshelf, dining_table_4, dining_table_6, kitchen_sink, hob, fridge, \
washing_machine, toilet, basin, bathtub, shower, car; anything else as {"name", "corner", "size"}. \
Every bathroom needs its fixtures and every kitchen its sink, hob, fridge and worktops.
- stair, on the level it starts from: {"corner": its lower left, "direction": the way you climb, \
"up" | "down" | "left" | "right"}, optional "shape": "straight" | "L" | "U", "turn", "width", "size". \
Steps, length and the hole in the floor above are worked out; a straight flight is about 4 m long, \
so plan room for it on both levels.
- "roof": {"type": "gable" | "hip" | "shed" | "flat", "pitch": degrees or "10:12", "overhang", \
"ridge": "x" | "y", "falls": the low side of a shed, "finish", "trusses": true (a gable over a flat \
ceiling)}. For a house with a lower wing or a garage, a list, each with an "outline": the walls it \
covers, without the overhang; the outlines must not overlap. The walls under it set its height.
- "foundation": {"type": "strip" | "slab" | "crawl" | "basement" | "pier", "depth", "above_ground"}. \
Timber walls want 200 mm (8") above ground. A basement is also the first level. Its sheet labels every \
slab: add no labels of your own.
- "porches", also terraces, decks and balconies: [{"name", "corner", "size", "roof": true | false, \
"pitch", "finish", "height", "steps": the side they go down, "level"}]. Posts, pads, gutter and \
downpipe are added.
- "constructions": "exterior", "interior", "roof", "floor", "ground_floor", or a name of your own that a \
wall's "construction" gives: each a text, or {"finish", "layers": [["Brick", 102], …]}, the outside or \
the top first. With a thickness for every layer, the section draws them. These words in a finish are \
drawn on the elevations: brick, block, stone; board and batten, vertical boards, standing seam, \
corrugated; boards, siding, shiplap, logs, shakes, shingle; render, stucco; for roofs also tiles, slate, \
membrane, green roof, thatch.
- "site": {"boundary": [[x, y], …], "setbacks": one distance or {"front", "rear", "side"}, "road": \
{"name", "side", "width"}, "driveway" and "paths": the corners of one shape or a list of them, "trees": \
[[x, y], …]}. "north": degrees counter-clockwise from up.
- "electrical" on a level: left out, lights, switches, sockets and smoke alarms are placed by rule. To \
change some, a list that starts with "auto": ["auto", {"type": "panel", "at": [x, y]}, {"type": "socket", \
"room": "Kitchen", "count": 8}, {"type": "switch", "from": [x, y], "at": [x, y]}, {"type": "smoke_alarm", \
"at": [x, y], "remove": true}]; without "auto" the list is all there is. Types: light, downlight, \
wall_light, switch, socket, data, tv, cooker, fan, smoke_alarm, heat_alarm, panel, outdoor_light. Give \
points just inside the room.
- "params": named sizes for formulas in the building: {"w": 9000}, then "=w/2".

EXAMPLE:
{"name": "Lakeside cabin", "project": {"project": "Lakeside cabin", "address": "12 Shore Road"},
 "building": {"levels": [{"name": "Ground",
   "walls": [{"type": "exterior", "points": [[0, 0], [9000, 0], [9000, 6500], [0, 6500]]},
             {"points": [[5600, 0], [5600, 6500]]}, {"points": [[5600, 3700], [9000, 3700]]}],
   "openings": [{"type": "door", "at": [1500, 0]}, {"type": "window", "at": [3900, 0], "width": 1800},
                {"type": "sliding_door", "at": [2600, 6500]}, {"type": "door", "at": [5600, 3000]},
                {"type": "door", "at": [5600, 4400]}, {"type": "window", "at": [9000, 1800]},
                {"type": "window", "at": [7400, 6500], "width": 600, "height": 600}],
   "rooms": [{"name": "Living / kitchen", "at": [2800, 3000]}, {"name": "Bedroom", "at": [7300, 1800]},
             {"name": "Bathroom", "at": [7300, 5000]}],
   "furniture": [{"name": "bed_double", "at": [7400, 250]}, {"name": "toilet", "at": [8000, 6200]},
                 {"name": "basin", "at": [7300, 3750]}, {"name": "shower", "at": [8700, 4600]},
                 {"name": "kitchen_sink", "at": [300, 4600]}, {"name": "hob", "at": [300, 3600]},
                 {"name": "fridge", "at": [300, 5600]}, {"name": "sofa", "at": [5550, 1500]}]}],
  "roof": {"type": "gable", "pitch": 35}, "constructions": {"exterior": {"finish": "timber"}}},
 "sheets": [{"view": "cover"}, {"view": "floor_plan"}, {"view": "elevations"}, {"view": "section"},
            {"view": "roof_plan"}, {"view": "schedules"}, {"view": "foundation_plan"}]}

GOOD PRACTICE: lay the rooms out on paper first: list each wall's coordinates, then put every opening \
on one of those lines and clear of corners and other walls. Every room needs a door, every bedroom a \
window big enough to escape through, stairs must arrive where the floor above has a landing, and upper \
walls should stand on lower ones. Typical sizes: bedroom 3 × 3.5 m, bathroom 1.8 × 2.4 m, hall 1–1.2 m \
wide. A hall with a stair in it: give the hall an "outline" that leaves the stair out. Paper: A3 suits a \
small building, A2 or ARCH D a house, so that plans come out at 1:50 (1/4" = 1'-0"). Don't give every sheet \
a scale or a title: the set keeps them consistent. Fix what the warnings \
say about the plan; they are what a plan checker would say."""

SET_TOOL = {
    "type": "function",
    "function": {
        "name": "make_drawing_set",
        "description": _SET_GUIDE,
        "parameters": {
            "type": "object",
            "properties": {
                "update":   {"type": "boolean", "description": "true to change the current set: send only what is different"},
                "remove":   {"type": "array", "items": {"type": "string"},
                             "description": "With update: the numbers of sheets to take out"},
                "show":     {"type": "array", "items": {"type": "string"}, "description": (
                    "Numbers of the sheets to get pictures of. Alone, it looks at them without drawing again")},
                "name":     {"type": "string", "description": "Short name for the set, e.g. 'Lakeside cabin'"},
                "units":    {"type": "string", "enum": ["mm", "cm", "m", "in", "ft"], "description": "Default mm"},
                "size":     {"type": "string", "description": "Paper for every sheet, e.g. 'A3'"},
                "project":  {"type": "object", "description": "What every title block says"},
                "params":   {"type": "object", "description": "Named sizes for formulas, e.g. {\"w\": 120}"},
                "building": {"type": "object", "description": "The building, for sheets with a \"view\" of it"},
                "sheets":   {"type": "array", "description": "The sheets, in order", "items": {"type": "object"}},
            },
        },
    },
}
SET_TOOL_NAME = SET_TOOL["function"]["name"]
DESIGN_TOOL_NAMES = {BUILD_TOOL_NAME, ASSEMBLE_TOOL_NAME}
DRAWING_TOOL_NAMES = {DRAW_TOOL_NAME, SET_TOOL_NAME}


# ── LLM providers ─────────────────────────────────────────────────────────────
# Two hosted providers share the same tool set. Clients pick one with `X-Provider`
# (openai | anthropic); if absent it is inferred from the model name.
SERVER_ANTHROPIC_KEY: Optional[str] = os.environ.get("ANTHROPIC_API_KEY")
DEFAULT_OPENAI_MODEL    = "gpt-5.6-terra"
DEFAULT_ANTHROPIC_MODEL = "claude-opus-5"
MAX_TOOL_ROUNDS = 8
# Designing takes more turns: build, read the analysis, fix, build again, check a detail.
MAX_DESIGN_ROUNDS = 12
# Sent with the results of the last allowed lookup round, so a long investigation still
# ends in an answer instead of an empty reply.
_LAST_ROUND_NOTE = (
    "That was your last lookup. Answer the question now from what you have found, "
    "and say briefly what you could not check."
)
# Goes with the picture of a drawing, which no client shows as part of the conversation.
_PICTURE_NOTE = "What you just made, as it looks now (sent by CADVERT, not typed by the user):"
# A recipe is written as tool arguments, which count against the output budget, and a set of plans
# is a long one. OpenAI's older models refuse more than 16,384.
MAX_DESIGN_TOKENS = {"anthropic": 64000, "openai": 64000}
FALLBACK_TOKENS = 16000
# What a model is told when its recipe ran past that budget and never arrived whole.
_CUT_OFF = ("Your last call was cut off because it was longer than one answer can be, so nothing was made. "
            "Send a shorter recipe first (the main parts, or the building and its first sheets), then add the "
            "rest with further calls; where the tool has \"update\": true, send only what is new.")
TOOL_NAMES = {t["function"]["name"] for t in CADVERT_TOOLS}


def _openai_tools(viewer: bool = False) -> list[dict]:
    """The geometry tools, plus show_in_viewer for a client that can show it."""
    return CADVERT_TOOLS + ([SHOW_TOOL] if viewer else [])


# OpenAI's chat completions refuse a request in which a tool's description is longer than this.
OPENAI_DESCRIPTION_CHARS = 1024


def _for_openai(tools: list[dict]) -> tuple[list[dict], str]:
    """The tools with descriptions as short as OpenAI takes them, and what the long ones said, for the
    system message."""
    short, guides = [], []
    for tool in tools:
        f = tool["function"]
        if len(f["description"]) > OPENAI_DESCRIPTION_CHARS:
            guides.append(f"HOW TO USE {f['name']}\n\n{f['description']}")
            tool = {**tool, "function": {**f, "description": (
                f["description"].split("\n\n")[0] + f" Its full instructions are in the system message, under \"HOW TO USE {f['name']}\".")}}
        short.append(tool)
    return short, "\n\n\n".join(guides)


def _anthropic_tools(viewer: bool = False, tools: list[dict] | None = None) -> list[dict]:
    """The same tools (OpenAI function format) → Anthropic tool format."""
    return [
        {
            "name":         t["function"]["name"],
            "description":  t["function"]["description"],
            "input_schema": t["function"]["parameters"],
        }
        for t in (tools if tools is not None else _openai_tools(viewer))
    ]


def _session_tools(session: dict, viewer: bool = False) -> list[dict]:
    """The tools for this session, in OpenAI format. A design session always has build_part,
    and the geometry tools once there is a part to look at — so the list can grow mid-turn."""
    if session.get("drawing"):
        return [DRAW_TOOL, SET_TOOL]
    if session.get("design"):
        if session.get("graph") is None:
            return [BUILD_TOOL, ASSEMBLE_TOOL]
        return [BUILD_TOOL, ASSEMBLE_TOOL] + _openai_tools(viewer)
    return _openai_tools(viewer)


def _add_pictures(messages: list[dict], pictures: list[bytes]) -> None:
    """Show an OpenAI model what its tools drew. Tool answers can hold only text, so the pictures
    follow in a message of their own."""
    if pictures:
        messages.append({"role": "user", "content": [
            {"type": "text", "text": _PICTURE_NOTE},
            *({"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}
              for png in pictures)]})


def _drop_pictures(messages: list[dict]) -> bool:
    """Take those messages out again. Whether there were any."""
    before = len(messages)
    messages[:] = [m for m in messages if not (
        isinstance(m.get("content"), list) and m["content"] and m["content"][0].get("text") == _PICTURE_NOTE)]
    return len(messages) < before


async def _run_tool(session: dict, name: str, args: dict) -> dict:
    """A tool call from the chat loop. Building a part takes long enough to move off the event
    loop; the lookups are quick and run in place."""
    if name in DESIGN_TOOL_NAMES | DRAWING_TOOL_NAMES:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(_executor, _execute_tool, session, name, args)
    return _execute_tool(session, name, args)


def _resolve_provider(x_provider: Optional[str], x_model: Optional[str]) -> tuple[str, str]:
    """Return (provider, model).

    The requested model is passed through as-is. Model names change often, and an engine
    that quietly answers with a different model than the one asked for is worse than one
    that forwards the request and lets the provider reject an unknown name — the user at
    least learns their model was wrong. Only an empty model falls back to a default.
    """
    p = (x_provider or "").strip().lower()
    model = (x_model or "").strip()
    if p not in ("openai", "anthropic"):
        p = "anthropic" if model.startswith("claude-") else "openai"
    if not model:
        model = DEFAULT_ANTHROPIC_MODEL if p == "anthropic" else DEFAULT_OPENAI_MODEL
    return p, model


def _provider_available(provider: str) -> bool:
    try:
        if provider == "anthropic":
            import anthropic  # noqa: F401
        else:
            import openai  # noqa: F401
        return True
    except ImportError:
        return False


_ANSWER_STYLE = (
    "HOW TO ANSWER:\n"
    "- Open with the direct answer in one or two sentences: the number, the verdict, the "
    "recommendation. Then give only the detail the question needs.\n"
    "- Don't narrate your process (\"Let me…\", \"I'll pull…\", \"Now I'll check…\"). Call tools "
    "without commentary — the app shows tool activity — and write your reply once you have "
    "what you need.\n"
    "- Prefer short bullets to long paragraphs. Keep replies under about 250 words unless the "
    "user asks for more.\n"
    "- Give units with every value. Round for readability (∅6.6 mm) but keep full precision "
    "where it matters, such as fits and tolerances.\n"
    "- Cite face and feature IDs (F12, hole_3) where the reader needs to find something, not "
    "in every sentence.\n"
    "- If something is uncertain or the geometry doesn't show it, say so plainly.\n"
)

# Only for clients that render tables and charts (the Mac/iPad app sends "rich": true);
# the web page's renderer would show these as raw text.
_RICH_FORMATTING = (
    "\nFORMATTING (the app renders this):\n"
    "- Markdown: ### headings for answers with several parts, **bold** for key values, "
    "bullet or numbered lists, `code` for IDs.\n"
    "- Use a table to compare several items (sizes, counts, features) — at most about 8 rows "
    "and 5 columns. Summarise long lists rather than listing everything.\n"
    "- Sizes, dimensions, hole lists and other specs go in a table, sorted by size (smallest "
    "first) — never a chart. Different sizes aren't competing quantities; a bar chart would rank "
    "them as if they were.\n"
    "- Most replies need no chart. Use one only when the picture shows something a table can't: "
    "how a whole splits into parts (e.g. the feature mix), the spread of one measurement across "
    "the part (e.g. wall thickness), or a value changing along something. Never chart data a "
    "table in the same reply already shows.\n"
    "- To add a chart, write a fenced block whose language is `chart`, containing only JSON:\n"
    "```chart\n"
    '{"type": "donut", "title": "Feature mix", '
    '"labels": ["Fillet", "Blind hole", "Through hole", "Pocket"], "values": [976, 110, 59, 30]}\n'
    "```\n"
    '  "type" is "donut" (parts of one whole, up to 6 slices), "column" (counts across bands of '
    'one measurement, e.g. wall thickness 2–4, 4–6, 6–8 mm), "line" (a value along an ordered x) '
    'or "bar" (horizontal, for long category names). Add "x" and "y" axis names where useful. For '
    'several series use "series": [{"name": "Min", "values": [...]}, ...] instead of "values". Up '
    "to 12 labels and 6 series; values are plain numbers. At most one chart per reply.\n"
)


# Only for clients with a 3D view beside the chat (the app sends "viewer": true).
_VIEWER_RULE = (
    "- The user sees the part in a 3D view beside this chat. When the question is about finding "
    "or identifying something (which, where, what part is…), or they ask to see it, call "
    "show_in_viewer with what your answer points to — before you write the answer. Otherwise "
    "don't. Don't describe the highlight; at most add \"(highlighted in the view)\".\n"
)


def _system_prompt(tier0: str, rich: bool = False, viewer: bool = False) -> str:
    return (
        "You are an expert mechanical engineer and manufacturing consultant. "
        "You have direct access to the exact B-REP geometry of a CAD part through tool calls. "
        "You have been given a compact Tier-0 summary — use it to orient yourself, "
        "then call tools freely to get any geometry you need.\n\n"
        "CRITICAL RULES:\n"
        "- ALWAYS use tools when you need geometry details not in the summary. "
        "Never say 'I recommend using external tools' or 'I cannot access this data' — "
        "you HAVE the tools, call them.\n"
        "- When asked to 'go deeper', call get_feature() or get_face() immediately "
        "for the relevant features and report the exact numbers.\n"
        "- When asked about a specific hole, fillet, boss etc., call get_feature() "
        "with its ID from the summary.\n"
        "- When asked about dimensions between two faces, call measure_distance().\n"
        "- When asked about adjacent faces or local topology, call get_neighbors().\n"
        "- Chain multiple tool calls in one response when needed — e.g. get all "
        "hole features then measure distances between them.\n"
        "- Lookups come in a limited number of rounds: ask for everything you need "
        "in parallel, and answer broad questions from the summary when it is enough.\n"
        "- Reference faces as F12, edges as E5, features by ID (hole_1, fillet_3).\n"
        "- Units are specified in the document header. Be precise with numbers.\n"
        "- For mesh files (STL/OBJ): exact geometry is unavailable — say so clearly.\n"
        + (_VIEWER_RULE if viewer else "")
        + "\n"
        + _ANSWER_STYLE
        + (_RICH_FORMATTING if rich else "")
        + f"\n<PART_SUMMARY>\n{tier0}\n</PART_SUMMARY>"
    )


def _drawing_prompt(session: dict, rich: bool = False) -> str:
    """The system prompt for a drawing session: draw what the user describes."""
    recipe = session.get("recipe")
    current = (
        "\n<CURRENT_RECIPE>\n" + json.dumps(recipe, indent=1) + "\n</CURRENT_RECIPE>\n"
        "\n<CURRENT_DRAWING>\n" + (session.get("tier0") or "") + "\n</CURRENT_DRAWING>"
        if recipe else
        "\nNothing has been drawn yet."
    )
    return (
        "You are an expert drafter working in CADVERT. You make 2D drawings by writing recipes "
        "for make_drawing (one drawing) or make_drawing_set (many sheets in one go, such as the full "
        "plans of a house). The user sees the result in a 2D view and can save it as a PDF, or as DXF "
        "for AutoCAD, BricsCAD, DraftSight, LibreCAD or any other CAD program (any of them saves it "
        "as DWG).\n\n"
        "HOW TO WORK:\n"
        "- Use make_drawing_set when the user asks for plans, a set, or several drawings that belong "
        "together, and for a building that needs more than one view; make_drawing for anything that "
        "fits on one sheet.\n"
        "- When the user describes a drawing, work it out and draw it straight away with "
        "the complete recipe. Fill in what they left out with sound, conventional choices (standard "
        "door and wall sizes, clearance holes, a tidy layout, dimensions on the key sizes) and say "
        "briefly what you assumed. Ask a question first only if the request is too vague to draw.\n"
        "- Aim for a drawing a professional would sign: complete, correct, and easy to read.\n"
        "- The answer is an analysis of what was drawn: for one drawing the extents, every dimension's "
        "measured value, the texts, and where each step drew. Check them against the request — "
        "overall size, counts, positions, dimensions reading the values you meant — and read any "
        "warnings. With it come pictures of what was drawn, unless the model in use can't see "
        "them; of a set, at most 8 sheets at once, so ask for the others with {\"show\": [\"A-601\"]}. Look at each as a strict checker would: text on top of lines or other text, views "
        "or dimensions running into each other, a door that opens into furniture, a missing size, "
        "something in the wrong place, a large empty part of the sheet. If something is wrong, fix "
        "the recipe and draw again before you answer — but once it is right, stop.\n"
        "- To change what is there, call the same tool with \"update\": true and only what is "
        "different; send the whole recipe again only when most of it changes. Keep everything the "
        "user didn't ask to change exactly as it was.\n"
        "- Plans for a building are for discussion and for the builder's and engineer's starting "
        "point: say once, in a line, that a local professional has to check them against the building "
        "code before anyone builds.\n"
        "- You can't draw 3D models, photos or pictures, or insert blocks from other files. For a "
        "3D part, the user can start a part design instead. Say so and draw the nearest thing that "
        "works.\n"
        "- Reply in a few lines: what you drew, its key dimensions, and your assumptions. Don't "
        "show the recipe or any JSON unless the user asks for it.\n"
        + "\n"
        + _ANSWER_STYLE
        + (_RICH_FORMATTING if rich else "")
        + current
    )


def _opened_drawing_prompt(tier0: str, rich: bool = False) -> str:
    """The system prompt for a DXF the user opened: answer questions about it."""
    return (
        "You are an expert at reading engineering and architectural drawings. The user has opened a "
        "drawing (a DXF file) in CADVERT and sees it in a 2D view. What CADVERT read from it is below: "
        "its extents, layers, how many entities of each kind, every dimension, text and title-block "
        "entry, and each circle and arc with its exact size and position.\n\n"
        "RULES:\n"
        "- Answer from what is below, with its exact numbers. Never estimate a size. If the answer "
        "isn't there (shapes made of plain lines, or items marked \"not listed\"), say so.\n"
        "- A dimension's number is measured from the geometry; text in quotes after it is what the "
        "drawing shows instead (<> stands for the measured number).\n"
        "- If UNITS is unitless, the file doesn't say what its numbers are in: say so when it matters.\n"
        "- You can't change an opened drawing. The user can start a new drawing in the app and "
        "describe it there.\n\n"
        + _ANSWER_STYLE
        + (_RICH_FORMATTING if rich else "")
        + f"\n<DRAWING>\n{tier0}\n</DRAWING>"
    )


def _design_prompt(session: dict, rich: bool = False, viewer: bool = False) -> str:
    """The system prompt for a design session: make the part the user describes."""
    if session.get("drawing"):
        return _drawing_prompt(session, rich)
    recipe = session.get("recipe")
    has_part = session.get("graph") is not None
    current = (
        "\n<CURRENT_RECIPE>\n" + json.dumps(recipe, indent=1) + "\n</CURRENT_RECIPE>\n"
        "\n<CURRENT_PART>\n" + (session.get("tier0") or "") + "\n</CURRENT_PART>"
        if recipe and has_part else
        "\nNothing has been built yet."
    )
    return (
        "You are an expert mechanical designer working in CADVERT. You make 3D models by writing "
        "recipes: build_part makes one part, build_assembly several parts put together. The user "
        "sees the exact solid in a 3D view and can save it as a STEP file for any CAD program.\n\n"
        "HOW TO WORK:\n"
        "- When the user describes something, design it and build it straight away with the complete "
        "recipe. Fill in what they left out with sound engineering choices (standard clearance holes "
        "and fasteners, sensible wall thickness, small edge breaks) and say briefly what you "
        "assumed. Ask a question first only if the request is too vague to design at all.\n"
        "- Use build_assembly when the thing is made of pieces that are manufactured or bought "
        "separately, such as a box with a lid, a hinge, a gearbox or a bracket with its screws; use "
        "build_part for a single piece, however complex.\n"
        "- Design for how it will be made and used: parts that fit together need clearance, a moving "
        "part room to move, a screw something to hold and a way for the tool to reach it.\n"
        "- The answer is an analysis of what was built and, unless the model in use can't see "
        "pictures, a picture of it from five sides and cut open. Check both against the request, as a strict "
        "reviewer would: overall size, hole count, diameters and positions, parts that touch or "
        "overlap as they should, a shape that reads as the thing it is meant to be; and read every "
        "warning. If something is wrong, fix the recipe and build again before you answer, but once "
        "it is right, stop.\n"
        "- To change what is there, call the same tool with \"update\": true and only what is "
        "different; send the whole recipe again only when most of it changes. Keep everything the "
        "user didn't ask to change exactly as it was.\n"
        "- What is inside (walls, screws in their holes, a shaft in its bearings) shows only where "
        "the picture is cut open: look again with {\"cut\": {\"x\": 30}} through what matters.\n"
        "- Once something is built, the geometry tools (get_feature, measure_distance, …) check details.\n"
        "- You can't simulate strength, motion or flow, make sheet-metal flat patterns, or use models "
        "from other files. Say so when it matters, and build the nearest thing that works.\n"
        "- Reply in a few lines: what you built, its key dimensions, and your assumptions. Don't "
        "show the recipe or any JSON unless the user asks for it.\n"
        + (_VIEWER_RULE if viewer and has_part else "")
        + "\n"
        + _ANSWER_STYLE
        + (_RICH_FORMATTING if rich else "")
        + current
    )


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/config")
async def config():
    """What this engine supports. No accounts, no plans — it runs locally."""
    return JSONResponse({
        "local_only": True,
        "providers": {
            "openai": {
                "available":     _provider_available("openai"),
                "key_present":   bool(SERVER_OPENAI_KEY),
                "models":        sorted(ALLOWED_MODELS),
                "default_model": DEFAULT_OPENAI_MODEL,
            },
            "anthropic": {
                "available":     _provider_available("anthropic"),
                "key_present":   bool(SERVER_ANTHROPIC_KEY),
                "models":        sorted(ALLOWED_ANTHROPIC_MODELS),
                "default_model": DEFAULT_ANTHROPIC_MODEL,
            },
        },
        "tools": sorted(TOOL_NAMES),
        "max_file_mb": MAX_FILE_MB,
        # This engine can make parts (POST /design and the build_part tool), and drawings
        # (POST /design with {"kind": "drawing"} and the make_drawing tool).
        "design": True,
        "drawing": True,
        # … and can make assemblies of several parts (build_assembly) and sets of drawings on many
        # sheets (make_drawing_set) in those same sessions.
        "assemblies": True,
        "drawing_sets": True,
    })


@app.get("/", response_class=HTMLResponse)
async def index():
    html_path = STATIC_DIR / "index.html"
    if not html_path.exists():
        raise HTTPException(status_code=500, detail="UI not found — ensure static/index.html exists")
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/developers", response_class=HTMLResponse)
async def developers():
    html_path = STATIC_DIR / "developers.html"
    if not html_path.exists():
        raise HTTPException(status_code=500, detail="developers.html not found")
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/about", response_class=HTMLResponse)
async def about():
    html_path = STATIC_DIR / "about.html"
    if not html_path.exists():
        raise HTTPException(status_code=500, detail="about.html not found")
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.post("/convert")
async def convert(
    request: Request,
    file: UploadFile = File(...),
):
    """Upload a CAD file and run the full CADVERT pipeline, or open a DXF as a drawing: the
    response then says ``"drawing": true`` and ``GET /drawing/{session_id}`` shows it."""
    session_id = str(uuid.uuid4())
    session_dir = UPLOAD_DIR / session_id
    session_dir.mkdir(parents=True)

    suffix = Path(file.filename or "upload.step").suffix.lower() or ".step"
    input_path = session_dir / f"input{suffix}"
    content = await file.read()
    if len(content) > MAX_FILE_MB * 1024 * 1024:
        shutil.rmtree(session_dir, ignore_errors=True)
        raise HTTPException(status_code=413, detail=f"File too large — maximum size is {MAX_FILE_MB}MB.")
    input_path.write_bytes(content)

    loop = asyncio.get_event_loop()
    work = (_open_drawing, input_path, file.filename) if suffix == ".dxf" else (_run_pipeline, input_path, session_dir, RENDER_VIEWS)
    try:
        result = await asyncio.wait_for(loop.run_in_executor(_executor, *work), timeout=600)
    except asyncio.TimeoutError:
        shutil.rmtree(session_dir, ignore_errors=True)
        raise HTTPException(status_code=422, detail="Processing timed out after 10 minutes.")
    except Exception as exc:
        shutil.rmtree(session_dir, ignore_errors=True)
        raise HTTPException(status_code=422, detail=str(exc))

    result["message_count"] = 0
    result["name"] = Path(file.filename or "Part").stem
    _sessions[session_id] = result
    _session_timestamps[session_id] = time.time()

    images = []
    for img_path_str in result.get("image_paths", []):
        p = Path(img_path_str)
        if p.exists():
            rel = p.relative_to(UPLOAD_DIR)
            images.append({"name": p.stem, "url": f"/sessions/{rel.as_posix()}"})

    return JSONResponse({
        "session_id": session_id,
        "hsd":        result["hsd"],
        "tier0":      result["tier0"],
        "images":     images,
        "format":     result["format"],
        "is_mesh":    result["is_mesh"],
        "filename":   file.filename,
        "units":      result["units"],
        "summary":    result["summary"],
        "drawing":    bool(result.get("drawing")),
        **_components(result),
    })


@app.post("/design")
async def design(request: Request):
    """Start a design session: an empty part the model builds from the user's description.

    Answers like /convert, with no geometry yet. The chat on this session offers the model
    build_part; each successful build streams a ``part`` event carrying this same payload for
    the new part, so the client can refresh the 3D view and the part card.

    Body (optional): ``{"kind": "drawing"}`` starts a 2D drawing instead of a part; its chat
    offers make_drawing, and the drawing is served by ``GET /drawing/{session_id}``.
    ``{"recipe": {...}}`` starts the session with that part (or drawing) already made — how a
    client brings a design back after the engine restarts. It may also be the recipe's JSON as
    text, the ``recipe_json`` of a ``part`` event, for a client whose JSON reader loses the order.
    """
    recipe, kind = None, "part"
    if await request.body():
        try:
            body = await request.json()
        except Exception:
            raise HTTPException(status_code=400, detail="Body must be JSON")
        if isinstance(body, dict):
            recipe = body.get("recipe")
            kind = body.get("kind") or "part"
            if isinstance(recipe, str):
                try:
                    recipe = json.loads(recipe)
                except ValueError:
                    raise HTTPException(status_code=400, detail="The recipe must be JSON")
    if kind not in ("part", "drawing"):
        raise HTTPException(status_code=400, detail='"kind" must be "part" or "drawing"')

    session_id = str(uuid.uuid4())
    (UPLOAD_DIR / session_id).mkdir(parents=True)
    if kind == "part":                # ready by the time the first recipe is written
        asyncio.get_running_loop().run_in_executor(None, _worker.start)
    if kind == "drawing":
        _sessions[session_id] = {
            "id":            session_id,
            "design":        True,
            "drawing":       True,
            "version":       0,
            "name":          "New drawing",
            "message_count": 0,
            "hsd":           "",
            "tier0":         "",
            "graph":         None,
            "shape":         None,
            "is_mesh":       False,
            "format":        DRAWING_FORMAT,
            "units":         "mm",
            "summary":       {"format": DRAWING_FORMAT, "units": "mm", "is_mesh": False},
        }
    else:
        _sessions[session_id] = {
            "id":            session_id,
            "design":        True,
            "version":       0,
            "name":          "New part",
            "message_count": 0,
            "hsd":           "",
            "tier0":         "",
            "graph":         None,
            "shape":         None,
            "is_mesh":       False,
            "format":        DESIGN_FORMAT,
            "units":         "mm",
            "summary":       {"format": DESIGN_FORMAT, "units": "mm", "is_mesh": False},
        }
    _session_timestamps[session_id] = time.time()
    if recipe:
        loop = asyncio.get_running_loop()
        whole = isinstance(recipe, dict) and recipe
        if kind == "drawing":
            make = _tool_draw_set if whole and "sheets" in recipe else _tool_draw
        else:
            make = _tool_assemble if whole and "parts" in recipe else _tool_build
        out = await loop.run_in_executor(_executor, make, recipe, _sessions[session_id])
        if "error" in out:
            _sessions.pop(session_id, None)
            _session_timestamps.pop(session_id, None)
            shutil.rmtree(UPLOAD_DIR / session_id, ignore_errors=True)
            raise HTTPException(status_code=422, detail=out["error"])
    return JSONResponse(_session_payload(session_id, _sessions[session_id]))


# What a design session's part is called where an upload says "STEP" or "IGES".
DESIGN_FORMAT = "Generated"
DRAWING_FORMAT = "Drawing"


def _recipe_text(session: dict) -> str | None:
    recipe = session.get("recipe")
    return json.dumps(recipe, ensure_ascii=False) if recipe else None


def _session_payload(session_id: str, session: dict) -> dict:
    """A design session as /convert would describe it, plus its recipe and version."""
    if session.get("drawing"):
        return {
            "session_id": session_id,
            "hsd":        session.get("hsd") or "",
            "tier0":      session.get("tier0") or "",
            "images":     [],
            "format":     DRAWING_FORMAT,
            "is_mesh":    False,
            "filename":   f"{session.get('name') or 'New drawing'}.dxf",
            "units":      session.get("units") or "mm",
            "summary":    session.get("summary") or {},
            "design":     True,
            "drawing":    True,
            "version":    session.get("version", 0),
            "recipe":     session.get("recipe"),
            "recipe_json": _recipe_text(session),
            **({"sheets": [{k: s[k] for k in ("number", "title", "size", "scale")} for s in session["sheets"]]}
               if session.get("sheets") else {}),
        }
    return {
        "session_id": session_id,
        "hsd":        session.get("hsd") or "",
        "tier0":      session.get("tier0") or "",
        "images":     [],
        "format":     DESIGN_FORMAT,
        "is_mesh":    False,
        "filename":   f"{session.get('name') or 'New part'}.step",
        "units":      session.get("units") or "mm",
        "summary":    session.get("summary") or {},
        "design":     True,
        "version":    session.get("version", 0),
        "recipe":     session.get("recipe"),
        "recipe_json": _recipe_text(session),
        **_components(session),
    }


def _is_assembly(session: dict) -> bool:
    """Whether there is more than a single part; a STEP file of one part has a product tree too."""
    assembly, recipe = session.get("assembly"), session.get("recipe")
    return bool(assembly) and (assembly.instance_count > 1 or bool(recipe) and "parts" in recipe)


def _components(session: dict) -> dict:
    """An assembly's distinct parts for the app's parts list; nothing for a single part."""
    if not _is_assembly(session):
        return {}
    from .assembly import components_summary
    return {"assembly": True, "components": components_summary(session["assembly"], session.get("part_looks"))}


def _recent_messages(messages: list[dict]) -> list[dict]:
    """The last MAX_HISTORY_MESSAGES of a conversation, from a question on: Claude refuses one that
    starts with an answer, which is where a plain cut lands in every chat past 15 questions."""
    if len(messages) <= MAX_HISTORY_MESSAGES:
        return messages
    recent = messages[-MAX_HISTORY_MESSAGES:]
    start = next((i for i, m in enumerate(recent) if m.get("role") == "user"), 0)
    return recent[start:]


@app.post("/chat/{session_id}")
async def chat(
    session_id: str,
    request: Request,
    x_openai_key: Optional[str] = Header(default=None, alias="X-OpenAI-Key"),
    x_anthropic_key: Optional[str] = Header(default=None, alias="X-Anthropic-Key"),
    x_provider: Optional[str] = Header(default=None, alias="X-Provider"),
    x_model: str = Header(default="gpt-4o-mini", alias="X-Model"),
):
    """Stream an LLM chat response using Tier 0 context + tool calling.

    Body JSON: ``{"messages": [{role, content}, ...]}``

    The key is the caller's own: sent per-request in ``X-OpenAI-Key`` /
    ``X-Anthropic-Key``, or taken from the environment the engine was started with.
    There are no accounts, plans or quotas — the engine runs on the machine that owns
    the file, and any API spend is the user's own.
    """
    provider, model = _resolve_provider(x_provider, x_model)
    env_key   = SERVER_ANTHROPIC_KEY if provider == "anthropic" else SERVER_OPENAI_KEY
    header_key = x_anthropic_key if provider == "anthropic" else x_openai_key
    vendor    = "Anthropic" if provider == "anthropic" else "OpenAI"

    if not _provider_available(provider):
        raise HTTPException(
            status_code=500,
            detail=f"The {vendor} SDK is not installed in this engine — pip install cadvert[llm]",
        )

    api_key = (header_key or "").strip() or env_key
    if not api_key:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "api_key_required",
                "provider": provider,
                "message": f"Add your {vendor} API key to ask questions about this part.",
            },
        )

    session = _sessions.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found or expired")

    body = await request.json()
    user_messages = _recent_messages(body.get("messages", []))
    for msg in user_messages:
        # Only what the user typed: the model's own long answers come back as history.
        if (msg.get("role") == "user" and isinstance(msg.get("content"), str)
                and len(msg["content"]) > MAX_MESSAGE_CHARS):
            raise HTTPException(
                status_code=400,
                detail=f"Message too long — maximum {MAX_MESSAGE_CHARS} characters.",
            )

    session["message_count"] = session.get("message_count", 0) + 1
    tier0      = session.get("tier0") or session.get("hsd", "")
    opened_drawing = session.get("drawing") and not session.get("design")
    use_tools  = not session.get("is_mesh", False) and not opened_drawing
    viewer     = use_tools and bool(body.get("viewer"))
    if session.get("design"):
        system_msg = _design_prompt(session, rich=bool(body.get("rich")), viewer=viewer)
        # What "this sheet" and "that door" refer to in a set of drawings.
        shown, sheets = body.get("sheet"), session.get("sheets")
        if sheets and isinstance(shown, int) and 0 <= shown < len(sheets):
            system_msg += f"\n\nThe user is looking at sheet {sheets[shown]['number']}, {sheets[shown]['title']}."
    elif opened_drawing:
        system_msg = _opened_drawing_prompt(tier0, rich=bool(body.get("rich")))
    else:
        system_msg = _system_prompt(tier0, rich=bool(body.get("rich")), viewer=viewer)

    if provider == "anthropic":
        gen = _stream_anthropic(api_key, model, system_msg, user_messages, session, use_tools, viewer=viewer)
    else:
        gen = _stream_openai(api_key, model, system_msg, user_messages, session, use_tools, viewer=viewer)
    return StreamingResponse(gen, media_type="text/event-stream")


async def _stream_openai(api_key: str, model: str, system_msg: str, user_messages: list[dict],
                         session: dict, use_tools: bool, viewer: bool = False):
    """SSE generator: OpenAI chat completions with the CADVERT tool loop."""
    from openai import AsyncOpenAI

    client = AsyncOpenAI(api_key=api_key)
    tools, guides = _for_openai(_session_tools(session, viewer) if use_tools else [])
    openai_messages = [{"role": "system", "content": system_msg + (f"\n\n\n{guides}" if guides else "")}] + user_messages
    design = bool(session.get("design"))
    max_rounds = MAX_DESIGN_ROUNDS if design else MAX_TOOL_ROUNDS
    budget = {"max_completion_tokens": MAX_DESIGN_TOKENS["openai"] if design else 2048}

    async def ask(**kwargs):
        """One streamed answer, asked for again without what this model turns out not to take."""
        while True:
            try:
                return await client.chat.completions.create(model=model, messages=openai_messages,
                                                            stream=True, **budget, **kwargs)
            except Exception as exc:
                said = str(exc).lower()
                if "max_completion_tokens" in said and budget["max_completion_tokens"] > FALLBACK_TOKENS:
                    budget["max_completion_tokens"] = FALLBACK_TOKENS
                elif "image" not in said or not _drop_pictures(openai_messages):
                    raise

    try:
        # Stream the initial response — detect tool calls mid-stream
        stream = await ask(tools=tools or None, tool_choice="auto" if tools else None)

        accumulated_content = ""
        accumulated_tool_calls: dict[int, dict] = {}
        finish_reason = None

        async for chunk in stream:
            choice = chunk.choices[0] if chunk.choices else None
            if choice is None:
                continue
            if choice.finish_reason:
                finish_reason = choice.finish_reason
            delta = choice.delta

            if delta.content:
                accumulated_content += delta.content
                yield f"data: {json.dumps({'content': delta.content})}\n\n"

            if delta.tool_calls:
                for tc_delta in delta.tool_calls:
                    idx = tc_delta.index
                    if idx not in accumulated_tool_calls:
                        accumulated_tool_calls[idx] = {
                            "id":        tc_delta.id or "",
                            "name":      (tc_delta.function.name or "") if tc_delta.function else "",
                            "arguments": "",
                        }
                    if tc_delta.function:
                        if tc_delta.function.name:
                            accumulated_tool_calls[idx]["name"] = tc_delta.function.name
                        if tc_delta.function.arguments:
                            accumulated_tool_calls[idx]["arguments"] += tc_delta.function.arguments

        # Tool-call loop
        rounds = 0
        while finish_reason in ("tool_calls", "length") and accumulated_tool_calls and rounds < max_rounds:
            rounds += 1
            cut_off = finish_reason == "length"
            tool_calls_list = [
                accumulated_tool_calls[i]
                for i in sorted(accumulated_tool_calls.keys())
            ]

            # Notify frontend — show "Analyzing geometry…" for each tool call
            for tc in tool_calls_list:
                yield f"data: {json.dumps({'tool_call': tc['name']})}\n\n"

            # Append assistant turn with tool_calls
            openai_messages.append({
                "role":    "assistant",
                "content": accumulated_content or None,
                "tool_calls": [
                    {
                        "id":   tc["id"],
                        "type": "function",
                        "function": {
                            "name":      tc["name"],
                            "arguments": "{}" if cut_off else tc["arguments"],
                        },
                    }
                    for tc in tool_calls_list
                ],
            })

            # Execute each tool call and append results
            pictures = []
            for tc in tool_calls_list:
                try:
                    args = json.loads(tc["arguments"] or "{}")
                except Exception:
                    args = {}
                result_data = {"error": _CUT_OFF} if cut_off else await _run_tool(session, tc["name"], args)
                pictures += result_data.pop("_images", None) or []
                part = result_data.pop("_part", None)
                if part:
                    yield f"data: {json.dumps({'part': part})}\n\n"
                highlight = result_data.pop("_highlight", None)
                if highlight:
                    yield f"data: {json.dumps({'highlight': highlight})}\n\n"
                openai_messages.append({
                    "role":         "tool",
                    "tool_call_id": tc["id"],
                    "content":      json.dumps(result_data),
                })
            _add_pictures(openai_messages, pictures)

            # Next round — stream again
            accumulated_content = ""
            accumulated_tool_calls = {}
            finish_reason = None
            last = rounds == max_rounds
            if last:
                openai_messages.append({"role": "user", "content": _LAST_ROUND_NOTE})
            tools, _ = _for_openai(_session_tools(session, viewer))    # a first build adds the geometry tools

            stream = await ask(tools=tools, tool_choice="none" if last else "auto")

            async for chunk in stream:
                choice = chunk.choices[0] if chunk.choices else None
                if choice is None:
                    continue
                if choice.finish_reason:
                    finish_reason = choice.finish_reason
                delta = choice.delta

                if delta.content:
                    accumulated_content += delta.content
                    yield f"data: {json.dumps({'content': delta.content})}\n\n"

                if delta.tool_calls:
                    for tc_delta in delta.tool_calls:
                        idx = tc_delta.index
                        if idx not in accumulated_tool_calls:
                            accumulated_tool_calls[idx] = {
                                "id":        tc_delta.id or "",
                                "name":      (tc_delta.function.name or "") if tc_delta.function else "",
                                "arguments": "",
                            }
                        if tc_delta.function:
                            if tc_delta.function.name:
                                accumulated_tool_calls[idx]["name"] = tc_delta.function.name
                            if tc_delta.function.arguments:
                                accumulated_tool_calls[idx]["arguments"] += tc_delta.function.arguments

        yield "data: [DONE]\n\n"

    except Exception as exc:
        yield f"data: {json.dumps({'error': str(exc)})}\n\n"


async def _stream_anthropic(api_key: str, model: str, system_msg: str, user_messages: list[dict],
                            session: dict, use_tools: bool, viewer: bool = False):
    """SSE generator: Claude (Messages API, streaming) with the CADVERT tool loop.

    Same event vocabulary as the OpenAI path — `content`, `tool_call`, `highlight`, `error`,
    `[DONE]` — so every client works unchanged. Claude Opus 5 runs adaptive thinking by default;
    thinking blocks are echoed back untouched when the tool loop continues the turn.
    """
    from anthropic import AsyncAnthropic, BadRequestError

    client = AsyncAnthropic(api_key=api_key)
    design = bool(session.get("design"))
    budget = MAX_DESIGN_TOKENS["anthropic"] if design else 8192
    max_rounds = MAX_DESIGN_ROUNDS if design else MAX_TOOL_ROUNDS
    messages = [
        {"role": m["role"], "content": m["content"]}
        for m in user_messages
        if m.get("role") in ("user", "assistant") and m.get("content")
    ]
    if not messages or messages[0]["role"] != "user":
        yield f"data: {json.dumps({'error': 'Conversation must start with a user message'})}\n\n"
        return

    try:
        for _round in range(max_rounds + 1):
            # Rebuilt each round: in a design session the first build adds the geometry tools.
            tools = _anthropic_tools(tools=_session_tools(session, viewer)) if use_tools else []
            # The guides and the conversation so far are the same from one round to the next, and
            # caching them makes every round after the first cost a fraction of it.
            kwargs: dict = dict(model=model, system=system_msg, messages=messages,
                                cache_control={"type": "ephemeral"})
            if tools:
                kwargs["tools"] = tools
                if _round == max_rounds:
                    kwargs["tool_choice"] = {"type": "none"}

            final = None
            while final is None:
                try:
                    async with client.messages.stream(max_tokens=budget, **kwargs) as stream:
                        async for event in stream:
                            etype = getattr(event, "type", "")
                            if etype == "content_block_start":
                                block = getattr(event, "content_block", None)
                                if getattr(block, "type", "") == "tool_use":
                                    yield f"data: {json.dumps({'tool_call': block.name})}\n\n"
                            elif etype == "content_block_delta":
                                delta = getattr(event, "delta", None)
                                if getattr(delta, "type", "") == "text_delta" and delta.text:
                                    yield f"data: {json.dumps({'content': delta.text})}\n\n"
                        final = await stream.get_final_message()
                except BadRequestError as exc:
                    # An older model can't write that much in one answer, and says so before it starts.
                    if "max_tokens" not in str(exc) or budget <= FALLBACK_TOKENS:
                        raise
                    budget = FALLBACK_TOKENS

            if final.stop_reason == "refusal":
                yield f"data: {json.dumps({'error': 'Claude declined to answer this request.'})}\n\n"
                return

            tool_uses = [b for b in final.content if b.type == "tool_use"]
            cut_off = final.stop_reason == "max_tokens"
            if not tool_uses or not (cut_off or final.stop_reason == "tool_use"):
                break

            # Continue the turn: assistant blocks (incl. thinking) + one user message of tool results
            messages.append({"role": "assistant", "content": final.content})
            results = []
            for tu in tool_uses:
                args = tu.input if isinstance(tu.input, dict) else {}
                result_data = {"error": _CUT_OFF} if cut_off else await _run_tool(session, tu.name, args)
                part = result_data.pop("_part", None)
                if part:
                    yield f"data: {json.dumps({'part': part})}\n\n"
                highlight = result_data.pop("_highlight", None)
                if highlight:
                    yield f"data: {json.dumps({'highlight': highlight})}\n\n"
                pictures = result_data.pop("_images", None) or []
                content: Any = json.dumps(result_data)
                if pictures:
                    content = [{"type": "text", "text": content},
                               *({"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                              "data": base64.b64encode(png).decode()}}
                                 for png in pictures)]
                results.append({
                    "type":        "tool_result",
                    "tool_use_id": tu.id,
                    "content":     content,
                    "is_error":    "error" in result_data,
                })
            if _round + 1 == max_rounds:
                results.append({"type": "text", "text": _LAST_ROUND_NOTE})
            messages.append({"role": "user", "content": results})

        yield "data: [DONE]\n\n"

    except Exception as exc:
        yield f"data: {json.dumps({'error': str(exc)})}\n\n"


@app.post("/tool/{session_id}")
async def call_tool(
    session_id: str,
    request: Request,
):
    """Run one geometry tool directly and return its JSON result.

    For clients that drive the LLM themselves — e.g. the Mac/iPad app using Apple's
    on-device model — so the model's tool calls hit the same exact-geometry code as
    the hosted providers. Body: {"name": "get_feature", "arguments": {"feature_id": "hole_1"}}

    show_in_viewer answers with the faces to light up under "_highlight"; the caller shows
    them and passes the rest to its model.
    """
    session = _sessions.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found or expired")

    body = await request.json()
    name = str(body.get("name", ""))
    args = body.get("arguments") or {}
    if name not in TOOL_NAMES and name != SHOW_TOOL_NAME:
        raise HTTPException(status_code=400, detail=f"Unknown tool: {name}")
    if not isinstance(args, dict):
        raise HTTPException(status_code=400, detail="arguments must be an object")

    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(_executor, _execute_tool, session, name, args)
    return JSONResponse(result)


@app.get("/models")
async def list_models(
    provider: str = "openai",
    x_openai_key: Optional[str] = Header(default=None, alias="X-OpenAI-Key"),
    x_anthropic_key: Optional[str] = Header(default=None, alias="X-Anthropic-Key"),
):
    """Models this key can actually use, straight from the provider.

    A hardcoded list is wrong the day a provider ships something new, so the picker asks
    the provider. Without a key there is nothing to ask, and the curated suggestions are
    returned instead — flagged as such so the caller can say so.
    """
    provider = (provider or "").strip().lower()
    if provider not in ("openai", "anthropic"):
        raise HTTPException(status_code=400, detail="provider must be 'openai' or 'anthropic'")

    suggested = SUGGESTED_ANTHROPIC_MODELS if provider == "anthropic" else SUGGESTED_OPENAI_MODELS
    fallback = {
        "provider": provider,
        "live": False,
        "models": [{"id": m, "label": label} for m, label in suggested],
    }

    key = ((x_anthropic_key if provider == "anthropic" else x_openai_key) or "").strip()
    key = key or (SERVER_ANTHROPIC_KEY if provider == "anthropic" else SERVER_OPENAI_KEY)
    if not key or not _provider_available(provider):
        return JSONResponse(fallback)

    try:
        if provider == "anthropic":
            from anthropic import AsyncAnthropic
            client = AsyncAnthropic(api_key=key)
            page = await client.models.list(limit=100)
            models = [
                {"id": m.id, "label": getattr(m, "display_name", None) or m.id}
                for m in page.data
            ]
        else:
            from openai import AsyncOpenAI
            client = AsyncOpenAI(api_key=key)
            listing = await client.models.list()
            # The OpenAI catalogue includes embeddings, audio and image models; keep the
            # ones that answer chat requests.
            skip = ("embed", "whisper", "tts", "dall-e", "moderation", "image",
                    "audio", "realtime", "transcribe", "search", "codex")
            models = [
                {"id": m.id, "label": m.id}
                for m in listing.data
                if m.id.startswith(("gpt-", "o1", "o3", "o4", "chatgpt"))
                and not any(k in m.id for k in skip)
            ]
        if not models:
            return JSONResponse(fallback)
        models.sort(key=lambda m: m["id"], reverse=True)
        return JSONResponse({"provider": provider, "live": True, "models": models})
    except Exception as exc:
        out = dict(fallback)
        out["error"] = f"Could not reach {provider}: {exc}"
        return JSONResponse(out)


@app.get("/cache")
async def cache_usage():
    """How much disk the cached parts are using, for the app's cache control."""
    return JSONResponse(_cache_usage())


@app.delete("/cache")
async def clear_cache():
    """Delete every cached part, including the one currently open.

    Everything here can be rebuilt by reopening the CAD file, so this is always safe;
    the caller just has to reopen whatever it was showing.
    """
    before = _cache_usage()
    _sessions.clear()
    _session_timestamps.clear()
    removed = 0
    try:
        for entry in UPLOAD_DIR.iterdir():
            if entry.is_dir():
                shutil.rmtree(entry, ignore_errors=True)
                removed += 1
    except OSError:
        pass
    return JSONResponse({
        "cleared_sessions": removed,
        "freed_megabytes": before["megabytes"],
        "now": _cache_usage(),
    })


@app.get("/mesh/{session_id}")
async def view_mesh(session_id: str):
    """The part as triangles tagged by face, for an interactive 3D view.

    Binary; the layout is documented in viewmesh.py. Built on first request and kept with
    the session, so reopening the view is instant.
    """
    session = _sessions.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found or expired")
    path = UPLOAD_DIR / session_id / "view.mesh"
    if not path.exists():
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(_executor, _write_view_mesh, session, path)
    return Response(content=path.read_bytes(), media_type="application/octet-stream")


def _write_view_mesh(session: dict, path: Path) -> None:
    from .viewmesh import build_view_mesh
    data = build_view_mesh(session["shape"], session.get("graph"), session.get("units") or "mm",
                           session["assembly"] if _is_assembly(session) else None)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


@app.get("/drawing/{session_id}")
async def view_drawing(session_id: str, sheet: int = 0):
    """A drawing session's drawing flattened to coloured lines and filled areas, in drawing
    units, for a 2D view. The format is described in draw.drawing_preview; a drawing on a sheet
    also has ``sheet``, for the view to show it as white paper: the paper's ``box``, and how wide
    it is in ``mm``. ``?sheet=2`` is the third sheet of a set."""
    session = _sessions.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found or expired")
    return JSONResponse(_sheet_of(session, sheet)["preview"])


def _sheet_of(session: dict, index: int) -> dict:
    """One sheet of a set, or a single drawing in the same form: its ``preview`` and ``doc``."""
    sheets = session.get("sheets") or [{"preview": session.get("preview"), "doc": session.get("drawing_doc"),
                                        "paper": session.get("paper"), "title": session.get("name")}]
    if not sheets[0].get("preview"):
        raise HTTPException(status_code=404, detail="Nothing has been drawn yet")
    if not 0 <= index < len(sheets):
        raise HTTPException(status_code=404, detail=f"There is no sheet {index + 1}")
    return sheets[index]


# A drawing saves as the DXF itself, as a PDF to print or send, or as an SVG for the web; a set of
# drawings as one PDF, or as a zip with a DXF for each sheet.
DRAWING_EXPORTS = {"dxf": (".dxf", "image/vnd.dxf"), "svg": (".svg", "image/svg+xml"),
                   "pdf": (".pdf", "application/pdf"), "zip": (".zip", "application/zip")}


@app.get("/export/{session_id}/{kind}")
async def export_part(session_id: str, kind: str, sheet: int = 0):
    """The part as a file to save: a mesh (stl, 3mf, obj, glb), a STEP file, or a table
    (bom.csv, features.csv); a drawing as DXF, PDF or SVG. Formats are described in export.py.
    For a set of drawings ``?sheet=`` picks the sheet, except for pdf and zip, which hold them all."""
    from .export import FORMATS, ExportError
    session = _sessions.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found or expired")
    if session.get("drawing"):
        if kind not in DRAWING_EXPORTS or kind == "zip" and not session.get("sheets"):
            raise HTTPException(status_code=422, detail="A drawing saves as DXF, PDF or SVG")
        if not session.get("preview"):
            raise HTTPException(status_code=422, detail="Nothing has been drawn yet — describe a drawing first")
        one = _sheet_of(session, sheet)
        loop = asyncio.get_event_loop()
        data = await loop.run_in_executor(_executor, _export_drawing, session, one, kind)
        suffix, media_type = DRAWING_EXPORTS[kind]
        name = session.get("name") or "Drawing"
        if session.get("sheets") and kind in ("dxf", "svg"):
            name = f"{one['number']} {one['title']}"
        name = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "-", name).strip(" .-") + suffix
        return Response(content=data, media_type=media_type,
                        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(name)}"})
    if kind not in FORMATS:
        raise HTTPException(status_code=400, detail=f"Unknown export format {kind!r}")
    loop = asyncio.get_event_loop()
    try:
        data = await loop.run_in_executor(_executor, _export, session, kind)
    except ExportError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    suffix, media_type = FORMATS[kind]
    stem = session.get("name") or "Part"
    name = stem + {"bom.csv": " BOM.csv", "features.csv": " features.csv"}.get(kind, suffix)
    return Response(content=data, media_type=media_type,
                    headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(name)}"})


def _export_drawing(session: dict, sheet: dict, kind: str) -> bytes:
    if kind == "svg":
        from .draw import drawing_svg
        return drawing_svg(sheet["doc"], sheet.get("paper")).encode("utf-8")
    if kind == "pdf":
        from .pdf import drawing_pdf, page
        sheets = session.get("sheets") or [sheet]
        return drawing_pdf([page(s["preview"], s.get("number", ""), s.get("title") or "") for s in sheets], title=session.get("name") or "Drawing")
    if kind == "zip":
        from .planset import set_files
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
            for name, data in set_files(session["set"]):
                archive.writestr(name, data)
        return out.getvalue()
    if session.get("dxf_path"):
        return Path(session["dxf_path"]).read_bytes()
    from .draw import write_dxf
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "sheet.dxf"
        write_dxf(sheet["doc"], path)
        return path.read_bytes()


def _export(session: dict, kind: str) -> bytes:
    from .export import ExportError, export_part as write
    if session.get("shape") is None:
        raise ExportError("There is no part yet — describe one to build it first")
    return write(kind, session["shape"], name=session.get("name") or "Part",
                 graph=session.get("graph"), features=session.get("features"),
                 feature_ids=session.get("feature_ids"), assembly=session.get("assembly"),
                 is_mesh=session.get("is_mesh", False),
                 originating_system="CADVERT" if session.get("design") else None)


@app.get("/face/{session_id}/{face_id}")
async def face_info(session_id: str, face_id: int):
    """What one face is and what it belongs to — shown when a face is clicked in the 3D view."""
    session = _sessions.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found or expired")
    from .viewmesh import face_summary
    info = face_summary(face_id, session.get("graph"), session.get("features"),
                        session.get("feature_ids"), session.get("assembly"),
                        session.get("units") or "mm")
    if info is None:
        raise HTTPException(status_code=404, detail=f"Face F{face_id} not found")
    return JSONResponse(info)


@app.get("/tools")
async def list_tools():
    """The geometry tools every provider gets, as name / description / JSON-schema parameters."""
    return JSONResponse([t["function"] for t in CADVERT_TOOLS])


@app.delete("/session/{session_id}")
async def delete_session(session_id: str):
    _sessions.pop(session_id, None)
    session_dir = UPLOAD_DIR / session_id
    shutil.rmtree(session_dir, ignore_errors=True)
    return {"ok": True}


# ── Tool execution ────────────────────────────────────────────────────────────

def _execute_tool(session: dict, tool_name: str, args: dict) -> dict:
    """Dispatch a tool call to the appropriate handler."""
    graph        = session.get("graph")
    features     = session.get("features") or []
    feature_ids  = session.get("feature_ids") or []
    shape        = session.get("shape")
    face_shape_map = session.get("face_shape_map") or {}
    units        = session.get("units", "mm")
    assembly     = session.get("assembly")

    if session.get("drawing") and tool_name in TOOL_NAMES | DESIGN_TOOL_NAMES | {SHOW_TOOL_NAME}:
        return {"error": "This is a 2D drawing; the part tools don't apply"
                         + (" — use make_drawing or make_drawing_set." if session.get("design") else ".")}
    if graph is None and tool_name in TOOL_NAMES | {SHOW_TOOL_NAME} and session.get("design"):
        return {"error": "Nothing has been built yet — call build_part or build_assembly first."}
    try:
        if tool_name == "get_feature":
            return _tool_get_feature(args.get("feature_id", ""), features, feature_ids, graph, units, assembly)
        elif tool_name == "get_face":
            return _tool_get_face(args.get("face_id", ""), graph, units, assembly)
        elif tool_name == "get_edge":
            return _tool_get_edge(args.get("edge_id", ""), graph, units)
        elif tool_name == "measure_distance":
            return _tool_measure(
                args.get("entity_a", ""), args.get("entity_b", ""),
                graph, shape, face_shape_map, features, feature_ids,
            )
        elif tool_name == "get_neighbors":
            return _tool_neighbors(args.get("face_id", ""), int(args.get("depth", 1)), graph, units)
        elif tool_name == "search_faces":
            return _tool_search(args, graph, units)
        elif tool_name == "get_component":
            return _tool_get_component(args.get("name", ""), session)
        elif tool_name == "compute_mass":
            return _tool_compute_mass(args, session)
        elif tool_name == SHOW_TOOL_NAME:
            return _tool_show(args, session)
        elif tool_name == BUILD_TOOL_NAME:
            return _tool_build(args, session)
        elif tool_name == ASSEMBLE_TOOL_NAME:
            return _tool_assemble(args, session)
        elif tool_name == DRAW_TOOL_NAME:
            return _tool_draw(args, session)
        elif tool_name == SET_TOOL_NAME:
            return _tool_draw_set(args, session)
        else:
            return {"error": f"Unknown tool: {tool_name}"}
    except Exception as exc:
        return {"error": f"Tool error: {exc}"}


def _tool_draw(args: dict, session: dict) -> dict:
    """make_drawing: draw from a recipe, write the DXF, read it back the way an uploaded DXF is
    read, and make it the session's drawing. The model gets the analysis and where each step
    drew (to check its work); the client gets the new drawing (``_part``), streamed as a
    ``part`` event. ``_images`` is pictures of it for the model, as PNG."""
    from collections import Counter

    from .build import RecipeError
    from .draw import build_drawing, drawing_preview, write_dxf
    from .dxf import load_dxf

    session_id = session.get("id")
    if not session.get("drawing") or not session_id:
        return {"error": "Drawings can only be made in a drawing session."}
    try:
        args = _revised(args, session, "steps")
        drawn = build_drawing(args)
    except RecipeError as exc:
        out = {"error": str(exc)}
        if exc.step:
            out["step"] = exc.step
        return out

    session_dir = UPLOAD_DIR / session_id
    session_dir.mkdir(parents=True, exist_ok=True)
    stem = file_stem(drawn.name, "Drawing")
    path = session_dir / f"{stem}.dxf"
    write_dxf(drawn.doc, path)
    try:
        analysis = load_dxf(path).to_text()
        preview = drawing_preview(drawn.doc)
        if drawn.sheet_box:
            preview["sheet"] = {"box": list(drawn.sheet_box), "mm": drawn.paper[0]}
    except Exception as exc:
        return {"error": f"The drawing was made but couldn't be read back: {exc}"}
    for old in session_dir.glob("*.dxf"):
        if old != path:
            old.unlink(missing_ok=True)

    counts = Counter(e.dxftype() for e in drawn.doc.modelspace())
    layers = [layer.dxf.name for layer in drawn.doc.layers if layer.dxf.name != "Defpoints"]
    summary = {"format": DRAWING_FORMAT, "units": drawn.units, "is_mesh": False,
               "entities": drawn.entity_count, "layers": len(layers), "features": dict(counts)}
    if drawn.scale:
        summary.update(scale=drawn.scale, sheet=drawn.sheet)
    version = int(session.get("version", 0)) + 1
    for key in [k for k in session if k not in ("id", "design", "drawing", "message_count")]:
        del session[key]
    session.update(
        name=drawn.name, recipe=args, version=version, hsd=analysis, tier0=analysis,
        graph=None, shape=None, is_mesh=False, format=DRAWING_FORMAT, units=drawn.units,
        summary=summary, dxf_path=str(path), preview=preview, paper=drawn.paper,
        drawing_doc=drawn.doc,
    )
    out = {
        "drawn":    True,
        "version":  version,
        "name":     drawn.name,
        "entities": drawn.entity_count,
        "warnings": drawn.warnings,
        "steps":    drawn.steps,
        "analysis": analysis,
        "_part":    _session_payload(session_id, session),
    }
    if drawn.scale:
        out.update(sheet=drawn.sheet, scale=drawn.scale)
    if drawn.moved:
        out["moved"] = ("To make room for dimensions and titles the views were moved apart from where the recipe "
                        f"puts them: {'; '.join(drawn.moved)}. Keep the recipe's own coordinates: this is done every time.")
    try:
        from .raster import drawing_png
        out["_images"] = [drawing_png(preview, 2000 if drawn.paper and max(drawn.paper) > 432 else 1500)]
    except Exception as exc:          # the model still has the numbers to go by
        print(f"No picture of the drawing: {exc}", file=sys.stderr)
    return out


# Pictures of a set's sheets the model is sent at once; it asks for more with "show".
MAX_SET_PICTURES = 8


def _tool_draw_set(args: dict, session: dict) -> dict:
    """make_drawing_set: draw many sheets from one recipe. The model gets what each sheet holds,
    and a picture of every sheet that is new or looks different from before."""
    from .build import RecipeError
    from .draw import drawing_preview
    from .planset import build_set

    session_id = session.get("id")
    if not session.get("design") or not session.get("drawing") or not session_id:
        return {"error": "Drawings can only be made in a drawing session."}
    asked = args.get("show") if isinstance(args, dict) else None
    if asked is not None:
        if not isinstance(asked, list) or not all(isinstance(n, str) for n in asked):
            return {"error": "\"show\" is a list of sheet numbers, e.g. [\"A-101\"]"}
        args = {k: v for k, v in args.items() if k != "show"}
        if not set(args) - {"update"}:
            return _show_sheets(asked, session)
    try:
        recipe = _revised(args, session, "sheets")
        drawn = build_set(recipe)
    except RecipeError as exc:
        return {"error": str(exc)}

    before = {s["number"]: s["preview"] for s in session.get("sheets") or []}
    sheets = []
    for s in drawn.sheets:
        d = s.drawing
        preview = drawing_preview(d.doc)
        if d.sheet_box:
            preview["sheet"] = {"box": list(d.sheet_box), "mm": d.paper[0]}
        sheets.append({"number": s.number, "title": s.title, "size": s.size, "scale": s.scale, "doc": d.doc,
                       "paper": d.paper, "preview": preview, "warnings": d.warnings, "entities": d.entity_count})
    analysis = "\n\n".join(f"SHEET {s['number']}: {s['title']} ({_paper(s)})\n{_sheet_text(s)}" for s in sheets)
    short = "\n".join(f"{s['number']}: {s['title']} ({_paper(s)}, {s['entities']} entities)" for s in sheets)

    version = int(session.get("version", 0)) + 1
    for key in [k for k in session if k not in ("id", "design", "drawing", "message_count")]:
        del session[key]
    session.update(
        name=drawn.name, recipe=recipe, version=version, hsd=analysis, tier0=short, graph=None, shape=None,
        is_mesh=False, format=DRAWING_FORMAT, units=drawn.units, sheets=sheets, set=drawn,
        preview=sheets[0]["preview"], drawing_doc=sheets[0]["doc"], paper=sheets[0]["paper"],
        summary={"format": DRAWING_FORMAT, "units": drawn.units, "is_mesh": False, "sheets": len(sheets),
                 "entities": sum(s["entities"] for s in sheets)},
    )
    out = {
        "drawn":    True,
        "version":  version,
        "name":     drawn.name,
        "warnings": drawn.warnings,
        "sheets":   [{k: s[k] for k in ("number", "title", "size", "scale", "entities", "warnings")} for s in sheets],
        "_part":    _session_payload(session_id, session),
    }
    changed = [s for s in sheets if before.get(s["number"]) != s["preview"]]
    if asked:                             # those first, then the others that changed
        changed = [s for s in sheets if s["number"] in asked] + [s for s in changed if s["number"] not in asked]
    return out | _sheet_pictures(changed)


def _show_sheets(numbers: list[str], session: dict) -> dict:
    """A call with nothing but a "show" looks at sheets of the current set without drawing it again."""
    sheets = {s["number"]: s for s in session.get("sheets") or []}
    if not sheets:
        return {"error": "There is no set of drawings to look at yet."}
    if missing := [n for n in numbers if n not in sheets]:
        return {"error": f"no sheet {', '.join(missing)}; there is {', '.join(sheets)}"}
    return _sheet_pictures([sheets[n] for n in dict.fromkeys(numbers)])


def _sheet_pictures(sheets: list[dict]) -> dict:
    """Pictures of as many of these as are sent at once, and which ones they are."""
    try:
        from .raster import drawing_png
        out = {"pictures": [s["number"] for s in sheets[:MAX_SET_PICTURES]],
               "_images": [drawing_png(s["preview"], 1500) for s in sheets[:MAX_SET_PICTURES]]}
    except Exception as exc:              # the model still has the numbers to go by
        print(f"No pictures of the set: {exc}", file=sys.stderr)
        return {}
    if left := [s["number"] for s in sheets[MAX_SET_PICTURES:]]:
        out["not_pictured"] = left        # it may ask for them with "show"
    return out


def _paper(sheet: dict) -> str:
    """"A3 at 1:50"; a cover or a sheet of tables has no scale."""
    return " at ".join(v for v in (sheet["size"], sheet["scale"]) if v)


def _sheet_text(sheet: dict) -> str:
    """What a sheet says, as text, for the full analysis."""
    texts = (e.plain_text() if e.dxftype() == "MTEXT" else e.dxf.text
             for e in sheet["doc"].modelspace().query("TEXT MTEXT"))
    return "\n".join(line for line in (" ".join(text.split()) for text in texts) if line)


def _tool_build(args: dict, session: dict) -> dict:
    """build_part: make the part from a recipe, analyse it like an upload, and make it the
    session's part. The model gets the analysis (to check its work); the client gets the new
    part (``_part``), streamed as a ``part`` event."""
    if not session.get("design") or session.get("drawing") or not session.get("id"):
        return {"error": "Parts can only be built in a design session."}
    return _cut_open(args, session) or _make_part("part", args, session, "steps")


def _tool_assemble(args: dict, session: dict) -> dict:
    """build_assembly: the same for several parts put together."""
    if not session.get("design") or session.get("drawing") or not session.get("id"):
        return {"error": "Assemblies can only be built in a design session."}
    return _cut_open(args, session) or _make_part("assembly", args, session, "parts")


def _revised(args: dict, session: dict, has: str) -> dict:
    """The recipe a call asks for: with ``"update": true``, the session's own with the changes the
    call says, if it is one of the same kind, which has the field *has*."""
    from .revise import revise
    current = session.get("recipe")
    return revise(current if isinstance(current, dict) and has in current else None, args)


def _cut_open(args: dict, session: dict) -> dict | None:
    """A call with nothing but a "cut" or a "look" shows the current part without building it again."""
    if not isinstance(args, dict) or not {"cut", "look"} & set(args) or set(args) - {"cut", "look", "update"}:
        return None
    if not session.get("step_path"):
        return {"error": "There is nothing to look at yet: build something first."}
    try:
        recipe = session.get("recipe") or {}
        seen = _read_cut(args.get("cut"), recipe), _read_look(args.get("look"), recipe)
        return {**{k: args[k] for k in ("cut", "look") if k in args}, "_images": [_part_picture(session, *seen)]}
    except ValueError as exc:
        return {"error": str(exc)}


def _read_cut(cut, recipe: dict) -> tuple[str, float] | None:
    """Where to cut the picture open, in millimetres: {"x": 30} is square to X, through X = 30."""
    if cut is None:
        return None
    axis, where = next(iter(cut.items())) if isinstance(cut, dict) and len(cut) == 1 else (None, None)
    if (axis not in ("x", "y", "z") or not isinstance(where, (int, float)) or isinstance(where, bool)
            or not math.isfinite(where)):
        raise ValueError("\"cut\" names one axis and where on it to cut, e.g. {\"x\": 30}")
    return axis, where * (25.4 if recipe.get("units") == "in" else 1.0)


def _read_look(look, recipe: dict) -> dict | None:
    """A view the model asks for, with its lengths in millimetres."""
    if look is None:
        return None
    scale = 25.4 if recipe.get("units") == "in" else 1.0

    def point(value) -> bool:
        return isinstance(value, list) and len(value) == 3 and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in value)

    if not isinstance(look, dict) or not look or set(look) - {"from", "at", "size"}:
        raise ValueError("\"look\" takes \"from\", \"at\" and \"size\", e.g. {\"from\": \"-y\", \"at\": [10, 0, 5], \"size\": 30}")
    out = {}
    if look.get("from") is not None:
        side = look["from"]
        if isinstance(side, str) and re.fullmatch(r"[+-]?[xyz]", side.strip().lower()):
            side = side.strip().lower()
            side = [(-1 if side[0] == "-" else 1) * (axis == side[-1]) for axis in "xyz"]
        if not point(side) or not any(side):
            raise ValueError("the \"from\" of a look is the side the eye is on: \"+x\", \"-x\", \"+y\", \"-y\", \"+z\", \"-z\" or [x, y, z]")
        out["from"] = side
    if (at := look.get("at")) is not None:
        if not point(at) and not (isinstance(at, str) and at.strip()):
            raise ValueError("the \"at\" of a look is a point [x, y, z] or the name of a part")
        out["at"] = at if isinstance(at, str) else [v * scale for v in at]
    if (size := look.get("size")) is not None:
        if not isinstance(size, (int, float)) or isinstance(size, bool) or not 0 < size < 1e6:
            raise ValueError("the \"size\" of a look is how many millimetres it shows, e.g. 30")
        out["size"] = size * scale
    return out


def _part_picture(session: dict, cut: tuple[str, float] | None, look: dict | None = None) -> bytes:
    from .picture import part_png
    mesh = UPLOAD_DIR / session["id"] / "view.mesh"
    if not mesh.is_file():
        _write_view_mesh(session, mesh)
    return part_png(mesh.read_bytes(), cut=cut, look=look)


def _make_part(kind: str, args: dict, session: dict, has: str) -> dict:
    """Have the recipe in *args* built as a STEP file, read it back and analyse it like an upload,
    and make it the session's part."""
    from .build import RecipeError

    session_id = session["id"]
    session_dir = UPLOAD_DIR / session_id
    session_dir.mkdir(parents=True, exist_ok=True)
    try:
        recipe = _revised({k: v for k, v in args.items() if k not in ("cut", "look")}, session, has)
        cut, look = _read_cut(args.get("cut"), recipe), _read_look(args.get("look"), recipe)
    except ValueError as exc:             # a RecipeError is one
        return {"error": str(exc)}
    try:
        built = _worker.build(kind, recipe, session_dir)
    except RecipeError as exc:
        return {"error": str(exc), **({"step": exc.step} if exc.step else {})}
    path, name, facts = Path(built["path"]), built["name"], built["facts"]
    try:
        result = _run_pipeline(path, session_dir, render=False)
    except Exception as exc:
        return {"error": f"The part was built but couldn't be analysed: {exc}"}
    for old in session_dir.glob("*.step"):
        if old != path:
            old.unlink(missing_ok=True)
    # The 3D view's mesh was of the old part.
    (session_dir / "view.mesh").unlink(missing_ok=True)

    version = int(session.get("version", 0)) + 1
    result["format"] = DESIGN_FORMAT
    # The schema is OpenCascade's own writer's, not something the user chose: leave it off the card.
    result["summary"] = {k: v for k, v in result.get("summary", {}).items() if k != "schema"}
    result["summary"]["format"] = DESIGN_FORMAT
    for key in [k for k in session if k not in ("id", "design", "message_count")]:
        del session[key]
    session.update(result, name=name, recipe=recipe, version=version, step_path=str(path),
                   part_looks={p["name"]: {k: p.get(k) for k in ("color", "material")} for p in facts.get("parts", ())})

    out = {"built": True, "version": version, "name": name}
    if kind == "assembly":
        out["parts"] = [{"name": p["name"], "quantity": p["quantity"]} for p in facts["parts"]]
        out["placed"] = facts["components"][:60]
        if len(facts["components"]) > 60:
            out["placed_in_all"] = len(facts["components"])
    else:
        out["volume_mm3"] = round(facts["volume"], 3)
    out |= {"warnings": built["warnings"], "analysis": session.get("tier0") or "",
            "_part": _session_payload(session_id, session)}
    try:
        out["_images"] = [_part_picture(session, cut, look)]
    except ValueError as exc:         # a look at a part that isn't there
        out["warnings"] = [*out["warnings"], f"The look you asked for was left out: {exc}"]
        out["_images"] = [_part_picture(session, cut)]
    except Exception as exc:          # the model still has the numbers to go by
        print(f"No picture of the part: {exc}", file=sys.stderr)
    return out


def _edge_length(edge) -> float | None:
    """Edge length from its curve geometry (lines: length, circles: arc_length)."""
    g = edge.geometry or {}
    v = g.get("length", g.get("arc_length"))
    try:
        return round(float(v), 4) if v is not None else None
    except (TypeError, ValueError):
        return None


def _face_edge_convexity(face, edge_by_id) -> list[str]:
    """Faces have no convexity of their own — summarise their boundary edges."""
    return sorted({edge_by_id[e].convexity for e in face.edge_ids if e in edge_by_id})


def _component_of(assembly, face_ids) -> dict:
    """``{"component": name}`` when the file has a product tree, else nothing.

    Answering "which part is this hole in" is most of what makes an assembly legible.
    """
    if not assembly:
        return {}
    owner = assembly.owner_of_faces(face_ids or ())
    if owner is None:
        return {}
    out = {"component": owner.name}
    if owner.path:
        out["component_path"] = owner.location
    return out


def _tool_get_component(name: str, session: dict) -> dict:
    assembly = session.get("assembly")
    if not assembly:
        return {"error": "This file has no assembly structure (single part, or a format without one)."}
    q = (name or "").strip().lower()
    if not q:
        return {"error": "Provide a component name."}
    rows = [r for r in assembly.bill_of_materials() if q in r["name"].lower()]
    if not rows:
        return {
            "error": f"No component matching '{name}'",
            "available": [r["name"] for r in assembly.bill_of_materials()[:40]],
        }

    features = session.get("features") or []
    feature_ids = session.get("feature_ids") or []
    out = []
    for row in rows:
        insts = [i for i in assembly.instances if i.name == row["name"]]
        first = insts[0]
        feats = []
        for fid, feat in zip(feature_ids, features):
            owner = assembly.owner_of_faces(getattr(feat, "face_ids", ()) or ())
            if owner is not None and owner.name == row["name"]:
                feats.append(f"{fid}:{feat.feature_type}")
        out.append({
            "name": row["name"],
            "quantity": row["quantity"],
            "faces_each": row["faces_each"],
            "volume_each_mm3": round(row["volume_each"], 3),
            "bbox_each": first.bbox,
            "fitted_in": row["locations"][:6],
            "face_ids_first_instance": [f"F{f}" for f in first.face_ids[:60]],
            "features_in_this_part": feats[:40],
            "feature_count": len(feats),
        })
    return {"matches": len(out), "components": out, "units": session.get("units", "mm")}


def _tool_compute_mass(args: dict, session: dict) -> dict:
    assembly = session.get("assembly")
    if not assembly:
        return {"error": "This file has no assembly structure; per-part mass is unavailable."}
    try:
        density = float(args.get("density_g_cm3") or 7.85)
    except (TypeError, ValueError):
        density = 7.85
    if density <= 0:
        return {"error": "density_g_cm3 must be positive"}
    name_filter = args.get("name_filter") or None

    density_mm3 = density / 1000.0
    rows, total, qty = [], 0.0, 0
    for row in assembly.bill_of_materials():
        if name_filter and name_filter.lower() not in row["name"].lower():
            continue
        each = row["volume_each"] * density_mm3
        tot = each * row["quantity"]
        total += tot
        qty += row["quantity"]
        rows.append({
            "name": row["name"], "quantity": row["quantity"],
            "volume_each_mm3": round(row["volume_each"], 3),
            "mass_each_g": round(each, 4), "mass_total_g": round(tot, 3),
        })
    if not rows:
        return {"error": f"No parts matching '{name_filter}'"}
    return {
        "density_g_cm3": density, "filter": name_filter,
        "part_types": len(rows), "total_parts": qty,
        "total_mass_g": round(total, 3),
        "total_mass_kg": round(total / 1000.0, 5),
        "total_mass_oz": round(total / 28.349523125, 4),
        "total_mass_lb": round(total / 453.59237, 5),
        "parts": rows,
        "assumptions": [
            f"density {density} g/cm³ applied to every matched part",
            "volumes are of the modelled solid; unmodelled threads make fastener mass slightly high",
        ],
    }


def _tool_show(args: dict, session: dict) -> dict:
    """Resolve what the model wants shown to face IDs. The faces go to the app under
    "_highlight" (the stream loops pop it); the model only hears what was found."""
    graph = session.get("graph")
    if not graph:
        return {"error": "No B-REP graph available"}
    targets = args.get("targets") or []
    if isinstance(targets, str):
        targets = [targets]
    faces: set[int] = set()
    shown, not_found = [], []
    for t in [str(t).strip() for t in targets[:50] if str(t).strip()]:
        found = _faces_of_target(t, session)
        (shown if found else not_found).append(t)
        faces |= found
    if not faces:
        return {
            "error": "Nothing matched. Use face IDs (F12), edge IDs (E5), feature IDs (hole_3), "
                     "a feature type (fillet) or a component name.",
            "not_found": not_found,
        }
    label = " ".join(str(args.get("label") or "").split())[:80] or ", ".join(shown)[:80]
    out: dict = {"shown": shown, "faces": len(faces)}
    if not_found:
        out["not_found"] = not_found
    out["_highlight"] = {"faces": sorted(faces), "label": label}
    return out


def _faces_of_target(target: str, session: dict) -> set[int]:
    """The faces one show_in_viewer target names: a face, an edge, a feature, every feature of
    a type, or a component (all its instances). Empty if it names nothing."""
    graph = session["graph"]
    features = session.get("features") or []
    feature_ids = session.get("feature_ids") or []
    assembly = session.get("assembly")

    if re.fullmatch(r"[Ff]?\d+", target):
        fid = _parse_fid(target)
        return {fid} if any(f.id == fid for f in graph.faces) else set()
    if re.fullmatch(r"[Ee]\d+", target):
        eid = _parse_eid(target)
        edge = next((e for e in graph.edges if e.id == eid), None)
        return set(edge.face_ids) if edge else set()
    for fid, feat in zip(feature_ids, features):
        if fid == target:
            return set(feat.face_ids)

    kind = re.sub(r"[\s-]+", "_", target.upper())
    kinds = {kind, kind.removesuffix("S"), kind.removesuffix("ES")}     # fillets, bosses
    of_type = [f for f in features if f.feature_type in kinds]
    if not of_type and kinds & {"HOLE", "HOLES"}:
        of_type = [f for f in features if f.feature_type.endswith("HOLE")]
    if of_type:
        return {fid for f in of_type for fid in f.face_ids}

    if assembly:
        q = target.lower()
        names = {i.name for i in assembly.instances}
        exact = {n for n in names if n.lower() == q}
        matched = exact or {n for n in names if q in n.lower()}
        return {fid for i in assembly.instances if i.name in matched for fid in i.face_ids}
    return set()


def _parse_fid(s: str) -> int:
    return int(str(s).lstrip("Ff"))

def _parse_eid(s: str) -> int:
    return int(str(s).lstrip("Ee"))


_FACES_TOLD = 24


def _tool_get_feature(feature_id, features, feature_ids, graph, units, assembly=None) -> dict:
    if not features:
        return {"error": "No features available for this part"}

    feat = None
    for fid, f in zip(feature_ids, features):
        if fid == feature_id:
            feat = f
            break

    if feat is None:
        return {
            "error": f"Feature '{feature_id}' not found",
            "available_ids": feature_ids[:30],
        }

    result: dict = {
        "id":         feature_id,
        "type":       feat.feature_type,
        "parameters": feat.parameters,
        "confidence": feat.confidence,
        "face_ids":   [f"F{x}" for x in feat.face_ids],
        "edge_ids":   [f"E{x}" for x in feat.edge_ids],
    }
    if feat.standard_match:
        result["standard_match"] = feat.standard_match
    if feat.notes:
        result["notes"] = feat.notes

    if graph:
        face_by_id = {f.id: f for f in graph.faces}
        edge_by_id = {e.id: e for e in graph.edges}

        # A thread or a row of gear teeth has thousands of control points, which tell a reader nothing.
        def outline(geometry: dict) -> dict:
            return geometry if len(json.dumps(geometry, default=str)) < 1500 else {"type": geometry.get("type")}

        result["faces"] = []
        if len(feat.face_ids) > _FACES_TOLD:
            result["faces_left_out"] = len(feat.face_ids) - _FACES_TOLD
        for fid in feat.face_ids[:_FACES_TOLD]:
            face = face_by_id.get(fid)
            if face:
                result["faces"].append({
                    "id":             f"F{fid}",
                    "geometry":       outline(face.geometry),
                    "area":           round(face.area, 4),
                    "edge_convexity": _face_edge_convexity(face, edge_by_id),
                })

        result["edges"] = []
        for eid in feat.edge_ids[:12]:
            edge = edge_by_id.get(eid)
            if edge:
                result["edges"].append({
                    "id":            f"E{eid}",
                    "geometry":      outline(edge.geometry),
                    "length":        _edge_length(edge),
                    "connects":      [f"F{x}" for x in edge.face_ids],
                    "dihedral_angle": round(edge.dihedral_angle, 3) if edge.dihedral_angle else None,
                })

    result["units"] = units

    result.update(_component_of(assembly, feat.face_ids))

    return result


def _tool_get_face(face_id, graph, units, assembly=None) -> dict:
    if not graph:
        return {"error": "No B-REP graph available"}
    try:
        fid = _parse_fid(face_id)
    except (ValueError, TypeError):
        return {"error": f"Invalid face ID: {face_id}"}

    face_by_id = {f.id: f for f in graph.faces}
    face = face_by_id.get(fid)
    if not face:
        return {"error": f"Face F{fid} not found (total: {len(graph.faces)})"}

    edge_by_id = {e.id: e for e in graph.edges}
    edges = []
    for eid in face.edge_ids:
        edge = edge_by_id.get(eid)
        if edge:
            other = [f"F{x}" for x in edge.face_ids if x != fid]
            edges.append({
                "id":            f"E{eid}",
                "geometry":      edge.geometry,
                "length":        _edge_length(edge),
                "connects_to":   other,
                "dihedral_angle": round(edge.dihedral_angle, 3) if edge.dihedral_angle else None,
                "convexity":     edge.convexity,
            })

    return {
        "id":        f"F{fid}",
        "geometry":  face.geometry,
        "area":      round(face.area, 4),
        "edge_convexity": _face_edge_convexity(face, edge_by_id),
        "edges":     edges,
        "units":     units,
        **_component_of(assembly, [fid]),
    }


def _tool_get_edge(edge_id, graph, units) -> dict:
    if not graph:
        return {"error": "No B-REP graph available"}
    try:
        eid = _parse_eid(edge_id)
    except (ValueError, TypeError):
        return {"error": f"Invalid edge ID: {edge_id}"}

    edge_by_id = {e.id: e for e in graph.edges}
    edge = edge_by_id.get(eid)
    if not edge:
        return {"error": f"Edge E{eid} not found"}

    return {
        "id":            f"E{eid}",
        "geometry":      edge.geometry,
        "length":        _edge_length(edge),
        "connects":      [f"F{x}" for x in edge.face_ids],
        "dihedral_angle": round(edge.dihedral_angle, 3) if edge.dihedral_angle else None,
        "convexity":     edge.convexity,
        "units":         units,
    }


def _tool_measure(entity_a, entity_b, graph, shape, face_shape_map, features, feature_ids) -> dict:
    if shape is None:
        return {"error": "OCC shape not available for distance measurement"}

    def resolve(entity_str: str):
        entity_str = str(entity_str).strip()

        # Point "x,y,z"
        if "," in entity_str and not entity_str.upper().startswith("F"):
            try:
                coords = [float(x.strip()) for x in entity_str.split(",")]
                if len(coords) == 3:
                    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
                    from OCP.gp import gp_Pnt
                    return BRepBuilderAPI_MakeVertex(gp_Pnt(*coords)).Vertex()
            except ValueError:
                pass

        # Feature ID → first face of that feature
        if features and feature_ids:
            for fid, feat in zip(feature_ids, features):
                if fid == entity_str and feat.face_ids:
                    occ_face = face_shape_map.get(feat.face_ids[0])
                    if occ_face is not None:
                        return occ_face

        # Face ID "F12" or "12"
        try:
            fid = _parse_fid(entity_str)
            occ_face = face_shape_map.get(fid)
            if occ_face is not None:
                return occ_face
        except (ValueError, TypeError):
            pass

        return None

    shape_a = resolve(entity_a)
    shape_b = resolve(entity_b)

    if shape_a is None:
        return {"error": f"Cannot resolve entity: {entity_a}"}
    if shape_b is None:
        return {"error": f"Cannot resolve entity: {entity_b}"}

    try:
        from OCP.BRepExtrema import BRepExtrema_DistShapeShape
        calc = BRepExtrema_DistShapeShape(shape_a, shape_b)
        calc.Perform()
        if calc.IsDone():
            p1 = calc.PointOnShape1(1)
            p2 = calc.PointOnShape2(1)
            return {
                "distance":    round(calc.Value(), 4),
                "point_on_a":  (round(p1.X(), 3), round(p1.Y(), 3), round(p1.Z(), 3)),
                "point_on_b":  (round(p2.X(), 3), round(p2.Y(), 3), round(p2.Z(), 3)),
                "entity_a":    entity_a,
                "entity_b":    entity_b,
            }
        return {"error": "BRepExtrema did not converge"}
    except Exception as exc:
        return {"error": f"Distance computation failed: {exc}"}


def _tool_neighbors(face_id, depth, graph, units) -> dict:
    if not graph:
        return {"error": "No B-REP graph available"}
    try:
        start = _parse_fid(face_id)
    except (ValueError, TypeError):
        return {"error": f"Invalid face ID: {face_id}"}

    face_by_id = {f.id: f for f in graph.faces}
    edge_by_id = {e.id: e for e in graph.edges}

    if start not in face_by_id:
        return {"error": f"Face F{start} not found"}

    visited  = {start}
    frontier = {start}
    results  = []

    for _ in range(max(1, min(depth, 3))):  # cap depth at 3
        new_frontier: set[int] = set()
        for fid in frontier:
            face = face_by_id.get(fid)
            if not face:
                continue
            for eid in face.edge_ids:
                edge = edge_by_id.get(eid)
                if not edge:
                    continue
                for nfid in edge.face_ids:
                    if nfid not in visited:
                        visited.add(nfid)
                        new_frontier.add(nfid)
                        nbr = face_by_id.get(nfid)
                        if nbr and len(results) < 30:
                            results.append({
                                "id":             f"F{nfid}",
                                "geometry":       nbr.geometry,
                                "area":           round(nbr.area, 4),
                                "convexity":      edge.convexity,
                                "via_edge":       f"E{eid}",
                                "dihedral_angle": round(edge.dihedral_angle, 3) if edge.dihedral_angle else None,
                            })
        frontier = new_frontier
        if not frontier:
            break

    return {
        "center":    f"F{start}",
        "depth":     depth,
        "count":     len(results),
        "neighbors": results,
        "units":     units,
    }


def _tool_search(args: dict, graph, units) -> dict:
    if not graph:
        return {"error": "No B-REP graph available"}

    stype    = (args.get("surface_type") or "").lower()
    rmin     = args.get("radius_min")
    rmax     = args.get("radius_max")
    amin     = args.get("area_min")
    amax     = args.get("area_max")

    matches = []
    for face in graph.faces:
        g = face.geometry
        t = g.get("type", "").lower()

        if stype and t != stype:
            continue
        if amin is not None and face.area < amin:
            continue
        if amax is not None and face.area > amax:
            continue

        r = g.get("radius") or g.get("minor_radius")
        if rmin is not None and (r is None or r < rmin):
            continue
        if rmax is not None and (r is None or r > rmax):
            continue

        matches.append({
            "id":   f"F{face.id}",
            "type": t,
            "area": round(face.area, 4),
            "key":  _compact_geom(g),
        })

    return {
        "query":  args,
        "count":  len(matches),
        "faces":  matches[:50],
        "units":  units,
    }


def _compact_geom(g: dict) -> str:
    t = g.get("type", "")
    if t == "CYLINDER":
        return f"r={g.get('radius', 0):.3f}"
    if t == "PLANE":
        n = g.get("normal", [0, 0, 0])
        return f"n=({n[0]:.2f},{n[1]:.2f},{n[2]:.2f})"
    if t == "TORUS":
        return f"R={g.get('major_radius', 0):.3f} r={g.get('minor_radius', 0):.3f}"
    if t == "CONE":
        return f"angle={g.get('half_angle', 0):.1f}°"
    return ""


# ── Pipeline runner ───────────────────────────────────────────────────────────

# How many of each thing (dimensions, texts, circles) of an opened drawing the model is told about.
DRAWING_LIST_LIMIT = 300


def _open_drawing(input_path: Path, name: str) -> dict:
    """The session for a DXF the user opened: shown and saved like a drawing made here, and
    the model answers questions about it."""
    from .draw import drawing_preview
    from .dxf import analyze_dxf, read_dxf
    from .ingest import IngestError

    try:
        doc = read_dxf(input_path)
    except IngestError:
        raise ValueError("This DXF can't be read. It may be damaged, or not really a DXF file.")
    analysis = analyze_dxf(doc, input_path)
    analysis.source_path = Path(name)
    preview = drawing_preview(doc)
    if not preview["strokes"] and not preview["fills"]:
        raise ValueError("This DXF has nothing to show in 2D. If it holds a 3D solid, export it as STEP instead.")
    # The file's own word on units: a view of numbers without any shouldn't call them mm.
    preview["units"] = {"unitless": "units", "inch": "in", "feet": "ft"}.get(analysis.units, analysis.units)
    return {
        "drawing":     True,
        "hsd":         analysis.to_text(),
        "tier0":       analysis.to_text(limit=DRAWING_LIST_LIMIT),
        "format":      "DXF",
        "is_mesh":     False,
        "units":       analysis.units,
        "summary":     {"format": "DXF", "units": analysis.units, "is_mesh": False,
                        "entities": len(analysis.entities),
                        "layers": len([name for name in analysis.layers if name != "Defpoints"]),
                        "features": analysis.counts},
        "dxf_path":    str(input_path),
        "drawing_doc": doc,
        "preview":     preview,
    }


def _run_pipeline(input_path: Path, session_dir: Path, render: bool = True) -> dict:
    from .ingest import load_step, IngestError

    try:
        shape, body_count, metadata = load_step(input_path)
    except IngestError as exc:
        raise ValueError(str(exc))

    graph = features = spatial = validation_text = None
    feature_ids: list[str] = []

    if not metadata.is_mesh:
        from .topology import build_topology
        graph = build_topology(shape, body_count)

        # Skip validation for large assemblies — O(faces²) is too slow above ~200
        if len(graph.faces) <= 200:
            try:
                from .validate import validate_extraction, format_validation_report
                val = validate_extraction(shape, graph)
                validation_text = format_validation_report(val)
            except Exception:
                pass

        try:
            from .features import detect_features
            features = detect_features(graph)
        except Exception:
            pass

        if features:
            from .document import assign_feature_ids
            feature_ids = assign_feature_ids(features)
            try:
                from .spatial import compute_spatial_relationships
                spatial = compute_spatial_relationships(graph, features, shape=shape)
            except Exception:
                pass

    # Render views in subprocess (avoids macOS NSWindow crash)
    # A design session skips them: the part changes with every build, and the app shows it in 3D.
    image_paths: list[str] = []
    if render:
        try:
            render_dir = session_dir / "views"
            image_paths = _render_subprocess(shape, render_dir, (900, 675), input_path.stem)
        except Exception:
            pass

    # Mesh global properties
    mesh_info = None
    if metadata.is_mesh:
        mesh_info = _compute_mesh_info(metadata, shape)

    # Build face → OCC shape map for tool calls (1-based, matches topology.py)
    face_shape_map: dict[int, object] = {}
    if not metadata.is_mesh and graph is not None:
        face_shape_map = _build_face_shape_map(shape)

    # Tier 0 — compact executive summary (goes in LLM system prompt)
    from .document import render_tier0
    tier0 = render_tier0(
        graph, input_path,
        feature_ids=feature_ids,
        features=features,
        spatial=spatial,
        units=metadata.units,
        gdt_annotations=metadata.gdt_annotations or None,
        mesh_info=mesh_info,
        validation_report=validation_text,
        metadata=metadata,
    )

    # Tier 2 — full HSD document (stored server-side, available via hsd field)
    from .document import render_document
    hsd = render_document(
        graph, input_path,
        features=features,
        spatial=spatial,
        rendered_views=[Path(p) for p in image_paths] if image_paths else None,
        validation_report=validation_text,
        units=metadata.units,
        gdt_annotations=metadata.gdt_annotations or None,
        mesh_info=mesh_info,
        metadata=metadata,
    )

    summary = _build_summary(graph, features, metadata, body_count)

    return {
        "hsd":            hsd,
        "tier0":          tier0,
        "graph":          graph,
        "features":       features,
        "feature_ids":    feature_ids,
        "spatial":        spatial,
        "shape":          shape,
        "face_shape_map": face_shape_map,
        "assembly":       metadata.assembly,
        "image_paths":    image_paths,
        "format":         metadata.source_format,
        "is_mesh":        metadata.is_mesh,
        "units":          metadata.units,
        "summary":        summary,
    }


def _build_face_shape_map(shape) -> dict:
    """Map face ID (1-based, matching topology.py) → TopoDS_Face."""
    from OCP.TopTools import TopTools_IndexedMapOfShape
    from OCP.TopAbs  import TopAbs_FACE
    from OCP.TopExp  import TopExp
    from OCP.TopoDS  import TopoDS

    face_imap = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, TopAbs_FACE, face_imap)
    result = {}
    for fid in range(1, face_imap.Extent() + 1):
        result[fid] = TopoDS.Face_s(face_imap.FindKey(fid))
    return result


def _render_subprocess(shape, output_dir: Path, image_size: tuple, stem: str) -> list[str]:
    """Render VTK views in a subprocess to avoid macOS NSWindow crash."""
    import subprocess, sys, os, tempfile
    from OCP.BRepTools import BRepTools

    with tempfile.NamedTemporaryFile(suffix=".brep", delete=False) as f:
        brep_path = f.name
    try:
        BRepTools.Write_s(shape, brep_path)
        src_dir = str(Path(__file__).parent.parent)
        script = f"""
import os, sys
os.environ["VTK_DEFAULT_RENDER_WINDOW_OFFSCREEN"] = "1"
sys.path.insert(0, {repr(src_dir)})
from OCP.BRep import BRep_Builder
from OCP.BRepTools import BRepTools
from OCP.TopoDS import TopoDS_Shape
from cadvert.renderer import render_shape
builder = BRep_Builder()
shape = TopoDS_Shape()
BRepTools.Read_s(shape, {repr(brep_path)}, builder)
paths = render_shape(shape, {repr(str(output_dir))}, image_size={image_size!r}, stem={repr(stem)})
for p in paths:
    print(p)
"""
        # UTF-8 both ways, whatever the system code page: the paths printed back can hold any
        # user name. On Windows, CREATE_NO_WINDOW keeps a console from flashing up.
        result = subprocess.run(
            [sys.executable, "-X", "utf8", "-c", script],
            capture_output=True, encoding="utf-8", timeout=120, stdin=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if result.returncode == 0:
            return [p for p in result.stdout.strip().splitlines() if p]
        return []
    finally:
        try:
            os.unlink(brep_path)
        except OSError:
            pass


def _compute_mesh_info(metadata, shape) -> dict:
    info = {
        "format":         metadata.source_format,
        "triangle_count": metadata.triangle_count,
        "units":          metadata.units,
    }
    try:
        info["volume"] = volume_properties(shape).Mass()
        info["surface_area"] = surface_area(shape)
        if bbox := extent(shape):
            info["bbox"] = bbox
    except Exception:
        pass
    return info


def _build_summary(graph, features, metadata, body_count: int) -> dict:
    s: dict = {
        "format":  metadata.source_format,
        "schema":  metadata.schema,
        "units":   metadata.units,
        "is_mesh": metadata.is_mesh,
    }
    if metadata.is_mesh:
        s["triangles"] = metadata.triangle_count
    else:
        if graph:
            s["faces"]  = len(graph.faces)
            s["edges"]  = len(graph.edges)
            s["bodies"] = body_count
        if features:
            from collections import Counter
            s["features"] = dict(Counter(f.feature_type for f in features))
        if metadata.gdt_annotations:
            s["gdt_count"] = len(metadata.gdt_annotations)
        assembly = getattr(metadata, "assembly", None)
        if assembly and assembly.instance_count > 1:
            s["components"] = assembly.instance_count
            s["parts"] = assembly.part_count
    return s


# ── Dev server entry point ────────────────────────────────────────────────────

def run():
    import uvicorn
    uvicorn.run("cadvert.server:app", host="0.0.0.0", port=8000, reload=False)


if __name__ == "__main__":
    run()
