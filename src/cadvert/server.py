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
import json
import mimetypes
import os
import re
import shutil
import sys
import tempfile
import time
import uuid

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
from datetime import date
from pathlib import Path
from typing import Any, Optional
from urllib.parse import quote

from fastapi import FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .drafting import SYMBOLS
from .utils import file_stem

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
_RECIPE_GUIDE = """\
Build, or rebuild, the part from a recipe: an ordered list of steps that add material, cut it \
away or finish edges. Always send the WHOLE recipe — it replaces the previous part. Returns the \
analysis of what was built (size, faces, detected features, warnings) or the step that failed and why.

CONVENTIONS: millimetres (or "units": "in"), Z is up. Points are [x, y, z]. Directions are "+x", \
"-x", "+y", "-y", "+z", "-z" or [dx, dy, dz].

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
{"to": [u, v], "through": [u, v]} for an arc from the previous point. Any profile may have \
"holes": [profiles] cut out of it. "center" defaults to [0, 0].

HOLE: {"op": "hole", "diameter": d, "at": [x, y, z] or a list of points, each ON the surface where \
the drill enters, "direction": into the material (default "-z"), "depth": d (leave it out for a \
through hole), optional "counterbore": {"diameter", "depth"} or "countersink": {"diameter", \
"angle": 90}}.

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
open top, or {"near": [x, y, z]}. Shell before adding small fillets.
- mirror: mirror the whole part across "plane" at "offset" ("YZ" mirrors X → -X) and join the copy.

Any step may carry an "id" (errors name it) and a "note".

GOOD PRACTICE: work out the layout and every coordinate before writing steps; start holes exactly \
on the surface they enter; use standard sizes (clearance holes M3 3.4, M4 4.5, M5 5.5, M6 6.6, \
M8 9.0; tap drills M3 2.5, M4 3.3, M5 4.2, M6 5.0, M8 6.8); add fillets and chamfers last."""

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
                "steps": {
                    "type": "array",
                    "description": "The steps, in order",
                    "items": {
                        "type": "object",
                        "properties": {
                            "op": {"type": "string", "enum": [
                                "box", "cylinder", "cone", "sphere", "extrude", "revolve",
                                "hole", "fillet", "chamfer", "shell", "mirror"]},
                        },
                        "required": ["op"],
                    },
                },
            },
            "required": ["name", "steps"],
        },
    },
}
BUILD_TOOL_NAME = BUILD_TOOL["function"]["name"]

_DRAWING_GUIDE = """\
Draw, or redraw, the 2D drawing from a recipe: an ordered list of steps. Always send the WHOLE \
recipe — it replaces the previous drawing. Returns a picture of the drawing, an analysis of what \
was drawn (extents, layers, every dimension's measured value, the texts, circles), where each step \
drew, and warnings — or the step that failed and why.

CONVENTIONS: "units": "mm" (default), "cm", "m", "in" or "ft". Every coordinate and size is in \
those units at FULL SIZE — never pre-scale; the sheet's scale takes care of printing. Points are \
[x, y], X to the right, Y up. Angles are degrees, counter-clockwise from +X.

LOOKS ARE AUTOMATIC. Each layer gets the pen, line type and colour a drafter would use, text and \
arrows are sized for the sheet, and dimensions, callouts, notes and titles find their own places. \
So leave out "height", "offset", "color", "lineweight" and "linetype" unless the user asks for \
something special. Steps land on the right layer by themselves; give "layer" where the meaning \
differs: OUTLINE (visible edges, the default), HIDDEN, CENTER, THIN, WALLS, DOORS, WINDOWS, \
FURNITURE, FIXTURES, STAIRS, PROPERTY (plot boundaries), BUILDING, ROAD, PAVING, SETBACK, \
LANDSCAPE, TEXT, DIMENSIONS — or a name of your own.

SHAPES:
- line: "from", "to".
- polyline: "points" [[x, y], …], where a point may instead be {"to": [x, y], "through": [x, y]} — \
an arc from the previous point; "closed": true; "corner_radius": r rounds the corners between \
straight segments.
- rect: "size" [w, h], placed by "corner" (lower-left) or "center"; "corner_radius"; "angle".
- circle: "center", "diameter" (or "radius"); "center_mark": true adds centre lines; "callout": \
true labels it with its diameter and how many copies its pattern makes ("4x Ø6.6"), or your own \
text, "<>" being the diameter: "4x Ø<> THRU\\nM6 CLEARANCE".
- arc: "center", "radius", "start_angle", "end_angle" (counter-clockwise) — or "from", "through", "to".
- ellipse: "center", "size" [w, h], "angle".
- slot: "center", "length" (end to end), "width", "angle".
- polygon (regular): "center", "sides", "across_flats" (or "diameter" across corners), "angle".
- bolt_circle: holes on a circle, with its centre line, hole marks and callout: "center", \
"diameter" (of the circle), "count", "hole" (diameter), "start_angle" (90 = first hole at the \
top), "callout" (your own text, or false for none).
- center_mark: "center", "size" (the diameter it marks).
Closed shapes (rect, circle, ellipse, slot, polygon, a closed polyline) take "hatch": a pattern \
("ANSI31" for cut faces in a section, "ANSI37" crosshatch, "AR-CONC" concrete, "AR-SAND", "EARTH", \
"BRICK", "STEEL", …), "solid", or {"pattern", "scale", "angle", "color"} — spacing is set for you \
("scale" 2 = twice as far apart). They also take "holes": [shapes, each with its own "op"] — \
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
a radius or diameter is already part of "<>". "around": an id, when it should stand beside that \
step instead of the whole view.
- text: "text" ("\\n" starts a new line), "at", "align": "left" | "center" | "right" | \
"middle_center" | "top_left" | … , "angle", "style": "label" (a room or area: its name larger than \
the lines after it, e.g. "BEDROOM\\n4.0 x 3.0 m" — with "align": "middle_center"), "title" or \
"note".
- leader: "at" (what the arrow points to) and "text"; it finds its own place.
- section_line: the cutting line of a section: "from", "to" (reaching a little past the shape), \
"label": "A", "looking": "left" | "right" | "up" | "down".
- view_title: "text" ("SECTION A-A"), "under": the id of a shape in that view, or a point in it. \
Give every view one when a sheet has more than one: views with a title are kept apart, so their \
dimensions and titles never collide.

COPIES (shapes, symbols and text): "pattern": {"type": "linear", "direction": [dx, dy], "count": \
n, "spacing": s, optional "direction2", "count2", "spacing2"} or {"type": "polar", "count": n, \
"center": [x, y], "angle": 360} — the first copy is the original; "mirror": {"x": value} adds a \
copy mirrored across the vertical line x = value ({"y": value}: the horizontal line).

ON THE SHEET (each finds its own place on it):
- sheet (once): "size": "A4" | "A3" | "A2" | "A1" | "A0" | "letter" | "tabloid" | "ANSI B" … | \
"ARCH D" …, "orientation": "landscape" | "portrait", "scale": leave it out for the largest \
standard scale that fits; "title", "number", "revision", "drawn_by", "checked_by", "date", \
"company", "project", "material", "finish", "tolerances" — a frame and title block. Give only what \
you know: what is left out gets no box, and the date is today's.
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
                                "dimension", "text", "leader", "section_line", "view_title",
                                "sheet", "notes", "table", "north_arrow", "scale_bar"]},
                        },
                        "required": ["op"],
                    },
                },
            },
            "required": ["name", "steps"],
        },
    },
}
DRAW_TOOL_NAME = DRAW_TOOL["function"]["name"]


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
_PICTURE_NOTE = "The drawing as it looks now (sent by CADVERT, not typed by the user):"
TOOL_NAMES = {t["function"]["name"] for t in CADVERT_TOOLS}


def _openai_tools(viewer: bool = False) -> list[dict]:
    """The geometry tools, plus show_in_viewer for a client that can show it."""
    return CADVERT_TOOLS + ([SHOW_TOOL] if viewer else [])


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
        return [DRAW_TOOL]
    if session.get("design"):
        if session.get("graph") is None:
            return [BUILD_TOOL]
        return [BUILD_TOOL] + _openai_tools(viewer)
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
    if name in (BUILD_TOOL_NAME, DRAW_TOOL_NAME):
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


# Only for clients that draw OpenUI Lang blocks (the web app sends "ui": "openui" when its
# experimental setting is on). Built by openui/build.mjs from openui/library.mjs.
_OPENUI_RULES_FILE = Path(__file__).with_name("openui_prompt.txt")


def _formatting(rich: bool, ui: str = "") -> str:
    """The formatting rules for what the client can draw: none for plain text, Markdown and
    charts for rich clients, and OpenUI cards and buttons on top for clients that ask."""
    if not rich:
        return ""
    if ui == "openui" and _OPENUI_RULES_FILE.exists():
        return _RICH_FORMATTING + "\n" + _OPENUI_RULES_FILE.read_text(encoding="utf-8")
    return _RICH_FORMATTING


# Only for clients with a 3D view beside the chat (the app sends "viewer": true).
_VIEWER_RULE = (
    "- The user sees the part in a 3D view beside this chat. When the question is about finding "
    "or identifying something (which, where, what part is…), or they ask to see it, call "
    "show_in_viewer with what your answer points to — before you write the answer. Otherwise "
    "don't. Don't describe the highlight; at most add \"(highlighted in the view)\".\n"
)


def _system_prompt(tier0: str, rich: bool = False, viewer: bool = False, ui: str = "") -> str:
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
        + _formatting(rich, ui)
        + f"\n<PART_SUMMARY>\n{tier0}\n</PART_SUMMARY>"
    )


def _drawing_prompt(session: dict, rich: bool = False, ui: str = "") -> str:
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
        "for the make_drawing tool, which draws them as a DXF file the user sees in a 2D view and "
        "can open in AutoCAD, BricsCAD, DraftSight, LibreCAD or any other CAD program (any of them "
        "saves it as DWG).\n\n"
        "HOW TO WORK:\n"
        "- When the user describes a drawing, work it out and call make_drawing straight away with "
        "the complete recipe. Fill in what they left out with sound, conventional choices (standard "
        "door and wall sizes, clearance holes, a tidy layout, dimensions on the key sizes) and say "
        "briefly what you assumed. Ask a question first only if the request is too vague to draw.\n"
        "- Aim for a drawing a professional would sign: complete, correct, and easy to read.\n"
        "- make_drawing answers with an analysis of what was drawn: the extents, every dimension's "
        "measured value, the texts, and where each step drew. Check them against the request — "
        "overall size, counts, positions, dimensions reading the values you meant — and read any "
        "warnings. With it comes a picture of the drawing, unless the model in use can't see "
        "pictures. Look at it as a strict checker would: text on top of lines or other text, views "
        "or dimensions running into each other, a door that opens into furniture, a missing size, "
        "something in the wrong place, a large empty part of the sheet. If something is wrong, fix "
        "the recipe and draw again before you answer — but once it is right, stop.\n"
        "- To change the drawing, call make_drawing with the whole current recipe, edited. Keep "
        "everything the user didn't ask to change exactly as it was.\n"
        "- You can't draw 3D models, photos or pictures, or insert blocks from other files. For a "
        "3D part, the user can start a part design instead. Say so and draw the nearest thing that "
        "works.\n"
        "- Reply in a few lines: what you drew, its key dimensions, and your assumptions. Don't "
        "show the recipe or any JSON unless the user asks for it.\n"
        + "\n"
        + _ANSWER_STYLE
        + _formatting(rich, ui)
        + current
    )


def _opened_drawing_prompt(tier0: str, rich: bool = False, ui: str = "") -> str:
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
        "- You can't change an opened drawing. The user can describe a new one with "
        "\"Make a 2D drawing\".\n\n"
        + _ANSWER_STYLE
        + _formatting(rich, ui)
        + f"\n<DRAWING>\n{tier0}\n</DRAWING>"
    )


def _design_prompt(session: dict, rich: bool = False, viewer: bool = False, ui: str = "") -> str:
    """The system prompt for a design session: make the part the user describes."""
    if session.get("drawing"):
        return _drawing_prompt(session, rich, ui)
    recipe = session.get("recipe")
    has_part = session.get("graph") is not None
    current = (
        "\n<CURRENT_RECIPE>\n" + json.dumps(recipe, indent=1) + "\n</CURRENT_RECIPE>\n"
        "\n<CURRENT_PART>\n" + (session.get("tier0") or "") + "\n</CURRENT_PART>"
        if recipe and has_part else
        "\nNo part has been built yet."
    )
    return (
        "You are an expert mechanical designer working in CADVERT. You make parts by writing "
        "recipes for the build_part tool, which builds an exact solid the user sees in a 3D view "
        "and can save as a STEP file for any CAD program.\n\n"
        "HOW TO WORK:\n"
        "- When the user describes a part, design it and call build_part straight away with the "
        "complete recipe. Fill in what they left out with sound engineering choices (standard "
        "clearance holes, sensible wall thickness, small edge breaks) and say briefly what you "
        "assumed. Ask a question first only if the request is too vague to design at all.\n"
        "- build_part answers with an analysis of what was built. Check it against the request — "
        "overall size, hole count, diameters and positions — and read any warnings. If something "
        "is wrong, fix the recipe and build again before you answer.\n"
        "- To change the part, call build_part with the whole current recipe, edited. Keep "
        "everything the user didn't ask to change exactly as it was.\n"
        "- Once a part exists, the geometry tools (get_feature, measure_distance, …) check details.\n"
        "- Recipes can't make threads, text, freeform or sheet-metal shapes, or assemblies. Say so "
        "and build the nearest thing that works (a tap-drill hole for a thread, for example).\n"
        "- Reply in a few lines: what you built, its key dimensions, and your assumptions. Don't "
        "show the recipe or any JSON unless the user asks for it.\n"
        + (_VIEWER_RULE if viewer and has_part else "")
        + "\n"
        + _ANSWER_STYLE
        + _formatting(rich, ui)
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
    client brings a design back after the engine restarts.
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
    if kind not in ("part", "drawing"):
        raise HTTPException(status_code=400, detail='"kind" must be "part" or "drawing"')

    session_id = str(uuid.uuid4())
    (UPLOAD_DIR / session_id).mkdir(parents=True)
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
        make = _tool_draw if kind == "drawing" else _tool_build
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
    }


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
    rich       = bool(body.get("rich"))
    ui         = str(body.get("ui") or "")
    if session.get("design"):
        system_msg = _design_prompt(session, rich=rich, viewer=viewer, ui=ui)
    elif opened_drawing:
        system_msg = _opened_drawing_prompt(tier0, rich=rich, ui=ui)
    else:
        system_msg = _system_prompt(tier0, rich=rich, viewer=viewer, ui=ui)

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
    openai_messages = [{"role": "system", "content": system_msg}] + user_messages
    tools = _session_tools(session, viewer) if use_tools else []
    design = bool(session.get("design"))
    max_rounds = MAX_DESIGN_ROUNDS if design else MAX_TOOL_ROUNDS
    # A recipe is written as tool arguments, which count against the output budget.
    max_out = 16000 if design else 2048

    try:
        # Stream the initial response — detect tool calls mid-stream
        stream = await client.chat.completions.create(
            model=model,
            messages=openai_messages,
            tools=tools or None,
            tool_choice="auto" if tools else None,
            max_completion_tokens=max_out,
            stream=True,
        )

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
        while finish_reason == "tool_calls" and accumulated_tool_calls and rounds < max_rounds:
            rounds += 1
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
                            "arguments": tc["arguments"],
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
                result_data = await _run_tool(session, tc["name"], args)
                picture = result_data.pop("_image", None)
                if picture:
                    pictures.append(picture)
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
            tools = _session_tools(session, viewer)    # a first build adds the geometry tools

            kwargs = dict(model=model, messages=openai_messages, tools=tools,
                          tool_choice="none" if last else "auto", max_completion_tokens=max_out, stream=True)
            try:
                stream = await client.chat.completions.create(**kwargs)
            except Exception as exc:
                # A model that can't see pictures refuses the whole request: go on without them.
                if "image" not in str(exc).lower() or not _drop_pictures(openai_messages):
                    raise
                stream = await client.chat.completions.create(**kwargs)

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
    from anthropic import AsyncAnthropic

    client = AsyncAnthropic(api_key=api_key)
    design = bool(session.get("design"))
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
            kwargs: dict = dict(model=model, max_tokens=16000 if design else 8192,
                                system=system_msg, messages=messages)
            if tools:
                kwargs["tools"] = tools
                if _round == max_rounds:
                    kwargs["tool_choice"] = {"type": "none"}

            async with client.messages.stream(**kwargs) as stream:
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

            if final.stop_reason == "refusal":
                yield f"data: {json.dumps({'error': 'Claude declined to answer this request.'})}\n\n"
                return

            tool_uses = [b for b in final.content if b.type == "tool_use"]
            if final.stop_reason != "tool_use" or not tool_uses:
                break

            # Continue the turn: assistant blocks (incl. thinking) + one user message of tool results
            messages.append({"role": "assistant", "content": final.content})
            results = []
            for tu in tool_uses:
                args = tu.input if isinstance(tu.input, dict) else {}
                result_data = await _run_tool(session, tu.name, args)
                part = result_data.pop("_part", None)
                if part:
                    yield f"data: {json.dumps({'part': part})}\n\n"
                highlight = result_data.pop("_highlight", None)
                if highlight:
                    yield f"data: {json.dumps({'highlight': highlight})}\n\n"
                picture = result_data.pop("_image", None)
                content: Any = json.dumps(result_data)
                if picture:
                    content = [{"type": "text", "text": content},
                               {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                            "data": base64.b64encode(picture).decode()}}]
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
    data = build_view_mesh(session["shape"], session.get("graph"), session.get("units") or "mm")
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


@app.get("/drawing/{session_id}")
async def view_drawing(session_id: str):
    """A drawing session's drawing flattened to coloured lines and filled areas, in drawing
    units, for a 2D view. The format is described in draw.drawing_preview; a drawing on a sheet
    also has ``sheet``, for the view to show it as white paper: the paper's ``box``, and how wide
    it is in ``mm``."""
    session = _sessions.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found or expired")
    if not session.get("preview"):
        raise HTTPException(status_code=404, detail="Nothing has been drawn yet")
    return JSONResponse(session["preview"])


# A drawing saves as the DXF itself, or as an SVG to view, print or put on the web.
DRAWING_EXPORTS = {"dxf": (".dxf", "image/vnd.dxf"), "svg": (".svg", "image/svg+xml")}


@app.get("/export/{session_id}/{kind}")
async def export_part(session_id: str, kind: str):
    """The part as a file to save: a mesh (stl, 3mf, obj, glb), a STEP file, or a table
    (bom.csv, features.csv); a drawing as DXF or SVG. Formats are described in export.py."""
    from .export import FORMATS, ExportError
    session = _sessions.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found or expired")
    if session.get("drawing"):
        if kind not in DRAWING_EXPORTS:
            raise HTTPException(status_code=422, detail="A drawing saves as DXF or SVG")
        if not session.get("dxf_path"):
            raise HTTPException(status_code=422, detail="Nothing has been drawn yet — describe a drawing first")
        loop = asyncio.get_event_loop()
        data = await loop.run_in_executor(_executor, _export_drawing, session, kind)
        suffix, media_type = DRAWING_EXPORTS[kind]
        name = (session.get("name") or "Drawing") + suffix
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


def _export_drawing(session: dict, kind: str) -> bytes:
    if kind == "dxf":
        return Path(session["dxf_path"]).read_bytes()
    from .draw import drawing_svg
    return drawing_svg(session["drawing_doc"], session.get("paper")).encode("utf-8")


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

    if session.get("drawing") and tool_name in TOOL_NAMES | {SHOW_TOOL_NAME, BUILD_TOOL_NAME}:
        return {"error": "This is a 2D drawing; the part tools don't apply"
                         + (" — use make_drawing." if session.get("design") else ".")}
    if graph is None and tool_name in TOOL_NAMES | {SHOW_TOOL_NAME} and session.get("design"):
        return {"error": "No part has been built yet — call build_part first."}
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
        elif tool_name == DRAW_TOOL_NAME:
            return _tool_draw(args, session)
        else:
            return {"error": f"Unknown tool: {tool_name}"}
    except Exception as exc:
        return {"error": f"Tool error: {exc}"}


def _tool_draw(args: dict, session: dict) -> dict:
    """make_drawing: draw from a recipe, write the DXF, read it back the way an uploaded DXF is
    read, and make it the session's drawing. The model gets the analysis and where each step
    drew (to check its work); the client gets the new drawing (``_part``), streamed as a
    ``part`` event. ``_image`` is a picture of it for the model, as PNG."""
    from collections import Counter

    from .build import RecipeError
    from .draw import build_drawing, drawing_preview, write_dxf
    from .dxf import load_dxf

    session_id = session.get("id")
    if not session.get("drawing") or not session_id:
        return {"error": "Drawings can only be made in a drawing session."}
    try:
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
        out["_image"] = drawing_png(preview, 2000 if drawn.paper and max(drawn.paper) > 432 else 1500)
    except Exception as exc:          # the model still has the numbers to go by
        print(f"No picture of the drawing: {exc}", file=sys.stderr)
    return out


def _tool_build(args: dict, session: dict) -> dict:
    """build_part: make the part from a recipe, analyse it like an upload, and make it the
    session's part. The model gets the analysis (to check its work); the client gets the new
    part (``_part``), streamed as a ``part`` event."""
    from .build import RecipeError, build_part, write_step

    session_id = session.get("id")
    if not session.get("design") or session.get("drawing") or not session_id:
        return {"error": "Parts can only be built in a design session."}
    try:
        built = build_part(args)
    except RecipeError as exc:
        out = {"error": str(exc)}
        if exc.step:
            out["step"] = exc.step
        return out

    session_dir = UPLOAD_DIR / session_id
    session_dir.mkdir(parents=True, exist_ok=True)
    stem = file_stem(built.name, "Part")
    path = session_dir / f"{stem}.step"
    write_step(built.shape, path, built.name)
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
    session.update(result, name=built.name, recipe=args, version=version)

    return {
        "built":      True,
        "version":    version,
        "name":       built.name,
        "volume_mm3": round(built.volume, 3),
        "warnings":   built.warnings,
        "analysis":   session.get("tier0") or "",
        "_part":      _session_payload(session_id, session),
    }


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

        result["faces"] = []
        for fid in feat.face_ids:
            face = face_by_id.get(fid)
            if face:
                result["faces"].append({
                    "id":             f"F{fid}",
                    "geometry":       face.geometry,
                    "area":           round(face.area, 4),
                    "edge_convexity": _face_edge_convexity(face, edge_by_id),
                })

        result["edges"] = []
        for eid in feat.edge_ids[:12]:
            edge = edge_by_id.get(eid)
            if edge:
                result["edges"].append({
                    "id":            f"E{eid}",
                    "geometry":      edge.geometry,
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
        from OCP.GProp import GProp_GProps
        from OCP.BRepGProp import BRepGProp
        from OCP.Bnd import Bnd_Box
        from OCP.BRepBndLib import BRepBndLib

        vp = GProp_GProps()
        BRepGProp.VolumeProperties_s(shape, vp)
        info["volume"] = vp.Mass()

        sp = GProp_GProps()
        BRepGProp.SurfaceProperties_s(shape, sp)
        info["surface_area"] = sp.Mass()

        box = Bnd_Box()
        BRepBndLib.Add_s(shape, box)
        if not box.IsVoid():
            xmin, ymin, zmin, xmax, ymax, zmax = box.Get()
            info["bbox"] = {"X": (xmin, xmax), "Y": (ymin, ymax), "Z": (zmin, zmax)}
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
