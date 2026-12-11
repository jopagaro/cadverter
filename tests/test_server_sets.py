"""Assemblies and sets of drawings in the engine's sessions: the model makes and changes them by
tool call, the client is told, and every view and download follows."""
import io
import json
import os
import re
import struct
import zipfile

import pytest

os.environ.setdefault("DISABLE_AUTH", "1")

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from cadvert import server  # noqa: E402

BOX = {
    "name": "Project box",
    "parts": {
        "base": {"color": "#8aa0b4", "material": "ABS", "steps": [
            {"op": "box", "size": [80, 50, 20]}, {"op": "shell", "thickness": 2, "open": ["+z"]}]},
        "lid": {"color": "#d08030", "steps": [{"op": "box", "size": [80, 50, 2]}]},
        "foot": {"steps": [{"op": "cylinder", "diameter": 8, "height": 3}]},
    },
    "place": [
        {"part": "base"},
        {"part": "lid", "at": [0, 0, 20]},
        {"part": "foot", "at": [-30, -15, -3],
         "pattern": {"type": "linear", "direction": "+x", "count": 2, "spacing": 60}},
    ],
}

SET = {
    "name": "Bracket é", "units": "mm", "size": "A4",
    "project": {"project": "Bracket", "revision": "B"},
    "sheets": [
        {"title": "PLATE", "steps": [{"op": "rect", "id": "plate", "size": [120, 80]},
                                     {"op": "dimension", "from": [-60, -40], "to": [60, -40]}]},
        {"title": "PIN", "steps": [{"op": "circle", "id": "pin", "center": [0, 0], "diameter": 12}]},
        {"title": "SPACER", "steps": [{"op": "rect", "id": "spacer", "size": [30, 10]}]},
    ],
}


@pytest.fixture
def client():
    return TestClient(server.app)


@pytest.fixture
def design(client):
    sid = client.post("/design").json()["session_id"]
    yield sid, server._sessions[sid]
    client.delete(f"/session/{sid}")


@pytest.fixture
def drawing(client):
    sid = client.post("/design", json={"kind": "drawing"}).json()["session_id"]
    yield sid, server._sessions[sid]
    client.delete(f"/session/{sid}")


def copied(recipe, **changes):
    return {**json.loads(json.dumps(recipe)), **changes}


# ── Assemblies ────────────────────────────────────────────────────────────────

def test_an_assembly_is_the_sessions_part(client, design):
    sid, session = design
    out = server._execute_tool(session, "build_assembly", copied(BOX))
    assert out.get("built") is True, out
    assert {p["name"].lower(): p["quantity"] for p in out["parts"]} == {"base": 1, "lid": 1, "foot": 2}

    part = out["_part"]
    assert part["assembly"] is True and part["filename"] == "Project box.step"
    shown = {c["name"].lower(): c for c in part["components"]}
    assert shown["foot"]["quantity"] == 2
    assert shown["base"]["color"] == "#8aa0b4" and shown["base"]["material"] == "ABS"

    # The 3D view knows which faces are whose, one entry for each copy.
    data = client.get(f"/mesh/{sid}").content
    header = json.loads(data[8:8 + struct.unpack_from("<I", data, 4)[0]])
    copies = header["components"]
    assert [c["name"].lower() for c in copies] == ["base", "lid", "foot", "foot"]
    assert copies[0]["first"] == 0 and all(a["first"] + a["count"] == b["first"] for a, b in zip(copies, copies[1:]))

    bom = client.get(f"/export/{sid}/bom.csv")
    assert bom.status_code == 200 and "foot" in bom.text.lower()


def test_a_change_to_an_assembly_is_only_the_change(design):
    sid, session = design
    server._execute_tool(session, "build_assembly", copied(BOX))
    out = server._execute_tool(session, "build_assembly", {
        "update": True, "place": [{"part": "lid", "at": [0, 0, 60]}], "remove": ["foot"]})
    assert out.get("built") is True and out["version"] == 2
    assert {p["name"].lower() for p in out["parts"]} == {"base", "lid"}
    recipe = out["_part"]["recipe"]
    assert "update" not in recipe and recipe["parts"]["base"] == BOX["parts"]["base"]
    assert session["graph"].bounding_box["Z"][1] == pytest.approx(62, abs=0.01)


def test_a_bad_change_leaves_the_assembly_alone(design):
    sid, session = design
    assert "nothing to update" in server._execute_tool(session, "build_assembly", {"update": True, "name": "x"})["error"]
    server._execute_tool(session, "build_assembly", copied(BOX))
    out = server._execute_tool(session, "build_assembly", {"update": True, "place": [{"part": "hinge"}]})
    assert "hinge" in out["error"] and session["version"] == 1
    assert [p["part"] for p in session["recipe"]["place"]] == ["base", "lid", "foot"]


def test_an_assembly_comes_back_from_its_step_file(client, design):
    sid, session = design
    server._execute_tool(session, "build_assembly", copied(BOX))
    step = client.get(f"/export/{sid}/step").content
    opened = client.post("/convert", files={"file": ("box.step", step)}).json()
    assert opened["assembly"] is True
    assert {c["name"].lower(): c["quantity"] for c in opened["components"]} == {"base": 1, "lid": 1, "foot": 2}
    assert next(c for c in opened["components"] if c["name"].lower() == "lid")["color"] == "#d08030"
    client.delete(f"/session/{opened['session_id']}")


def test_one_part_is_not_an_assembly(design):
    sid, session = design
    out = server._execute_tool(session, "build_part", {"name": "Block", "steps": [{"op": "box", "size": [10, 10, 10]}]})
    assert "assembly" not in out["_part"] and "components" not in out["_part"]


def test_an_assembly_starts_again_from_its_recipe(client):
    body = client.post("/design", json={"recipe": copied(BOX)}).json()
    assert body["assembly"] is True and len(body["components"]) == 3
    client.delete(f"/session/{body['session_id']}")


# ── Sets of drawings ──────────────────────────────────────────────────────────

def test_a_set_is_the_sessions_drawing(client, drawing):
    sid, session = drawing
    out = server._execute_tool(session, "make_drawing_set", copied(SET))
    assert out.get("drawn") is True, out
    assert [s["title"] for s in out["sheets"]] == ["PLATE", "PIN", "SPACER"]
    assert out["pictures"] == ["1", "2", "3"] and all(p.startswith(b"\x89PNG") for p in out["_images"])
    part = out["_part"]
    assert part["drawing"] is True and [s["number"] for s in part["sheets"]] == ["1", "2", "3"]
    assert set(part["sheets"][0]) == {"number", "title", "size", "scale"}

    first, second = (client.get(f"/drawing/{sid}", params={"sheet": n}) for n in (0, 1))
    assert first.status_code == second.status_code == 200 and first.json() != second.json()
    assert client.get(f"/drawing/{sid}").json() == first.json()
    assert client.get(f"/drawing/{sid}", params={"sheet": 3}).status_code == 404


def test_only_the_sheets_that_changed_are_pictured(drawing):
    sid, session = drawing
    server._execute_tool(session, "make_drawing_set", copied(SET))
    out = server._execute_tool(session, "make_drawing_set", {"update": True, "sheets": [
        {"number": "2", "title": "PIN", "steps": [{"op": "circle", "center": [0, 0], "diameter": 16}]}]})
    assert out.get("drawn") is True, out
    assert [s["number"] for s in out["sheets"]] == ["1", "2", "3"]
    assert out["pictures"] == ["2"] and len(out["_images"]) == 1


def test_any_sheet_can_be_looked_at_without_drawing_again(drawing):
    sid, session = drawing

    def call(**args):
        return server._execute_tool(session, "make_drawing_set", args)

    made = call(**copied(SET))
    first, second, third = made["pictures"]
    seen = call(show=[third, first])
    assert seen == {"pictures": [third, first], "_images": [made["_images"][2], made["_images"][0]]}
    assert session["version"] == made["version"]
    assert f"there is {first}" in call(show=["Z-9"])["error"]
    assert "list of sheet numbers" in call(show="Z-9")["error"]
    changed = call(update=True, project={"revision": "C"}, show=[second])
    assert changed["pictures"] == [second, first, third]


def test_a_set_saves_as_one_pdf_or_a_dxf_for_each_sheet(client, drawing):
    import ezdxf
    sid, session = drawing
    assert client.get(f"/export/{sid}/pdf").status_code == 422
    server._execute_tool(session, "make_drawing_set", copied(SET))

    pdf = client.get(f"/export/{sid}/pdf")
    assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF-")
    assert len(re.findall(rb"/Type /Page\b", pdf.content)) == 3
    assert "Bracket%20%C3%A9.pdf" in pdf.headers["content-disposition"]

    files = zipfile.ZipFile(io.BytesIO(client.get(f"/export/{sid}/zip").content))
    assert len(files.namelist()) == 3 and all(n.endswith(".dxf") for n in files.namelist())
    for name in files.namelist():
        assert len(ezdxf.read(io.TextIOWrapper(files.open(name), encoding="utf-8")).modelspace())

    second = client.get(f"/export/{sid}/dxf", params={"sheet": 1})
    assert second.status_code == 200 and "2%20PIN.dxf" in second.headers["content-disposition"]
    assert b"CIRCLE" in second.content
    assert client.get(f"/export/{sid}/svg", params={"sheet": 2}).text.lstrip().startswith("<")


def test_one_drawing_has_no_sheets_to_turn(client, drawing):
    sid, session = drawing
    out = server._execute_tool(session, "make_drawing", {"name": "One", "steps": [{"op": "rect", "size": [10, 5]}]})
    assert "sheets" not in out["_part"]
    assert client.get(f"/export/{sid}/zip").status_code == 422
    assert client.get(f"/export/{sid}/pdf").content.startswith(b"%PDF-")


def test_a_set_starts_again_from_its_recipe(client):
    body = client.post("/design", json={"kind": "drawing", "recipe": copied(SET)}).json()
    assert [s["title"] for s in body["sheets"]] == ["PLATE", "PIN", "SPACER"]
    client.delete(f"/session/{body['session_id']}")


def test_the_model_is_told_which_sheet_is_open(client, drawing, monkeypatch):
    sid, session = drawing
    server._execute_tool(session, "make_drawing_set", copied(SET))
    asked = {}

    async def fake(api_key, model, system_msg, *rest, **more):
        asked["system"] = system_msg
        yield "data: [DONE]\n\n"

    monkeypatch.setattr(server, "_stream_openai", fake)
    r = client.post(f"/chat/{sid}", headers={"X-OpenAI-Key": "test", "X-Provider": "openai"},
                    json={"messages": [{"role": "user", "content": "make it bigger"}], "sheet": 1})
    assert r.status_code == 200
    assert asked["system"].endswith("The user is looking at sheet 2, PIN.")


def test_the_examples_the_assistant_is_shown_work():
    """It copies them, so a warning in one ends up in every answer."""
    import json
    import re

    from cadvert import planset
    from cadvert.assemble import build_assembly

    def example(guide: str) -> dict:
        start = re.search(r"^EXAMPLE[^\n]*\n\{", guide, re.M).end() - 1
        return json.JSONDecoder().raw_decode(guide[start:])[0]

    plans = planset.build_set(example(server._SET_GUIDE))
    assert len(plans.sheets) == 7 and not plans.warnings
    made = build_assembly(example(server._ASSEMBLY_GUIDE))
    assert not made.warnings
