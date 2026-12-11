"""Design sessions: the model builds a part from a recipe, the client is told the part
changed, and from then on the part answers to every tool, the 3D view and export."""
import json
import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("DISABLE_AUTH", "1")

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from cadvert import server  # noqa: E402

PLATE = {
    "name": "Mounting plate",
    "steps": [
        {"op": "box", "size": [80, 50, 6]},
        {"op": "hole", "diameter": 5.5, "at": [[-32, -17, 6], [32, -17, 6], [-32, 17, 6], [32, 17, 6]]},
        {"op": "fillet", "radius": 4, "edges": {"parallel_to": "z"}},
    ],
}


@pytest.fixture
def client():
    return TestClient(server.app)


@pytest.fixture
def design(client):
    r = client.post("/design")
    assert r.status_code == 200
    body = r.json()
    yield body["session_id"], body
    client.delete(f"/session/{body['session_id']}")


def test_design_session_starts_empty(client, design):
    sid, body = design
    assert body["design"] is True and body["version"] == 0
    assert body["format"] == server.DESIGN_FORMAT and body["is_mesh"] is False
    assert client.get("/config").json()["design"] is True
    # Every tool from the start, since a newer model can't go on if they change; lookups say why they can't run.
    offered = [t["function"]["name"] for t in server._session_tools(server._sessions[sid])]
    assert offered[:2] == ["build_part", "build_assembly"] and "get_feature" in offered
    out = server._execute_tool(server._sessions[sid], "get_feature", {"feature_id": "hole_1"})
    assert "Nothing has been built yet" in out["error"]
    assert client.get(f"/export/{sid}/step").status_code == 422


def test_build_makes_the_session_part(client, design):
    sid, _ = design
    session = server._sessions[sid]
    out = server._execute_tool(session, "build_part", PLATE)
    assert out["built"] is True and out["version"] == 1 and out["warnings"] == []
    assert "THROUGH HOLE" in out["analysis"] and "d=5.500mm" in out["analysis"]

    part = out["_part"]
    assert part["session_id"] == sid and part["filename"] == "Mounting plate.step"
    assert part["recipe"] == PLATE and part["summary"]["features"]["THROUGH_HOLE"] == 4

    # The part now answers like an upload: lookups, the 3D view, export.
    tools = {t["function"]["name"] for t in server._session_tools(session, viewer=True)}
    assert {"build_part", "get_feature", "show_in_viewer"} <= tools
    hole = server._execute_tool(session, "get_feature", {"feature_id": "hole_1"})
    assert "error" not in hole
    assert client.get(f"/mesh/{sid}").status_code == 200
    step = client.get(f"/export/{sid}/step")
    assert step.status_code == 200
    assert b"PRODUCT('Mounting plate'" in step.content and b"'CADVERT'" in step.content

    # The model is shown a picture of it, which the client isn't sent.
    assert out["_images"][0].startswith(b"\x89PNG") and "_images" not in part

    # Rebuilding replaces the part, and the 3D view's cached mesh with it.
    first_mesh = (server.UPLOAD_DIR / sid / "view.mesh").read_bytes()
    bigger = json.loads(json.dumps(PLATE))
    bigger["steps"][1]["diameter"] = 6.6
    again = server._execute_tool(session, "build_part", bigger)
    assert again["version"] == 2 and "d=6.600mm" in again["analysis"]
    assert (server.UPLOAD_DIR / sid / "view.mesh").read_bytes() != first_mesh
    assert server._design_prompt(session).count('"diameter": 6.6') == 1


def test_design_can_start_from_a_recipe(client):
    r = client.post("/design", json={"recipe": PLATE})
    assert r.status_code == 200
    body = r.json()
    assert body["version"] == 1 and body["filename"] == "Mounting plate.step"
    assert body["summary"]["features"]["THROUGH_HOLE"] == 4
    client.delete(f"/session/{body['session_id']}")

    # As text, and with its names shuffled, as a client that keeps objects in hash tables sends it.
    named = {"steps": [{"op": "box", "size": ["=half", "=w", 5]}], "params": {"half": "=w/2", "w": 40}, "name": "Bar"}
    r = client.post("/design", json={"recipe": json.dumps(named)})
    assert r.status_code == 200 and json.loads(r.json()["recipe_json"]) == named, r.text
    assert client.post("/design", json={"recipe": "{"}).status_code == 400

    bad = client.post("/design", json={"recipe": {"steps": [{"op": "cube"}]}})
    assert bad.status_code == 422 and "unknown op" in bad.json()["detail"]


def test_bad_recipe_reports_the_step(design):
    sid, _ = design
    out = server._execute_tool(server._sessions[sid], "build_part",
                               {"name": "x", "steps": [{"op": "box", "size": [10, 10, 10]},
                                                       {"op": "hole", "dia": 3, "at": [0, 0, 10]}]})
    assert out["step"] == 2 and "unknown field(s) dia" in out["error"]
    assert server._sessions[sid].get("graph") is None


def test_build_refused_outside_a_design_session():
    out = server._execute_tool({"graph": None, "is_mesh": False}, "build_part", PLATE)
    assert "design session" in out["error"]


def test_design_chat_uses_the_design_prompt(client, design, monkeypatch):
    sid, _ = design
    seen = {}

    async def fake_stream(api_key, model, system_msg, messages, session, use_tools, viewer=False):
        seen["system"] = system_msg
        yield "data: [DONE]\n\n"

    monkeypatch.setattr(server, "_stream_anthropic", fake_stream)
    r = client.post(f"/chat/{sid}", json={"messages": [{"role": "user", "content": "a plate"}]},
                    headers={"X-Provider": "anthropic", "X-Anthropic-Key": "sk-ant-x"})
    assert r.status_code == 200
    assert "build_part" in seen["system"] and "Nothing has been built yet" in seen["system"]


# ── The tool loop streams a part event (fake Anthropic SDK, no network) ──────────

class _Obj:
    def __init__(self, **kw): self.__dict__.update(kw)


class _Stream:
    def __init__(self, events, final): self._events, self._final = events, final
    async def __aenter__(self): return self
    async def __aexit__(self, *a): return False
    def __aiter__(self):
        async def gen():
            for e in self._events:
                yield e
        return gen()
    async def get_final_message(self): return self._final


@pytest.mark.asyncio
async def test_stream_sends_part_event_and_keeps_its_tools(design, monkeypatch):
    pytest.importorskip("anthropic")
    import anthropic as real

    sid, _ = design
    use = _Obj(type="tool_use", id="toolu_1", name="build_part", input=PLATE)
    rounds = [
        _Stream([_Obj(type="content_block_start", content_block=use)],
                _Obj(stop_reason="tool_use", content=[use])),
        _Stream([_Obj(type="content_block_delta", delta=_Obj(type="text_delta", text="Built it."))],
                _Obj(stop_reason="end_turn", content=[_Obj(type="text", text="Built it.")])),
    ]
    calls = []

    class Messages:
        def stream(self, **kw):
            calls.append(kw)
            return rounds.pop(0)

    class Fake:
        def __init__(self, api_key=None): self.messages = Messages()

    monkeypatch.setattr(real, "AsyncAnthropic", Fake)
    out = [c async for c in server._stream_anthropic(
        "k", "claude-opus-5", "SYS", [{"role": "user", "content": "plate"}],
        server._sessions[sid], True, viewer=True)]

    payloads = [json.loads(c[6:]) for c in out if c.startswith("data: {")]
    parts = [p["part"] for p in payloads if "part" in p]
    assert len(parts) == 1 and parts[0]["version"] == 1 and parts[0]["filename"] == "Mounting plate.step"
    # Claude's thinking is tied to the tools it was offered: they are the same before and after the build.
    assert calls[0]["tools"] == calls[1]["tools"] and "get_feature" in {t["name"] for t in calls[0]["tools"]}
    result = calls[1]["messages"][-1]["content"][0]
    words, picture = result["content"]
    assert result["is_error"] is False and "_part" not in json.loads(words["text"])
    assert picture["type"] == "image" and "_images" not in words["text"]
    assert out[-1] == "data: [DONE]\n\n"


def test_looking_again_without_building():
    session = {"id": "look-test", "design": True}
    assert "nothing to look at" in server._execute_tool(session, "build_part", {"look": {"from": "+y"}})["error"]
    server._execute_tool(session, "build_part", PLATE)
    version = session["version"]
    for look in ({"from": "+y"}, {"from": [1, 1, 0.5], "at": [10, 0, 5], "size": 12}, {"size": 20}):
        out = server._execute_tool(session, "build_part", {"look": look, "cut": {"x": 10}})
        assert len(out["_images"]) == 1 and out["look"] == look and session["version"] == version
    for look, why in (({"from": "left"}, "the side the eye is on"), ({"at": [1, 2]}, "is a point"), ({"size": 0}, "how many"),
                      ({}, "takes"), ({"at": "Lid"}, "no part named")):
        assert why in server._execute_tool(session, "build_part", {"look": look})["error"]


def test_openai_takes_every_tool():
    sys.path.insert(0, str(Path(__file__).parents[1] / "windows" / "tests"))
    from stub_model import refused_by_openai
    tools = [server.BUILD_TOOL, server.ASSEMBLE_TOOL, server.DRAW_TOOL, server.SET_TOOL, *server._openai_tools(viewer=True)]
    whole = [{"type": "function", **t["function"]} for t in tools]
    assert "string too long" in refused_by_openai({"model": "gpt-5.6-terra", "tools": whole})
    short, guides = server._for_openai(tools)
    assert refused_by_openai({"model": "gpt-5.6-terra", "tools": short}) is None
    assert [t["name"] for t in short] == [t["name"] for t in whole]
    assert server._RECIPE_GUIDE in guides and "HOW TO USE build_part" in short[0]["description"]
    assert tools[0]["function"]["description"] == server._RECIPE_GUIDE       # Claude gets them as they are


def test_the_car_in_the_instructions_comes_out_well():
    from cadvert.build import build_part
    guide = server._RECIPE_GUIDE
    steps, _ = json.JSONDecoder().raw_decode(guide[guide.index('[{"op": "freeform"'):])
    car = build_part({"name": "Car", "steps": steps})
    assert car.solids == 1 and not car.warnings and 60_000 < car.volume < 130_000


def test_the_case_in_the_instructions_comes_out_well():
    """Two halves from one outside. OpenCascade drills only one of the base's two holes if it isn't
    watched, and one screw then runs into it."""
    from cadvert.assemble import build_assembly
    guide = server._ASSEMBLY_GUIDE
    recipe, _ = json.JSONDecoder().raw_decode(guide[guide.index('{"name": "Handheld case"'):])
    case = build_assembly(recipe)
    assert case.warnings == [] and [p["quantity"] for p in case.parts] == [1, 1, 2, 2]
