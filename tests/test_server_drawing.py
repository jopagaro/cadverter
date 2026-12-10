"""Drawing sessions: the model draws a 2D drawing from a recipe, the client is told it changed,
and the drawing is served for a 2D view and saved as DXF or SVG."""
import json
import os

import pytest

os.environ.setdefault("DISABLE_AUTH", "1")

pytest.importorskip("fastapi")
pytest.importorskip("ezdxf")
from fastapi.testclient import TestClient  # noqa: E402

from cadvert import server  # noqa: E402

GASKET = {
    "name": "Pump gasket",
    "steps": [
        {"op": "rect", "center": [0, 0], "size": [120, 80], "corner_radius": 8,
         "holes": [{"op": "circle", "center": [0, 0], "diameter": 40}]},
        {"op": "circle", "center": [-50, -30], "diameter": 6.6,
         "pattern": {"type": "linear", "direction": [1, 0], "count": 2, "spacing": 100}},
        {"op": "dimension", "from": [-60, -40], "to": [60, -40], "offset": -12},
    ],
}


@pytest.fixture
def client():
    return TestClient(server.app)


@pytest.fixture
def drawing(client):
    r = client.post("/design", json={"kind": "drawing"})
    assert r.status_code == 200
    body = r.json()
    yield body["session_id"], body
    client.delete(f"/session/{body['session_id']}")


def test_drawing_session_starts_empty(client, drawing):
    sid, body = drawing
    assert body["design"] is True and body["drawing"] is True and body["version"] == 0
    assert body["format"] == server.DRAWING_FORMAT and body["filename"] == "New drawing.dxf"
    assert client.get("/config").json()["drawing"] is True
    session = server._sessions[sid]
    assert [t["function"]["name"] for t in server._session_tools(session)] == ["make_drawing"]
    assert "part tools don't apply" in server._execute_tool(session, "get_feature", {})["error"]
    assert "part tools don't apply" in server._execute_tool(session, "build_part", {})["error"]
    assert client.get(f"/drawing/{sid}").status_code == 404
    assert client.get(f"/export/{sid}/dxf").status_code == 422


def test_draw_makes_the_session_drawing(client, drawing):
    sid, _ = drawing
    session = server._sessions[sid]
    out = server._execute_tool(session, "make_drawing", GASKET)
    assert out["drawn"] is True and out["version"] == 1 and out["warnings"] == []
    assert "120.000 mm" in out["analysis"] and "CIRCLE ⌀6.600 at (50.000, -30.000)" in out["analysis"]
    assert out["steps"][0]["extents"] == [-60, -40, 60, 40]
    part = out["_part"]
    assert part["drawing"] is True and part["filename"] == "Pump gasket.dxf"
    assert part["summary"]["features"]["CIRCLE"] == 3 and part["summary"]["entities"] == 5

    view = client.get(f"/drawing/{sid}").json()
    assert view["units"] == "mm" and view["strokes"]
    dxf = client.get(f"/export/{sid}/dxf")
    assert dxf.status_code == 200 and b"AC1032" in dxf.content
    assert "Pump%20gasket.dxf" in dxf.headers["content-disposition"]
    svg = client.get(f"/export/{sid}/svg")
    assert svg.status_code == 200 and svg.content.startswith(b"<?xml")
    assert client.get(f"/export/{sid}/step").status_code == 422

    # Redrawing replaces it; the prompt carries the recipe and what was drawn.
    edited = {**GASKET, "name": "Pump gasket B",
              "steps": GASKET["steps"] + [{"op": "text", "text": "REV B", "at": [0, 50]}]}
    out = server._execute_tool(session, "make_drawing", edited)
    assert out["version"] == 2
    files = sorted(p.name for p in (server.UPLOAD_DIR / sid).glob("*.dxf"))
    assert files == ["Pump gasket B.dxf"]
    prompt = server._design_prompt(session)
    assert "make_drawing" in prompt and "REV B" in prompt and "<CURRENT_DRAWING>" in prompt


def test_drawing_can_start_from_a_recipe(client):
    r = client.post("/design", json={"kind": "drawing", "recipe": GASKET})
    assert r.status_code == 200 and r.json()["version"] == 1 and r.json()["drawing"] is True
    client.delete(f"/session/{r.json()['session_id']}")
    bad = client.post("/design", json={"kind": "drawing", "recipe": {"steps": [{"op": "spline"}]}})
    assert bad.status_code == 422 and "unknown op" in bad.json()["detail"]
    assert client.post("/design", json={"kind": "sculpture"}).status_code == 400


def test_bad_drawing_reports_the_step(drawing):
    sid, _ = drawing
    out = server._execute_tool(server._sessions[sid], "make_drawing",
                               {"steps": [{"op": "rect", "size": [1, 1]}, {"op": "circle", "center": [0, 0]}]})
    assert out["step"] == 2 and "diameter" in out["error"]


def test_parts_and_drawings_stay_apart(client):
    part = client.post("/design").json()["session_id"]
    out = server._execute_tool(server._sessions[part], "make_drawing", GASKET)
    assert "drawing session" in out["error"]
    client.delete(f"/session/{part}")


def test_drawing_chat_uses_the_drawing_prompt(client, drawing, monkeypatch):
    sid, _ = drawing
    seen = {}

    async def fake_stream(api_key, model, system_msg, messages, session, use_tools, viewer=False):
        seen["system"] = system_msg
        yield "data: [DONE]\n\n"

    monkeypatch.setattr(server, "_stream_openai", fake_stream)
    r = client.post(f"/chat/{sid}", json={"messages": [{"role": "user", "content": "a gasket"}],
                                          "viewer": True},
                    headers={"X-Provider": "openai", "X-OpenAI-Key": "sk-x"})
    assert r.status_code == 200
    assert "drafter" in seen["system"] and "Nothing has been drawn yet" in seen["system"]
    assert "show_in_viewer" not in seen["system"]


@pytest.mark.asyncio
async def test_openai_stream_sends_the_drawing(drawing, monkeypatch):
    pytest.importorskip("openai")
    import openai as real

    sid, _ = drawing

    def chunk(delta, finish=None):
        return type("C", (), {"choices": [type("Ch", (), {"delta": delta, "finish_reason": finish})()]})()

    def call_delta():
        fn = type("F", (), {"name": "make_drawing", "arguments": json.dumps(GASKET)})()
        tc = type("T", (), {"index": 0, "id": "call_1", "function": fn})()
        return type("D", (), {"content": None, "tool_calls": [tc]})()

    text = type("D", (), {"content": "Drew it.", "tool_calls": None})()
    rounds = [[chunk(call_delta(), "tool_calls")], [chunk(text, "stop")]]
    calls = []

    class Stream:
        def __init__(self, items): self.items = items
        def __aiter__(self):
            async def gen():
                for i in self.items:
                    yield i
            return gen()

    class Completions:
        async def create(self, **kw):
            calls.append(kw)
            return Stream(rounds.pop(0))

    class Fake:
        def __init__(self, api_key=None):
            self.chat = type("Chat", (), {"completions": Completions()})()

    monkeypatch.setattr(real, "AsyncOpenAI", Fake)
    out = [c async for c in server._stream_openai(
        "k", "gpt-5.5", "SYS", [{"role": "user", "content": "gasket"}],
        server._sessions[sid], True, viewer=True)]
    payloads = [json.loads(c[6:]) for c in out if c.startswith("data: {")]
    parts = [p["part"] for p in payloads if "part" in p]
    assert len(parts) == 1 and parts[0]["drawing"] is True and parts[0]["version"] == 1
    assert [t["function"]["name"] for t in calls[0]["tools"]] == ["make_drawing"]
    assert calls[0]["max_completion_tokens"] == 16000
