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
    assert [t["function"]["name"] for t in server._session_tools(session)] == ["make_drawing", "make_drawing_set"]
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


def obj(**fields):
    return type("Obj", (), fields)()


def fake_openai(monkeypatch, refuses_pictures=False, cut_off=False, most_tokens=10**6):
    """An OpenAI client that draws the gasket and then answers. Returns the requests it got."""
    pytest.importorskip("openai")
    import openai as real
    from openai.types.responses import ResponseFunctionToolCall, ResponseOutputMessage, ResponseReasoningItem

    thought = ResponseReasoningItem(id="rs_1", type="reasoning", summary=[], encrypted_content="sealed")
    call = ResponseFunctionToolCall(id="fc_1", type="function_call", call_id="call_1", name="make_drawing",
                                    arguments=json.dumps(GASKET)[:40 if cut_off else None],
                                    status="incomplete" if cut_off else "completed")
    said = ResponseOutputMessage(id="msg_1", type="message", role="assistant", status="completed",
                                 content=[{"type": "output_text", "text": "Drew it.", "annotations": []}])

    def ending(why=None):
        return obj(type="response.incomplete" if why else "response.completed", response=obj(
            error=None, incomplete_details=obj(reason=why) if why else None))

    rounds = [[obj(type="response.output_item.done", output_index=0, item=thought),
               obj(type="response.output_item.added", output_index=1, item=call),
               obj(type="response.output_item.done", output_index=1, item=call),
               ending("max_output_tokens" if cut_off else None)],
              [obj(type="response.output_text.delta", delta="Drew it."),
               obj(type="response.output_item.done", output_index=0, item=said), ending()]]
    calls = []

    class Responses:
        async def create(self, **kw):
            calls.append(json.loads(json.dumps(kw)))
            if refuses_pictures and "input_image" in json.dumps(kw["input"]):
                raise RuntimeError("Error code: 400 - Invalid content type. This model doesn't take an image")
            if kw["max_output_tokens"] > most_tokens:
                raise RuntimeError(f"Error code: 400 - max_output_tokens is too large: this model supports at most {most_tokens}")
            items = rounds.pop(0)

            async def stream():
                for item in items:
                    yield item
            return stream()

    monkeypatch.setattr(real, "AsyncOpenAI", lambda api_key=None: obj(responses=Responses()))
    return calls


async def payloads(stream):
    return [json.loads(c[6:]) async for c in stream if c.startswith("data: {")]


@pytest.mark.asyncio
async def test_openai_stream_sends_the_drawing(drawing, monkeypatch):
    sid, _ = drawing
    calls = fake_openai(monkeypatch)
    sent = await payloads(server._stream_openai(
        "k", "gpt-5.5", "SYS", [{"role": "user", "content": "gasket"}],
        server._sessions[sid], True, viewer=True))
    parts = [p["part"] for p in sent if "part" in p]
    assert len(parts) == 1 and parts[0]["drawing"] is True and parts[0]["version"] == 1
    assert {"tool_call": "make_drawing"} in sent
    assert [t["name"] for t in calls[0]["tools"]] == ["make_drawing", "make_drawing_set"]
    # OpenAI refuses a description over 1,024 characters, so the instructions are in the system message.
    assert all(len(t["description"]) <= 1024 for c in calls for t in c["tools"])
    assert calls[0]["instructions"].startswith("SYS\n") and all(
        guide in calls[0]["instructions"] for guide in (server._DRAWING_GUIDE, server._SET_GUIDE))
    assert calls[0]["max_output_tokens"] == 64000

    # Nothing is kept at OpenAI, so the model's reasoning goes back to it along with the call it led to.
    assert calls[0]["store"] is False and calls[0]["tools"] == calls[1]["tools"]
    question, thought, call, answer = calls[1]["input"]
    assert question == {"role": "user", "content": "gasket"}
    assert thought["encrypted_content"] == "sealed" and call["id"] == "fc_1" and answer["call_id"] == call["call_id"]

    # The model is shown its drawing, after the tool's answer in words; the client isn't.
    words, picture = answer["output"][:2]
    assert json.loads(words["text"])["drawn"] is True
    assert picture["type"] == "input_image" and picture["image_url"].startswith("data:image/png;base64,iVBOR")
    assert "base64" not in json.dumps(sent)


@pytest.mark.asyncio
async def test_a_model_that_cannot_see_pictures_still_answers(drawing, monkeypatch):
    sid, _ = drawing
    calls = fake_openai(monkeypatch, refuses_pictures=True)
    sent = await payloads(server._stream_openai(
        "k", "gpt-5.5", "SYS", [{"role": "user", "content": "gasket"}], server._sessions[sid], True))
    assert {"content": "Drew it."} in sent and not any("error" in p for p in sent)
    assert len(calls) == 3 and json.loads(calls[2]["input"][-1]["output"])["drawn"] is True


@pytest.mark.asyncio
async def test_a_recipe_too_long_for_one_answer_is_asked_for_in_pieces(drawing, monkeypatch):
    sid, _ = drawing
    calls = fake_openai(monkeypatch, cut_off=True)
    sent = await payloads(server._stream_openai(
        "k", "gpt-5.5", "SYS", [{"role": "user", "content": "gasket"}], server._sessions[sid], True))
    assert {"content": "Drew it."} in sent and not any("part" in p or "error" in p for p in sent)
    _, call, answer = calls[1]["input"]                # without the reasoning, which goes only with the whole call
    assert call["arguments"] == "{}" and "id" not in call       # half a recipe isn't valid JSON
    assert "cut off" in json.loads(answer["output"])["error"]


@pytest.mark.asyncio
async def test_a_model_that_cannot_write_as_much_is_asked_for_less(drawing, monkeypatch):
    sid, _ = drawing
    calls = fake_openai(monkeypatch, most_tokens=16384)
    sent = await payloads(server._stream_openai(
        "k", "gpt-4o", "SYS", [{"role": "user", "content": "gasket"}], server._sessions[sid], True))
    assert any("part" in p for p in sent) and not any("error" in p for p in sent)
    assert [c["max_output_tokens"] for c in calls] == [64000, 16000, 16000]


def fake_claude(monkeypatch, first_stop="tool_use", most_tokens=10**6):
    """A Claude client that draws the gasket and then answers. Returns the requests it got."""
    pytest.importorskip("anthropic")
    import anthropic as real

    use = obj(type="tool_use", id="tu_1", name="make_drawing", input=GASKET if first_stop == "tool_use" else {})
    rounds = [obj(stop_reason=first_stop, content=[use]),
              obj(stop_reason="end_turn", content=[obj(type="text", text="Drew it.")])]
    calls = []

    class Refused(real.BadRequestError):
        def __init__(self, text): Exception.__init__(self, text)

    class Stream:
        def __init__(self, final): self.final = final
        async def __aenter__(self):
            if calls[-1]["max_tokens"] > most_tokens:
                rounds.insert(0, self.final)
                raise Refused(f"max_tokens: {calls[-1]['max_tokens']} > {most_tokens}, which is the maximum")
            return self
        async def __aexit__(self, *exc): return False
        def __aiter__(self):
            async def none():
                for nothing in ():
                    yield nothing
            return none()
        async def get_final_message(self): return self.final

    class Messages:
        def stream(self, **kw):
            calls.append({**kw, "messages": list(kw["messages"])})
            return Stream(rounds.pop(0))

    monkeypatch.setattr(real, "AsyncAnthropic", lambda api_key=None: obj(messages=Messages()))
    return calls


@pytest.mark.asyncio
async def test_claude_is_shown_the_drawing(drawing, monkeypatch):
    sid, _ = drawing
    calls = fake_claude(monkeypatch)
    sent = await payloads(server._stream_anthropic(
        "k", "claude-opus-5", "SYS", [{"role": "user", "content": "gasket"}], server._sessions[sid], True))
    assert any("part" in p for p in sent) and not any("error" in p for p in sent)
    words, picture = calls[1]["messages"][-1]["content"][0]["content"]
    assert json.loads(words["text"])["drawn"] is True and "_images" not in words["text"]
    assert picture["source"]["media_type"] == "image/png" and picture["source"]["data"].startswith("iVBOR")


@pytest.mark.asyncio
async def test_claude_recovers_from_a_cut_off_recipe_and_a_smaller_budget(drawing, monkeypatch):
    sid, _ = drawing
    calls = fake_claude(monkeypatch, first_stop="max_tokens", most_tokens=32000)
    sent = await payloads(server._stream_anthropic(
        "k", "claude-opus-4-1", "SYS", [{"role": "user", "content": "gasket"}], server._sessions[sid], True))
    assert not any("part" in p or "error" in p for p in sent)
    assert [c["max_tokens"] for c in calls] == [64000, 16000, 16000]
    answer = calls[2]["messages"][-1]["content"][0]
    assert answer["is_error"] is True and "cut off" in json.dumps(answer["content"])


def test_a_sheet_is_sent_as_the_paper_to_show(client, drawing):
    sid, _ = drawing
    session = server._sessions[sid]
    server._execute_tool(session, "make_drawing", GASKET)
    assert "sheet" not in client.get(f"/drawing/{sid}").json()
    server._execute_tool(session, "make_drawing",
                         {**GASKET, "steps": GASKET["steps"] + [{"op": "sheet", "size": "A4"}]})
    sheet = client.get(f"/drawing/{sid}").json()["sheet"]
    x0, y0, x1, y1 = sheet["box"]
    assert round(x1 - x0) == 297 and round(y1 - y0) == 210 and sheet["mm"] == 297


def test_the_instructions_name_every_step_there_is():
    from cadvert.draw import _FIELDS, build_drawing

    ops = server.DRAW_TOOL["function"]["parameters"]["properties"]["steps"]["items"]["properties"]["op"]["enum"]
    assert set(ops) == set(_FIELDS) - {"lines", "cover"}          # made by planset, not by the model
    for op in ops:
        assert op in server._DRAWING_GUIDE
    assert build_drawing(GASKET).sheet is None          # a sheet is asked for, never added
