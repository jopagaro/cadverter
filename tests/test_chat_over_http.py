"""The chat with each company's own library, over HTTP, against a stand-in that refuses what the real
one refuses (windows/tests/stub_model.py). What is sent is also held against OpenAI's published types."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("openai")
pytest.importorskip("anthropic")
pytest.importorskip("ezdxf")
from fastapi.testclient import TestClient  # noqa: E402

from cadvert import server  # noqa: E402

sys.path.insert(0, str(Path(__file__).parents[1] / "windows" / "tests"))
import stub_model  # noqa: E402

MODELS = [("openai", m) for m, _ in server.SUGGESTED_OPENAI_MODELS] + \
         [("anthropic", m) for m, _ in server.SUGGESTED_ANTHROPIC_MODELS]


@pytest.fixture(scope="module")
def stub():
    return stub_model.start()


@pytest.fixture
def ask(stub, monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", f"{stub}/v1")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", stub)
    stub_model.SEEN.clear()
    client = TestClient(server.app)

    def ask(sid, provider, model, *messages):
        r = client.post(f"/chat/{sid}", headers={
            "X-Provider": provider, "X-Model": model, "X-OpenAI-Key": "sk-stub", "X-Anthropic-Key": "sk-ant-stub"},
            json={"viewer": True, "messages": [{"role": ("user", "assistant")[i % 2], "content": m}
                                               for i, m in enumerate(messages)]})
        assert r.status_code == 200
        assert r.text.endswith("data: [DONE]\n\n"), r.text[-600:]
        sent = [json.loads(line[6:]) for line in r.text.splitlines() if line.startswith("data: {")]
        assert not any("error" in p for p in sent), sent
        assert "mounting plate" in "".join(p.get("content", "") for p in sent)
        return [p["part"] for p in sent if "part" in p], [p["tool_call"] for p in sent if "tool_call" in p]

    ask.client = client
    return ask


@pytest.mark.parametrize("provider,model", MODELS)
def test_designing_with_every_model_offered(ask, provider, model):
    sid = ask.client.post("/design").json()["session_id"]
    parts, tools = ask(sid, provider, model, "a plate")
    assert tools == ["build_part"] and parts[0]["version"] == 1
    # A change, then a question that lights something up, with the conversation so far.
    parts, _ = ask(sid, provider, model, "a plate", "Here it is.", "make it thicker")
    assert parts[0]["version"] == 2
    ask.client.delete(f"/session/{sid}")

    if provider == "openai":
        assert len(stub_model.SEEN) == 4
        for path, body in stub_model.SEEN:
            assert path == "/v1/responses" and body["store"] is False
            fits_openai(body)


@pytest.mark.parametrize("provider,model", [MODELS[2], MODELS[-1]])
def test_drawing_with_either(ask, provider, model):
    sid = ask.client.post("/design", json={"kind": "drawing"}).json()["session_id"]
    parts, tools = ask(sid, provider, model, "a gasket")
    assert tools == ["make_drawing"] and parts[0]["drawing"] is True
    if provider == "openai":
        fits_openai(stub_model.SEEN[-1][1])
        assert [o["type"] for o in stub_model.SEEN[-1][1]["input"][-1]["output"]][:2] == ["input_text", "input_image"]


def fits_openai(body: dict) -> None:
    """Hold a request against the types OpenAI publishes for it, names and values."""
    from openai.types.responses import FunctionToolParam, ResponseInputItemParam
    from openai.types.responses.response_create_params import ResponseCreateParamsStreaming
    from pydantic import TypeAdapter
    from typing_extensions import get_type_hints

    assert set(body) <= set(get_type_hints(ResponseCreateParamsStreaming))
    TypeAdapter(ResponseCreateParamsStreaming).validate_python(body)
    for tool in body["tools"]:
        assert set(tool) <= set(get_type_hints(FunctionToolParam))
        TypeAdapter(FunctionToolParam).validate_python(tool, strict=True)
    for item in body["input"]:
        TypeAdapter(ResponseInputItemParam).validate_python(item)


def test_the_old_way_is_refused_as_openai_refuses_it(stub):
    """The stand-in answers tools on chat completions with the words a user was sent."""
    import openai
    client = openai.OpenAI(api_key="sk-stub", base_url=f"{stub}/v1", max_retries=0)
    with pytest.raises(openai.BadRequestError, match="Function tools with reasoning_effort are not supported"):
        client.chat.completions.create(model="gpt-5.6-terra", messages=[{"role": "user", "content": "x"}],
                                       tools=[{"type": "function", "function": server.BUILD_TOOL["function"]}])


@pytest.mark.parametrize("provider,vendor", [("openai", "OpenAI"), ("anthropic", "Claude")])
def test_a_refusal_is_told_in_plain_words(ask, monkeypatch, provider, vendor):
    refuse = lambda *_: "You exceeded your current quota."          # noqa: E731
    monkeypatch.setattr(stub_model, "refused_by_openai", refuse)
    monkeypatch.setattr(stub_model, "refused_by_claude", refuse)
    sid = ask.client.post("/design").json()["session_id"]
    r = ask.client.post(f"/chat/{sid}", json={"messages": [{"role": "user", "content": "a plate"}]},
                        headers={"X-Provider": provider, "X-OpenAI-Key": "sk-stub", "X-Anthropic-Key": "sk-ant-stub"})
    assert json.loads(r.text.strip()[6:]) == {"error": f"{vendor} answered: You exceeded your current quota."}


@pytest.mark.parametrize("why,says", [("max_output_tokens", "used up its whole answer"), ("content_filter", "content filter"),
                                      (None, "ended in the middle")])
def test_an_answer_that_never_came_says_so(ask, monkeypatch, why, says):
    def openai(self, body):
        event = {"type": "response.incomplete", "sequence_number": 0, "response": {
            "id": "r", "object": "response", "output": [], "status": "incomplete", "error": None,
            "incomplete_details": {"reason": why}}}
        yield f"data: {json.dumps(event)}\n\n" if why else ": nothing\n\n"

    monkeypatch.setattr(stub_model.Handler, "openai", openai)
    sid = ask.client.post("/design").json()["session_id"]
    r = ask.client.post(f"/chat/{sid}", json={"messages": [{"role": "user", "content": "a plate"}]},
                        headers={"X-Provider": "openai", "X-OpenAI-Key": "sk-stub"})
    assert says in json.loads(r.text.strip()[6:])["error"]
