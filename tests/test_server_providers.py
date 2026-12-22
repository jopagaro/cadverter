"""Provider plumbing in cadvert.server: OpenAI + Anthropic share one tool set and one SSE
vocabulary; /tool exposes the geometry tools to clients that run the LLM themselves."""
import json
import os

import pytest

os.environ.setdefault("DISABLE_AUTH", "1")

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from cadvert import server  # noqa: E402


@pytest.fixture
def client():
    return TestClient(server.app)


def test_anthropic_tool_translation():
    tools = server._anthropic_tools()
    names = {t["name"] for t in tools}
    assert names == server.TOOL_NAMES
    for t in tools:
        assert set(t) == {"name", "description", "input_schema"}
        assert t["input_schema"]["type"] == "object"
    by_name = {t["name"]: t for t in tools}
    assert by_name["get_feature"]["input_schema"]["required"] == ["feature_id"]


@pytest.mark.parametrize("hdr,model,expected", [
    # Provider inferred from the model name when the header is absent.
    (None, "gpt-5.6-terra", ("openai", "gpt-5.6-terra")),
    (None, "claude-opus-5", ("anthropic", "claude-opus-5")),
    ("ANTHROPIC", "claude-sonnet-5", ("anthropic", "claude-sonnet-5")),
    # An unrecognised header still infers from the model.
    ("bogus", "claude-haiku-4-5", ("anthropic", "claude-haiku-4-5")),
    # The header wins over the name when both are given — the caller knows best.
    ("anthropic", "some-new-claude", ("anthropic", "some-new-claude")),
    # Only an empty model falls back.
    (None, "", ("openai", server.DEFAULT_OPENAI_MODEL)),
    ("anthropic", None, ("anthropic", server.DEFAULT_ANTHROPIC_MODEL)),
])
def test_resolve_provider(hdr, model, expected):
    assert server._resolve_provider(hdr, model) == expected


def test_config_lists_providers_and_tools(client):
    cfg = client.get("/config").json()
    assert set(cfg["providers"]) == {"openai", "anthropic"}
    assert cfg["providers"]["anthropic"]["default_model"] == "claude-opus-5"
    assert "get_feature" in cfg["tools"]
    assert isinstance(cfg["providers"]["anthropic"]["available"], bool)
    assert cfg["local_only"] is True


def test_tools_endpoint(client):
    tools = client.get("/tools").json()
    assert {t["name"] for t in tools} == server.TOOL_NAMES
    assert all("parameters" in t for t in tools)


def test_tool_endpoint_routes_to_executor(client, monkeypatch):
    server._sessions["t1"] = {"graph": None, "features": [], "units": "mm", "is_mesh": False}
    calls = []

    def fake_exec(session, name, args):
        calls.append((name, args))
        return {"ok": True, "echo": args}

    monkeypatch.setattr(server, "_execute_tool", fake_exec)
    r = client.post("/tool/t1", json={"name": "get_feature", "arguments": {"feature_id": "hole_1"}})
    assert r.status_code == 200
    assert r.json() == {"ok": True, "echo": {"feature_id": "hole_1"}}
    assert calls == [("get_feature", {"feature_id": "hole_1"})]

    assert client.post("/tool/t1", json={"name": "nope", "arguments": {}}).status_code == 400
    assert client.post("/tool/t1", json={"name": "get_face", "arguments": "F1"}).status_code == 400
    assert client.post("/tool/missing", json={"name": "get_face", "arguments": {}}).status_code == 404
    server._sessions.pop("t1", None)


def test_chat_without_a_key_asks_for_one(client):
    """No accounts, no quotas — the only reason chat stops is a missing key."""
    server._sessions["c1"] = {"message_count": 0, "tier0": "PART: x", "is_mesh": False}
    saved_openai, saved_anthropic = server.SERVER_OPENAI_KEY, server.SERVER_ANTHROPIC_KEY
    server.SERVER_OPENAI_KEY = server.SERVER_ANTHROPIC_KEY = None
    try:
        r = client.post("/chat/c1", json={"messages": [{"role": "user", "content": "hi"}]},
                        headers={"X-Provider": "anthropic", "X-Model": "claude-opus-5"})
        assert r.status_code == 400
        detail = r.json()["detail"]
        assert detail["error"] == "api_key_required"
        assert detail["provider"] == "anthropic"
        assert "Anthropic" in detail["message"]

        # A key in the header is enough; no sign-in, no plan.
        r = client.post("/chat/c1", json={"messages": [{"role": "user", "content": "hi"}]},
                        headers={"X-Provider": "anthropic", "X-Anthropic-Key": "sk-ant-x"})
        assert r.status_code == 200      # streams, then errors inside the stream on a bad key
    finally:
        server.SERVER_OPENAI_KEY, server.SERVER_ANTHROPIC_KEY = saved_openai, saved_anthropic
        server._sessions.pop("c1", None)


def test_config_reports_local_only(client):
    cfg = client.get("/config").json()
    assert cfg["local_only"] is True
    assert set(cfg["providers"]) == {"openai", "anthropic"}
    assert "max_file_mb" in cfg
    # Nothing about accounts, plans or payment survives.
    assert not any(k in cfg for k in ("disable_auth", "stripe_enabled", "stripe_byok_enabled"))


def test_no_account_or_payment_routes_remain(client):
    for path in ("/auth/verify", "/create-checkout", "/stripe-webhook"):
        assert client.post(path, json={}).status_code == 404, f"{path} should be gone"


# ── Anthropic stream translation, with a fake SDK (no network, no key) ─────────

class _Block:
    def __init__(self, **kw): self.__dict__.update(kw)

class _Event:
    def __init__(self, **kw): self.__dict__.update(kw)

class _FakeStream:
    """Mimics `async with client.messages.stream(...) as stream` for one round."""
    def __init__(self, events, final):
        self._events, self._final = events, final
    async def __aenter__(self): return self
    async def __aexit__(self, *a): return False
    def __aiter__(self):
        async def gen():
            for e in self._events:
                yield e
        return gen()
    async def get_final_message(self): return self._final

class _FakeMessages:
    def __init__(self, rounds): self.rounds = list(rounds); self.calls = []
    def stream(self, **kwargs):
        self.calls.append(kwargs)
        return self.rounds.pop(0)

class _FakeAnthropic:
    instances = []
    def __init__(self, api_key=None):
        self.api_key = api_key
        self.messages = _FakeAnthropic.next_messages
        _FakeAnthropic.instances.append(self)


@pytest.mark.asyncio
async def test_stream_anthropic_tool_loop(monkeypatch):
    pytest.importorskip("anthropic")
    import anthropic as real

    # Round 1: Claude asks for a tool. Round 2: Claude answers with text.
    tool_use = _Block(type="tool_use", id="toolu_1", name="get_feature", input={"feature_id": "hole_1"})
    round1 = _FakeStream(
        events=[_Event(type="content_block_start", content_block=tool_use)],
        final=_Block(stop_reason="tool_use", content=[tool_use]),
    )
    round2 = _FakeStream(
        events=[
            _Event(type="content_block_delta", delta=_Block(type="text_delta", text="d=8.000 ")),
            _Event(type="content_block_delta", delta=_Block(type="text_delta", text="mm")),
        ],
        final=_Block(stop_reason="end_turn", content=[_Block(type="text", text="d=8.000 mm")]),
    )
    _FakeAnthropic.next_messages = _FakeMessages([round1, round2])
    monkeypatch.setattr(real, "AsyncAnthropic", _FakeAnthropic)

    executed = []
    monkeypatch.setattr(server, "_execute_tool", lambda s, n, a: executed.append((n, a)) or {"diameter": 8.0})

    out = []
    async for chunk in server._stream_anthropic("sk-ant-test", "claude-opus-5", "SYS",
                                                [{"role": "user", "content": "hole sizes?"}], {}, True):
        out.append(chunk)

    payloads = [json.loads(c[6:]) for c in out if c.startswith("data: ") and c.strip() != "data: [DONE]"]
    assert payloads[0] == {"tool_call": "get_feature"}
    assert "".join(p.get("content", "") for p in payloads) == "d=8.000 mm"
    assert out[-1] == "data: [DONE]\n\n"
    assert executed == [("get_feature", {"feature_id": "hole_1"})]

    # Second request carried the assistant tool_use turn + a tool_result user turn, with tools attached.
    calls = _FakeAnthropic.next_messages.calls
    assert calls[0]["model"] == "claude-opus-5" and calls[0]["system"] == "SYS" and "tools" in calls[0]
    msgs = calls[1]["messages"]
    assert msgs[1]["role"] == "assistant" and msgs[2]["role"] == "user"
    tr = msgs[2]["content"][0]
    assert tr["type"] == "tool_result" and tr["tool_use_id"] == "toolu_1" and tr["is_error"] is False
    assert json.loads(tr["content"]) == {"diameter": 8.0}


@pytest.mark.asyncio
async def test_stream_anthropic_always_ends_with_an_answer(monkeypatch):
    """A model that keeps looking things up is made to answer on the last round, not left empty."""
    pytest.importorskip("anthropic")
    import anthropic as real

    def lookup(i):
        tu = _Block(type="tool_use", id=f"toolu_{i}", name="get_feature", input={})
        return _FakeStream(events=[_Event(type="content_block_start", content_block=tu)],
                           final=_Block(stop_reason="tool_use", content=[tu]))
    answer = _FakeStream(
        events=[_Event(type="content_block_delta", delta=_Block(type="text_delta", text="A lathe."))],
        final=_Block(stop_reason="end_turn", content=[_Block(type="text", text="A lathe.")]),
    )
    rounds = [lookup(i) for i in range(server.MAX_TOOL_ROUNDS)] + [answer]
    _FakeAnthropic.next_messages = _FakeMessages(rounds)
    monkeypatch.setattr(real, "AsyncAnthropic", _FakeAnthropic)
    monkeypatch.setattr(server, "_execute_tool", lambda s, n, a: {"ok": True})

    out = [c async for c in server._stream_anthropic("k", "claude-opus-5", "SYS",
                                                     [{"role": "user", "content": "what is it?"}], {}, True)]
    assert "A lathe." in "".join(out) and out[-1] == "data: [DONE]\n\n"

    calls = _FakeAnthropic.next_messages.calls
    assert len(calls) == server.MAX_TOOL_ROUNDS + 1
    assert all("tool_choice" not in c for c in calls[:-1])
    assert calls[-1]["tool_choice"] == {"type": "none"}
    last_results = calls[-1]["messages"][-1]["content"]
    assert last_results[-1] == {"type": "text", "text": server._LAST_ROUND_NOTE}


@pytest.mark.asyncio
async def test_stream_anthropic_refusal(monkeypatch):
    pytest.importorskip("anthropic")
    import anthropic as real
    _FakeAnthropic.next_messages = _FakeMessages([
        _FakeStream(events=[], final=_Block(stop_reason="refusal", content=[])),
    ])
    monkeypatch.setattr(real, "AsyncAnthropic", _FakeAnthropic)
    out = [c async for c in server._stream_anthropic("k", "claude-opus-5", "SYS",
                                                     [{"role": "user", "content": "x"}], {}, False)]
    assert '"error"' in out[-1]


# ── Cache: the sweep must see orphans, not just live sessions ────────────────

def test_sweep_removes_orphans_from_previous_runs(tmp_path, monkeypatch):
    """The original bug: cleanup walked only the in-memory table, so a session left
    behind when the app quit was invisible forever. Five-day-old files survived a
    one-day limit."""
    import time
    monkeypatch.setattr(server, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(server, "SESSION_TTL_HOURS", 24)

    orphan = tmp_path / "left-by-a-previous-run"
    orphan.mkdir()
    (orphan / "input.step").write_text("x" * 1024)
    import os
    old = time.time() - 200 * 3600
    os.utime(orphan, (old, old))

    fresh = tmp_path / "opened-just-now"
    fresh.mkdir()
    (fresh / "input.step").write_text("y" * 512)

    assert server._sweep_expired(startup=True) == 1
    assert not orphan.exists(), "the orphan should be gone"
    assert fresh.exists(), "a recent part must survive"


def test_cache_usage_reports_what_is_on_disk(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "UPLOAD_DIR", tmp_path)
    (tmp_path / "s1").mkdir()
    (tmp_path / "s1" / "input.step").write_bytes(b"0" * 2048)
    (tmp_path / "s2").mkdir()
    (tmp_path / "s2" / "view.png").write_bytes(b"0" * 1024)

    usage = server._cache_usage()
    assert usage["sessions"] == 2
    assert usage["files"] == 2
    assert usage["bytes"] == 3072
    assert usage["ttl_hours"] == server.SESSION_TTL_HOURS


def test_clear_cache_endpoint_empties_it(client, tmp_path, monkeypatch):
    monkeypatch.setattr(server, "UPLOAD_DIR", tmp_path)
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "f.png").write_bytes(b"0" * 4096)
    server._sessions["a"] = {"units": "mm"}

    r = client.delete("/cache")
    assert r.status_code == 200
    body = r.json()
    assert body["cleared_sessions"] == 1
    assert body["now"]["sessions"] == 0
    assert not server._sessions
    assert client.get("/cache").json()["sessions"] == 0


def test_data_dir_is_configurable(tmp_path):
    """The desktop app points this at its sandbox Caches directory."""
    import importlib, os
    saved = os.environ.get("CADVERT_DATA_DIR")
    try:
        os.environ["CADVERT_DATA_DIR"] = str(tmp_path / "parts")
        mod = importlib.reload(server)
        assert mod.UPLOAD_DIR == tmp_path / "parts"
    finally:
        if saved is None:
            os.environ.pop("CADVERT_DATA_DIR", None)
        else:
            os.environ["CADVERT_DATA_DIR"] = saved
        importlib.reload(server)


# ── Models: never silently answer with a model the caller did not ask for ────

def test_unknown_model_is_passed_through_not_swapped():
    """The old behaviour quietly substituted a cheaper default, so a user could ask for
    their best model and be answered by another one without being told. Model names
    change constantly; forwarding and letting the provider reject is honest."""
    assert server._resolve_provider(None, "gpt-6-astra") == ("openai", "gpt-6-astra")
    assert server._resolve_provider(None, "claude-fable-5-1") == ("anthropic", "claude-fable-5-1")
    assert server._resolve_provider("openai", "something-released-tomorrow") == \
        ("openai", "something-released-tomorrow")


def test_empty_model_falls_back_to_a_default():
    prov, model = server._resolve_provider("anthropic", "")
    assert (prov, model) == ("anthropic", server.DEFAULT_ANTHROPIC_MODEL)
    prov, model = server._resolve_provider(None, None)
    assert (prov, model) == ("openai", server.DEFAULT_OPENAI_MODEL)


def test_models_endpoint_falls_back_without_a_key(client, monkeypatch):
    monkeypatch.setattr(server, "SERVER_OPENAI_KEY", None)
    monkeypatch.setattr(server, "SERVER_ANTHROPIC_KEY", None)
    for provider, expected in (("openai", "gpt-6-astra"), ("anthropic", "claude-fable-5-1")):
        body = client.get(f"/models?provider={provider}").json()
        assert body["live"] is False
        assert expected in [m["id"] for m in body["models"]]


def test_models_endpoint_rejects_an_unknown_provider(client):
    assert client.get("/models?provider=bogus").status_code == 400


def test_suggested_models_are_current():
    """A stale picker is the whole problem this endpoint exists to solve."""
    openai_ids = {m for m, _ in server.SUGGESTED_OPENAI_MODELS}
    anthropic_ids = {m for m, _ in server.SUGGESTED_ANTHROPIC_MODELS}
    assert {"gpt-6-astra", "gpt-5.6-sol"} <= openai_ids
    assert {"claude-fable-5-1", "claude-opus-5"} <= anthropic_ids
    # Retired generations must not linger in the picker.
    assert not any(m.startswith(("gpt-4o", "gpt-4.1")) for m in openai_ids)
    assert "claude-sonnet-4-6" not in anthropic_ids


def test_answer_style_for_everyone_chart_format_only_for_rich_clients():
    plain = server._system_prompt("PART: x")
    rich = server._system_prompt("PART: x", rich=True)
    for prompt in (plain, rich):
        assert "HOW TO ANSWER" in prompt
        assert prompt.rstrip().endswith("</PART_SUMMARY>")
    assert "```chart" not in plain      # the web page would show the JSON as raw text
    assert "```chart" in rich


def test_chat_passes_the_rich_flag_to_the_prompt(client, monkeypatch):
    seen = {}

    async def fake_stream(api_key, model, system_msg, user_messages, session, use_tools, viewer=False):
        seen["system"] = system_msg
        seen["viewer"] = viewer
        yield "data: [DONE]\n\n"

    monkeypatch.setattr(server, "_stream_anthropic", fake_stream)
    server._sessions["r1"] = {"message_count": 0, "tier0": "PART: x", "is_mesh": False}
    try:
        for rich in (False, True):
            r = client.post("/chat/r1", json={"messages": [{"role": "user", "content": "hi"}], "rich": rich},
                            headers={"X-Provider": "anthropic", "X-Anthropic-Key": "sk-ant-x"})
            assert r.status_code == 200
            assert ("```chart" in seen["system"]) is rich
    finally:
        server._sessions.pop("r1", None)


def test_openui_rules_only_for_rich_clients_that_ask():
    plain = server._system_prompt("PART: x", rich=True)
    asked = server._system_prompt("PART: x", rich=True, ui="openui")
    assert "openui-lang" not in plain                    # the Mac app's prompt is unchanged
    assert "openui-lang" in asked and "Spec(label: string" in asked
    assert asked.index("openui-lang") < asked.index("<PART_SUMMARY>")
    assert "openui-lang" not in server._system_prompt("PART: x", ui="openui")      # plain text
    assert "openui-lang" not in server._system_prompt("PART: x", rich=True, ui="other")
    session = {"recipe": None, "graph": None}
    assert "Assumptions(items" in server._design_prompt(session, rich=True, ui="openui")
    assert "Assumptions(items" in server._design_prompt({**session, "drawing": True}, rich=True, ui="openui")
    assert "Assumptions(items" in server._opened_drawing_prompt("DXF", rich=True, ui="openui")


def test_chat_passes_the_ui_flag_to_the_prompt(client, monkeypatch):
    seen = {}

    async def fake_stream(api_key, model, system_msg, user_messages, session, use_tools, viewer=False):
        seen["system"] = system_msg
        yield "data: [DONE]\n\n"

    monkeypatch.setattr(server, "_stream_anthropic", fake_stream)
    server._sessions["u1"] = {"message_count": 0, "tier0": "PART: x", "is_mesh": False}
    try:
        for ui in (None, "openui"):
            r = client.post("/chat/u1", json={"messages": [{"role": "user", "content": "hi"}], "rich": True, "ui": ui},
                            headers={"X-Provider": "anthropic", "X-Anthropic-Key": "sk-ant-x"})
            assert r.status_code == 200
            assert ("```openui-lang" in seen["system"]) is (ui == "openui")
    finally:
        server._sessions.pop("u1", None)


def test_show_in_viewer_is_only_for_clients_with_a_3d_view(client, monkeypatch):
    assert server.SHOW_TOOL_NAME not in {t["name"] for t in server._anthropic_tools()}
    assert server.SHOW_TOOL_NAME in {t["name"] for t in server._anthropic_tools(viewer=True)}
    assert server.SHOW_TOOL_NAME not in {t["name"] for t in client.get("/tools").json()}
    assert "show_in_viewer" not in server._system_prompt("PART: x", rich=True)
    assert "show_in_viewer" in server._system_prompt("PART: x", rich=True, viewer=True)

    seen = {}

    async def fake_stream(api_key, model, system_msg, user_messages, session, use_tools, viewer=False):
        seen["viewer"], seen["system"] = viewer, system_msg
        yield "data: [DONE]\n\n"

    monkeypatch.setattr(server, "_stream_anthropic", fake_stream)
    server._sessions["v1"] = {"message_count": 0, "tier0": "PART: x", "is_mesh": False}
    server._sessions["v2"] = {"message_count": 0, "tier0": "PART: x", "is_mesh": True}
    try:
        for sid, asked, expected in (("v1", False, False), ("v1", True, True), ("v2", True, False)):
            r = client.post(f"/chat/{sid}", json={"messages": [{"role": "user", "content": "hi"}], "viewer": asked},
                            headers={"X-Provider": "anthropic", "X-Anthropic-Key": "sk-ant-x"})
            assert r.status_code == 200
            assert seen["viewer"] is expected                      # a mesh file has no face IDs to show
            assert ("show_in_viewer" in seen["system"]) is expected
    finally:
        server._sessions.pop("v1", None)
        server._sessions.pop("v2", None)


@pytest.mark.asyncio
async def test_stream_sends_the_highlight_to_the_app_not_the_model(monkeypatch):
    pytest.importorskip("anthropic")
    import anthropic as real

    show = _Block(type="tool_use", id="toolu_1", name="show_in_viewer", input={"targets": ["F3", "F9"]})
    round1 = _FakeStream(events=[_Event(type="content_block_start", content_block=show)],
                         final=_Block(stop_reason="tool_use", content=[show]))
    round2 = _FakeStream(
        events=[_Event(type="content_block_delta", delta=_Block(type="text_delta", text="The web."))],
        final=_Block(stop_reason="end_turn", content=[_Block(type="text", text="The web.")]),
    )
    _FakeAnthropic.next_messages = _FakeMessages([round1, round2])
    monkeypatch.setattr(real, "AsyncAnthropic", _FakeAnthropic)
    monkeypatch.setattr(server, "_execute_tool", lambda s, n, a: {
        "shown": a["targets"], "faces": 2, "_highlight": {"faces": [3, 9], "label": "Thinnest wall"}})

    out = [c async for c in server._stream_anthropic("k", "claude-opus-5", "SYS",
                                                     [{"role": "user", "content": "thinnest wall?"}], {}, True,
                                                     viewer=True)]
    payloads = [json.loads(c[6:]) for c in out if c.startswith("data: ") and c.strip() != "data: [DONE]"]
    assert {"highlight": {"faces": [3, 9], "label": "Thinnest wall"}} in payloads
    assert "show_in_viewer" in {t["name"] for t in _FakeAnthropic.next_messages.calls[0]["tools"]}

    told = json.loads(_FakeAnthropic.next_messages.calls[1]["messages"][-1]["content"][0]["content"])
    assert told == {"shown": ["F3", "F9"], "faces": 2}       # the face list is for the app only


# ── Long conversations ────────────────────────────────────────────────────────

@pytest.mark.parametrize("provider", ["anthropic", "openai"])
def test_long_chats_keep_going(client, monkeypatch, provider):
    """A chat is cut to its last 30 messages, and Claude takes only one that starts with a question:
    from the 16th question on, the cut used to start with an answer and the chat stopped working.
    A long answer stopped it too, as if the user had typed too much."""
    sent = []

    async def fake_stream(key, model, system, messages, *args, **kwargs):
        sent.append(messages)
        yield "data: [DONE]\n\n"

    monkeypatch.setattr(server, f"_stream_{provider}", fake_stream)
    monkeypatch.setitem(server._sessions, "long", {"tier0": "PART: x", "is_mesh": False})
    headers = {"X-Provider": provider, "X-OpenAI-Key": "sk-x", "X-Anthropic-Key": "sk-ant-x"}

    def ask(messages):
        return client.post("/chat/long", json={"messages": messages}, headers=headers)

    history = []
    for n in range(1, 41):
        history.append({"role": "user", "content": f"question {n}"})
        assert ask(history).status_code == 200
        assert sent[-1][0]["role"] == "user", f"question {n}: the chat starts with an answer"
        assert sent[-1][-1]["content"] == f"question {n}"
        assert len(sent[-1]) >= min(len(history), server.MAX_HISTORY_MESSAGES - 1)
        history.append({"role": "assistant", "content": "x" * (server.MAX_MESSAGE_CHARS + 1)})

    history.append({"role": "user", "content": "x" * (server.MAX_MESSAGE_CHARS + 1)})
    assert ask(history).status_code == 400        # what the user types still has a limit
