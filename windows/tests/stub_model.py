"""A stand-in for OpenAI and Anthropic, so the whole design loop runs in tests without a key or
a bill. It speaks both streaming APIs on one local port: point OPENAI_BASE_URL at ``/v1`` and
ANTHROPIC_BASE_URL at ``/``.

It follows a script rather than thinking: offered build_part it builds a plate with four
holes (a thicker one if asked), or an assembly if the question has that word in it; offered
make_drawing it draws a gasket, or the plans of a cabin if asked for plans; and once it has the
tool's result, or on any other question, it answers in text. It refuses what the real ones refuse:
tools on OpenAI's chat completions, reasoning that comes back changed or without the call it led to,
and tools or instructions that change between two steps of an answer.

    python windows/tests/stub_model.py 8900      # to try the app by hand
"""

from __future__ import annotations

import hashlib
import json
import sys
import threading
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def plate(thickness: float) -> dict:
    return {"name": "Mounting plate", "steps": [
        {"op": "box", "size": [80, 50, thickness]},
        {"op": "hole", "diameter": 5.5,
         "at": [[x, y, thickness] for x in (-32, 32) for y in (-17, 17)]},
        {"op": "fillet", "radius": 6, "edges": {"parallel_to": "z", "type": "line"}},
    ]}


GASKET = {"name": "Gasket", "units": "mm", "steps": [
    {"op": "rect", "center": [0, 0], "size": [120, 80], "corner_radius": 8},
    {"op": "circle", "center": [0, 0], "diameter": 40, "center_mark": True, "callout": True},
    {"op": "circle", "center": [-50, -30], "diameter": 6.6, "center_mark": True, "callout": "4x Ø<> THRU",
     "pattern": {"type": "linear", "direction": [1, 0], "count": 2, "spacing": 100,
                 "direction2": [0, 1], "count2": 2, "spacing2": 60}},
    {"op": "dimension", "from": [-60, -40], "to": [60, -40], "side": "bottom"},
    {"op": "dimension", "from": [60, -40], "to": [60, 40], "side": "right"},
    {"op": "notes", "items": ["REMOVE ALL BURRS"]},
    {"op": "sheet", "size": "A4", "title": "Gasket", "material": "EPDM 2 mm"},
]}

BOX = {"name": "Project box", "parts": {
    "base": {"color": "#8aa0b4", "steps": [
        {"op": "box", "size": [80, 50, 20]},
        {"op": "shell", "thickness": 3, "open": ["+z"]},
        {"op": "cylinder", "diameter": 10, "height": 18, "base": [-32, 0, 1]},
        {"op": "cylinder", "diameter": 10, "height": 18, "base": [32, 0, 1]},
        {"op": "hole", "id": "bolts", "diameter": 3.3, "depth": 12, "at": [[-32, 0, 19], [32, 0, 19]]}]},
    "lid": {"color": "#d08030", "steps": [
        {"op": "box", "size": [80, 50, 3]},
        {"op": "hole", "id": "bolts", "diameter": 4.5, "at": [[-32, 0, 3], [32, 0, 3]]}]},
    "screw": {"standard": "socket_head_screw", "size": "M4", "length": 10},
}, "place": [
    {"part": "base"},
    {"part": "lid", "at": [0, 0, 20]},
    {"part": "screw", "to": "lid.bolts"},
]}

CABIN = {"name": "Lakeside cabin", "units": "mm", "size": "A3",
         "project": {"project": "Lakeside cabin", "revision": "A"},
         "building": {
             "levels": [{"name": "Ground", "height": 2400,
                         "walls": [{"type": "exterior", "points": [[0, 0], [8000, 0], [8000, 6000], [0, 6000]]},
                                   {"type": "interior", "points": [[5000, 0], [5000, 6000]]}],
                         "openings": [{"type": "door", "at": [2500, 0]}, {"type": "window", "at": [0, 3000]},
                                      {"type": "window", "at": [8000, 3000]}, {"type": "door", "at": [5000, 1500]}],
                         "rooms": [{"name": "Living", "at": [2500, 3000]}, {"name": "Bedroom", "at": [6500, 3000]}]}],
             "roof": {"type": "gable", "pitch": 35}},
         "sheets": [{"view": "floor_plan", "level": "Ground"}, {"view": "elevation", "side": "south"},
                    {"view": "section", "axis": "x", "at": 2500}]}

ANSWER = ("### Done\n\nA **mounting plate** with four clearance holes.\n\n"
          "| Feature | Size |\n|---|---|\n| Plate | 80 × 50 mm |\n| Holes | 4 × ∅5.5 mm |\n\n"
          "- Corners rounded to 6 mm\n- `hole_1` is the first hole\n")


def decide(offered: set[str], question: str, has_result: bool) -> tuple[str, dict] | str:
    if has_result:
        return ANSWER
    if "make_drawing_set" in offered and "plans" in question.lower():
        return "make_drawing_set", CABIN
    if "make_drawing" in offered:
        return "make_drawing", GASKET
    if "build_assembly" in offered and "assembly" in question.lower():
        return "build_assembly", BOX
    if "build_part" in offered:
        return "build_part", plate(10 if "thick" in question.lower() else 6)
    if "show_in_viewer" in offered and "which" in question.lower():
        return "show_in_viewer", {"targets": ["hole_1"], "label": "First hole"}
    return ANSWER


SEEN: deque[tuple[str, dict]] = deque(maxlen=50)      # the last requests: where to, and what


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"      # the end of the reply is the end of the connection

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        path = self.path.split("?")[0]
        SEEN.append((path, body))
        anthropic = path.endswith("/messages")
        wrong = refused_by_claude(body) if anthropic else refused_by_openai(body, path)
        if wrong:
            error = {"message": wrong, "type": "invalid_request_error"}
            data = json.dumps({"type": "error", "error": error} if anthropic else {"error": {**error, "code": None}}).encode()
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for event in (self.anthropic if anthropic else self.openai)(body):
            self.wfile.write(event.encode())
            self.wfile.flush()

    def do_GET(self):                  # /models
        data = json.dumps({"data": [], "object": "list", "has_more": False}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def anthropic(self, body: dict):
        last = body["messages"][-1]["content"]
        question = last if isinstance(last, str) else ""
        has_result = not isinstance(last, str) and any(b.get("type") == "tool_result" for b in last)
        reply = decide({t["name"] for t in body.get("tools", [])}, question, has_result)

        def event(kind: str, **data) -> str:
            return f"event: {kind}\ndata: {json.dumps({'type': kind, **data})}\n\n"

        usage = {"input_tokens": 1, "output_tokens": 1}
        yield event("message_start", message={
            "id": "msg_stub", "type": "message", "role": "assistant", "model": body["model"],
            "content": [], "stop_reason": None, "stop_sequence": None, "usage": usage})
        yield event("content_block_start", index=0, content_block={"type": "thinking", "thinking": "", "signature": ""})
        yield event("content_block_delta", index=0, delta={"type": "signature_delta", "signature": claude_seal(body)})
        yield event("content_block_stop", index=0)
        if isinstance(reply, str):
            yield event("content_block_start", index=1, content_block={"type": "text", "text": ""})
            for chunk in pieces(reply):
                yield event("content_block_delta", index=1, delta={"type": "text_delta", "text": chunk})
        else:
            name, args = reply
            yield event("content_block_start", index=1, content_block={
                "type": "tool_use", "id": "toolu_stub", "name": name, "input": {}})
            for chunk in pieces(json.dumps(args)):
                yield event("content_block_delta", index=1,
                            delta={"type": "input_json_delta", "partial_json": chunk})
        yield event("content_block_stop", index=1)
        yield event("message_delta", usage=usage, delta={
            "stop_reason": "end_turn" if isinstance(reply, str) else "tool_use", "stop_sequence": None})
        yield event("message_stop")

    def openai(self, body: dict):
        last = body["input"][-1]
        reply = decide({t["name"] for t in body.get("tools") or []}, last.get("content") or "",
                       last.get("type") == "function_call_output")
        count = iter(range(10**6))

        def event(kind: str, **data) -> str:
            return f"event: {kind}\ndata: {json.dumps({'type': kind, 'sequence_number': next(count), **data})}\n\n"

        def response(status: str, output: list) -> dict:
            return {"id": "resp_stub", "object": "response", "created_at": 0, "model": body["model"], "status": status,
                    "error": None, "incomplete_details": None, "instructions": None, "metadata": {}, "output": output,
                    "parallel_tool_calls": True, "tool_choice": "auto", "tools": [], "temperature": 1, "top_p": 1}

        yield event("response.created", response=response("in_progress", []))
        thought = {"id": f"rs_{len(body['input'])}", "type": "reasoning", "summary": [], "encrypted_content": ""}
        yield event("response.output_item.added", output_index=0, item=thought)
        thought = {**thought, "encrypted_content": openai_seal(body)}
        yield event("response.output_item.done", output_index=0, item=thought)
        if isinstance(reply, str):
            item = {"id": "msg_stub", "type": "message", "role": "assistant", "status": "in_progress", "content": []}
            yield event("response.output_item.added", output_index=1, item=item)
            for piece in pieces(reply):
                yield event("response.output_text.delta", output_index=1, content_index=0, item_id="msg_stub",
                            delta=piece, logprobs=[])
            item = {**item, "status": "completed", "content": [{"type": "output_text", "text": reply, "annotations": []}]}
        else:
            name, args = reply
            item = {"id": "fc_stub", "type": "function_call", "call_id": "call_stub", "name": name, "arguments": "",
                    "status": "in_progress"}
            yield event("response.output_item.added", output_index=1, item=item)
            for piece in pieces(json.dumps(args)):
                yield event("response.function_call_arguments.delta", output_index=1, item_id="fc_stub", delta=piece)
            item = {**item, "status": "completed", "arguments": json.dumps(args)}
        yield event("response.output_item.done", output_index=1, item=item)
        yield event("response.completed", response=response("completed", [thought, item]))

    def log_message(self, *args):
        pass


def seal(*what) -> str:
    """Stands for the encrypted reasoning of a model: tied to what it had been told."""
    return "sealed-" + hashlib.sha256(json.dumps(what, sort_keys=True).encode()).hexdigest()[:16]


def openai_seal(body: dict) -> str:
    return seal(body["model"], body.get("instructions"), body.get("tools"))


def claude_seal(body: dict) -> str:
    return seal(body["model"], body.get("system"), body.get("tools"))


def refused_by_claude(body: dict) -> str | None:
    """What Claude answers to thinking that comes back to another conversation than it was made in."""
    for i, message in enumerate(body["messages"]):
        for j, block in enumerate(message["content"] if isinstance(message["content"], list) else []):
            if block.get("type") == "thinking" and block.get("signature") != claude_seal(body):
                return (f"messages.{i}.content.{j}: Invalid `signature` in `thinking` block. "
                        "The block is bound to a different conversation.")
    return None


def refused_by_openai(body: dict, path: str = "/v1/responses") -> str | None:
    """What OpenAI answers to a request it doesn't take."""
    tools = body.get("tools") or []
    if path.endswith("/chat/completions"):
        return (f"Function tools with reasoning_effort are not supported for {body['model']} in /v1/chat/completions. "
                "To use function tools, use /v1/responses or set reasoning_effort to 'none'." if tools else None)
    if not path.endswith("/responses"):
        return f"Invalid URL (POST {path})"

    def arrays(schema, at=()):
        if isinstance(schema, dict):
            if schema.get("type") == "array" and "items" not in schema:
                yield at
            for key, value in schema.items():
                yield from arrays(value, at + (key,))

    for i, tool in enumerate(tools):
        if "name" not in tool:
            return f"Missing required parameter: 'tools[{i}].name'."
        if len(tool["description"]) > 1024:
            return (f"Invalid 'tools[{i}].description': string too long. Expected a string with maximum length "
                    f"1024, but got a string with length {len(tool['description'])} instead.")
        for at in arrays(tool["parameters"]):
            return f"Invalid schema for function '{tool['name']}': In context={at}, array schema missing items."

    items = body.get("input") or []
    called, answered = set(), set()
    for i, item in enumerate(items):
        kind = item.get("type", "message")
        if kind == "reasoning":
            follows = items[i + 1].get("type", "message") if i + 1 < len(items) else None
            if follows not in ("function_call", "message", "reasoning") or "id" not in items[i + 1]:
                return f"Item '{item['id']}' of type 'reasoning' was provided without its required following item."
            if item.get("encrypted_content") != openai_seal(body):
                return f"The encrypted content for item {item['id']} could not be verified."
        elif kind == "function_call":
            if "id" in item and (i == 0 or items[i - 1].get("type") not in ("reasoning", "function_call", "message")):
                return f"Item '{item['id']}' of type 'function_call' was provided without its required 'reasoning' item."
            try:
                json.loads(item["arguments"])
            except ValueError:
                return f"Invalid 'input[{i}].arguments': not valid JSON."
            called.add(item["call_id"])
        elif kind == "function_call_output":
            if item["call_id"] not in called:
                return f"No tool call found for function call output with call_id {item['call_id']}."
            answered.add(item["call_id"])
    if called - answered:
        return f"No tool output found for function call {sorted(called - answered)[0]}."
    return None


def pieces(text: str, size: int = 24):
    return (text[i:i + size] for i in range(0, len(text), size))


def start(port: int = 0) -> str:
    """Run in the background; returns the address."""
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_address[1]}"


def environment(url: str) -> dict[str, str]:
    """What makes the engine talk to the stand-in."""
    return {"OPENAI_BASE_URL": f"{url}/v1", "ANTHROPIC_BASE_URL": url,
            "OPENAI_API_KEY": "sk-stub", "ANTHROPIC_API_KEY": "sk-ant-stub"}


if __name__ == "__main__":
    print(start(int(sys.argv[1]) if len(sys.argv) > 1 else 8900))
    threading.Event().wait()
