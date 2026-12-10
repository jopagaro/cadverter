"""A stand-in for OpenAI and Anthropic, so the whole design loop runs in tests without a key or
a bill. It speaks both streaming APIs on one local port: point OPENAI_BASE_URL at ``/v1`` and
ANTHROPIC_BASE_URL at ``/``.

It follows a script rather than thinking: offered build_part it builds a plate with four
holes (a thicker one if asked), offered make_drawing it draws a gasket, and once it has the
tool's result, or on any other question, it answers in text.

    python windows/tests/stub_model.py 8900      # to try the app by hand
"""

from __future__ import annotations

import json
import sys
import threading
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

ANSWER = ("### Done\n\nA **mounting plate** with four clearance holes.\n\n"
          "| Feature | Size |\n|---|---|\n| Plate | 80 × 50 mm |\n| Holes | 4 × ∅5.5 mm |\n\n"
          "- Corners rounded to 6 mm\n- `hole_1` is the first hole\n")


def decide(offered: set[str], question: str, has_result: bool) -> tuple[str, dict] | str:
    if has_result:
        return ANSWER
    if "make_drawing" in offered:
        return "make_drawing", GASKET
    if "build_part" in offered:
        return "build_part", plate(10 if "thick" in question.lower() else 6)
    if "show_in_viewer" in offered and "which" in question.lower():
        return "show_in_viewer", {"targets": ["hole_1"], "label": "First hole"}
    return ANSWER


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"      # the end of the reply is the end of the connection

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        anthropic = self.path.split("?")[0].endswith("/messages")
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
        if isinstance(reply, str):
            yield event("content_block_start", index=0, content_block={"type": "text", "text": ""})
            for chunk in pieces(reply):
                yield event("content_block_delta", index=0, delta={"type": "text_delta", "text": chunk})
        else:
            name, args = reply
            yield event("content_block_start", index=0, content_block={
                "type": "tool_use", "id": "toolu_stub", "name": name, "input": {}})
            for chunk in pieces(json.dumps(args)):
                yield event("content_block_delta", index=0,
                            delta={"type": "input_json_delta", "partial_json": chunk})
        yield event("content_block_stop", index=0)
        yield event("message_delta", usage=usage, delta={
            "stop_reason": "end_turn" if isinstance(reply, str) else "tool_use", "stop_sequence": None})
        yield event("message_stop")

    def openai(self, body: dict):
        last = body["messages"][-1]
        pictured = isinstance(last.get("content"), list)      # the drawing it made, shown after the result
        reply = decide({t["function"]["name"] for t in body.get("tools") or []},
                       last.get("content") or "", last["role"] == "tool" or pictured)

        def chunk(delta: dict, finish: str | None = None) -> str:
            return "data: " + json.dumps({
                "id": "chatcmpl-stub", "object": "chat.completion.chunk", "created": 0,
                "model": body["model"],
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}) + "\n\n"

        if isinstance(reply, str):
            for piece in pieces(reply):
                yield chunk({"content": piece})
            yield chunk({}, "stop")
        else:
            name, args = reply
            yield chunk({"tool_calls": [{"index": 0, "id": "call_stub", "type": "function",
                                         "function": {"name": name, "arguments": ""}}]})
            for piece in pieces(json.dumps(args)):
                yield chunk({"tool_calls": [{"index": 0, "function": {"arguments": piece}}]})
            yield chunk({}, "tool_calls")
        yield "data: [DONE]\n\n"

    def log_message(self, *args):
        pass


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
