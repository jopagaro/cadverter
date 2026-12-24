"""Ask the engine the same questions with and without OpenUI cards, and write both answers side
by side to openui/comparison.md, to judge whether the cards make answers better.

Start the engine first (cadvert-server, or uvicorn cadvert.server:app --port 8080), then:

    ANTHROPIC_API_KEY=... python openui/compare.py             # or OPENAI_API_KEY=...
    python openui/compare.py --model claude-sonnet-5 --engine http://localhost:8080

The key goes only to the local engine, which passes it to the provider. Each run costs two
answers per question (12 in all) at the provider's prices.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
import uuid
from pathlib import Path

HERE = Path(__file__).parent
SAMPLE = HERE.parent / "samples" / "test_block_with_holes.step"
QUESTIONS = [           # the web app's suggested questions
    "What are the hole diameters?",
    "What is the overall bounding box?",
    "List all detected features",
    "Is this part machinable from one side?",
    "What is the thinnest wall?",
]
DESIGN = "A 80 × 50 × 6 mm mounting plate with four M5 clearance holes and rounded corners"


def call(engine: str, path: str, body: bytes, headers: dict) -> urllib.request.addinfourl:
    request = urllib.request.Request(engine + path, data=body, headers=headers, method="POST")
    return urllib.request.urlopen(request, timeout=600)


def open_sample(engine: str) -> str:
    boundary = uuid.uuid4().hex
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{SAMPLE.name}\"\r\n"
            "Content-Type: application/octet-stream\r\n\r\n").encode() + SAMPLE.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    with call(engine, "/convert", body, {"Content-Type": f"multipart/form-data; boundary={boundary}"}) as r:
        return json.load(r)["session_id"]


def start_design(engine: str) -> str:
    with call(engine, "/design", json.dumps({"kind": "part"}).encode(), {"Content-Type": "application/json"}) as r:
        return json.load(r)["session_id"]


def forget(engine: str, session: str) -> None:
    urllib.request.urlopen(urllib.request.Request(f"{engine}/session/{session}", method="DELETE"), timeout=30).close()


def ask(engine: str, session: str, question: str, ui: str, headers: dict) -> tuple[str, float]:
    body = {"messages": [{"role": "user", "content": question}], "rich": True, "viewer": True}
    if ui:
        body["ui"] = ui
    started, answer = time.monotonic(), ""
    with call(engine, f"/chat/{session}", json.dumps(body).encode(), {"Content-Type": "application/json", **headers}) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            event = json.loads(line[6:])
            if event.get("error"):
                raise RuntimeError(event["error"])
            if event.get("tool_call"):
                answer = ""                       # as the app does: the answer follows the last lookup
            answer += event.get("content") or ""
    return answer.strip(), time.monotonic() - started


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--engine", default="http://localhost:8080")
    parser.add_argument("--model", default="", help="the model to ask (default: the engine's)")
    args = parser.parse_args()

    provider = "anthropic" if os.environ.get("ANTHROPIC_API_KEY") or not os.environ.get("OPENAI_API_KEY") else "openai"
    key = os.environ.get("ANTHROPIC_API_KEY" if provider == "anthropic" else "OPENAI_API_KEY", "")
    headers = {"X-Provider": provider, "X-Model": args.model}
    if key:
        headers["X-Anthropic-Key" if provider == "anthropic" else "X-OpenAI-Key"] = key

    out = [f"# Answers with and without OpenUI cards\n\nProvider: {provider} · model: {args.model or 'engine default'}\n"]
    cases = [(q, lambda: open_sample(args.engine)) for q in QUESTIONS] + [(DESIGN, lambda: start_design(args.engine))]
    for question, new_session in cases:
        out.append(f"\n## {question}\n")
        for label, ui in (("Without (Markdown and charts)", ""), ("With OpenUI cards", "openui")):
            # A fresh session for each, so a design starts from nothing both times.
            session = new_session()
            try:
                answer, seconds = ask(args.engine, session, question, ui, headers)
            finally:
                forget(args.engine, session)
            out.append(f"\n### {label} · {len(answer)} characters · {seconds:.0f} s\n\n{answer}\n")
            print(f"{label[:7]:7}  {seconds:5.1f} s  {question}")
    target = HERE / "comparison.md"
    target.write_text("".join(out), encoding="utf-8")
    print(f"Written to {target}")


if __name__ == "__main__":
    main()
