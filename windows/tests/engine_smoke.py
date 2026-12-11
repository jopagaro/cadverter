"""Run an engine the way the app does and use everything the app uses.

    python windows/tests/engine_smoke.py windows/build/engine/python.exe

Opens a CAD file, designs a part, an assembly, a drawing and a set of plans with a stand-in for the AI (stub_model.py), and
exports. Needs nothing but Python's standard library.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import stub_model  # noqa: E402

SAMPLE = Path(__file__).resolve().parents[2] / "samples" / "test_block_with_holes.step"


def main(python: str) -> None:
    # An account name that isn't ASCII ends up in every path the engine is given.
    data = tempfile.mkdtemp(prefix="cadvert josé ")
    began = time.time()
    engine = subprocess.Popen(
        [python, "-I", "-B", "-u", "-X", "utf8", "-m", "cadvert.desktop", "--port", "0",
         "--parent-pid", str(os.getpid()), "--data-dir", data],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8",
        env={**os.environ, **stub_model.environment(stub_model.start())})
    log = []
    for line in engine.stdout:
        log.append(line)
        if line.startswith("CADVERT_ENGINE_READY "):
            break
    else:
        sys.exit("The engine stopped before it was ready:\n" + "".join(log))
    url = json.loads(line.split(" ", 1)[1])["url"]
    ok(f"engine ready in {time.time() - began:.1f} s at {url}")

    config = json.loads(call(url, "/config"))
    assert config["providers"]["openai"]["available"] and config["providers"]["anthropic"]["available"], config
    page = call(url, "/app/")
    assert b"CADVERT" in page
    ok("the app's page is served")

    began = time.time()
    part = json.loads(call(url, "/convert", upload=SAMPLE))
    assert part["summary"]["features"]["THROUGH_HOLE"] >= 1, part["summary"]
    sid = part["session_id"]
    assert call(url, f"/mesh/{sid}")[:4] == b"CVM1"
    assert json.loads(call(url, f"/face/{sid}/1"))["id"] == "F1"
    assert call(url, f"/export/{sid}/stl")
    ok(f"opened {SAMPLE.name} in {time.time() - began:.1f} s: {part['summary']['faces']} faces")

    for provider in ("anthropic", "openai"):
        sid = json.loads(call(url, "/design", body={}))["session_id"]
        for version, ask in enumerate(("A plate with four holes", "Make it thicker"), 1):
            events = chat(url, sid, provider, ask)
            built = [e["part"] for e in events if "part" in e]
            assert built and built[-1]["version"] == version, events
            assert "mounting plate" in "".join(e.get("content", "") for e in events), events
        assert call(url, f"/mesh/{sid}")[:4] == b"CVM1"
        assert b"ISO-10303-21" in call(url, f"/export/{sid}/step")
        ok(f"designed a part and changed it ({provider}): {built[-1]['summary']['faces']} faces")

    sid = json.loads(call(url, "/design", body={}))["session_id"]
    events = chat(url, sid, "anthropic", "An assembly: a box with a screwed lid")
    box = [e["part"] for e in events if "part" in e][-1]
    assert box["assembly"] and {c["quantity"] for c in box["components"]} == {1, 2}, box
    step = Path(data) / "box ø.step"
    step.write_bytes(call(url, f"/export/{sid}/step"))
    again = json.loads(call(url, "/convert", upload=step))
    assert sorted(c["name"] for c in again["components"]) == sorted(c["name"] for c in box["components"]), again
    ok(f"designed an assembly and opened it again: {', '.join(c['name'] for c in box['components'])}")

    sid = json.loads(call(url, "/design", body={"kind": "drawing"}))["session_id"]
    events = chat(url, sid, "anthropic", "A gasket")
    assert any(e.get("part", {}).get("drawing") for e in events), events
    assert json.loads(call(url, f"/drawing/{sid}"))["strokes"]
    assert b"<svg" in call(url, f"/export/{sid}/svg")
    saved = Path(data) / "gasket ø.dxf"
    saved.write_bytes(call(url, f"/export/{sid}/dxf"))
    ok("made a 2D drawing")

    drawing = json.loads(call(url, "/convert", upload=saved))
    assert drawing["drawing"] and drawing["summary"]["features"]["CIRCLE"] == 7, drawing["summary"]    # 2 in the title block
    assert json.loads(call(url, f"/drawing/{drawing['session_id']}"))["strokes"]
    ok("opened a DXF")

    sid = json.loads(call(url, "/design", body={"kind": "drawing"}))["session_id"]
    events = chat(url, sid, "openai", "Full plans for a cabin")
    plans = [e["part"] for e in events if "part" in e][-1]
    assert len(plans["sheets"]) == 3, plans
    assert json.loads(call(url, f"/drawing/{sid}?sheet=2"))["strokes"]
    assert call(url, f"/export/{sid}/pdf").startswith(b"%PDF-") and call(url, f"/export/{sid}/zip")[:2] == b"PK"
    ok(f"drew a set of plans: {', '.join(s['number'] for s in plans['sheets'])}")

    made = subprocess.run([python, "-I", "-B", "-X", "utf8", str(Path(__file__).with_name("every_shape.py"))],
                          capture_output=True, encoding="utf-8", timeout=600)
    said = [line for line in made.stdout.splitlines() if line.startswith("EVERY SHAPE")]      # OpenCascade prints too
    assert made.returncode == 0 and said, made.stderr[-2000:]
    ok(f"made {said[0][12:]}: flowing bodies, threads, gears, springs, letters")

    assert engine.poll() is None, "the engine stopped"
    engine.kill()
    print("All good.")


def chat(url: str, sid: str, provider: str, text: str) -> list[dict]:
    raw = call(url, f"/chat/{sid}", body={"messages": [{"role": "user", "content": text}], "viewer": True},
               headers={"X-Provider": provider, "X-Model": ""})
    events = [json.loads(line[6:]) for line in raw.decode().splitlines()
              if line.startswith("data: ") and line != "data: [DONE]"]
    errors = [e["error"] for e in events if "error" in e]
    assert not errors, errors
    return events


def call(url: str, path: str, body=None, upload: Path | None = None, headers: dict | None = None) -> bytes:
    headers, data = dict(headers or {}), None
    if upload:
        headers["Content-Type"] = "multipart/form-data; boundary=cut"
        data = (f'--cut\r\nContent-Disposition: form-data; name="file"; filename="{upload.name}"\r\n\r\n'.encode()
                + upload.read_bytes() + b"\r\n--cut--\r\n")
    elif body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(url + path, data, headers), timeout=300) as r:
            return r.read()
    except urllib.error.HTTPError as exc:
        raise AssertionError(f"{path}: {exc.code} {exc.read().decode('utf-8', 'replace')}") from None


def ok(what: str) -> None:
    print(f"  ok  {what}", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1] if len(sys.argv) > 1 else sys.executable)
