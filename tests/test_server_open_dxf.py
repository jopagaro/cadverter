"""Opening a DXF: the user's own drawing shown in the 2D view, saved again, and asked about."""
import os

import pytest

os.environ.setdefault("DISABLE_AUTH", "1")

pytest.importorskip("fastapi")
ezdxf = pytest.importorskip("ezdxf")
from fastapi.testclient import TestClient  # noqa: E402

from cadvert import server  # noqa: E402


@pytest.fixture
def client():
    return TestClient(server.app)


def plate(version="R2010", units=4):
    doc = ezdxf.new(version, setup=True)
    doc.header["$INSUNITS"] = units
    doc.layers.add("HOLES")
    msp = doc.modelspace()
    msp.add_lwpolyline([(0, 0), (100, 0), (100, 60), (0, 60)], close=True) if version != "R12" \
        else msp.add_polyline2d([(0, 0), (100, 0), (100, 60), (0, 60)], close=True)
    msp.add_circle((25, 30), radius=4, dxfattribs={"layer": "HOLES"})
    msp.add_text("BRACKET REV A").set_placement((10, 70))
    msp.add_linear_dim(base=(0, -10), p1=(0, 0), p2=(100, 0)).render()
    return doc


def opened(client, path, name="Bracket é.dxf"):
    with open(path, "rb") as f:
        return client.post("/convert", files={"file": (name, f)})


@pytest.mark.parametrize("version, fmt", [("R12", "asc"), ("R2000", "asc"), ("R2018", "asc"), ("R2010", "bin")])
def test_open_a_dxf(client, tmp_path, version, fmt):
    path = tmp_path / "plate.dxf"
    plate(version).saveas(path, fmt=fmt)
    r = opened(client, path)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["drawing"] is True and body["format"] == "DXF" and body["filename"] == "Bracket é.dxf"
    assert body["is_mesh"] is False and body["images"] == []
    units = ("unitless", "units") if version == "R12" else ("mm", "mm")      # R12 files can't say
    assert body["units"] == units[0]
    assert body["summary"]["features"]["CIRCLE"] == 1 and body["summary"]["entities"] == 4
    assert "CIRCLE ⌀8.000 at (25.000, 30.000)" in body["tier0"] and f"100.000 {units[0]}" in body["tier0"]

    assert body["tier0"].startswith("DRAWING: Bracket é\n")

    sid = body["session_id"]
    view = client.get(f"/drawing/{sid}").json()
    assert view["units"] == units[1] and view["strokes"]
    assert view["bounds"][0] <= 0 and view["bounds"][2] >= 100
    saved = client.get(f"/export/{sid}/dxf")
    assert saved.content == path.read_bytes()                  # the user's file, not a rewrite
    assert "Bracket%20%C3%A9.dxf" in saved.headers["content-disposition"]
    assert b"<svg" in client.get(f"/export/{sid}/svg").content
    assert client.get(f"/export/{sid}/stl").status_code == 422
    assert "part tools don't apply" in client.post(f"/tool/{sid}", json={"name": "get_face", "arguments": {}}).json()["error"]
    assert client.delete(f"/session/{sid}").status_code == 200


def test_other_files_are_not_drawings(client):
    from pathlib import Path
    sample = Path(__file__).parent.parent / "samples" / "test_block_with_holes.step"
    assert opened(client, sample, sample.name).json()["drawing"] is False


def test_a_drawing_without_units_says_so(client, tmp_path):
    plate(units=0).saveas(tmp_path / "a.dxf")
    body = opened(client, tmp_path / "a.dxf").json()
    assert body["units"] == "unitless"
    assert client.get(f"/drawing/{body['session_id']}").json()["units"] == "units"


def test_layers_a_file_uses_without_declaring_them_count(client, tmp_path):
    line = ["0", "LINE", "8", "WALLS", "10", "0", "20", "0", "11", "5", "21", "0"]
    (tmp_path / "a.dxf").write_text("\n".join(["0", "SECTION", "2", "ENTITIES", *line, *line,
                                              "0", "ENDSEC", "0", "EOF", ""]))
    body = opened(client, tmp_path / "a.dxf").json()
    assert body["summary"]["layers"] == 2 and "WALLS" in body["hsd"].split("[LAYERS")[1].split("\n")[1]
    assert body["units"] == "unitless"      # nothing in the file says otherwise


def test_text_reads_as_the_drawing_shows_it(client, tmp_path):
    doc = plate()
    doc.modelspace().add_text("4x %%c6.6 %%p0.1 AT 45%%d")
    doc.modelspace().add_mtext(r"{\fArial|b1|i0;NOTES:}\PBreak all edges")
    doc.saveas(tmp_path / "a.dxf")
    tier0 = opened(client, tmp_path / "a.dxf").json()["tier0"]
    assert '"4x Ø6.6 ±0.1 AT 45°"' in tier0 and '"NOTES: Break all edges"' in tier0


@pytest.mark.parametrize("version", ["R2000", "R2010"])
def test_symbols_from_any_autocad(client, tmp_path, version):
    doc = plate(version)
    doc.modelspace().add_text("SYMBOL 20")
    doc.modelspace().add_text("BROKEN")
    doc.saveas(tmp_path / "a.dxf")
    data = (tmp_path / "a.dxf").read_bytes()
    (tmp_path / "a.dxf").write_bytes(data.replace(b"SYMBOL 20", b"\\U+2205 20").replace(b"BROKEN", b"BR\x81KEN"))
    r = opened(client, tmp_path / "a.dxf")
    assert r.status_code == 200, r.text
    assert "\u2205 20" in r.json()["tier0"] and "KEN" in r.json()["tier0"]


def test_broken_text_alone_still_opens(client, tmp_path):
    doc = plate()
    doc.modelspace().add_text("BROKEN")
    doc.saveas(tmp_path / "a.dxf")
    (tmp_path / "a.dxf").write_bytes((tmp_path / "a.dxf").read_bytes().replace(b"BROKEN", b"BR\x81KEN"))
    r = opened(client, tmp_path / "a.dxf")
    assert r.status_code == 200 and "BR?KEN" in r.json()["tier0"]
    assert client.get(f"/drawing/{r.json()['session_id']}").status_code == 200


def test_questions_go_to_the_model_with_the_drawing_and_no_tools(client, tmp_path, monkeypatch):
    doc = plate()
    block = doc.blocks.new("TITLE")
    block.add_attdef("DRAWN_BY", (0, 0))
    doc.modelspace().add_blockref("TITLE", (0, 100)).add_auto_attribs({"DRAWN_BY": "M. Curie"})
    doc.saveas(tmp_path / "a.dxf")
    sid = opened(client, tmp_path / "a.dxf").json()["session_id"]
    asked = {}

    async def fake_stream(key, model, system, messages, session, use_tools, viewer=False):
        asked.update(system=system, use_tools=use_tools)
        yield "data: [DONE]\n\n"

    monkeypatch.setattr(server, "_stream_anthropic", fake_stream)
    r = client.post(f"/chat/{sid}", json={"messages": [{"role": "user", "content": "Who drew it?"}], "viewer": True},
                    headers={"X-Provider": "anthropic", "X-Anthropic-Key": "sk-ant-x"})
    assert r.status_code == 200 and asked["use_tools"] is False
    assert "M. Curie" in asked["system"] and "BRACKET REV A" in asked["system"]
    assert "make_drawing" not in asked["system"] and "B-REP" not in asked["system"].split("<DRAWING>")[0]


def test_a_crowded_drawing_fits_in_a_models_context(client, tmp_path):
    doc = plate()
    for i in range(2000):
        doc.modelspace().add_circle((i, 100), radius=1)
        doc.modelspace().add_text(f"point {i}").set_placement((i, 101))
    doc.saveas(tmp_path / "a.dxf")
    body = opened(client, tmp_path / "a.dxf").json()
    assert "more, not listed" in body["tier0"] and len(body["tier0"]) < 40_000
    assert "point 1999" in body["hsd"] and "not listed" not in body["hsd"]


def test_flaws_other_programs_forgive_are_repaired(client, tmp_path):
    path = tmp_path / "a.dxf"
    plate("R2000").saveas(path)
    text = path.read_text(encoding="cp1252")
    path.write_text(text[:text.rindex("ENDSEC")].replace("BRACKET", "BRACKET ø"), encoding="cp1252")    # cut short
    r = opened(client, path)
    assert r.status_code == 200, r.text
    assert "CIRCLE" in r.json()["tier0"]


@pytest.mark.parametrize("content, says", [(b"", "can't be read"), (b"not a drawing", "can't be read"),
                                           (None, "nothing to show")])
def test_unreadable_drawings_say_why(client, tmp_path, content, says):
    path = tmp_path / "a.dxf"
    ezdxf.new().saveas(path) if content is None else path.write_bytes(content)
    r = opened(client, path)
    assert r.status_code == 422 and says in r.json()["detail"]
    assert str(tmp_path) not in r.json()["detail"]


def test_images_a_drawing_refers_to_are_never_opened(client, tmp_path, monkeypatch):
    """On Windows, opening \\\\server\\x.png signs in to that server."""
    import PIL.Image
    doc = plate()
    picture = doc.add_image_def(r"\\attacker\share\logo.png", size_in_pixel=(100, 50))
    doc.modelspace().add_image(picture, insert=(0, 0), size_in_units=(20, 10))
    doc.saveas(tmp_path / "a.dxf")
    tried = []
    monkeypatch.setattr(PIL.Image, "open", lambda *a, **k: tried.append(a) or (_ for _ in ()).throw(FileNotFoundError()))
    from ezdxf.addons.drawing import frontend
    monkeypatch.setattr(frontend, "_find_image_path", lambda *a: tried.append(a) or "x")
    r = opened(client, tmp_path / "a.dxf")
    assert r.status_code == 200
    assert b"<svg" in client.get(f"/export/{r.json()['session_id']}/svg").content
    assert tried == []
