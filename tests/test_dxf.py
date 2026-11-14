"""Tests for the DXF (2D drawing) pipeline.

A sample drawing is generated with ezdxf, then read back through
``cadvert.analyze`` — verifying the 2D dispatch, entity extraction, and both
output representations against known-exact values.
"""

import json
from pathlib import Path

import pytest

import cadvert

ezdxf = pytest.importorskip("ezdxf")


@pytest.fixture()
def sample_dxf(tmp_path) -> Path:
    """A 100×60 mm plate on named layers with two ⌀8 holes and a note."""
    doc = ezdxf.new(setup=True)
    doc.header["$INSUNITS"] = 4  # mm
    for name in ("OUTLINE", "HOLES", "NOTES"):
        doc.layers.add(name)
    msp = doc.modelspace()
    msp.add_lwpolyline(
        [(0, 0), (100, 0), (100, 60), (0, 60)], close=True,
        dxfattribs={"layer": "OUTLINE"},
    )
    msp.add_circle((25, 30), radius=4, dxfattribs={"layer": "HOLES"})
    msp.add_circle((75, 30), radius=4, dxfattribs={"layer": "HOLES"})
    msp.add_text("BRACKET REV A", dxfattribs={"layer": "NOTES"}).set_placement((10, 70))
    path = tmp_path / "plate.dxf"
    doc.saveas(path)
    return path


def test_analyze_dispatches_to_dxf(sample_dxf):
    r = cadvert.analyze(sample_dxf)
    assert type(r).__name__ == "DxfResult"
    assert r.format == "DXF"
    assert r.units == "mm"
    assert r.is_mesh is False


def test_named_layers_present(sample_dxf):
    r = cadvert.analyze(sample_dxf)
    assert {"OUTLINE", "HOLES", "NOTES"}.issubset(set(r.layers))


def test_entity_counts(sample_dxf):
    counts = cadvert.analyze(sample_dxf).counts
    assert counts.get("CIRCLE") == 2
    assert counts.get("LWPOLYLINE") == 1


def test_holes_have_exact_diameter(sample_dxf):
    r = cadvert.analyze(sample_dxf)
    circles = [e for e in r.entities if e.kind == "CIRCLE"]
    assert len(circles) == 2
    for c in circles:
        assert c.params["diameter"] == pytest.approx(8.0, abs=1e-6)


def test_extents(sample_dxf):
    # Extents enclose every entity — the 100×60 plate plus the note above it,
    # so the Y span legitimately exceeds 60.
    r = cadvert.analyze(sample_dxf)
    assert r.bounds is not None
    assert r.bounds["X"][0] <= 0.0 and r.bounds["X"][1] >= 100.0 - 1e-3
    assert r.bounds["Y"][0] <= 0.0 and r.bounds["Y"][1] >= 60.0 - 1e-3


def test_to_text_mentions_holes_and_note(sample_dxf):
    txt = cadvert.analyze(sample_dxf).to_text()
    assert "DRAWING:" in txt
    assert "8.000" in txt
    assert "BRACKET REV A" in txt


def test_to_json_roundtrips(sample_dxf):
    r = cadvert.analyze(sample_dxf)
    parsed = json.loads(r.to_json())
    assert parsed["format"] == "DXF"
    assert parsed["entity_counts"]["CIRCLE"] == 2


# ---------------------------------------------------------------------------
# 3D drawings: mine and survey wireframes
# ---------------------------------------------------------------------------

@pytest.fixture()
def pit_dxf(tmp_path) -> Path:
    """A small pit design: bench contours, a 3D ramp polyline, a 3DFACE and a polyface."""
    doc = ezdxf.new(setup=True)
    doc.header["$INSUNITS"] = 6  # metres
    for name in ("CONTOURS", "RAMP", "SURFACE"):
        doc.layers.add(name)
    msp = doc.modelspace()
    for z in (400.0, 410.0, 420.0):
        r = 50 + (z - 400)
        msp.add_lwpolyline(
            [(-r, -r), (r, -r), (r, r), (-r, r)], close=True,
            dxfattribs={"layer": "CONTOURS", "elevation": z},
        )
    msp.add_polyline3d([(0, -50, 400), (30, -60, 410), (60, -70, 420)],
                       dxfattribs={"layer": "RAMP"})
    msp.add_3dface([(0, 0, 400), (10, 0, 400), (0, 10, 405), (0, 10, 405)],
                   dxfattribs={"layer": "SURFACE"})
    pf = msp.add_polyface(dxfattribs={"layer": "SURFACE"})
    pf.append_face([(0, 0, 390), (5, 0, 390), (5, 5, 395)])
    pf.append_face([(0, 0, 390), (5, 5, 395), (0, 5, 395)])
    path = tmp_path / "pit.dxf"
    doc.saveas(path)
    return path


def test_flat_drawing_is_not_3d(sample_dxf):
    r = cadvert.analyze(sample_dxf)
    assert r.is_3d is False
    assert "Z" not in r.bounds
    assert "2D vector drawing" in r.to_text()


def test_pit_drawing_keeps_elevations(pit_dxf):
    r = cadvert.analyze(pit_dxf)
    assert r.is_3d is True
    assert r.units == "m"
    lo, hi = r.bounds["Z"]
    assert lo == pytest.approx(390.0)
    assert hi == pytest.approx(420.0)
    assert r.contour_elevations == [400.0, 410.0, 420.0]


def test_pit_layer_z_ranges(pit_dxf):
    zr = cadvert.analyze(pit_dxf).layer_z_ranges
    assert zr["CONTOURS"] == (400.0, 420.0)
    assert zr["RAMP"] == (400.0, 420.0)
    assert zr["SURFACE"] == (390.0, 405.0)


def test_3d_polyline_and_faces(pit_dxf):
    r = cadvert.analyze(pit_dxf)
    ramp = next(e for e in r.entities if e.layer == "RAMP")
    assert ramp.params["mode"] == "3d"
    assert ramp.params["points_3d"][-1] == (60.0, -70.0, 420.0)
    # 2D key kept for flat-part consumers
    assert ramp.params["points"][-1] == (60.0, -70.0)
    face = next(e for e in r.entities if e.kind == "3DFACE")
    assert len(face.params["vertices"]) == 3   # repeated 4th corner collapsed
    pf = next(e for e in r.entities if e.params.get("mode") == "polyface")
    assert pf.params["face_count"] == 2


def test_pit_text_and_json(pit_dxf):
    r = cadvert.analyze(pit_dxf)
    text = r.to_text()
    assert "3D wireframe" in text
    assert "[ELEVATION BY LAYER" in text
    assert "400, 410, 420" in text
    assert "Spacing between levels: 10" in text
    d = json.loads(r.to_json())
    assert d["is_3d"] is True
    assert d["contour_elevations"] == [400.0, 410.0, 420.0]
    assert d["layer_z_ranges"]["SURFACE"] == [390.0, 405.0]


def test_coordinate_hint_spots_survey_grids():
    from cadvert.api import _coordinate_hint
    assert _coordinate_hint(512_000, 7_100_000, 513_500, 7_101_200, 300) is not None
    assert _coordinate_hint(0, 0, 120, 80, 40) is None
