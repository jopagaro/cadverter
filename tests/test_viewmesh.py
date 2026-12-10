"""The 3D view's mesh: every triangle traces back to its B-REP face, and a click reads sensibly."""
import struct
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("OCP")
import cadvert  # noqa: E402
from cadvert.document import assign_feature_ids  # noqa: E402
from cadvert.viewmesh import build_view_mesh, face_summary, read_header  # noqa: E402

SAMPLE = Path(__file__).parent.parent / "samples" / "test_block_with_holes.step"


@pytest.fixture(scope="module")
def part():
    if not SAMPLE.exists():
        pytest.skip("sample STEP missing")
    return cadvert.analyze(SAMPLE)


def unpack(data: bytes) -> dict:
    """Read the packed mesh back exactly as the app does."""
    h = read_header(data)
    (n,) = struct.unpack_from("<I", data, 4)
    off = 8 + n
    out = {"header": h}
    for name, dtype, count in [
        ("positions", np.float32, 3 * h["vertices"]),
        ("normals", np.float32, 3 * h["vertices"]),
        ("indices", np.uint32, 3 * h["triangles"]),
        ("ranges", np.uint32, 2 * h["faces"]),
        ("edge_points", np.float32, 3 * h["edge_points"]),
        ("edge_segments", np.uint32, 2 * h["edge_segments"]),
    ]:
        out[name] = np.frombuffer(data, dtype=dtype, count=count, offset=off)
        off += out[name].nbytes
    assert off == len(data), "trailing or missing bytes"
    return out


def test_mesh_layout_round_trips(part):
    m = unpack(build_view_mesh(part.shape, part.graph))
    h = m["header"]
    assert h["faces"] == len(part.graph.faces)
    assert h["triangles"] > 0 and h["edge_segments"] > 0
    assert m["indices"].max() < h["vertices"]
    assert m["edge_segments"].max() < h["edge_points"]
    norms = np.linalg.norm(m["normals"].reshape(-1, 3), axis=1)
    assert np.allclose(norms, 1, atol=1e-3)

    # Each face owns one contiguous run of triangles, in face-ID order, covering them all.
    ranges = m["ranges"].reshape(-1, 2)
    assert (ranges[:, 1] > 0).all()
    assert ranges[0, 0] == 0
    assert (ranges[1:, 0] == ranges[:-1, 0] + ranges[:-1, 1]).all()
    assert ranges[-1, 0] + ranges[-1, 1] == h["triangles"]

    # The mesh fills the part's bounding box.
    pts = m["positions"].reshape(-1, 3)
    lo, hi = np.array(h["bbox"][:3]), np.array(h["bbox"][3:])
    assert np.allclose(pts.min(axis=0), lo, atol=0.01) and np.allclose(pts.max(axis=0), hi, atol=0.01)


def test_triangles_face_outward(part):
    """Summed (area-weighted) outward normals of a closed solid point nowhere: they cancel.
    A face wound the wrong way would leave a residue the size of its area."""
    m = unpack(build_view_mesh(part.shape, part.graph))
    pts = m["positions"].reshape(-1, 3).astype(np.float64)
    tri = m["indices"].reshape(-1, 3)
    a, b, c = pts[tri[:, 0]], pts[tri[:, 1]], pts[tri[:, 2]]
    cross = np.cross(b - a, c - a)
    total_area = np.linalg.norm(cross, axis=1).sum() / 2
    assert np.linalg.norm(cross.sum(axis=0)) / 2 < total_area * 1e-3
    # Outward means the signed volume is positive and matches the solid's.
    volume = np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6
    assert volume == pytest.approx(part.graph.volume, rel=0.02)


def test_seam_edges_are_left_out(part):
    with_graph = read_header(build_view_mesh(part.shape, part.graph))
    without = read_header(build_view_mesh(part.shape, None))
    assert with_graph["edge_segments"] < without["edge_segments"]


def test_clicking_a_hole_names_the_hole(part):
    ids = assign_feature_ids(part.features)
    hole_i = next(i for i, f in enumerate(part.features) if "HOLE" in f.feature_type)
    hole = part.features[hole_i]
    info = face_summary(hole.face_ids[0], part.graph, part.features, ids, units="mm")
    assert info["id"] == f"F{hole.face_ids[0]}"
    assert info["feature"] == ids[hole_i]
    assert info["feature_detail"].startswith(("Through hole ∅", "Blind hole ∅"))
    assert set(info["feature_faces"]) == set(hole.face_ids)

    plane = next(f for f in part.graph.faces if f.geometry.get("type") == "PLANE")
    flat = face_summary(plane.id, part.graph, part.features, ids, units="mm")
    assert flat["kind"] == "Flat face" and flat["detail"].endswith("mm²")
    assert face_summary(10_000, part.graph) is None


def test_mesh_and_face_endpoints(part, tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from cadvert import server

    monkeypatch.setattr(server, "UPLOAD_DIR", tmp_path)
    ids = assign_feature_ids(part.features)
    server._sessions["s1"] = {"graph": part.graph, "features": part.features, "feature_ids": ids,
                              "shape": part.shape, "units": "mm", "assembly": None}
    (tmp_path / "s1").mkdir()
    try:
        client = TestClient(server.app)
        r = client.get("/mesh/s1")
        assert r.status_code == 200 and r.content[:4] == b"CVM1"
        assert (tmp_path / "s1" / "view.mesh").exists()          # cached for next time
        assert client.get("/mesh/s1").content == r.content

        assert client.get("/face/s1/1").json()["id"] == "F1"
        assert client.get("/face/s1/99999").status_code == 404
        assert client.get("/mesh/nope").status_code == 404
    finally:
        server._sessions.pop("s1", None)


def test_show_in_viewer_finds_what_the_answer_names(part):
    from cadvert import server

    ids = assign_feature_ids(part.features)
    session = {"graph": part.graph, "features": part.features, "feature_ids": ids, "assembly": None}
    hole_id, hole = next((i, f) for i, f in zip(ids, part.features) if f.feature_type.endswith("HOLE"))
    edge = part.graph.edges[0]

    r = server._execute_tool(session, "show_in_viewer",
                             {"targets": ["F1", f"E{edge.id}", hole_id], "label": "  Thinnest   wall "})
    h = r.pop("_highlight")
    assert h["label"] == "Thinnest wall"
    assert set(h["faces"]) == {1, *edge.face_ids, *hole.face_ids}
    assert r == {"shown": ["F1", f"E{edge.id}", hole_id], "faces": len(h["faces"])}

    every_hole = server._execute_tool(session, "show_in_viewer", {"targets": ["holes"]})["_highlight"]["faces"]
    assert set(hole.face_ids) <= set(every_hole)

    partly = server._execute_tool(session, "show_in_viewer", {"targets": ["F1", "F99999", "nothing_9"]})
    assert partly["not_found"] == ["F99999", "nothing_9"] and partly["_highlight"]["faces"] == [1]
    assert partly["_highlight"]["label"] == "F1"

    missed = server._execute_tool(session, "show_in_viewer", {"targets": ["F99999"]})
    assert "error" in missed and "_highlight" not in missed


def test_show_in_viewer_lights_every_instance_of_a_component(part):
    from types import SimpleNamespace as NS
    from cadvert import server

    screws = [NS(name="ISO 4762 - M8 x 20", face_ids=[1, 2]), NS(name="ISO 4762 - M8 x 20", face_ids=[3, 4])]
    plate = NS(name="Mounting plate", face_ids=[5, 6, 7])
    session = {"graph": part.graph, "features": [], "feature_ids": [],
               "assembly": NS(instances=[*screws, plate])}

    shown = server._execute_tool(session, "show_in_viewer", {"targets": ["iso 4762 - m8 x 20"]})
    assert shown["_highlight"]["faces"] == [1, 2, 3, 4]
    assert server._execute_tool(session, "show_in_viewer", {"targets": ["plate"]})["_highlight"]["faces"] == [5, 6, 7]


def test_an_assembly_says_which_faces_are_whose(part, tmp_path):
    from cadvert.assemble import build_assembly
    block = {"steps": [{"op": "box", "size": [20, 20, 5]}]}
    built = build_assembly({"parts": {
        "plate": {**block, "color": "#8aa0b4"}, "disc": {"steps": [{"op": "cylinder", "diameter": 10, "height": 5}]}},
        "place": [{"part": "plate"}, {"part": "disc", "to": "plate.top"}, {"part": "plate", "to": "disc.top"}]})
    built.write(tmp_path / "a.step")
    result = cadvert.analyze(tmp_path / "a.step")
    data = unpack(build_view_mesh(result.shape, result.graph, "mm", result.assembly))
    runs = data["header"]["components"]
    assert [(c["name"], c["first"], c["count"]) for c in runs] == [("Plate", 0, 6), ("Disc", 6, 3), ("Plate", 9, 6)]
    assert runs[0]["color"] == runs[2]["color"] == "#8aa0b4" != runs[1]["color"]
    assert data["header"]["faces"] == 15
    # The triangles of the second run are the disc, and nothing else.
    ranges = data["ranges"].reshape(-1, 2)
    first, count = ranges[6][0], ranges[6:9, 1].sum()
    disc = data["positions"].reshape(-1, 3)[data["indices"].reshape(-1, 3)[first:first + count].ravel()]
    assert np.hypot(disc[:, 0], disc[:, 1]).max() == pytest.approx(5, abs=1e-3)
    assert disc[:, 2].min() == pytest.approx(5) and disc[:, 2].max() == pytest.approx(10)

    # A single part has none, whether or not it is said to be an assembly of one.
    assert "components" not in read_header(build_view_mesh(part.shape, part.graph, "mm", part.assembly))
    assert "components" not in read_header(build_view_mesh(result.shape, result.graph, "mm"))


def test_faces_of_mixed_components_come_in_runs():
    from cadvert.assembly import AssemblyInfo, ComponentInstance
    from cadvert.viewmesh import component_ranges
    info = AssemblyInfo(instances=[ComponentInstance(0, "A"), ComponentInstance(1, "B", color="#112233")],
                        face_owner={1: 0, 2: 0, 3: 1, 5: 0})
    assert [(c["name"], c["first"], c["count"]) for c in component_ranges(info, 6)] == [
        ("A", 0, 2), ("B", 2, 1), ("A", 4, 1)]


def test_every_kind_of_feature_has_words_of_its_own():
    from cadvert.build import build_part
    from cadvert.features import detect_features
    from cadvert.topology import build_topology
    from cadvert.viewmesh import _feature_detail

    def words(*steps):
        shape = build_part({"steps": list(steps)}).shape
        return " | ".join(_feature_detail(f, "mm") for f in detect_features(build_topology(shape, 1)))

    plate = {"op": "box", "size": [80, 60, 12]}
    assert "Tapped hole M6" in words(plate, {"op": "hole", "thread": "M6", "at": [0, 0, 12]})
    assert "Thread M12" in words({"op": "threaded_rod", "size": "M12", "length": 30})
    assert "Counterbore ∅5.500" in words(plate, {"op": "hole", "for": "M5", "head": "counterbored", "at": [0, 0, 12]})
    assert "20 teeth, module 2.000" in words({"op": "gear", "module": 2, "teeth": 20, "width": 10})
