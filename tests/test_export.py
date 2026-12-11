"""Export: meshes a slicer or web viewer can open, STEP, and the part's tables as CSV.

The checks are the ones a user would notice: a printed part must be closed and the right
size, a 3MF must open in a slicer, a GLB must land in metres with Y up, and the tables must
read correctly in a spreadsheet.
"""
import csv
import io
import json
import struct
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pytest

import cadvert
from cadvert.assembly import AssemblyInfo, ComponentInstance
from cadvert.document import assign_feature_ids
from cadvert.export import ExportError, export_part, open_edges, tessellate, weld

SAMPLE = Path(__file__).parent.parent / "samples" / "test_block_with_holes.step"
NS = {"m": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"}


@pytest.fixture(scope="module")
def part():
    if not SAMPLE.exists():
        pytest.skip("sample STEP missing")
    return cadvert.analyze(SAMPLE)


def _export(kind, part, **kw):
    return export_part(kind, part.shape, name="Block", graph=part.graph, features=part.features,
                       feature_ids=assign_feature_ids(part.features), **kw)


def _signed_volume(pts, tris):
    a, b, c = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)


def _read_stl(data):
    (n,) = struct.unpack_from("<I", data, 80)
    rows = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]),
                         count=n, offset=84)
    return rows["v"].astype(np.float64)


def _read_3mf(data):
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        assert {"[Content_Types].xml", "_rels/.rels", "3D/3dmodel.model"} <= set(z.namelist())
        root = ET.fromstring(z.read("3D/3dmodel.model"))
    assert root.get("unit") == "millimeter"
    objects = []
    for obj in root.findall("m:resources/m:object", NS):
        pts = np.array([[float(v.get(k)) for k in "xyz"] for v in obj.iter(f"{{{NS['m']}}}vertex")])
        tris = np.array([[int(t.get(k)) for k in ("v1", "v2", "v3")] for t in obj.iter(f"{{{NS['m']}}}triangle")])
        objects.append((obj.get("name"), pts, tris))
    assert len(root.findall("m:build/m:item", NS)) == len(objects)
    return objects


def test_a_printed_part_is_closed_and_true_to_size(part):
    body = weld(tessellate(part.shape, name="Block")[0])
    assert open_edges(body.triangles) == 0
    assert _signed_volume(body.positions, body.triangles) == pytest.approx(part.graph.volume, rel=1e-3)

    tri = _read_stl(_export("stl", part))
    assert len(tri) == len(body.triangles)
    lo, hi = tri.reshape(-1, 3).min(axis=0), tri.reshape(-1, 3).max(axis=0)
    assert hi - lo == pytest.approx([60, 40, 20], abs=1e-3)
    volume = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6
    assert volume == pytest.approx(part.graph.volume, rel=1e-3)      # wound outward


def test_3mf_opens_as_one_closed_object(part):
    [(name, pts, tris)] = _read_3mf(_export("3mf", part))
    assert name == "Block"
    assert tris.max() < len(pts)
    assert open_edges(tris) == 0
    assert _signed_volume(pts, tris) == pytest.approx(part.graph.volume, rel=1e-3)


def test_obj_lists_vertices_then_faces(part):
    text = _export("obj", part).decode()
    assert text.startswith("# CADVERT export (millimetres)")
    assert "\no Block\n" in text
    v = [ln for ln in text.splitlines() if ln.startswith("v ")]
    f = [ln for ln in text.splitlines() if ln.startswith("f ")]
    assert max(int(i) for ln in f for i in ln.split()[1:]) == len(v)   # 1-based, all used


def test_glb_is_in_metres_with_y_up(part):
    data = _export("glb", part)
    magic, version, total = struct.unpack_from("<4sII", data)
    assert (magic, version, total) == (b"glTF", 2, len(data))
    (n, kind) = struct.unpack_from("<I4s", data, 12)
    assert kind == b"JSON"
    gltf = json.loads(data[20:20 + n])
    root = gltf["nodes"][gltf["scenes"][0]["nodes"][0]]
    assert root["scale"] == [0.001] * 3
    assert root["rotation"] == pytest.approx([-0.7071068, 0, 0, 0.7071068])
    pos = gltf["accessors"][0]
    assert np.subtract(pos["max"], pos["min"]) == pytest.approx([60, 40, 20], abs=1e-3)
    (m, kind) = struct.unpack_from("<I4s", data, 20 + n)
    assert kind == b"BIN\0" and m == gltf["buffers"][0]["byteLength"]
    assert all(v["byteOffset"] % 4 == 0 for v in gltf["bufferViews"])


def test_step_reads_back_as_the_same_solid(part, tmp_path):
    path = tmp_path / "out.step"
    path.write_bytes(_export("step", part))
    again = cadvert.analyze(path)
    assert again.graph.volume == pytest.approx(part.graph.volume, rel=1e-6)
    assert len(again.graph.faces) == len(part.graph.faces)


def test_feature_table_gives_each_hole_its_opening(part):
    rows = list(csv.DictReader(io.StringIO(_export("features.csv", part).decode("utf-8-sig"))))
    holes = [r for r in rows if r["Type"] == "Through Hole"]
    assert len(holes) == 2
    assert {(r["X (mm)"], r["Y (mm)"]) for r in holes} == {("15", "20"), ("45", "20")}
    assert all(r["Diameter (mm)"] == "8" and r["Depth (mm)"] == "20" and r["Axis"] == "+Z" for r in holes)
    assert rows[0]["Description"].startswith("Through hole ∅8")


def test_what_a_part_cannot_be_exported_as(part):
    with pytest.raises(ExportError, match="single part"):
        _export("bom.csv", part)
    with pytest.raises(ExportError, match="mesh"):
        _export("step", part, is_mesh=True)
    with pytest.raises(ExportError, match="Unknown"):
        _export("dwg", part)
    with pytest.raises(ExportError, match="No features"):
        export_part("features.csv", part.shape, features=[], feature_ids=[])


def _three_blocks():
    """A plate and two identical blocks, side by side — the smallest useful assembly."""
    from OCP.BRep import BRep_Builder
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.gp import gp_Pnt
    from OCP.TopoDS import TopoDS_Compound

    compound = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(compound)
    for x, size in ((0, (40, 40, 5)), (50, (10, 10, 10)), (70, (10, 10, 10))):
        builder.Add(compound, BRepPrimAPI_MakeBox(gp_Pnt(x, 0, 0), *size).Shape())
    instances = [ComponentInstance(0, "Plate", face_ids=list(range(1, 7)), volume=8000),
                 ComponentInstance(1, "Block", path=("Fixture",), face_ids=list(range(7, 13)), volume=1000),
                 ComponentInstance(2, "Block", path=("Fixture",), face_ids=list(range(13, 19)), volume=1000)]
    owner = {f: inst.index for inst in instances for f in inst.face_ids}
    return compound, AssemblyInfo(instances=instances, face_owner=owner, root_name="Fixture")


def test_an_assembly_exports_one_object_per_component():
    shape, assembly = _three_blocks()
    objects = _read_3mf(export_part("3mf", shape, name="Fixture", assembly=assembly))
    assert [o[0] for o in objects] == ["Plate", "Block 1", "Block 2"]
    assert all(open_edges(tris) == 0 for _, _, tris in objects)
    assert [round(_signed_volume(p, t)) for _, p, t in objects] == [8000, 1000, 1000]

    text = export_part("obj", shape, assembly=assembly).decode()
    assert "\no Block_2\n" in text

    rows = list(csv.reader(io.StringIO(export_part("bom.csv", shape, assembly=assembly).decode("utf-8-sig"))))
    assert rows[0][:3] == ["Item", "Part", "Quantity"]
    assert rows[1][1:5] == ["Block", "2", "1000", "2000"]
    assert rows[2][1:3] == ["Plate", "1"]


def test_exporting_leaves_the_view_mesh_alone(part):
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    def triangles():
        total, it = 0, TopExp_Explorer(part.shape, TopAbs_FACE)
        while it.More():
            t = BRep_Tool.Triangulation_s(TopoDS.Face_s(it.Current()), TopLoc_Location())
            total += t.NbTriangles() if t is not None else 0
            it.Next()
        return total

    before = triangles()
    _export("stl", part)
    assert triangles() == before


# ── An assembly with names, colours and materials ────────────────────────────

@pytest.fixture(scope="module")
def coloured(tmp_path_factory):
    """Two plates of one kind and one of another, through a STEP file as a user's would come."""
    from cadvert.assemble import build_assembly

    def block(height, **look):
        return {"steps": [{"op": "box", "size": [40, 40, height]}], **look}

    built = build_assembly({"name": "Stapel ü", "parts": {
        "plate": block(5, color="#ff0000", material="Stahl ß"), "spacer": block(10, name="Distanz Ø40", color="#336699")},
        "place": [{"part": "plate"}, {"part": "spacer", "to": "plate.top"}, {"part": "plate", "to": "spacer.top"}]})
    path = tmp_path_factory.mktemp("assembly") / "in.step"
    built.write(path)
    return cadvert.analyze(path)


def test_step_of_an_assembly_keeps_its_tree(coloured, tmp_path):
    data = export_part("step", coloured.shape, name="Stapel ü", assembly=coloured.assembly)
    assert data.isascii() and b"Distanz \\X2\\00D8\\X0\\40" in data
    assert data.count(b"= PRODUCT(") == 3                        # two parts and the whole
    path = tmp_path / "again.step"
    path.write_bytes(data)
    again = cadvert.analyze(path).assembly
    assert again.root_name == "Stapel ü"
    for a, b in zip(again.instances, coloured.assembly.instances, strict=True):
        assert (a.name, a.path, a.color, a.material) == (b.name, b.path, b.color, b.material)
        assert all(a.bbox[k] == pytest.approx(b.bbox[k], abs=1e-6) for k in "XYZ")
    assert [(i.name, i.color, i.material) for i in again.instances] == [
        ("Plate", "#ff0000", "Stahl ß"), ("Distanz Ø40", "#336699", ""), ("Plate", "#ff0000", "Stahl ß")]


def test_3mf_and_glb_carry_the_parts_colours(coloured):
    data = export_part("3mf", coloured.shape, name="Stapel", assembly=coloured.assembly)
    assert [name for name, _, _ in _read_3mf(data)] == ["Plate 1", "Distanz Ø40", "Plate 2"]
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        root = ET.fromstring(z.read("3D/3dmodel.model"))
    [bases] = root.findall("m:resources/m:basematerials", NS)
    colors = [b.get("displaycolor") for b in bases]
    objects = root.findall("m:resources/m:object", NS)
    assert bases.get("id") not in [o.get("id") for o in objects]
    assert all(o.get("pid") == bases.get("id") for o in objects)
    assert [colors[int(o.get("pindex"))] for o in objects] == ["#FF0000", "#336699", "#FF0000"]

    data = export_part("glb", coloured.shape, name="Stapel", assembly=coloured.assembly)
    (n,) = struct.unpack_from("<I", data, 12)
    gltf = json.loads(data[20:20 + n])
    used = [gltf["materials"][m["primitives"][0]["material"]]["pbrMetallicRoughness"]["baseColorFactor"]
            for m in gltf["meshes"]]
    assert used[0] == used[2] == [1, 0, 0, 1]
    assert used[1] == pytest.approx([0.0331, 0.13287, 0.31855, 1], abs=1e-4)      # linear light, as glTF has it


def test_parts_list_has_materials_when_there_are_any(coloured):
    def rows(assembly):
        data = export_part("bom.csv", coloured.shape, assembly=assembly)
        return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))

    assert [(r["Part"], r["Quantity"], r["Material"]) for r in rows(coloured.assembly)] == [
        ("Plate", "2", "Stahl ß"), ("Distanz Ø40", "1", "")]
    assert "Material" not in rows(_three_blocks()[1])[0]


def test_a_triangle_missing_from_a_curved_face_is_noticed_and_made_again(monkeypatch):
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopLoc import TopLoc_Location

    from cadvert import export
    from cadvert.build import build_part
    from cadvert.shapes import _faces
    body = build_part({"steps": [{"op": "freeform", "axis": "x", "top": [[0, 10], [40, 30], [90, 12]], "bottom": 0,
                                  "width": [[0, 30], [50, 50], [90, 30]], "start": "round", "end": "round"}]}).shape
    BRepMesh_IncrementalMesh(body, 0.2, False, 0.3, True)
    face = max(_faces(body), key=lambda f: BRep_Tool.Triangulation_s(f, TopLoc_Location()).NbTriangles())
    assert not export._is_torn(face)
    mesh = BRep_Tool.Triangulation_s(face, TopLoc_Location())
    mesh.SetTriangle(mesh.NbTriangles() // 2, mesh.Triangle(1))
    assert export._is_torn(face)

    whole, asked = export.open_edges(export.weld(export.tessellate(body)[0]).triangles), []
    monkeypatch.setattr(export, "_is_torn", lambda f: asked.append(f) or len(asked) == 1)
    again = export.weld(export.tessellate(body)[0])
    assert whole == 0 == export.open_edges(again.triangles) and len(asked) > 1
