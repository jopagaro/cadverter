"""Assembly structure: face → named component, quantities, and mass.

These cover the invariants that matter. Face IDs must line up with the topology graph
(they come from the same loaded shape), every face of an assembly should be attributed,
and files with no product structure must degrade quietly rather than inventing one.
"""
from pathlib import Path

import pytest

import cadvert
from cadvert.assembly import PALETTE, AssemblyInfo, ComponentInstance, components_summary, extract_assembly, fill_colors

SAMPLES = Path(__file__).parent.parent / "samples"
SAMPLE = SAMPLES / "test_block_with_holes.step"


class TestDataModel:
    def test_empty_assembly_is_falsey(self):
        a = AssemblyInfo()
        assert not a
        assert a.instance_count == 0 and a.part_count == 0
        assert a.owner_of_face(1) is None
        assert a.owner_of_faces([1, 2]) is None
        assert a.bill_of_materials() == []

    def test_extract_with_no_shape_is_safe(self):
        assert not extract_assembly(None, None)

    def test_instance_location(self):
        assert ComponentInstance(0, "x").location == "(top level)"
        assert ComponentInstance(0, "x", path=("A", "B")).location == "A / B"

    def test_bom_groups_instances_and_totals_volume(self):
        a = AssemblyInfo(instances=[
            ComponentInstance(0, "Screw", face_ids=[1], volume=10.0),
            ComponentInstance(1, "Screw", face_ids=[2], volume=10.0),
            ComponentInstance(2, "Plate", face_ids=[3], volume=100.0),
        ])
        bom = a.bill_of_materials()
        assert bom[0]["name"] == "Screw" and bom[0]["quantity"] == 2       # qty first
        assert bom[0]["volume_total"] == pytest.approx(20.0)
        assert bom[1]["name"] == "Plate" and bom[1]["quantity"] == 1

    def test_owner_of_faces_uses_majority(self):
        a = AssemblyInfo(
            instances=[ComponentInstance(0, "A"), ComponentInstance(1, "B")],
            face_owner={1: 0, 2: 0, 3: 1},
        )
        assert a.owner_of_faces([1, 2, 3]).name == "A"
        assert a.owner_of_faces([3]).name == "B"
        assert a.owner_of_faces([99]) is None

    def test_summary_lists_each_part_once_with_what_is_known(self):
        a = AssemblyInfo(instances=[
            ComponentInstance(0, "Plate", color="#112233", material="Steel"),
            ComponentInstance(1, "Screw"), ComponentInstance(2, "Screw"), ComponentInstance(3, "Pin")])
        assert components_summary(a) == [
            {"name": "Plate", "quantity": 1, "color": "#112233", "material": "Steel"},
            {"name": "Screw", "quantity": 2}, {"name": "Pin", "quantity": 1}]
        # What a design says wins over what its file says.
        looks = {"Plate": {"material": "Brass"}, "Screw": {"color": "#445566", "material": ""}, "Gone": {"color": "#000000"}}
        assert components_summary(a, looks) == [
            {"name": "Plate", "quantity": 1, "color": "#112233", "material": "Brass"},
            {"name": "Screw", "quantity": 2, "color": "#445566"}, {"name": "Pin", "quantity": 1}]
        assert components_summary(None) == components_summary(AssemblyInfo()) == []

    def test_parts_without_a_colour_get_one_each(self):
        a = AssemblyInfo(instances=[
            ComponentInstance(0, "Plate", color="#112233"), ComponentInstance(1, "Screw"),
            ComponentInstance(2, "Pin"), ComponentInstance(3, "Screw")])
        assert a.colors() == ["#112233", PALETTE[0], PALETTE[1], PALETTE[0]]

    def test_colours_chosen_keep_clear_of_those_given(self):
        from cadvert.assembly import _shade

        def apart(a, b):
            return sum((x - y) ** 2 for x, y in zip(_shade(a), _shade(b))) ** 0.5

        assert _shade("#ffffff") == pytest.approx([100, 0, 0], abs=0.02)
        assert _shade("#ff0000") == pytest.approx([53.24, 80.09, 67.2], abs=0.05)
        # A cover on a blue-grey base isn't given the palette's blue.
        base, cover = fill_colors(["#6f95b8", ""])
        assert base == "#6f95b8" and apart(base, cover) > 30
        assert fill_colors(["", "#6f95b8"])[0] == cover
        # With screws and nuts in the list as well, a dozen parts are still told apart.
        steel = ["#5b6067", "#8f969d", "#a3a9ae", "#b4b9bd", "#c6cbd0"]
        chosen = fill_colors([""] * 12 + steel)
        assert all(apart(a, b) > 15 for k, a in enumerate(chosen[:12]) for b in chosen[:k] + steel)
        # More parts than colours: they repeat, but never side by side.
        many = fill_colors([""] * 60)
        assert set(many) == set(PALETTE) and all(apart(a, b) > 15 for a, b in zip(many, many[1:]))


class TestRealFile:
    @pytest.fixture(scope="class")
    def result(self):
        if not SAMPLE.exists():
            pytest.skip("sample missing")
        return cadvert.analyze(SAMPLE)

    def test_single_part_still_analyses(self, result):
        assert len(result.graph.faces) == 8
        assert len(result.features) == 3

    def test_face_ids_align_with_the_topology_graph(self, result):
        """The whole design rests on this: IDs must come from the same loaded shape."""
        a = result.assembly
        if not a:
            pytest.skip("no structure in this sample")
        graph_ids = {f.id for f in result.graph.faces}
        assert set(a.face_owner) <= graph_ids, "attributed a face the graph does not have"

    def test_mass_properties_needs_structure_or_says_so(self, result):
        m = result.mass_properties()
        assert "error" in m or m["total_mass_g"] > 0

    def test_mass_scales_with_density(self, result):
        if not result.assembly:
            pytest.skip("no structure")
        a = result.mass_properties(density_g_cm3=1.0)["total_mass_g"]
        b = result.mass_properties(density_g_cm3=2.0)["total_mass_g"]
        # Outputs are rounded to 3 dp, so allow a rounding step either way.
        assert b == pytest.approx(a * 2, abs=0.002)

    def test_mass_reports_its_assumptions(self, result):
        m = result.mass_properties()
        if "error" not in m:
            assert m["assumptions"], "a mass figure must carry its assumptions"


class TestGracefulWithoutStructure:
    """Meshes and IGES have no product tree; nothing may pretend otherwise."""

    @pytest.mark.parametrize("stem", ["block.stl", "block.iges"])
    def test_no_invented_structure(self, tmp_path, stem):
        src = SAMPLES / stem
        if not src.exists():
            pytest.skip(f"{stem} not generated")
        r = cadvert.analyze(src)
        assert r.assembly is None or not r.assembly
        assert "ASSEMBLY —" not in r.to_text()
        assert "error" in r.mass_properties()


def test_tool_definitions_include_the_new_tools():
    from cadvert.server import TOOL_NAMES
    assert {"get_component", "compute_mass"} <= TOOL_NAMES


def test_component_tools_handle_a_file_without_structure():
    from cadvert.server import _execute_tool
    session = {"graph": None, "assembly": None, "units": "mm"}
    assert "error" in _execute_tool(session, "get_component", {"name": "x"})
    assert "error" in _execute_tool(session, "compute_mass", {})


def _coloured_step(path, whole=None, faces=()):
    """A box and a pin under one roof, the box coloured as a whole or by face."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCP.Quantity import Quantity_Color, Quantity_TOC_sRGB
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDataStd import TDataStd_Name
    from OCP.TDocStd import TDocStd_Document
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.XCAFDoc import XCAFDoc_ColorSurf, XCAFDoc_DocumentTool

    from cadvert.export import document_bytes

    doc = TDocStd_Document(TCollection_ExtendedString("XmlOcaf"))
    shapes, colors = (tool(doc.Main()) for tool in (XCAFDoc_DocumentTool.ShapeTool_s, XCAFDoc_DocumentTool.ColorTool_s))

    def rgb(text):
        return Quantity_Color(*(v / 255 for v in bytes.fromhex(text[1:])), Quantity_TOC_sRGB)

    root = shapes.NewShape()
    TDataStd_Name.Set_s(root, TCollection_ExtendedString("Machine"))
    box = BRepPrimAPI_MakeBox(10.0, 10.0, 10.0).Shape()
    for name, shape in (("Box", box), ("Pin", BRepPrimAPI_MakeCylinder(2.0, 30.0).Shape())):
        label = shapes.AddShape(shape, False)
        TDataStd_Name.Set_s(label, TCollection_ExtendedString(name))
        shapes.AddComponent(root, label, TopLoc_Location())
        if name == "Box":
            if whole:
                colors.SetColor(label, rgb(whole), XCAFDoc_ColorSurf)
            it = TopExp_Explorer(shape, TopAbs_FACE)
            for color in faces:
                colors.SetColor(shapes.AddSubShape(label, it.Current()), rgb(color), XCAFDoc_ColorSurf)
                it.Next()
    shapes.UpdateAssemblies()
    path.write_bytes(document_bytes(doc, "Machine"))


@pytest.mark.parametrize("given, seen", [
    ({"whole": "#8aa0b4"}, "#8aa0b4"),
    ({"faces": ["#ff0000", "#336699", "#336699", "#336699", "#336699"]}, "#336699"),      # most of its faces
    ({"whole": "#8aa0b4", "faces": ["#ff0000", "#ff0000"]}, "#8aa0b4"),                     # only a mark on it
])
def test_a_part_has_the_colour_one_sees_most(tmp_path, given, seen):
    _coloured_step(tmp_path / "a.step", **given)
    info = cadvert.analyze(tmp_path / "a.step").assembly
    assert [(i.name, i.color) for i in info.instances] == [("Box", seen), ("Pin", "")]
    assert info.colors() == [seen, PALETTE[1]]           # the palette's blue is too near these
