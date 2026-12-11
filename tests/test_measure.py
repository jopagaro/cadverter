"""Areas and volumes, which OpenCascade's own quick sums get wrong on freeform shapes."""
import math

import pytest

from cadvert import utils
from cadvert.build import build_part

ELLIPSE = {"type": "ellipse", "size": [60, 30]}
EGG = {"type": "spline", "points": [[30, 0], [10, 14], [-20, 12], [-30, 0], [-20, -12], [10, -14]]}


def outline_area(profile) -> float:
    """The area inside a spline, from many points of its edge."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    from cadvert.build import _profile_face
    total, edges = 0.0, TopExp_Explorer(_profile_face(profile, "XY", 0.0), TopAbs_EDGE)
    while edges.More():
        edge = BRepAdaptor_Curve(TopoDS.Edge_s(edges.Current()))
        a, b, n = edge.FirstParameter(), edge.LastParameter(), 20000
        points = [edge.Value(a + (b - a) * k / n) for k in range(n + 1)]
        total += sum(p.X() * q.Y() - q.X() * p.Y() for p, q in zip(points, points[1:])) / 2
        edges.Next()
    return abs(total)


def test_a_flat_face_with_a_curved_outline():
    for profile, area in ((ELLIPSE, math.pi * 30 * 15), (EGG, outline_area(EGG))):
        shape = build_part({"steps": [{"op": "extrude", "distance": 7, "profile": profile}]}).shape
        flat = [f for f in utils.faces_of(shape) if utils._area(f) == pytest.approx(area, rel=1e-4)]
        assert len(flat) == 2
        assert utils.volume_properties(shape).Mass() == pytest.approx(area * 7, rel=2e-4)


@pytest.mark.parametrize("corner", [[0, 0, 0], [5000, -3000, 800]])
def test_a_volume_is_the_same_wherever_the_part_stands(corner):
    x, y, z = corner
    steps = [{"op": "extrude", "distance": 20, "offset": z, "profile": {**EGG, "points": [[a + x, b + y] for a, b in EGG["points"]]}},
             {"op": "hole", "diameter": 6, "at": [x, y, z + 20]},
             {"op": "box", "mode": "cut", "size": [10, 60, 5], "corner": [x - 25, y - 30, z]}]
    made = build_part({"steps": steps})
    solid = utils.volume_properties(made.shape)
    whole = outline_area(EGG) * 20 - math.pi * 9 * 20
    assert whole * 0.93 < solid.Mass() < whole * 0.97
    here = build_part({"steps": [{"op": "extrude", "distance": 20, "profile": EGG}, {**steps[1], "at": [0, 0, 20]},
                                 {**steps[2], "corner": [-25, -30, 0]}]})
    home = utils.volume_properties(here.shape)
    assert solid.Mass() == pytest.approx(home.Mass(), rel=1e-5)
    a, b = solid.CentreOfMass(), home.CentreOfMass()
    assert (a.X() - x, a.Y() - y, a.Z() - z) == pytest.approx((b.X(), b.Y(), b.Z()), abs=2e-3)


def test_a_part_is_measured_once_however_often_it_is_used(monkeypatch):
    from OCP.BRep import BRep_Builder
    from OCP.gp import gp_Trsf, gp_Vec
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS_Compound
    one = build_part({"steps": [{"op": "extrude", "distance": 5, "profile": EGG}]}).shape
    together, make = TopoDS_Compound(), BRep_Builder()
    make.MakeCompound(together)
    for k in range(3):
        move = gp_Trsf()
        move.SetTranslation(gp_Vec(0, 100.0 * k, 0))
        make.Add(together, one.Moved(TopLoc_Location(move)))
    single, area = utils.volume_properties(one), utils.surface_area(one)
    monkeypatch.setattr(utils, "_is_freeform", lambda face: True)
    monkeypatch.setattr(utils, "_kind", lambda face: pytest.fail("measured again"))
    all_three = utils.volume_properties(together)
    assert all_three.Mass() == pytest.approx(3 * single.Mass(), rel=1e-12)
    assert all_three.CentreOfMass().Y() == pytest.approx(single.CentreOfMass().Y() + 100, abs=1e-6)
    assert utils.surface_area(together) == pytest.approx(3 * area, rel=1e-12)


@pytest.mark.parametrize("unit, name", [("INCH", "inches"), ("FT", "feet"), ("M", "metres"), ("CM", "centimetres"), ("MM", "")])
def test_a_file_in_other_units_is_read_into_millimetres(tmp_path, unit, name):
    from OCP.Interface import Interface_Static
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

    import cadvert
    shape = build_part({"steps": [{"op": "box", "size": [25.4, 50.8, 12.7]}]}).shape
    writer = STEPControl_Writer()
    Interface_Static.SetCVal_s("write.step.unit", unit)
    try:
        writer.Transfer(shape, STEPControl_AsIs)
        writer.Write(str(tmp_path / "a.step"))
    finally:
        Interface_Static.SetCVal_s("write.step.unit", "MM")
    read = cadvert.analyze(tmp_path / "a.step")
    assert read.to_dict()["units"] == "mm"
    assert read.graph.volume == pytest.approx(25.4 * 50.8 * 12.7)
    text = read.to_text()
    assert "Size: 25.400 × 50.800 × 12.700 mm" in text
    assert (f"the file was drawn in {name}" in text) == bool(name)


def test_the_size_of_a_part_with_rounded_edges_is_its_own():
    """OpenCascade's quick box is a tenth too big round a piece of a torus or a ball."""
    for steps, size in (([{"op": "cylinder", "diameter": 30, "height": 12}, {"op": "fillet", "radius": 3, "edges": "all"}], (30, 30, 12)),
                        ([{"op": "sphere", "diameter": 20}], (20, 20, 20))):
        box = utils.extent(build_part({"steps": steps}).shape)
        assert [b - a for a, b in box.values()] == pytest.approx(size, abs=1e-4)
