"""The text the model reads: short, in the part's units, and right."""
import re

import pytest

pytest.importorskip("OCP")

from cadvert import analyze
from cadvert.assemble import build_assembly
from cadvert.build import build_part, write_step


def read(tmp_path, *steps, **kw):
    path = tmp_path / "part.step"
    write_step(build_part({"steps": list(steps), **kw}).shape, path)
    return analyze(str(path))


def section(text, name):
    """The lines under a [NAME …] heading."""
    lines = text.split("\n")
    start = next((i for i, line in enumerate(lines) if line.startswith(f"[{name}")), None)
    return [] if start is None else lines[start + 1:lines.index("", start)]


PLATE = {"op": "box", "size": [80, 60, 12]}


@pytest.fixture(scope="module")
def plate(tmp_path_factory):
    corners = [[x, y, 12] for x in (-30, 30) for y in (-20, 20)]
    return read(tmp_path_factory.mktemp("plate"), PLATE,
                {"op": "hole", "thread": "M5", "at": corners},
                {"op": "hole", "thread": "M8", "at": [0, 0, 12], "depth": 10},
                {"op": "hole", "diameter": 5.5, "at": [0, -20, 12], "counterbore": {"diameter": 9.5, "depth": 5.5}},
                {"op": "hole", "diameter": 5.5, "at": [15, -20, 12], "countersink": {"diameter": 11}},
                {"op": "chamfer", "distance": 1, "edges": {"on_face": "-z", "type": "line"}})


def test_each_feature_reads_as_it_was_made(plate):
    lines = section(plate.to_text(), "FEATURES")
    assert sum("TAPPED HOLE   M5 (pitch 0.800mm)  d=4.200mm  depth=12.000mm through" in line for line in lines) == 4
    assert any("TAPPED HOLE   M8 (pitch 1.250mm)" in line and "depth=10.000mm blind" in line for line in lines)
    assert any("bore_d=5.500mm  cbore_d=9.500mm  cbore_depth=5.500mm  depth=12.000mm through" in line
               and "[M5 clearance]" in line for line in lines)
    assert any("COUNTERSINK   bore_d=5.500mm  sink_d=11.000mm  angle=90.000°  depth=12.000mm through" in line for line in lines)
    assert any(line.startswith("  4× CHAMFER  1.000mm × 45°") for line in lines)
    assert any("4× tapped hole M5: corners of a 60.000 × 40.000 mm rectangle" in line for line in lines)


def test_the_full_text_says_the_same(plate):
    text = plate.to_full_text()
    assert "Thread:          M5" in text and "Cbore depth:     5.500 mm" in text and "Depth:           12.000 mm (through)" in text
    assert "depth=0.000" not in text


def test_the_distances_are_few_short_and_useful(plate):
    text = plate.to_text()
    lines = section(text, "SPATIAL RELATIONSHIPS")
    assert 3 < len(lines) <= 15 and max(map(len, lines)) < 160
    assert sum(map(len, lines)) < 0.35 * len(text)
    assert any("pattern_1 (4 holes): center 10.000 and 10.000mm from the nearest sides, 7.500mm of material" in line for line in lines)
    assert any("counterbore_1 to countersink_1: 15.000mm center to center, 4.750mm of material between them" in line for line in lines)
    assert any("2.000mm of material underneath" in line for line in lines)
    assert any("0° to pull direction" in line for line in lines)
    assert not re.search(r"Undercut.*\d mm", text) and "face(s)" not in text


def test_an_outside_thread_is_a_thread(tmp_path):
    r = read(tmp_path, {"op": "cylinder", "diameter": 20, "height": 10},
             {"op": "threaded_rod", "size": "M16", "length": 25, "base": [0, 0, 10]})
    assert any("THREAD        M16 (pitch 2.000mm)  external  length=25.000mm" in line for line in section(r.to_text(), "FEATURES"))


def test_a_plain_part_stays_plain(tmp_path):
    text = read(tmp_path, {"op": "box", "size": [40, 30, 10]}, {"op": "hole", "diameter": 6, "at": [0, 0, 10]}).to_text()
    assert ("  hole_1: THROUGH HOLE  d=6.000mm  depth=10.000mm  axis=(0.000, 0.000, -1.000)  at (0.000, 0.000, 10.000)"
            in section(text, "FEATURES"))
    assert "Size: 40.000 × 30.000 × 10.000 mm" in text
    assert "-0.000" not in text


def test_many_of_one_size_take_one_line(tmp_path):
    r = read(tmp_path, {"op": "box", "size": [200, 200, 5]},
             {"op": "hole", "diameter": 10, "at": [-80, -80, 5], "pattern": {
                 "type": "linear", "direction": "+x", "count": 9, "spacing": 20, "direction2": "+y", "count2": 9, "spacing2": 20}})
    [line] = section(r.to_text(), "FEATURES")
    assert line.startswith("  81× THROUGH HOLE  d=10.000mm") and "9 × 9 grid" in line and line.endswith("[hole_1–hole_81]")


def test_the_numbers_are_in_mm_whatever_the_file_was_drawn_in(plate, tmp_path):
    from cadvert.document import render_tier0
    text = render_tier0(plate.graph, tmp_path / "a.step", features=plate.features, spatial=plate.spatial, units="m")
    assert "everything here is in mm" in text and "d=4.200mm" in text


# ── Assemblies ───────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def assembly(tmp_path_factory):
    at = [[x, y] for x in (-30, 30) for y in (-20, 20)]
    recipe = {
        "parts": {
            "base": {"name": "Base", "steps": [PLATE, {"op": "hole", "thread": "M5", "at": [[x, y, 12] for x, y in at]},
                                               {"op": "hole", "diameter": 10, "at": [0, 0, 12]}]},
            "cover": {"name": "Cover", "steps": [
                {"op": "box", "size": [80, 60, 8]}, {"op": "hole", "diameter": 10.4, "at": [0, 0, 8]},
                {"op": "hole", "id": "bolts", "diameter": 5.5, "at": [[x, y, 8] for x, y in at],
                 "counterbore": {"diameter": 9.5, "depth": 5.5}}]},
            "shaft": {"name": "Shaft", "steps": [{"op": "cylinder", "diameter": 10, "height": 60}]},
            "screw": {"standard": "socket_head_screw", "size": "M5", "length": 12}},
        "place": [{"part": "base"}, {"part": "cover", "to": "base.top"}, {"part": "shaft", "at": [0, 0, -10]},
                  {"part": "screw", "to": "cover.bolts"}]}
    path = tmp_path_factory.mktemp("assembly") / "a.step"
    build_assembly(recipe).write(path)
    return analyze(str(path))


def test_an_assemblys_features_are_told_part_by_part(assembly):
    lines = section(assembly.to_text(), "FEATURES")
    assert [line for line in lines if not line.startswith("  ")] == [
        " Base:", " Cover:", " Shaft:", " Standard and small parts, features not listed: 4× Socket head screw M5x12"]
    assert any(line.startswith("  4× TAPPED HOLE  M5") for line in lines[1:lines.index(" Cover:")])
    assert any(line.startswith("  4× COUNTERBORE") and "cbore_depth=5.500mm" in line for line in lines[lines.index(" Cover:"):])
    assert len(lines) < 14


def test_an_assembly_has_clearances_and_no_moulding_advice(assembly):
    lines = section(assembly.to_text(), "SPATIAL RELATIONSHIPS")
    assert "  Cover and Shaft: 0.400mm of room (∅10.000 in ∅10.400, on the diameter)" in lines
    assert "  Exactly the same size, shaft and hole: Base–Shaft (∅10.000)" in lines
    assert "  Flat against each other: Base–Cover" in lines
    assert not [line for line in lines if re.search("Undercut|Draft|Symmetric|screw", line)]
    assert len(lines) <= 15


def test_the_full_text_leaves_the_screws_out_too(assembly):
    text = assembly.to_full_text()
    assert "── Base ──" in text and "4× Socket head screw M5x12" in text
    assert "Clearance between parts" in text and "pull direction" not in text


@pytest.mark.parametrize("name, catalogue", [
    ("Socket head screw M5x12", True), ("ISO 4762 - M5 x 16", True), ("Ball bearing 608", True), ("Hex nut M8", True),
    ("Washer M5", True), ("Dowel pin 4x20", True), ("DIN 625 T1 - 6205", True), ("Heat-set insert M3", True),
    ("Lead screw M16", False), ("Screw retaining fork", False), ("Nut housing", False), ("Bearing block", False),
    ("Linear rail 15", False), ("Pin", False), ("Base", False)])
def test_which_names_are_standard_parts(name, catalogue):
    from cadvert.document import _CATALOGUE
    assert bool(_CATALOGUE.match(name)) is catalogue


# ── Nothing it can't describe may lose a part ────────────────────────────────

@pytest.mark.parametrize("steps", [
    [{"op": "box", "mode": "cut", "size": [10, 20, 10], "center": [x, 0, 12]} for x in (-15, 15)],
    [{"op": "text", "text": "PILLS", "size": 12, "mode": "cut", "depth": 0.8, "at": [0, 0, 12]}]])
def test_equal_pockets_and_sunk_letters_are_described(tmp_path, steps):
    r = read(tmp_path, PLATE, *steps)
    assert "2× pocket" in r.to_text() and "couldn't" not in r.to_text() + r.to_full_text()


def broken(*_, **__):
    raise KeyError("diameter")


@pytest.mark.parametrize("failing", ["_describe", "_feature_lines", "_feature_block", "_features_section", "_measures", "_spatial_section",
                                     "_render_components", "_global_properties", "_face_block", "_clearance_lines"])
def test_a_section_that_fails_is_left_out_and_the_rest_kept(plate, monkeypatch, failing):
    import cadvert.document as document
    monkeypatch.setattr(document, failing, broken)
    short, full = plate.to_text(), plate.to_full_text()
    assert "Size: 80.000 × 60.000 × 12.000 mm" in short and "[TOOLS AVAILABLE" in short
    assert "IDENTIFIED FEATURES" in full and "SPATIAL RELATIONSHIPS" in full


def test_a_feature_without_its_measurements_is_still_listed(plate, tmp_path):
    from cadvert.document import render_document, render_tier0
    from cadvert.features import DetectedFeature
    odd = [DetectedFeature(kind, [1], [1], {}, 0.5, notes="") for kind in ("THROUGH_HOLE", "PATTERN", "TEETH", "SOMETHING_NEW")]
    (tmp_path / "a.step").write_text("")
    for render in (render_tier0, render_document):
        text = render(plate.graph, tmp_path / "a.step", features=odd + plate.features, spatial=plate.spatial)
        assert "something" in text.lower() and "M5" in text


def test_a_gear_is_one_line(tmp_path):
    lines = section(read(tmp_path, {"op": "gear", "module": 1.5, "teeth": 48, "width": 12, "bore": 12}).to_text(), "FEATURES")
    assert len(lines) == 2 and any("TEETH         48 round the outside" in line and "module 1.5" in line for line in lines)
