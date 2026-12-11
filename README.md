# CADVERT

**Turn CAD files into something an AI can actually read.**

A STEP file is a boundary representation — dense surface equations and topology
built for CAD kernels, not for language models. Paste one into an LLM and it
chokes; show it a screenshot and the model can see the shape but can't tell you
the wall is exactly 11.000 mm thick. In engineering, the number is the point.

CADVERT reads the CAD file directly and extracts the **exact** geometry the
engineer authored — dimensions, holes, fillets, wall thicknesses, tolerances —
as clean, structured text (and other representations) any model can reason over.
Geometry is analytical, straight from the B-REP — never tessellated or
approximated.

```bash
pip install cadvert
```

## Quick start

```python
import cadvert

result = cadvert.analyze("bracket.step")

print(result.to_text())     # LLM-ready structured document (the flagship)
result.to_dict()            # JSON-safe analysis for quoting / CI / DBs
result.to_json()
result.to_graph()           # networkx face-adjacency graph  (GNN / UV-Net)
result.to_points(2048)      # (N,3) surface point cloud       (PointNet / 3D-CNN)
```

For an assembly, CADVERT reads the product tree: every face is attributed to a named
component, so you get a bill of materials with quantities and per-part volume alongside
the geometry.

```
DESIGN: Cylindrical face chamfering machine
AUTHORED IN: Autodesk Inventor 2021
ASSEMBLY — 183 parts of 45 types
   qty  part                                 volume each
    36  ISO 4762 - M5 x 10                     435.1 mm³
     8  LBHSW20                             26,318.7 mm³
     4  DIN 625 T1 - 6205 - 25 x 52 x 15    15,744.5 mm³
```

Which turns questions of quantity into arithmetic over measured geometry:

```python
result = cadvert.analyze("machine.step")
result.assembly.bill_of_materials()          # qty, volume, where each part is fitted
result.component_of_face(1500).name          # 'LBHSW20'
result.mass_properties(7.85, "ISO 4762")     # 66 screws, 337.1 g, 11.89 oz
```

Files without a product tree (a single part, IGES, a mesh) simply report no assembly
rather than inventing one.

Part of a `to_text()` output (`samples/test_block_with_holes.step`):

```
[GLOBAL PROPERTIES]
Bodies: 1  |  Faces: 8  |  Edges: 18
Bbox: X[0.000,60.000]  Y[0.000,40.000]  Z[0.000,20.000]  |  Size: 60.000 × 40.000 × 20.000 mm
Volume: 45,989.4 mm³  |  Area: 9,604.2 mm²

[FEATURES — 3 total | use get_feature(id) for full geometry]
  hole_1: THROUGH HOLE  d=8.000mm  depth=20.000mm  axis=(0.000, 0.000, 1.000)  at (15.000, 20.000, 0.000)
  hole_2: THROUGH HOLE  d=8.000mm  depth=20.000mm  axis=(0.000, 0.000, 1.000)  at (45.000, 20.000, 0.000)
  pattern_1: PATTERN       2× through hole ∅8.000 mm: 30.000 mm apart along X  [hole_1–hole_2]

[SPATIAL RELATIONSHIPS]
  pattern_1 (2 holes): center 15.000 and 20.000mm from the nearest sides, 11.000mm of material
  Neighbours in pattern_1: 30.000mm center to center, 22.000mm of material between them
```

Every length is in millimetres, whatever the file was drawn in.

## Supported formats

| Extension | Pipeline | Notes |
|-----------|----------|-------|
| `.step` `.stp` | Full B-REP | Features, spatial, GD&T (AP242) |
| `.iges` `.igs` | Full B-REP | Features, spatial |
| `.brep` | Full B-REP | Features, spatial |
| `.stl` `.obj` | Mesh | Global properties + point cloud |
| `.dxf` | 2D drawing | Entities, layers, dimensions, text |

## Representations

| Method | Output | For |
|--------|--------|-----|
| `.to_text()` | Structured text | Prompting an LLM (Claude, GPT) |
| `.to_dict()` / `.to_json()` | JSON | Quoting engines, CI checks, databases |
| `.to_graph()` | `networkx` graph (lossless) | Graph neural networks |
| `.to_points(n)` | `(N,3)` array | PointNet, 3D CNNs |

## Optional extras

```bash
pip install cadvert[graph]   # networkx  → .to_graph()
pip install cadvert[mesh]    # trimesh   → area-weighted .to_points(), OBJ
pip install cadvert[dxf]     # ezdxf     → .dxf drawings
pip install cadvert[server]  # local REST engine + web UI
pip install cadvert[llm]     # OpenAI + Claude chat providers (server / desktop app)
pip install cadvert[full]    # everything
```

## Design from a description

The apps, and any program that calls the server's `/design` and `/chat`, can also make things.
The AI writes a recipe, plain JSON with a fixed vocabulary, and cadvert builds it with
OpenCASCADE, checks it, and shows the AI what came out. Nothing the AI writes is run as code.

| Tool | Makes | Saves as |
|------|-------|----------|
| `build_part` | One part: solids, holes and tapped holes, threads, gears, freeform bodies, fillets | STEP, STL, 3MF, OBJ, GLB |
| `build_assembly` | Several parts put together, with catalogue screws, nuts and bearings | The same, with the tree, names and colours |
| `make_drawing` | A 2D drawing with dimensions, hatching and a title block | DXF, PDF, SVG |
| `make_drawing_set` | Numbered sheets: every plan of a building, or a product's workshop drawings | One PDF, or a ZIP of DXF files |

`cadvert.build.build_part(recipe)`, `cadvert.assemble.build_assembly(recipe)`,
`cadvert.draw.build_drawing(recipe)` and `cadvert.planset.build_set(recipe)` do the same from Python.

## Mac, iPad and iPhone app

A native SwiftUI app with the same design and flows as the web UI lives in
[`APPLE OS APP/`](APPLE%20OS%20APP/README.md). On the Mac it bundles the Python +
OpenCASCADE engine and works fully offline; on iPad/iPhone it connects to a hosted
`cadvert-server`. Questions can be answered by Apple's on-device model (macOS 26 /
iOS 26, no key), OpenAI, or Claude — the server's `/chat` takes an `X-Provider` header
and the web UI's model menu lists both vendors. See that folder's README for building and DISTRIBUTION.md for
selling it (Mac App Store, direct DMG, iOS).

## CLI

```bash
cadvert part.step -o out.hsd.txt      # convert to an HSD document
cadvert-server                        # REST API on http://localhost:8000
```

## Building an AI CAD tool

Register `analyze` as a tool in your LLM framework and the model can answer
questions about real parts using real dimensions:

```python
def analyze_cad(file_path: str) -> str:
    return cadvert.analyze(file_path).to_text()
```

Requires Python 3.10+. Core install ships `cadquery-ocp` (OCCT bindings) and
`numpy` — no other heavy dependencies.
