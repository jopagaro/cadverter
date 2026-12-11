# App Store listing copy

Every field App Store Connect asks for, with a draft. Edit freely — these are written to be
usable as-is, not to be admired.

---

## Name (30 characters max)

```
CADVERT
```

## Subtitle (30 characters max)

```
Exact CAD geometry, offline AI
```

That is exactly 30 characters, Apple's limit. Alternatives if you want a different emphasis:
- `Read CAD files with AI` (28)
- `CAD analysis that's exact` (25)

## Promotional text (170 max — editable without a new review)

```
New: describe a part, an assembly or a drawing and AI builds it as real CAD. And read STEP, IGES and BREP files exactly, right on your Mac.
```

139 characters. It names only the formats that get exact dimensions; STL and OBJ are meshes
and report overall size only, which the description already says.

## Description (4000 max)

```
CADVERT reads CAD files the way an engineer does — from the geometry the designer authored, not from a picture of it.

Now it makes CAD too: describe a part, an assembly or a drawing in plain words, and get a real model you can open in any CAD program.

Open a STEP, IGES or BREP file and CADVERT extracts the exact analytical geometry: hole diameters, wall thicknesses, fillet radii, bounding boxes, volumes and centres of mass. Every value comes straight from the file's own definitions, so a wall that is 11.000 mm thick is reported as 11.000 mm — not as an estimate from a mesh.

EXACT, NOT APPROXIMATE
Most tools convert CAD into triangles before doing anything with it, which throws away the precision that made it CAD. CADVERT walks the boundary representation directly.

WHAT IT FINDS
• Through holes, blind holes, counterbores and countersinks, with standard size matching
• Fillets, chamfers, bosses, pockets and repeating patterns
• Wall thicknesses, hole-to-hole distances and edge clearances
• Full topology: every face and edge, with dihedral angles and connectivity
• Assembly structure — which named part each face belongs to, with quantities
• GD&T annotations from AP242 files

DESIGN PARTS AND ASSEMBLIES
Say what you need, with the sizes that matter, then ask for changes: "make it 10 mm longer", "use M5 screws". You get an exact solid, not a mesh: holes, fillets, real threads, gears, springs, curved bodies, and assemblies with standard screws, nuts and bearings. CADVERT checks for parts that run into each other and shows the result from every side. Designing needs your own OpenAI or Anthropic key.

DRAWINGS AND PLANS
Ask for a dimensioned 2D drawing and save it as DXF or PDF. Describe a building and get a set of sheets: floor plans, elevations, sections and schedules. You can open DXF drawings as well. Plans are a starting point for a professional to check, not a permit set.

INTERACTIVE 3D VIEW
Rotate, zoom and pan the part, jump to any standard view, and click a face to see exactly what it is — the feature it belongs to, its size, and its component. Pull an assembly apart with the Explode slider, or hide the parts in your way. Turn on a measuring grid or the part's overall dimensions, and save what you see as an image.

ASK QUESTIONS ABOUT YOUR PART
Ask "what size tap do these holes need" or "is this machinable from one side" and get an answer grounded in real measurements. Ask to see something — a hole, a thin wall, a component — and CADVERT highlights it in the 3D view and turns the view to it. On Macs with Apple Intelligence this runs entirely on device, free, with no key and no account. You can also use your own OpenAI or Anthropic key if you prefer those models.

EXPORT
• STL and 3MF for 3D printing, in millimetres
• OBJ, and GLB for the web
• STEP, from IGES or BREP files and from your own designs
• DXF, SVG and PDF for drawings
• A bill of materials for assemblies, and a table of every feature, as CSV
• The full geometry document as text, ready for a report or a quote

EVERYTHING RUNS ON YOUR MAC
The geometry engine is built in. No server, no account, no subscription, and your files never leave your machine. Reading and measuring work with the network switched off. For anyone under NDA, that is the point. If you choose OpenAI or Anthropic, your messages and text about the part's geometry go to that provider, with your own key. For something you design with them, pictures of that design go too.

SUPPORTED FORMATS
STEP (.step, .stp), IGES (.iges, .igs), BREP — full analysis with features and measurements. STL and OBJ — global properties only, since a mesh has no exact geometry to read. DXF — 2D drawings.

REQUIREMENTS
macOS 14 or later on Apple silicon or Intel. Apple Intelligence features need macOS 26 and an Apple silicon Mac; without it, analysis works exactly the same and questions need an API key. Designing parts and drawings always needs an OpenAI or Anthropic key, which that company bills you for.
```

## Keywords (100 characters max, comma-separated, no spaces after commas)

```
CAD,STEP,IGES,DXF,design,engineering,mechanical,3D,drawing,floor plan,CNC,machining,DFM,BREP
```

That is 92 characters. Do not repeat the app name — Apple already indexes it.

## Category

- **Primary:** Developer Tools *(matches the current `LSApplicationCategoryType`)*
- **Alternative:** Graphics & Design, or Productivity

Developer Tools is the least competitive of the three and matches how the app behaves.
Graphics & Design gets more browsing traffic but puts you next to illustration apps.

## URLs

All three point at CADVERT's own pages under conviviumllc.com — never the Convivium
homepage, which lists every app. Paste them exactly; WordPress serves them without a
trailing slash.

| App Store Connect field | URL | Shown on the App Store as |
|---|---|---|
| Support URL (required) | `https://conviviumllc.com/cadvert/support` | "App Support" |
| Privacy Policy URL (required) | `https://conviviumllc.com/cadvert/privacy` | "Privacy Policy" |
| Marketing URL (optional) | `https://conviviumllc.com/cadvert` | "Developer Website" |

The Privacy Policy URL is entered under App Privacy, not on the version page.

## Copyright

```
© 2026 Convivium LLC
```

## Version and What's New

```
1.0.1
```

"What's New in This Version" (4000 max):

```
CADVERT now makes CAD as well as reading it.

DESIGN PARTS AND ASSEMBLIES
Describe what you need and get an exact solid model. Then ask for changes in plain words.
• Real threads, gears, springs and keyways
• Curved, flowing bodies, solid or hollow
• Assemblies with standard screws, nuts and bearings, checked for parts that run into each other
• Save as STEP, STL, 3MF and more

DRAWINGS AND PLANS
• Dimensioned 2D drawings, saved as DXF, SVG or PDF
• Sets of building plans: floor plans, elevations, sections and schedules
• Open DXF drawings and ask about them

VIEWER
• Pull an assembly apart with the Explode slider
• See every part in a list, in the file's own colours, and hide the ones in your way

FIXED
• Questions answered by OpenAI's current models, which had stopped working

Designing uses your own OpenAI or Anthropic key. Reading and measuring files still needs no key, no account and no network.
```

1.0.0 went live on 22 November 2026 with "First release.".

---

## Price

**USD 9.99**, one-time. Set it in App Store Connect → CADVERT → Pricing and Availability;
Apple converts it for other storefronts. The website (`website/site.config`) says the same,
so change both together if it ever moves.

Apple takes 15% under the Small Business Program (applied for), so you keep about **$8.49**
per US sale, before any sales tax Apple collects on top in some regions.
