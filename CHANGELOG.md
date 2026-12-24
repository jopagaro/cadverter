# Changelog

## Unreleased

### Fixed

- **Tables in answers squeezed their columns to a letter or two (web app).** A reply's
  table could show "Mas / s" for "Mass" and break "124 g" over two lines, because words were
  allowed to break anywhere. Words now stay whole when columns are sized, short cells (a
  size with its unit, a name) stay on one line, and a table too wide for the message
  scrolls sideways instead.
- **The model picker silently answered with a different model than you chose.** The server
  kept a hardcoded allow-list and quietly substituted a cheap default for anything not on
  it, so a user could select their best model and never learn they were answered by another.
  Requested models now pass through to the provider, which either works or returns a clear
  error. The lists themselves were two generations stale (GPT-4o, GPT-4.1) and are now
  current on both sides, including Claude Fable 5.1.

- **OpenAI's current models refused every question about a part, and every design.** Since GPT-5.4 OpenAI takes
  tools together with reasoning only over its Responses API; CADVERT still used chat completions and got
  "Function tools with reasoning_effort are not supported". It now uses the Responses API, with nothing stored
  at OpenAI, keeps a model's reasoning from one step of an answer to the next, and shows it the pictures of
  what it made as part of the tool's answer. Needs `openai` 1.66 or later.
- **A design could stop after its first build with the newest Claude models.** Their thinking is tied to the tools
  they were offered, and building the first part added more. The list now stays the same throughout.
- **Errors from OpenAI and Anthropic are shown in their own words**, without the code around them, and an answer
  that ran out before a word was written says so instead of staying empty.

- **Designing with an OpenAI key.** OpenAI refuses a request in which a tool's description is longer than
  1,024 characters, and the design tools' were ten times that. Their instructions are now part of the
  system message for OpenAI's models.

- **Saving a key in the middle of a design lost the design.** The Mac app restarts the engine and builds the
  design again, but passed its named sizes on in another order, and they were only worked out in the order
  written. They now work in any order, and the app passes a design on exactly as written.
- **The Mac app could start without a window** after a forced quit or a restart, if the name macOS had kept
  its window under no longer matched (another chip, or a system update). It now always opens a fresh one.
- **A key pasted with something around it was refused.** Quotes, `OPENAI_API_KEY=`, spaces and characters that
  can't be seen are left out, a key of the other company or a shortened one is told as such, and Settings no
  longer says "Saved" when it wasn't.

- **A hole that wasn't there.** Of several holes drilled in one step into a freeform body, OpenCascade now
  and then makes only some, without a word. Each is now looked for in the result, and the step done another
  way if one is missing.
- **Screws whose heads stick out.** An assembly now says so where a counterbore on a curved surface is too
  shallow to hide the head all round, and `"for": "M3"` takes a deeper `"counterbore": {"depth": 8}`.

### Added

- **Cards and buttons in answers (experimental, web app).** With Settings → Answers → Cards
  and buttons on, the model can end a reply with an OpenUI Lang block that the page draws as
  cards: values with a Show button that lights them up in the 3D view, warnings, the
  assumptions behind a design with a Change button, and follow-up questions as buttons. The
  page sends `"ui": "openui"` and the engine adds the rules for it; other clients are
  unchanged. Built from `openui/` (see its README).
- **Design a part from a description.** `POST /design` starts a session with no file; its
  chat offers the model a `build_part` tool, which takes a JSON recipe (boxes, cylinders,
  extrusions, revolves, holes with counterbores and countersinks, patterns, fillets,
  chamfers, shells, mirrors) and builds an exact solid with OpenCascade. The model sees
  the analysis of what it built and corrects itself, every lookup tool works on the
  result, each build streams a `part` event to the client, and the part exports as STEP
  named after itself. Nothing the model writes is run as code: `cadvert.build` checks every
  step against a fixed vocabulary and reports the step that failed and why. In the app:
  New part or assembly (sidebar, empty state, File menu, ⇧⌘N).
- **Real threads, gears and springs.** Tapped holes and threaded rods with the thread itself modelled:
  metric, inch, trapezoidal, Acme, pipe and bottle-neck, with several starts, left-handed, and with
  clearance for printing. A hole can be made `"for": "M5"`, with its head counterbored or
  countersunk at the standard sizes. Keyways and circlip grooves come at theirs. Spur, helical, herringbone and ring gears and racks with true
  involute teeth, springs, and any profile wound along a helix.
- **Flowing shapes.** `freeform` makes a body from its silhouettes (the top line, the bottom line, the
  width), such as a mouse, a car or a tool handle, solid or with an even wall; `loft` and `sweep` run
  through sections or along a path; extrusions can taper, twist and end in a dome; profiles can be
  splines, ellipses and airfoils; a part's top can be a curved surface. Lettering, windows, buttons
  and split lines are pressed into a curved body or raised from it, following its curves. `shell` hollows
  a body joined from several of them, and `"shapes"` names one to use again: smaller by a wall to
  hollow it, or a piece of its skin as the button that fits its opening.
- **Assemblies.** A design session also offers `build_assembly`: each part is described once and
  placed any number of times, by coordinates or, better, by a point of another part: a screw to
  a hole, a lid to the top of its box. `"spin": "fit"` turns a lid until its thread engages, or a gear
  until its teeth mesh. Screws, bolts, nuts, washers, dowel pins, keys, circlips, threaded
  inserts, ball bearings and stepper motors come from a catalogue at their real sizes, metric and
  inch. It warns about parts that run into each other, threads that are out of step, a screw in a
  hole that is neither tapped for it nor lets it past, and parts that nothing holds. The STEP
  file has the product tree with names, colours and materials, and assemblies that are opened
  show the colours of their file.
- **Sets of drawings.** A drawing session also offers `make_drawing_set`: many numbered sheets
  with one title block, from one recipe. A building is described once, as levels, walls,
  openings, rooms, stairs, a roof and a foundation, and gives its floor plans, elevations,
  sections, roof, foundation, electrical and site plans, the door, window and room schedules and
  a cover with the index, so that they agree with each other. It is checked the way a plan
  checker would: a bedroom without an escape window, a stair that is too steep, a door that opens
  into furniture. Sets export as one PDF, or as a ZIP of DXF files; single drawings export as PDF
  too.
- **Named sizes, formulas and repeats** in every recipe: `"params": {"w": 80}`, then `"=w/2"`, and
  a step or a run of points repeated over a counter. Formulas are arithmetic, worked out by
  cadvert itself.
- **Changes by difference.** `"update": true` sends only what is different, down to one step of one
  part, so a change to a large design takes seconds instead of minutes.
- **The model sees what it built:** a picture from five sides and one view cut open, through any
  plane it asks for, or from any direction and close up on one place or one part.
- Builds run in a process of their own, so one that goes wrong inside OpenCascade, or never ends,
  is stopped and reported, and the app carries on.
- **Make a 2D drawing from a description.** `POST /design` with `{"kind": "drawing"}` starts
  a drawing session whose chat offers a `make_drawing` tool: a JSON recipe of lines,
  polylines with arcs, rectangles, circles, arcs, ellipses, slots, polygons, walls, centre
  marks, text, dimensions (linear, aligned, radius, diameter, angular), leaders, hatching,
  linear/polar patterns and mirrors, and an optional sheet (A0–A4, ANSI, ARCH) with a border
  and title block at an automatic or chosen scale. `cadvert.draw` writes it as a DXF that
  AutoCAD, BricsCAD and other CAD programs open; text, dimension, linetype and hatch sizes
  follow the drawing's scale. The model reads back the DXF analysis and is warned about
  steps drawn far from the rest, labels printed over one another, and odd hatch spacing.
  `GET /drawing/{id}` returns the drawing as vector paths for a client to show; exports are
  PDF, DXF and SVG. In the app: New drawing or plans (sidebar, empty state, File menu, ⌥⌘N), a 2D
  view with pan, zoom and fit that follows light and dark mode, and a Drawing Info card.
- **Drawings look drafted.** Layers get the pens, colours and line types their names call for;
  dimensions take rows of their own beside each view, chains included, and hole callouts and
  radius labels find a clear place; titled views on a sheet move apart to make room for them.
  Walls join where they meet and take real doors and windows; there are plan symbols at true
  size (beds, baths, kitchens, trees, cars), stairs, bolt circles, section lines, view titles,
  notes, tables, north arrows and scale bars; a sheet has a zoned frame and a title block of
  what is known, and feet drawings read in feet and inches at imperial scales. The model is
  shown a picture of each drawing, so it can correct what numbers don't tell it. Both apps show
  a sheet as white paper, with pens to scale.
- **Machine drawings.** Several views on a sheet, each at its own scale and in line with the one it is
  projected from; details cut out of a view by themselves; limits and fits on
  dimensions; surface finish, datums, geometric tolerances and weld symbols; tapped holes and
  threads, countersinks, break lines; screws, nuts, washers, circlips and bearings from the
  catalogue, seen from the side, the end or cut open; first or third angle, with its symbol.
- **The analysis says more in fewer lines.** Counterbores, countersinks and tapped holes are read as
  one hole with its size, threads are named (metric, inch, trapezoidal, Acme, several starts), gears
  are one line with their teeth and module, and there are grooves, ribs, raised pads and cut-outs. In
  an assembly, features stand under their part, and bought parts are only counted.
- Fixed: a CAD file drawn in metres or inches. Its numbers were in millimetres, as they should be, but
  could be labelled with the file's own unit. Tolerances in such a file are converted too.
- Fixed: volume, area and size of parts with freeform faces, and the area of flat faces with a curved
  outline. OpenCascade's quick sums were off by up to two thirds on a hollow body, and its boxes by a
  few tenths of a millimetre.
- Opening is faster where a part has many faces (a plate with 361 holes: its topology in 0.5 s instead
  of 7.6 s, the distances between its holes in 0.1 s instead of 105 s), and curved faces are shaded from
  the surface itself, without scratches.
- Fixed: a diameter or radius with its own text printed the sign twice ("4x ØØ6.6").
- STEP exports name the part after the file instead of "Open CASCADE STEP translator".
- `GET /models` asks the provider which models a key can actually use, so the picker stops
  going stale between releases. Without a key it returns curated suggestions, flagged as
  such. The app labels a live list so the user knows which they are looking at.



- **Cached parts were never expiring.** Cleanup walked only the in-memory session table,
  so anything left behind when the app quit was invisible to the next run and stayed
  forever — five-day-old files under a one-day limit. The sweep now walks the directory,
  runs once at startup as well as hourly, and collects orphans from previous runs.

### Added

- `CADVERT_DATA_DIR` chooses where cached parts live. The desktop app points it at its
  Caches directory, which is where Apple says regenerable data belongs and which resolves
  inside the sandbox container automatically; the CLI still falls back to the temp folder.
- `GET /cache` and `DELETE /cache` report and clear what is held on disk, so an app can
  show "26 MB across 15 parts" and offer a Clear button. Everything cached rebuilds from
  the original CAD file, so clearing is always safe.

### Removed

- **Accounts, plans and payment.** cadvert is a local engine: it runs on the machine that
  owns the file. Stripe checkout and webhooks, Google sign-in, the user database, tier
  logic, per-user file and message quotas and the upgrade walls are all gone, along with
  the `/auth/verify`, `/create-checkout` and `/stripe-webhook` endpoints. `server.py` lost
  about 400 lines.
- Chat now has one rule: the key is the caller's own, from `X-OpenAI-Key` /
  `X-Anthropic-Key` or from the environment the engine was started with. Without one the
  server returns a plain `api_key_required` instead of a sales wall.
- `/config` reports `local_only`, the available providers and the file cap. It no longer
  reports auth or payment state.

### Added

- **Assembly structure.** STEP files are now read with OpenCASCADE's XDE reader, which
  returns the same geometry plus the product tree. Every face is attributed to the named
  component that owns it, giving a bill of materials with quantities, per-part volume and
  bounding box. On a 4,322-face machine assembly that is 183 instances across 45 part
  types, all faces attributed, in about 4 ms. No new dependency and no change in install
  size — the XDE reader is already inside `cadquery-ocp`.
- `result.assembly`, `result.component_of_face()`, `result.component_of_feature()` and
  `result.mass_properties(density, name_filter)`, which computes per-part and total mass
  in g, kg, oz and lb. The arithmetic deliberately lives in the library rather than in a
  language model's head.
- Two tools for LLM callers: `get_component` (one part's quantity, volume, faces and
  features) and `compute_mass`. `get_face` and `get_feature` now also name the component
  they belong to, so "which part is this hole in" is answerable.
- Volumes are reported for the modelled solid, and the summary says so: fastener threads
  are usually not modelled, which makes a fastener mass slightly high.

### Fixed

- Names stamped by a translator (`Open CASCADE STEP translator 7.9 1` and similar) are no
  longer surfaced as component names; a file whose only "component" is such a placeholder
  reports no assembly at all rather than inventing one.
- Ingest falls back to the plain STEP reader whenever the structure-aware read fails, so
  no file that loaded before can stop loading.

## 0.3.1

### Fixed

- **Four of the six geometry tools were broken.** `get_feature`, `get_face`, `get_edge` and
  `get_neighbors` read `edge.length` and `face.convexity`, neither of which exists, so every
  call returned an error string. The dispatcher caught the exception and handed the model that
  string, so the failure was silent: answers fell back to the summary and looked plausible.
  Edge length now comes from the curve geometry (`length` for lines, `arc_length` for circles,
  so hole rims report a real value), and faces report the convexity of their boundary edges,
  which is where convexity actually lives. `get_neighbors` reports the convexity of the edge
  joining two faces rather than asking a face for its own.
- `originating_system` was empty whenever a CAD tool wrapped the `FILE_NAME` entity across
  lines, which is most real files.

- **`pip install cadvert` was broken on new installs.** `cadquery-ocp` was unpinned, so a
  fresh install resolved to 8.x, where OpenCASCADE 8 relocated the classes `topology.py`
  imports; `analyze()` died with `ImportError: cannot import name
  'TopTools_IndexedMapOfShape'`. The dependency is now pinned to the 7.x line.

### Added

- **Assembly component names.** STEP `PRODUCT` names are retained and reported through
  `metadata.components`, `to_dict()` and the LLM summary. For an assembly these are the
  strongest clue to what the thing *is*: catalog parts arrive as real order codes
  (`Belt S5M-300`, `DIN 625 T1 - 6205`, `ISO 4762 - M8 x 20`) that describe function in a
  way raw geometry cannot. Catalog parts are listed ahead of internal drawing numbers, and
  the summary caps the list to protect the prompt budget on large assemblies.
- `metadata.project` — the design name from the file path, decoded from ISO 10303-21
  character escapes, so non-ASCII names (Vietnamese, Japanese, German) read correctly.
- **Claude as a chat provider** alongside OpenAI, selected with an `X-Provider` header or
  inferred from a `claude-*` model name. Both providers drive the same six geometry tools
  and emit the same stream events, so existing clients need no change.
- `POST /tool/{session}` runs one geometry tool directly, for clients that drive their own
  model, and `GET /tools` returns the definitions.
- `/convert` now returns `tier0`, the compact summary, for use as system context.
- The `llm` extra installs `anthropic` alongside `openai`.

## 0.3.0

- `to_graph()` became a lossless topology translation.
- One-call `analyze()` API with multi-representation output.
- Point-cloud sampling and DXF ingest.
