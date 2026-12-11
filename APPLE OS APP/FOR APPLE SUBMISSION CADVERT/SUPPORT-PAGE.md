# Support page (draft)

Apple requires a support URL. It can be a single page; it just has to exist, be reachable,
and give people a way to reach you.

---

# CADVERT Support

## Getting started

Open a CAD file by dragging it onto the window or pressing ⌘O. CADVERT reads STEP (.step,
.stp), IGES (.iges, .igs), BREP, STL and OBJ files, and DXF drawings.

STEP, IGES and BREP get the full analysis — detected features, exact measurements and
spatial relationships. STL and OBJ are triangle meshes with no exact geometry to read, so
those report size and shape only. If you need full analysis, export STEP from your CAD tool.

## Asking questions about a part

Analysis itself needs no AI and no setup. To ask questions, choose a provider in Settings:

**Apple Intelligence** runs on your Mac, costs nothing and needs no key. It requires an
Apple silicon Mac running macOS 26 with Apple Intelligence turned on.

**OpenAI or Anthropic** need an API key from that provider, billed to you at their rates.
Your key is stored in your Mac's Keychain and sent only to them.

## Designing a part or a drawing

Click **New part or assembly** or **New drawing or plans** in the sidebar, and describe what
you need with the sizes that matter: "a 60 × 40 × 5 mm plate with four M4 holes, 5 mm from
the edges". Then ask for changes the same way. Designing needs an OpenAI or Anthropic key,
because the Apple Intelligence model can't do it. Save parts as STEP, STL or 3MF, and
drawings as DXF, SVG or PDF, with Export.

Check a design before you make it or rely on it, as you would anyone's. Building plans are a
starting point for a professional, not a permit set.

## Common questions

**Why does it say Apple Intelligence is unavailable?**
Three possible reasons, and the app tells you which. Intel Macs cannot run it at any macOS
version. On Apple silicon it may be switched off in System Settings → Apple Intelligence &
Siri, or the model may still be downloading. In every case you can add your own API key
instead, and file analysis works regardless.

**The app is large. Why?**
CADVERT contains a complete geometry kernel — the same class of engine professional CAD
systems use. That is what lets it work offline with no server and report exact values
rather than estimates.

**Does my CAD file leave my Mac?**
No. Analysis happens entirely on your machine. If you use OpenAI or Anthropic for
questions, a text summary of the geometry is sent to that provider so they can answer;
the file itself is never uploaded anywhere. When you design with them, the design and
pictures of it are sent too, so they can check their work.

**Can the AI change a file I opened?**
Not yet. It can measure it and answer questions about it. It can change what was designed in
CADVERT.

**How do I free up disk space?**
Settings → Storage shows how much cached analysis is stored and has a Clear button.
Everything cached rebuilds from your original file, so clearing loses nothing.

**A large assembly takes a while.**
Analysis time scales with the number of faces, not file size. A few thousand faces takes
under a minute. It runs on one core, so the machine stays responsive.

**Can I use it on Windows?**
Not yet. A Windows version is planned.

## Contact

admin@conviviumllc.com — please include the macOS version, whether your Mac is Apple silicon or
Intel, and the file type you were working with.
