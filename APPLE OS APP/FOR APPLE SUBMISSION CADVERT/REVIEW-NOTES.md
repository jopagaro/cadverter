# App Review notes

Paste the section marked **FOR THE REVIEW NOTES FIELD** into App Store Connect →
App Review Information → Notes. The rest is background for you.

---

## FOR THE REVIEW NOTES FIELD

CADVERT analyses CAD files (STEP, IGES, BREP, STL, OBJ) and reports exact engineering geometry — dimensions, holes, fillets, wall thicknesses — read directly from the file's analytical definitions rather than measured from a rendering.

New in 1.0.1: with the user's own OpenAI or Anthropic key, the app can also design a part, an assembly or a 2D drawing from a description, and it opens DXF drawings. The AI's answer is data, not code: a list of shapes and sizes (JSON) from a fixed vocabulary, such as "box", "hole" or "fillet". The geometry engine inside the app checks each entry and builds the solid. Nothing the AI sends is executed, and no code is downloaded.

No account, no sign-in, no subscription. The app is a one-time purchase and has no server of ours behind it. Nothing is uploaded to us and we operate no backend.

About the bundled interpreter — please read before testing.
The app contains a Python interpreter and the OpenCASCADE geometry kernel at CADVERT.app/Contents/Resources/engine-<architecture>/. This is the geometry engine, not downloaded or executed code from the internet. It is shipped inside the bundle, code-signed with the app's identity, sandboxed (com.apple.security.inherit), and no code is downloaded or updated at runtime. This accounts for the app's size.

Why the app has com.apple.security.network.server. On launch, CADVERT starts its bundled engine (engine-<architecture>/bin/python3.12) as a child process. The engine opens a listening socket on 127.0.0.1 only, on a random free port, and the app's interface sends every analysis request to it over HTTP. It never listens on an external interface and cannot be reached from another machine. The socket is created by the bundled engine, not the main executable, which is why automated analysis does not find it there. Without this entitlement the sandbox blocks the engine and no file can be analysed.

How to test it in under two minutes.
1. Launch the app. The main window opens immediately; the status pill at the top right reads "Local engine · ready" a few seconds later. On first launch a welcome sheet offers optional AI setup — click "Not now — just analyse files".
2. Drag the enclosed test_block_with_holes.step onto the drop zone (or use ⌘O).
3. Analysis takes a few seconds. An interactive 3D view of the part appears above the chat (drag to rotate, click a face to identify it), and the sidebar shows exact values: 8 faces, 18 edges, 2 through holes, 1 pattern.
4. Export (top left of the 3D view, or File > Export Part) saves the part as STL, 3MF, OBJ or GLB, or a feature table as CSV, through the standard save panel.

Steps 1–4 need no AI, no API key and no network connection. To try designing (optional, needs your own OpenAI or Anthropic key in Settings): click "New part or assembly" in the sidebar and type "a 60 x 40 x 5 mm plate with four M4 holes".

About the optional AI. Asking questions is optional. Apple Intelligence (default where supported) runs on device and sends nothing anywhere. OpenAI or Anthropic are used only if the user enters their own API key, which is stored in the macOS Keychain; questions and text about the part's geometry go only to that provider. For a design the AI makes, pictures of that design go too, so it can check its work. Files the user opens are never uploaded. We have no API keys in the app and receive no data. There is no telemetry and no analytics.

Contact: admin@conviviumllc.com — happy to walk through the engine architecture if useful.

---

## Background for you (not for Apple)

**Why a reviewer might flag this app**

1. *Unexpected executable content.* Guideline 2.5.2 covers downloading and executing code.
   We do neither — the interpreter ships inside the bundle and nothing is fetched. The notes
   above say so explicitly, which is the point of including them. The design features are the
   new place this could come up: what the AI returns is a JSON recipe that `cadvert.build`
   checks against a fixed vocabulary. There is no `exec` or `eval` of it anywhere.
2. *Size.* A universal build is around 1.1 GB because OpenCASCADE and VTK are large and the
   App Store cannot thin a Resources folder. Nothing to fix; just expect it.
3. *"Where's the sign-in?"* There isn't one, which is unusual enough to confuse a reviewer
   looking for an account wall. The notes state it plainly.

**Entitlements and why each is needed** (`CADVERT/Resources/CADVERT-macOS.entitlements`)

| Entitlement | Why |
|---|---|
| `app-sandbox` | Required for the App Store. |
| `network.client` | The app talks to its own engine on loopback, and to OpenAI/Anthropic when the user supplies a key. |
| `network.server` | The engine binds a loopback port. |
| `files.user-selected.read-write` | Opening the CAD file the user chose. |
| `cs.disable-library-validation` | The interpreter loads several hundred third-party compiled extensions (OpenCASCADE, VTK, numpy). They are re-signed with the app's identity at build time, but library validation still rejects them without this. |
| `cs.allow-unsigned-executable-memory` | Python's foreign-function library (libffi, used by ctypes) can allocate executable memory for callbacks. Kept as a precaution: tested without it, everything works on Apple silicon, but it could not be tested on an Intel Mac. |

The two `cs.*` entries are the most likely to draw a question. Answer with the reasons
above as written — in particular, don't claim the second is strictly *required*; it was
shown not to be on Apple silicon.

**The bundled interpreter's own entitlements** (`scripts/engine.entitlements`) are
`app-sandbox` + `inherit`, plus the same two `cs.*` keys. App Store validation requires
`app-sandbox` on every executable in the bundle, and `inherit` makes the interpreter run
inside the app's sandbox rather than a new one. Debug builds sign it with
`scripts/engine-debug.entitlements` instead, because an `inherit` helper crashes at launch
when its parent isn't sandboxed. `scripts/sign-engine.sh` picks the right file and stops
the build if the Release interpreter ends up without `app-sandbox`.

**What to have ready**
- A sample STEP file attached to the submission (`samples/test_block_with_holes.step` in
  the repo — small, neutral, not a customer's design).
- The exact steps above, which a reviewer can follow without engineering knowledge.
