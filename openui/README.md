# OpenUI cards in answers (experimental)

A prototype of [OpenUI](https://github.com/thesysdev/openui) in the web app (the browser page
at `/app/`, and the Windows app, which shows the same page). With **Settings → Answers → Cards
and buttons** on, the model can end a reply with an ```` ```openui-lang ```` block, which the page
draws as cards and buttons:

| Component | What the page draws |
| --- | --- |
| `Verdict` | A yes / no / it-depends banner with an icon, a headline and one line of why |
| `Stats` / `Stat` | Two to four headline figures as large tiles (size, volume, mass) |
| `Specs` / `Spec` | A card of values with units and notes. A **Show** button lights up the feature or face IDs the value belongs to in the 3D view |
| `Steps` / `Step` | A numbered process (setups, operations, assembly), with **Show** on steps that work on something |
| `Options` / `Option` | Two or three alternatives side by side with pros and cons, one marked Recommended |
| `Changes` / `Change` | What a design change altered: before (struck through) → after |
| `Warning` | A red card for a real problem, with **Show** when it concerns something on the part |
| `Assumptions` | What the model chose that you didn't say. **Change** puts "Instead of …" in the message box |
| `FollowUps` | Two or three next questions as buttons that send them |

The setting is off by default, and the Mac app never asks for it, so other answers are
unchanged. Text outside the block is still Markdown and charts still use ```` ```chart ````.

## How it fits together

- `library.mjs` defines the components (with zod, as OpenUI expects) and the rules for when
  to use them.
- `build.mjs` turns that into:
  - `src/cadvert/openui_prompt.txt`: the rules the engine adds to the system prompt when the
    page sends `"ui": "openui"` (see `_formatting` in `server.py`);
  - `src/cadvert/static/app/js/openui-library.js`: the schema the page parses replies with;
  - `src/cadvert/static/app/js/vendor/openui-lang.js`: OpenUI's streaming parser (MIT),
    bundled. It is the only piece of OpenUI that runs in the page.
- `static/app/js/openui.js` draws each component with the page's own elements. Nothing a model
  writes becomes markup.

## Rebuilding

After changing `library.mjs`, or to move to a newer `@openuidev/lang-core`:

```bash
cd openui && npm install && npm run build
```

`.npmrc` turns off install scripts: lang-core's postinstall sends install telemetry. The
bundle is built from the streaming parser only, because `createParser()` carries lang-core's
runtime telemetry with it. The build refuses to write a bundle that can reach the network,
and checks that every example in the rules parses cleanly.

## Comparing answers

`compare.py` asks the engine the web app's suggested questions and one design request, with
and without the cards, and writes both answers to `openui/comparison.md`. Start the engine,
then run it with your key (12 answers at your provider's prices):

```bash
ANTHROPIC_API_KEY=... .venv/bin/python openui/compare.py
```
