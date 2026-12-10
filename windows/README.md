# CADVERT for Windows

A small native window (Tauri, WebView2) around the engine's own page, with the Python engine
bundled. Why it's built this way: [docs/windows-plan.md](../docs/windows-plan.md).

| | |
|---|---|
| `app/` | The window: starts and stops the engine, keeps API keys, saves files, takes files from Explorer |
| `app/splash/` | What shows while the engine starts, and if it stops |
| `app/installer.nsh` | Additions to the installer: the "Open with" entries, and a clean engine on every update |
| `../src/cadvert/static/app/` | The page itself, which the engine serves at `/app/` |
| `../src/cadvert/desktop.py` | The engine as the app runs it |
| `scripts/build-engine.py` | Puts together `build/engine`, the Python the app ships |
| `engine-requirements.txt` | Its exact dependencies. `build-engine.py --lock` renews them |
| `tests/` | A stand-in for the AI, a test of the engine alone, and a test of the installed app |

## Build the installer

`.github/workflows/windows-app.yml` does it on every push that touches the app, and tests the
result; the installer is attached to the run. On a Windows PC with Rust, Node and uv:

```
uv run windows/scripts/build-engine.py
cd windows/app
npx @tauri-apps/cli@2.13.0 build
```

The installer is `windows/app/target/release/bundle/nsis/CADVERT_<version>_x64-setup.exe`. The
version is in `app/Cargo.toml`. Nothing is signed yet, so Windows warns about it when opened.

## Work on it

The page needs only the engine, so most changes can be tried in any browser, on any system:

```
python windows/tests/stub_model.py 8900 &
OPENAI_BASE_URL=http://127.0.0.1:8900/v1 python -m cadvert.desktop
```

Open the address it prints, followed by `/app/`, and give it the API key `sk-stub`: the stand-in
builds the same plate and gasket every time, for free. Leave `OPENAI_BASE_URL` out to use a real
key.

The window also runs on a Mac or Linux, with any Python that has `cadvert[full]` installed. Keys
are only kept until it quits there.

```
cd windows/app
CADVERT_PYTHON=/path/to/venv/bin/python cargo run -- ../../samples/test_block_with_holes.step
cargo test
```

The page reaches the window only through `static/app/js/shell.js`. A new command has to be named
in three places: `src/main.rs`, `build.rs` and `capabilities/main.json`.
