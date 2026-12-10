# CADVERT for Windows

**Choice: the web client in a small native window (Tauri + WebView2), with the same Python
engine bundled beside it.** Not a second native app. Sell it through the Microsoft Store as an
MSIX package.

## Does the engine run on Windows?

Yes. Every dependency has a 64-bit Windows build, including the one that decides it:
`cadquery-ocp` 7.9.3.1.1, the newest inside our `<8` pin, has wheels for Python 3.10 to 3.14, and
so do `vtk` and `ezdxf`. There is no OpenCascade build for Windows on ARM; those PCs run the
64-bit Intel build through Windows' own emulation.

What needed fixing, all of it in `src/cadvert` and tested in `tests/test_windows.py`:

| Problem | Effect on Windows |
|---|---|
| The command line printed `→` and `∅` in the system code page | `cadvert part.step > out.txt` crashed |
| File types were read from the registry, where other programs may call `.js` plain text | The page's scripts wouldn't run |
| A part named "Aux" or "Con" became a file of that name | Windows reserves those names; the part couldn't be saved |
| The rendered views need OpenGL 3.2 | Missing on remote desktops and basic graphics drivers; the app draws the part itself, so it turns them off |
| The test suite needed `pytest-asyncio` but never installed it | Six streaming tests failed on any fresh install, on every system |

`.github/workflows/test.yml` now installs the package and runs the tests on Windows (Python 3.12
and 3.13) and Linux for every push.

## Which client?

| | Web client in a Tauri window | Native Windows app (WinUI 3, C#) |
|---|---|---|
| What has to be written | The flows the web page lacked: 3D view, part design, 2D drawings, exports. About 1,700 lines of web code and 500 of Rust | All of the Mac app again: 8,200 lines of Swift, including a SceneKit viewer with no Windows counterpart |
| Feature parity afterwards | Each new flow is written twice: Swift and web | Three times: Swift, C#, web |
| Look | The Mac app copied its colours and layout from the web page, so they already match | Would have to be matched again |
| Download | Engine about 95 MB compressed, shell a few MB | The same engine, plus 30 to 60 MB of Windows App SDK |
| Can be developed and tested on a Mac | Yes; the same shell runs on macOS | No |
| Who else benefits | Anyone who runs `cadvert-server` gets the new client at `/app/`; Linux is a build job away | Windows only |
| What it gives up | Menus and dialogs look like the web page, not like Windows. No on-device AI (Apple's has no equivalent every PC has) | — |

The engine is most of the download and all of the hard part, and it is the same in both. The
native app would cost several times as much work, forever, for a more Windows-like window.

Why Tauri rather than another shell:

* **Electron** ships its own browser, about 100 MB more, for nothing we need: WebView2 is part of
  Windows 11 and of every updated Windows 10, and the installer fetches it if it's missing.
* **pywebview** would reuse our Python, but leaves the launcher, installer, file associations and
  updater to us.
* **A C# window with WebView2** is just as small but can't be run on a Mac.

## How it fits together

```
CADVERT.exe (windows/app, Rust)
 ├─ starts  engine\python.exe -m cadvert.desktop      on 127.0.0.1, and stops it
 ├─ shows   http://127.0.0.1:47823/app/               src/cadvert/static/app
 └─ offers the page what a web page can't do alone:
      API keys in Windows Credential Manager, Save As dialogs,
      files opened from Explorer, the engine log
```

* **Engine** — a whole CPython with the dependencies beside it, as in the Mac app, not a
  PyInstaller bundle (those unpack themselves on start and set off virus scanners).
  `windows/scripts/build-engine.py` assembles it from pinned, hashed downloads, and drops what's
  never loaded: 162 of VTK's 209 libraries, matplotlib, Tk. 485 MB installed, against
  about 540 MB on the Mac, which still draws the parts' images with VTK.
* **Privacy** — the engine listens on this computer only, and refuses any request that doesn't
  come from its own page, so a web site open in a browser can't reach it. The window can't
  navigate anywhere else; links open in the browser.
* **Explorer** — the installer adds CADVERT to "Open with" for STEP, IGES, BREP, STL, OBJ and DXF files.
  It doesn't make itself the default: engineers usually have a CAD program set for these.
* **Updates** — through the Store. For a direct download, Tauri has an updater that needs only a
  signing key we make ourselves and a file on GitHub Releases; it isn't set up yet.

## How to sell it

| Route | Cost | Windows' "unknown publisher" warning | Payment and updates |
|---|---|---|---|
| **Microsoft Store, MSIX** (recommended) | Free: company registration has cost nothing since May 2026, and Microsoft signs the package. 15% of sales | None | The Store's |
| Microsoft Store, EXE | A code-signing certificate is required | None | Ours to build |
| Direct download, signed | Azure Artifact Signing, $9.99 a month | Until enough people have downloaded it | Ours to build |
| Direct download, unsigned | Free | Always, and most buyers stop there | Ours to build |

The MSIX route is the Mac App Store arrangement again: one price, and the store handles payment,
refunds and updates. It needs a Partner Center account for Convivium LLC, which takes company
documents (a D-U-N-S number makes it quicker) and has to be opened by the owner.

## What exists, and what comes next

Built, as of 10 December 2026. It has been used from start to finish on a Mac, and its Windows
code compiles, but nothing has run on Windows yet; the two build jobs do that as soon as the
branch is pushed.

1. Engine fixes, tests, and the Windows test job.
2. The web client, at `/app/`: open a file, 3D view with face picking and highlights, part
   design, 2D drawings, exports, chat with Claude or OpenAI, settings.
3. The Windows shell, the bundled engine, and `.github/workflows/windows-app.yml`, which builds the
   installer, installs it on a clean Windows machine, and drives the installed app through opening
   a CAD file and designing a part (with a stand-in for the AI, so it costs nothing).

Next, in order:

1. Get both jobs passing, then try the installer on a real PC with a real API key. No build
   machine has a graphics card or a person.
2. Package as MSIX and submit to the Store, once the account exists.
3. Close the gaps with the Mac app: the floor grid and dimension lines in the 3D view, charts in
   answers (they show as tables now), the cache control, the acknowledgements page (the licence
   texts ship inside the engine folder already).
4. Make `/app/` the engine's front page and retire the old one, so there is one web client.
