"""Use the installed Windows app the way a person would, and take pictures.

    python windows/tests/app_test.py %LOCALAPPDATA%\\CADVERT\\CADVERT.exe windows/build/screenshots

Opens a CAD file from the command line as Explorer does, saves an API key, asks about the part,
designs one, changes it, exports it through the Save As dialog, designs an assembly, makes a
drawing and a set of plans, opens a file while the app is running, and checks that closing the app leaves nothing behind.

A stand-in plays the AI (stub_model.py), so it costs nothing. Needs playwright (no browser: it
drives the app's own WebView2) and pywinauto. Meant for a clean machine: it overwrites the
OpenAI key saved in the app.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from playwright.sync_api import Error, Page, expect, sync_playwright

sys.path.insert(0, str(Path(__file__).parent))
import stub_model  # noqa: E402

SAMPLE = Path(__file__).resolve().parents[2] / "samples" / "test_block_with_holes.step"
DEBUG_PORT = 9222     # run as administrator, the port has to be opened by policy: see windows-app.yml
KEY = "sk-stub-kept-between-starts"


def main(app: str, pictures: Path) -> None:
    pictures.mkdir(parents=True, exist_ok=True)
    expect.set_options(timeout=20_000)
    folder = Path(tempfile.mkdtemp(prefix="cadvert "))
    first, second = folder / "Pièce 1.step", folder / "Second part.STEP"
    shutil.copy(SAMPLE, first)
    shutil.copy(SAMPLE, second)

    with sync_playwright() as playwright:
        began = time.time()
        running, page = launch(playwright, app, str(first))
        try:
            expect(page.locator("#partCard")).to_contain_text("Pièce 1.step", timeout=120_000)
            ok(f"started and opened the file it was given, in {time.time() - began:.0f} s")
            use(page, pictures, export=lambda name: export(page, folder / name))

            # A second launch hands its file to the first and ends.
            subprocess.run([app, str(second)], timeout=60, check=True)
            expect(page.locator("#partCard")).to_contain_text("Second part.STEP", timeout=120_000)
            ok("opened a file from a second launch")
            assert engines(), "no engine is running"
        except BaseException:
            desktop(pictures / "failed-desktop.png")
            with contextlib.suppress(Error):
                picture(page, pictures, "failed")
                print(page.evaluate("window.__TAURI__?.core.invoke('engine_log')"), file=sys.stderr)
            raise
        finally:
            close(running)
        ok("closed, and the engine with it")

        running, page = launch(playwright, app)
        try:
            expect(page.locator("#modelPill")).to_contain_text("OpenAI", timeout=30_000)
            page.click("#settingsButton")
            expect(page.locator("#key")).to_have_value(KEY)
            expect(page.locator("input[name=theme][value=light]")).to_be_checked()
            page.fill("#key", "")
            page.click("#settingsSave")
            expect(page.locator("#modelPill")).to_have_text("Add an API key")
            ok("remembered the key and the settings, and forgot the key when told to")
        finally:
            close(running)
    print("All good.")


# A plate with a hole, in the oldest DXF still about.
DXF = "\n".join(["0", "SECTION", "2", "ENTITIES",
                 *(value for x1, y1, x2, y2 in ((0, 0, 100, 0), (100, 0, 100, 60), (100, 60, 0, 60), (0, 60, 0, 0))
                   for value in ("0", "LINE", "8", "OUTLINE", "10", str(x1), "20", str(y1), "11", str(x2), "21", str(y2))),
                 "0", "CIRCLE", "8", "HOLES", "10", "50", "20", "30", "40", "8",
                 "0", "ENDSEC", "0", "EOF", ""]).encode()


def use(page: Page, pictures: Path, export=None) -> None:
    """The main flows, starting from an open part."""
    expect(page.locator("#viewSize")).to_have_text("60 × 40 × 20 mm", timeout=30_000)
    picture(page, pictures, "1-opened")
    problem = page.locator("#viewMessage")
    print(f"      3D view: {problem.text_content() if problem.is_visible() else 'shown'}")

    page.click("#settingsButton")
    page.check("input[name=provider][value=openai]")
    page.fill("#key", KEY)
    page.check("input[name=theme][value=light]")
    picture(page, pictures, "2-settings")
    page.click("#settingsSave")
    expect(page.locator("#modelPill")).to_contain_text("OpenAI")
    ok("saved a key")

    ask(page, "Which hole is first?")
    expect(page.locator("#selectionTitle")).to_have_text("First hole")
    picture(page, pictures, "3-answer")
    ok("asked about the part")

    page.click("[data-design=part]")
    expect(page.locator("#chat")).to_contain_text("New part.")
    ask(page, "A plate with four holes")
    expect(page.locator("#viewSize")).to_have_text("80 × 50 × 6 mm")
    ask(page, "Make it thicker")
    expect(page.locator("#viewSize")).to_have_text("80 × 50 × 10 mm")
    picture(page, pictures, "4-designed")
    ok("designed a part and changed it")
    if export:
        export("Plate josé.stl")
        ok("exported it through the Save As dialog")

    page.click("[data-design=part]")
    ask(page, "An assembly: a box with a lid")
    expect(page.locator("#partsTitle")).to_have_text("4 parts, 3 different")
    expect(page.locator("#parts")).to_contain_text("Socket head screw M4x10")
    page.fill("#explode", "60")
    picture(page, pictures, "5-assembly")
    ok("designed an assembly")

    page.click("[data-design=drawing]")
    expect(page.locator("#chat")).to_contain_text("New drawing.")
    ask(page, "A gasket")
    expect(page.locator("#viewSize")).to_have_text("A4 landscape at 1:1")
    picture(page, pictures, "6-drawing")
    ok("made a 2D drawing")

    page.click("[data-design=drawing]")
    ask(page, "Plans for a cabin")
    expect(page.locator("#sheetList option")).to_have_count(3)
    expect(page.locator("#viewSize")).to_contain_text("A3")
    picture(page, pictures, "7-plans")
    page.click("#sheetNext")
    expect(page.locator("#sheetList")).to_have_value("1")
    picture(page, pictures, "8-elevation")
    ok("made a set of plans and turned its pages")

    page.set_input_files("#fileInput", {"name": "bracket.dxf", "mimeType": "image/vnd.dxf", "buffer": DXF})
    expect(page.locator("#chat")).to_contain_text("bracket.dxf is open: 5 entities, 3 layers.", timeout=30_000)
    expect(page.locator("#viewSize")).to_have_text("100 × 60 units")
    ask(page, "What are the hole diameters?")
    picture(page, pictures, "9-dxf")
    ok("opened a DXF and asked about it")


def ask(page: Page, text: str) -> None:
    answers = page.locator(".message.assistant")
    before = answers.count()
    page.fill("#input", text)
    page.press("#input", "Enter")
    expect(answers).to_have_count(before + 1)
    expect(page.locator("#send")).to_have_text("Send", timeout=60_000)
    expect(answers.last).to_contain_text("mounting plate")


def picture(page: Page, pictures: Path, name: str) -> None:
    page.wait_for_timeout(500)
    page.screenshot(path=pictures / f"{name}.png")


# ── Windows ──────────────────────────────────────────────────────────────────


def launch(playwright, app: str, *files: str) -> tuple[subprocess.Popen, Page]:
    url = stub_model.start()
    running = subprocess.Popen([app, *files], env={
        **os.environ, "OPENAI_BASE_URL": f"{url}/v1", "ANTHROPIC_BASE_URL": url,
        "WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS": f"--remote-debugging-port={DEBUG_PORT}"})
    deadline = time.time() + 300                # the first start is slow
    while time.time() < deadline:
        assert running.poll() is None, f"the app ended with code {running.returncode}"
        try:
            browser = playwright.chromium.connect_over_cdp(f"http://127.0.0.1:{DEBUG_PORT}")
            page = browser.contexts[0].pages[0]
            page.wait_for_url("**/app/", timeout=(deadline - time.time()) * 1000)
            page.set_default_timeout(15_000)
            return running, page
        except (Error, IndexError) as error:
            problem = error
            time.sleep(1)
    print(subprocess.run(["powershell", "-NoProfile", "-Command",
                          "Get-CimInstance Win32_Process -Filter \"Name='msedgewebview2.exe' OR Name='python.exe'\""
                          " | ForEach-Object CommandLine"],
                         capture_output=True, text=True, check=False).stdout, file=sys.stderr)
    running.kill()
    raise TimeoutError(f"the app's page never appeared: {problem}")


def close(running: subprocess.Popen) -> None:
    """Close the window as the user does, and expect the engine to go too."""
    subprocess.run(["taskkill", "/PID", str(running.pid)], check=True, capture_output=True)
    try:
        running.wait(30)
    finally:
        running.kill()
    deadline = time.time() + 15
    while engines():
        assert time.time() < deadline, "the engine is still running"
        time.sleep(0.5)


def engines() -> str:
    """The process numbers of the app's own Python, if any."""
    return subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         r"(Get-Process python -ErrorAction SilentlyContinue | Where-Object Path -like '*\CADVERT\engine\*').Id"],
        capture_output=True, text=True, check=False).stdout.strip()


def export(page: Page, path: Path) -> None:
    from pywinauto import Desktop
    page.click("#exportButton")
    page.get_by_role("menuitem", name="STL").click()
    dialog = Desktop(backend="win32").window(title="Save As", class_name="#32770")
    dialog.wait("ready", timeout=30)
    name = dialog.child_window(class_name="Edit", found_index=0)
    # Windows hides the ending unless it is told to show them all, and adds it to what is typed.
    assert name.window_text() in ("Mounting plate", "Mounting plate.stl"), name.window_text()
    name.set_edit_text(str(path.with_suffix("")))
    # A press can come to nothing while the dialog is still finding its feet, so press until it has gone.
    for _ in range(10):
        with contextlib.suppress(Exception):             # it may close as it is being looked at
            dialog.child_window(title="&Save", class_name="Button").click()
            dialog.wait_not("visible", timeout=3)
        if not dialog.exists():
            break
    expect(page.locator("#toast")).to_have_text("Saved", timeout=30_000)
    assert path.stat().st_size > 10_000, path


def desktop(path: Path) -> None:
    """The whole screen, with any dialog that the page itself knows nothing of."""
    with contextlib.suppress(Exception):
        from PIL import ImageGrab
        ImageGrab.grab(all_screens=True).save(path)


def ok(what: str) -> None:
    print(f"  ok  {what}", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1], Path(sys.argv[2] if len(sys.argv) > 2 else "screenshots"))
