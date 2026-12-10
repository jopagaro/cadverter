//! The Python engine beside the app: start it, show its page, notice if it stops.
//! src/cadvert/desktop.py is what runs.

use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{Mutex, MutexGuard};
use std::thread;
use std::time::Duration;

use tauri::{AppHandle, Manager, Url};

const READY: &str = "CADVERT_ENGINE_READY ";
/// The first start after installing is slow: Windows scans a few hundred libraries.
const PATIENCE: Duration = Duration::from_secs(300);
const LOG_LINES: usize = 1000;

#[derive(Default)]
pub struct Engine(Mutex<Running>);

#[derive(Default)]
struct Running {
    /// Counts starts, so a watcher can tell whether the engine it watches is still the one.
    start: u32,
    child: Option<Child>,
    url: Option<Url>,
    log: VecDeque<String>,
    quitting: bool,
}

impl Engine {
    fn lock(&self) -> MutexGuard<'_, Running> {
        self.0.lock().unwrap()
    }

    /// Whether this address is the running engine's.
    pub fn serves(&self, url: &Url) -> bool {
        self.lock().url.as_ref().is_some_and(|engine| engine.origin() == url.origin())
    }

    pub fn log(&self) -> String {
        self.lock().log.iter().fold(String::new(), |all, line| all + line + "\n")
    }

    fn note(&self, line: String) {
        let mut running = self.lock();
        if running.log.len() == LOG_LINES {
            running.log.pop_front();
        }
        running.log.push_back(line);
    }

    pub fn stop(&self) {
        let mut running = self.lock();
        running.quitting = true;
        if let Some(mut child) = running.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

/// The page inside the app (windows/app/splash), shown until the engine's is ready.
pub fn is_start_page(url: &Url) -> bool {
    url.scheme() == "tauri" || url.host_str() == Some("tauri.localhost")
}

pub fn start(app: &AppHandle) {
    let engine = app.state::<Engine>();
    let mut running = engine.lock();
    if running.child.is_some() || running.quitting {
        return;
    }
    let spawned = command(app).and_then(|mut command| command.spawn().map_err(|e| e.to_string()));
    let mut child = match spawned {
        Ok(child) => child,
        Err(error) => {
            drop(running);
            engine.note(error);
            return show_problem(app, "The CAD engine couldn’t be started. Installing CADVERT again may fix it.");
        }
    };
    let (stdout, stderr) = (child.stdout.take().unwrap(), child.stderr.take().unwrap());
    running.start += 1;
    running.child = Some(child);
    let start = running.start;
    drop(running);

    let handle = app.clone();
    thread::spawn(move || {
        for line in lines(stderr) {
            handle.state::<Engine>().note(line);
        }
    });
    let handle = app.clone();
    thread::spawn(move || watch(&handle, stdout));
    let handle = app.clone();
    thread::spawn(move || {
        thread::sleep(PATIENCE);
        let engine = handle.state::<Engine>();
        let mut running = engine.lock();
        if running.start == start && running.url.is_none() {
            if let Some(child) = &mut running.child {
                let _ = child.kill(); // and watch() reports it
            }
        }
    });
}

/// Read the engine's output until it ends: first the address to show, finally a stop.
fn watch(app: &AppHandle, stdout: impl Read) {
    let engine = app.state::<Engine>();
    for line in lines(stdout) {
        if let Some(url) = address(&line) {
            engine.lock().url = Some(url.clone());
            if let Some(window) = app.get_webview_window("main") {
                let _ = window.navigate(url.join("/app/").unwrap());
            }
        }
        engine.note(line);
    }

    let mut running = engine.lock();
    let was_ready = running.url.take().is_some();
    let Some(mut child) = running.child.take() else {
        return; // stop() took it: the app is quitting
    };
    drop(running);
    if let Ok(status) = child.wait() {
        engine.note(format!("The engine ended: {status}"));
    }
    show_problem(
        app,
        if was_ready {
            "The CAD engine stopped. Start it again and reopen your file. If the same file stops it every time, the engine can’t handle that file."
        } else {
            "The CAD engine couldn’t start."
        },
    );
}

fn address(line: &str) -> Option<Url> {
    let message: serde_json::Value = serde_json::from_str(line.strip_prefix(READY)?).ok()?;
    let url = Url::parse(message["url"].as_str()?).ok()?;
    (url.host_str() == Some("127.0.0.1")).then_some(url)
}

fn show_problem(app: &AppHandle, problem: &str) {
    let mut url = Url::parse(if cfg!(windows) { "http://tauri.localhost/" } else { "tauri://localhost/" }).unwrap();
    url.set_fragment(Some(problem));
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.navigate(url);
    }
}

/// Lines of output, whatever is in them: the CAD kernel prints file names in any encoding.
fn lines(output: impl Read) -> impl Iterator<Item = String> {
    BufReader::new(output)
        .split(b'\n')
        .map_while(Result::ok)
        .map(|line| String::from_utf8_lossy(&line).trim_end().to_owned())
}

fn command(app: &AppHandle) -> Result<Command, String> {
    let python = python(app)?;
    let data = app.path().app_local_data_dir().map_err(|e| e.to_string())?.join("engine");
    let mut command = Command::new(&python);
    command
        // Isolated (-I): nothing from the user's own Python, nor from the folder the app was
        // opened in, gets in. -B: write nothing into the program folder.
        .args(["-I", "-B", "-u", "-X", "utf8", "-m", "cadvert.desktop", "--parent-pid"])
        .arg(std::process::id().to_string())
        .arg("--data-dir")
        .arg(data)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(folder) = python.parent() {
        command.current_dir(folder);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    Ok(command)
}

fn python(app: &AppHandle) -> Result<PathBuf, String> {
    // While developing, any Python that has cadvert installed.
    #[cfg(debug_assertions)]
    if let Some(python) = std::env::var_os("CADVERT_PYTHON") {
        return Ok(python.into());
    }
    let python = app.path().resource_dir().map_err(|e| e.to_string())?.join("engine").join("python.exe");
    // Python can't find its library from a \\?\ path.
    let python = dunce::simplified(&python).to_owned();
    if python.is_file() {
        Ok(python)
    } else {
        Err(format!("{} is missing", python.display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_address_from_the_ready_line_only() {
        let ready = r#"CADVERT_ENGINE_READY {"url": "http://127.0.0.1:47823", "version": "0.3.2"}"#;
        assert_eq!(address(ready).unwrap().as_str(), "http://127.0.0.1:47823/");
        assert!(address("INFO: started").is_none());
        assert!(address(r#"CADVERT_ENGINE_READY {"url": "http://example.com"}"#).is_none());
    }

    #[test]
    fn only_the_engine_and_the_start_page_may_load() {
        let engine = Engine::default();
        let url = |s: &str| Url::parse(s).unwrap();
        assert!(!engine.serves(&url("http://127.0.0.1:47823/app/")));
        engine.lock().url = Some(url("http://127.0.0.1:47823"));
        assert!(engine.serves(&url("http://127.0.0.1:47823/app/")));
        assert!(!engine.serves(&url("http://127.0.0.1:8000/app/")));
        assert!(!engine.serves(&url("https://example.com/")));
        assert!(is_start_page(&url("http://tauri.localhost/#x")) && is_start_page(&url("tauri://localhost/")));
        assert!(!is_start_page(&url("http://tauri.localhost.example.com/")));
    }

    #[test]
    fn log_survives_odd_bytes_and_stays_short() {
        let engine = Engine::default();
        for line in lines(&b"one\r\ntw\xffo\nthree"[..]) {
            engine.note(line);
        }
        assert_eq!(engine.log(), "one\ntw\u{fffd}o\nthree\n");
        for i in 0..2 * LOG_LINES {
            engine.note(i.to_string());
        }
        assert_eq!(engine.lock().log.len(), LOG_LINES);
    }
}
