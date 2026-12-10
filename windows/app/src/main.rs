//! CADVERT for Windows: a window around the engine's own page (src/cadvert/static/app).
//!
//! It starts the bundled Python engine, shows its page, and does for the page what a web page
//! can't: keep API keys, save files where the user says, and take files opened from Explorer.
//! `js/shell.js` is the other side of every command here.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod engine;
mod keys;

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use engine::Engine;
use tauri::ipc::{InvokeBody, Request, Response};
use tauri::webview::NewWindowResponse;
use tauri::{AppHandle, Manager, RunEvent, State, WebviewUrl, WebviewWindow, WebviewWindowBuilder};
use tauri_plugin_dialog::DialogExt;

const FILE_TYPES: [&str; 8] = ["step", "stp", "iges", "igs", "brep", "stl", "obj", "dxf"];

/// The CAD file Explorer opened the app with, until the page takes it. The page can read no
/// other file by itself.
#[derive(Default)]
struct Opened(Mutex<Option<PathBuf>>);

fn main() {
    let app = tauri::Builder::default()
        // First, so that a second launch hands its file over before anything else happens.
        .plugin(tauri_plugin_single_instance::init(|app, args, folder| {
            if let Some(window) = app.get_webview_window("main") {
                let _ = window.unminimize();
                let _ = window.set_focus();
                if let Some(file) = cad_file(&args, Path::new(&folder)) {
                    *app.state::<Opened>().0.lock().unwrap() = Some(file);
                    let _ = window.eval("window.dispatchEvent(new Event('cadvert-file-opened'))");
                }
            }
        }))
        .plugin(tauri_plugin_dialog::init())
        .manage(Engine::default())
        .manage(Opened::default())
        .invoke_handler(tauri::generate_handler![
            load_key,
            save_key,
            save_file,
            opened_file_name,
            opened_file,
            engine_log,
            restart_engine
        ])
        .setup(|app| {
            let args: Vec<String> = std::env::args_os().map(|a| a.to_string_lossy().into_owned()).collect();
            *app.state::<Opened>().0.lock().unwrap() = cad_file(&args, &std::env::current_dir().unwrap_or_default());

            let handle = app.handle().clone();
            WebviewWindowBuilder::new(app, "main", WebviewUrl::default())
                .title("CADVERT")
                .inner_size(1280.0, 820.0)
                .min_inner_size(760.0, 560.0)
                .disable_drag_drop_handler() // the page takes dropped files itself
                .zoom_hotkeys_enabled(true)
                // The page can call the commands below, so no other page may ever load here.
                .on_navigation(move |url| engine::is_start_page(url) || handle.state::<Engine>().serves(url))
                .on_new_window(|url, _| {
                    if matches!(url.scheme(), "https" | "http") {
                        let _ = tauri_plugin_opener::open_url(url.as_str(), None::<&str>);
                    }
                    NewWindowResponse::Deny
                })
                .build()?;
            engine::start(app.handle());
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("the window couldn’t be created");

    app.run(|app, event| {
        if let RunEvent::Exit = event {
            app.state::<Engine>().stop();
        }
    });
}

/// The first CAD file on a command line. The first argument is the program itself.
fn cad_file(args: &[String], folder: &Path) -> Option<PathBuf> {
    args.iter().skip(1).map(|arg| folder.join(arg)).find(|path| {
        let extension = path.extension().unwrap_or_default().to_string_lossy().to_lowercase();
        FILE_TYPES.contains(&extension.as_str()) && path.is_file()
    })
}

#[tauri::command(async)]
fn load_key(provider: String) -> Result<Option<String>, String> {
    keys::load(&provider)
}

/// An empty key forgets the saved one.
#[tauri::command(async)]
fn save_key(provider: String, key: String) -> Result<(), String> {
    keys::save(&provider, &key)
}

/// Ask where to save the request's body, and save it. The suggested name is in the `x-name`
/// header, percent-encoded. False if the user cancels.
#[tauri::command]
async fn save_file(window: WebviewWindow, request: Request<'_>) -> Result<bool, String> {
    let InvokeBody::Raw(data) = request.body() else {
        return Err("there was nothing to save".into());
    };
    let name = request.headers().get("x-name").map(|name| name.as_bytes()).unwrap_or(b"part");
    let name = file_name(&percent_encoding::percent_decode(name).decode_utf8_lossy());

    let mut dialog = window.dialog().file().set_parent(&window).set_file_name(&name);
    if let Some(extension) = Path::new(&name).extension().and_then(|e| e.to_str()) {
        dialog = dialog.add_filter(format!("{} file", extension.to_uppercase()), &[extension]);
    }
    let Some(path) = dialog.blocking_save_file() else {
        return Ok(false);
    };
    let path = path.into_path().map_err(|e| e.to_string())?;
    std::fs::write(&path, data).map_err(|e| e.to_string())?;
    Ok(true)
}

/// Windows' dialog doesn't open at all if the suggested name has a character files can't have.
fn file_name(suggested: &str) -> String {
    suggested.chars().map(|c| if c.is_control() || r#"\/:*?"<>|"#.contains(c) { '-' } else { c }).collect()
}

#[tauri::command]
fn opened_file_name(opened: State<Opened>) -> Option<String> {
    let opened = opened.0.lock().unwrap();
    Some(opened.as_ref()?.file_name()?.to_string_lossy().into_owned())
}

/// Hands the file over once, so reloading the page doesn't open it again.
#[tauri::command(async)]
fn opened_file(opened: State<Opened>) -> Result<Response, String> {
    let path = opened.0.lock().unwrap().take().ok_or("no file is waiting")?;
    std::fs::read(path).map(Response::new).map_err(|e| e.to_string())
}

#[tauri::command]
fn engine_log(engine: State<Engine>) -> String {
    engine.log()
}

#[tauri::command(async)]
fn restart_engine(app: AppHandle) {
    engine::start(&app);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opens_only_cad_files_that_exist() {
        let folder = std::env::temp_dir().join("cadvert-args");
        std::fs::create_dir_all(&folder).unwrap();
        for name in ["Pièce 1.STEP", "notes.txt"] {
            std::fs::write(folder.join(name), "x").unwrap();
        }
        let args = |list: &[&str]| list.iter().map(|a| a.to_string()).collect::<Vec<_>>();
        assert_eq!(cad_file(&args(&["app", "Pièce 1.STEP"]), &folder), Some(folder.join("Pièce 1.STEP")));
        assert_eq!(cad_file(&args(&["app", "notes.txt", "missing.step"]), &folder), None);
        assert_eq!(cad_file(&args(&["app"]), &folder), None);
        let full = folder.join("Pièce 1.STEP").to_string_lossy().into_owned();
        assert_eq!(cad_file(&args(&["app", "--flag", &full]), Path::new("/")), Some(PathBuf::from(&full)));
    }

    #[test]
    fn suggests_names_windows_accepts() {
        assert_eq!(file_name("M5 1/4\" plate: v2.step"), "M5 1-4- plate- v2.step");
        assert_eq!(file_name("Pièce ∅5.stl"), "Pièce ∅5.stl");
    }
}
