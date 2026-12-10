fn main() {
    // Naming the commands makes each one need a permission in capabilities/main.json.
    let commands = tauri_build::AppManifest::new().commands(&[
        "load_key",
        "save_key",
        "save_file",
        "opened_file_name",
        "opened_file",
        "engine_log",
        "restart_engine",
    ]);
    tauri_build::try_build(tauri_build::Attributes::new().app_manifest(commands)).expect("tauri-build");
}
