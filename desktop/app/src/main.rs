//! Ruskin's window. Every action runs this same exe with setup's arguments, so the window has no second way of doing things.
#![windows_subsystem = "windows"]
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use tauri::{AppHandle, Emitter, Manager};

/// Set on the processes the window starts. Windows itself starts us with `install --resumed` after a restart,
/// and that should open the window.
const CHILD: &str = "RUSKIN_CHILD";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let after_restart = std::env::var_os(CHILD).is_none() && args.iter().any(|a| a == "--resumed");
    if !args.is_empty() && !after_restart {
        std::process::exit(ruskin_setup::cli());
    }
    tauri::Builder::default()
        .plugin(tauri_plugin_single_instance::init(|app, _, _| {
            if let Some(w) = app.get_webview_window("main") {
                let _ = w.unminimize();
                let _ = w.set_focus();
            }
        }))
        .plugin(tauri_plugin_dialog::init())
        .invoke_handler(tauri::generate_handler![state, install, call, restart])
        .run(tauri::generate_context!())
        .expect("window");
}

fn me() -> Result<Command, String> {
    let mut c = Command::new(std::env::current_exe().map_err(|e| e.to_string())?);
    c.env(CHILD, "1").stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    Ok(c)
}

fn home() -> PathBuf {
    PathBuf::from(std::env::var_os("LOCALAPPDATA").unwrap_or_default()).join("Ruskin")
}

fn version() -> String {
    format!("{} ({})", env!("CARGO_PKG_VERSION"), ruskin_setup::PACKAGES)
}

/// `ready`: this version finished installing. `resumed`: setup was interrupted by the restart it asked for.
#[tauri::command(async)]
fn state() -> Value {
    let args: Vec<String> = std::env::args().collect();
    let resumed = args.iter().any(|a| a == "--resumed");
    let saved: Value = std::fs::read(home().join("app.json")).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(Value::Null);
    let from_args = args.iter().position(|a| a == "--dir").and_then(|i| args.get(i + 1)).cloned();
    let dir = from_args.or(saved["dir"].as_str().map(String::from)).unwrap_or_else(|| home().to_string_lossy().into_owned());
    let exists = ruskin_setup::installed();
    json!({"dir": dir, "resumed": resumed, "ready": exists && saved["version"] == version(), "update": exists && saved["version"].is_string()})
}

/// Runs setup and passes each of its lines to the page as a "setup" event.
#[tauri::command(async)]
fn install(app: AppHandle, dir: String) -> Result<(), String> {
    let mut c = me()?;
    c.args(["install", "--dir", &dir]);
    if std::env::args().any(|a| a == "--resumed") {
        c.arg("--resumed");
    }
    if std::env::var_os("RUSKIN_NO_GPU").is_some() {
        c.arg("--no-gpu"); // tests only
    }
    let mut p = c.stdout(Stdio::piped()).spawn().map_err(|e| e.to_string())?;
    let mut ended = false;
    for line in BufReader::new(p.stdout.take().unwrap()).lines().map_while(Result::ok) {
        let Ok(event) = serde_json::from_str::<Value>(&line) else { continue };
        ended = ["done", "error", "restart"].iter().any(|k| event.get(k).is_some());
        if event["done"] == true {
            let _ = std::fs::create_dir_all(home());
            std::fs::write(home().join("app.json"), json!({"dir": dir, "version": version()}).to_string()).map_err(|e| e.to_string())?;
        }
        let _ = app.emit("setup", event);
        if ended {
            break; // not end of output: something it started may still hold the pipe
        }
    }
    let _ = p.wait();
    if ended { Ok(()) } else { Err("Setup stopped unexpectedly.".into()) }
}

/// One of setup's commands that answer with a line of JSON.
#[tauri::command(async)]
fn call(args: Vec<String>, input: Option<String>) -> Result<Value, String> {
    if !matches!(args.first().map(String::as_str), Some("check" | "jobs" | "serve" | "data" | "memory")) {
        return Err("unknown command".into());
    }
    let mut c = me()?;
    c.args(&args);
    if args.get(1).is_some_and(|a| a == "start") {
        // Its runner outlives it, so it must not be given a pipe to hold open
        return if c.status().is_ok_and(|s| s.success()) { Ok(Value::Null) } else { Err("Could not start it. Try again.".into()) };
    }
    if input.is_some() {
        c.stdin(Stdio::piped());
    }
    let mut p = c.stdout(Stdio::piped()).spawn().map_err(|e| e.to_string())?;
    if let (Some(text), Some(mut stdin)) = (input, p.stdin.take()) {
        let _ = stdin.write_all(text.as_bytes());
    }
    let out = p.wait_with_output().map_err(|e| e.to_string())?;
    let text = String::from_utf8_lossy(&out.stdout);
    let v: Value = text.lines().rev().find_map(|l| serde_json::from_str(l).ok()).ok_or("No answer from Linux. Try again.")?;
    match v.get("error").filter(|_| !out.status.success()) {
        Some(e) => Err(v["message"].as_str().or(e.as_str()).unwrap_or("Something went wrong.").into()),
        None => Ok(v),
    }
}

#[tauri::command]
fn restart() {
    let _ = Command::new("shutdown").args(["/r", "/t", "0"]).spawn();
}
