//! Ruskin's Windows setup. Prints one JSON object per line; the desktop window will draw these.
//!
//! Every step looks at the real state of the PC instead of a saved one, so running setup again
//! after a crash, a restart or a lost connection simply continues.
#[cfg_attr(not(windows), allow(dead_code))]
mod check;
#[cfg_attr(not(windows), allow(dead_code))]
mod wsl;
#[cfg(windows)]
mod engine;
#[cfg(windows)]
mod win;

#[cfg(not(windows))]
fn main() {
    eprintln!("ruskin-setup runs on Windows");
    std::process::exit(1);
}

#[cfg(windows)]
fn main() {
    std::process::exit(app::main());
}

#[cfg(windows)]
mod app {
    use crate::{check, engine::Engine, win, wsl};
    use serde_json::json;
    use std::fs;
    use std::io::Write;
    use std::path::{Path, PathBuf};

    const ROOTFS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rootfs.tar.gz"));
    const RUSKIN: &str = "0.2.0";
    const RUSKINFER: &str = "0.2.0";
    const RESTART: i32 = 3010; // Windows' own "success, restart needed"

    struct Opts {
        dir: PathBuf,
        need_gpu: bool,
        resumed: bool,
        packages: bool,
    }

    fn step(id: &str) {
        println!("{}", json!({"step": id}));
    }

    fn fail(code: &str, message: impl Into<String>) -> i32 {
        println!("{}", json!({"error": code, "message": message.into()}));
        1
    }

    pub fn main() -> i32 {
        let args: Vec<String> = std::env::args().skip(1).collect();
        let value = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1));
        let has = |k: &str| args.iter().any(|a| a == k);
        let o = Opts {
            dir: value("--dir").map(PathBuf::from).unwrap_or_else(|| {
                PathBuf::from(std::env::var_os("LOCALAPPDATA").expect("LOCALAPPDATA")).join("Ruskin")
            }),
            need_gpu: !has("--no-gpu"),
            resumed: has("--resumed"),
            packages: !has("--no-packages"),
        };
        match args.first().map(String::as_str) {
            Some("check") => {
                let pc = win::probe(&o.dir);
                let b: Vec<_> = check::blockers(&pc, o.need_gpu).into_iter().map(|(c, m)| json!({"code": c, "message": m})).collect();
                println!("{}", json!({"pc": pc.json(), "wsl": wsl::present(), "installed": wsl::distro_exists(), "blockers": b}));
                (!b.is_empty()) as i32
            }
            Some("enable-wsl") => enable_wsl(&o),
            Some("smoke") => smoke(&o),
            Some("uninstall") => uninstall(&o),
            None | Some("install") | Some(_) => install(&o),
        }
    }

    /// The only part that needs an administrator. Its window is hidden, so it keeps a log.
    fn enable_wsl(o: &Opts) -> i32 {
        let _ = fs::create_dir_all(&o.dir);
        let mut log = String::new();
        let mut try_run = |program: &str, args: &[&str]| {
            let (code, out) = wsl::run_code(program, args);
            log += &format!("> {program} {}\n{out}\nexit {code}\n\n", args.join(" "));
            let _ = fs::write(o.dir.join("enable-wsl.log"), &log);
            code
        };
        // The one Windows feature WSL2 needs. 3010 says it starts working after a restart.
        let feature = try_run("dism.exe", &["/online", "/enable-feature", "/featurename:VirtualMachinePlatform", "/all", "/norestart", "/quiet"]);
        for args in [&["--install", "--no-distribution"][..], &["--update", "--web-download"], &["--install", "--no-distribution", "--web-download"]] {
            if wsl::present() {
                break;
            }
            try_run("wsl.exe", args);
        }
        match (wsl::present(), feature) {
            (false, _) => 1,
            (true, RESTART) => RESTART,
            _ => 0,
        }
    }

    fn install(o: &Opts) -> i32 {
        step("check");
        if let Some((code, msg)) = check::blockers(&win::probe(&o.dir), o.need_gpu).into_iter().next() {
            // Files already installed count against free space, so that check is only for a first run.
            if !(code == "disk" && wsl::distro_exists()) {
                return fail(code, msg);
            }
        }
        if let Err(e) = fs::create_dir_all(&o.dir) {
            return fail("folder", format!("Cannot write to {}: {e}", o.dir.display()));
        }

        step("linux");
        if let Err(code) = ensure_distro(o) {
            return code;
        }
        if !o.packages {
            println!("{}", json!({"done": true}));
            return 0;
        }

        let mut log = match fs::File::create(o.dir.join("setup.log")) {
            Ok(f) => f,
            Err(e) => return fail("folder", e.to_string()),
        };
        let mut last = String::new();
        let ok = wsl::script(include_str!("provision.sh"), &[RUSKIN, RUSKINFER, if o.need_gpu { "1" } else { "0" }], |l| {
            let _ = writeln!(log, "{l}");
            match l.strip_prefix("@@") {
                Some("done") => {}
                Some(s) => step(s),
                None if !l.is_empty() => last = l.to_string(),
                None => {}
            }
        });
        match ok {
            Ok(true) => {
                println!("{}", json!({"done": true}));
                0
            }
            Ok(false) => fail("packages", last),
            Err(e) => fail("packages", e.to_string()),
        }
    }

    fn ensure_distro(o: &Opts) -> Result<(), i32> {
        // Present only while an import is unfinished, so clean-up can never hit a distro holding someone's work.
        let importing = o.dir.join("importing");
        if wsl::distro_exists() {
            if !importing.exists() {
                return Ok(());
            }
            wsl::unregister();
        }
        if ROOTFS.is_empty() {
            return Err(fail("build", "This build has no Linux image."));
        }
        // Try first: most PCs that already have WSL need no administrator and no restart.
        let mut asked = false;
        let mut why = String::new();
        loop {
            if wsl::present() {
                match import(o, &importing) {
                    Ok(()) => return Ok(()),
                    Err(e) => why = e,
                }
            }
            if asked || o.resumed {
                break;
            }
            step("permission");
            let exe = std::env::current_exe().map_err(|e| fail("setup", e.to_string()))?;
            match win::elevate(&exe, &format!("enable-wsl --dir \"{}\"", o.dir.display())) {
                None => return Err(fail("permission", "Ruskin needs your permission to turn on a Windows feature.")),
                Some(0) => {}
                Some(c) if c == RESTART as u32 => return restart(o),
                Some(_) => return Err(fail("wsl", "Windows could not turn on WSL. Check your internet connection and try again.")),
            }
            asked = true;
        }
        if o.resumed {
            return Err(fail("wsl", why));
        }
        restart(o)
    }

    fn import(o: &Opts, importing: &Path) -> Result<(), String> {
        let tar = o.dir.join("linux.tar.gz");
        let s = |e: std::io::Error| e.to_string();
        fs::write(importing, b"").map_err(s)?;
        fs::write(&tar, ROOTFS).map_err(s)?;
        let (ok, out) = wsl::import(&o.dir.join("linux"), &tar);
        let _ = fs::remove_file(&tar);
        if !ok {
            let _ = fs::remove_file(importing);
            return Err(out);
        }
        // Booting it proves the virtual machine works, not just that files were copied.
        match wsl::inside(&["true"]).output() {
            Ok(r) if r.status.success() => fs::remove_file(importing).map_err(s),
            Ok(r) => Err(String::from_utf8_lossy(&r.stdout).trim().to_string()),
            Err(e) => Err(e.to_string()),
        }
    }

    fn restart(o: &Opts) -> Result<(), i32> {
        // The download may be deleted or on a USB stick by then: keep a copy.
        let copy = o.dir.join("ruskin-setup.exe");
        let me = std::env::current_exe().map_err(|e| fail("setup", e.to_string()))?;
        if me != copy {
            fs::copy(&me, &copy).map_err(|e| fail("folder", e.to_string()))?;
        }
        let gpu = if o.need_gpu { "" } else { " --no-gpu" };
        let cmd = format!("\"{}\" install --resumed{gpu} --dir \"{}\"", copy.display(), o.dir.display());
        if !win::resume_after_restart(&cmd) {
            return Err(fail("resume", "Restart your PC, then open Ruskin again."));
        }
        println!("{}", json!({"restart": true}));
        Err(RESTART)
    }

    /// Start the engine from Windows and check it stays up, stays private and can be picked up again.
    fn smoke(o: &Opts) -> i32 {
        let e = match Engine::start(&o.dir) {
            Ok(e) => e,
            Err(m) => return fail("engine", m),
        };
        let first = e.port;
        if !matches!(e.status_without_token(), Ok((401, _))) {
            return fail("engine", "answered without the token");
        }
        // Longer than WSL's idle shutdown.
        std::thread::sleep(std::time::Duration::from_secs(75));
        if !matches!(e.get("/engine/status"), Ok((200, _))) {
            return fail("engine", "stopped while idle");
        }
        drop(e); // as if the window had crashed
        let e = match Engine::start(&o.dir) {
            Ok(e) if e.port == first => e,
            Ok(_) => return fail("engine", "started twice instead of reattaching"),
            Err(m) => return fail("engine", m),
        };
        let status = e.get("/engine/status").map(|r| r.1).unwrap_or_default();
        e.stop();
        if std::net::TcpStream::connect(("127.0.0.1", first)).is_ok() {
            return fail("engine", "still running after stop");
        }
        println!("{}", json!({"done": true, "status": status}));
        0
    }

    fn uninstall(o: &Opts) -> i32 {
        if wsl::distro_exists() {
            let (ok, out) = wsl::unregister();
            if !ok {
                return fail("uninstall", out);
            }
        }
        for f in ["linux", "importing", "linux.tar.gz", "setup.log", "enable-wsl.log", "ruskin-setup.exe", "engine.log", "engine.json"] {
            let p = o.dir.join(f);
            let _ = if p.is_dir() { fs::remove_dir_all(&p) } else { fs::remove_file(&p) };
        }
        let _ = fs::remove_dir(&o.dir); // only if nothing of the user's is left
        println!("{}", json!({"done": true}));
        0
    }
}
