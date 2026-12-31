//! Ruskin's Windows setup. Prints one JSON object per line; the desktop window will draw these.
//!
//! Every step looks at the real state of the PC instead of a saved one, so running setup again
//! after a crash, a restart or a lost connection simply continues.
#[cfg_attr(not(windows), allow(dead_code))]
mod check;
#[cfg_attr(not(windows), allow(dead_code))]
mod memory;
#[cfg_attr(not(windows), allow(dead_code))]
mod wsl;
#[cfg(windows)]
mod win;

/// Everything setup can do, as a command line. The app's window runs its own exe with these arguments.
pub fn cli() -> i32 {
    #[cfg(windows)]
    return app::main();
    #[cfg(not(windows))]
    {
        eprintln!("ruskin-setup runs on Windows");
        1
    }
}

/// The versions this exe installs.
pub const PACKAGES: &str = "ruskin 0.2.0, ruskinfer 0.2.0";

pub fn installed() -> bool {
    wsl::distro_exists()
}

#[cfg(windows)]
mod app {
    use crate::{check, memory, win, wsl};
    use serde_json::{json, Value};
    use std::fs;
    use std::io::Write;
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};
    use std::sync::OnceLock;
    use std::time::Duration;

    const ROOTFS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rootfs.tar.gz"));
    const JOBS: &str = include_str!("../../jobs/jobs.py");
    const SERVE: &str = include_str!("../../jobs/serve.py");
    const DATA_CHECK: &str = include_str!("../../jobs/data_check.py");
    const RUSKIN: &str = "0.2.0";
    const RUSKINFER: &str = "0.2.0";
    const WSL_MSI: &str = "https://github.com/microsoft/WSL/releases/download/3.0.5/wsl.3.0.5.0.x64.msi";
    const RESTART: i32 = 3010; // Windows' own "success, restart needed"

    struct Opts {
        dir: PathBuf,
        need_gpu: bool,
        resumed: bool,
        packages: bool,
    }

    static EVENTS: OnceLock<PathBuf> = OnceLock::new();

    /// One line for the window, and the same line on disk: after a restart nobody is reading our output.
    fn emit(event: Value) {
        let _ = writeln!(std::io::stdout(), "{event}");
        if let Some(mut f) = EVENTS.get().and_then(|p| fs::OpenOptions::new().create(true).append(true).open(p).ok()) {
            let _ = writeln!(f, "{event}");
        }
    }

    fn step(id: &str) {
        emit(json!({"step": id}));
    }

    fn fail(code: &str, message: impl Into<String>) -> i32 {
        emit(json!({"error": code, "message": message.into()}));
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
                emit(json!({"pc": pc.json(), "wsl": wsl::present(), "installed": wsl::distro_exists(), "blockers": b}));
                (!b.is_empty()) as i32
            }
            Some("enable-wsl") => enable_wsl(&o),
            Some(name @ ("jobs" | "serve")) => script(name, &args[1..]),
            Some("memory") => memory_limit(args.get(1)),
            Some("data") => wait(wsl::inside(&["/home/ruskin/env/bin/python", "/home/ruskin/data_check.py"])),
            Some("uninstall") => uninstall(&o),
            None | Some("install") | Some(_) => install(&o),
        }
    }

    /// The only part that needs an administrator. Its window is hidden, so it keeps a log.
    fn enable_wsl(o: &Opts) -> i32 {
        let _ = fs::create_dir_all(&o.dir);
        let mut log = String::new();
        let mut try_run = |program: &str, args: &[&str]| {
            let (code, out) = wsl::run_for(wsl::cmd(program).args(args), Duration::from_secs(1200));
            log += &format!("> {program} {}\n{out}\nexit {code}\n\n", args.join(" "));
            let _ = fs::write(o.dir.join("enable-wsl.log"), &log);
            code
        };
        // The one Windows feature WSL2 needs. 3010 says it starts working after a restart.
        let feature = try_run("dism.exe", &["/online", "/enable-feature", "/featurename:VirtualMachinePlatform", "/all", "/norestart", "/quiet"]);
        // Microsoft's own package, fetched directly. `wsl --install` is only the fallback: it does nothing on some PCs.
        if !wsl::present() {
            let dir = PathBuf::from(std::env::var_os("SystemRoot").unwrap_or("C:\\Windows".into())).join("Temp").join(format!("ruskin-{}", std::process::id()));
            let msi = dir.join("wsl.msi").to_string_lossy().into_owned();
            let _ = fs::create_dir_all(&dir);
            let signed = format!(
                "$s = Get-AuthenticodeSignature '{msi}'; $s.Status; $s.SignerCertificate.Subject; \
                 if ($s.Status -ne 'Valid' -or $s.SignerCertificate.Subject -notmatch 'O=Microsoft Corporation') {{ exit 1 }}"
            );
            if try_run("curl.exe", &["-fsSL", "--retry", "5", "--retry-all-errors", "-o", &msi, WSL_MSI]) == 0
                && try_run("powershell.exe", &["-NoProfile", "-NonInteractive", "-Command", &signed]) == 0
            {
                try_run("msiexec.exe", &["/i", &msi, "/quiet", "/norestart"]);
            }
            let _ = fs::remove_dir_all(&dir);
        }
        if !wsl::present() {
            try_run("wsl.exe", &["--install", "--no-distribution"]);
        }
        match (wsl::present(), feature) {
            (false, _) => 1,
            (true, RESTART) => RESTART,
            _ => 0,
        }
    }

    fn install(o: &Opts) -> i32 {
        let _ = EVENTS.set(o.dir.join("events.log"));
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
            emit(json!({"done": true}));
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
        // Written on every run, so the queue always matches this exe.
        if matches!(ok, Ok(true)) {
            for (path, text) in [("/home/ruskin/jobs.py", JOBS), ("/home/ruskin/serve.py", SERVE), ("/home/ruskin/data_check.py", DATA_CHECK)] {
                if !matches!(wsl::put(path, text), Ok(true)) {
                    return fail("packages", "Could not write the job queue.");
                }
            }
        }
        match ok {
            Ok(true) => {
                emit(json!({"done": true}));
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
            let _ = fs::write(o.dir.join("wsl-error.log"), &why);
            let (code, message) = check::linux_failed(&why);
            return Err(fail(code, message));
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
        match wsl::run_for(&mut wsl::inside(&["true"]), Duration::from_secs(120)) {
            (0, _) => fs::remove_file(importing).map_err(s),
            (_, out) => Err(out),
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
        emit(json!({"restart": true}));
        Err(RESTART)
    }

    fn wait(mut c: Command) -> i32 {
        match c.status() {
            Ok(s) => s.code().unwrap_or(1),
            Err(e) => fail("linux", e.to_string()),
        }
    }

    /// The job queue (../../jobs/jobs.py) or serving (../../jobs/serve.py) inside the distro.
    fn script(name: &str, args: &[String]) -> i32 {
        let mut c = wsl::inside(&["/usr/bin/python3", &format!("/home/ruskin/{name}.py")]);
        c.args(args);
        match args.first().map(String::as_str) {
            // Leaves `run` working on its own after we, and the window, are gone
            Some("start") => {
                let me = match std::env::current_exe() {
                    Ok(p) => p.to_string_lossy().into_owned(),
                    Err(e) => return fail(name, e.to_string()),
                };
                match wsl::cmd(&me).args([name, "run"]).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn() {
                    Ok(_) => {
                        emit(json!({"started": true}));
                        0
                    }
                    Err(e) => fail(name, e.to_string()),
                }
            }
            Some("run") => {
                if name == "jobs" {
                    win::stay_awake();
                }
                wait(c)
            }
            // The distro cannot see what Windows programs listen on
            Some("set") if !args.get(1).and_then(|p| p.parse().ok()).is_some_and(port_free) => {
                fail("port", format!("Port {} is in use.", args.get(1).map_or("", String::as_str)))
            }
            _ => wait(c),
        }
    }

    /// `memory` tells how much WSL may use and what else runs in it. `memory GB` changes it, which restarts WSL.
    fn memory_limit(new: Option<&String>) -> i32 {
        let path = PathBuf::from(std::env::var_os("USERPROFILE").expect("USERPROFILE")).join(".wslconfig");
        let old = match fs::read(&path) {
            Ok(b) => match String::from_utf8(b) {
                Ok(s) => Some(s),
                Err(_) => return fail("memory", format!("Cannot read {}.", path.display())),
            },
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => return fail("memory", format!("Cannot read {}: {e}", path.display())),
        };
        let ram = win::ram_gb();
        let mut config = old.clone().unwrap_or_default();
        if let Some(new) = new {
            let Some(gb) = new.parse().ok().filter(|gb| (memory::MIN_GB..=memory::max_gb(ram)).contains(gb)) else {
                return fail("memory", format!("Choose between {} and {} GB.", memory::MIN_GB, memory::max_gb(ram)));
            };
            config = memory::with_limit(&config, gb);
            // The first copy is the file as it was before Ruskin, so it is never replaced
            let copy = path.with_file_name(".wslconfig.before-ruskin");
            let kept = old.is_none() || copy.exists() || fs::copy(&path, &copy).is_ok();
            if !kept || fs::write(&path, &config).is_err() {
                return fail("memory", format!("Cannot write to {}.", path.display()));
            }
            // WSL reads the file only when it starts. Starting it here proves that it still can.
            let restart = || {
                wsl::run("wsl.exe", &["--shutdown"]);
                wsl::run_for(&mut wsl::inside(&["true"]), Duration::from_secs(120)).0 == 0
            };
            if !restart() {
                let _ = match &old {
                    Some(s) => fs::write(&path, s),
                    None => fs::remove_file(&path),
                };
                restart();
                return fail("memory", "Linux did not start with this limit, so the old one is back.");
            }
        }
        // Fails when nothing runs, with a sentence instead of names
        let (ok, list) = wsl::run("wsl.exe", &["--list", "--running", "--quiet"]);
        let running = if ok { memory::others(&list) } else { Vec::new() };
        emit(json!({"ram": ram, "limit": memory::limit_gb(&config, ram), "min": memory::MIN_GB, "max": memory::max_gb(ram), "running": running}));
        0
    }

    fn port_free(port: u16) -> bool {
        // WSL lets go of a port a moment after the program inside did
        (0..15).any(|i| {
            if i > 0 {
                std::thread::sleep(Duration::from_millis(200));
            }
            std::net::TcpListener::bind(("127.0.0.1", port)).is_ok()
        })
    }

    fn uninstall(o: &Opts) -> i32 {
        if wsl::distro_exists() {
            let (ok, out) = wsl::unregister();
            if !ok {
                return fail("uninstall", out);
            }
        }
        for f in ["linux", "importing", "linux.tar.gz", "setup.log", "events.log", "enable-wsl.log", "ruskin-setup.exe", "app.json", "wsl-error.log"] {
            let p = o.dir.join(f);
            let _ = if p.is_dir() { fs::remove_dir_all(&p) } else { fs::remove_file(&p) };
        }
        let _ = fs::remove_dir(&o.dir); // only if nothing of the user's is left
        emit(json!({"done": true}));
        0
    }
}
