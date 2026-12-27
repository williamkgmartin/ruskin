//! Thin wrapper over wsl.exe for one private distro.
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

/// Our own name, so an existing Ubuntu (or a distro someone called "Ruskin") is never touched.
pub const DISTRO: &str = "RuskinDesktop";

pub fn cmd(program: &str) -> Command {
    let mut c = Command::new(program);
    c.env("WSL_UTF8", "1"); // wsl.exe prints UTF-16 otherwise
    c.env_remove("PSModulePath"); // PowerShell 7's value breaks Windows PowerShell
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    c
}

/// Run a program to the end: (succeeded, stdout + stderr).
pub fn run(program: &str, args: &[&str]) -> (bool, String) {
    let (code, out) = run_code(program, args);
    (code == 0, out)
}

pub fn run_code(program: &str, args: &[&str]) -> (i32, String) {
    run_for(cmd(program).args(args), Duration::from_secs(60))
}

/// Exit code of a program stopped for taking too long.
pub const TIMED_OUT: i32 = -2;

/// wsl.exe can stall, and can leave a helper holding its output open after it exits, so neither the
/// process nor the end of its output is ever waited for without a limit.
pub fn run_for(c: &mut Command, limit: Duration) -> (i32, String) {
    let mut child = match c.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn() {
        Ok(c) => c,
        Err(e) => return (-1, e.to_string()),
    };
    let text = Arc::new(Mutex::new(Vec::new()));
    let (tx, closed) = mpsc::channel::<()>();
    let pipes: [Box<dyn Read + Send>; 2] = [Box::new(child.stdout.take().unwrap()), Box::new(child.stderr.take().unwrap())];
    for mut pipe in pipes {
        let (text, tx) = (text.clone(), tx.clone());
        thread::spawn(move || {
            let mut buf = [0u8; 4096];
            while let Ok(n @ 1..) = pipe.read(&mut buf) {
                text.lock().unwrap().extend_from_slice(&buf[..n]);
            }
            drop(tx);
        });
    }
    drop(tx);
    let start = Instant::now();
    let code = loop {
        match child.try_wait() {
            Ok(Some(s)) => break s.code().unwrap_or(-1),
            Ok(None) if start.elapsed() < limit => thread::sleep(Duration::from_millis(20)),
            _ => {
                let _ = child.kill();
                break TIMED_OUT;
            }
        }
    };
    let _ = closed.recv_timeout(Duration::from_secs(1)); // returns as soon as both pipes close
    let out = String::from_utf8_lossy(&text.lock().unwrap()).replace('\0', "").trim().to_string();
    (code, if code == TIMED_OUT { format!("{out}\nno answer after {} s", limit.as_secs()) } else { out })
}

/// The current WSL package answers --version; the stub in a fresh Windows does not.
pub fn present() -> bool {
    run("wsl.exe", &["--version"]).0
}

pub fn has_distro(list: &str) -> bool {
    list.lines().any(|l| l.trim() == DISTRO)
}

pub fn distro_exists() -> bool {
    has_distro(&run("wsl.exe", &["--list", "--quiet", "--all"]).1)
}

pub fn import(dir: &Path, tar: &Path) -> (bool, String) {
    let mut c = cmd("wsl.exe");
    c.args(["--import", DISTRO]).args([dir, tar]).args(["--version", "2"]);
    let (code, out) = run_for(&mut c, Duration::from_secs(300));
    (code == 0, out)
}

pub fn unregister() -> (bool, String) {
    run("wsl.exe", &["--unregister", DISTRO])
}

/// A command inside the distro, as its own user, without a shell in between.
pub fn inside(args: &[&str]) -> Command {
    let mut c = cmd("wsl.exe");
    c.args(["--distribution", DISTRO, "--user", "ruskin", "--cd", "/home/ruskin", "--exec"]).args(args);
    c
}

/// Write a file inside the distro.
pub fn put(path: &str, content: &str) -> std::io::Result<bool> {
    let mut child = inside(&["tee", path]).stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::null()).spawn()?;
    child.stdin.take().unwrap().write_all(content.replace('\r', "").as_bytes())?;
    Ok(child.wait()?.success())
}

/// Feed a script defining `main` to bash and hand each output line to `on_line`.
pub fn script(body: &str, args: &[&str], mut on_line: impl FnMut(&str)) -> std::io::Result<bool> {
    let mut child: Child = inside(&["bash", "-s", "--"])
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()?;
    // main's stdin is /dev/null so nothing it runs can swallow the rest of the script
    let text = format!("{}\n( main \"$@\" ) </dev/null 2>&1\necho \"@@exit $?\"\n", body.replace('\r', ""));
    child.stdin.take().unwrap().write_all(text.as_bytes())?;
    for line in BufReader::new(child.stdout.take().unwrap()).split(b'\n') {
        let line = line?;
        let line = String::from_utf8_lossy(&line);
        if let Some(code) = line.trim_end().strip_prefix("@@exit ") {
            return Ok(code == "0"); // not end of output: see run_for
        }
        on_line(line.trim_end());
    }
    child.wait()?;
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[cfg(unix)]
    fn never_waits_on_a_stall_or_a_held_pipe() {
        let sh = |s: &str, secs| {
            let t = Instant::now();
            let r = run_for(cmd("sh").args(["-c", s]), Duration::from_secs(secs));
            assert!(t.elapsed() < Duration::from_secs(4), "{s} took {:?}", t.elapsed());
            r
        };
        assert_eq!(sh("echo hi; echo no >&2; exit 3", 5).0, 3);
        assert_eq!(sh("sleep 20 & echo hi", 5), (0, "hi".into()));
        assert_eq!(sh("exec sleep 20", 1).0, TIMED_OUT);
    }
    #[test]
    fn only_an_exact_name_is_ours() {
        assert!(has_distro("Ubuntu\r\nRuskinDesktop\r\n"));
        assert!(!has_distro("Ubuntu\r\nRuskin\r\nRuskinDesktop2\r\n"));
        assert!(!has_distro(""));
    }
}
