//! Thin wrapper over wsl.exe for one private distro.
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, Command, Stdio};

/// Our own name, so an existing Ubuntu (or a distro someone called "Ruskin") is never touched.
pub const DISTRO: &str = "RuskinDesktop";

pub fn cmd(program: &str) -> Command {
    let mut c = Command::new(program);
    c.env("WSL_UTF8", "1"); // wsl.exe prints UTF-16 otherwise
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
    match cmd(program).args(args).stdin(Stdio::null()).output() {
        Ok(o) => {
            let mut s = String::from_utf8_lossy(&o.stdout).into_owned();
            s.push_str(&String::from_utf8_lossy(&o.stderr));
            (o.status.code().unwrap_or(-1), s.replace('\0', "").trim().to_string())
        }
        Err(e) => (-1, e.to_string()),
    }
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
    run("wsl.exe", &["--import", DISTRO, &dir.to_string_lossy(), &tar.to_string_lossy(), "--version", "2"])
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

/// Feed a script defining `main` to bash and hand each output line to `on_line`.
pub fn script(body: &str, args: &[&str], mut on_line: impl FnMut(&str)) -> std::io::Result<bool> {
    let mut child: Child = inside(&["bash", "-s", "--"])
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()?;
    // main's stdin is /dev/null so nothing it runs can swallow the rest of the script
    let text = format!("{}\nmain \"$@\" </dev/null 2>&1\n", body.replace('\r', ""));
    child.stdin.take().unwrap().write_all(text.as_bytes())?;
    for line in BufReader::new(child.stdout.take().unwrap()).split(b'\n') {
        on_line(String::from_utf8_lossy(&line?).trim_end());
    }
    Ok(child.wait()?.success())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_an_exact_name_is_ours() {
        assert!(has_distro("Ubuntu\r\nRuskinDesktop\r\n"));
        assert!(!has_distro("Ubuntu\r\nRuskin\r\nRuskinDesktop2\r\n"));
        assert!(!has_distro(""));
    }
}
