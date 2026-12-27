//! Runs RuskInfer's daemon inside the distro and talks to it from Windows.
use crate::wsl::inside;
use serde_json::{json, Value};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Stdio};
use std::time::{Duration, Instant};

pub struct Engine {
    pub port: u16,
    token: String,
    file: PathBuf,
    /// WSL stops an idle distro, so one wsl.exe stays open for as long as we do.
    hold: Child,
}

fn token() -> String {
    use std::hash::{BuildHasher, RandomState};
    (0..4).map(|i| format!("{:016x}", RandomState::new().hash_one(i))).collect()
}

fn http(port: u16, token: &str, method: &str, path: &str) -> std::io::Result<(u16, String)> {
    let mut s = TcpStream::connect_timeout(&([127, 0, 0, 1], port).into(), Duration::from_secs(2))?;
    s.set_read_timeout(Some(Duration::from_secs(15)))?;
    write!(s, "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nX-FT-Token: {token}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")?;
    let mut buf = String::new();
    s.read_to_string(&mut buf)?;
    let code = buf.split(' ').nth(1).and_then(|c| c.parse().ok()).unwrap_or(0);
    Ok((code, buf.split_once("\r\n\r\n").map(|b| b.1.to_string()).unwrap_or_default()))
}

impl Engine {
    /// Attach to a daemon left running by a closed or crashed window, or start one.
    pub fn start(dir: &Path) -> Result<Engine, String> {
        let file = dir.join("engine.json");
        if let Ok(v) = std::fs::read(&file).map_err(|_| ()).and_then(|b| serde_json::from_slice::<Value>(&b).map_err(|_| ())) {
            let (port, token) = (v["port"].as_u64().unwrap_or(0) as u16, v["token"].as_str().unwrap_or("").to_string());
            if port != 0 && matches!(http(port, &token, "GET", "/engine/status"), Ok((200, _))) {
                let hold = inside(&["sleep", "infinity"]).stdin(Stdio::null()).stdout(Stdio::null()).spawn().map_err(|e| e.to_string())?;
                return Ok(Engine { port, token, file, hold });
            }
        }
        let port = TcpListener::bind("127.0.0.1:0").and_then(|l| l.local_addr()).map_err(|e| e.to_string())?.port();
        let token = token();
        let log = std::fs::File::create(dir.join("engine.log")).map_err(|e| e.to_string())?;
        let hold = inside(&["/home/ruskin/env/bin/ruskinfer", "daemon", "--port", &port.to_string()])
            .env("FREETOKEN_DAEMON_TOKEN", &token)
            .env("WSLENV", "FREETOKEN_DAEMON_TOKEN/u") // passed by environment: not visible in process lists
            .stdin(Stdio::null())
            .stdout(log.try_clone().map_err(|e| e.to_string())?)
            .stderr(log)
            .spawn()
            .map_err(|e| e.to_string())?;
        let mut e = Engine { port, token, file, hold };
        let t = Instant::now();
        while t.elapsed() < Duration::from_secs(60) {
            if matches!(e.get("/engine/status"), Ok((200, _))) {
                std::fs::write(&e.file, json!({"port": e.port, "token": e.token}).to_string()).map_err(|e| e.to_string())?;
                return Ok(e);
            }
            if let Ok(Some(s)) = e.hold.try_wait() {
                return Err(format!("the engine stopped ({s}); see engine.log"));
            }
            std::thread::sleep(Duration::from_millis(250));
        }
        let _ = e.hold.kill();
        Err("the engine did not answer within 60 s; see engine.log".into())
    }

    pub fn get(&self, path: &str) -> std::io::Result<(u16, String)> {
        http(self.port, &self.token, "GET", path)
    }

    pub fn status_without_token(&self) -> std::io::Result<(u16, String)> {
        http(self.port, "", "GET", "/engine/status")
    }

    pub fn stop(mut self) {
        let _ = http(self.port, &self.token, "POST", "/shutdown");
        let t = Instant::now();
        while t.elapsed() < Duration::from_secs(10) && matches!(self.hold.try_wait(), Ok(None)) {
            std::thread::sleep(Duration::from_millis(100));
        }
        let _ = self.hold.kill();
        let _ = std::fs::remove_file(&self.file);
    }
}
