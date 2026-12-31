//! How much of the PC's memory WSL may use: `memory` under [wsl2] in the user's .wslconfig. It counts for every distro.
//! Pure text and numbers, so they can be tested anywhere. Everything else in the file stays as it was.

/// What Windows keeps. Less than this and it starts swapping as soon as a browser is open.
pub const FOR_WINDOWS_GB: u64 = 4;
/// Below this not even serving is useful.
pub const MIN_GB: u64 = 4;

pub fn max_gb(ram_gb: u64) -> u64 {
    ram_gb.saturating_sub(FOR_WINDOWS_GB)
}

/// The key of a `key = value` line and where its value is, without spaces and without a comment.
fn setting(line: &str) -> Option<(String, std::ops::Range<usize>)> {
    let end = line.find('#').unwrap_or(line.len());
    let eq = line[..end].find('=')?;
    let value = line[eq + 1..end].trim();
    let start = if value.is_empty() { eq + 1 } else { value.as_ptr() as usize - line.as_ptr() as usize };
    Some((line[..eq].trim().to_lowercase(), start..start + value.len()))
}

fn header(line: &str) -> Option<String> {
    let l = line.split('#').next()?.trim().trim_start_matches('\u{feff}');
    Some(l.strip_prefix('[')?.strip_suffix(']')?.trim().to_lowercase())
}

/// "8GB", "8192MB", "8589934592" in whole GB.
fn parse_gb(value: &str) -> Option<u64> {
    let v = value.trim_matches('"').to_uppercase();
    let digits = v.find(|c: char| !c.is_ascii_digit()).unwrap_or(v.len());
    let shift = match v[digits..].trim() {
        "" | "B" => 0,
        "K" | "KB" => 10,
        "M" | "MB" => 20,
        "G" | "GB" => 30,
        "T" | "TB" => 40,
        _ => return None,
    };
    let bytes = v[..digits].parse::<u64>().ok()?.checked_mul(1 << shift)?;
    Some((bytes + (1 << 29)) >> 30).filter(|&gb| gb > 0)
}

/// The limit in force: the user's own, or WSL's default of half the memory.
pub fn limit_gb(config: &str, ram_gb: u64) -> u64 {
    let (mut inside, mut found) = (false, None);
    for line in config.lines() {
        if let Some(h) = header(line) {
            inside = h == "wsl2";
        } else if let Some((_, value)) = setting(line).filter(|(k, _)| inside && k == "memory") {
            found = parse_gb(&line[value]);
        }
    }
    found.unwrap_or(ram_gb / 2).min(ram_gb)
}

/// The same file with another limit.
pub fn with_limit(config: &str, gb: u64) -> String {
    let eol = if config.contains('\n') && !config.contains("\r\n") { "\n" } else { "\r\n" };
    let (mut out, mut inside, mut section, mut done) = (String::new(), false, None, false);
    for line in config.split_inclusive('\n') {
        if let Some(h) = header(line) {
            inside = h == "wsl2";
            out += line;
            if inside && section.is_none() {
                if !line.ends_with('\n') {
                    out += eol;
                }
                section = Some(out.len());
            }
            continue;
        }
        match setting(line).filter(|(k, _)| inside && k == "memory") {
            Some((_, value)) => {
                out += &format!("{}{gb}GB{}", &line[..value.start], &line[value.end..]);
                done = true;
            }
            None => out += line,
        }
    }
    if done {
        return out;
    }
    if let Some(at) = section {
        out.insert_str(at, &format!("memory={gb}GB{eol}"));
        return out;
    }
    if !out.is_empty() && !out.ends_with('\n') {
        out += eol;
    }
    out + &format!("[wsl2]{eol}memory={gb}GB{eol}")
}

/// Names from `wsl --list --running --quiet`, without ours: what a restart of WSL would close.
pub fn others(list: &str) -> Vec<&str> {
    list.lines().map(str::trim).filter(|l| !l.is_empty() && *l != crate::wsl::DISTRO).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn the_limit_in_force() {
        for (config, gb) in [
            ("", 16),
            ("[wsl2]\r\nmemory=8GB\r\n", 8),
            ("[WSL2]\n Memory = 8192MB # half\n", 8),
            ("[wsl2]\nmemory=25769803776", 24),
            ("\u{feff}[wsl2]\nmemory=\"20GB\"\n", 20),
            ("[wsl2]\n#memory=8GB\nswap=2GB\n", 16),
            ("[experimental]\nmemory=8GB\n", 16),
            ("[wsl2]\nmemory=lots\n", 16),
            ("[wsl2]\nmemory=\n", 16),
            ("[wsl2]\nmemory=99GB\n", 32), // WSL cannot give more than there is
        ] {
            assert_eq!(limit_gb(config, 32), gb, "{config:?}");
        }
        assert_eq!((max_gb(32), max_gb(16), max_gb(3)), (28, 12, 0));
    }
    #[test]
    fn only_the_limit_changes() {
        for (before, after) in [
            ("", "[wsl2]\r\nmemory=28GB\r\n"),
            ("[wsl2]\r\nmemory=8GB # Docker\r\nswap=0\r\n", "[wsl2]\r\nmemory=28GB # Docker\r\nswap=0\r\n"),
            ("[wsl2]\n  Memory = 8GB\n", "[wsl2]\n  Memory = 28GB\n"),
            ("[wsl2]\nmemory=\n", "[wsl2]\nmemory=28GB\n"),
            ("# mine\n[wsl2]\nswap=0\n\n[experimental]\nmemory=1\n", "# mine\n[wsl2]\nmemory=28GB\nswap=0\n\n[experimental]\nmemory=1\n"),
            ("[wsl2]", "[wsl2]\r\nmemory=28GB\r\n"),
            ("[experimental]\nsparseVhd=true", "[experimental]\nsparseVhd=true\n[wsl2]\nmemory=28GB\n"),
            ("[wsl2]\n#memory=8GB\n", "[wsl2]\nmemory=28GB\n#memory=8GB\n"),
            ("\u{feff}[wsl2]\r\nkernel=C:\\\\é\r\n", "\u{feff}[wsl2]\r\nmemory=28GB\r\nkernel=C:\\\\é\r\n"),
        ] {
            assert_eq!(with_limit(before, 28), after, "{before:?}");
            assert_eq!(limit_gb(after, 32), 28);
            assert_eq!(with_limit(after, 28), after);
        }
    }
    #[test]
    fn what_a_restart_closes() {
        assert_eq!(others("Ubuntu\r\nRuskinDesktop\r\ndocker-desktop\r\n"), ["Ubuntu", "docker-desktop"]);
        assert!(others("RuskinDesktop\r\n").is_empty());
    }
}
