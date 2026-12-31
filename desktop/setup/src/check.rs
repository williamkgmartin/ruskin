//! Is this PC able to run Ruskin? Pure rules, so they can be tested anywhere.
use serde_json::{json, Value};

pub const MIN_BUILD: u32 = 19044; // Windows 10 21H2: first release with CUDA in WSL2
pub const MIN_DRIVER: u32 = 550;
pub const MIN_DISK_GB: u64 = 12; // a full install measures 6.5 GB, plus downloads in flight. Models come on top.

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Pc {
    pub build: u32,
    pub virtualization: bool,
    pub gpu: Option<(String, u32)>, // name, driver major
    pub ram_gb: u64,
    pub disk_gb: u64,
}

impl Pc {
    pub fn json(&self) -> Value {
        json!({"build": self.build, "virtualization": self.virtualization, "ram_gb": self.ram_gb, "disk_gb": self.disk_gb,
               "gpu": self.gpu.as_ref().map(|g| &g.0), "driver": self.gpu.as_ref().map(|g| g.1)})
    }
}

/// First line of `nvidia-smi --query-gpu=name,driver_version --format=csv,noheader`.
pub fn parse_gpu(out: &str) -> Option<(String, u32)> {
    let (name, driver) = out.lines().next()?.rsplit_once(',')?;
    let major = driver.trim().split('.').next()?.parse().ok()?;
    Some((name.trim().to_string(), major))
}

pub const NO_VIRTUALIZATION: &str = "Turn on virtualization in your PC's BIOS.";

/// What to say when WSL still cannot start Linux after the feature was turned on and the PC restarted.
/// WSL's own text is translated, long and suggests commands, so only its error code is read.
pub fn linux_failed(out: &str) -> (&'static str, String) {
    if out.contains("HCS_E_HYPERV_NOT_INSTALLED") {
        return ("virtualization", NO_VIRTUALIZATION.into());
    }
    ("wsl", out.into())
}

/// Everything the user must fix themselves, as (code, message). Empty means setup can run unattended.
pub fn blockers(pc: &Pc, need_gpu: bool) -> Vec<(&'static str, String)> {
    let mut b = Vec::new();
    if pc.build < MIN_BUILD {
        b.push(("windows", "Update Windows, then try again.".into()));
    }
    if !pc.virtualization {
        b.push(("virtualization", NO_VIRTUALIZATION.into()));
    }
    if need_gpu {
        match &pc.gpu {
            None => b.push(("gpu", "No NVIDIA graphics card or driver found.".into())),
            Some((_, d)) if *d < MIN_DRIVER => b.push(("driver", "Update your NVIDIA driver.".into())),
            _ => {}
        }
    }
    if pc.disk_gb < MIN_DISK_GB {
        b.push(("disk", format!("Free up {} GB, or choose another drive.", MIN_DISK_GB - pc.disk_gb)));
    }
    b
}

#[cfg(test)]
mod tests {
    use super::*;
    fn good() -> Pc {
        Pc { build: 26100, virtualization: true, gpu: Some(("RTX 4060".into(), 581)), ram_gb: 32, disk_gb: 200 }
    }
    #[test]
    fn missing_virtualization_is_explained() {
        let out = "wsl: Failed to detect nested virtualization support\r\nError code: Wsl/Service/RegisterDistro/CreateVm/HCS/HCS_E_HYPERV_NOT_INSTALLED";
        assert_eq!(linux_failed(out), ("virtualization", NO_VIRTUALIZATION.into()));
        assert_eq!(linux_failed("disk full"), ("wsl", "disk full".into()));
    }
    fn codes(pc: &Pc, gpu: bool) -> Vec<&'static str> {
        blockers(pc, gpu).into_iter().map(|b| b.0).collect()
    }
    #[test]
    fn healthy_pc_has_no_blockers() {
        assert!(codes(&good(), true).is_empty());
    }
    #[test]
    fn each_problem_is_reported() {
        let bad = Pc { build: 19041, virtualization: false, gpu: None, ram_gb: 8, disk_gb: 3 };
        assert_eq!(codes(&bad, true), ["windows", "virtualization", "gpu", "disk"]);
        assert_eq!(codes(&Pc { gpu: Some(("GTX".into(), 531)), ..good() }, true), ["driver"]);
        assert!(codes(&Pc { gpu: None, ..good() }, false).is_empty());
    }
    #[test]
    fn gpu_line() {
        assert_eq!(parse_gpu("NVIDIA GeForce RTX 4060 Laptop GPU, 581.42\r\nother, 1.0"),
                   Some(("NVIDIA GeForce RTX 4060 Laptop GPU".into(), 581)));
        assert_eq!(parse_gpu("NVIDIA-SMI has failed"), None);
        assert_eq!(parse_gpu(""), None);
    }
}
