//! The few Windows calls setup needs.
use crate::check::{parse_gpu, Pc};
use crate::wsl::run;
use std::ffi::OsStr;
use std::os::windows::ffi::OsStrExt;
use std::path::Path;
use windows_sys::Win32::Foundation::CloseHandle;
use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
use windows_sys::Win32::System::Power::{SetThreadExecutionState, ES_CONTINUOUS, ES_SYSTEM_REQUIRED};
use windows_sys::Win32::System::Threading::{
    GetExitCodeProcess, IsProcessorFeaturePresent, WaitForSingleObject, INFINITE, PF_VIRT_FIRMWARE_ENABLED,
};
use windows_sys::Win32::UI::Shell::{ShellExecuteExW, SEE_MASK_NOCLOSEPROCESS, SHELLEXECUTEINFOW};

fn wide(s: impl AsRef<OsStr>) -> Vec<u16> {
    s.as_ref().encode_wide().chain([0]).collect()
}

pub fn ram_gb() -> u64 {
    let mut mem: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    mem.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    unsafe { GlobalMemoryStatusEx(&mut mem) };
    (mem.ullTotalPhys + (1 << 29)) >> 30
}

pub fn probe(dir: &Path) -> Pc {
    let (_, reg) = run("reg.exe", &["query", r"HKLM\SOFTWARE\Microsoft\Windows NT\CurrentVersion", "/v", "CurrentBuildNumber"]);
    let build = reg.split_whitespace().last().and_then(|s| s.parse().ok()).unwrap_or(0);
    // The firmware flag reads false once a hypervisor is running, so accept either.
    let hypervisor = std::arch::x86_64::__cpuid(1).ecx >> 31 == 1;
    let virtualization = hypervisor || unsafe { IsProcessorFeaturePresent(PF_VIRT_FIRMWARE_ENABLED) } != 0;
    let (ok, smi) = run("nvidia-smi.exe", &["--query-gpu=name,driver_version", "--format=csv,noheader"]);
    // The folder may not exist yet: measure its nearest existing parent.
    let mut free = 0u64;
    if let Some(p) = dir.ancestors().find(|p| p.exists()) {
        unsafe { GetDiskFreeSpaceExW(wide(p).as_ptr(), &mut free, std::ptr::null_mut(), std::ptr::null_mut()) };
    }
    Pc {
        build,
        virtualization,
        gpu: if ok { parse_gpu(&smi) } else { None },
        ram_gb: ram_gb(),
        disk_gb: free >> 30,
    }
}

/// Run `exe args` as administrator (one UAC prompt) and wait. None: the user said no.
pub fn elevate(exe: &Path, args: &str) -> Option<u32> {
    let (verb, file, params) = (wide("runas"), wide(exe), wide(args));
    let mut info: SHELLEXECUTEINFOW = unsafe { std::mem::zeroed() };
    info.cbSize = std::mem::size_of::<SHELLEXECUTEINFOW>() as u32;
    info.fMask = SEE_MASK_NOCLOSEPROCESS;
    info.lpVerb = verb.as_ptr();
    info.lpFile = file.as_ptr();
    info.lpParameters = params.as_ptr();
    unsafe {
        if ShellExecuteExW(&mut info) == 0 || info.hProcess.is_null() {
            return None;
        }
        WaitForSingleObject(info.hProcess, INFINITE);
        let mut code = 1;
        GetExitCodeProcess(info.hProcess, &mut code);
        CloseHandle(info.hProcess);
        Some(code)
    }
}

/// Keep the PC from going to sleep for as long as this thread lives. The screen may still turn off.
pub fn stay_awake() {
    unsafe { SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED) };
}

const RUN_ONCE: &str = r"HKCU\Software\Microsoft\Windows\CurrentVersion\RunOnce";

/// Continue setup by itself after the next sign-in.
pub fn resume_after_restart(command: &str) -> bool {
    run("reg.exe", &["add", RUN_ONCE, "/v", "RuskinSetup", "/t", "REG_SZ", "/d", command, "/f"]).0
}
