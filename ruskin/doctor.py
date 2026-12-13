"""Environment diagnostics (``ruskin doctor``) and startup GPU capability checks."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Any

import psutil

from ._env import cache_dir, env_float, read_cgroup_memory_bytes
from ._ui import Style

GiB = 1 << 30
MIN_CC = (7, 5)


def __getattr__(name: str) -> Any:
    """Lazily expose ``torch`` on this module so ``ruskin doctor`` avoids importing PyTorch when unneeded."""
    if name == "torch":
        import torch as _torch

        globals()["torch"] = _torch
        return _torch
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _get_torch():
    mod = globals().get("torch")
    if mod is None:
        import torch as _torch

        globals()["torch"] = _torch
        mod = _torch
    return mod


def cuda_available_quiet() -> tuple[bool, str]:
    """Return ``(torch.cuda.is_available(), captured_warning_message)``.

    Captures PyTorch's raw ``UserWarning`` (e.g. driver-too-old or init failures) so CLI
    commands can present a clean, actionable message instead of raw site-packages noise,
    while never silently hiding real CUDA initialization errors.
    """
    torch = _get_torch()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        avail = bool(torch.cuda.is_available())
    msgs: list[str] = []
    for w in caught:
        txt = str(w.message).strip()
        if txt and ("cuda" in txt.lower() or "nvidia" in txt.lower() or "driver" in txt.lower()):
            # Strip PyTorch's internal C++ trigger suffix for readability.
            txt = re.sub(r"\s*\(Triggered internally at [^)]+\)\s*$", "", txt).strip()
            if txt not in msgs:
                msgs.append(txt)
    return avail, " ".join(msgs)


def default_compute_dtype(device: int = 0):
    """Return ``torch.bfloat16`` across all supported CUDA GPUs (cc >= 7.5).

    Turing (sm_75) keeps activations/residuals in ``bfloat16`` for full FP32-like exponent range
    (preventing FP16 overflow on deep 397B-class models) while dispatching frozen GEMMs to FP16
    Tensor Cores with FP32 accumulation via ``rowscale16`` (``use_f16=True``).
    """
    return _get_torch().bfloat16


def parse_device(device: str | int = "cuda") -> int:
    """Parse ``--device`` (e.g. '0', 'cuda', 'cuda:1') into a CUDA device index."""
    if isinstance(device, int):
        return device
    s = str(device).strip().lower()
    if s in ("", "cuda"):
        if "torch" in globals():
            avail, _ = cuda_available_quiet()
            if avail:
                return _get_torch().cuda.current_device()
        return 0
    if s.startswith("cuda:"):
        return int(s.split(":", 1)[1])
    if s.isdigit():
        return int(s)
    raise ValueError(f"Unsupported --device {device!r}; expected 'cuda', 'cuda:N', or integer index N")


def _libcuda_max_cuda() -> str:
    """Query max supported CUDA version from ``libcuda.so.1`` in <1 ms (e.g. ``12070`` -> ``'12.7'``)."""
    for libname in ("libcuda.so.1", "libcuda.so"):
        try:
            lib = ctypes.CDLL(libname)
            ver = ctypes.c_int(0)
            if lib.cuDriverGetVersion(ctypes.byref(ver)) == 0 and ver.value > 0:
                major = ver.value // 1000
                minor = (ver.value % 1000) // 10
                return f"{major}.{minor}"
        except Exception:
            continue
    return ""


def _parse_torch_cuda_from_version(ver_str: str) -> str:
    """Extract CUDA major.minor from a PyTorch version string like ``'2.15.0+cu132'`` -> ``'13.2'``."""
    m = re.search(r"\+cu(\d{2})(\d)", ver_str)
    if m:
        return f"{int(m.group(1))}.{int(m.group(2))}"
    return ""


def _parse_ver_tuple(ver: str) -> tuple[int, int] | None:
    try:
        parts = ver.split(".")
        return (int(parts[0]), int(parts[1]))
    except (ValueError, IndexError):
        return None


def _cuda_mismatch_hint(
    smi_info: tuple[str, str, str] | None = None,
    *,
    torch_version: str | None = None,
    torch_cuda: str | None = None,
) -> str:
    """Return an actionable fix if nvidia-smi sees a GPU whose driver CUDA is older than torch's CUDA."""
    drv, max_cuda, gpu_name = _nvidia_smi_info() if smi_info is None else smi_info
    if torch_cuda is None:
        torch = _get_torch()
        t_cuda = torch.version.cuda or ""
        t_ver_str = torch.__version__
    else:
        t_cuda = torch_cuda
        t_ver_str = torch_version or _pkg_version("torch")
    if not gpu_name or not max_cuda or not t_cuda:
        return ""
    d_ver = _parse_ver_tuple(max_cuda)
    t_ver = _parse_ver_tuple(t_cuda)
    if d_ver is None or t_ver is None:
        return ""
    if d_ver < t_ver:
        return (
            f" Detected {gpu_name} with NVIDIA driver {drv} (max CUDA {max_cuda}), "
            f"but installed PyTorch ({t_ver_str}) was built for CUDA {t_cuda}. "
            "Either update your NVIDIA driver (r580+ for CUDA 13) or install PyTorch for CUDA 12.6: "
            "`uv pip install --index-url https://download.pytorch.org/whl/cu126 'torch==2.14.1+cu126'`."
        )
    return ""


def check_cuda_support(device: int = 0) -> None:
    """Verify CUDA availability and compute capability >= 7.5 with an actionable error message."""
    torch = _get_torch()
    avail, warn_msg = cuda_available_quiet()
    if not avail:
        hint = _cuda_mismatch_hint()
        extra = hint if hint else (f" {warn_msg}" if warn_msg else "")
        raise RuntimeError(
            "CUDA GPU not detected (torch.cuda.is_available() is False)."
            f"{extra} "
            "ruskin requires an NVIDIA Linux GPU with compute capability >= 7.5 (Turing / Ampere / Ada / Hopper / Blackwell). "
            "Run `ruskin doctor` to inspect your environment."
        )
    count = torch.cuda.device_count()
    if device < 0 or device >= count:
        raise RuntimeError(f"Requested CUDA device {device}, but only {count} CUDA device(s) are visible.")
    props = torch.cuda.get_device_properties(device)
    cc = (props.major, props.minor)
    if cc < MIN_CC:
        raise RuntimeError(
            f"Unsupported GPU: {props.name} (compute capability {props.major}.{props.minor}). "
            f"ruskin requires NVIDIA compute capability >= {MIN_CC[0]}.{MIN_CC[1]} "
            "(Turing T4 / RTX 20xx in FP16 mode, Ampere RTX 30xx / A100, Ada RTX 40xx / L4 / L40, Hopper H100, or Blackwell RTX 50xx / B200)."
        )


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def _is_wsl() -> bool:
    try:
        return "microsoft" in Path("/proc/version").read_text().lower()
    except OSError:
        return False


def _is_wsl_windows_mount(path: Path) -> bool:
    """Return True if ``path`` lives on a Windows DrvFs mount like ``/mnt/c/...``."""
    return bool(re.match(r"^/mnt/[a-zA-Z](/|$)", str(path)))


def _nvidia_smi_info() -> tuple[str, str, str]:
    """Return ``(driver_version, max_cuda_version, first_gpu_name)`` using at most one ``nvidia-smi`` call."""
    max_cuda = _libcuda_max_cuda()
    smi = shutil.which("nvidia-smi")
    if not smi:
        return "", max_cuda, ""
    drv = gpu_name = ""
    try:
        res = subprocess.run(
            [smi, "--query-gpu=driver_version,name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5, check=True,
        )
        lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
        if lines:
            parts = [p.strip() for p in lines[0].split(",", 1)]
            drv = parts[0]
            gpu_name = parts[1] if len(parts) > 1 else ""
    except Exception:
        pass
    if not max_cuda:
        try:
            res = subprocess.run([smi], capture_output=True, text=True, timeout=5, check=True)
            m = re.search(r"CUDA Version:\s*([0-9]+\.[0-9]+)", res.stdout)
            if m:
                max_cuda = m.group(1)
        except Exception:
            pass
    return drv, max_cuda, gpu_name


def _nvidia_driver_version(smi_info: tuple[str, str, str] | None = None) -> str:
    drv, max_cuda, _ = _nvidia_smi_info() if smi_info is None else smi_info
    if not drv:
        return "nvidia-smi not found"
    return f"{drv} (max CUDA {max_cuda})" if max_cuda else drv


def _check_gcc() -> tuple[bool, str]:
    gcc = shutil.which("gcc")
    if not gcc:
        return False, "not found (will use slower Python pread/copy fallbacks)"
    try:
        res = subprocess.run([gcc, "--version"], capture_output=True, text=True, timeout=5, check=True)
        return True, res.stdout.splitlines()[0]
    except Exception as exc:
        return False, f"error ({exc})"


def _check_io_uring_header() -> tuple[bool, str]:
    for p in ("/usr/include/linux/io_uring.h", "/usr/include/x86_64-linux-gnu/linux/io_uring.h",
              "/usr/include/aarch64-linux-gnu/linux/io_uring.h"):
        if os.path.exists(p):
            return True, p
    return False, "linux/io_uring.h not found (install linux-libc-dev / kernel-headers)"


def _check_io_uring_syscall() -> tuple[bool, str]:
    # Probe __NR_io_uring_setup (425 on x86_64/arm64) with invalid 0 entries:
    # EINVAL (22) means syscall is allowed; ENOSYS (38) or EPERM/EACCES (1/13) means blocked/unavailable.
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        nr = 425  # __NR_io_uring_setup on x86_64 and aarch64
        buf = (ctypes.c_byte * 120)()
        ctypes.set_errno(0)
        ret = libc.syscall(nr, 0, ctypes.byref(buf))
        err = ctypes.get_errno()
        if ret >= 0:
            os.close(ret)
            return True, "allowed"
        if err == 22:  # EINVAL -> kernel accepted syscall and validated args
            return True, "allowed"
        if err in (1, 13):
            return False, f"blocked by seccomp/container (errno={err}: {os.strerror(err)}; will fall back to pread)"
        return False, f"unavailable (errno={err}: {os.strerror(err)}; will fall back to pread)"
    except Exception as exc:
        return False, f"probe failed ({exc})"


def _check_o_direct(target_dir: Path) -> tuple[bool, str]:
    o_direct = getattr(os, "O_DIRECT", 0)
    if not o_direct:
        return False, "O_DIRECT not defined on this OS"
    test_file = target_dir / f".ruskin_odirect_probe_{os.getpid()}"
    try:
        fd = os.open(str(test_file), os.O_CREAT | os.O_RDWR | o_direct, 0o600)
        try:
            os.close(fd)
        finally:
            try:
                test_file.unlink()
            except OSError:
                pass
        return True, f"supported on {target_dir}"
    except OSError as exc:
        try:
            if test_file.exists():
                test_file.unlink()
        except OSError:
            pass
        return False, f"not supported on {target_dir} ({exc.strerror}; will fall back to buffered I/O)"


def collect_doctor_data(model_path: str = "", device: int = 0) -> dict[str, Any]:
    """Collect structured diagnostic information quickly (concurrent subprocesses, lazy torch)."""
    wsl = _is_wsl()
    model_missing = ""
    if model_path:
        mp = Path(model_path).expanduser()
        if not mp.exists():
            model_missing = str(mp)
            probe_dir = Path.cwd()
        else:
            probe_dir = mp.resolve()
            if probe_dir.is_file():
                probe_dir = probe_dir.parent
    else:
        probe_dir = Path.cwd()
    if not probe_dir.exists():
        probe_dir = Path.cwd()

    # Check if we can detect a clear driver/torch CUDA mismatch without paying torch's import cost.
    torch_dist_ver = _pkg_version("torch")
    meta_torch_cuda = _parse_torch_cuda_from_version(torch_dist_ver)
    libcuda_ver = _libcuda_max_cuda()
    d_ver = _parse_ver_tuple(libcuda_ver) if libcuda_ver else None
    t_ver = _parse_ver_tuple(meta_torch_cuda) if meta_torch_cuda else None
    fast_mismatch = bool(d_ver and t_ver and d_ver < t_ver and "torch" not in globals())

    # Run slow external probes concurrently (nvidia-smi, gcc, and torch import when needed).
    with ThreadPoolExecutor(max_workers=3) as pool:
        f_smi = pool.submit(_nvidia_smi_info)
        f_gcc = pool.submit(_check_gcc)
        f_torch = None if fast_mismatch else pool.submit(cuda_available_quiet)

        # Fast local probes on main thread while subprocesses / torch import run
        sibling_serve = Path(sys.executable).parent / "ruskin-serve"
        serve_found = sibling_serve.is_file() or bool(shutil.which("ruskin-serve"))
        ruskinfer_ver = _pkg_version("ruskinfer")
        serve_status = (
            f"installed (ruskinfer {ruskinfer_ver})" if (serve_found and ruskinfer_ver != "not installed")
            else ("installed" if serve_found else "not installed")
        )
        pkgs = {
            "ruskin": _pkg_version("ruskin"),
            "torch": torch_dist_ver,
            "triton": _pkg_version("triton"),
            "fla": _pkg_version("flash-linear-attention"),
            "transformers": _pkg_version("transformers"),
            "gguf": _pkg_version("gguf"),
            "safetensors": _pkg_version("safetensors"),
            "pyarrow": _pkg_version("pyarrow"),
            "ruskin-serve": serve_status,
        }
        vm = psutil.virtual_memory()
        cg_limit, cg_used = read_cgroup_memory_bytes()
        hdr_ok, hdr_msg = _check_io_uring_header()
        ur_ok, ur_msg = _check_io_uring_syscall()
        od_ok, od_msg = _check_o_direct(probe_dir)
        usage = shutil.disk_usage(probe_dir)

        cdir = cache_dir()
        cache_ok = True
        cache_msg = f"{cdir} (writable)"
        try:
            cdir.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=cdir, prefix=".doctor_", delete=True):
                pass
        except OSError as exc:
            cache_ok = False
            cache_msg = f"{cdir} not writable ({exc.strerror}); set RUSKIN_CACHE_DIR or XDG_CACHE_HOME"

        smi_info = f_smi.result()
        gcc_ok, gcc_msg = f_gcc.result()
        if f_torch is not None:
            cuda_ok, cuda_warn = f_torch.result()
        else:
            cuda_ok, cuda_warn = False, ""

    driver_str = _nvidia_driver_version(smi_info)
    if fast_mismatch:
        torch_cuda = meta_torch_cuda
        torch_ver = torch_dist_ver
    else:
        torch = _get_torch()
        torch_cuda = torch.version.cuda or "none"
        torch_ver = torch.__version__

    gpu_info: dict[str, Any] = {
        "available": cuda_ok,
        "torch_cuda": torch_cuda,
        "driver": driver_str,
        "driver_version": smi_info[0],
        "driver_max_cuda": smi_info[1],
        "detected_name": smi_info[2],
    }
    if cuda_ok:
        torch = _get_torch()
        count = torch.cuda.device_count()
        idx = device if 0 <= device < count else 0
        props = torch.cuda.get_device_properties(idx)
        free_b, total_b = torch.cuda.mem_get_info(idx)
        cc = (props.major, props.minor)
        if cc >= (8, 0):
            gpu_status, gpu_note = "ok", ""
        elif cc >= MIN_CC:
            gpu_status, gpu_note = "ok", "Turing FP16 mode; no native BF16/FP8"
        else:
            gpu_status, gpu_note = "fail", f"requires cc >= {MIN_CC[0]}.{MIN_CC[1]}"
        caps = []
        if cc >= (8, 0):
            caps.append("BF16")
        if cc >= (8, 9):
            caps.append("FP8")
        gpu_info.update({
            "index": idx,
            "count": count,
            "name": props.name,
            "vram_free_gb": round(free_b / GiB, 2),
            "vram_total_gb": round(total_b / GiB, 2),
            "cc": f"{props.major}.{props.minor}",
            "smem_optin_kib": getattr(props, "shared_memory_per_block_optin", 0) // 1024,
            "caps": caps,
            "status": gpu_status,
            "note": gpu_note,
        })
    else:
        hint = _cuda_mismatch_hint(smi_info, torch_version=torch_ver, torch_cuda=torch_cuda).strip()
        gpu_info.update({
            "status": "fail",
            "fix": hint,
            "warning": cuda_warn,
        })

    env_ram = env_float("MAX_RAM_GB", 0.0)
    env_vram = env_float("MAX_VRAM_GB", 0.0)

    return {
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "wsl": wsl,
        "wsl_windows_mount": wsl and _is_wsl_windows_mount(probe_dir),
        "python": sys.version.split()[0],
        "packages": pkgs,
        "gpu": gpu_info,
        "ram": {
            "available_gb": round(vm.available / GiB, 2),
            "total_gb": round(vm.total / GiB, 2),
            "cgroup_limit_gb": round(cg_limit / GiB, 2) if cg_limit is not None else None,
            "cgroup_avail_gb": round(max(0, cg_limit - (cg_used or 0)) / GiB, 2) if cg_limit is not None else None,
        },
        "env_caps": {
            "max_ram_gb": env_ram if env_ram > 0 else None,
            "max_vram_gb": env_vram if env_vram > 0 else None,
        },
        "gcc": {"ok": gcc_ok, "detail": gcc_msg},
        "io_uring_header": {"ok": hdr_ok, "detail": hdr_msg},
        "io_uring_syscall": {"ok": ur_ok, "detail": ur_msg},
        "cache_dir": {"ok": cache_ok, "path": str(cdir), "detail": cache_msg},
        "o_direct": {"ok": od_ok, "detail": od_msg},
        "disk": {
            "path": str(probe_dir),
            "free_gb": round(usage.free / GiB, 2),
            "total_gb": round(usage.total / GiB, 2),
        },
        "model_missing": model_missing,
    }


def format_doctor_terminal(data: dict[str, Any], *, verbose: bool = False, color: bool | None = None) -> str:
    """Format diagnostic data for human reading in a terminal."""
    st = Style(color=color)
    pkgs = data["packages"]
    gpu = data["gpu"]
    ram = data["ram"]
    disk = data["disk"]
    wsl = data["wsl"]

    header_ver = f" v{pkgs['ruskin']}" if pkgs["ruskin"] != "not installed" else ""
    lines: list[str] = [st.bold(f"Ruskin Doctor Report{header_ver}"), ""]

    # GPU & CUDA
    lines.append(st.section("GPU & CUDA"))
    if gpu["available"]:
        parts = [
            f"{gpu['name']} ({gpu['vram_free_gb']:.1f}/{gpu['vram_total_gb']:.1f} GiB free)",
            f"cc {gpu['cc']}",
        ]
        if gpu.get("caps"):
            parts.append("/".join(gpu["caps"]))
        if verbose and gpu.get("smem_optin_kib"):
            parts.append(f"smem {gpu['smem_optin_kib']} KiB")
        val = " · ".join(parts)
        if gpu.get("note"):
            val += f" ({gpu['note']})"
        label = f"GPU [{gpu['index']}/{gpu['count']}]" if gpu["count"] > 1 else "GPU"
        lines.append(st.kv(label, val, status=gpu["status"]))
        lines.append(st.kv("CUDA / Driver", f"PyTorch CUDA {gpu['torch_cuda']} · driver {gpu['driver']}", status="ok"))
    else:
        lines.append(st.kv("GPU", st.red("no CUDA device available"), status="fail"))
        lines.append(st.kv("CUDA / Driver", f"PyTorch CUDA {gpu['torch_cuda']} · driver {gpu['driver']}", status="warn"))
        if gpu.get("fix"):
            lines.append("")
            lines.append(st.hint("Fix:", gpu["fix"]))
        elif gpu.get("warning"):
            lines.append("")
            lines.append(st.hint("CUDA detail:", gpu["warning"]))

    # System & Storage
    lines.append("")
    lines.append(st.section("System & Storage"))
    os_str = f"{data['os']} [WSL2]" if wsl else data["os"]
    lines.append(st.kv("OS", os_str, status="info"))
    lines.append(st.kv("Python", data["python"], status="info"))
    if ram["cgroup_limit_gb"] is not None:
        ram_str = (
            f"{ram['cgroup_avail_gb']:.1f}/{ram['cgroup_limit_gb']:.1f} GiB cgroup "
            f"(host {ram['available_gb']:.1f}/{ram['total_gb']:.1f} GiB)"
        )
    else:
        ram_str = f"{ram['available_gb']:.1f}/{ram['total_gb']:.1f} GiB available"
    lines.append(st.kv("RAM", ram_str, status="ok"))

    caps = data["env_caps"]
    if caps["max_ram_gb"] or caps["max_vram_gb"]:
        cap_parts = []
        if caps["max_ram_gb"]:
            cap_parts.append(f"RUSKIN_MAX_RAM_GB={caps['max_ram_gb']:g} GiB")
        if caps["max_vram_gb"]:
            cap_parts.append(f"RUSKIN_MAX_VRAM_GB={caps['max_vram_gb']:g} GiB")
        lines.append(st.kv("Env Caps", ", ".join(cap_parts), status="info"))

    lines.append(st.kv("gcc", data["gcc"]["detail"], status="ok" if data["gcc"]["ok"] else "warn"))
    ur_both_ok = data["io_uring_header"]["ok"] and data["io_uring_syscall"]["ok"]
    if ur_both_ok and not verbose:
        lines.append(st.kv("io_uring", "header & syscall available", status="ok"))
    else:
        lines.append(st.kv("io_uring.h", data["io_uring_header"]["detail"], status="ok" if data["io_uring_header"]["ok"] else "warn"))
        lines.append(st.kv("io_uring", data["io_uring_syscall"]["detail"], status="ok" if data["io_uring_syscall"]["ok"] else "warn"))
    lines.append(st.kv("O_DIRECT", data["o_direct"]["detail"], status="ok" if data["o_direct"]["ok"] else "warn"))
    lines.append(st.kv("Cache dir", data["cache_dir"]["detail"], status="ok" if data["cache_dir"]["ok"] else "warn"))
    lines.append(st.kv("Disk", f"{disk['free_gb']:.1f} GiB free / {disk['total_gb']:.1f} GiB total ({disk['path']})", status="ok"))
    if data.get("model_missing"):
        lines.append(st.kv("Model", f"not found: {data['model_missing']} (checked cwd for disk/O_DIRECT)", status="warn"))

    # Packages
    lines.append("")
    lines.append(st.section("Packages"))
    core_keys = ("torch", "triton", "fla", "transformers", "gguf")
    extra_keys = ("safetensors", "pyarrow")
    core_str = ", ".join(f"{k} {pkgs[k]}" for k in core_keys)
    lines.append(st.kv("Core", core_str, status="info"))
    if verbose:
        extra_str = ", ".join(f"{k} {pkgs[k]}" for k in extra_keys)
        lines.append(st.kv("Extra", extra_str, status="info"))
    serve_val = pkgs["ruskin-serve"]
    serve_ok = serve_val.startswith("installed")
    serve_str = serve_val if serve_ok else st.dim("not installed (optional — for `ruskin serve`)")
    lines.append(st.kv("ruskin-serve", serve_str, status="ok" if serve_ok else "info"))

    # Contextual, low-noise WSL2 tip
    if wsl:
        lines.append("")
        if data["wsl_windows_mount"]:
            lines.append(
                st.hint(
                    "WSL2 tip:",
                    f"{disk['path']} is on a Windows mount; storing GGUFs on the Linux filesystem (e.g. ~/models) gives full NVMe speed.",
                )
            )
        else:
            lines.append(
                st.hint(
                    "WSL2:",
                    "Using the Linux filesystem (fast I/O). If you need more RAM (WSL2 defaults to 50% host RAM), adjust `memory=` in %USERPROFILE%\\.wslconfig.",
                )
            )
        if verbose:
            lines.append(
                st.kv("WSL2 details", "cudaHostRegister on mmapped GGUFs may use page-cache streaming; NVMe /sys telemetry is unavailable", status="info")
            )

    return "\n".join(lines)


def format_doctor_markdown(data: dict[str, Any]) -> str:
    """Format diagnostic data as GitHub-issue-ready Markdown (``ruskin doctor --markdown``)."""
    pkgs = data["packages"]
    gpu = data["gpu"]
    ram = data["ram"]
    disk = data["disk"]
    wsl = data["wsl"]

    lines: list[str] = ["### Ruskin Doctor Report", ""]
    lines.append(f"- **OS**: {data['os']}{' [WSL2]' if wsl else ''}")
    lines.append(f"- **Python**: {data['python']}")
    lines.append(
        "- **Packages**: "
        + ", ".join(f"{k}={v}" for k, v in pkgs.items())
    )
    if gpu["available"]:
        status = "PASS" if gpu["status"] == "ok" else "FAIL"
        if gpu.get("note"):
            status = f"{status} ({gpu['note']})"
        smem_str = f", smem_optin {gpu['smem_optin_kib']} KiB" if gpu.get("smem_optin_kib") else ""
        cap_str = f", native {'/'.join(gpu['caps'])}" if gpu.get("caps") else ""
        lines.append(
            f"- **GPU [{gpu['index']}/{gpu['count']}]**: {gpu['name']} — "
            f"{gpu['vram_free_gb']:.1f}/{gpu['vram_total_gb']:.1f} GiB free/total, "
            f"cc {gpu['cc']}{smem_str}{cap_str} [{status}]"
        )
        lines.append(f"- **CUDA / Driver**: torch CUDA {gpu['torch_cuda']}, driver {gpu['driver']}")
    else:
        lines.append("- **GPU**: FAIL — no CUDA device detected (`torch.cuda.is_available() == False`)")
        lines.append(f"- **CUDA / Driver**: torch CUDA {gpu['torch_cuda']}, driver {gpu['driver']}")
        if gpu.get("fix"):
            lines.append(f"- **CUDA Fix**: {gpu['fix']}")
        elif gpu.get("warning"):
            lines.append(f"- **CUDA Warning**: {gpu['warning']}")

    if ram["cgroup_limit_gb"] is not None:
        lines.append(
            f"- **RAM**: host {ram['available_gb']:.1f}/{ram['total_gb']:.1f} GiB | "
            f"cgroup limit {ram['cgroup_limit_gb']:.1f} GiB (est avail {ram['cgroup_avail_gb']:.1f} GiB)"
        )
    else:
        lines.append(f"- **RAM**: {ram['available_gb']:.1f}/{ram['total_gb']:.1f} GiB available/total (no cgroup limit)")
    caps = data["env_caps"]
    if caps["max_ram_gb"] or caps["max_vram_gb"]:
        cap_parts = []
        if caps["max_ram_gb"]:
            cap_parts.append(f"RUSKIN_MAX_RAM_GB={caps['max_ram_gb']:g} GiB")
        if caps["max_vram_gb"]:
            cap_parts.append(f"RUSKIN_MAX_VRAM_GB={caps['max_vram_gb']:g} GiB")
        lines.append(f"- **Env Caps**: {', '.join(cap_parts)}")

    lines.append(f"- **gcc**: {'PASS' if data['gcc']['ok'] else 'WARN'} — {data['gcc']['detail']}")
    lines.append(f"- **linux/io_uring.h**: {'PASS' if data['io_uring_header']['ok'] else 'WARN'} — {data['io_uring_header']['detail']}")
    lines.append(f"- **io_uring syscall**: {'PASS' if data['io_uring_syscall']['ok'] else 'WARN'} — {data['io_uring_syscall']['detail']}")
    lines.append(f"- **Cache dir**: {'PASS' if data['cache_dir']['ok'] else 'WARN'} — {data['cache_dir']['detail']}")
    lines.append(f"- **O_DIRECT**: {'PASS' if data['o_direct']['ok'] else 'WARN'} — {data['o_direct']['detail']}")
    lines.append(f"- **Disk ({disk['path']})**: {disk['free_gb']:.1f} GiB free / {disk['total_gb']:.1f} GiB total")
    return "\n".join(lines)


def run_doctor(
    model_path: str = "",
    device: int = 0,
    *,
    markdown: bool = False,
    as_json: bool = False,
    verbose: bool = False,
    color: bool | None = None,
) -> str:
    """Collect and format a diagnostic report for ``ruskin doctor``."""
    data = collect_doctor_data(model_path=model_path, device=device)
    if as_json:
        return json.dumps(data, indent=2)
    if markdown:
        return format_doctor_markdown(data)
    return format_doctor_terminal(data, verbose=verbose, color=color)
