"""Environment diagnostics (``ruskin doctor``) and startup GPU capability checks."""
from __future__ import annotations

import ctypes
import importlib.metadata
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import psutil
import torch

from ._env import cache_dir, env_float
from .planner import read_cgroup_memory_bytes

GiB = 1 << 30
MIN_CC = (7, 5)


def default_compute_dtype(device: int = 0) -> torch.dtype:
    """Return ``torch.bfloat16`` across all supported CUDA GPUs (cc >= 7.5).

    Turing (sm_75) keeps activations/residuals in ``bfloat16`` for full FP32-like exponent range
    (preventing FP16 overflow on deep 397B-class models) while dispatching frozen GEMMs to FP16
    Tensor Cores with FP32 accumulation via ``rowscale16`` (``use_f16=True``).
    """
    return torch.bfloat16


def parse_device(device: str | int = "cuda") -> int:
    """Parse ``--device`` (e.g. '0', 'cuda', 'cuda:1') into a CUDA device index."""
    if isinstance(device, int):
        return device
    s = str(device).strip().lower()
    if s in ("", "cuda"):
        return torch.cuda.current_device() if torch.cuda.is_available() else 0
    if s.startswith("cuda:"):
        return int(s.split(":", 1)[1])
    if s.isdigit():
        return int(s)
    raise ValueError(f"Unsupported --device {device!r}; expected 'cuda', 'cuda:N', or integer index N")


def _cuda_mismatch_hint() -> str:
    """Return an actionable fix if nvidia-smi sees a GPU whose driver CUDA is older than torch.version.cuda."""
    drv, max_cuda, gpu_name = _nvidia_smi_info()
    t_cuda = torch.version.cuda or ""
    if not gpu_name or not max_cuda or not t_cuda:
        return ""
    try:
        d_ver = tuple(int(x) for x in max_cuda.split(".")[:2])
        t_ver = tuple(int(x) for x in t_cuda.split(".")[:2])
    except ValueError:
        return ""
    if d_ver < t_ver:
        return (
            f" Detected {gpu_name} with NVIDIA driver {drv} (max CUDA {max_cuda}), "
            f"but installed PyTorch ({torch.__version__}) was built for CUDA {t_cuda}. "
            "Either update your NVIDIA driver (r580+ for CUDA 13) or install PyTorch for CUDA 12.6: "
            "`uv pip install --index-url https://download.pytorch.org/whl/cu126 'torch==2.14.1+cu126'`."
        )
    return ""


def check_cuda_support(device: int = 0) -> None:
    """Verify CUDA availability and compute capability >= 7.5 with an actionable error message."""
    if not torch.cuda.is_available():
        hint = _cuda_mismatch_hint()
        raise RuntimeError(
            "CUDA GPU not detected (torch.cuda.is_available() is False)."
            f"{hint} "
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


def _nvidia_smi_info() -> tuple[str, str, str]:
    """Return ``(driver_version, max_cuda_version, first_gpu_name)`` from ``nvidia-smi``, or empty strings."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return "", "", ""
    drv = max_cuda = gpu_name = ""
    try:
        res = subprocess.run(
            [smi, "--query-gpu=driver_version,name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5, check=True,
        )
        first = res.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first.split(",", 1)]
        drv = parts[0]
        gpu_name = parts[1] if len(parts) > 1 else ""
    except Exception:
        pass
    try:
        res = subprocess.run([smi], capture_output=True, text=True, timeout=5, check=True)
        m = re.search(r"CUDA Version:\s*([0-9]+\.[0-9]+)", res.stdout)
        if m:
            max_cuda = m.group(1)
    except Exception:
        pass
    return drv, max_cuda, gpu_name


def _nvidia_driver_version() -> str:
    drv, max_cuda, _ = _nvidia_smi_info()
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


def run_doctor(model_path: str = "", device: int = 0) -> str:
    """Collect a comprehensive diagnostic report suitable for pasting into a GitHub issue."""
    lines: list[str] = ["### Ruskin Doctor Report", ""]
    wsl = _is_wsl()
    lines.append(f"- **OS**: {platform.system()} {platform.release()} ({platform.machine()}){' [WSL2]' if wsl else ''}")
    lines.append(f"- **Python**: {sys.version.split()[0]}")
    fla_ver = _pkg_version("flash-linear-attention")
    serve_bin = shutil.which("ruskin-serve")
    lines.append(
        "- **Packages**: "
        f"ruskin={_pkg_version('ruskin')}, torch={_pkg_version('torch')}, triton={_pkg_version('triton')}, "
        f"fla={fla_ver}, transformers={_pkg_version('transformers')}, gguf={_pkg_version('gguf')}, "
        f"safetensors={_pkg_version('safetensors')}, pyarrow={_pkg_version('pyarrow')}, "
        f"ruskin-serve={'installed' if serve_bin else 'not installed'}"
    )

    # GPU
    if torch.cuda.is_available():
        count = torch.cuda.device_count()
        idx = device if 0 <= device < count else 0
        props = torch.cuda.get_device_properties(idx)
        free_b, total_b = torch.cuda.mem_get_info(idx)
        cc = (props.major, props.minor)
        if cc >= (8, 0):
            status = "PASS"
        elif cc >= MIN_CC:
            status = "PASS (Turing FP16 mode; no native BF16/FP8)"
        else:
            status = f"FAIL (requires cc >= {MIN_CC[0]}.{MIN_CC[1]})"
        smem_optin = getattr(props, "shared_memory_per_block_optin", 0)
        smem_str = f", smem_optin {smem_optin // 1024} KiB" if smem_optin else ""
        caps = []
        if cc >= (8, 0):
            caps.append("BF16")
        if cc >= (8, 9):
            caps.append("FP8")
        cap_str = f", native {'/'.join(caps)}" if caps else ""
        lines.append(
            f"- **GPU [{idx}/{count}]**: {props.name} — {free_b / GiB:.1f}/{total_b / GiB:.1f} GiB free/total, "
            f"cc {props.major}.{props.minor}{smem_str}{cap_str} [{status}]"
        )
        lines.append(f"- **CUDA / Driver**: torch CUDA {torch.version.cuda or 'none'}, driver {_nvidia_driver_version()}")
    else:
        lines.append("- **GPU**: FAIL — no CUDA device detected (`torch.cuda.is_available() == False`)")
        lines.append(f"- **CUDA / Driver**: torch CUDA {torch.version.cuda or 'none'}, driver {_nvidia_driver_version()}")
        hint = _cuda_mismatch_hint()
        if hint:
            lines.append(f"- **CUDA Fix**:{hint}")

    # RAM & cgroup
    vm = psutil.virtual_memory()
    cg_limit, cg_used = read_cgroup_memory_bytes()
    if cg_limit is not None:
        cg_avail = max(0, cg_limit - (cg_used or 0))
        lines.append(
            f"- **RAM**: host {vm.available / GiB:.1f}/{vm.total / GiB:.1f} GiB | "
            f"cgroup limit {cg_limit / GiB:.1f} GiB (est avail {cg_avail / GiB:.1f} GiB)"
        )
    else:
        lines.append(f"- **RAM**: {vm.available / GiB:.1f}/{vm.total / GiB:.1f} GiB available/total (no cgroup limit)")
    env_ram = env_float("MAX_RAM_GB", 0.0)
    env_vram = env_float("MAX_VRAM_GB", 0.0)
    if env_ram > 0 or env_vram > 0:
        caps = []
        if env_ram > 0:
            caps.append(f"RUSKIN_MAX_RAM_GB={env_ram:g} GiB")
        if env_vram > 0:
            caps.append(f"RUSKIN_MAX_VRAM_GB={env_vram:g} GiB")
        lines.append(f"- **Env Caps**: {', '.join(caps)}")

    # Compiler & io_uring
    gcc_ok, gcc_msg = _check_gcc()
    lines.append(f"- **gcc**: {'PASS' if gcc_ok else 'WARN'} — {gcc_msg}")
    hdr_ok, hdr_msg = _check_io_uring_header()
    lines.append(f"- **linux/io_uring.h**: {'PASS' if hdr_ok else 'WARN'} — {hdr_msg}")
    ur_ok, ur_msg = _check_io_uring_syscall()
    lines.append(f"- **io_uring syscall**: {'PASS' if ur_ok else 'WARN'} — {ur_msg}")

    # Cache dir writability
    cdir = cache_dir()
    try:
        cdir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=cdir, prefix=".doctor_", delete=True):
            pass
        lines.append(f"- **Cache dir**: PASS — {cdir} (writable)")
    except OSError as exc:
        lines.append(f"- **Cache dir**: WARN — {cdir} not writable ({exc.strerror}); set `RUSKIN_CACHE_DIR` or `XDG_CACHE_HOME`")

    # Filesystem O_DIRECT and free disk space
    probe_dir = Path(model_path).expanduser().resolve() if model_path else Path.cwd()
    if probe_dir.is_file():
        probe_dir = probe_dir.parent
    if not probe_dir.exists():
        probe_dir = Path.cwd()
    od_ok, od_msg = _check_o_direct(probe_dir)
    lines.append(f"- **O_DIRECT**: {'PASS' if od_ok else 'WARN'} — {od_msg}")
    usage = shutil.disk_usage(probe_dir)
    lines.append(f"- **Disk ({probe_dir})**: {usage.free / GiB:.1f} GiB free / {usage.total / GiB:.1f} GiB total")

    if wsl:
        lines.append("")
        lines.append(
            "> **WSL2 note**: WSL2 defaults to 50% host RAM (`%USERPROFILE%\\.wslconfig` on Windows can raise `memory=`), "
            "keep GGUF models on the Linux ext4 filesystem (`~/models`) rather than `/mnt/c` or `/mnt/d` for full NVMe speed, "
            "`cudaHostRegister` on mmapped GGUFs may fall back to unpinned page-cache streaming, and NVMe `/sys` telemetry is unavailable."
        )

    return "\n".join(lines)
