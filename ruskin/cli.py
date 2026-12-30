"""Public CLI entry point for ``ruskin``: ``ruskin plan | train | export | sample | serve | bench | doctor | push``."""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

# Must be set before importing torch so CUDA caching allocator enables expandable segments.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

from . import __version__
from ._env import resolve_preset


def _cmd_plan(args) -> None:
    from dataclasses import asdict, replace

    from ._ui import Style
    from .disk_probe import with_model_disk
    from .doctor import parse_device
    from .gguf_file import GGUFModel
    from .hf_hub import resolve_model_path
    from .parallel import parse_devices
    from .planner import auto_plan, detect_hardware, format_gpu_plans, format_plan_summary, inspect_gguf, plan_gpus

    dev_idx = parse_device(args.device)
    model_path = resolve_model_path(args.model)
    g = GGUFModel(model_path)
    hw = detect_hardware(dev_idx)
    layers = list(range(args.layers)) if args.layers else None
    hw = with_model_disk(hw, g, layers)
    fp = inspect_gguf(g, layers)
    presets = ("standard", "fast") if args.preset == "all" else (args.preset,)
    from .precision import load_probe, probe_key
    plans = [
        auto_plan(fp, hw, preset=p, max_ram_gb=args.max_ram_gb, max_vram_gb=args.max_vram_gb,
                  tokens_per_step=args.tokens_per_step, rank=args.rank, expert_lora_k=args.expert_lora_k,
                  f16_probe=load_probe(probe_key(model_path, p)))
        for p in presets
    ]
    hws, gpu_plans = [], {}
    if args.devices and len(devs := parse_devices(args.devices)) > 1:
        hws = [replace(with_model_disk(detect_hardware(d), g, layers), ram_available_gb=hw.ram_available_gb) for d in devs]
        gpu_plans = {p: plan_gpus(fp, hws, preset=p, max_ram_gb=args.max_ram_gb, max_vram_gb=[args.max_vram_gb] * len(devs),
                                  tokens_per_step=args.tokens_per_step, rank=args.rank, expert_lora_k=args.expert_lora_k,
                                  f16_probe=load_probe(probe_key(model_path, p))) for p in presets}
    if args.json:
        out = {
            "hardware": hw.__dict__,
            "model": fp.__dict__,
            "plans": {p: pl.to_dict() for p, pl in zip(presets, plans)},
        }
        if gpu_plans:
            out["multi_gpu"] = {"hardware": [h.__dict__ for h in hws], "plans": {p: asdict(gp) for p, gp in gpu_plans.items()}}
        print(json.dumps(out, indent=2))
        return
    print(format_plan_summary(fp, hw, plans))
    for p, gp in gpu_plans.items():
        print(f"\n[{p}] {format_gpu_plans(gp, hws, fp)}")
    st = Style()
    chosen_preset = "standard" if args.preset == "all" else args.preset
    print()
    print(st.hint("Next:", f"ruskin train --model {args.model} --data <dataset.jsonl> --preset {chosen_preset} --out runs/my_run"))


def _cmd_train(args) -> None:
    from .trainer import TrainConfig, run_train

    if args.prefix_cache_layer:
        from ._ui import Style

        print(
            Style(stream=sys.stderr).hint(
                "Experimental:",
                "--prefix-cache-layer freezes layers below N and is not a recommended setting: in our tests it "
                "reached higher eval loss than full-depth '--preset fast' for the same wall-clock time.",
            ),
            file=sys.stderr,
        )
    cfg = TrainConfig(
        model=args.model,
        data=args.data,
        out=args.out,
        eval_data=args.eval_data,
        preset=args.preset,
        thinking=args.thinking,
        layers=args.layers,
        steps=args.steps,
        epochs=args.epochs,
        examples=args.examples,
        tokens_per_step=args.tokens_per_step,
        max_step_tokens=args.max_step_tokens,
        tokens_per_micro=args.tokens_per_micro,
        max_examples=args.max_examples,
        max_len=args.max_len,
        loss_on=args.loss_on,
        truncate=args.truncate,
        lr=args.lr,
        warmup=args.warmup,
        rank=args.rank,
        alpha=args.alpha,
        token_mean=args.token_mean,
        micro_cost=args.micro_cost,
        device=args.device,
        devices=args.devices,
        max_ram_gb=args.max_ram_gb,
        max_vram_gb=args.max_vram_gb,
        slots=args.slots,
        reserve_gb=args.reserve_gb,
        dense_offload=args.dense_offload,
        host_cache_gb=args.host_cache_gb,
        pin_gguf=args.pin_gguf,
        opt_cpu=args.opt_cpu,
        use_f16=args.f16,
        act_device=args.act_device,
        act_quant=args.act_quant,
        recompute_mids=args.recompute_mids,
        moe_chunk=args.moe_chunk,
        disk_threads=args.disk_threads,
        expert_lora_k=args.expert_lora_k,
        expert_lora_rank=args.expert_lora_rank,
        expert_lora_select=args.expert_lora_select,
        profile_n=args.profile_n,
        expert_lora_from=args.expert_lora_from,
        routing_from=args.routing_from,
        bwd_topk_mass=args.bwd_topk_mass,
        fwd_topm=args.fwd_topm,
        train_topk=args.train_topk,
        sel_bp=args.sel_bp,
        sel_mode=args.sel_mode,
        prefix_cache_layer=args.prefix_cache_layer,
        prefix_cache_dir=args.prefix_cache_dir,
        time_budget_min=args.time_budget_min,
        eval_every=args.eval_every,
        eval_n=args.eval_n,
        save_every=args.save_every,
        ckpt_every=args.ckpt_every,
        resume=args.resume,
        force=args.force,
        auto_export=args.auto_export,
        init_lora=args.init_lora,
        seed=args.seed,
        wandb_project=args.wandb_project,
    )
    run_train(cfg)


def _cmd_export(args) -> None:
    if args.format == "peft":
        from .export_peft import export_peft_lora

        if args.sparse_experts:
            raise SystemExit("--sparse-experts applies to --format gguf only")
        export_peft_lora(
            args.run,
            gguf_path=args.model,
            out_dir=args.out,
            from_ckpt=args.ckpt,
            base_model_id=args.base_model_id,
            hf_prefix=args.hf_prefix,
            skip_experts=args.skip_experts,
            dtype=args.dtype,
        )
        return
    from .export import export_gguf_lora

    export_gguf_lora(
        args.run,
        gguf_path=args.model,
        out_path=args.out,
        from_ckpt=args.ckpt,
        sparse_experts=args.sparse_experts,
        dtype=args.dtype,
    )


def _cmd_sample(args) -> None:
    from .sample import run_sample

    run_sample(
        args.run,
        args.prompt,
        model_path=args.model,
        max_new_tokens=args.max_new_tokens,
        compare=args.compare,
        device=args.device,
        thinking=args.thinking,
        max_ram_gb=args.max_ram_gb,
        max_vram_gb=args.max_vram_gb,
    )


def _cmd_doctor(args) -> None:
    from .doctor import parse_device, run_doctor

    dev_idx = parse_device(args.device)
    print(
        run_doctor(
            model_path=args.model,
            device=dev_idx,
            markdown=args.markdown,
            as_json=args.json,
            verbose=args.verbose,
        )
    )


def _cmd_push(args) -> None:
    from .hf_hub import push_adapter

    push_adapter(args.run, args.repo, private=args.private, sparse_experts=args.sparse_experts)


def _exec_serve(rest: list[str]) -> None:
    from ._ui import Style

    sibling = Path(sys.executable).parent / "ruskin-serve"
    exe = str(sibling) if sibling.is_file() else shutil.which("ruskin-serve")
    if not exe:
        if rest in (["-h"], ["--help"]):
            print(
                "usage: ruskin serve --model <model.gguf> [--lora name=adapter.gguf] [ruskin-serve options...]\n\n"
                "Forwards all arguments to `ruskin-serve` (from the companion RuskInfer / `ruskinfer` package).\n"
                "Install RuskInfer in this environment:\n"
                "  pip install ruskinfer              # core (Linux / WSL2, CUDA 12 & 13)\n"
                '  pip install "ruskinfer[accel]"     # adds CUDA 13 flashinfer + sglang-kernel\n'
                "On WSL2 / CUDA 12.x drivers (r550-r575), run `ruskinfer doctor --fix-cuda` if PyTorch warns about CUDA."
            )
            return
        st = Style(stream=sys.stderr)
        print(
            st.error_line("ruskin-serve (from RuskInfer / `ruskinfer`) was not found on PATH.")
            + "\n\nInstall RuskInfer in this environment:\n"
            + "  pip install ruskinfer              # core (Linux / WSL2, CUDA 12 & 13)\n"
            + '  pip install "ruskinfer[accel]"     # adds CUDA 13 flashinfer + sglang-kernel\n'
            + "\nOn WSL2 / CUDA 12.x drivers (r550-r575), run `ruskinfer doctor --fix-cuda` if PyTorch warns about CUDA.",
            file=sys.stderr,
        )
        raise SystemExit(1)
    forwarded: list[str] = []
    model_val = ""
    i = 0
    while i < len(rest):
        tok = rest[i]
        if tok in ("--model", "--gguf") and i + 1 < len(rest):
            model_val = rest[i + 1]
            i += 2
        elif tok.startswith("--model="):
            model_val = tok.split("=", 1)[1]
            i += 1
        elif tok.startswith("--gguf="):
            model_val = tok.split("=", 1)[1]
            i += 1
        else:
            forwarded.append(tok)
            i += 1
    cmd = [exe, *([model_val] if model_val else []), *forwarded]
    os.execvp(exe, cmd)


def _is_wsl() -> bool:
    """Return True when running inside Windows Subsystem for Linux (WSL1/WSL2)."""
    try:
        ver = Path("/proc/version").read_text().lower()
        if "microsoft" in ver or "wsl" in ver:
            return True
    except OSError:
        pass
    return Path("/proc/sys/fs/binfmt_misc/WSLInterop").exists()


def _is_virtual_fs(target_dir: Path) -> bool:
    """Return True if target_dir resides on an overlay/FUSE/WSL/cloud virtualized filesystem."""
    if _is_wsl():
        return True
    try:
        resolved = str(target_dir.resolve())
        best_mount, best_fstype = "", ""
        for line in Path("/proc/mounts").read_text().splitlines():
            parts = line.split()
            if len(parts) < 3:
                continue
            mnt, fstype = parts[1], parts[2]
            if (resolved == mnt or resolved.startswith(mnt.rstrip("/") + "/")) and len(mnt) >= len(best_mount):
                best_mount, best_fstype = mnt, fstype
        if best_fstype in ("overlay", "overlayfs", "fuse", "fuseblk", "virtiofs", "9p", "tmpfs"):
            return True
    except OSError:
        pass
    for dmi in ("/sys/class/dmi/id/product_name", "/sys/class/dmi/id/sys_vendor"):
        try:
            txt = Path(dmi).read_text().lower()
            if any(k in txt for k in ("google compute engine", "amazon ec2", "microsoft corporation", "kvm", "qemu", "vmware", "virtualbox", "xen")):
                return True
        except OSError:
            pass
    return False


def _bench_model_disk(path: Path):
    """The engine's own expert-read pattern on a MoE GGUF, re-measured and stored for the planner; None for other files."""
    if path.suffix != ".gguf" or not path.is_file():
        return None
    from .disk_probe import disk_rate
    from .gguf_file import GGUFModel
    try:
        g = GGUFModel(str(path))
    except Exception:  # not a (first shard of a) readable GGUF: time it as a plain file
        return None
    return disk_rate(g, refresh=True)


def _finalize_disk_gbs(
    read_gbs: float,
    write_gbs: float,
    *,
    is_temp_file: bool,
    is_virtual_fs: bool,
    is_wsl: bool,
    odirect_ok: bool,
    backend: str,
) -> tuple[float, bool, str, str]:
    """Adjust raw benchmark read throughput for read-after-write & hypervisor caching on temp files.

    When reading an existing cold file (``--disk-file``), returns the raw measured throughput.
    When reading a freshly written temp file, discounts warm SSD SLC/DRAM and host/hypervisor
    caches so the planner gets a realistic sustained cold-read estimate.
    """
    if not is_temp_file:
        return read_gbs, odirect_ok, backend, ""
    # Cloud/VM hypervisors (e.g. GCP/Colab Persistent Disk) cache recently written temp blocks
    # outside the guest page cache, bypassing guest O_DIRECT. Discount to sustained PD ceiling.
    if is_virtual_fs and not is_wsl and write_gbs > 0 and read_gbs > 3.0 * write_gbs:
        capped = min(read_gbs, max(write_gbs * 1.25, 0.40))
        note = (
            f" [WARN: read {read_gbs:.2f} GiB/s >> write {write_gbs:.2f} GiB/s on virtual FS; "
            f"likely hypervisor cache — using {capped:.2f} GiB/s; pass --disk-file <gguf> for exact cold read]"
        )
        return capped, odirect_ok, backend, note
    # WSL2 VHDX writes sit warm in the Windows host file cache even with guest O_DIRECT;
    # bare-metal NVMe temp writes sit warm in the SSD controller's DRAM/SLC write cache.
    discount = 0.65 if is_wsl else 0.75
    est = read_gbs * discount
    why = "warm WSL2/host cache" if is_wsl else "warm write-cache"
    note = f" [est. sustained cold from {read_gbs:.2f} GiB/s {why} temp read; pass --disk-file <gguf> for exact cold read]"
    return est, odirect_ok, backend, note


def _bench_disk_read_gbs(target_dir: Path, size_mb: int = 512, disk_file: Path | None = None) -> tuple[float, bool, str, str]:
    """Measure offset-sorted ``O_DIRECT`` disk read throughput on unique incompressible data (matching ``HostTier``).

    Returns ``(gbs, odirect_ok, backend_label, warning_note)``.
    """
    import ctypes
    import mmap
    import numpy as np

    size_mb = max(32, int(size_mb))
    w_chunk = 4 * 1024 * 1024
    rng = np.random.default_rng(42)
    tmp_path = None
    fd_w = -1
    write_gbs = 0.0
    o_direct = getattr(os, "O_DIRECT", 0)

    if disk_file is not None and disk_file.is_file() and disk_file.stat().st_size >= 32 * 1024 * 1024:
        bench_path = str(disk_file)
        nbytes = disk_file.stat().st_size
    else:
        try:
            free_mb = shutil.disk_usage(target_dir).free // (1024 * 1024)
            if free_mb > 0:
                size_mb = max(32, min(size_mb, max(32, int(free_mb // 4))))
        except OSError:
            pass
        # Align to 4 MiB chunks
        size_mb = max(32, (size_mb // 4) * 4)
        nbytes = size_mb * 1024 * 1024
        tmp_path = str(target_dir / f".ruskin_bench_{os.getpid()}_{time.time_ns()}.tmp")
        bench_path = tmp_path

    try:
        if tmp_path is not None:
            # Open with O_DIRECT when supported so temp writes don't warm the guest page cache
            w_direct = False
            w_base = os.O_CREAT | os.O_EXCL | os.O_WRONLY
            if o_direct:
                try:
                    fd_w = os.open(tmp_path, w_base | o_direct, 0o600)
                    w_direct = True
                except OSError:
                    fd_w = os.open(tmp_path, w_base, 0o600)
            else:
                fd_w = os.open(tmp_path, w_base, 0o600)
            # Page-aligned incompressible buffer; mutate every 4 KiB page per chunk to defeat block dedup
            buf_w = mmap.mmap(-1, w_chunk)
            try:
                arr_w = np.frombuffer(buf_w, dtype=np.uint8)
                arr_w[:] = rng.integers(0, 256, size=w_chunk, dtype=np.uint8)
                u64_w = np.frombuffer(buf_w, dtype=np.uint64)
                tw0 = time.perf_counter()
                for _ in range(nbytes // w_chunk):
                    u64_w[::512] += 1
                    os.write(fd_w, buf_w)
                os.fsync(fd_w)
                tw_dt = max(1e-6, time.perf_counter() - tw0)
                write_gbs = (nbytes / tw_dt) / (1 << 30)
                if not w_direct and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                    try:
                        os.posix_fadvise(fd_w, 0, nbytes, os.POSIX_FADV_DONTNEED)
                    except OSError:
                        pass
                del arr_w, u64_w
            finally:
                buf_w.close()
            os.close(fd_w)
            fd_w = -1

        odirect_ok = False
        if o_direct:
            try:
                fd_r = os.open(bench_path, os.O_RDONLY | o_direct)
                odirect_ok = True
            except OSError:
                fd_r = os.open(bench_path, os.O_RDONLY)
        else:
            fd_r = os.open(bench_path, os.O_RDONLY)

        is_wsl = _is_wsl()
        is_virt = _is_virtual_fs(target_dir)

        def _finalize(read_gbs: float, backend: str) -> tuple[float, bool, str, str]:
            return _finalize_disk_gbs(
                read_gbs,
                write_gbs,
                is_temp_file=(tmp_path is not None),
                is_virtual_fs=is_virt,
                is_wsl=is_wsl,
                odirect_ok=odirect_ok,
                backend=backend,
            )

        try:
            if not odirect_ok and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                try:
                    os.posix_fadvise(fd_r, 0, nbytes, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass

            # Match HostTier's ~128 KiB offset-sorted batch read pattern, strictly WITHOUT replacement
            # (single pass: no block is ever read twice within or across rounds).
            blk = 128 * 1024
            max_blk = max(1, nbytes // blk)
            n_ops = min(192, max_blk)
            n_rounds = max(1, min(16, max_blk // n_ops))

            # Try native HostTier io_uring / 8-thread pread batch engine first
            try:
                from .runtime.host_tier import _io_lib
                lib = _io_lib()
                use_uring = bool(lib.ruskin_io_fd_prefer_uring(fd_r))
                err = ctypes.c_int(0)
                ring = lib.ruskin_io_create(128, ctypes.byref(err)) if use_uring else None
                pp = None if ring else lib.ruskin_pread_create(8, ctypes.byref(err))
                if ring or pp:
                    try:
                        buf = mmap.mmap(-1, n_ops * blk)
                        # Pre-fault buffer pages so round 0 doesn't include page-fault jitter
                        buf_u8 = np.frombuffer(buf, dtype=np.uint8)
                        buf_u8.fill(0)
                        del buf_u8
                        base_ptr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
                        fds = np.full(n_ops, fd_r, dtype=np.int32)
                        lens = np.full(n_ops, blk, dtype=np.uint32)
                        min_lens = np.full(n_ops, blk, dtype=np.uint32)
                        addrs = np.arange(n_ops, dtype=np.uint64) * blk + base_ptr
                        bytes_out = ctypes.c_uint64(0)
                        unique_blks = rng.choice(max_blk, size=n_rounds * n_ops, replace=False).astype(np.uint64)
                        round_gbs: list[float] = []
                        tot = 0
                        t_all = time.perf_counter()
                        for r in range(n_rounds):
                            offs = np.sort(unique_blks[r * n_ops:(r + 1) * n_ops]) * blk
                            tr0 = time.perf_counter()
                            if ring:
                                rc = lib.ruskin_io_run_batch(
                                    ring,
                                    fds.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                                    offs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                                    addrs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                                    lens.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                                    min_lens.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                                    n_ops, 64, ctypes.byref(bytes_out),
                                )
                            else:
                                rc = lib.ruskin_pread_run_batch(
                                    pp,
                                    fds.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                                    offs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                                    addrs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                                    lens.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                                    min_lens.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                                    n_ops, ctypes.byref(bytes_out),
                                )
                            if rc != 0:
                                raise OSError(rc, "native batch read failed")
                            r_bytes = int(bytes_out.value)
                            r_dt = max(1e-6, time.perf_counter() - tr0)
                            round_gbs.append((r_bytes / r_dt) / (1 << 30))
                            tot += r_bytes
                        dt = max(1e-6, time.perf_counter() - t_all)
                        buf.close()
                        mean_gbs = (tot / dt) / (1 << 30)
                        med_gbs = float(np.median(round_gbs)) if round_gbs else mean_gbs
                        meas_gbs = min(mean_gbs, med_gbs)
                        backend = "io_uring" if ring else "pread8"
                        if not odirect_ok:
                            backend += "+buffered"
                        return _finalize(meas_gbs, backend)
                    finally:
                        if ring:
                            lib.ruskin_io_destroy(ring)
                        if pp:
                            lib.ruskin_pread_destroy(pp)
            except Exception:
                pass

            # Portable fallback: aligned preadv on shuffled unique blocks
            buf = mmap.mmap(-1, blk)
            n_fb = min(max_blk, max(1, (min(nbytes, size_mb * 1024 * 1024)) // blk))
            fb_blks = rng.choice(max_blk, size=n_fb, replace=False).astype(np.uint64)
            t0 = time.perf_counter()
            read_total = 0
            for b_idx in fb_blks:
                off = int(b_idx) * blk
                n = os.preadv(fd_r, [buf], off) if hasattr(os, "preadv") else len(os.pread(fd_r, blk, off))
                if n <= 0:
                    break
                read_total += n
            dt = max(1e-6, time.perf_counter() - t0)
            buf.close()
            backend = "preadv" + ("" if odirect_ok else "+buffered")
            return _finalize((read_total / dt) / (1 << 30), backend)
        finally:
            os.close(fd_r)
    finally:
        if fd_w >= 0:
            os.close(fd_w)
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _cmd_precision_probe(args) -> None:
    """Measure k (FP16-acc token multiplier vs BF16) with two short identical runs and cache it for the planner."""
    import shlex
    import statistics
    import subprocess

    from ._env import cache_dir
    from .hf_hub import resolve_model_path
    from .precision import choose_f16, eval_curve, f16_margin, fit_log_curve, k_at, probe_key, save_probe

    model_path = resolve_model_path(args.model)
    key = probe_key(model_path, args.preset)
    out = Path(args.out) if args.out else cache_dir() / "precision_probe" / key.replace("|", "__")
    out.mkdir(parents=True, exist_ok=True)
    extra = shlex.split(args.train_args) if args.train_args else []
    common = [
        "--model", str(model_path), "--data", args.data, "--preset", args.preset,
        "--steps", str(args.steps), "--eval-every", str(args.eval_every), "--eval-n", str(args.eval_n),
        "--seed", str(args.seed), "--max-len", str(args.max_len), "--prefix-cache-dir", str(out / "prefix_cache"),
        "--force",
    ]
    if args.eval_data:
        common += ["--eval-data", args.eval_data]
    if args.max_examples:
        common += ["--max-examples", str(args.max_examples)]
    if args.truncate:
        common.append("--truncate")
    arms = {"bf16": "--no-f16", "f16": "--f16"}
    curves, tok_s = {}, {}
    for arm, flag in arms.items():
        run_dir = out / arm
        cmd = [sys.executable, "-m", "ruskin", "train", *common, flag, "--out", str(run_dir), *extra]
        print(f"[precision-probe] {arm}: {shlex.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)
        log = run_dir / "log.jsonl"
        curves[arm] = eval_curve(log)
        steps = [json.loads(l) for l in log.read_text().splitlines() if l.strip()]
        rates = [r["tok_s"] for r in steps if "tok_s" in r and r.get("step", 0) >= 2]
        tok_s[arm] = statistics.median(rates) if rates else float("nan")

    fits = {arm: fit_log_curve(pts) for arm, pts in curves.items()}
    horizon = curves["bf16"][-1][0]
    k = k_at(fits["bf16"], fits["f16"], horizon)
    s = tok_s["f16"] / tok_s["bf16"] if tok_s["bf16"] > 0 else float("nan")
    probe = {
        "bf16": fits["bf16"], "f16": fits["f16"], "horizon_tokens": horizon,
        "points": {arm: pts for arm, pts in curves.items()},
        "measured_tok_s": tok_s, "measured_speedup": s,
        "data": args.data, "steps": args.steps, "seed": args.seed, "train_args": extra,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    save_probe(key, probe)
    use, _ = choose_f16(s, probe, horizon)
    noise = max(fits["bf16"]["rmse"], fits["f16"]["rmse"])
    gap = (fits["f16"]["a"] - fits["f16"]["b"] * math.log(horizon)) - (fits["bf16"]["a"] - fits["bf16"]["b"] * math.log(horizon))
    print()
    print(f"precision probe [{key}] over {horizon} train tokens:")
    for arm in arms:
        pts = ", ".join(f"{t}:{l:.4f}" for t, l in curves[arm])
        print(f"  {arm:5s} eval loss (tokens:loss) {pts} | {tok_s[arm]:.0f} tok/s")
    print(f"  fitted loss gap at horizon (f16 - bf16): {gap:+.4f} (fit rmse ~{noise:.4f}"
          + ("; within noise -> treated as a tie" if abs(gap) <= noise else "") + ")")
    print(f"  k = {k:.3f} (tokens FP16-acc needs per BF16 token), measured s = {s:.3f}, margin = {f16_margin():.2f}")
    print(f"  -> {'FP16-acc' if use else 'BF16'} for runs like this one (rule: s > margin * k); "
          f"the planner re-evaluates k at each run's own horizon with its simulated s.")
    print(f"  saved to {precision_cache_path_str()}")


def precision_cache_path_str() -> str:
    from .precision import precision_cache_path
    return str(precision_cache_path())


def _cmd_bench(args) -> None:
    from concurrent.futures import ThreadPoolExecutor
    import numpy as np
    import torch

    from ._ui import Style, clear_status, print_status
    from .doctor import _cuda_mismatch_hint, check_cuda_support, cuda_available_quiet, parse_device
    from .planner import bench_cache_path, detect_hardware, save_bench_cache

    st = Style()
    as_json = bool(getattr(args, "json", False))
    dev_idx = parse_device(args.device)
    cuda_ok, cuda_warn = cuda_available_quiet()
    if cuda_ok:
        check_cuda_support(dev_idx)
    hw = detect_hardware(dev_idx)

    disk_file = Path(args.disk_file).expanduser().resolve() if getattr(args, "disk_file", "") else None
    disk_dir = (disk_file.parent if disk_file is not None else (Path(args.disk_dir).expanduser().resolve() if args.disk_dir else Path.cwd()))
    if not as_json:
        print_status("Benchmarking disk read throughput...")
    rate = _bench_model_disk(disk_file) if disk_file is not None else None
    if rate is not None:
        disk_gbs, odirect_ok, disk_backend, disk_warn = rate.gbs, rate.odirect_ok, rate.backend, ""
        if rate.busy:
            disk_warn = " [WARN: another process was using the drive; run again when it is idle]"
    else:
        disk_gbs, odirect_ok, disk_backend, disk_warn = _bench_disk_read_gbs(disk_dir, size_mb=args.disk_mb, disk_file=disk_file)
    if not as_json:
        clear_status()
    od_note = "" if odirect_ok else " [WARN: O_DIRECT unsupported here; buffered read may reflect RAM cache]"
    target_label = str(disk_file) if disk_file is not None else str(disk_dir)

    if not cuda_ok:
        hint = _cuda_mismatch_hint().strip()
        if as_json:
            print(json.dumps({
                "gpu_available": False,
                "ram_available_gb": round(hw.ram_available_gb, 2),
                "ram_total_gb": round(hw.ram_total_gb, 2),
                "disk_gbs": round(disk_gbs, 2),
                "disk_backend": disk_backend,
                "disk_odirect_ok": odirect_ok,
                "disk_target": target_label,
                "cuda_fix": hint or None,
                "cuda_warning": cuda_warn or None,
            }, indent=2))
            return
        print(st.bold("Ruskin Benchmark"))
        print()
        print(st.kv("GPU", st.red("unavailable (skipping GPU benchmarks)"), status="fail"))
        print(st.kv("RAM", f"{hw.ram_available_gb:.1f}/{hw.ram_total_gb:.1f} GiB available", status="ok"))
        print(st.kv("Disk read", f"{disk_gbs:.2f} GiB/s ({disk_backend}, {target_label}){od_note}{disk_warn}", status="ok" if odirect_ok else "warn"))
        if hint:
            print()
            print(st.hint("Fix:", hint))
        elif cuda_warn:
            print()
            print(st.hint("CUDA detail:", cuda_warn))
        else:
            print()
            print(st.hint("Tip:", "Run `ruskin doctor` to diagnose CUDA/driver setup."))
        return

    torch.cuda.set_device(dev_idx)
    dev = torch.device("cuda", dev_idx)

    # 1. VRAM copy bandwidth (critical for bandwidth-bound GPUs like L4 / RTX 4060)
    if not as_json:
        print_status("Benchmarking VRAM & PCIe H2D bandwidth...")
    v_nbytes = 128 * 1024 * 1024
    va = torch.empty(v_nbytes // 4, dtype=torch.float32, device=dev)
    vb = torch.empty_like(va)
    for _ in range(5):
        vb.copy_(va)
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    for _ in range(30):
        vb.copy_(va)
    torch.cuda.synchronize(dev)
    dram_gbs = (30 * 2 * v_nbytes) / max(1e-6, time.perf_counter() - t0) / (1 << 30)
    del va, vb

    # 2. Pinned H2D bandwidth
    buf_h = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, pin_memory=True)
    buf_d = torch.empty_like(buf_h, device=dev)
    for _ in range(3):
        buf_d.copy_(buf_h, non_blocking=True)
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    for _ in range(12):
        buf_d.copy_(buf_h, non_blocking=True)
    torch.cuda.synchronize(dev)
    h2d_gbs = (12 * buf_h.numel()) / max(1e-6, time.perf_counter() - t0) / (1 << 30)
    del buf_h, buf_d

    # 3. Unpinned page_cache staging throughput (4-thread CPU -> pinned ring memcpy, matching StreamingExperts)
    n_exp_b, exp_sz = 128, 512 * 1024
    src_np = np.random.default_rng(7).integers(0, 256, size=(n_exp_b, exp_sz), dtype=np.uint8)
    ring_t = torch.empty(8 * exp_sz, dtype=torch.uint8, pin_memory=True)
    ring_np = ring_t.numpy().reshape(8, exp_sz)
    with ThreadPoolExecutor(4) as tp:
        for _warm in range(2):
            t0 = time.perf_counter()
            for b0 in range(0, n_exp_b, 8):
                def _cp(i, b0=b0):
                    ring_np[i] = src_np[b0 + i]
                list(tp.map(_cp, range(8)))
            dt_cp = max(1e-6, time.perf_counter() - t0)
    page_copy_gbs = min(h2d_gbs, (src_np.nbytes / dt_cp) / (1 << 30))
    src_np = ring_t = None

    # 4. FP32-acc (BF16 on sm_80+, FP16 on Turing sm_75) vs FP16-acc GEMM TFLOPS (4096x4096 for steady-state)
    if not as_json:
        print_status("Benchmarking GPU GEMM & kernel launch overhead...")
    has_bf16 = (hw.cc_major, hw.cc_minor) >= (8, 0)
    base_dt = torch.bfloat16 if has_bf16 else torch.float16
    gemm_n, gemm_iters = 4096, 20
    prev_f16 = getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", False)
    prev_bf16_red = getattr(torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction", True)
    torch.backends.cuda.matmul.allow_fp16_accumulation = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    a = torch.randn(gemm_n, gemm_n, dtype=base_dt, device=dev)
    b = torch.randn(gemm_n, gemm_n, dtype=base_dt, device=dev)
    for _ in range(10):
        _ = a @ b
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    for _ in range(gemm_iters):
        _ = a @ b
    torch.cuda.synchronize(dev)
    bf16_tf = (gemm_iters * 2 * gemm_n**3) / max(1e-6, time.perf_counter() - t0) / 1e12
    torch.backends.cuda.matmul.allow_fp16_accumulation = True
    a16, b16 = (a.half(), b.half()) if has_bf16 else (a, b)
    for _ in range(10):
        _ = a16 @ b16
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    for _ in range(gemm_iters):
        _ = a16 @ b16
    torch.cuda.synchronize(dev)
    f16_tf = (gemm_iters * 2 * gemm_n**3) / max(1e-6, time.perf_counter() - t0) / 1e12
    torch.backends.cuda.matmul.allow_fp16_accumulation = prev_f16
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = prev_bf16_red
    del a, b, a16, b16

    # 5. Per-kernel Python + CUDA launch floor (captures host CPU speed in MoE dispatch loops)
    la = torch.randn(16, 64, dtype=base_dt, device=dev)
    lb = torch.randn(64, 64, dtype=base_dt, device=dev)
    lo = torch.empty(16, 64, dtype=base_dt, device=dev)
    for _ in range(50):
        torch.mm(la, lb, out=lo)
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    for _ in range(800):
        torch.mm(la, lb, out=lo)
    torch.cuda.synchronize(dev)
    launch_us = ((time.perf_counter() - t0) * 1e6) / 800.0
    del la, lb, lo
    if not as_json:
        clear_status()

    ratio = f16_tf / max(1e-6, bf16_tf)
    use_f16 = ratio >= 1.25
    payload = {
        "bench_version": 4,  # rates in GiB/s (planner.BENCH_VERSION)
        "dram_gbs": round(dram_gbs, 1),
        "pcie_gbs": round(h2d_gbs, 2),
        "page_copy_gbs": round(page_copy_gbs, 2),
        "disk_gbs": round(disk_gbs, 2),
        "disk_odirect_ok": odirect_ok,
        "tflops_bf16": round(bf16_tf, 1),
        "tflops_f16": round(f16_tf, 1),
        "f16_ratio": round(ratio, 3),
        "launch_us": round(launch_us, 1),
    }
    save_bench_cache(hw.gpu_name, payload)

    if as_json:
        print(json.dumps({
            "gpu_available": True,
            "gpu_name": hw.gpu_name,
            "vram_free_gb": round(hw.vram_free_gb, 2),
            "vram_total_gb": round(hw.vram_total_gb, 2),
            "cc": f"{hw.cc_major}.{hw.cc_minor}",
            "ram_available_gb": round(hw.ram_available_gb, 2),
            "ram_total_gb": round(hw.ram_total_gb, 2),
            "disk_backend": disk_backend,
            "disk_target": target_label,
            "auto_f16": use_f16,
            "cache_path": str(bench_cache_path()),
            **payload,
        }, indent=2))
        return

    print(st.bold("Ruskin Benchmark"))
    print()
    print(st.kv("GPU", f"{hw.gpu_name} ({hw.vram_free_gb:.1f}/{hw.vram_total_gb:.1f} GiB VRAM, cc {hw.cc_major}.{hw.cc_minor})", status="ok"))
    print(st.kv("RAM", f"{hw.ram_available_gb:.1f}/{hw.ram_total_gb:.1f} GiB available", status="ok"))
    print(st.kv("Disk read", f"{disk_gbs:.2f} GiB/s ({disk_backend}, {target_label}){od_note}{disk_warn}", status="ok" if odirect_ok else "warn"))
    print(st.kv("VRAM copy", f"{dram_gbs:.1f} GiB/s", status="info"))
    print(st.kv("Pinned H2D", f"{h2d_gbs:.2f} GiB/s · Page-cache copy: {page_copy_gbs:.2f} GiB/s", status="info"))
    print(st.kv("BF16 GEMM" if has_bf16 else "FP16-fp32", f"{bf16_tf:.1f} TFLOPS", status="info"))
    f16_note = ("fast eligible: used when e2e speedup s > 1.1 x measured k (`ruskin precision-probe`)"
                if use_f16 else "bf16 default")
    print(st.kv("FP16-acc", f"{f16_tf:.1f} TFLOPS ({ratio:.2f}x -> {f16_note})", status="info"))
    print(st.kv("Launch", f"{launch_us:.1f} us/kernel", status="info"))
    print()
    print(st.hint("Saved:", f"{bench_cache_path()} (used automatically by `ruskin plan` / `ruskin train`)"))


def _print_overview() -> None:
    from ._ui import Style

    st = Style()

    def _row(cmd: str, desc: str) -> str:
        return f"  {st.bold_cyan(f'{cmd:<10}')} {desc}"

    lines = [
        f"{st.bold('Ruskin')} {st.dim(f'v{__version__}')} | Low-VRAM MoE QLoRA fine-tuning straight from GGUF",
        "",
        f"{st.section('Usage')}",
        "  ruskin <command> [options]",
        "",
        f"{st.section('Workflow')}",
        _row("plan", "Inspect a GGUF and show auto-tuned training plans for this machine"),
        _row("train", "Fine-tune a GGUF MoE model with QLoRA"),
        _row("sample", "Generate a quick completion from a trained adapter (--compare for base)"),
        _row("export", "Export adapter.safetensors to GGUF LoRA for RuskInfer / llama.cpp"),
        _row("serve", "Serve a GGUF model + LoRA adapter via RuskInfer (`ruskin-serve`)"),
        _row("push", "Upload trained adapter and model card to Hugging Face Hub"),
        "",
        f"{st.section('Diagnostics')}",
        _row("doctor", "Inspect GPU, driver, gcc, io_uring, O_DIRECT, RAM, and disk space"),
        _row("bench", "Benchmark GPU compute, PCIe H2D, and disk read speed (cached for planner)"),
        "",
        f"{st.section('Quickstart')}",
        "  ruskin doctor",
        "  ruskin plan model.gguf",
        "  ruskin train --model model.gguf --data train.jsonl --out runs/sft",
        "",
        st.dim("Run `ruskin <command> --help` for command options, or `ruskin --version`."),
    ]
    print("\n".join(lines))


def main(argv: list[str] | None = None) -> None:
    raw = list(sys.argv[1:] if argv is None else argv)
    if not raw or raw in (["-h"], ["--help"], ["help"]):
        _print_overview()
        return
    if raw[0] == "help" and len(raw) >= 2:
        raw = [raw[1], "--help"]
    if raw[0] == "serve":
        _exec_serve(raw[1:])
        return
    if any(
        tok == "--preset=turbo" or (tok == "--preset" and i + 1 < len(raw) and raw[i + 1] == "turbo")
        for i, tok in enumerate(raw)
    ):
        from ._ui import Style

        print(
            Style(stream=sys.stderr).error_line(
                "Preset 'turbo' (upper-half suffix-only training) was retired because full-depth '--preset fast' "
                "reaches lower loss faster in wall-clock time. Use '--preset fast' instead "
                "(the experimental '--prefix-cache-layer <N>' still freezes lower layers)."
            ),
            file=sys.stderr,
        )
        raise SystemExit(1)

    ap = argparse.ArgumentParser(prog="ruskin", description="MoE QLoRA fine-tuning straight from GGUF on 6-8 GB VRAM")
    ap.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=False)

    # plan
    p_plan = sub.add_parser("plan", help="Inspect a GGUF and show auto-tuned training plans for this machine")
    p_plan.add_argument("model", help="Path to GGUF (shard 1) or hf:<repo>:<quant>")
    p_plan.add_argument("--preset", default="all", type=resolve_preset, choices=["all", "standard", "fast"])
    p_plan.add_argument("--device", default="cuda", help="CUDA device (e.g. cuda:0, cuda:1)")
    p_plan.add_argument("--devices", default="", help="EXPERIMENTAL: plan `ruskin train --devices` (e.g. 0,1 or all)")
    p_plan.add_argument("--max-ram-gb", type=float, default=0.0,
                        help="Cap planner system RAM budget in GiB (0 = auto; env: RUSKIN_MAX_RAM_GB)")
    p_plan.add_argument("--max-vram-gb", type=float, default=0.0,
                        help="Cap planner GPU VRAM budget in GiB (0 = auto; env: RUSKIN_MAX_VRAM_GB)")
    p_plan.add_argument("--tokens-per-step", type=int, default=0)
    p_plan.add_argument("--layers", type=int, default=0)
    p_plan.add_argument("--rank", type=int, default=16)
    p_plan.add_argument("--expert-lora-k", type=int, default=0)
    p_plan.add_argument("--json", action="store_true")
    p_plan.set_defaults(func=_cmd_plan)

    # train
    p_tr = sub.add_parser("train", help="Fine-tune a GGUF MoE model with LoRA")
    g_io = p_tr.add_argument_group("Model & Data")
    g_io.add_argument("--model", "--gguf", dest="model", required=True, help="Path to GGUF (shard 1) or hf:<repo>:<quant>")
    g_io.add_argument("--data", required=True, help="JSONL/Parquet file or hf:<dataset>")
    g_io.add_argument("--out", required=True, help="Output directory for adapter.safetensors, adapter.gguf, logs, and checkpoints")
    g_io.add_argument("--eval-data", default="", help="Optional held-out JSONL/Parquet or hf:<dataset>")
    g_io.add_argument("--thinking", action="store_true", help="Enable thinking mode in chat template")
    g_io.add_argument("--max-examples", type=int, default=0, help="Cap training examples (0 = all)")
    g_io.add_argument("--max-len", type=int, default=1024, help="Max sequence length in tokens (default: 1024)")
    g_io.add_argument("--loss-on", default="all_assistant", choices=["all_assistant", "last_assistant"],
                      help="Score all assistant turns (default) or only the final assistant turn")
    g_io.add_argument("--truncate", action="store_true", help="Truncate examples longer than --max-len instead of dropping them")

    g_tr = p_tr.add_argument_group("Training")
    g_tr.add_argument("--preset", default="standard", type=resolve_preset, choices=["standard", "fast"],
                      help="standard (every routed expert, every layer) or fast (fewer experts per token: more tok/s, less precise training)")
    g_tr.add_argument("--steps", type=int, default=0, help="Optimizer steps (default: 1 epoch unless --epochs set)")
    g_tr.add_argument("--time-budget-min", type=float, default=0.0,
                      help="Stop after N minutes of wall time (load and prefix build count, eval does not); "
                           "without --steps the cosine LR decays over the budget. A final eval runs at the stop.")
    g_tr.add_argument("--epochs", type=float, default=0.0, help="Number of epochs (ignored if --steps > 0)")
    g_tr.add_argument("--examples", type=int, default=0, help="Examples per step (0 = auto from --tokens-per-step)")
    g_tr.add_argument("--tokens-per-step", type=int, default=0, help="Target tokens per optimizer step (0 = auto)")
    g_tr.add_argument("--max-step-tokens", type=int, default=0,
                      help="Hard token cap per optimizer step to avoid VRAM spikes on long-sequence batches (0 = unlimited)")
    g_tr.add_argument("--tokens-per-micro", type=int, default=0, help="Max padded tokens per microbatch (0 = auto)")
    g_tr.add_argument("--lr", type=float, default=2e-4, help="Peak learning rate (default: 2e-4)")
    g_tr.add_argument("--warmup", type=int, default=10, help="Linear warmup steps (default: 10)")
    g_tr.add_argument("--layers", type=int, default=0, help="Train first N layers only (0 = all)")
    g_tr.add_argument("--token-mean", action="store_true", help="Token-mean loss instead of example-mean loss")
    g_tr.add_argument("--micro-cost", type=int, default=256)
    g_tr.add_argument("--seed", type=int, default=0)

    g_lora = p_tr.add_argument_group("LoRA & Expert LoRA")
    g_lora.add_argument("--rank", type=int, default=16, help="LoRA rank (default: 16)")
    g_lora.add_argument("--alpha", type=float, default=32.0, help="LoRA alpha (default: 32.0)")
    g_lora.add_argument("--init-lora", default="", help="Initialize LoRA weights from adapter.safetensors (or weights-only .pt)")
    g_lora.add_argument("--expert-lora-k", type=int, default=0, help="Adapt top-K routed experts per layer (0 = attention/shared only)")
    g_lora.add_argument("--expert-lora-rank", type=int, default=16)
    g_lora.add_argument("--expert-lora-select", default="top", choices=["top", "random", "esft-token", "esft-gate", "uniform"])
    g_lora.add_argument("--profile-n", type=int, default=128)
    g_lora.add_argument("--expert-lora-from", default="")
    g_lora.add_argument("--routing-from", default="")

    g_hw = p_tr.add_argument_group("Hardware & Offload")
    g_hw.add_argument("--device", default="cuda", help="CUDA device (e.g. cuda:0, cuda:1)")
    g_hw.add_argument("--devices", default="",
                      help="EXPERIMENTAL: train on several GPUs at once, e.g. 0,1 or all. Each takes part of every step's examples; "
                           "--tokens-per-step and --max-ram-gb are for all together, --max-vram-gb and --slots for each GPU")
    g_hw.add_argument("--max-ram-gb", type=float, default=0.0,
                      help="Cap planner system RAM budget in GiB (0 = auto; env: RUSKIN_MAX_RAM_GB)")
    g_hw.add_argument("--max-vram-gb", type=float, default=0.0,
                      help="Cap planner GPU VRAM budget in GiB (0 = auto; env: RUSKIN_MAX_VRAM_GB)")
    g_hw.add_argument("--slots", type=int, default=0)
    g_hw.add_argument("--reserve-gb", type=float, default=0.0, help="VRAM in GiB kept free for activations (0 = planner)")
    g_hw.add_argument("--dense-offload", action=argparse.BooleanOptionalAction, default=None)
    g_hw.add_argument("--host-cache-gb", type=float, default=None, help="Pinned host expert cache in GiB (nvme tier; default: planner)")
    g_hw.add_argument("--pin-gguf", action=argparse.BooleanOptionalAction, default=None)
    g_hw.add_argument("--opt-cpu", action=argparse.BooleanOptionalAction, default=None)
    g_hw.add_argument("--f16", action=argparse.BooleanOptionalAction, default=None)
    g_hw.add_argument("--act-device", default="", choices=["", "cpu", "cuda"])
    g_hw.add_argument("--act-quant", default="", choices=["", "bf16", "fp8", "int4"])
    g_hw.add_argument("--recompute-mids", action=argparse.BooleanOptionalAction, default=None)
    g_hw.add_argument("--moe-chunk", type=int, default=0)
    g_hw.add_argument("--disk-threads", type=int, default=8)

    g_apx = p_tr.add_argument_group("Speed Presets & Approximations")
    g_apx.add_argument("--bwd-topk-mass", type=int, default=None)
    g_apx.add_argument("--fwd-topm", type=int, default=None)
    g_apx.add_argument("--train-topk", type=int, default=None)
    g_apx.add_argument("--sel-bp", type=float, default=None)
    g_apx.add_argument("--sel-mode", default="", choices=["", "top", "sample"])
    g_apx.add_argument("--prefix-cache-layer", type=int, default=None,
                       help="EXPERIMENTAL: freeze layers 0..N-1 and train only the upper layers from cached activations")
    g_apx.add_argument("--prefix-cache-dir", default="")

    g_log = p_tr.add_argument_group("Checkpointing & Logging")
    g_log.add_argument("--eval-every", type=int, default=50)
    g_log.add_argument("--eval-n", type=int, default=64)
    g_log.add_argument("--save-every", type=int, default=50)
    g_log.add_argument("--ckpt-every", type=int, default=25, help="Save resumable checkpoint every N steps (default: 25; 0 disables)")
    g_log.add_argument("--resume", action="store_true", help="Resume from ckpt.pt in --out (errors if missing or mismatched)")
    g_log.add_argument("--force", action="store_true", help="Allow --resume even if dataset/model/settings fingerprint differs")
    g_log.add_argument("--auto-export", action=argparse.BooleanOptionalAction, default=True,
                       help="Automatically export adapter.gguf at the end of training (default: true)")
    g_log.add_argument("--wandb-project", default="")
    p_tr.set_defaults(func=_cmd_train)

    # export
    p_ex = sub.add_parser("export", help="Export trained adapter.safetensors to GGUF LoRA (RuskInfer / llama.cpp) "
                                         "or a Hugging Face PEFT adapter (vLLM / PEFT)")
    p_ex.add_argument("run", help="Training output directory")
    p_ex.add_argument("--model", "--gguf", dest="model", default="", help="Base GGUF path (default: from args.json)")
    p_ex.add_argument("--format", choices=("gguf", "peft"), default="gguf",
                      help="gguf: adapter.gguf for RuskInfer / llama.cpp (default); peft: adapter_config.json + "
                           "adapter_model.safetensors for vLLM / PEFT (dense targets only)")
    p_ex.add_argument("--out", default="", help="Output .gguf path (gguf) or directory (peft, default: <run>/peft)")
    p_ex.add_argument("--ckpt", action="store_true", help="Export from ckpt.pt instead of adapter.safetensors")
    p_ex.add_argument("--sparse-experts", action="store_true", help="Compact sparse expert LoRA (with .lora_map for RuskInfer)")
    p_ex.add_argument("--dtype", choices=("f32", "f16", "bf16"), default="f32",
                      help="On-disk dtype of the LoRA tensors (default: f32; f16/bf16 halve the file size)")
    p_ex.add_argument("--base-model-id", default="",
                      help="peft: Hugging Face repo (or path) of the base model, written as base_model_name_or_path")
    p_ex.add_argument("--hf-prefix", default="",
                      help="peft: module prefix of the decoder layers (default: per architecture, e.g. "
                           "model.language_model.layers for Qwen3.5/Qwen4, model.layers for Qwen3-Next/Qwen3-MoE)")
    p_ex.add_argument("--skip-experts", action="store_true",
                      help="peft: drop routed-expert LoRA (not yet exportable to PEFT) and export the dense targets")
    p_ex.set_defaults(func=_cmd_export)

    # sample
    p_sm = sub.add_parser("sample", help="Quickly generate a completion from a trained adapter (optionally comparing with base)")
    p_sm.add_argument("run", help="Training output directory")
    p_sm.add_argument("prompt", help="User prompt text")
    p_sm.add_argument("--model", "--gguf", dest="model", default="", help="Override base GGUF path")
    p_sm.add_argument("--max-new-tokens", type=int, default=64)
    p_sm.add_argument("--compare", action="store_true", help="Print base model and adapted model completions side-by-side")
    p_sm.add_argument("--device", default="cuda", help="CUDA device (e.g. cuda:0, cuda:1)")
    p_sm.add_argument("--thinking", action="store_true")
    p_sm.add_argument("--max-ram-gb", type=float, default=0.0,
                      help="Cap planner system RAM budget in GiB (0 = auto; env: RUSKIN_MAX_RAM_GB)")
    p_sm.add_argument("--max-vram-gb", type=float, default=0.0,
                      help="Cap planner GPU VRAM budget in GiB (0 = auto; env: RUSKIN_MAX_VRAM_GB)")
    p_sm.set_defaults(func=_cmd_sample)

    # precision-probe
    p_pp = sub.add_parser("precision-probe",
                          help="Measure BF16 vs FP16-acc loss per token (k) with two short runs; cached for the planner")
    p_pp.add_argument("--model", "--gguf", dest="model", required=True, help="Path to GGUF (shard 1) or hf:<repo>:<quant>")
    p_pp.add_argument("--data", required=True, help="Training JSONL/Parquet or hf:<dataset>")
    p_pp.add_argument("--eval-data", default="", help="Held-out eval set (recommended)")
    p_pp.add_argument("--preset", default="fast", choices=["fast"],
                      help="Preset to probe (k is cached per model + preset; standard always uses BF16)")
    p_pp.add_argument("--steps", type=int, default=30, help="Steps per arm (default: 30)")
    p_pp.add_argument("--eval-every", type=int, default=5, help="Eval interval; needs >= 2 evals after step 0 (default: 5)")
    p_pp.add_argument("--eval-n", type=int, default=64)
    p_pp.add_argument("--max-examples", type=int, default=0)
    p_pp.add_argument("--max-len", type=int, default=1024)
    p_pp.add_argument("--truncate", action="store_true")
    p_pp.add_argument("--seed", type=int, default=0)
    p_pp.add_argument("--out", default="", help="Probe run directory (default: under the ruskin cache dir)")
    p_pp.add_argument("--train-args", default="",
                      help="Extra `ruskin train` flags applied identically to both arms, as one quoted string "
                           "(e.g. \"--slots 1399 --no-pin-gguf\")")
    p_pp.set_defaults(func=_cmd_precision_probe)

    # bench
    p_bn = sub.add_parser("bench", help="Benchmark GPU compute, PCIe H2D, and disk read speed (cached for planner)")
    p_bn.add_argument("--device", default="cuda", help="CUDA device (e.g. cuda:0, cuda:1)")
    p_bn.add_argument("--disk-dir", default="", help="Directory/filesystem to benchmark disk reads on (default: cwd)")
    p_bn.add_argument("--disk-file", default="", help="Existing large file to benchmark cold reads on; for an MoE GGUF this re-measures and stores the read speed its plans use")
    p_bn.add_argument("--disk-mb", type=int, default=512, help="Temporary file size in MiB for disk benchmark (default: 512)")
    p_bn.add_argument("--json", action="store_true", help="Emit benchmark results as JSON")
    p_bn.set_defaults(func=_cmd_bench)

    # doctor
    p_doc = sub.add_parser("doctor", help="Inspect GPU, driver, gcc, io_uring, O_DIRECT, cgroup RAM, and disk space")
    p_doc.add_argument("--model", default="", help="Optional model path to test O_DIRECT and disk space on its filesystem")
    p_doc.add_argument("--device", default="cuda", help="CUDA device (e.g. cuda:0, cuda:1)")
    p_doc.add_argument("--markdown", action="store_true", help="Format report as GitHub-issue-ready Markdown")
    p_doc.add_argument("--json", action="store_true", help="Format report as JSON")
    p_doc.add_argument("-v", "--verbose", action="store_true", help="Show extra package versions and low-level details")
    p_doc.set_defaults(func=_cmd_doctor)

    # push
    p_push = sub.add_parser("push", help="Upload trained adapter and auto-generated model card to Hugging Face Hub")
    p_push.add_argument("run", help="Training output directory")
    p_push.add_argument("repo", help="Target HF repo id (e.g. user/my-qwen4-adapter or hf://user/my-qwen4-adapter)")
    p_push.add_argument("--private", action="store_true")
    p_push.add_argument("--sparse-experts", action="store_true", help="Upload adapter_sparse.gguf instead of adapter.gguf")
    p_push.set_defaults(func=_cmd_push)

    # serve (listed for --help; handled directly above so all ruskin-serve flags pass through verbatim)
    sub.add_parser("serve", add_help=False, help="Serve a GGUF model + LoRA adapter via RuskInfer (`ruskin-serve`)")

    args = ap.parse_args(raw)
    if not getattr(args, "cmd", None):
        _print_overview()
        return
    try:
        args.func(args)
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        raise SystemExit(130)
    except (RuntimeError, ValueError, FileNotFoundError, ImportError) as exc:
        if os.environ.get("RUSKIN_DEBUG", "").strip() not in ("", "0"):
            raise
        from ._ui import Style

        print(Style(stream=sys.stderr).error_line(str(exc)), file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
