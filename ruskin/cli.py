"""Public CLI entry point for ``ruskin``: ``ruskin plan | train | export | sample | serve | bench | doctor | push``."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

# Must be set before importing torch so CUDA caching allocator enables expandable segments.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from . import __version__


def _cmd_plan(args) -> None:
    from .doctor import parse_device
    from .gguf_file import GGUFModel
    from .hf_hub import resolve_model_path
    from .planner import auto_plan, detect_hardware, format_plan, inspect_gguf

    dev_idx = parse_device(args.device)
    model_path = resolve_model_path(args.model)
    g = GGUFModel(model_path)
    hw = detect_hardware(dev_idx)
    layers = list(range(args.layers)) if args.layers else None
    fp = inspect_gguf(g, layers)
    presets = ("exact", "fast", "turbo") if args.preset == "all" else (args.preset,)
    if args.json:
        out = {
            "hardware": hw.__dict__,
            "model": fp.__dict__,
            "plans": {
                p: auto_plan(fp, hw, preset=p, max_ram_gb=args.max_ram_gb, max_vram_gb=args.max_vram_gb,
                             tokens_per_step=args.tokens_per_step, rank=args.rank, expert_lora_k=args.expert_lora_k).to_dict()
                for p in presets
            },
        }
        print(json.dumps(out, indent=2))
        return
    for idx, p in enumerate(presets):
        plan = auto_plan(fp, hw, preset=p, max_ram_gb=args.max_ram_gb, max_vram_gb=args.max_vram_gb,
                         tokens_per_step=args.tokens_per_step, rank=args.rank, expert_lora_k=args.expert_lora_k)
        if idx > 0:
            print()
        print(format_plan(fp, hw, plan))


def _cmd_train(args) -> None:
    from .trainer import TrainConfig, run_train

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
    from .export import export_gguf_lora

    export_gguf_lora(
        args.run,
        gguf_path=args.model,
        out_path=args.out,
        from_ckpt=args.ckpt,
        sparse_experts=args.sparse_experts,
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
    print(run_doctor(model_path=args.model, device=dev_idx))


def _cmd_push(args) -> None:
    from .hf_hub import push_adapter

    push_adapter(args.run, args.repo, private=args.private, sparse_experts=args.sparse_experts)


def _exec_serve(rest: list[str]) -> None:
    sibling = Path(sys.executable).parent / "ruskin-serve"
    exe = str(sibling) if sibling.is_file() else shutil.which("ruskin-serve")
    if not exe:
        raise SystemExit(
            "ruskin-serve (from `ruskin-infer`) was not found on PATH.\n"
            "Install `ruskin-infer` (co-installs cleanly in the same venv): "
            "https://github.com/williamkgmartin/ruskin-infer"
        )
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


def _is_virtual_fs(target_dir: Path) -> bool:
    """Return True if target_dir resides on an overlay/FUSE/cloud virtualized filesystem."""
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
            if any(k in txt for k in ("google compute engine", "amazon ec2", "microsoft corporation", "kvm", "qemu")):
                return True
        except OSError:
            pass
    return False


def _bench_disk_read_gbs(target_dir: Path, size_mb: int = 256, disk_file: Path | None = None) -> tuple[float, bool, str, str]:
    """Measure offset-sorted ``O_DIRECT`` disk read throughput on non-zero random data (matching ``HostTier``).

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

    if disk_file is not None and disk_file.is_file() and disk_file.stat().st_size >= 32 * 1024 * 1024:
        bench_path = str(disk_file)
        nbytes = disk_file.stat().st_size
    else:
        nbytes = size_mb * 1024 * 1024
        fd_w, tmp_path = tempfile.mkstemp(prefix=".ruskin_bench_", dir=str(target_dir))
        bench_path = tmp_path

    try:
        if tmp_path is not None:
            # Non-zero pseudo-random bytes defeat sparse/zero-compressed virtual disks (WSL2 VHDX, cloud SSDs)
            rand_chunk = rng.integers(0, 256, size=w_chunk, dtype=np.uint8).tobytes()
            tw0 = time.perf_counter()
            for _ in range(nbytes // w_chunk):
                os.write(fd_w, rand_chunk)
            os.fsync(fd_w)
            tw_dt = max(1e-6, time.perf_counter() - tw0)
            write_gbs = (nbytes / tw_dt) / 1e9
            os.close(fd_w)
            fd_w = -1

        odirect_ok = False
        o_direct = getattr(os, "O_DIRECT", 0)
        if o_direct:
            try:
                fd_r = os.open(bench_path, os.O_RDONLY | o_direct)
                odirect_ok = True
            except OSError:
                fd_r = os.open(bench_path, os.O_RDONLY)
        else:
            fd_r = os.open(bench_path, os.O_RDONLY)

        def _finalize(read_gbs: float, backend: str) -> tuple[float, bool, str, str]:
            note = ""
            if tmp_path is not None and write_gbs > 0 and read_gbs > 3.5 * write_gbs and _is_virtual_fs(target_dir):
                # Cloud/VM hypervisors (e.g. GCP/Colab Persistent Disk) cache recently written temp blocks
                # outside the guest page cache, bypassing guest O_DIRECT. Discount to sustained PD ceiling.
                capped = min(read_gbs, max(write_gbs * 1.25, 0.40))
                note = (
                    f" [WARN: read {read_gbs:.2f} GB/s >> write {write_gbs:.2f} GB/s on virtual FS; "
                    f"likely hypervisor cache — using {capped:.2f} GB/s; pass --disk-file <gguf> for exact cold read]"
                )
                return capped, odirect_ok, backend, note
            return read_gbs, odirect_ok, backend, note

        try:
            if not odirect_ok and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                try:
                    os.posix_fadvise(fd_r, 0, nbytes, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass

            # Match HostTier's ~128 KiB offset-sorted batch read pattern
            blk = 128 * 1024
            max_blk = max(1, nbytes // blk)
            n_ops = min(192, max_blk)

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
                        base_ptr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
                        fds = np.full(n_ops, fd_r, dtype=np.int32)
                        lens = np.full(n_ops, blk, dtype=np.uint32)
                        min_lens = np.full(n_ops, blk, dtype=np.uint32)
                        addrs = np.arange(n_ops, dtype=np.uint64) * blk + base_ptr
                        bytes_out = ctypes.c_uint64(0)
                        n_rounds = max(4, min(16, (min(nbytes, 1024 * 1024 * 1024) // (n_ops * blk)) * 2))
                        t0 = time.perf_counter()
                        tot = 0
                        for _ in range(n_rounds):
                            offs = np.sort(rng.integers(0, max_blk, size=n_ops, dtype=np.uint64)) * blk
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
                            tot += int(bytes_out.value)
                        dt = max(1e-6, time.perf_counter() - t0)
                        buf.close()
                        backend = "io_uring" if ring else "pread8"
                        if not odirect_ok:
                            backend += "+buffered"
                        return _finalize((tot / dt) / 1e9, backend)
                    finally:
                        if ring:
                            lib.ruskin_io_destroy(ring)
                        if pp:
                            lib.ruskin_pread_destroy(pp)
            except Exception:
                pass

            # Portable fallback: aligned preadv
            buf = mmap.mmap(-1, blk)
            t0 = time.perf_counter()
            read_total = 0
            cap_bytes = min(nbytes, size_mb * 1024 * 1024)
            while read_total < cap_bytes:
                n = os.preadv(fd_r, [buf], read_total) if hasattr(os, "preadv") else len(os.pread(fd_r, blk, read_total))
                if n <= 0:
                    break
                read_total += n
            dt = max(1e-6, time.perf_counter() - t0)
            buf.close()
            backend = "preadv" + ("" if odirect_ok else "+buffered")
            return _finalize((read_total / dt) / 1e9, backend)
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


def _cmd_bench(args) -> None:
    from concurrent.futures import ThreadPoolExecutor
    import numpy as np
    import torch

    from .doctor import check_cuda_support, parse_device
    from .planner import bench_cache_path, detect_hardware, save_bench_cache

    dev_idx = parse_device(args.device)
    if torch.cuda.is_available():
        check_cuda_support(dev_idx)
    hw = detect_hardware(dev_idx)
    print(f"GPU: {hw.gpu_name} ({hw.vram_free_gb:.1f}/{hw.vram_total_gb:.1f} GiB VRAM, cc {hw.cc_major}.{hw.cc_minor})")
    print(f"RAM: {hw.ram_available_gb:.1f}/{hw.ram_total_gb:.1f} GiB available")
    disk_file = Path(args.disk_file).expanduser().resolve() if getattr(args, "disk_file", "") else None
    disk_dir = (disk_file.parent if disk_file is not None else (Path(args.disk_dir).expanduser().resolve() if args.disk_dir else Path.cwd()))
    disk_gbs, odirect_ok, disk_backend, disk_warn = _bench_disk_read_gbs(disk_dir, size_mb=args.disk_mb, disk_file=disk_file)
    od_note = "" if odirect_ok else " [WARN: O_DIRECT unsupported here; buffered read may reflect RAM cache]"
    target_label = str(disk_file) if disk_file is not None else str(disk_dir)
    print(f"Disk read  : {disk_gbs:.2f} GB/s ({disk_backend}, {target_label}){od_note}{disk_warn}")
    if not torch.cuda.is_available():
        return
    torch.cuda.set_device(dev_idx)
    dev = torch.device("cuda", dev_idx)

    # 1. VRAM copy bandwidth (critical for bandwidth-bound GPUs like L4 / RTX 4060)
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
    dram_gbs = (30 * 2 * v_nbytes) / max(1e-6, time.perf_counter() - t0) / 1e9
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
    h2d_gbs = (12 * buf_h.numel()) / max(1e-6, time.perf_counter() - t0) / 1e9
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
    page_copy_gbs = min(h2d_gbs, (src_np.nbytes / dt_cp) / 1e9)
    del src_np, ring_t

    # 4. FP32-acc (BF16 on sm_80+, FP16 on Turing sm_75) vs FP16-acc GEMM TFLOPS
    has_bf16 = (hw.cc_major, hw.cc_minor) >= (8, 0)
    base_dt = torch.bfloat16 if has_bf16 else torch.float16
    prev = getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", False)
    torch.backends.cuda.matmul.allow_fp16_accumulation = False
    a = torch.randn(2048, 2048, dtype=base_dt, device=dev)
    b = torch.randn(2048, 2048, dtype=base_dt, device=dev)
    for _ in range(5):
        _ = a @ b
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    for _ in range(40):
        _ = a @ b
    torch.cuda.synchronize(dev)
    bf16_tf = (40 * 2 * 2048**3) / max(1e-6, time.perf_counter() - t0) / 1e12
    torch.backends.cuda.matmul.allow_fp16_accumulation = True
    a16, b16 = (a.half(), b.half()) if has_bf16 else (a, b)
    for _ in range(5):
        _ = a16 @ b16
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    for _ in range(40):
        _ = a16 @ b16
    torch.cuda.synchronize(dev)
    f16_tf = (40 * 2 * 2048**3) / max(1e-6, time.perf_counter() - t0) / 1e12
    torch.backends.cuda.matmul.allow_fp16_accumulation = prev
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

    ratio = f16_tf / max(1e-6, bf16_tf)
    use_f16 = ratio >= 1.25
    print(f"VRAM copy  : {dram_gbs:.1f} GB/s")
    print(f"Pinned H2D : {h2d_gbs:.2f} GB/s | Page-cache copy: {page_copy_gbs:.2f} GB/s")
    print(f"{'BF16 GEMM  ' if has_bf16 else 'FP16-fp32  '}: {bf16_tf:.1f} TFLOPS")
    print(f"FP16-acc   : {f16_tf:.1f} TFLOPS ({ratio:.2f}x -> auto_f16={use_f16})")
    print(f"Launch overhead: {launch_us:.1f} us/kernel")
    save_bench_cache(hw.gpu_name, {
        "bench_version": 2,
        "dram_gbs": round(dram_gbs, 1),
        "pcie_gbs": round(h2d_gbs, 2),
        "page_copy_gbs": round(page_copy_gbs, 2),
        "disk_gbs": round(disk_gbs, 2),
        "disk_odirect_ok": odirect_ok,
        "tflops_bf16": round(bf16_tf, 1),
        "tflops_f16": round(f16_tf, 1),
        "f16_ratio": round(ratio, 3),
        "launch_us": round(launch_us, 1),
    })
    print(f"Saved benchmark profile to {bench_cache_path()} (used automatically by `ruskin plan` / `ruskin train`)")


def main(argv: list[str] | None = None) -> None:
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] == "serve":
        _exec_serve(raw[1:])
        return

    ap = argparse.ArgumentParser(prog="ruskin", description="MoE LoRA fine-tuning straight from GGUF on 8 GB VRAM")
    ap.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    # plan
    p_plan = sub.add_parser("plan", help="Inspect a GGUF and show auto-tuned training plans for this machine")
    p_plan.add_argument("model", help="Path to GGUF (shard 1) or hf:<repo>:<quant>")
    p_plan.add_argument("--preset", default="all", choices=["all", "exact", "fast", "turbo"])
    p_plan.add_argument("--device", default="cuda", help="CUDA device (e.g. cuda:0, cuda:1)")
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
    p_tr.add_argument("--model", "--gguf", dest="model", required=True, help="Path to GGUF (shard 1) or hf:<repo>:<quant>")
    p_tr.add_argument("--data", required=True, help="JSONL/Parquet file or hf:<dataset>")
    p_tr.add_argument("--out", required=True, help="Output directory for adapter.safetensors, adapter.gguf, logs, and checkpoints")
    p_tr.add_argument("--eval-data", default="", help="Optional held-out JSONL/Parquet or hf:<dataset>")
    p_tr.add_argument("--preset", default="exact", choices=["exact", "fast", "turbo"],
                      help="exact (lossless), fast (full-depth near-lossless), turbo (prefix-cached suffix)")
    p_tr.add_argument("--device", default="cuda", help="CUDA device (e.g. cuda:0, cuda:1)")
    p_tr.add_argument("--thinking", action="store_true", help="Enable thinking mode in chat template")
    p_tr.add_argument("--layers", type=int, default=0, help="Train first N layers only (0 = all)")
    p_tr.add_argument("--steps", type=int, default=0, help="Optimizer steps (default: 1 epoch unless --epochs set)")
    p_tr.add_argument("--epochs", type=float, default=0.0, help="Number of epochs (ignored if --steps > 0)")
    p_tr.add_argument("--examples", type=int, default=0, help="Examples per step (0 = auto from --tokens-per-step)")
    p_tr.add_argument("--tokens-per-step", type=int, default=0, help="Target tokens per optimizer step (0 = auto)")
    p_tr.add_argument("--tokens-per-micro", type=int, default=0, help="Max padded tokens per microbatch (0 = auto)")
    p_tr.add_argument("--max-examples", type=int, default=0, help="Cap training examples (0 = all)")
    p_tr.add_argument("--max-len", type=int, default=1024)
    p_tr.add_argument("--loss-on", default="all_assistant", choices=["all_assistant", "last_assistant"],
                      help="Score all assistant turns (default) or only the final assistant turn")
    p_tr.add_argument("--truncate", action="store_true", help="Truncate examples longer than --max-len instead of dropping them")
    p_tr.add_argument("--lr", type=float, default=2e-4)
    p_tr.add_argument("--warmup", type=int, default=10)
    p_tr.add_argument("--rank", type=int, default=16)
    p_tr.add_argument("--alpha", type=float, default=32.0)
    p_tr.add_argument("--token-mean", action="store_true", help="Token-mean loss instead of example-mean loss")
    p_tr.add_argument("--micro-cost", type=int, default=256)
    # Hardware overrides
    p_tr.add_argument("--max-ram-gb", type=float, default=0.0,
                      help="Cap planner system RAM budget in GiB (0 = auto; env: RUSKIN_MAX_RAM_GB)")
    p_tr.add_argument("--max-vram-gb", type=float, default=0.0,
                      help="Cap planner GPU VRAM budget in GiB (0 = auto; env: RUSKIN_MAX_VRAM_GB)")
    p_tr.add_argument("--slots", type=int, default=0)
    p_tr.add_argument("--reserve-gb", type=float, default=0.0)
    p_tr.add_argument("--dense-offload", action=argparse.BooleanOptionalAction, default=None)
    p_tr.add_argument("--host-cache-gb", type=float, default=None)
    p_tr.add_argument("--pin-gguf", action=argparse.BooleanOptionalAction, default=None)
    p_tr.add_argument("--opt-cpu", action=argparse.BooleanOptionalAction, default=None)
    p_tr.add_argument("--f16", action=argparse.BooleanOptionalAction, default=None)
    p_tr.add_argument("--act-device", default="", choices=["", "cpu", "cuda"])
    p_tr.add_argument("--act-quant", default="", choices=["", "bf16", "fp8", "int4"])
    p_tr.add_argument("--recompute-mids", action=argparse.BooleanOptionalAction, default=None)
    p_tr.add_argument("--moe-chunk", type=int, default=0)
    p_tr.add_argument("--disk-threads", type=int, default=8)
    # Expert LoRA
    p_tr.add_argument("--expert-lora-k", type=int, default=0)
    p_tr.add_argument("--expert-lora-rank", type=int, default=16)
    p_tr.add_argument("--expert-lora-select", default="top", choices=["top", "random", "esft-token", "esft-gate", "uniform"])
    p_tr.add_argument("--profile-n", type=int, default=128)
    p_tr.add_argument("--expert-lora-from", default="")
    p_tr.add_argument("--routing-from", default="")
    # Approximation overrides
    p_tr.add_argument("--bwd-topk-mass", type=int, default=None)
    p_tr.add_argument("--fwd-topm", type=int, default=None)
    p_tr.add_argument("--train-topk", type=int, default=None)
    p_tr.add_argument("--sel-bp", type=float, default=None)
    p_tr.add_argument("--sel-mode", default="", choices=["", "top", "sample"])
    p_tr.add_argument("--prefix-cache-layer", type=int, default=None)
    p_tr.add_argument("--prefix-cache-dir", default="")
    # Logging & checkpointing
    p_tr.add_argument("--eval-every", type=int, default=50)
    p_tr.add_argument("--eval-n", type=int, default=64)
    p_tr.add_argument("--save-every", type=int, default=50)
    p_tr.add_argument("--ckpt-every", type=int, default=25, help="Save resumable checkpoint every N steps (default: 25; 0 disables)")
    p_tr.add_argument("--resume", action="store_true", help="Resume from ckpt.pt in --out (errors if missing or mismatched)")
    p_tr.add_argument("--force", action="store_true", help="Allow --resume even if dataset/model/settings fingerprint differs")
    p_tr.add_argument("--auto-export", action=argparse.BooleanOptionalAction, default=True,
                      help="Automatically export adapter.gguf at the end of training (default: true)")
    p_tr.add_argument("--init-lora", default="", help="Initialize LoRA weights from adapter.safetensors (or weights-only .pt)")
    p_tr.add_argument("--seed", type=int, default=0)
    p_tr.add_argument("--wandb-project", default="")
    p_tr.set_defaults(func=_cmd_train)

    # export
    p_ex = sub.add_parser("export", help="Export trained adapter.safetensors to GGUF LoRA for ruskin-infer / llama.cpp")
    p_ex.add_argument("run", help="Training output directory")
    p_ex.add_argument("--model", "--gguf", dest="model", default="", help="Base GGUF path (default: from args.json)")
    p_ex.add_argument("--out", default="", help="Output .gguf path")
    p_ex.add_argument("--ckpt", action="store_true", help="Export from ckpt.pt instead of adapter.safetensors")
    p_ex.add_argument("--sparse-experts", action="store_true", help="Compact sparse expert LoRA (with .lora_map for ruskin-infer)")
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

    # bench
    p_bn = sub.add_parser("bench", help="Benchmark GPU compute, PCIe H2D, and disk read speed (cached for planner)")
    p_bn.add_argument("--device", default="cuda", help="CUDA device (e.g. cuda:0, cuda:1)")
    p_bn.add_argument("--disk-dir", default="", help="Directory/filesystem to benchmark disk reads on (default: cwd)")
    p_bn.add_argument("--disk-file", default="", help="Optional existing large file (e.g. GGUF) to benchmark cold reads directly")
    p_bn.add_argument("--disk-mb", type=int, default=256, help="Temporary file size in MB for disk benchmark (default: 256)")
    p_bn.set_defaults(func=_cmd_bench)

    # doctor
    p_doc = sub.add_parser("doctor", help="Inspect GPU, driver, gcc, io_uring, O_DIRECT, cgroup RAM, and disk space")
    p_doc.add_argument("--model", default="", help="Optional model path to test O_DIRECT and disk space on its filesystem")
    p_doc.add_argument("--device", default="cuda", help="CUDA device (e.g. cuda:0, cuda:1)")
    p_doc.set_defaults(func=_cmd_doctor)

    # push
    p_push = sub.add_parser("push", help="Upload trained adapter and auto-generated model card to Hugging Face Hub")
    p_push.add_argument("run", help="Training output directory")
    p_push.add_argument("repo", help="Target HF repo id (e.g. user/my-qwen4-adapter or hf://user/my-qwen4-adapter)")
    p_push.add_argument("--private", action="store_true")
    p_push.add_argument("--sparse-experts", action="store_true", help="Upload adapter_sparse.gguf instead of adapter.gguf")
    p_push.set_defaults(func=_cmd_push)

    # serve (listed for --help; handled directly above so all ruskin-serve flags pass through verbatim)
    sub.add_parser("serve", add_help=False, help="Serve a GGUF model + LoRA adapter via ruskin-infer (`ruskin-serve`)")

    args = ap.parse_args(raw)
    args.func(args)


if __name__ == "__main__":
    main()
