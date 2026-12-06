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

import torch

from .doctor import check_cuda_support, parse_device, run_doctor
from .export import export_gguf_lora
from .gguf_file import GGUFModel
from .hf_hub import push_adapter, resolve_model_path
from .planner import auto_plan, bench_cache_path, detect_hardware, format_plan, inspect_gguf, save_bench_cache
from .sample import run_sample
from .trainer import TrainConfig, run_train


def _cmd_plan(args) -> None:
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
    export_gguf_lora(
        args.run,
        gguf_path=args.model,
        out_path=args.out,
        from_ckpt=args.ckpt,
        sparse_experts=args.sparse_experts,
    )


def _cmd_sample(args) -> None:
    run_sample(
        args.run,
        args.prompt,
        model_path=args.model,
        max_new_tokens=args.max_new_tokens,
        compare=args.compare,
        device=args.device,
        thinking=args.thinking,
    )


def _cmd_doctor(args) -> None:
    dev_idx = parse_device(args.device)
    print(run_doctor(model_path=args.model, device=dev_idx))


def _cmd_push(args) -> None:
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


def _bench_disk_read_gbs(target_dir: Path, size_mb: int = 256) -> float:
    """Measure sequential disk read throughput (trying O_DIRECT when available) using a temporary file."""
    nbytes = size_mb * 1024 * 1024
    chunk = 4 * 1024 * 1024
    fd_w, tmp_path = tempfile.mkstemp(prefix=".ruskin_bench_", dir=str(target_dir))
    try:
        zero_buf = bytes(chunk)
        for _ in range(nbytes // chunk):
            os.write(fd_w, zero_buf)
        os.fsync(fd_w)
        os.close(fd_w)
        fd_w = -1

        flags = os.O_RDONLY | getattr(os, "O_DIRECT", 0)
        try:
            fd_r = os.open(tmp_path, flags)
        except OSError:
            fd_r = os.open(tmp_path, os.O_RDONLY)
        try:
            import mmap
            buf = mmap.mmap(-1, chunk)
            t0 = time.perf_counter()
            read_total = 0
            while read_total < nbytes:
                n = os.preadv(fd_r, [buf], read_total) if hasattr(os, "preadv") else len(os.pread(fd_r, chunk, read_total))
                if n <= 0:
                    break
                read_total += n
            dt = max(1e-6, time.perf_counter() - t0)
            buf.close()
            return (read_total / dt) / 1e9
        finally:
            os.close(fd_r)
    finally:
        if fd_w >= 0:
            os.close(fd_w)
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def _cmd_bench(args) -> None:
    dev_idx = parse_device(args.device)
    hw = detect_hardware(dev_idx)
    print(f"GPU: {hw.gpu_name} ({hw.vram_free_gb:.1f}/{hw.vram_total_gb:.1f} GiB VRAM, cc {hw.cc_major}.{hw.cc_minor})")
    print(f"RAM: {hw.ram_available_gb:.1f}/{hw.ram_total_gb:.1f} GiB available")
    disk_dir = Path(args.disk_dir).expanduser().resolve() if args.disk_dir else Path.cwd()
    disk_gbs = _bench_disk_read_gbs(disk_dir, size_mb=args.disk_mb)
    print(f"Disk read  : {disk_gbs:.2f} GB/s ({disk_dir})")
    if not torch.cuda.is_available():
        return
    check_cuda_support(dev_idx)
    torch.cuda.set_device(dev_idx)
    dev = torch.device("cuda", dev_idx)
    # Pinned H2D bandwidth
    buf_h = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, pin_memory=True)
    buf_d = torch.empty_like(buf_h, device=dev)
    for _ in range(3):
        buf_d.copy_(buf_h, non_blocking=True)
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    for _ in range(10):
        buf_d.copy_(buf_h, non_blocking=True)
    torch.cuda.synchronize(dev)
    h2d_gbs = (10 * buf_h.numel()) / (time.perf_counter() - t0) / 1e9
    # BF16 vs FP16-acc GEMM TFLOPS
    a = torch.randn(2048, 2048, dtype=torch.bfloat16, device=dev)
    b = torch.randn(2048, 2048, dtype=torch.bfloat16, device=dev)
    for _ in range(5):
        _ = a @ b
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    for _ in range(40):
        _ = a @ b
    torch.cuda.synchronize(dev)
    bf16_tf = (40 * 2 * 2048**3) / (time.perf_counter() - t0) / 1e12
    prev = getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", False)
    torch.backends.cuda.matmul.allow_fp16_accumulation = True
    a16, b16 = a.half(), b.half()
    for _ in range(5):
        _ = a16 @ b16
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    for _ in range(40):
        _ = a16 @ b16
    torch.cuda.synchronize(dev)
    f16_tf = (40 * 2 * 2048**3) / (time.perf_counter() - t0) / 1e12
    torch.backends.cuda.matmul.allow_fp16_accumulation = prev
    ratio = f16_tf / max(1e-6, bf16_tf)
    use_f16 = ratio >= 1.25
    print(f"Pinned H2D : {h2d_gbs:.2f} GB/s")
    print(f"BF16 GEMM  : {bf16_tf:.1f} TFLOPS")
    print(f"FP16-acc   : {f16_tf:.1f} TFLOPS ({ratio:.2f}x -> auto_f16={use_f16})")
    save_bench_cache(hw.gpu_name, {
        "pcie_gbs": round(h2d_gbs, 2),
        "disk_gbs": round(disk_gbs, 2),
        "tflops_bf16": round(bf16_tf, 1),
        "tflops_f16": round(f16_tf, 1),
        "f16_ratio": round(ratio, 3),
    })
    print(f"Saved benchmark profile to {bench_cache_path()} (used automatically by `ruskin plan` / `ruskin train`)")


def main(argv: list[str] | None = None) -> None:
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] == "serve":
        _exec_serve(raw[1:])
        return

    ap = argparse.ArgumentParser(prog="ruskin", description="MoE LoRA fine-tuning straight from GGUF on 8 GB VRAM")
    sub = ap.add_subparsers(dest="cmd", required=True)

    # plan
    p_plan = sub.add_parser("plan", help="Inspect a GGUF and show auto-tuned training plans for this machine")
    p_plan.add_argument("model", help="Path to GGUF (shard 1) or hf:<repo>:<quant>")
    p_plan.add_argument("--preset", default="all", choices=["all", "exact", "fast", "turbo"])
    p_plan.add_argument("--device", default="cuda", help="CUDA device (e.g. cuda:0, cuda:1)")
    p_plan.add_argument("--max-ram-gb", type=float, default=0.0)
    p_plan.add_argument("--max-vram-gb", type=float, default=0.0)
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
    p_tr.add_argument("--max-ram-gb", type=float, default=0.0)
    p_tr.add_argument("--max-vram-gb", type=float, default=0.0)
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
    p_sm.set_defaults(func=_cmd_sample)

    # bench
    p_bn = sub.add_parser("bench", help="Benchmark GPU compute, PCIe H2D, and disk read speed (cached for planner)")
    p_bn.add_argument("--device", default="cuda", help="CUDA device (e.g. cuda:0, cuda:1)")
    p_bn.add_argument("--disk-dir", default="", help="Directory/filesystem to benchmark disk reads on (default: cwd)")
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
