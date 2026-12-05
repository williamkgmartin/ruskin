"""Public CLI entry point for ``ruskin``: ``ruskin plan | train | export | bench``."""
from __future__ import annotations

import argparse
import json
import time

import torch

from .export import export_gguf_lora
from .gguf_file import GGUFModel
from .planner import auto_plan, detect_hardware, format_plan, inspect_gguf
from .trainer import TrainConfig, run_train


def _cmd_plan(args) -> None:
    g = GGUFModel(args.model)
    hw = detect_hardware()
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
        lr=args.lr,
        warmup=args.warmup,
        rank=args.rank,
        alpha=args.alpha,
        token_mean=args.token_mean,
        micro_cost=args.micro_cost,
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


def _cmd_bench(_args) -> None:
    hw = detect_hardware()
    print(f"GPU: {hw.gpu_name} ({hw.vram_free_gb:.1f}/{hw.vram_total_gb:.1f} GiB VRAM, cc {hw.cc_major}.{hw.cc_minor})")
    print(f"RAM: {hw.ram_available_gb:.1f}/{hw.ram_total_gb:.1f} GiB available")
    if not torch.cuda.is_available():
        return
    # Pinned H2D bandwidth
    buf_h = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, pin_memory=True)
    buf_d = torch.empty_like(buf_h, device="cuda")
    for _ in range(3):
        buf_d.copy_(buf_h, non_blocking=True)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        buf_d.copy_(buf_h, non_blocking=True)
    torch.cuda.synchronize()
    h2d_gbs = (10 * buf_h.numel()) / (time.perf_counter() - t0) / 1e9
    # BF16 vs FP16-acc GEMM TFLOPS
    a = torch.randn(2048, 2048, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(2048, 2048, dtype=torch.bfloat16, device="cuda")
    for _ in range(5):
        _ = a @ b
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(40):
        _ = a @ b
    torch.cuda.synchronize()
    bf16_tf = (40 * 2 * 2048**3) / (time.perf_counter() - t0) / 1e12
    prev = getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", False)
    torch.backends.cuda.matmul.allow_fp16_accumulation = True
    a16, b16 = a.half(), b.half()
    for _ in range(5):
        _ = a16 @ b16
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(40):
        _ = a16 @ b16
    torch.cuda.synchronize()
    f16_tf = (40 * 2 * 2048**3) / (time.perf_counter() - t0) / 1e12
    torch.backends.cuda.matmul.allow_fp16_accumulation = prev
    print(f"Pinned H2D : {h2d_gbs:.2f} GB/s")
    print(f"BF16 GEMM  : {bf16_tf:.1f} TFLOPS")
    print(f"FP16-acc   : {f16_tf:.1f} TFLOPS ({f16_tf / bf16_tf:.2f}x -> auto_f16={hw.is_consumer_geforce})")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="ruskin", description="Low-VRAM MoE LoRA fine-tuning straight from GGUF")
    sub = ap.add_subparsers(dest="cmd", required=True)

    # plan
    p_plan = sub.add_parser("plan", help="Inspect a GGUF and show auto-tuned training plans for this machine")
    p_plan.add_argument("model", help="Path to GGUF (or shard 1 of split GGUF)")
    p_plan.add_argument("--preset", default="all", choices=["all", "exact", "fast", "turbo"])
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
    p_tr.add_argument("--model", "--gguf", dest="model", required=True, help="Path to GGUF (or shard 1)")
    p_tr.add_argument("--data", required=True, help="JSONL/Parquet file or hf:<dataset>")
    p_tr.add_argument("--out", required=True, help="Output directory for lora.pt, logs, and checkpoints")
    p_tr.add_argument("--eval-data", default="", help="Optional held-out JSONL/Parquet or hf:<dataset>")
    p_tr.add_argument("--preset", default="exact", choices=["exact", "fast", "turbo"],
                      help="exact (lossless), fast (full-depth near-lossless), turbo (prefix-cached suffix)")
    p_tr.add_argument("--thinking", action="store_true", help="Enable thinking mode in chat template")
    p_tr.add_argument("--layers", type=int, default=0, help="Train first N layers only (0 = all)")
    p_tr.add_argument("--steps", type=int, default=0, help="Optimizer steps (default: 1 epoch unless --epochs set)")
    p_tr.add_argument("--epochs", type=float, default=0.0, help="Number of epochs (ignored if --steps > 0)")
    p_tr.add_argument("--examples", type=int, default=0, help="Examples per step (0 = auto from --tokens-per-step)")
    p_tr.add_argument("--tokens-per-step", type=int, default=0, help="Target tokens per optimizer step (0 = auto)")
    p_tr.add_argument("--tokens-per-micro", type=int, default=0, help="Max padded tokens per microbatch (0 = auto)")
    p_tr.add_argument("--max-examples", type=int, default=0, help="Cap training examples (0 = all)")
    p_tr.add_argument("--max-len", type=int, default=1024)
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
    p_tr.add_argument("--ckpt-every", type=int, default=0)
    p_tr.add_argument("--resume", action="store_true")
    p_tr.add_argument("--init-lora", default="")
    p_tr.add_argument("--seed", type=int, default=0)
    p_tr.add_argument("--wandb-project", default="")
    p_tr.set_defaults(func=_cmd_train)

    # export
    p_ex = sub.add_parser("export", help="Export trained lora.pt to GGUF LoRA for llama.cpp / ruskin-infer")
    p_ex.add_argument("run", help="Training output directory")
    p_ex.add_argument("--model", "--gguf", dest="model", default="", help="Base GGUF path (default: from args.json)")
    p_ex.add_argument("--out", default="", help="Output .gguf path")
    p_ex.add_argument("--ckpt", action="store_true", help="Export from ckpt.pt instead of lora.pt")
    p_ex.add_argument("--sparse-experts", action="store_true", help="Compact sparse expert LoRA (with lora_map)")
    p_ex.set_defaults(func=_cmd_export)

    # bench
    p_bn = sub.add_parser("bench", help="Benchmark this machine's GPU compute and PCIe bandwidth")
    p_bn.set_defaults(func=_cmd_bench)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
