"""Quick built-in greedy/sampled generation (``ruskin sample``) for instant adapter sanity-checking."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from .arch.model import Model, layer_major_eval, load_lora_state
from .data import load_tokenizer
from .doctor import check_cuda_support, default_compute_dtype, parse_device
from .export import load_adapter_weights
from .gguf_file import GGUFModel
from .hf_hub import resolve_model_path
from .disk_probe import with_model_disk
from .planner import auto_plan, detect_hardware, inspect_gguf
from .runtime.host_tier import HostTier
from .runtime.streaming import StreamingExperts
from .trainer import head_argmax


def _render_prompt(tok, prompt: str, *, thinking: bool = False) -> list[int]:
    msgs = [{"role": "user", "content": prompt}]
    if getattr(tok, "chat_template", None):
        try:
            text = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=thinking, tokenize=False)
        except TypeError:
            text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    else:
        text = f"### User:\n{prompt}\n\n### Assistant:\n"
    return tok(text, add_special_tokens=False)["input_ids"]


@torch.no_grad()
def _generate_greedy(model: Model, provider, prompt_ids: list[int], max_new_tokens: int,
                     eos_id: int | None, pad_id: int, *, tok=None, stream: bool = False) -> list[int]:
    ids = list(prompt_ids)
    generated: list[int] = []
    printed_len = 0
    for _ in range(max_new_tokens):
        x = torch.tensor([ids], dtype=torch.long)
        next_tok = [0]

        def _pick(_m, h, blocks=None):
            b_last = [b[:, -1:] for b in blocks] if blocks is not None else None
            pred = head_argmax(model, h[:, -1:, :].reshape(1, -1), blocks=[b.reshape(1, -1) for b in b_last] if b_last else None)
            next_tok[0] = int(pred[0].item())
            return torch.zeros((), device=h.device)

        fn = (lambda m, h, blks=None: _pick(m, h, blks)) if model.c.arch == "inkling2_loop" else (lambda m, h: _pick(m, h))
        layer_major_eval(model, [x], fn, provider, batched_ffn=True, pad_id=pad_id, lengths=[torch.tensor([len(ids)], dtype=torch.long)])
        tok_id = next_tok[0]
        generated.append(tok_id)
        ids.append(tok_id)
        if stream and tok is not None:
            full_txt = tok.decode(generated, skip_special_tokens=True)
            if len(full_txt) > printed_len:
                print(full_txt[printed_len:], end="", flush=True)
                printed_len = len(full_txt)
        if eos_id is not None and tok_id == eos_id:
            break
    if stream:
        print(flush=True)
    return generated


def run_sample(
    run_dir: str | Path,
    prompt: str,
    *,
    model_path: str = "",
    max_new_tokens: int = 64,
    compare: bool = False,
    device: str = "cuda",
    thinking: bool = False,
    max_ram_gb: float = 0.0,
    max_vram_gb: float = 0.0,
) -> dict[str, str]:
    """Generate a completion from a trained ruskin run directory (optionally comparing base vs adapted)."""
    run = Path(run_dir).expanduser()
    if not run.exists():
        raise FileNotFoundError(f"Run directory not found: {run}")
    args_path = run / "args.json"
    args = json.loads(args_path.read_text()) if args_path.exists() else {}
    base_spec = model_path or args.get("model") or args.get("gguf")
    if not base_spec:
        if not args_path.exists():
            raise FileNotFoundError(f"Not a valid Ruskin run directory (missing args.json): {run}")
        raise ValueError(f"Base model path not found in {args_path}; pass --model")
    # Load adapter weights up front so missing adapters fail fast before loading the base GGUF.
    sd = load_adapter_weights(run)

    dev_idx = parse_device(device)
    check_cuda_support(dev_idx)
    torch.cuda.set_device(dev_idx)
    dev = torch.device("cuda", dev_idx)

    resolved_model = resolve_model_path(base_spec)
    print(f"Loading model ({Path(resolved_model).name}) and adapter from {run}...", flush=True)

    g = GGUFModel(resolved_model)
    tok = load_tokenizer(g.path)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    eos_id = tok.eos_token_id
    prompt_ids = _render_prompt(tok, prompt, thinking=thinking)

    total_layers = args.get("layers") or g.config.n_layers
    layers = list(range(total_layers))
    hw = with_model_disk(detect_hardware(dev_idx), g, layers)
    fp = inspect_gguf(g, layers)
    plan = auto_plan(fp, hw, preset="standard", max_ram_gb=max_ram_gb, max_vram_gb=max_vram_gb)

    compute_dtype = default_compute_dtype(dev_idx)
    if compute_dtype == torch.float16 or plan.use_f16:
        from .kernels import f16 as f16_mod
        f16_mod.set_enabled(True)

    model = Model(
        g, layers, rank=int(args.get("rank", 16)), dtype=compute_dtype,
        dense_offload=plan.dense_offload, device=dev,
        ple_cache_mb=plan.ple_cache_mb, ple_ram_resident=plan.ple_ram_resident,
    )
    alpha = float(args.get("alpha", 32.0))
    for mod in model.modules():
        if getattr(mod, "rank", 0):
            mod.scale = alpha / mod.rank

    if (run / "expert_lora.json").exists():
        sel = json.loads((run / "expert_lora.json").read_text())
        for L in model.layers:
            if str(L.layer) in sel["layers"]:
                L.mlp.add_expert_lora(sel["layers"][str(L.layer)]["experts"], sel["rank"], alpha)

    host, split = None, False
    if plan.host_cache_gb > 0:
        hsb = HostTier.compute_slot_bytes(g, layers)
        split = plan.expert_tier == "split"
        host = HostTier(g, layers, n_slots=max(g.config.top_k * 2, int(plan.host_cache_gb * (1 << 30) // hsb)), threads=4)

    provider = StreamingExperts(g, layers, n_slots=plan.slots, device=dev, host=host, pin_gguf=plan.pin_gguf, split=split)
    model.set_experts(provider)

    results: dict[str, str] = {}
    try:
        if compare:
            # Base model: zero all LoRA B matrices (default init)
            print("=== Base model ===", flush=True)
            base_ids = _generate_greedy(model, provider, prompt_ids, max_new_tokens, eos_id, pad_id, tok=tok, stream=True)
            results["base"] = tok.decode(base_ids, skip_special_tokens=True)
            print()

        load_lora_state(model, sd)
        if compare:
            print("=== Adapted model ===", flush=True)
        adapted_ids = _generate_greedy(model, provider, prompt_ids, max_new_tokens, eos_id, pad_id, tok=tok, stream=True)
        results["adapter"] = tok.decode(adapted_ids, skip_special_tokens=True)
    finally:
        provider.close()
        model.close()
    return results
