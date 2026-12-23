#!/usr/bin/env python3
"""Score every engine's snapshots with one evaluator (Ruskin's forward pass) on the same held-out rows.
Unsloth adapters are converted exactly (unsloth_to_ruskin; in_proj_z's lora_A is tied). eval_exact = share of rows whose
whole answer is the argmax at every position, i.e. what greedy decoding would produce.
  score.py MODEL EVAL.jsonl RUNS_DIR OUT.json STEPS NAME,NAME,..."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from safetensors.torch import load_file, save_file
from unsloth_to_ruskin import convert


def _evaluate_packed(model, provider, examples, tokens_per_micro, pad_id, micro_cost=256, token_mean=True, group=32768) -> dict:
    """ruskin.trainer.evaluate on packed (padding-free) rows, as Ruskin trains, sweeping the experts once per ``group`` tokens."""
    import torch
    from ruskin.arch.model import layer_major_eval, lm_loss
    from ruskin.runtime.packed import pack_micros
    from ruskin.trainer import head_argmax, make_indexed_step
    micros, micro_ex = make_indexed_step(examples, list(range(len(examples))), tokens_per_micro, pad_id, token_mean, micro_cost)
    lens = []
    for mb in micros:
        lens.append(mb.lengths.tolist())
    packed, k = [], 0
    micros2 = pack_micros(micros, 4096)
    for mb in micros2:  # the example lengths inside each packed row, in order
        L, n = [], 0
        while n < mb.ids.numel():
            L += lens[k]; n += sum(lens[k]); k += 1
        assert n == mb.ids.numel()
        packed.append(L)
    assert k == len(lens) and sum(map(len, packed)) == len(examples)
    st, dev = {"correct": 0, "tokens": 0, "exact": 0, "n": 0}, model._device

    def loss_fn(m, h):
        mb = micros2[m]
        loss, _ = lm_loss(model, h, mb.ids, mb.weights, grad=False)
        mask = mb.weights[:, 1:].to(dev) > 0
        ok = torch.zeros_like(mask)
        ok[mask] = head_argmax(model, h[:, :-1][mask]) == mb.ids[:, 1:].to(dev)[mask]
        ex = torch.repeat_interleave(torch.arange(len(packed[m])), torch.tensor(packed[m]))[1:].to(dev)  # example of each target
        wrong = torch.zeros(len(packed[m]), dtype=torch.long, device=dev).index_add_(0, ex, (mask & ~ok)[0].long())
        st["correct"] += ok.sum().item(); st["tokens"] += mask.sum().item()
        st["exact"] += (wrong == 0).sum().item(); st["n"] += len(packed[m])
        return loss

    loss, i = 0.0, 0
    while i < len(micros2):
        j, n = i, 0
        while j < len(micros2) and (j == i or n + micros2[j].ids.numel() <= group):
            n += micros2[j].ids.numel(); j += 1
        loss = loss + layer_major_eval(model, [mb.ids for mb in micros2[i:j]], lambda m, h, i=i: loss_fn(i + m, h), provider,
                                       batched_ffn=True, pad_id=pad_id, lengths=[mb.lengths for mb in micros2[i:j]])
        i = j
    return {"eval_loss": float(loss), "eval_tok_acc": st["correct"] / st["tokens"], "eval_exact": st["exact"] / st["n"], "scored_tokens": st["tokens"]}


def eval_loss_ruskin(
    model_path: str,
    eval_loss_jsonl: Path,
    adapter_paths: list[tuple[str, str]],
    out_json: Path,
    max_len: int = 1024,
    rank: int = 16,
    alpha: float = 32.0,
    expert_lora_json: str = "",
    max_ram_gb: float = 0.0,
) -> dict:
    """Evaluate base + multiple Ruskin-format safetensors adapters in ONE model load."""
    import torch
    from ruskin.arch.model import Model
    from ruskin.data import encode_chat, load_jsonl, load_tokenizer
    from ruskin.export import load_adapter_weights
    from ruskin.gguf_file import GGUFModel
    from ruskin.planner import auto_plan, detect_hardware, inspect_gguf
    from ruskin.runtime.streaming import StreamingExperts
    from ruskin.trainer import _resolve_expert_slots, load_lora_state

    dev = torch.device("cuda")
    g = GGUFModel(model_path)
    tok = load_tokenizer(model_path)
    pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    rows = load_jsonl(eval_loss_jsonl)
    test = []
    for r in rows:
        ids, spans = encode_chat(tok, r, enable_thinking=False, loss_on="all_assistant")
        if spans:
            test.append((ids[:max_len], spans))

    fp = inspect_gguf(g, list(range(g.config.n_layers)))
    hw = detect_hardware()
    plan = auto_plan(fp, hw, preset="standard", max_ram_gb=max_ram_gb, tokens_per_step=8192, rank=rank)
    layers = list(range(g.config.n_layers))
    model = Model(
        g, layers, rank=rank, dtype=torch.bfloat16, dense_offload=plan.dense_offload, device=dev,
        ple_cache_mb=plan.ple_cache_mb, ple_ram_resident=plan.ple_ram_resident,
    )
    for mod in model.modules():
        if getattr(mod, "rank", 0):
            mod.scale = alpha / mod.rank
    if expert_lora_json and Path(expert_lora_json).exists():
        sel = json.loads(Path(expert_lora_json).read_text())
        for L in model.layers:
            L.mlp.add_expert_lora(sel["layers"][str(L.layer)]["experts"], sel["rank"], alpha)
    torch.cuda.empty_cache()
    free_vram, _ = torch.cuda.mem_get_info()
    slot_bytes = max(sum(g.expert_slices(l, p)[0].shape[1] for p in ("gate", "up", "down")) for l in layers)
    slot_bytes = (slot_bytes + 255) // 256 * 256
    c = g.config
    n_slots, _, _ = _resolve_expert_slots(
        plan_slots=plan.slots, plan_reserve_gb=plan.reserve_gb, cfg_slots=0, cfg_reserve_gb=0.0,
        free_vram_bytes=free_vram, slot_bytes=slot_bytes, expert_lora_bytes=0,
        max_slots=len(layers) * c.n_experts, min_slots=c.top_k * 2, extra_reserve_gb=3.0,
    )
    # Same RAM tier as the trainer; without it every pass rereads the experts from disk.
    from ruskin.runtime.host_tier import HostTier
    from ruskin.trainer import split_host_slots
    host, split, hgb = None, plan.expert_tier == "split", plan.host_cache_gb or 0.0
    if hgb > 0:
        hs = (split_host_slots(n_slots, len(layers), c.n_experts) if split
              else max(c.top_k * 2, int(hgb * (1 << 30) // max(1, HostTier.compute_slot_bytes(g, layers)))))
        host = HostTier(g, layers, n_slots=hs)
    print(f"tier={plan.expert_tier} host_gb={hgb:.1f} host_slots={host.n_slots if host else 0} gpu_slots={n_slots} pin={plan.pin_gguf}", flush=True)
    provider = StreamingExperts(g, layers, n_slots=n_slots, device=dev, host=host, pin_gguf=plan.pin_gguf, split=split)
    if split and model._ple_table is not None:
        model._ple_table.keep_pages = True
    if model._ple_table is not None:  # the rows' table entries in one sequential pass, as the trainer does
        t0 = time.perf_counter()
        model._ple_table.preload([t[0] for t in test], 4 << 30)
        if model._ple_table._preloader is not None:  # None: the whole table is already in RAM
            model._ple_table._preloader.join()
        held = model._ple_table._held
        print(f"PLE rows preloaded: {0 if held is None else len(held[0])} in {time.perf_counter() - t0:.0f}s", flush=True)
    model.set_experts(provider)
    model.eval()

    evaluate = _evaluate_packed

    results = {"n": len(test), "eval_loss_jsonl": str(eval_loss_jsonl), "losses": {}}

    def _run_one(label: str):
        t0 = time.perf_counter()
        r = evaluate(model, provider, test, plan.tokens_per_micro, pad, micro_cost=256, token_mean=True)
        torch.cuda.empty_cache()
        r["eval_s"] = round(time.perf_counter() - t0, 2)
        results["losses"][label] = r
        print(f"  LOSS [{label:28s}] loss={r['eval_loss']:.4f} tok_acc={r['eval_tok_acc']:.4f} ({r['eval_s']:.1f}s)", flush=True)
        out_json.write_text(json.dumps(results, indent=2))

    # Zero-adapter base eval
    _run_one("base")

    for label, path in adapter_paths:
        sd = load_adapter_weights(path)
        load_lora_state(model, sd)
        _run_one(label)
        for n, p in model.named_parameters():
            if n.endswith((".B", ".B_gu", ".B_d")) and p.requires_grad:
                p.data.zero_()

    provider.close()
    model.close()
    return results


def main() -> None:
    model, ev, runs, out, steps, names = sys.argv[1:7]
    runs, pairs = Path(runs), []
    names = names.split(",")
    tmpl = load_file(str(next((runs / n / "snapshots").glob("step_*.safetensors") for n in names if "unsloth" not in n).__next__()))
    for step in map(int, steps.split(",")):
        for n in names:
            d = runs / n / "snapshots"
            p = d / f"step_{step:04d}.safetensors"
            if "unsloth" in n:
                sd = convert(d / f"step_{step:04d}", model)
                assert set(sd) == set(tmpl), (n, sorted(set(sd) ^ set(tmpl))[:4])
                assert all(sd[k].shape == tmpl[k].shape for k in tmpl)
                p = d / f"conv_{step:04d}.safetensors"
                save_file({k: sd[k].to(tmpl[k].dtype).contiguous() for k in tmpl}, str(p))
            pairs.append((f"{n}@{step}", str(p)))
    eval_loss_ruskin(model, Path(ev), pairs, Path(out))
    print("SCORED", len(pairs))


if __name__ == "__main__":
    main()
