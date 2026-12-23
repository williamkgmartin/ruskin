#!/usr/bin/env python3
"""Train Unsloth on the shared step plan (make_plan.py), through Unsloth's own patched SFTTrainer so every
Unsloth optimisation stays live (layer-major gradient accumulation for offloaded layers, fused CE, its gradient
checkpointing, block swap).

Symmetry with run_ruskin.py:
  * identical pre-tokenized examples, identical examples per optimizer step, identical step order
    (SequentialSampler over the plan's micro-batches; GA = micro-batches per step);
  * token-mean loss over the whole step (the Trainer's num_items_in_batch);
  * torch AdamW (wd 0, betas .9/.999), grad clip 1.0, the same step-based warmup+cosine lambda as ruskin/trainer.py;
  * LoRA r=16/alpha=32 on the same modules. Ruskin's GGUF holds the GDN input projection fused
    (attn_qkv_gate: qkv+z), so its LoRA has ONE A matrix there; HF splits it into in_proj_qkv / in_proj_z. We tie
    in_proj_z's lora_A to in_proj_qkv's, which makes the two adapters the same function class and the same
    parameter count (and lets the adapter be converted to GGUF exactly).
  * eval loss on the plan's eval_loss rows every --eval-every steps (outside the step timer), snapshots every
    --snap-every steps (outside the step timer).

Batching modes (Unsloth's best correct one is chosen by a sweep):
  packed  : each plan row (<= row_len tokens of whole examples) is one sequence; position_ids restart per example
            (padding-free). Boundary-correct only if the attention + GDN kernels honour position_ids; --check-packing
            measures that.
  naive   : like packed but position_ids run straight through (examples attend across boundaries; classic packing).
  padded  : the step's examples, sorted by length, split into --micro contiguous groups, right-padded.
"""
from __future__ import annotations

import unsloth  # noqa: F401 - must precede transformers/trl/peft

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
from datasets import Dataset
from transformers import TrainerCallback
from trl import SFTConfig, SFTTrainer
from unsloth import FastLanguageModel


def _rss_anon_gb() -> float:
    try:
        for line in open("/proc/self/status"):
            if line.startswith("RssAnon:"):
                return int(line.split()[1]) / (1 << 20)
    except OSError:
        pass
    return float("nan")


def labels_for(ids: list[int], spans: list[list[int]]) -> list[int]:
    lab = [-100] * len(ids)
    for s, e in spans:
        s = max(1, int(s))
        for t in range(s, min(len(ids), int(e))):
            lab[t] = ids[t]
    return lab


def build_micros(plan: dict, seed: int, steps: int, mode: str, rows_per_micro: int, n_micro_padded: int,
                 pad_mult: int) -> tuple[list[dict], int]:
    ex = plan["examples"]
    row_len = plan["meta"]["row_len"]
    micros = []
    ga = None
    for st in plan["plans"][str(seed)][:steps]:
        if mode == "unsloth_packed":
            # Unsloth's own padding-free layout: each micro-batch = ONE row holding whole examples back to back,
            # position_ids restarting per example, packed_seq_lengths marking the documents (varlen attention +
            # GDN cu_seqlens), no attention_mask, no padding.
            if len(st) % rows_per_micro:
                raise SystemExit(f"{len(st)} rows in a step is not a multiple of --rows-per-micro {rows_per_micro}")
            this_ga = len(st) // rows_per_micro
            for m in range(this_ga):
                ids, lab, pos, lens = [], [], [], []
                for row in st[m * rows_per_micro:(m + 1) * rows_per_micro]:
                    for e in row:
                        i, sp = ex[e]
                        ids += i
                        lab += labels_for(i, sp)
                        pos += list(range(len(i)))
                        lens.append(len(i))
                micros.append({"rows": [{"input_ids": ids, "labels": lab, "position_ids": pos}],
                               "pad_to": len(ids), "seq_lengths": lens})
        elif mode in ("packed", "naive"):
            rows = []
            for row in st:
                ids, lab, pos = [], [], []
                for e in row:
                    i, sp = ex[e]
                    ids += i
                    lab += labels_for(i, sp)
                    pos += list(range(len(i))) if mode == "packed" else list(range(len(pos), len(pos) + len(i)))
                rows.append({"input_ids": ids, "labels": lab, "position_ids": pos})
            if len(rows) % rows_per_micro:
                raise SystemExit(f"{len(rows)} rows in a step is not a multiple of --rows-per-micro {rows_per_micro}")
            this_ga = len(rows) // rows_per_micro
            for m in range(this_ga):
                micros.append({"rows": rows[m * rows_per_micro:(m + 1) * rows_per_micro], "pad_to": row_len})
        else:
            items = sorted((ex[e] for row in st for e in row), key=lambda t: len(t[0]))
            n = len(items)
            this_ga = n_micro_padded
            # contiguous split of the length-sorted list into groups with ~equal padded tokens
            bounds, start = [], 0
            for m in range(this_ga):
                end = round((m + 1) * n / this_ga)
                bounds.append((start, end))
                start = end
            for a, b in bounds:
                grp = items[a:b]
                L = max(len(i) for i, _ in grp)
                L = ((L + pad_mult - 1) // pad_mult) * pad_mult
                micros.append({"rows": [{"input_ids": i, "labels": labels_for(i, sp),
                                         "position_ids": list(range(len(i)))} for i, sp in grp], "pad_to": L})
        if ga is None:
            ga = this_ga
        elif ga != this_ga:
            raise SystemExit("gradient accumulation must be constant across steps")
    return micros, ga


class PlanCollator:
    """Collates one plan micro-batch. Exposes torch_call and is pre-marked as wrapped so Unsloth's
    enable_sample_packing installs its model-side packed attention without re-wrapping us (we emit
    packed_seq_lengths ourselves, exactly as its wrapper would)."""

    _unsloth_packing_wrapped = True

    def __init__(self, pad_id: int, mode: str):
        self.fn = make_collator(pad_id, mode)
        self.mode = mode

    def torch_call(self, features):
        return self.fn(features)

    def __call__(self, features):
        return self.fn(features)


def make_collator(pad_id: int, mode: str):
    def collate(features):
        assert len(features) == 1, "per_device_train_batch_size must be 1 (a feature is one micro-batch)"
        mb = features[0]
        if mode == "unsloth_packed":
            r = mb["rows"][0]
            return {
                "input_ids": torch.tensor([r["input_ids"]], dtype=torch.long),
                "labels": torch.tensor([r["labels"]], dtype=torch.long),
                "position_ids": torch.tensor([r["position_ids"]], dtype=torch.long),
                "packed_seq_lengths": torch.tensor(mb["seq_lengths"], dtype=torch.int32),
            }
        L = mb["pad_to"]
        ids, lab, pos, am = [], [], [], []
        for r in mb["rows"]:
            n = len(r["input_ids"])
            p = L - n
            ids.append(r["input_ids"] + [pad_id] * p)
            lab.append(r["labels"] + [-100] * p)
            if mode == "padded":
                pos.append(r["position_ids"] + list(range(n, L)))
                am.append([1] * n + [0] * p)
            else:
                # pad tail is its own (masked-out) segment
                pos.append(r["position_ids"] + list(range(p)))
        out = {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "labels": torch.tensor(lab, dtype=torch.long),
            "position_ids": torch.tensor(pos, dtype=torch.long),
        }
        if mode == "padded":
            out["attention_mask"] = torch.tensor(am, dtype=torch.long)
        return out
    return collate


@torch.no_grad()
def eval_loss(model, rows: list) -> dict:
    model.eval()
    t0 = time.perf_counter()
    tot, ntok = 0.0, 0
    for ids, spans in rows:
        lab = labels_for(ids, spans)
        n = sum(1 for x in lab[1:] if x != -100)
        if n == 0:
            continue
        out = model(input_ids=torch.tensor([ids], device="cuda"), labels=torch.tensor([lab], device="cuda"))
        tot += float(out.loss.item()) * n
        ntok += n
    model.train()
    return {"eval_loss": tot / max(1, ntok), "eval_tokens": ntok, "eval_s": round(time.perf_counter() - t0, 2)}


@torch.no_grad()
def check_packing(model, plan: dict, n_rows: int = 2) -> dict:
    """Per-example loss: alone vs inside a packed row (position_ids restart) vs naive packing."""
    model.eval()
    ex = plan["examples"]
    rows = plan["plans"]["0"][0][:n_rows]
    res = {"unsloth_packed_max_abs": 0.0, "packed_max_abs": 0.0, "naive_max_abs": 0.0, "n": 0, "pairs": []}
    for row in rows:
        ids_all, pos_p, pos_n, segs, lens = [], [], [], [], []
        for e in row:
            i, sp = ex[e]
            segs.append((len(ids_all), i, sp))
            ids_all += i
            pos_p += list(range(len(i)))
            lens.append(len(i))
        pos_n = list(range(len(ids_all)))
        for off, i, sp in segs:
            lab = labels_for(i, sp)
            alone = float(model(input_ids=torch.tensor([i], device="cuda"), labels=torch.tensor([lab], device="cuda")).loss)
            full_lab = [-100] * len(ids_all)
            full_lab[off:off + len(i)] = lab
            kw = dict(input_ids=torch.tensor([ids_all], device="cuda"), labels=torch.tensor([full_lab], device="cuda"))
            upk = float(model(**kw, position_ids=torch.tensor([pos_p], device="cuda"),
                              packed_seq_lengths=torch.tensor(lens, dtype=torch.int32, device="cuda")).loss)
            packed = float(model(**kw, position_ids=torch.tensor([pos_p], device="cuda")).loss)
            naive = float(model(**kw, position_ids=torch.tensor([pos_n], device="cuda")).loss)
            res["unsloth_packed_max_abs"] = max(res["unsloth_packed_max_abs"], abs(upk - alone))
            res["packed_max_abs"] = max(res["packed_max_abs"], abs(packed - alone))
            res["naive_max_abs"] = max(res["naive_max_abs"], abs(naive - alone))
            res["n"] += 1
            res["pairs"].append([round(alone, 5), round(upk, 5), round(packed, 5), round(naive, 5)])
    model.train()
    return res


# No SFTTrainer subclass: Unsloth runs its layer-major gradient accumulation only when nothing overrides a Trainer
# method (unsloth/models/_layer_major_ga.py, _trainer_ok). Order, schedule and logging go through public arguments.
def plan_scheduler(optimizer, total: int, warm: int):
    def lam(s: int) -> float:  # == ruskin/trainer.py with --steps
        progress = min(1.0, s / max(1, total))
        return min(1.0, (s + 1) / max(1, warm)) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lam)


class Bench(TrainerCallback):
    def __init__(self, out: Path, plan: dict, step_tokens: list[int], eval_every: int, snap_every: int,
                 total: int, do_eval: bool):
        self.out, self.plan, self.step_tokens = out, plan, step_tokens
        self.eval_every, self.snap_every, self.total, self.do_eval = eval_every, snap_every, total, do_eval
        self.log = open(out / "log.jsonl", "a")
        self.snap_dir = out / "snapshots"
        self.snap_dir.mkdir(parents=True, exist_ok=True)
        self.t0 = None
        self.clock = 0.0
        self.model = None

    def _write(self, rec):
        self.log.write(json.dumps(rec) + "\n")
        self.log.flush()

    def on_train_begin(self, args, state, control, model=None, **kw):
        self.model = model
        # reference: the step-1 examples, one at a time, unpacked (same numerics path as the eval loss)
        ex = self.plan["examples"]
        st1 = [ex[e] for row in self.plan["plans"][str(args.seed)][0] for e in row]
        r = eval_loss(model, st1)
        self._write({"step": 1, "step1_ref_loss": r["eval_loss"], "step1_ref_tokens": r["eval_tokens"]})
        print(f"step-1 reference loss (unpacked, no grad) {r['eval_loss']:.5f}", flush=True)
        if self.do_eval:
            r = eval_loss(model, self.plan["eval_loss"])
            r["step"] = 0
            print(f"eval step 0 loss {r['eval_loss']:.5f} ({r['eval_s']}s)", flush=True)
            self._write(r)

    profile_step = 0
    _prof = None

    def on_step_begin(self, args, state, control, **kw):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        if self.profile_step and state.global_step + 1 == self.profile_step:
            self._prof = torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA])
            self._prof.__enter__()
        self.t0 = time.perf_counter()

    def on_step_end(self, args, state, control, model=None, **kw):
        torch.cuda.synchronize()
        dt = time.perf_counter() - self.t0
        if self._prof is not None:
            p, self._prof = self._prof, None
            p.__exit__(None, None, None)
            (self.out / "profile_cuda.txt").write_text(
                p.key_averages().table(sort_by="cuda_time_total", row_limit=80, max_name_column_width=90))
            rows = [{"name": e.key, "cuda_us": e.device_time_total, "self_cuda_us": e.self_device_time_total,
                     "count": e.count} for e in p.key_averages()]
            (self.out / "profile_cuda.json").write_text(json.dumps(rows))
            p.export_chrome_trace(str(self.out / "trace.json"))
            import gzip, shutil as _sh
            with open(self.out / "trace.json", "rb") as fi, gzip.open(self.out / "trace.json.gz", "wb") as fo:
                _sh.copyfileobj(fi, fo)
            (self.out / "trace.json").unlink()
        self.clock += dt
        step = state.global_step
        ntok = self.step_tokens[step - 1]
        lm = {}
        try:
            from unsloth_zoo.block_swap_layer_major import layer_major_stats
            lm = layer_major_stats()
        except Exception:
            pass
        rec = {"step": step, "tokens": ntok, "step_s": round(dt, 4), "tok_s": round(ntok / dt, 2),
               "train_clock_s": round(self.clock, 3), "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1 << 30), 3),
               "reserved_vram_gb": round(torch.cuda.max_memory_reserved() / (1 << 30), 3),
               "rss_anon_gb": round(_rss_anon_gb(), 2), "layer_major": lm}
        self._write(rec)
        print(f"step {step}/{self.total} tok {ntok} {dt:.2f}s {ntok / dt:.0f} tok/s vram {rec['peak_vram_gb']:.2f}GiB "
              f"anon {rec['rss_anon_gb']:.1f}GiB lm_windows {lm.get('windows')} aborts {lm.get('aborts')}", flush=True)
        m = model or self.model
        if self.do_eval and (step % self.eval_every == 0 or step == self.total):
            r = eval_loss(m, self.plan["eval_loss"])
            r["step"] = step
            print(f"eval step {step} loss {r['eval_loss']:.5f} ({r['eval_s']}s)", flush=True)
            self._write(r)
        if self.snap_every and (step % self.snap_every == 0 or step == self.total):
            d = self.snap_dir / f"step_{step:04d}"
            m.save_pretrained(str(d))
            with open(self.snap_dir / "manifest.jsonl", "a") as mf:
                mf.write(json.dumps({"step": step, "dir": str(d)}) + "\n")

    def on_log(self, args, state, control, logs=None, **kw):
        if logs and "loss" in logs:
            self._write({"step": state.global_step, "loss": logs["loss"], "lr": logs.get("learning_rate"),
                         "grad_norm": logs.get("grad_norm")})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batching", default="unsloth_packed", choices=["unsloth_packed", "packed", "naive", "padded"])
    ap.add_argument("--rows-per-micro", type=int, default=2, help="packed/naive: plan rows per micro-batch")
    ap.add_argument("--micro", type=int, default=4, help="padded: micro-batches per step")
    ap.add_argument("--pad-mult", type=int, default=64)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--optim", default="adamw_torch")
    ap.add_argument("--offload-layers", default="auto")
    ap.add_argument("--no-tie-gdn-a", action="store_true")
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--snap-every", type=int, default=10)
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--check-packing", action="store_true", help="only measure packing boundary correctness")
    ap.add_argument("--eval-only-step0", action="store_true")
    ap.add_argument("--stock", action="store_true", help="leave out the two workarounds for Unsloth 2026.12.13")
    ap.add_argument("--max-seq", type=int, default=0)
    ap.add_argument("--profile-step", type=int, default=0, help="torch.profiler over this optimizer step")
    args = ap.parse_args()

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    plan = json.loads(Path(args.plan).read_text())
    gguf = Path(os.path.abspath(args.gguf))
    off = int(args.offload_layers) if args.offload_layers.isdigit() else args.offload_layers

    if not args.stock:
        # Unsloth 2026.12.13 pins offloaded layers only up to the RAM still free after they are loaded, unless the host
        # has no swap, where it pins them all (block_swap._pack_registered). They are resident either way: pin them.
        import unsloth_zoo.block_swap as BS
        BS._host_swaps = lambda: False
    t_run0 = time.perf_counter()
    model, tokenizer = FastLanguageModel.from_pretrained(
        **(dict(model_name=str(gguf)) if gguf.is_dir() else
           dict(model_name=str(gguf.parent), gguf_file=gguf.name, gguf_packed=True)), offload_layers=off,
        max_seq_length=args.max_seq or plan["meta"]["row_len"] * (args.rows_per_micro if args.batching == "unsloth_packed" else 1),
        load_in_4bit=False, dtype=torch.bfloat16,
    )
    load_s = time.perf_counter() - t_run0
    print(f"Loaded GGUF in {load_s:.1f}s | VRAM {torch.cuda.memory_allocated() / (1 << 30):.2f} GiB", flush=True)

    leafs = sorted({n.split(".")[-1] for n, m in model.named_modules()
                    if isinstance(m, torch.nn.Linear) or "Linear" in type(m).__name__})
    cands = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_qkvz", "in_proj_z", "out_proj",
             "gate_proj", "up_proj", "down_proj", "key_proj", "value_proj"]
    targets = [c for c in cands if c in leafs]
    model = FastLanguageModel.get_peft_model(
        model, r=args.rank, lora_alpha=args.alpha, lora_dropout=0, bias="none",
        use_gradient_checkpointing="unsloth", random_state=args.seed,
        target_modules=targets, target_parameters=[],
    )
    tied = 0
    if not args.no_tie_gdn_a:
        mods = dict(model.named_modules())
        for name, mod in mods.items():
            if name.endswith("linear_attn.in_proj_z") and hasattr(mod, "lora_A"):
                q = mods.get(name[: -len("in_proj_z")] + "in_proj_qkv")
                if q is not None and hasattr(q, "lora_A"):
                    mod.lora_A["default"].weight = q.lora_A["default"].weight
                    tied += 1
    uniq = {id(p): p for p in model.parameters() if p.requires_grad}
    trainable = sum(p.numel() for p in uniq.values())
    print(f"targets={targets} tied_gdn_A={tied} trainable={trainable} ({trainable / 1e6:.2f}M)", flush=True)

    meta = {**vars(args), "unsloth": getattr(unsloth, "__version__", "?"), "torch": torch.__version__,
            "load_s": round(load_s, 2), "trainable": trainable, "tied_gdn_A": tied, "targets": targets,
            "plan_meta": plan["meta"], "env": {k: v for k, v in os.environ.items() if k.startswith("UNSLOTH")}}
    (out / "bench_meta.json").write_text(json.dumps(meta, indent=2))

    micros, ga = build_micros(plan, args.seed, args.steps, args.batching, args.rows_per_micro, args.micro, args.pad_mult)
    ex = plan["examples"]
    step_tokens = [sum(len(ex[e][0]) for row in st for e in row) for st in plan["plans"][str(args.seed)][: args.steps]]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    ds = Dataset.from_list(micros)
    print(f"{len(micros)} micro-batches, GA={ga}, batching={args.batching}", flush=True)

    cfg = SFTConfig(
        output_dir=str(out / "hf_out"), per_device_train_batch_size=1, gradient_accumulation_steps=ga,
        max_steps=args.steps, learning_rate=args.lr, warmup_steps=args.warmup, lr_scheduler_type="cosine",
        weight_decay=0.0, max_grad_norm=1.0, adam_beta1=0.9, adam_beta2=0.999, adam_epsilon=1e-8,
        bf16=True, logging_steps=1, save_strategy="no", optim=args.optim, seed=args.seed, report_to="none",
        remove_unused_columns=False, train_sampling_strategy="sequential", dataloader_num_workers=0, max_length=None, dataset_kwargs={"skip_prepare_dataset": True},
    )
    cb = Bench(out, plan, step_tokens, args.eval_every, args.snap_every, args.steps,
               not args.no_eval)
    cb.profile_step = args.profile_step
    trainer = SFTTrainer(model=model, processing_class=tokenizer, train_dataset=ds,
                          data_collator=PlanCollator(pad_id, args.batching), args=cfg, callbacks=[cb])
    trainer.create_optimizer()
    trainer.lr_scheduler = plan_scheduler(trainer.optimizer, args.steps, args.warmup)
    if args.batching == "unsloth_packed":
        from unsloth.utils.packing import enable_sample_packing
        enable_sample_packing(model, trainer)
        meta["unsloth_sample_packing"] = True
    if args.check_packing:
        r = check_packing(model, plan)
        (out / "packing_check.json").write_text(json.dumps(r, indent=2))
        print("PACKING_CHECK", json.dumps({k: v for k, v in r.items() if k != "pairs"}), flush=True)
        return
    if args.eval_only_step0:
        r = eval_loss(model, plan["eval_loss"])
        (out / "step0_eval.json").write_text(json.dumps(r, indent=2))
        print("STEP0_EVAL", json.dumps(r), flush=True)
        return
    order = [i for i in trainer._get_train_sampler()]
    assert order == list(range(len(micros))), "the trainer would not follow the plan's order"
    if not args.stock:
        # Unsloth's own resume hook (portable_resume) shadows this method on the trainer, which its layer-major check
        # refuses without a message. It only matters when saving optimizer state; these runs save none.
        trainer.__dict__.pop("_save_optimizer_and_scheduler", None)
        trainer.__dict__.pop("_unsloth_layout_save", None)
    try:
        from unsloth.models import _layer_major_ga as LM
        from unsloth_zoo.block_swap import BlockSwap  # noqa: F401
        print("layer-major trainer check:", LM._trainer_ok(trainer), "instance override:", LM._instance_overrides(trainer), flush=True)
    except Exception as exc:
        print("layer-major check unavailable:", exc, flush=True)
    trainer.train()
    meta["total_wall_s"] = round(time.perf_counter() - t_run0, 2)
    (out / "bench_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"UNSLOTH_PLAN_DONE wall_s={meta['total_wall_s']}", flush=True)


if __name__ == "__main__":
    main()
