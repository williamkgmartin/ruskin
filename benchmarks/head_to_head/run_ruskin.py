#!/usr/bin/env python3
"""Train Ruskin on a shared step plan (make_plan.py): identical examples per step, fixed step count,
step-based cosine schedule, in-run eval loss every --eval-every steps (eval time excluded from the train clock),
adapter snapshots every --snap-every steps.

No library code is modified. Two hooks:
  * ruskin.trainer._select_step_batch -> returns the plan's examples for the next step (looked up by token ids,
    so a tokenization mismatch between the plan and Ruskin's own encoder fails loudly instead of silently);
  * ruskin.trainer.save_adapter_weights -> also copies the adapter to snapshots/step_XXXX.safetensors.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-data", required=True, help="the same train.jsonl the plan was built from")
    ap.add_argument("--eval-data", required=True, help="eval_loss.jsonl (the plan's eval_loss rows)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--preset", default="standard", choices=["standard", "fast"])
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--expert-lora-k", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--snap-every", type=int, default=10)
    ap.add_argument("--max-ram-gb", type=float, default=0.0)
    ap.add_argument("--max-vram-gb", type=float, default=0.0)
    ap.add_argument("--no-eval", action="store_true", help="speed-only run (sweeps / profiling)")
    ap.add_argument("--profile-step", type=int, default=0, help="torch.profiler over this step (needs steps > it)")
    ap.add_argument("--count-syncs", type=int, default=0, help="count host-sync call sites during this step")
    ap.add_argument("--extra", default="", help="JSON dict of extra TrainConfig fields")
    args = ap.parse_args()

    plan = json.loads(Path(args.plan).read_text())
    examples = plan["examples"]
    steps = plan["plans"][str(args.seed)][: args.steps]
    if len(steps) < args.steps:
        raise SystemExit(f"plan has only {len(steps)} steps for seed {args.seed}")
    step_ex = [[e for row in st for e in row] for st in steps]

    out = Path(args.out).resolve()
    snap_dir = out / "snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)

    import ruskin.trainer as rt

    state = {"k": 0, "lookup": None, "checked": 0, "prof": None}

    def _profile_hook(k: int) -> None:
        """Called at the start of step k+1: profile exactly step --profile-step (1-based)."""
        if not args.profile_step:
            return
        import torch
        if k + 1 == args.profile_step:
            torch.cuda.synchronize()
            state["prof"] = torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA])
            state["prof"].__enter__()
        elif k == args.profile_step and state["prof"] is not None:
            torch.cuda.synchronize()
            p = state["prof"]
            p.__exit__(None, None, None)
            state["prof"] = None
            (out / "profile_cuda.txt").write_text(
                p.key_averages().table(sort_by="cuda_time_total", row_limit=80, max_name_column_width=90))
            rows = [{"name": e.key, "cuda_us": e.device_time_total, "self_cuda_us": e.self_device_time_total,
                     "count": e.count} for e in p.key_averages()]
            (out / "profile_cuda.json").write_text(json.dumps(rows))
            p.export_chrome_trace(str(out / "trace.json"))
            import gzip, shutil as _sh
            with open(out / "trace.json", "rb") as fi, gzip.open(out / "trace.json.gz", "wb") as fo:
                _sh.copyfileobj(fi, fo)
            (out / "trace.json").unlink()

    def _sync_hook(k: int) -> None:
        """Count host-sync-causing tensor calls by call site during step --count-syncs (1-based)."""
        if not args.count_syncs:
            return
        import collections
        import sys as _sys
        import torch
        T = torch.Tensor
        if k + 1 == args.count_syncs:
            counts = collections.Counter()
            state["sync_counts"] = counts
            orig = {}

            def wrap(name):
                fn = getattr(T, name)
                orig[name] = fn

                def w(self, *a, **kw):
                    if self.is_cuda and name != "to":
                        f = _sys._getframe(1)
                        counts[(name, f.f_code.co_filename.split("ruskin/")[-1], f.f_lineno, f.f_code.co_name)] += 1
                    elif name == "to" and not self.is_cuda and any(
                            (isinstance(x, (str, torch.device)) and "cuda" in str(x)) for x in list(a) + list(kw.values())):
                        f = _sys._getframe(1)
                        counts[("h2d .to", f.f_code.co_filename.split("ruskin/")[-1], f.f_lineno, f.f_code.co_name)] += 1
                    return fn(self, *a, **kw)
                setattr(T, name, w)

            for n in ("item", "tolist", "__int__", "__bool__", "__float__", "__index__", "cpu", "to"):
                wrap(n)
            state["sync_orig"] = orig
        elif k == args.count_syncs and "sync_orig" in state:
            for n, fn in state.pop("sync_orig").items():
                setattr(T, n, fn)
            c = state["sync_counts"]
            lines = [f"{v:6d}  {n:8s} {f}:{l} ({fn})" for (n, f, l, fn), v in c.most_common(60)]
            (out / "sync_sites.txt").write_text(f"total {sum(c.values())}\n" + "\n".join(lines) + "\n")

    def _plan_peek(train, order, pos, examples_per_step, max_step_tokens=0):
        # called after _plan_select advanced k: the following step's examples, for the read-ahead hint
        k = state["k"]
        if k >= len(step_ex) or state["lookup"] is None:
            return []
        return [state["lookup"][tuple(examples[e][0])][0] for e in step_ex[k]]

    def _plan_select(train, order, pos, examples_per_step, max_step_tokens=0):
        _profile_hook(state["k"])
        _sync_hook(state["k"])
        if state["lookup"] is None:
            lk: dict[tuple, list[int]] = {}
            for i, (ids, _spans) in enumerate(train):
                lk.setdefault(tuple(ids), []).append(i)
            state["lookup"] = lk
        k = state["k"]
        if k >= len(step_ex):
            raise RuntimeError(f"trainer asked for step {k + 1} but the plan has {len(step_ex)}")
        idx = []
        for e in step_ex[k]:
            ids, spans = examples[e]
            hit = state["lookup"].get(tuple(ids))
            if not hit:
                raise RuntimeError(f"plan example {e} not found in Ruskin's encoded train set: tokenization mismatch")
            ti = hit[0]
            # loss spans must match too (assistant-only mask)
            from ruskin.data import normalize_spans
            if normalize_spans(train[ti][0], train[ti][1]) != normalize_spans(ids, [tuple(s) for s in spans]):
                raise RuntimeError(f"plan example {e}: loss spans differ from Ruskin's")
            idx.append(ti)
        state["k"] = k + 1
        state["checked"] += len(idx)
        return idx, pos

    rt._select_step_batch = _plan_select
    rt._peek_step_batch = _plan_peek

    orig_save = rt.save_adapter_weights
    log_path = out / "log.jsonl"

    def _last_step() -> int:
        if not log_path.exists():
            return 0
        last = 0
        for ln in log_path.read_text().splitlines():
            try:
                r = json.loads(ln)
            except Exception:
                continue
            if "tokens" in r and "step" in r:
                last = int(r["step"])
        return last

    def _patched_save(sd, path):
        res = orig_save(sd, path)
        step = _last_step()
        if step > 0 and args.snap_every and (step % args.snap_every == 0 or step == args.steps):
            dst = snap_dir / f"step_{step:04d}.safetensors"
            shutil.copy2(path, dst)
            with open(snap_dir / "manifest.jsonl", "a") as mf:
                mf.write(json.dumps({"step": step, "path": str(dst)}) + "\n")
        return res

    rt.save_adapter_weights = _patched_save

    extra = json.loads(args.extra) if args.extra else {}
    cfg = rt.TrainConfig(
        model=args.model,
        data=args.train_data,
        eval_data=args.eval_data,  # always: without it Ruskin holds out train rows
        eval_n=len(plan["eval_loss"]),
        out=str(out),
        preset=args.preset,
        tokens_per_step=plan["meta"]["tokens_per_step"],
        max_len=plan["meta"]["row_len"],
        truncate=False,
        loss_on="all_assistant",
        token_mean=True,
        rank=args.rank,
        alpha=args.alpha,
        lr=args.lr,
        warmup=args.warmup,
        expert_lora_k=args.expert_lora_k,
        steps=args.steps,
        time_budget_min=0.0,
        eval_every=0 if args.no_eval else args.eval_every,
        ckpt_every=0,
        save_every=args.snap_every,
        auto_export=False,
        max_ram_gb=args.max_ram_gb,
        seed=args.seed,
        **({"max_vram_gb": args.max_vram_gb} if args.max_vram_gb > 0 else {}),
        **extra,
    )
    meta = {**vars(args), "plan_meta": plan["meta"], "t_start_epoch": time.time()}
    (out / "bench_meta.json").write_text(json.dumps(meta, indent=2))
    t0 = time.perf_counter()
    rt.run_train(cfg)
    meta["total_wall_s"] = round(time.perf_counter() - t0, 2)
    meta["plan_examples_checked"] = state["checked"]
    meta["plan_steps_used"] = state["k"]
    (out / "bench_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"RUSKIN_PLAN_DONE steps={state['k']} examples_checked={state['checked']} wall_s={meta['total_wall_s']}", flush=True)


if __name__ == "__main__":
    main()
