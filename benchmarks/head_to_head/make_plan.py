#!/usr/bin/env python3
"""Build one shared, pre-tokenized step plan that BOTH engines train on.

Every example is tokenized once, with Ruskin's GGUF tokenizer and the model's own chat template
(`ruskin.data.encode_chat`, enable_thinking=False, loss on the assistant reply). Each seed's plan is a list
of optimizer steps; a step is a list of `rows`, and a row is a list of example indices whose token counts
sum to <= row_len. Rows are filled first-fit in a seeded random order, so a step holds ~tokens_per_step
real tokens with no example split across rows or steps.

Ruskin trains on the flat example list of each step (its own microbatching), Unsloth on the same rows
(one row = one packed or padded sequence). Both therefore see identical token ids, identical loss masks,
identical examples per step and identical step order.

Output (JSON):
  {"meta": {...}, "examples": [[ids, [[s, e], ...]], ...], "eval_loss": [[ids, spans], ...],
   "plans": {"<seed>": [[[ex, ex, ...], [ex, ...], ...], ...]}}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path


def first_fit_steps(lengths: list[int], order: list[int], rows_per_step: int, row_len: int, n_steps: int,
                    lookahead: int = 256, seed: int = 0) -> list:
    """Fill each step's rows first-fit from the front of a seeded queue, looking up to `lookahead` examples
    ahead for ones that still fit (examples skipped stay queued for later steps, in order)."""
    steps: list = []
    queue = list(order)
    epoch = 0
    while len(steps) < n_steps:
        if len(queue) < lookahead:
            epoch += 1
            nxt = list(order)
            random.Random(seed * 100003 + epoch).shuffle(nxt)
            queue.extend(nxt)
        rows: list[list[int]] = [[] for _ in range(rows_per_step)]
        free = [row_len] * rows_per_step
        taken = []
        for qi in range(min(lookahead, len(queue))):
            ex = queue[qi]
            L = lengths[ex]
            slot = next((r for r in range(rows_per_step) if free[r] >= L), None)
            if slot is None:
                continue
            rows[slot].append(ex)
            free[slot] -= L
            taken.append(qi)
        for qi in reversed(taken):
            queue.pop(qi)
        steps.append([r for r in rows if r])
    return steps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True, help="GGUF path (ruskin.data.load_tokenizer) or a saved tokenizer dir")
    ap.add_argument("--train", required=True)
    ap.add_argument("--eval-loss", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens-per-step", type=int, default=8192)
    ap.add_argument("--row-len", type=int, default=1024)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--n-steps", type=int, default=200)
    args = ap.parse_args()

    from ruskin.data import encode_chat, load_jsonl, load_tokenizer

    if args.tokenizer.endswith(".gguf"):
        tok = load_tokenizer(args.tokenizer)
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.tokenizer)

    def enc(rows):
        out = []
        for r in rows:
            ids, spans = encode_chat(tok, r, enable_thinking=False, loss_on="all_assistant")
            if len(ids) > args.max_len:
                raise SystemExit(f"example longer than --max-len ({len(ids)} > {args.max_len}); refusing to truncate")
            if not spans:
                continue
            out.append([ids, [list(s) for s in spans]])
        return out

    train = enc(load_jsonl(args.train))
    ev = enc(load_jsonl(args.eval_loss))
    lengths = [len(x[0]) for x in train]
    rows_per_step = args.tokens_per_step // args.row_len
    plans = {}
    for s in [int(x) for x in args.seeds.split(",")]:
        order = list(range(len(train)))
        random.Random(1000 + s).shuffle(order)
        plans[str(s)] = first_fit_steps(lengths, order, rows_per_step, args.row_len, args.n_steps, seed=s)

    step_tok = [sum(lengths[e] for row in st for e in row) for st in plans[next(iter(plans))]]
    digest = hashlib.sha256(json.dumps([train, ev]).encode()).hexdigest()[:16]
    meta = {
        "tokens_per_step": args.tokens_per_step, "row_len": args.row_len, "rows_per_step": rows_per_step,
        "n_train": len(train), "n_eval_loss": len(ev), "mean_len": sum(lengths) / len(lengths), "max_len_seen": max(lengths),
        "step_tokens_min": min(step_tok), "step_tokens_mean": sum(step_tok) / len(step_tok), "step_tokens_max": max(step_tok),
        "token_digest": digest, "tokenizer": args.tokenizer,
    }
    Path(args.out).write_text(json.dumps({"meta": meta, "examples": train, "eval_loss": ev, "plans": plans}))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
