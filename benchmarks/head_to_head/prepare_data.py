#!/usr/bin/env python3
"""Build the ChemProt files both engines use, from bigbio/chemprot on Hugging Face (we do not redistribute them).

  python prepare_data.py --tokenizer MODEL.gguf --out data
train.jsonl      official train + validation, examples of at most 1,024 tokens
eval_loss.jsonl  256 test examples, stored in the plan (the runs here train with --no-eval, so they are not scored)
eval_2048.jsonl  2,048 test examples, none of them in train: every reported score comes from these
The SHA-256 of each file is checked against the files behind the published results.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

SEED = 0
SHA256 = {
    "train.jsonl": "f4ac34f9317e11744b20503c61c7278e26c8da414d7cab3e78a5a0a67276e36e",
    "eval_loss.jsonl": "b1c2980b338934e9719f303fae7b606a8c8c186378de10c5da391a046330b11d",
    "eval_2048.jsonl": "79e527f899d344e8d5e70179a1b428ad0265a4a122472c4b5ef3a888ed41cd52",
}

CHEMPROT_LABELS = {
    "UPREGULATOR": "CPR:3",
    "DOWNREGULATOR": "CPR:4",
    "AGONIST": "CPR:5",
    "ANTAGONIST": "CPR:6",
    "SUBSTRATE": "CPR:9",
    "CPR:3": "CPR:3",
    "CPR:4": "CPR:4",
    "CPR:5": "CPR:5",
    "CPR:6": "CPR:6",
    "CPR:9": "CPR:9",
}
CHEMPROT_PROMPT_HDR = (
    "Classify the relationship between the marked <chemical> and <gene> entities in this biomedical sentence.\n"
    "Valid labels:\n"
    "- CPR:3 (upregulator, activator, or indirect upregulator)\n"
    "- CPR:4 (downregulator, inhibitor, or indirect downregulator)\n"
    "- CPR:5 (agonist)\n"
    "- CPR:6 (antagonist)\n"
    "- CPR:9 (substrate, product of, or substrate/product)\n"
    "- NONE (no evaluated regulatory/substrate interaction between them)\n\n"
    "Respond with only the label (e.g., CPR:4 or NONE)."
)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _extract_sentence(full_text: str, s1: int, e1: int, s2: int, e2: int) -> tuple[str, int, int, int, int] | None:
    """Return the sentence (or tight window) spanning [min(s1,s2), max(e1,e2)] with shifted offsets."""
    lo, hi = min(s1, s2), max(e1, e2)
    if lo < 0 or hi > len(full_text):
        return None
    # Expand to sentence boundaries (. ! ? \n followed by space/newline)
    start = 0
    for m in re.finditer(r"[\n]|(?<=[.!?])\s+(?=[A-Z0-9(<])", full_text[:lo]):
        start = m.end()
    end = len(full_text)
    m_end = re.search(r"[\n]|(?<=[.!?])\s+(?=[A-Z0-9(<])", full_text[hi:])
    if m_end:
        end = hi + m_end.start()
    span_text = full_text[start:end]
    # If too long (cross-sentence / noisy boundary), crop cleanly to +/- 300 chars around entities
    if len(span_text) > 1200:
        new_start = max(0, lo - 300)
        new_end = min(len(full_text), hi + 300)
        start, end = new_start, new_end
        span_text = full_text[start:end]
    return span_text, s1 - start, e1 - start, s2 - start, e2 - start


def _mark_entities(text: str, s1: int, e1: int, t1: str, s2: int, e2: int, t2: str) -> str | None:
    # Skip overlapping spans
    if not (e1 <= s2 or e2 <= s1):
        return None
    spans = sorted([(s1, e1, t1), (s2, e2, t2)], key=lambda x: x[0], reverse=True)
    out = text
    for s, e, tag in spans:
        if s < 0 or e > len(out) or e <= s:
            return None
        out = out[:s] + f"<{tag}>{out[s:e]}</{tag}>" + out[e:]
    return out.strip()


def _chemprot_split(ds_split, rng: random.Random, none_ratio: float = 0.25) -> tuple[list[dict], Counter]:
    pos_rows: list[dict] = []
    neg_candidates: list[dict] = []
    raw_rel_counts: Counter = Counter()

    for doc in ds_split:
        # Build full text and base offsets across passages
        full_text = ""
        for p in doc["passages"]:
            if full_text:
                full_text += "\n"
            t = p["text"][0] if isinstance(p["text"], list) else p["text"]
            full_text += t
        ents = {}
        chems, genes = [], []
        for e in doc["entities"]:
            offs = e["offsets"][0]
            etype = e["type"]
            ents[e["id"]] = (etype, int(offs[0]), int(offs[1]))
            if etype == "CHEMICAL":
                chems.append(e["id"])
            elif etype.startswith("GENE"):
                genes.append(e["id"])

        pos_pairs = set()
        for rel in doc["relations"]:
            rtype = rel["type"]
            raw_rel_counts[rtype] += 1
            a1, a2 = rel["arg1_id"], rel["arg2_id"]
            if a1 not in ents or a2 not in ents:
                continue
            t1, s1, e1 = ents[a1]
            t2, s2, e2 = ents[a2]
            # Normalize order: chemical first
            if t1 == "CHEMICAL" and t2.startswith("GENE"):
                cid, gid = a1, a2
                cs, ce, gs, ge = s1, e1, s2, e2
            elif t2 == "CHEMICAL" and t1.startswith("GENE"):
                cid, gid = a2, a1
                cs, ce, gs, ge = s2, e2, s1, e1
            else:
                continue
            pos_pairs.add((cid, gid))
            # Map official bigbio relation type (e.g. "Downregulator") to CPR:3..9
            label = None
            rt_up = rtype.upper()
            for k, v in CHEMPROT_LABELS.items():
                if rt_up == k or rt_up.startswith(k + ":") or rt_up.startswith(k + " "):
                    label = v
                    break
            if label is None:
                continue
            ext = _extract_sentence(full_text, cs, ce, gs, ge)
            if ext is None:
                continue
            sent, ncs, nce, ngs, nge = ext
            marked = _mark_entities(sent, ncs, nce, "chemical", ngs, nge, "gene")
            if marked is None or len(marked) < 15:
                continue
            pos_rows.append({
                "messages": [
                    {"role": "user", "content": f"{CHEMPROT_PROMPT_HDR}\n\nSentence:\n{marked}"},
                    {"role": "assistant", "content": label},
                ],
                "meta": {"task": "chemprot", "label": label, "doc_id": doc["document_id"]},
            })

        # Sample same-sentence non-interacting chemical-gene pairs for NONE class
        doc_negs = []
        for cid in chems:
            _, cs, ce = ents[cid]
            for gid in genes:
                if (cid, gid) in pos_pairs:
                    continue
                _, gs, ge = ents[gid]
                # Only pair if within same sentence (no newline and <= 350 chars apart)
                lo, hi = min(cs, gs), max(ce, ge)
                if hi - lo > 350:
                    continue
                between = full_text[min(ce, ge):max(cs, gs)]
                if "\n" in between or re.search(r"[.!?]\s+[A-Z]", between):
                    continue
                ext = _extract_sentence(full_text, cs, ce, gs, ge)
                if ext is None:
                    continue
                sent, ncs, nce, ngs, nge = ext
                marked = _mark_entities(sent, ncs, nce, "chemical", ngs, nge, "gene")
                if marked is None or len(marked) < 15:
                    continue
                doc_negs.append({
                    "messages": [
                        {"role": "user", "content": f"{CHEMPROT_PROMPT_HDR}\n\nSentence:\n{marked}"},
                        {"role": "assistant", "content": "NONE"},
                    ],
                    "meta": {"task": "chemprot", "label": "NONE", "doc_id": doc["document_id"]},
                })
        rng.shuffle(doc_negs)
        neg_candidates.extend(doc_negs[:3])

    rng.shuffle(neg_candidates)
    n_none = int(round(len(pos_rows) * none_ratio))
    rows = pos_rows + neg_candidates[:n_none]
    rng.shuffle(rows)
    counts = Counter(r["meta"]["label"] for r in rows)
    print(f"    raw_rel_counts: {dict(raw_rel_counts)}")
    return rows, counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True, help="the model's first GGUF shard")
    ap.add_argument("--out", default="data")
    args = ap.parse_args()

    from datasets import load_dataset

    from ruskin.data import encode_chat, load_tokenizer

    rng = random.Random(SEED)
    ds = load_dataset("bigbio/chemprot", "chemprot_bigbio_kb")
    train = _chemprot_split(ds["train"], rng)[0]
    train += _chemprot_split(ds["validation"], rng)[0]
    test = _chemprot_split(ds["test"], rng)[0]
    rng.shuffle(train)

    tok = load_tokenizer(args.tokenizer)

    def fits(r: dict) -> bool:
        ids, spans = encode_chat(tok, {"messages": r["messages"]}, enable_thinking=False, loss_on="all_assistant")
        return bool(spans) and len(ids) <= 1024

    train = [r for r in train if fits(r)]
    eval_loss = []
    for r in test:
        if len(eval_loss) == 256:
            break
        if fits(r):
            eval_loss.append(r)

    def prompt(r: dict) -> str:
        return r["messages"][0]["content"]

    seen, pool = {prompt(r) for r in train}, []
    for r in test:  # no training prompts, no repeats
        if prompt(r) not in seen:
            seen.add(prompt(r))
            pool.append(r)
    random.Random(20261222).shuffle(pool)

    out = Path(args.out)
    _write_jsonl(out / "train.jsonl", train)
    _write_jsonl(out / "eval_loss.jsonl", eval_loss)
    (out / "eval_2048.jsonl").write_text("".join(json.dumps(r) + "\n" for r in pool[:2048]))
    for name, want in SHA256.items():
        got = hashlib.sha256((out / name).read_bytes()).hexdigest()
        print(f"{name}: {'matches the published runs' if got == want else 'DIFFERS from the published runs: ' + got}")


if __name__ == "__main__":
    main()
