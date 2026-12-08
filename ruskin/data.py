"""GGUF tokenizer loading, dataset ingestion (JSONL / Parquet / Hugging Face), and optimal microbatch packing.

Supports:
- ``qwen4exp`` (Qwen4 pre-tokenizer + NFC + ignore_merges)
- ``inkling2_loop`` (GPT-4o pre-tokenizer + ignore_merges, matching llama-vocab.cpp)
- ``qwen35moe`` / ``qwen3next`` / ``qwen3moe`` (NFC normalizer)
- Chat JSONL (``{"messages": [...]}``), prompt/completion JSONL (``{"prompt": ..., "completion": ...}``),
  instruction/output (Alpaca-style), ShareGPT (``{"conversations": [...]}``), and optional ``hf:<repo>`` datasets.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch


def load_tokenizer(gguf_path: str):
    """Build a fast Hugging Face tokenizer directly from GGUF metadata (no separate tokenizer.json needed)."""
    from tokenizers import Regex, normalizers, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    from transformers.integrations.gguf import convert_gguf_tokenizer, get_gguf_tokenizer
    from transformers.integrations.gguf.gguf_tokenizer_mapping import GGUF_PRE_TOKENIZER_SPLITS

    arch, tok_dict, special = get_gguf_tokenizer(gguf_path)
    pre = tok_dict.get("pre", "")
    is_qwen4 = arch == "qwen4exp" or pre == "qwen4"
    is_inkling2 = arch == "inkling2_loop" or pre == "inkling2"

    conv_arch = arch
    conv_dict = tok_dict
    if is_qwen4:
        conv_arch = "qwen35"
        conv_dict = {**tok_dict, "pre": "qwen35"}
    elif is_inkling2:
        conv_arch = "gpt2"
        conv_dict = {**tok_dict, "pre": "gpt-4o"}

    fast, _ = convert_gguf_tokenizer(conv_arch, conv_dict)
    if is_qwen4:
        fast.normalizer = normalizers.NFC()
        fast.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Split(Regex(GGUF_PRE_TOKENIZER_SPLITS["qwen35"]), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ])
        fast.model.ignore_merges = True
    elif is_inkling2:
        fast.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Split(Regex(GGUF_PRE_TOKENIZER_SPLITS["gpt-4o"]), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ])
        fast.model.ignore_merges = True
    else:
        fast.normalizer = normalizers.NFC()

    kw = {**special, "add_bos_token": False, "add_eos_token": False}
    return PreTrainedTokenizerFast(tokenizer_object=fast, **kw)


def _normalize_row(r: dict, loc: str) -> dict:
    """Normalize chat / prompt-completion / Alpaca / ShareGPT dicts into ``{"messages": [...]}``."""
    if "messages" in r:
        msgs = r["messages"]
    elif "conversations" in r:
        role_map = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant", "system": "system"}
        msgs = [{"role": role_map.get(c.get("from", c.get("role", "")), "user"),
                 "content": c.get("value", c.get("content", ""))} for c in r["conversations"]]
    elif "prompt" in r and "completion" in r:
        msgs = [{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": r["completion"]}]
    elif "instruction" in r and "output" in r:
        user = r["instruction"] if not r.get("input") else f"{r['instruction']}\n\n{r['input']}"
        msgs = [{"role": "user", "content": user}, {"role": "assistant", "content": r["output"]}]
    else:
        raise ValueError(f"{loc}: expected 'messages', 'conversations', 'prompt'+'completion', or 'instruction'+'output'")
    if not msgs or msgs[-1]["role"] != "assistant":
        raise ValueError(f"{loc}: the last message must be an assistant reply")
    return {"messages": msgs}


def load_jsonl(path: str | Path) -> list[dict]:
    """Load JSONL (or Parquet) dataset and normalize every row to ``{"messages": [...]}``."""
    p = Path(path).expanduser()
    if p.suffix == ".parquet":
        import pyarrow.parquet as pq
        raw_rows = pq.read_table(p).to_pylist()
        return [_normalize_row(r, f"{p}[{i}]") for i, r in enumerate(raw_rows)]
    rows = []
    with open(p, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            rows.append(_normalize_row(json.loads(line), f"{p}:{n}"))
    return rows


def load_hf_dataset(spec: str, split: str = "train", max_examples: int = 0, seed: int = 0) -> list[dict]:
    """Load a Hugging Face dataset from ``hf:<repo>[:<config>][@<split>]`` (requires ``datasets`` extra)."""
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise ImportError("Loading hf: datasets requires `pip install ruskin[datasets]` (or `uv pip install datasets`)") from e
    body = spec[5:] if spec.startswith("hf://") else (spec[3:] if spec.startswith("hf:") else spec)
    if "@" in body:
        body, split = body.rsplit("@", 1)
    parts = body.split(":", 1)
    ds = load_dataset(parts[0], parts[1] if len(parts) == 2 else None, split=split)
    if max_examples > 0:
        ds = ds.shuffle(seed=seed).select(range(min(max_examples, len(ds))))
    return [_normalize_row(dict(r), f"{spec}[{i}]") for i, r in enumerate(ds)]


def _render_prefix_and_full(tok, msgs: list[dict], enable_thinking: bool) -> tuple[str, str]:
    if getattr(tok, "chat_template", None):
        kwargs = {"tokenize": False}
        try:
            prompt = tok.apply_chat_template(msgs[:-1], add_generation_prompt=True, enable_thinking=enable_thinking, **kwargs)
            full = tok.apply_chat_template(msgs, enable_thinking=enable_thinking, **kwargs)
        except TypeError:
            prompt = tok.apply_chat_template(msgs[:-1], add_generation_prompt=True, **kwargs)
            full = tok.apply_chat_template(msgs, **kwargs)
        if not full.startswith(prompt):
            full = prompt + msgs[-1]["content"] + (tok.eos_token or "")
    else:
        parts = [f"### {m['role'].capitalize()}:\n{m['content']}\n\n" for m in msgs[:-1]]
        prompt = "".join(parts) + "### Assistant:\n"
        full = prompt + msgs[-1]["content"] + (tok.eos_token or "")
    return prompt, full


def encode_chat(tok, row: dict, enable_thinking: bool = False,
                loss_on: str = "all_assistant") -> tuple[list[int], list[tuple[int, int]]]:
    """Render with the model's own chat template.

    Returns ``(token_ids, loss_spans)`` where ``loss_spans`` is a list of ``(start, end)``
    token-index slices to score. ``loss_on`` can be ``"all_assistant"`` (default) or ``"last_assistant"``.
    """
    msgs = row["messages"]
    if loss_on not in ("all_assistant", "last_assistant"):
        raise ValueError(f"Unsupported loss_on={loss_on!r}; expected 'all_assistant' or 'last_assistant'")

    assistant_indices = [idx for idx, m in enumerate(msgs) if m.get("role") == "assistant"]
    if loss_on == "last_assistant" or len(assistant_indices) <= 1:
        prompt, full = _render_prefix_and_full(tok, msgs, enable_thinking)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        ids = tok(full, add_special_tokens=False)["input_ids"]
        if ids[: len(p_ids)] != p_ids:
            c_ids = tok(full[len(prompt):], add_special_tokens=False)["input_ids"]
            ids = p_ids + c_ids
        spans = [(len(p_ids), len(ids))] if len(ids) > len(p_ids) else []
        return ids, spans

    # Multi-turn: score every assistant turn by incrementally rendering prefixes
    _, full = _render_prefix_and_full(tok, msgs, enable_thinking)
    full_ids = tok(full, add_special_tokens=False)["input_ids"]
    spans: list[tuple[int, int]] = []
    for idx in assistant_indices:
        p_str, turn_str = _render_prefix_and_full(tok, msgs[: idx + 1], enable_thinking)
        p_len = len(tok(p_str, add_special_tokens=False)["input_ids"])
        t_len = len(tok(turn_str, add_special_tokens=False)["input_ids"])
        if t_len > p_len:
            spans.append((min(p_len, len(full_ids)), min(t_len, len(full_ids))))
    spans = [(s, e) for s, e in spans if e > s]
    return full_ids, spans


def normalize_spans(ids: list[int], target: int | list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Accept either legacy ``n_prompt: int`` or multi-turn ``spans: list[(start, end)]``."""
    n = len(ids)
    if isinstance(target, int):
        s = max(1, target)
        return [(s, n)] if n > s else []
    out: list[tuple[int, int]] = []
    for s, e in target:
        s2 = max(1, int(s))
        e2 = min(n, int(e))
        if e2 > s2:
            out.append((s2, e2))
    return out


def scored_token_count(ids: list[int], target: int | list[tuple[int, int]]) -> int:
    return sum(e - s for s, e in normalize_spans(ids, target))


@dataclass
class Micro:
    ids: torch.Tensor  # [B, T] right-padded
    weights: torch.Tensor  # [B, T] loss weight of predicting ids[:, t] (0 off-completion)
    n_tokens: int  # real tokens
    lengths: torch.Tensor | None = None  # [B] real tokens per row


def _pack_greedy(ex, tokens_per_micro):
    micros, cur = [], []
    for item in ex:
        if cur and (len(cur) + 1) * len(item[0]) > tokens_per_micro:
            micros.append(cur)
            cur = []
        cur.append(item)
    if cur:
        micros.append(cur)
    return micros


def _pack(ex, tokens_per_micro, micro_cost):
    """Optimal DP split of length-sorted examples into microbatches minimizing padded tokens + micro_cost."""
    n = len(ex)
    L = [len(i) for i, _ in ex]
    best, cut = [0.0] + [float("inf")] * n, [0] * (n + 1)
    for j in range(1, n + 1):
        for i in range(j - 1, -1, -1):
            if (j - i) * L[j - 1] > tokens_per_micro and i < j - 1:
                break
            c = best[i] + (j - i) * L[j - 1] + micro_cost
            if c < best[j]:
                best[j], cut[j] = c, i
    out, j = [], n
    while j:
        out.append(ex[cut[j]:j])
        j = cut[j]
    return out[::-1]


def make_step(examples: list[tuple[list[int], int | list[tuple[int, int]]]], tokens_per_micro: int, pad_id: int,
              token_mean: bool = False, micro_cost: int = 256) -> list[Micro]:
    normed = [(i, normalize_spans(i, p)) for i, p in examples]
    n_ex = sum(1 for _, spans in normed if spans)
    n_scored = sum(sum(e - s for s, e in spans) for _, spans in normed)
    ex = sorted(normed, key=lambda t: len(t[0]))
    micros = _pack(ex, tokens_per_micro, micro_cost) if micro_cost else _pack_greedy(ex, tokens_per_micro)
    out = []
    for mb in micros:
        T = max(len(i) for i, _ in mb)
        ids = torch.full((len(mb), T), pad_id, dtype=torch.long)
        w = torch.zeros(len(mb), T)
        for b, (i, spans) in enumerate(mb):
            ids[b, : len(i)] = torch.tensor(i)
            ex_toks = sum(e - s for s, e in spans)
            if ex_toks > 0:
                val = 1.0 / n_scored if token_mean else 1.0 / (n_ex * ex_toks)
                for s, e in spans:
                    w[b, s:e] = val
        lengths = torch.tensor([len(i) for i, _ in mb], dtype=torch.long)
        out.append(Micro(ids, w, sum(len(i) for i, _ in mb), lengths))
    return out
