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

    return PreTrainedTokenizerFast(tokenizer_object=fast, **special, add_bos_token=False, add_eos_token=False)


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


def load_hf_dataset(spec: str, split: str = "train", max_examples: int = 0) -> list[dict]:
    """Load a Hugging Face dataset from ``hf:<repo>[:<config>][@<split>]`` (requires ``datasets`` extra)."""
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise ImportError("Loading hf: datasets requires `pip install ruskin-train[datasets]` (or `uv pip install datasets`)") from e
    body = spec[3:] if spec.startswith("hf:") else spec
    if "@" in body:
        body, split = body.rsplit("@", 1)
    parts = body.split(":", 1)
    ds = load_dataset(parts[0], parts[1] if len(parts) == 2 else None, split=split)
    if max_examples > 0:
        ds = ds.select(range(min(max_examples, len(ds))))
    return [_normalize_row(dict(r), f"{spec}[{i}]") for i, r in enumerate(ds)]


def encode_chat(tok, row: dict, enable_thinking: bool = False) -> tuple[list[int], int]:
    """Render with the model's own chat template; loss covers the final assistant turn only."""
    msgs = row["messages"]
    if getattr(tok, "chat_template", None):
        kwargs = {"tokenize": False}
        # Only pass enable_thinking if supported / harmless
        try:
            prompt = tok.apply_chat_template(msgs[:-1], add_generation_prompt=True, enable_thinking=enable_thinking, **kwargs)
            full = tok.apply_chat_template(msgs, enable_thinking=enable_thinking, **kwargs)
        except TypeError:
            prompt = tok.apply_chat_template(msgs[:-1], add_generation_prompt=True, **kwargs)
            full = tok.apply_chat_template(msgs, **kwargs)
        if not full.startswith(prompt):
            full = prompt + msgs[-1]["content"] + (tok.eos_token or "")
    else:
        # Fallback for base GGUFs without a chat template
        parts = [f"### {m['role'].capitalize()}:\n{m['content']}\n\n" for m in msgs[:-1]]
        prompt = "".join(parts) + "### Assistant:\n"
        full = prompt + msgs[-1]["content"] + (tok.eos_token or "")
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    ids = tok(full, add_special_tokens=False)["input_ids"]
    if ids[: len(p_ids)] != p_ids:
        # Rare BPE merge across prompt/completion boundary: tokenize completion separately
        c_ids = tok(full[len(prompt):], add_special_tokens=False)["input_ids"]
        ids = p_ids + c_ids
    return ids, len(p_ids)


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


def make_step(examples: list[tuple[list[int], int]], tokens_per_micro: int, pad_id: int,
              token_mean: bool = False, micro_cost: int = 256) -> list[Micro]:
    examples = [(i, max(1, p)) for i, p in examples]
    n_ex = sum(1 for i, p in examples if len(i) > p)
    n_scored = sum(max(0, len(i) - p) for i, p in examples)
    ex = sorted(examples, key=lambda t: len(t[0]))
    micros = _pack(ex, tokens_per_micro, micro_cost) if micro_cost else _pack_greedy(ex, tokens_per_micro)
    out = []
    for mb in micros:
        T = max(len(i) for i, _ in mb)
        ids = torch.full((len(mb), T), pad_id, dtype=torch.long)
        w = torch.zeros(len(mb), T)
        for b, (i, n_prompt) in enumerate(mb):
            ids[b, : len(i)] = torch.tensor(i)
            if len(i) > n_prompt:
                w[b, n_prompt: len(i)] = 1.0 / n_scored if token_mean else 1.0 / (n_ex * (len(i) - n_prompt))
        lengths = torch.tensor([len(i) for i, _ in mb], dtype=torch.long)
        out.append(Micro(ids, w, sum(len(i) for i, _ in mb), lengths))
    return out
