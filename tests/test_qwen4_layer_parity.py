"""Per-layer parity of Ruskin's Qwen4-35B-A3B (``qwen4exp``) forward with upstream llama.cpp, on the real GGUF.

End-to-end logits cannot certify parity for this model: free-running, tiny differences (q8 rounding flips, MoE
near-ties, an ill-conditioned GDN layer) compound ~1.3x per layer, so two correct implementations, or two precisions
of one, disagree by several nats at near-tie tokens. This test instead **teacher-forces** every layer:

1. llama.cpp (CPU) runs the prompt and dumps each layer's input, attention-half output (``hc_combine-i``) and
   output (``l_last-i``) via dump_logits.cpp's DUMP_TENSORS hook.
2. Ruskin runs each half of each layer on llama.cpp's own input for it (tests/llamacpp/qwen4_teacher.py), in fp32
   with llama.cpp's CPU precision choices emulated (tests/llamacpp/ggml_cpu_emulation.py: activation quantization,
   F16 flash-attention K/V, no TF32).
3. Per layer and half, the error of Ruskin's block contribution (output - input) relative to llama.cpp's must sit
   at float-rounding level. Missing emulation leaves 1e-2..6e-2; a logic error (RoPE layout, norm gamma, head
   mapping, routing, gate/up order) leaves 1e-1 or more.

Noise floor: quantization is discontinuous, so a ~1e-7 fp32 difference occasionally flips one q8 code (seen at the
HC gate); GDN state and attention then carry that flip to later tokens. That is why attention-half medians reach
~2e-3 while FFN halves, being per token, stay at ~1e-6.

Power (mutation-tested 2026-12-20, each planted in Ruskin and caught by the half it affects): RoPE theta x0.1,
q-norm gamma as 1+w, attention scale x sqrt(2), HC gate missing 1/hc, PLE dilation 3->2, GDN dt_bias dropped,
shared-expert gate without sigmoid, top-k weights not renormalized, top-7 instead of top-8. Not detectable: changes
below the flip noise, e.g. q-norm eps 1e-6 -> 1e-5 (a ~5e-6 effect).

Coverage: the prompt crosses GDN chunk boundaries (> 64 tokens). QSA's sparse top-k selection only engages beyond
2048 tokens and is NOT covered (both sides attend densely here).

TODO(future): cover QSA sparse selection with a > 2048-token prompt. Plan, so the dumps stay small:
- dump_logits.cpp: raise n_ctx/n_batch (env, e.g. DUMP_LOGITS_CTX) and restrict DUMP_TENSORS to the QSA layers
  (3, 7, ..., 39): their input ``l_last-(i-1)`` and ``hc_combine-i``, plus ``indexer_score-i`` to compare block
  selection directly. All 40 layers at ~2.1k tokens would be ~5 GB of fp32 dumps.
- Compare only the last few hundred query rows (the ones whose selection is sparse), and add a check that both
  sides select the same top-k blocks (near-tie flips aside), since selection is discrete.
- Ruskin: the indexer path in Qwen4QSA (``idx_q``/``idx_k``, pooled ``kbar``, ``topk`` over blocks) then runs;
  emulate llama.cpp's BF16 indexer projections (bf16 activations, already handled by ggml_cpu_emulation) and its
  ``indexer_kpool_select_tail`` rule (the tail block is always kept).

Needs a CUDA GPU, ``RUSKIN_LLAMA_CPP`` (a llama.cpp build with libllama.so) and the Qwen4 GGUF (``RUSKIN_QWEN4_GGUF``).
Takes about 3 minutes and ~20 GB of page cache on an 8 GB laptop GPU.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "llamacpp"))
from llamacpp_build import build_dump_logits, llama_cpp  # noqa: E402

pytestmark = [pytest.mark.gpu, pytest.mark.llamacpp]

GGUF = os.environ.get(
    "RUSKIN_QWEN4_GGUF",
    os.path.expanduser("~/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"),
)
PROMPT = (
    "Question: Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. "
    "How many clips did Natalia sell altogether in April and May?\nAnswer: Let's think step by step. In May she "
    "sold 48 / 2 = 24 clips. Altogether she sold 48 + 24 = 72 clips.\n\n"
    "def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n\n"
    "Die Hauptstadt von Frankreich ist Paris. 東京は日本の首都です。 The mitochondria is the powerhouse of the cell, "
    "and photosynthesis converts light energy into chemical energy stored in glucose."
)
QSA_LAYERS = frozenset(range(3, 40, 4))
# Thresholds on the per-layer MEDIAN over tokens (see the module docstring for the levels a real defect leaves).
ATTN_MEDIAN_MAX = 1e-2  # measured <= 2.3e-3: q8 rounding flips carried forward by GDN state and attention
FFN_MEDIAN_MAX = 1e-4  # measured <= 7.3e-7


def _contribution_err(out: np.ndarray, ref: np.ndarray, inp: np.ndarray) -> np.ndarray:
    """Per token: |Ruskin - llama.cpp| / |llama.cpp's block contribution|."""
    return np.linalg.norm(out - ref, axis=-1) / np.linalg.norm(ref - inp, axis=-1)


@pytest.fixture(scope="module")
def parity(tmp_path_factory):
    if not os.path.isfile(GGUF):
        pytest.skip(f"Qwen4 GGUF not found (set RUSKIN_QWEN4_GGUF; got {GGUF!r})")
    root, bindir = llama_cpp()
    work = tmp_path_factory.mktemp("qwen4_parity")
    exe = build_dump_logits(root, bindir, work)

    from ruskin.data import load_tokenizer

    ids = load_tokenizer(GGUF).encode(PROMPT, add_special_tokens=False)
    assert 64 < len(ids) <= 256, f"prompt must cross a GDN chunk (64) and fit dump_logits' context (256): {len(ids)}"
    T = len(ids)
    (work / "tokens.txt").write_text(" ".join(map(str, ids)))

    dump = work / "llama"
    dump.mkdir()
    env = dict(os.environ, DUMP_TENSORS_DIR=str(dump), DUMP_TENSORS_RE=r"(hc_combine|l_last)-[0-9]+|hc_init",
               DUMP_LOGITS_THREADS=str(max(1, (os.cpu_count() or 2) - 2)))
    p = subprocess.run([str(exe), GGUF, str(work / "logits.f32"), "-", "1.0", *map(str, ids)],
                       env=env, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-2000:]

    out = work / "ruskin.npz"
    env = dict(os.environ, TRITON_F32_DEFAULT="ieee", RUSKIN_EXPERTS="loop")
    p = subprocess.run([sys.executable, str(HERE / "llamacpp" / "qwen4_teacher.py"), GGUF, str(work / "tokens.txt"),
                        str(dump), str(out)], env=env, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-4000:]

    def llama(name: str) -> np.ndarray:
        return np.fromfile(dump / f"{name}.f32", dtype=np.float32).reshape(T, -1).astype(np.float64)

    r = np.load(out)
    attn, ffn = {}, {}
    for i in range(sum(1 for k in r.files if k.startswith("mix_out-"))):
        inp = llama("hc_init") if i == 0 else llama(f"l_last-{i - 1}")
        hc, last = llama(f"hc_combine-{i}"), llama(f"l_last-{i}")
        attn[i] = _contribution_err(r[f"mix_out-{i}"], hc, inp)
        ffn[i] = _contribution_err(r[f"ffn_out-{i}"], last, hc)
    calls = json.loads(out.with_suffix(".calls.json").read_text())
    return {"attn": attn, "ffn": ffn, "calls": calls, "T": T}


def _report(errs: dict[int, np.ndarray]) -> str:
    return "\n".join(
        f"  layer {i:2d} {'QSA' if i in QSA_LAYERS else 'GDN'}: median {np.median(e):.1e}  p90 {np.quantile(e, 0.9):.1e}"
        f"  max {e.max():.1e}" for i, e in errs.items())


def test_every_layer_ran_with_emulation(parity):
    assert len(parity["attn"]) == 40 and len(parity["ffn"]) == 40
    # Q8_0: HC down/inject x2, shared expert x3, ssm_out, QSA q/k/v/o; Q6_K: HC up x2; Q5_K: GDN qkvz; BF16: PLE
    assert parity["calls"] == {"8": 270, "14": 80, "13": 30, "30": 2}, parity["calls"]


def test_attention_half_matches_llamacpp_per_layer(parity):
    bad = {i: e for i, e in parity["attn"].items() if np.median(e) > ATTN_MEDIAN_MAX}
    print("\nattention half:\n" + _report(parity["attn"]))
    assert not bad, f"attention-half contribution differs from llama.cpp beyond {ATTN_MEDIAN_MAX}:\n" + _report(bad)


def test_ffn_half_matches_llamacpp_per_layer(parity):
    bad = {i: e for i, e in parity["ffn"].items() if np.median(e) > FFN_MEDIAN_MAX}
    print("\nffn half:\n" + _report(parity["ffn"]))
    assert not bad, f"FFN-half contribution differs from llama.cpp beyond {FFN_MEDIAN_MAX}:\n" + _report(bad)
