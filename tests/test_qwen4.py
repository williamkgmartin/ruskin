"""Real-model Qwen4-35B-A3B (``qwen4exp``) verification tests for ruskin.

Automatically skipped if a local Qwen4-35B-A3B GGUF is not available (set ``RUSKIN_QWEN4_GGUF`` to override).
"""
from __future__ import annotations

import math
import os
import subprocess
from pathlib import Path

import gguf
import numpy as np
import pytest
import torch

from ruskin import ggml
from ruskin.arch.model import Model, layer_major_eval, layer_major_step, lm_loss, save_lora_state
from ruskin.arch.qwen4 import GatedResidual, ple_hash_rows
from ruskin.data import Micro, load_tokenizer
from ruskin.gguf_file import GGUFModel
from ruskin.kernels import f16 as f16_mod
from ruskin.runtime.packed import pack_micros
from ruskin.runtime.streaming import StreamingExperts

GGUF = os.environ.get(
    "RUSKIN_QWEN4_GGUF",
    os.path.expanduser("~/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"),
)
LLAMA_TOKENIZE = os.path.expanduser("~/models/engine/llama.cpp-qwen4/build/bin/llama-tokenize")
KLD_BASE = os.environ.get("RUSKIN_QWEN4_KLD_BASE", "")


pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def g():
    if not os.path.exists(GGUF):
        pytest.skip(f"Qwen4 GGUF not found at {GGUF} (set RUSKIN_QWEN4_GGUF to run)")
    return GGUFModel(GGUF)


def test_qwen4_gguf_config(g):
    c = g.config
    assert c.arch == "qwen4exp"
    assert c.n_layers == 40
    assert (c.hidden, c.n_heads, c.n_kv_heads, c.head_dim, c.rope_dim) == (2048, 16, 2, 256, 64)
    assert (c.n_k_heads, c.n_v_heads, c.k_head_dim, c.v_head_dim) == (16, 32, 128, 128)
    assert (c.n_experts, c.top_k, c.expert_dim, c.shared_dim) == (256, 8, 512, 512)
    assert (c.hc_count, c.hc_lowrank, c.stream_dim) == (4, 256, 8192)
    assert (c.ple_dim, c.ple_layers, c.ple_ngram_size, c.ple_heads_per_ngram, c.ple_conv_kernel) == (2048, (1,), 3, 8, 4)


def test_qwen4_iq4_nl_ple_dequant_gpu(g):
    ref = g.ref("per_layer_token_embd")
    assert ref.qtype == ggml.IQ4_NL
    rb = ggml.row_bytes(ref.qtype, ref.k)
    raw_np = np.array(g.raw_bytes(ref).reshape(-1, rb)[:128], copy=True)
    got = ggml.dequantize(torch.from_numpy(raw_np).cuda(), ref.qtype, ref.k, torch.float32).cpu()
    want = torch.from_numpy(
        gguf.quants.dequantize(raw_np, gguf.GGMLQuantizationType(ref.qtype)).reshape(128, ref.k).astype(np.float32)
    )
    assert (got - want).abs().max().item() == 0.0


def test_qwen4_tokenizer_parity(g):
    if not os.path.exists(LLAMA_TOKENIZE):
        pytest.skip("llama-tokenize binary missing")
    tok = load_tokenizer(GGUF)
    prompt = "Explain café crème & 東京 in Python:\ndef f(x):\n    return x * 2  # ok\n"
    got = tok(prompt, add_special_tokens=False)["input_ids"]
    res = subprocess.run(
        [LLAMA_TOKENIZE, "--no-bos", "--ids", "-m", GGUF, "-p", prompt],
        check=True,
        capture_output=True,
        text=True,
    )
    want = [int(tok_id.strip()) for tok_id in res.stdout.strip().strip("[]").split(",") if tok_id.strip()]
    assert got == want


def test_qwen4_ple_hash_parity(g):
    c = g.config
    eos = c.ple_eos_token_id
    ids = torch.tensor([[101, 202, eos, 303, 404, 101], [eos, 5, 6, 7, eos, 9]], dtype=torch.long)
    got = ple_hash_rows(ids, c.ple_multipliers, c.ple_head_vocab_sizes, c.ple_head_offsets, eos)

    mask64 = (1 << 64) - 1

    def wrap_mul(a: int, b: int) -> int:
        u = ((a & mask64) * (b & mask64)) & mask64
        return u - (1 << 64) if u >= (1 << 63) else u

    want = torch.empty_like(got)
    m0, m1, m2 = c.ple_multipliers
    heads = len(c.ple_head_vocab_sizes)
    half = heads // 2
    for b in range(ids.shape[0]):
        row_seq = ids[b].tolist()
        for t in range(ids.shape[1]):
            prev1 = row_seq[t - 1] if t >= 1 else eos
            prev2 = eos if prev1 == eos else (row_seq[t - 2] if t >= 2 else eos)
            bigram = wrap_mul(row_seq[t], m0) ^ wrap_mul(prev1, m1)
            trigram = bigram ^ wrap_mul(prev2, m2)
            for h in range(heads):
                val = bigram if h < half else trigram
                want[b, t, h] = (val % c.ple_head_vocab_sizes[h]) + c.ple_head_offsets[h]
    assert torch.equal(got, want)


def test_qwen4_gated_residual_cuda_parity(g):
    torch.manual_seed(0)
    hc = GatedResidual(g, "blk.0.hc_attn", use_combine=True, device="cuda")
    r = torch.randn(2, 5, g.config.stream_dim, dtype=torch.float32, device="cuda")
    x, s = hc.mix(r)
    y = torch.randn(2, 5, g.config.hidden, dtype=torch.float32, device="cuda")
    r_out = hc.combine(r, y, s)

    norm_w = g.dequant("blk.0.hc_attn_norm", torch.float32, device="cuda").reshape(-1)
    di_w = g.dequant("blk.0.hc_attn_down_inject", torch.float32, device="cuda")
    up_w = g.dequant("blk.0.hc_attn_up", torch.float32, device="cuda")
    rf = r.unflatten(-1, (g.config.hc_count, g.config.hidden))
    rn = (rf * torch.rsqrt(rf.pow(2).mean(-1, keepdim=True) + g.config.eps)).flatten(-2) * norm_w
    di_out = rn @ di_w.t()
    lora, s_ref = di_out[..., : g.config.hc_lowrank], di_out[..., g.config.hc_lowrank :]
    gate = torch.nn.functional.silu(lora / g.config.hc_count) @ up_w.t()
    x_ref = (torch.sigmoid(gate) * rn).unflatten(-1, (g.config.hc_count, g.config.hidden)).mean(-2)
    r_ref = r + (2.0 * torch.sigmoid(s_ref / g.config.hc_count).unsqueeze(-1) * y.unsqueeze(-2)).flatten(-2)

    assert (x - x_ref).abs().max().item() < 1e-4
    assert (s - s_ref).abs().max().item() < 1e-4
    assert (r_out - r_ref).abs().max().item() < 1e-4


def test_qwen4_cuda_layer_major_step_parity(g):
    """Compare layer_major_step (StreamingExperts + DenseOffload + standalone Triton dequant) vs standard autograd."""
    torch.manual_seed(11)
    prev_f16 = f16_mod.ENABLED
    f16_mod.set_enabled(False)
    layers = [0, 1, 2, 3]
    ids = torch.tensor([[101, 202, 303, 404, 505, 606, 707, 808]], dtype=torch.long)
    w = torch.tensor([[0.0, 0.0, 0.2, 0.2, 0.2, 0.2, 0.2, 0.0]], dtype=torch.float32)

    ref = Model(g, layers=layers, rank=4, dtype=torch.float32, head=True, dense_offload=False, device="cuda")
    prov = StreamingExperts(g, layers, n_slots=128)
    ref.set_experts(prov)
    try:
        with torch.no_grad():
            h = ref.embed(ids)
            for l in ref.layers:
                if l.layer == 3:
                    hm = l.mix(h, ids=ids)
                    x, _ = l.mlp_hc.mix(hm.reshape(-1, g.config.stream_dim))
                    _, idx = l.mlp.route(x)
                    active_l3 = sorted(set(idx.reshape(-1).tolist()))[:4]
                h = l(h, ids=ids)
        ref.layers[-1].mlp.add_expert_lora(active_l3, rank=4, alpha=16.0)
        with torch.no_grad():
            for p in ref.lora_parameters():
                p.normal_(0.0, 0.02)
        init_sd = {k: v.clone() for k, v in save_lora_state(ref).items()}

        h = ref.embed(ids).detach().requires_grad_()
        for l in ref.layers:
            h = l(h, ids=ids)
        loss_ref, g_h = lm_loss(ref, h.detach(), ids, w, grad=True)
        h.backward(g_h)
        ref_grads = {name: p.grad.detach().cpu().clone() for name, p in ref.named_parameters() if p.requires_grad}
        loss_ref_val = float(loss_ref.item())
        ref.close()
        del ref
        torch.cuda.empty_cache()

        cand = Model(g, layers=layers, rank=4, dtype=torch.float32, head=True, dense_offload=True, device="cuda")
        cand.set_experts(prov)
        cand.layers[-1].mlp.add_expert_lora(active_l3, rank=4, alpha=16.0)
        with torch.no_grad():
            for name, p in cand.named_parameters():
                if p.requires_grad:
                    p.copy_(init_sd[name].to(p.device))

        loss_cand = layer_major_step(
            cand, [ids], lambda m, h_last: lm_loss(cand, h_last, ids, w, grad=True),
            provider=prov, act_device="cpu", batched_ffn=True,
        )
        assert abs(float(loss_cand.item()) - loss_ref_val) < 1e-4

        for name, p in cand.named_parameters():
            if not p.requires_grad:
                continue
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"bad grad on {name}"
            g_cand = p.grad.detach().cpu()
            g_ref = ref_grads[name]
            rel = (g_cand - g_ref).norm().item() / max(g_ref.norm().item(), 1e-6)
            assert rel < 1e-3, f"grad mismatch on {name}: rel_l2={rel:.4e}"
        cand.close()
    finally:
        f16_mod.set_enabled(prev_f16)
        prov.close()
        torch.cuda.empty_cache()


def test_qwen4_full_40_layer_kld_parity(g):
    """End-to-end 40-layer Qwen4-35B forward KLD parity vs llama.cpp-qwen4 baseline using standalone Triton dequant."""
    kld_path = Path(KLD_BASE)
    if not KLD_BASE or not kld_path.is_file():
        pytest.skip(f"KLD baseline not found (set RUSKIN_QWEN4_KLD_BASE; got {KLD_BASE!r})")

    raw_file = np.memmap(kld_path, dtype=np.uint8, mode="r")
    assert bytes(raw_file[:8]) == b"_logits_"
    n_ctx, n_vocab, n_chunk = (int(v) for v in np.frombuffer(raw_file[8:20].tobytes(), dtype=np.int32))
    off = 20
    tokens = np.frombuffer(raw_file[off : off + 4 * n_chunk * n_ctx].tobytes(), dtype=np.int32).reshape(n_chunk, n_ctx)
    off += 4 * n_chunk * n_ctx
    first = n_ctx // 2
    n_score = n_ctx - 1 - first
    nv = 2 * ((n_vocab + 1) // 2) + 4
    lp_mm = np.memmap(kld_path, dtype=np.uint16, mode="r", offset=off, shape=(n_chunk * n_score, nv))

    prev_f16 = f16_mod.ENABLED
    f16_mod.set_enabled(False)
    model = Model(g, None, rank=0, dtype=torch.bfloat16, head=True)
    prov = StreamingExperts(g, list(range(g.config.n_layers)), n_slots=1200)
    model.set_experts(prov)
    metrics = {}
    try:
        ids = [torch.from_numpy(tokens[0].astype("int64"))[None]]

        @torch.no_grad()
        def fn(m, h):
            hs = m.final_hidden(h[0, first : n_ctx - 1]).float()
            head = m.head
            raw = head.raw.view(-1, ggml.row_bytes(head.qtype, head.k))
            chunks = []
            for v0 in range(0, raw.shape[0], 16384):
                v1 = min(raw.shape[0], v0 + 16384)
                w = ggml.dequantize(raw[v0:v1], head.qtype, head.k, torch.float32)
                chunks.append(hs @ w.t())
            lg = torch.cat(chunks, dim=-1)[:, :n_vocab]
            logq = torch.log_softmax(lg, dim=-1)

            q = torch.from_numpy(np.array(lp_mm[0:n_score], copy=True)).to(h.device)
            hdr = q[:, :4].contiguous().view(torch.int16).view(torch.float32)
            logp = hdr[:, 1:2] + hdr[:, 0:1] * q[:, 4 : 4 + n_vocab].to(torch.int32).float()
            lk = logp.masked_fill(logp <= -16.0, -float("inf"))
            p = lk.exp()
            kl = torch.where(p > 0, p * (lk - logq), torch.zeros_like(p)).sum(dim=-1).clamp_min(0).mean().item()
            top1 = (logp.argmax(-1) == logq.argmax(-1)).float().mean().item()
            metrics["kl"] = kl
            metrics["top1"] = top1
            return torch.zeros((), device=h.device)

        layer_major_eval(model, ids, fn, prov, batched_ffn=True, lengths=[torch.tensor([n_ctx])])
    finally:
        f16_mod.set_enabled(prev_f16)
        prov.close()
        model.close()
        del model
        torch.cuda.empty_cache()

    print(f"Qwen4-35B 40-layer KLD parity: kl={metrics['kl']:.4e}, top1={metrics['top1']:.4f}")
    assert metrics["kl"] < 0.05, f"40-layer KLD too high: {metrics}"
    assert metrics["top1"] > 0.90, f"40-layer top1 too low: {metrics}"


@pytest.mark.parametrize("dtype,packed,gu", [(torch.bfloat16, False, 0), (torch.bfloat16, True, 0), (torch.float32, False, 0),
                                             (torch.bfloat16, True, 3)])
def test_qwen4_hc_tape_is_bit_identical(g, dtype, packed, gu, monkeypatch):
    """Replaying the forward's hyper-connection results in the backward changes no bit of the loss or the gradients."""
    from ruskin.arch import model as model_mod

    ids = [torch.randint(1000, 90000, (2, 40), generator=torch.Generator().manual_seed(s)) for s in (0, 1)]
    w = torch.zeros(2, 40)
    w[:, 20:] = 1.0 / 80
    ws = [w, w]
    if packed:
        mbs = [Micro(i, w.clone(), 60, torch.tensor([40, 20])) for i in ids]
        ids, ws = zip(*((mb.ids, mb.weights) for mb in (pack_micros([m], 4096)[0] for m in mbs)))
    layers = [0, 1, 2, 3]
    prov = StreamingExperts(g, layers, n_slots=512)
    out, joined, rows = {}, model_mod._joined, []
    try:
        for on in (False, True):
            rows.clear()
            monkeypatch.setattr(model_mod, "HC_TAPE", on)
            monkeypatch.setattr(model_mod, "JOIN_ROWS", on)
            monkeypatch.setattr(model_mod, "_joined", lambda xs, real=joined: (rows.append(real(xs) is not None), real(xs))[1])
            monkeypatch.setattr(model_mod, "GU_KEEP_LAYERS", [gu if on else 0])  # experts' projections of the last layers
            torch.manual_seed(5)
            m = Model(g, layers=layers, rank=4, dtype=dtype, head=True, dense_offload=False, device="cuda")
            m.set_experts(prov)
            with torch.no_grad():
                for p in m.lora_parameters():
                    p.normal_(0.0, 0.02)
            replays = []
            for layer in m.layers:
                for hc in (layer.attn_hc, layer.mlp_hc):
                    real = hc.mix_residual
                    hc.mix_residual = lambda r, hc=hc, real=real: (replays.append(
                        hc.tape_mode == "replay" and len(hc.tape) > 0), real(r))[1]
            loss = layer_major_step(m, ids, lambda i, h, m=m: lm_loss(m, h, ids[i], ws[i], grad=True), provider=prov,
                                    act_device="cpu", batched_ffn=True)
            assert sum(replays) == (len(layers) * 3 if on else 0)  # two mixer calls (one per micro-batch), one FFN call
            # forward and backward FFN inputs, and the FFN's gradient below the last layer (whose gradients the head made)
            # less two per layer with a PLE: its FFN input is a stored copy, and its input gradient passes the PLE's add
            ple = [i for i, layer in enumerate(m.layers) if layer.ple is not None]
            want = 3 * len(layers) - 1 - len(ple) - sum(i > 0 for i in ple)
            assert sum(rows) == (want if on else 0), (rows, ple)
            hcs = [hc for layer in m.layers for hc in (layer.attn_hc, layer.mlp_hc)]
            assert all(not hc.tape and hc.tape_mode is None for hc in hcs)
            out[on] = (loss.cpu(), {n: p.grad.cpu().clone() for n, p in m.named_parameters() if p.requires_grad})
            m.close()
            del m
            torch.cuda.empty_cache()
    finally:
        prov.close()
    assert torch.equal(out[False][0], out[True][0])
    diff = [n for n, a in out[False][1].items() if not torch.equal(a, out[True][1][n])]
    assert not diff, diff[:6]


@pytest.mark.parametrize("act_quant", ["bf16", "int4"])
def test_qwen4_fp16_step_with_tape_layers(g, act_quant, monkeypatch):
    """FP16 compute (every Turing card) runs the hyper-connection mix without the fused node that the tape records: the
    backward must not look for its results there, so the tape option must change nothing.

    FP16 steps do not repeat exactly, but they land on a few distinct results. Measured on an RTX 4060 over about 100
    steps: gradients of the same result are at most 0.6% apart, of different results 1.5% to 9.3%, and steps with the
    tape option reach the same results as steps without. So one with and one without it must agree within 1%."""
    from ruskin.arch import model as model_mod

    ids = [torch.randint(1000, 90000, (1, 200), generator=torch.Generator().manual_seed(s)) for s in (0, 1)]
    w = torch.zeros(1, 200)
    w[:, 100:] = 1.0 / 200
    layers = [0, 1, 2, 3]
    prev_f16 = f16_mod.ENABLED
    f16_mod.set_enabled(True)
    prov = StreamingExperts(g, layers, n_slots=512)
    m = Model(g, layers=layers, rank=4, dtype=torch.float16, head=True, dense_offload=False, device="cuda")
    try:
        m.set_experts(prov)
        torch.manual_seed(5)
        with torch.no_grad():
            for p in m.lora_parameters():
                p.normal_(0.0, 0.02)
        monkeypatch.setattr(model_mod, "TAPE_LAYERS", [4])
        out = {False: [], True: []}

        def gaps():
            return [((v - u).norm() / u.norm()).item() for _, u in out[False] for _, v in out[True]]

        for _ in range(12):
            for on in (False, True):
                monkeypatch.setattr(model_mod, "HC_TAPE", on)
                for p in m.lora_parameters():
                    p.grad = None
                loss = layer_major_step(m, ids, lambda i, h: lm_loss(m, h, ids[i], w, grad=True), provider=prov, act_device="cpu",
                                        batched_ffn=True, act_quant=act_quant, recompute_mids=act_quant != "bf16")
                out[on].append((loss.item(), torch.cat([p.grad.flatten() for p in m.lora_parameters()])))
            if min(gaps()) < 0.01:
                break
        first = out[False][0]
        assert math.isfinite(first[0]) and first[1].abs().sum() > 0
        print(f"{len(out[True])} rounds, gradient gaps {min(gaps()):.1e} to {max(gaps()):.1e}")
        assert min(gaps()) < 0.01
        # and no step is an outlier: 1.5 times the largest gap measured
        assert max(gaps()) < 0.14 and all(abs(x[0] / first[0] - 1) < 2e-3 for x in out[True])
    finally:
        f16_mod.set_enabled(prev_f16)
        m.close()
        prov.close()


def test_qwen4_fp8_tape_beats_recomputing_from_int4(g, monkeypatch):
    """With int4 layer inputs, the forward's own mix results (fp8) give gradients closer to the exact ones than running the
    mixes again on the rounded inputs, and leave the loss alone."""
    from ruskin.arch import model as model_mod

    ids = [torch.randint(1000, 90000, (1, 300), generator=torch.Generator().manual_seed(s)) for s in (0, 1)]
    w = torch.zeros(1, 300)
    w[:, 100:] = 1.0 / 400
    layers = [0, 1, 2, 3]
    prov = StreamingExperts(g, layers, n_slots=512)
    m = Model(g, layers=layers, rank=4, dtype=torch.bfloat16, head=True, dense_offload=False, device="cuda")
    try:
        m.set_experts(prov)
        torch.manual_seed(5)
        with torch.no_grad():
            for p in m.lora_parameters():
                p.normal_(0.0, 0.02)
        formats = []
        for layer in m.layers:
            layer.set_tape = lambda mode, *a, real=layer.set_tape: (formats.append(a[1:]) if mode == "record" else None, real(mode, *a))[1]

        def run(act_quant, tape_layers):
            formats.clear()
            monkeypatch.setattr(model_mod, "TAPE_LAYERS", [tape_layers])
            for p in m.lora_parameters():
                p.grad = None
            loss = layer_major_step(m, ids, lambda i, h: lm_loss(m, h, ids[i], w, grad=True), provider=prov, act_device="cpu",
                                    batched_ffn=True, act_quant=act_quant, recompute_mids=act_quant != "bf16")
            return loss.item(), torch.cat([p.grad.flatten() for p in m.lora_parameters()])

        exact, again, today, taped = run("bf16", 0), run("bf16", 0), run("int4", 0), None
        assert not formats
        taped = run("int4", 4)
        assert formats == [("fp8",)] * sum(layer.ple is None for layer in m.layers)
        err = [((t[1] - exact[1]).norm() / exact[1].norm()).item() for t in (again, today, taped)]
        print("gradient error: repeat, int4, int4 + fp8 tape", err)
        assert exact[0] == today[0] == taped[0] and err[0] < err[2] < 0.8 * err[1], err
    finally:
        m.close()
        prov.close()
