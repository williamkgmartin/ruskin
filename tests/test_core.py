"""Core runtime, kernel, optimizer, and data-pipeline unit tests for ruskin."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from gguf import GGMLQuantizationType, GGUFWriter, Keys
from gguf.quants import quantize

from ruskin import ggml
from ruskin.data import load_jsonl, make_step
from ruskin.gguf_file import GGUFModel
from ruskin.kernels import act_quant, combine, f16, qgemm, rmsnorm
from ruskin.runtime.host_tier import HostTier
from ruskin.runtime.offload_adam import OffloadAdamW
from ruskin.runtime.streaming import StreamingExperts
from ruskin.select import select, share


@pytest.mark.gpu
def test_rmsnorm_parity():
    torch.manual_seed(0)
    x = torch.randn(4, 17, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(256, device="cuda", dtype=torch.float32)
    y = rmsnorm.RMSNormFn.apply(x, w, 1e-6)
    dy = torch.randn_like(y)
    y.backward(dy)

    x_ref = x.detach().float().requires_grad_()
    y_ref = (x_ref * torch.rsqrt(x_ref.pow(2).mean(-1, keepdim=True) + 1e-6) * w).to(torch.bfloat16)
    y_ref.backward(dy)

    assert (y - y_ref).abs().max().item() <= 1e-2
    assert (x.grad - x_ref.grad.to(torch.bfloat16)).abs().max().item() <= 2e-2


@pytest.mark.gpu
def test_combine_parity():
    torch.manual_seed(1)
    N, k, H = 32, 4, 256
    rows = torch.randn(N * k, H, device="cuda", dtype=torch.bfloat16)
    pos = torch.randperm(N * k, device="cuda").view(N, k)
    w = torch.rand(N, k, device="cuda", dtype=torch.float32)
    out = combine.combine(rows, pos, w, k=k)

    ref = (rows[pos].float() * w[:, :, None]).sum(dim=1)
    assert (out.float() - ref).abs().max().item() < 3e-2


@pytest.mark.gpu
def test_act_quant_roundtrip():
    torch.manual_seed(2)
    x = torch.randn(3, 64, 512, device="cuda", dtype=torch.bfloat16)
    for mode, tol in [("bf16", 0.0), ("fp8", 0.15), ("int4", 0.55)]:
        packed = act_quant.pack_act(x, mode)
        y = act_quant.unpack_act(packed, mode, torch.bfloat16)
        assert y.shape == x.shape and y.dtype == torch.bfloat16
        rel = (y.float() - x.float()).norm() / x.float().norm()
        assert rel.item() <= tol, f"mode={mode} rel={rel.item()}"


@pytest.mark.gpu
def test_f16_scaled_matmul_and_toggle():
    torch.manual_seed(3)
    prev = f16.ENABLED
    try:
        f16.set_enabled(True)
        assert f16.ENABLED is True
        a = torch.randn(64, 256, device="cuda", dtype=torch.bfloat16) * 500.0
        w = torch.randn(128, 256, device="cuda", dtype=torch.float16) * 0.1
        c = f16.mm_scaled(a, w, trans=True, dtype=torch.bfloat16)
        ref = (a.float() @ w.float().t()).to(torch.bfloat16)
        rel = (c.float() - ref.float()).norm() / ref.float().norm()
        assert rel.item() < 1e-2

        f16.set_enabled(False)
        assert f16.ENABLED is False
    finally:
        f16.set_enabled(prev)


def _make_random_kblock(qtype: GGMLQuantizationType, n_blocks: int, rng: np.random.Generator) -> np.ndarray:
    bsize = qgemm.BLOCK_BYTES[int(qtype)]
    raw = rng.integers(0, 256, size=(n_blocks, bsize), dtype=np.uint8)
    scale = rng.uniform(-0.05, 0.05, size=(n_blocks,)).astype(np.float16).view(np.uint8).reshape(n_blocks, 2)
    scale2 = rng.uniform(-0.05, 0.05, size=(n_blocks,)).astype(np.float16).view(np.uint8).reshape(n_blocks, 2)
    if qtype == GGMLQuantizationType.Q4_K:
        raw[:, 0:2] = scale
        raw[:, 2:4] = scale2
    elif qtype == GGMLQuantizationType.Q6_K:
        raw[:, 208:210] = scale
    elif qtype == GGMLQuantizationType.IQ4_XS:
        raw[:, 0:2] = scale
    return raw


@pytest.mark.gpu
@pytest.mark.parametrize("qtype", [GGMLQuantizationType.Q4_K, GGMLQuantizationType.Q6_K, GGMLQuantizationType.IQ4_XS])
def test_qgemm_parity(qtype):
    torch.manual_seed(4)
    rng = np.random.default_rng(int(qtype))
    E, R, K = 3, 128, 256
    counts = [12, 20, 8]
    xoff = torch.tensor([0, 12, 32, 40], dtype=torch.int32, device="cuda")
    n_blocks = R * (K // 256)
    raw_np = np.stack([_make_random_kblock(qtype, n_blocks, rng).reshape(-1) for _ in range(E)])
    raw = torch.from_numpy(np.array(raw_np, copy=True)).cuda()
    woff = torch.arange(E, dtype=torch.int64, device="cuda") * raw.shape[1]
    buf = raw.reshape(-1)
    w_ref = torch.stack([ggml.dequantize(raw[e], int(qtype), K, torch.bfloat16).view(R, K) for e in range(E)])

    x = torch.randn(sum(counts), K, device="cuda", dtype=torch.bfloat16)
    y = qgemm.qgemm(x, buf, woff, xoff, max(counts), R, K, int(qtype), trans=True)
    y_ref = torch.cat([x[xoff[e]:xoff[e + 1]] @ w_ref[e].t() for e in range(E)])
    assert ((y.float() - y_ref.float()).norm() / y_ref.float().norm()).item() < 1e-2

    dy = torch.randn(sum(counts), R, device="cuda", dtype=torch.bfloat16)
    dx = qgemm.qgemm(dy, buf, woff, xoff, max(counts), R, K, int(qtype), trans=False)
    dx_ref = torch.cat([dy[xoff[e]:xoff[e + 1]] @ w_ref[e] for e in range(E)])
    assert ((dx.float() - dx_ref.float()).norm() / dx_ref.float().norm()).item() < 1e-2


@pytest.mark.gpu
def test_offload_adamw_matches_torch():
    torch.manual_seed(5)
    p1 = torch.nn.Parameter(torch.randn(128, 64, device="cuda", dtype=torch.float32))
    p2 = torch.nn.Parameter(p1.detach().clone())
    o1 = OffloadAdamW([p1], lr=1e-3, weight_decay=0.01)
    o2 = torch.optim.AdamW([p2], lr=1e-3, weight_decay=0.01)
    for _ in range(5):
        g = torch.randn_like(p1)
        p1.grad = g.clone()
        p2.grad = g.clone()
        o1.step()
        o2.step()
    assert (p1 - p2).abs().max().item() < 1e-5


def test_data_normalization_and_dp_packing(tmp_path: Path):
    rows = [
        {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]},
        {"conversations": [{"from": "human", "value": "q"}, {"from": "gpt", "value": "a"}]},
        {"prompt": "p", "completion": "c"},
        {"instruction": "do", "input": "x", "output": "done"},
    ]
    p = tmp_path / "data.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    loaded = load_jsonl(p)
    assert len(loaded) == 4
    for r in loaded:
        assert "messages" in r and len(r["messages"]) >= 2
        assert r["messages"][-1]["role"] == "assistant"

    examples = [([1] * L, L // 2) for L in [12, 14, 16, 48, 50, 120]]
    micros = make_step(examples, tokens_per_micro=160, pad_id=0, micro_cost=16)
    assert sum(len(m.lengths) for m in micros) == len(examples)
    for m in micros:
        assert m.ids.numel() <= 160


def test_select_experts_rules():
    counts = {0: torch.tensor([100, 50, 20, 10, 5, 1, 0, 0])}
    gates = {0: torch.tensor([10.0, 8.0, 2.0, 1.0, 0.5, 0.1, 0.0, 0.0])}
    for rule in ("top", "esft-token", "esft-gate", "uniform", "random"):
        chosen, rank = select(counts, gates, rule, k=3, rank=8, seed=0)
        if rule == "uniform":
            assert len(chosen[0]) == 8 and rank == 3
        else:
            assert len(chosen[0]) == 3 and rank == 8
        assert 0.0 <= share(counts, chosen) <= 1.0


@pytest.mark.gpu
@pytest.mark.parametrize("pin_gguf", [False, True])
def test_host_tier_and_streaming_merged_gate_up(tmp_path: Path, pin_gguf: bool):
    """Verify HostTier (O_DIRECT) and StreamingExperts (pinned & unpinned) handle merged ffn_gate_up_exps."""
    path = tmp_path / "merged_exps.gguf"
    w = GGUFWriter(str(path), "qwen3moe")
    H, I, E = 128, 64, 8
    w.add_uint32("qwen3moe.block_count", 2)
    w.add_uint32("qwen3moe.embedding_length", H)
    w.add_uint32("qwen3moe.attention.head_count", 2)
    w.add_uint32("qwen3moe.attention.head_count_kv", 2)
    w.add_uint32("qwen3moe.attention.key_length", 64)
    w.add_uint32("qwen3moe.rope.dimension_count", 64)
    w.add_float32("qwen3moe.rope.freq_base", 10000.0)
    w.add_uint32("qwen3moe.expert_count", E)
    w.add_uint32("qwen3moe.expert_used_count", 2)
    w.add_uint32("qwen3moe.expert_feed_forward_length", I)
    w.add_float32("qwen3moe.attention.layer_norm_rms_epsilon", 1e-6)
    w.add_string(Keys.Tokenizer.MODEL, "gpt2")
    w.add_token_list([f"t{i}" for i in range(64)])

    rng = np.random.default_rng(7)
    w.add_tensor("token_embd.weight", rng.standard_normal((64, H)).astype(np.float32) * 0.1)
    for l in range(2):
        gu = rng.standard_normal((E, 2 * I, H)).astype(np.float32) * 0.1
        dn = rng.standard_normal((E, H, I)).astype(np.float32) * 0.1
        w.add_tensor(f"blk.{l}.ffn_gate_up_exps.weight", quantize(gu, GGMLQuantizationType.Q8_0), raw_dtype=GGMLQuantizationType.Q8_0)
        w.add_tensor(f"blk.{l}.ffn_down_exps.weight", quantize(dn, GGMLQuantizationType.Q8_0), raw_dtype=GGMLQuantizationType.Q8_0)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    g = GGUFModel(path)
    host = None if pin_gguf else HostTier(g, [0, 1], n_slots=4, threads=2)
    se = StreamingExperts(g, [0, 1], n_slots=4, host=host, pin_gguf=pin_gguf)
    try:
        for l in (0, 1):
            se.prefetch(l, [0, 1, 2, 3, 4, 5])
            for e in range(E):
                slots = se.acquire_many(l, [e])
                slot = slots[0]
                (og, ng, *_), (ou, nu, *_), (od, nd, *_) = se.layout[l]
                for proj, off, nbytes in (("gate", og, ng), ("up", ou, nu), ("down", od, nd)):
                    got = se.pool[slot, off:off + nbytes]
                    ref = torch.from_numpy(np.array(g.expert_slices(l, proj)[0][e], copy=True)).cuda()
                    assert torch.equal(got, ref), f"mismatch on l={l} e={e} proj={proj} pin={pin_gguf}"
                se.release_many(l, [e], slots)
    finally:
        se.close()


@pytest.mark.gpu
def test_streaming_acquire_many_cold_hit_no_self_eviction(tmp_path: Path):
    """Regression test: acquiring a cold-cached expert alongside misses in acquire_many must not self-evict."""
    path = tmp_path / "cold_hit.gguf"
    w = GGUFWriter(str(path), "qwen3moe")
    H, I, E = 128, 64, 8
    w.add_uint32("qwen3moe.block_count", 1)
    w.add_uint32("qwen3moe.embedding_length", H)
    w.add_uint32("qwen3moe.attention.head_count", 2)
    w.add_uint32("qwen3moe.attention.head_count_kv", 2)
    w.add_uint32("qwen3moe.attention.key_length", 64)
    w.add_uint32("qwen3moe.rope.dimension_count", 64)
    w.add_float32("qwen3moe.rope.freq_base", 10000.0)
    w.add_uint32("qwen3moe.expert_count", E)
    w.add_uint32("qwen3moe.expert_used_count", 2)
    w.add_uint32("qwen3moe.expert_feed_forward_length", I)
    w.add_float32("qwen3moe.attention.layer_norm_rms_epsilon", 1e-6)
    w.add_string(Keys.Tokenizer.MODEL, "gpt2")
    w.add_token_list([f"t{i}" for i in range(64)])
    rng = np.random.default_rng(11)
    w.add_tensor("token_embd.weight", rng.standard_normal((64, H)).astype(np.float32) * 0.1)
    gu = rng.standard_normal((E, 2 * I, H)).astype(np.float32) * 0.1
    dn = rng.standard_normal((E, H, I)).astype(np.float32) * 0.1
    w.add_tensor("blk.0.ffn_gate_up_exps.weight", quantize(gu, GGMLQuantizationType.Q8_0), raw_dtype=GGMLQuantizationType.Q8_0)
    w.add_tensor("blk.0.ffn_down_exps.weight", quantize(dn, GGMLQuantizationType.Q8_0), raw_dtype=GGMLQuantizationType.Q8_0)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    g = GGUFModel(path)
    se = StreamingExperts(g, [0], n_slots=4)
    try:
        # Fill all 4 slots into cold LRU order: 0 (oldest), 1, 2, 3 (newest)
        se.prefetch(0, [0, 1, 2, 3])
        # Acquire 0 (hit, oldest in cold!) together with 3 misses (4, 5, 6) so all other slots must be evicted
        slots = se.acquire_many(0, [0, 4, 5, 6])
        assert len(set(slots)) == 4
        (og, ng, *_), _, _ = se.layout[0]
        for e, sl in zip((0, 4, 5, 6), slots):
            ref = torch.from_numpy(np.array(g.expert_slices(0, "gate")[0][e], copy=True)).cuda()
            assert torch.equal(se.pool[sl, og:og + ng], ref)
        se.release_many(0, [0, 4, 5, 6], slots)
    finally:
        se.close()


def _write_merged_moe_gguf(path: Path, n_layers: int, E: int, seed: int) -> GGUFModel:
    w = GGUFWriter(str(path), "qwen3moe")
    H, I = 128, 64
    w.add_uint32("qwen3moe.block_count", n_layers)
    w.add_uint32("qwen3moe.embedding_length", H)
    w.add_uint32("qwen3moe.attention.head_count", 2)
    w.add_uint32("qwen3moe.attention.head_count_kv", 2)
    w.add_uint32("qwen3moe.attention.key_length", 64)
    w.add_uint32("qwen3moe.rope.dimension_count", 64)
    w.add_float32("qwen3moe.rope.freq_base", 10000.0)
    w.add_uint32("qwen3moe.expert_count", E)
    w.add_uint32("qwen3moe.expert_used_count", 2)
    w.add_uint32("qwen3moe.expert_feed_forward_length", I)
    w.add_float32("qwen3moe.attention.layer_norm_rms_epsilon", 1e-6)
    w.add_string(Keys.Tokenizer.MODEL, "gpt2")
    w.add_token_list([f"t{i}" for i in range(64)])
    rng = np.random.default_rng(seed)
    w.add_tensor("token_embd.weight", rng.standard_normal((64, H)).astype(np.float32) * 0.1)
    for l in range(n_layers):
        gu = rng.standard_normal((E, 2 * I, H)).astype(np.float32) * 0.1
        dn = rng.standard_normal((E, H, I)).astype(np.float32) * 0.1
        w.add_tensor(f"blk.{l}.ffn_gate_up_exps.weight", quantize(gu, GGMLQuantizationType.Q8_0), raw_dtype=GGMLQuantizationType.Q8_0)
        w.add_tensor(f"blk.{l}.ffn_down_exps.weight", quantize(dn, GGMLQuantizationType.Q8_0), raw_dtype=GGMLQuantizationType.Q8_0)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return GGUFModel(path)


@pytest.mark.gpu
@pytest.mark.parametrize("use_working_set", [False, True])
def test_host_tier_stale_entries_do_not_pin_slots(tmp_path: Path, use_working_set: bool):
    """Regression: after an unmasked pass (step 1 / eval) fills the host tier with experts outside the fwd_topm
    working set, those stale entries must be evicted first. Before the fix, eviction always preferred
    GPU-duplicated entries, so stale host-only entries pinned slots forever and the working set (which fits in
    host + GPU capacity) was re-read from disk every step."""
    L, E = 4, 16
    g = _write_merged_moe_gguf(tmp_path / "ws.gguf", L, E, seed=5)
    ws = {l: [0, 1, 2, 3] for l in range(L)}  # 16 working-set experts
    host = HostTier(g, list(range(L)), n_slots=20, threads=2)  # host alone holds the whole working set
    se = StreamingExperts(g, list(range(L)), n_slots=4, host=host)

    def sweep(layers, experts_of):
        for l in layers:
            for e in experts_of(l):
                slots = se.acquire_many(l, [e])
                se.release_many(l, [e], slots)

    try:
        sweep(range(L), lambda l: range(E))  # unmasked pass: fills host with mostly-stale experts
        if use_working_set:
            host.set_working_set(ws)
        steady_reads = []
        for _ in range(4):  # fwd then bwd scan of the working set, like a training step
            host.stats.reset()
            sweep(range(L), ws.__getitem__)
            sweep(reversed(range(L)), ws.__getitem__)
            steady_reads.append(host.stats.reads)
        if use_working_set:
            assert steady_reads[-2:] == [0, 0], steady_reads
            res = host.residency(ws)
            assert res["resident_allowed"] == res["working_set"] == 16, res
        else:
            assert steady_reads[-1] > 0, "control: without a working set the old policy should keep re-reading"
    finally:
        se.close()


def test_guards_check_cpu_and_select_edge_cases():
    from ruskin import guards

    guards.reset()
    guards.flag("ok_cpu", torch.tensor(False))
    guards.check()

    zeros = {0: torch.zeros(4)}
    for rule in ("top", "esft-token", "esft-gate", "uniform", "random"):
        chosen, _ = select(zeros, zeros, rule, k=10, rank=4, seed=0)
        assert len(chosen[0]) >= 1
        assert share(zeros, chosen) == 0.0
