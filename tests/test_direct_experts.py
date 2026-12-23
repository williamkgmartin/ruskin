"""The no-LoRA expert path (direct GEMMs from the quantized pool) against a float32 reference, for pools that hold the
whole layer (one acquire per layer, unbounded fused groups) and pools that do not (one acquire per group)."""
import types

import pytest
import torch

from ruskin import ggml
from ruskin.arch import layers as L

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

H, I, E, K = 512, 256, 32, 4
BLOCK, SCALES = {8: 34, 12: 144, 23: 136}, {8: 1, 12: 2, 23: 1}  # bytes per block, leading f16 scales


class Pool:
    def __init__(self, holds_all, Q):
        self.q = Q
        g = torch.Generator("cuda").manual_seed(0)
        rb = ggml.row_bytes(Q, H), ggml.row_bytes(Q, I)
        n = I * rb[0]
        self.layout = {0: [(0, n, Q, H, I), (n, n, Q, H, I), (2 * n, H * rb[1], Q, I, H)]}
        self.slot_bytes = 2 * n + H * rb[1]
        self.pool = torch.randint(0, 256, (E, self.slot_bytes), dtype=torch.uint8, device="cuda", generator=g)
        b = self.pool.view(-1, BLOCK[Q])
        lo = torch.tensor([0.003, 0.002][:SCALES[Q]], dtype=torch.float16).view(torch.uint8).cuda()
        b[:, :lo.numel()] = lo
        self.perm = torch.randperm(E).tolist()
        self.holds_all, self.held, self.max_acquire = holds_all, 0, 0

    def prepare(self, layer, es):
        pass

    def acquire_many(self, layer, es):
        self.held += len(es)
        self.max_acquire = max(self.max_acquire, len(es))
        return [self.perm[e] for e in es]

    def release_many(self, layer, es, slots):
        assert [self.perm[e] for e in es] == list(slots)
        self.held -= len(es)

    def dense(self):
        f = lambda e, i: ggml.dequantize(self.pool[self.perm[e], (o := self.layout[0][i])[0]:o[0] + o[1]].view(o[4], -1),
                                         self.q, o[3], torch.float32)
        return [[f(e, i) for i in range(3)] for e in range(E)]


@pytest.mark.parametrize("holds_all", [True, False])
@pytest.mark.parametrize("fused_max", [0, 128])
@pytest.mark.parametrize("qtype", [8, 12, 23])
def test_direct_matches_reference(holds_all, fused_max, qtype, monkeypatch):
    monkeypatch.setattr(L, "FUSED_MAX_N", fused_max)
    monkeypatch.setattr(L, "GROUP_BYTES", 8 * 2 * I * H * 2)
    monkeypatch.setattr(L, "GROUP_BYTES_FWD", 12 * 2 * I * H * 2)
    c = types.SimpleNamespace(n_experts=E, expert_dim=I, hidden=H, gate_softcap=0.0, up_softcap=0.0)
    p, N = Pool(holds_all, qtype), 1500
    g = torch.Generator("cuda").manual_seed(1)
    # skewed routing: some experts get a few rows, some hundreds, one none
    bias = torch.linspace(-3, 3, E, device="cuda")
    bias[5] = -1e9
    idx = (torch.randn(N, E, device="cuda", generator=g) + bias).topk(K).indices
    w = torch.rand(N, K, device="cuda", generator=g).bfloat16().requires_grad_()
    x = torch.randn(N, H, device="cuda", generator=g).bfloat16().requires_grad_()
    gy = torch.randn(N, H, device="cuda", generator=g).bfloat16()
    y = L.ExpertsFn.apply(x, w, idx, None, None, None, None, 0, p, c)
    y.backward(gy)
    assert p.held == 0 and (p.max_acquire > 12) == holds_all

    W = p.dense()
    xr, wr = x.detach().float().requires_grad_(), w.detach().float().requires_grad_()
    out = torch.zeros(N, H, device="cuda")
    for e in range(E):
        r, k = (idx == e).nonzero(as_tuple=True)
        a = xr[r]
        h = torch.nn.functional.silu(a @ W[e][0].t()) * (a @ W[e][1].t())
        out = out.index_add(0, r, (h @ W[e][2].t()) * wr[r, k, None])
    out.backward(gy.float())
    for name, a, b in (("y", y, out), ("dx", x.grad, xr.grad), ("dw", w.grad, wr.grad)):
        err = ((a.detach().float() - b.detach()).norm() / b.detach().norm()).item()
        assert err < 1.5e-2, (name, err)


def test_group_by_count_is_a_sorted_partition():
    idx = torch.randint(0, 40, (3000, K), device="cuda") % 37
    order, segs = L._group_by_count(idx, 40)
    flat = idx.reshape(-1)
    assert torch.equal(order.sort().values, torch.arange(flat.numel(), device="cuda"))
    assert [n for _, _, n in segs] == sorted(n for _, _, n in segs) and len(segs) == 37
    for e, s, n in segs:
        rows = order[s:s + n]
        assert (flat[rows] == e).all() and (rows.diff() > 0).all() and n == (flat == e).sum()


@pytest.mark.parametrize("fused_max", [0, 128])
def test_kept_projections_give_the_same_backward(fused_max, monkeypatch):
    """A step's forward can leave the gate/up projections for its backward: same gradients, and no second GEMM."""
    monkeypatch.setattr(L, "FUSED_MAX_N", fused_max)
    c = types.SimpleNamespace(n_experts=E, expert_dim=I, hidden=H, gate_softcap=0.0, up_softcap=0.0)
    p, N = Pool(True, 23), 1500
    g = torch.Generator("cuda").manual_seed(1)
    x0 = torch.randn(N, H, device="cuda", generator=g).bfloat16()
    w0 = torch.rand(N, K, device="cuda", generator=g).bfloat16()
    idx = torch.rand(N, E, device="cuda", generator=g).topk(K, dim=1).indices
    gy = torch.randn(N, H, device="cuda", generator=g).bfloat16()
    out = {}
    for keep in (False, True):
        plans = {"gu_arena": None} if keep else {}
        with torch.no_grad():
            y = L.ExpertsFn.apply(x0, w0, idx, *[None] * 4, 0, p, c, False, None, plans, 0)
        assert (("gu", 0) in plans) == keep
        x, w = x0.clone().requires_grad_(), w0.clone().requires_grad_()
        n = []
        for k in (L._FusedChunk, L._BatchChunk):
            monkeypatch.setattr(k, "gu", lambda self, *a, _f=k.gu, **kw: (n.append(1), _f(self, *a, **kw))[1])
        L.ExpertsFn.apply(x, w, idx, *[None] * 4, 0, p, c, True, None, plans, 0).backward(gy)
        assert ("gu", 0) not in plans and bool(n) != keep
        out[keep] = (y, x.grad, w.grad)
        monkeypatch.undo()
        monkeypatch.setattr(L, "FUSED_MAX_N", fused_max)
    rel = lambda a, b: ((a.float() - b.float()).norm() / b.float().norm()).item()
    assert all(rel(a, b) < 2e-4 for a, b in zip(out[True], out[False])), [rel(a, b) for a, b in zip(out[True], out[False])]


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_small_upload_skips_the_copy_queue(dtype):
    """Offsets arrive intact, and do not wait for a large host->device copy queued before them on another stream."""
    dev = torch.device("cuda")
    L.small_pin_reset()
    for n in (1, 127, 128, 129, 5000):
        v = torch.randint(-2**31, 2**31 - 1, (n,)).tolist()
        assert L._h2d_i32(v, dev, dtype).tolist() == v
    big, side = torch.empty(512 << 20, dtype=torch.uint8, pin_memory=True), torch.cuda.Stream()
    dst = torch.empty_like(big, device=dev)
    torch.cuda.synchronize()
    with torch.cuda.stream(side):
        dst.copy_(big, non_blocking=True)
        copied = side.record_event()
    got = L._h2d_i32([3, 1, 2], dev, dtype)
    ev = torch.cuda.current_stream().record_event()
    ev.synchronize()
    assert not copied.query(), "the upload waited for the large copy"
    assert got.tolist() == [3, 1, 2]
    torch.cuda.synchronize()
