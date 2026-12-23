"""Fused autograd nodes and row moves against the plain compositions they replace."""
import pytest
import torch
import torch.nn as nn

from ruskin.arch import layers as L
from ruskin.arch.model import _mmerge, _mtake, _mtake_cat, _row_slots

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


class _W:
    def __init__(self, n, k):
        self.w, self.n, self.k = torch.randn(n, k, device="cuda") / k ** 0.5, n, k

    def get(self, dtype):
        return self.w.to(dtype)


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5), (torch.bfloat16, 1e-2)])
def test_lora_linear_fused_matches_plain(dtype, tol, monkeypatch):
    torch.manual_seed(0)
    lin = L.LoRALinear.__new__(L.LoRALinear)
    nn.Module.__init__(lin)
    lin.qw, lin.rank, lin.scale = _W(384, 256), 16, 1.7
    lin.A = nn.Parameter(torch.randn(16, 256, device="cuda") / 16)
    lin.B = nn.Parameter(torch.randn(384, 16, device="cuda") / 16)
    x0, gy = torch.randn(3, 700, 256, device="cuda"), torch.randn(3, 700, 384, device="cuda")

    def run(fused, dt):
        monkeypatch.setattr(L, "LORA_FUSED", fused)
        lin.zero_grad()
        x = x0.clone().to(dt).requires_grad_()
        y = lin(x)
        y.backward(gy.to(dt))
        assert lin.A.grad.dtype == torch.float32
        return [t.detach().float().clone() for t in (y, x.grad, lin.A.grad, lin.B.grad)]
    ref = run(False, torch.float32)
    got, old = run(True, dtype), run(False, dtype)
    rel = lambda a, b: ((a - b).norm() / b.norm()).item()
    for name, a, o, b in zip(("y", "dx", "dA", "dB"), got, old, ref):
        assert rel(a, b) < tol, (name, rel(a, b))
        assert rel(a, b) <= 1.1 * rel(o, b) + 1e-6, (name, "less accurate than the plain path", rel(a, b), rel(o, b))


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5), (torch.bfloat16, 1e-2)])
@pytest.mark.parametrize("use", ["both", "first", "second"])
def test_lora_linear_split_matches_split(dtype, tol, use, monkeypatch):
    torch.manual_seed(0)
    lin = L.LoRALinear.__new__(L.LoRALinear)
    nn.Module.__init__(lin)
    lin.qw, lin.rank, lin.scale = _W(384, 256), 16, 1.7
    lin.A = nn.Parameter(torch.randn(16, 256, device="cuda") / 16)
    lin.B = nn.Parameter(torch.randn(384, 16, device="cuda") / 16)
    x0, g1, g2 = (torch.randn(1, 700, n, device="cuda") for n in (256, 256, 128))

    def run(fused, dt):
        monkeypatch.setattr(L, "LORA_FUSED", fused)
        lin.zero_grad()
        x = x0.clone().to(dt).requires_grad_()
        a, b = lin.split2(x, 256)
        assert not fused or (a.is_contiguous() and b.is_contiguous())
        torch.autograd.backward(*zip(*[(t, g.to(dt)) for t, g, u in ((a, g1, "first"), (b, g2, "second")) if use in ("both", u)]))
        return [t.detach().float().clone() for t in (a, b, x.grad, lin.A.grad, lin.B.grad)]
    ref = run(False, torch.float32)
    got, old = run(True, dtype), run(False, dtype)
    rel = lambda a, b: ((a - b).norm() / b.norm()).item()
    for name, a, o, b in zip(("y1", "y2", "dx", "dA", "dB"), got, old, ref):
        assert rel(a, b) < tol, (name, rel(a, b))
        assert rel(a, b) <= 1.25 * rel(o, b) + 1e-6, (name, "less accurate than the plain path", rel(a, b), rel(o, b))


def test_lora_linear_fused_frozen_input():
    lin = L.LoRALinear.__new__(L.LoRALinear)
    nn.Module.__init__(lin)
    lin.qw, lin.rank, lin.scale = _W(64, 64), 4, 1.0
    lin.A, lin.B = nn.Parameter(torch.randn(4, 64, device="cuda")), nn.Parameter(torch.randn(64, 4, device="cuda"))
    lin(torch.randn(5, 64, device="cuda")).sum().backward()
    assert lin.A.grad is not None and lin.B.grad is not None


@pytest.mark.parametrize("use", ["both", "norm", "bypass"])
def test_residual_grouped_norm_matches_separate(use):
    from ruskin.kernels.hc_triton import GroupedRMSNormFn, ResidualGroupedRMSNormFn
    torch.manual_seed(1)
    x0, w = torch.randn(2, 300, 2048, device="cuda").bfloat16(), torch.rand(2048, device="cuda")
    ga, gb = torch.randn_like(x0), torch.randn_like(x0)

    def loss(r, n):
        return (r * ga).float().sum() * (use != "norm") + (n * gb).float().sum() * (use != "bypass")
    x = x0.clone().requires_grad_()
    r, n = ResidualGroupedRMSNormFn.apply(x, w, 1e-6, 4)
    assert torch.equal(r, x0)
    parts = []
    if use != "norm":
        parts.append((r, ga))
    if use != "bypass":
        parts.append((n, gb))
    torch.autograd.backward([p[0] for p in parts], [p[1] for p in parts])
    x1 = x0.clone().requires_grad_()
    n1 = GroupedRMSNormFn.apply(x1, w, 1e-6, 4)
    assert torch.equal(n, n1)
    n1.backward(gb)
    ref = (ga.float() if use != "norm" else 0) + (x1.grad.float() if use != "bypass" else 0)
    assert ((x.grad.float() - ref).norm() / ref.norm()).item() < 4e-3


def test_joined_rows_are_not_copied():
    masks = [torch.ones(1, n, dtype=torch.bool, device="cuda") for n in (50, 80)]
    slots = _row_slots(2, torch.empty(1, 1, 32, device="cuda").bfloat16(), masks)
    for s in slots:
        s.normal_()
    y = _mtake_cat(slots, masks)
    assert y.shape == (130, 32) and y.data_ptr() == slots[0].data_ptr() and torch.equal(y, torch.cat([s[0] for s in slots]))
    # out of order, with a gap, or from separate allocations: copied
    for xs in (slots[::-1], [slots[0][:, :40], slots[1]], [slots[0], slots[1].clone()]):
        ms = [torch.ones(x.shape[:2], dtype=torch.bool, device="cuda") for x in xs]
        z = _mtake_cat(xs, ms)
        assert z.data_ptr() != xs[0].data_ptr() and torch.equal(z, torch.cat([x[0] for x in xs]))
    masks[0][0, -1] = False
    assert _row_slots(2, y[None], [m.clone() for m in masks]) == [None, None]


def test_row_moves():
    xs = [torch.randn(3, 50, 32, device="cuda").bfloat16(), torch.randn(2, 80, 32, device="cuda").bfloat16()]
    masks = [torch.arange(x.shape[1], device="cuda")[None] < torch.randint(10, x.shape[1] + 1, (x.shape[0], 1), device="cuda")
             for x in xs]
    masks[1][:] = True
    assert torch.equal(_mtake_cat(xs, masks), torch.cat([_mtake(x, m) for x, m in zip(xs, masks)]))
    for x, m in zip(xs, masks):
        src = torch.randn(int(m.sum()), 32, device="cuda").bfloat16()
        ref = x.clone()
        ref[m] = src
        assert torch.equal(_mmerge(x, m, src), ref)


def test_load_private_copies_exact_range(tmp_path):
    import threading

    import numpy as np

    from ruskin.arch.qwen4 import _load_private
    data = np.random.default_rng(0).integers(0, 256, 1_000_003, dtype=np.uint8)
    f = tmp_path / "t.bin"
    f.write_bytes(data.tobytes())
    done, got = threading.Event(), []
    _load_private(f, 4097, 900_001, lambda b: (got.append(b), done.set()), chunk=65_536)
    assert done.wait(20) and len(got) == 1 and np.array_equal(got[0], data[4097:4097 + 900_001])
    short = threading.Event()
    _load_private(f, 4097, 2_000_000, lambda b: short.set(), chunk=65_536)  # past the end: must never report success
    assert not short.wait(1)


@pytest.mark.parametrize("use", ["both", "linear", "bypass"])
def test_qlinear_bypass_matches_separate(use):
    torch.manual_seed(2)
    qw, x0 = _W(96, 512), torch.randn(3, 200, 512, device="cuda").bfloat16()
    ga, gb = torch.randn_like(x0), torch.randn(3, 200, 96, device="cuda").bfloat16()
    x = x0.clone().requires_grad_()
    r, y = L._QLinearBypassFn.apply(x, qw)
    assert torch.equal(r, x0) and torch.equal(y, L._QLinearFn.apply(x0, qw))
    outs = ([(r, ga.clone())] if use != "linear" else []) + ([(y, gb)] if use != "bypass" else [])
    torch.autograd.backward([o for o, _ in outs], [g for _, g in outs])
    ref = (ga.float() if use != "linear" else 0) + (gb.float() @ qw.w.bfloat16().float() if use != "bypass" else 0)
    assert ((x.grad.float() - ref).norm() / ref.norm()).item() < 4e-3
