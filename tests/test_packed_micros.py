"""Padding-free micro-batches (runtime/packed.py) against the padded ones they replace."""
import os

import numpy as np
import pytest
import torch

from ruskin.arch.qwen4 import ple_hash_rows
from ruskin.runtime.packed import Seqs, pack_micros
from ruskin.runtime.prefix_cache import make_indexed_step

GGUF = os.environ.get(
    "RUSKIN_QWEN4_GGUF",
    os.path.expanduser("~/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"),
)


def _examples(lens, seed=0):
    r = np.random.default_rng(seed)
    return [(r.integers(100, 5000, n).tolist(), [(max(0, n - 6), n)]) for n in lens]


def test_pack_keeps_every_token_and_weight():
    ex = _examples([5, 70, 3, 64, 1, 130, 65])
    micros, _ = make_indexed_step(ex, list(range(len(ex))), 260, 0, True, 0)
    assert len(micros) > 2
    packed = pack_micros(micros, 220)
    assert 1 < len(packed) < len(micros) and all(p.ids.shape == p.weights.shape == (1, p.n_tokens) for p in packed)
    rows = [(mb.ids[b, :n], mb.weights[b, :n]) for mb in micros for b, n in enumerate(mb.lengths.tolist())]
    assert torch.equal(torch.cat([i for i, _ in rows]), torch.cat([p.ids[0] for p in packed]))
    # the loss of row b reads weights[1:]: an example's first weight is never used, and must not be used once packed
    assert torch.equal(torch.cat([torch.cat([w.new_zeros(1), w[1:]]) for _, w in rows]),
                       torch.cat([p.weights[0] for p in packed]))


def test_pad_unpad_roundtrip_and_ple_hash():
    s = Seqs([[3, 1, 4], [9, 7]])
    x = torch.arange(s.n * 2.0).view(1, s.n, 2)
    pads = [p for p, in s.padded(x)]
    assert [tuple(p.shape) for p in pads] == [(3, 4, 2), (2, 9, 2)] and torch.equal(s.unpad(pads), x)
    ids = torch.randint(0, 50, (1, s.n))
    ids[0, 4] = 7  # an eos inside the row resets the n-gram as well
    a = ([3, 5, 9], [11, 13, 17, 19], [0, 11, 24, 41], 7)
    got = ple_hash_rows(ids, *a, starts=s.starts.numpy())
    want = torch.cat([ple_hash_rows(i, *a) for i in ids.split(s.cu_cpu.diff().tolist(), 1)], 1)
    assert torch.equal(got, want)


@pytest.mark.gpu
@pytest.mark.skipif(not (torch.cuda.is_available() and os.path.exists(GGUF)), reason="needs CUDA and the Qwen4 GGUF")
def test_packed_step_matches_padded():
    """Loss and LoRA gradients of a real-model step, fp32, over GDN, QSA and PLE layers."""
    from ruskin.arch.layers import _gpu_supports_fla
    from ruskin.arch.model import Model, layer_major_step, lm_loss, loss_rows
    from ruskin.gguf_file import GGUFModel
    from ruskin.runtime.streaming import StreamingExperts
    if not _gpu_supports_fla(torch.device("cuda")):
        pytest.skip("needs fla's kernels")
    g = GGUFModel(GGUF)
    layers = [0, 1, 2, 3]
    assert set(layers) & set(g.config.ple_layers) and {g.config.layer_types[i] for i in layers} > {"linear"}
    torch.manual_seed(3)
    model = Model(g, layers=layers, rank=4, dtype=torch.float32, head=True, dense_offload=True, device="cuda")
    prov = StreamingExperts(g, layers, n_slots=256)
    model.set_experts(prov)
    try:
        for p in model.lora_parameters():
            p.data.normal_(0.0, 0.02)
        ex = _examples([2, 70, 33, 64, 1, 130, 65])

        ffn_rows, last = [], model.layers[-1]
        last.ffn = lambda h, real=last.ffn: (ffn_rows.append(h.shape[0]), real(h))[1]

        def run(ms, live=False):
            for p in model.lora_parameters():
                p.grad = None
            loss = layer_major_step(model, [m.ids for m in ms],
                                    lambda m, h: lm_loss(model, h, ms[m].ids, ms[m].weights), provider=prov,
                                    act_device="cpu", batched_ffn=True, pad_id=0, lengths=[m.lengths for m in ms],
                                    live=[loss_rows(m.weights) for m in ms] if live else None)
            return float(loss), torch.cat([p.grad.flatten() for p in model.lora_parameters() if p.grad is not None])
        micros, rebatched = (make_indexed_step(ex, list(range(len(ex))), n, 0, True, 0)[0] for n in (200, 1000))
        assert len(micros) > len(rebatched)
        (l0, g0), (l1, g1), (l2, g2) = run(micros), run(rebatched), run(pack_micros(micros, 4096))
        # batching the same padded rows differently already moves the result (rounding, near-tie routing), so packing is
        # held to that distance rather than to a fixed one
        rel = [((g - g0).norm() / g0.norm()).item() for g in (g1, g2)]
        assert abs(l2 - l0) < 3 * abs(l1 - l0) + 1e-3 * l0 and rel[1] < 3 * rel[0] + 1e-3, (l0, l1, l2, rel)
        # the last FFN on the scored positions only: the same step
        for ms in (micros, pack_micros(micros, 4096)):
            for m in ms:
                m.weights[:, ::3] = 0.0
            (la, ga), (lb, gb) = run(ms), run(ms, live=True)
            assert ffn_rows[-2:] == [sum(int(loss_rows(m.weights).sum()) for m in ms)] * 2 and ffn_rows[-1] < ffn_rows[-3]
            r = ((gb - ga).norm() / ga.norm()).item()
            assert abs(lb - la) < 1e-4 * la and r < 1e-3, (la, lb, r)
        print("loss", l0, l1, l2, "grad rel", rel)
    finally:
        prov.close()
        model.close()
