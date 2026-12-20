"""CPU unit tests for ``ruskin export``: dtype encodings bit for bit, refusals, the sparse map version key, and which
base tensor each LoRA target is written against. End-to-end application in llama.cpp is test_llamacpp_adapter.py."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from gguf import GGUFWriter

from ruskin.export import LORA_MAP_VERSION, LORA_MAP_VERSION_KEY, export_gguf_lora, save_adapter_weights
from ruskin.third_party.gguf import GGUFReader

H, E, I, R = 16, 4, 6, 4


def _base(path: Path, *, gdn: str | None = None) -> Path:
    """Minimal qwen35moe GGUF: only what the exporter reads (arch, expert counts, tensor shapes)."""
    w = GGUFWriter(str(path), "qwen35moe")
    w.add_uint32("qwen35moe.expert_count", E)
    w.add_uint32("qwen35moe.expert_used_count", 2)
    z = lambda *s: np.zeros(s, np.float32)  # noqa: E731
    w.add_tensor("blk.0.attn_q.weight", z(8, H))
    if gdn is not None:
        w.add_tensor(f"blk.0.{gdn}.weight", z(24, H))
    w.add_tensor("blk.0.ffn_gate_inp.weight", z(E, H))
    w.add_tensor("blk.0.ffn_gate_exps.weight", z(E, I, H))
    w.add_tensor("blk.0.ffn_up_exps.weight", z(E, I, H))
    w.add_tensor("blk.0.ffn_down_exps.weight", z(E, H, I))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def _run(tmp: Path, sd: dict[str, torch.Tensor], base: Path, experts=(1, 3)) -> Path:
    run = tmp / "run"
    run.mkdir()
    (run / "args.json").write_text(json.dumps({"model": str(base), "alpha": 8.0}))
    if any(".expert_lora." in k for k in sd):
        (run / "expert_lora.json").write_text(json.dumps({"rule": "t", "rank": R, "layers": {"0": {"experts": list(experts)}}}))
    save_adapter_weights(sd, run / "adapter.safetensors")
    return run


def _sd(seed: int = 0, scale: float = 1.0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    rn = lambda *s: torch.randn(*s, generator=g) * scale  # noqa: E731
    return {
        "layers.0.mixer.q.A": rn(R, H), "layers.0.mixer.q.B": rn(8, R),
        "layers.0.mlp.expert_lora.A_gu": rn(2, R, H), "layers.0.mlp.expert_lora.B_gu": rn(2, 2 * I, R),
        "layers.0.mlp.expert_lora.A_d": rn(2, R, I), "layers.0.mlp.expert_lora.B_d": rn(2, H, R),
    }


def _decode(t) -> np.ndarray:
    """A reader tensor's values as float32 in numpy order, decoding F16/BF16 by hand (independent of the writer)."""
    dims = [int(x) for x in t.shape]
    while len(dims) > 1 and dims[-1] == 1:
        dims.pop()
    shape = tuple(reversed(dims))
    raw = np.asarray(t.data).reshape(-1)
    kind = t.tensor_type.name
    if kind == "F32":
        return raw.view(np.float32).reshape(shape)
    if kind == "F16":
        return raw.view(np.float16).astype(np.float32).reshape(shape)
    assert kind == "BF16", kind
    return (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(shape)


def _expected(sd, name: str, dtype: str) -> np.ndarray:
    """What the exporter must store for ``name``, from the state dict, rounded as torch rounds (nearest even)."""
    rnd = {"f32": torch.float32, "f16": torch.float16, "bf16": torch.bfloat16}[dtype]
    q = lambda t: t.to(rnd).float().numpy()  # noqa: E731
    if name == "blk.0.attn_q.weight.lora_a":
        return q(sd["layers.0.mixer.q.A"])
    if name == "blk.0.attn_q.weight.lora_b":
        return q(sd["layers.0.mixer.q.B"])
    a_gu, b_gu = sd["layers.0.mlp.expert_lora.A_gu"], sd["layers.0.mlp.expert_lora.B_gu"]
    a_d, b_d = sd["layers.0.mlp.expert_lora.A_d"], sd["layers.0.mlp.expert_lora.B_d"]
    src = {
        "blk.0.ffn_gate_exps.weight.lora_a": a_gu, "blk.0.ffn_up_exps.weight.lora_a": a_gu,
        "blk.0.ffn_gate_exps.weight.lora_b": b_gu[:, :I], "blk.0.ffn_up_exps.weight.lora_b": b_gu[:, I:],
        "blk.0.ffn_down_exps.weight.lora_a": a_d, "blk.0.ffn_down_exps.weight.lora_b": b_d,
    }[name]
    full = np.zeros((E, *src.shape[1:]), np.float32)
    full[[1, 3]] = q(src)
    return full


@pytest.mark.parametrize("dtype", ["f32", "f16", "bf16"])
def test_export_dtype_encodings_are_exact(tmp_path, dtype):
    sd = _sd()
    out = export_gguf_lora(_run(tmp_path, sd, _base(tmp_path / "base.gguf")), dtype=dtype)
    r = GGUFReader(str(out))
    assert r.fields["general.type"].contents() == "adapter" and r.fields["adapter.type"].contents() == "lora"
    assert float(r.fields["adapter.lora.alpha"].contents()) == 8.0  # llama.cpp scale = alpha / rank, as LoRALinear
    names = {t.name for t in r.tensors}
    assert names == {f"blk.0.{n}.weight.lora_{ab}" for n in ("attn_q", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")
                     for ab in "ab"}
    want_type = {"f32": "F32", "f16": "F16", "bf16": "BF16"}[dtype]
    for t in r.tensors:
        assert t.tensor_type.name == want_type, t.name
        np.testing.assert_array_equal(_decode(t), _expected(sd, t.name, dtype), err_msg=t.name)


def test_default_export_is_f32_and_byte_identical(tmp_path):
    base = _base(tmp_path / "base.gguf")
    run = _run(tmp_path, _sd(), base)
    a = export_gguf_lora(run, out_path=tmp_path / "default.gguf")
    b = export_gguf_lora(run, out_path=tmp_path / "f32.gguf", dtype="f32")
    assert a.read_bytes() == b.read_bytes()


def test_sparse_map_is_f32_and_versioned_dense_is_not(tmp_path):
    run = _run(tmp_path, _sd(), _base(tmp_path / "base.gguf"))
    dense = GGUFReader(str(export_gguf_lora(run, dtype="bf16")))
    sparse = GGUFReader(str(export_gguf_lora(run, sparse_experts=True, dtype="bf16")))
    assert LORA_MAP_VERSION_KEY not in dense.fields
    assert int(sparse.fields[LORA_MAP_VERSION_KEY].parts[-1][0]) == LORA_MAP_VERSION == 1
    maps = [t for t in sparse.tensors if t.name.endswith(".lora_map")]
    assert len(maps) == 3 and all(t.tensor_type.name == "F32" for t in maps)
    emap = _decode(maps[0])
    np.testing.assert_array_equal(emap[[1, 3]], [[0, 0], [1, 0]])  # experts 1, 3 -> slots 0, 1
    assert (emap[[0, 2], 1] == 1).all()  # unselected experts point at a zero slot


def test_f16_overflow_is_refused(tmp_path):
    sd = _sd()
    sd["layers.0.mixer.q.B"][0, 0] = 1e5
    run = _run(tmp_path, sd, _base(tmp_path / "base.gguf"))
    with pytest.raises(ValueError, match="F16 range"):
        export_gguf_lora(run, dtype="f16")
    export_gguf_lora(run, dtype="bf16")  # bf16 has the range


@pytest.mark.parametrize("dtype", ["f32", "f16", "bf16"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_non_finite_adapter_is_refused(tmp_path, dtype, bad):
    sd = _sd()
    sd["layers.0.mlp.expert_lora.A_d"][1, 0, 0] = bad
    with pytest.raises(ValueError, match="NaN/Inf"):
        export_gguf_lora(_run(tmp_path, sd, _base(tmp_path / "base.gguf")), dtype=dtype)


def test_unknown_dtype_is_refused(tmp_path):
    with pytest.raises(ValueError, match="dtype must be one of"):
        export_gguf_lora(tmp_path, dtype="fp8")


@pytest.mark.parametrize("gdn", ["attn_qkv_gate", "ssm_in"])
def test_qkvz_targets_the_fused_tensor_the_base_has(tmp_path, gdn):
    """The trainer's ``qkvz`` wraps ``attn_qkv_gate`` if the base has it, else ``ssm_in``; export must agree."""
    g = torch.Generator().manual_seed(1)
    sd = {"layers.0.mixer.qkvz.A": torch.randn(R, H, generator=g), "layers.0.mixer.qkvz.B": torch.randn(24, R, generator=g)}
    out = export_gguf_lora(_run(tmp_path, sd, _base(tmp_path / "base.gguf", gdn=gdn)))
    assert {t.name for t in GGUFReader(str(out)).tensors} == {f"blk.0.{gdn}.weight.lora_a", f"blk.0.{gdn}.weight.lora_b"}


def test_cli_export_passes_dtype(monkeypatch, tmp_path):
    from ruskin import cli

    seen = {}
    monkeypatch.setattr("ruskin.export.export_gguf_lora", lambda *a, **k: seen.update(k))
    cli.main(["export", str(tmp_path), "--dtype", "bf16"])
    assert seen["dtype"] == "bf16"
    seen.clear()
    cli.main(["export", str(tmp_path)])
    assert seen["dtype"] == "f32"
    with pytest.raises(SystemExit):
        cli.main(["export", str(tmp_path), "--dtype", "fp8"])
