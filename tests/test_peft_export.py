"""``ruskin export --format peft``: Hugging Face PEFT adapters (vLLM / PEFT) from a Ruskin run.

The oracle is llama.cpp's own ``convert_lora_to_gguf.py``, an independent implementation of the HF -> GGUF layout
(names, V-head tiling, Qwen3-Next's interleaved ``in_proj_qkvz``):

    convert_lora_to_gguf(export_peft(run))  ==  export_gguf(run)       as deltas  scale * B @ A, per GGUF tensor

``export_gguf`` is checked against llama.cpp's runtime by test_llamacpp_adapter.py, so the PEFT file carries exactly
the adapter Ruskin trained iff the converter turns it back into the same deltas. Ranks may differ (PEFT export pads
to one rank and folds the scale into ``B``), so deltas, not factors, are compared. Fused ``attn_qkv_gate`` and legacy
``ssm_in`` GGUF deltas are first cut into the ``attn_qkv`` + ``attn_gate`` pair the converter always emits.

The layout cases run on synthetic bases with ``num_v_heads = 3 * num_k_heads``, so the V-head reorder is neither the
identity nor its own inverse (llama.cpp's tiny fixtures have equal head counts). The end-to-end test then runs a
converted PEFT adapter in llama.cpp on those fixtures against the merged-weight oracle of test_llamacpp_adapter.py.

CPU-only checks (config, names, padding, refusals) need nothing; the converter checks need ``RUSKIN_LLAMA_CPP``.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from gguf import GGUFWriter
from safetensors.torch import load_file, save_file

from ruskin.export import export_gguf_lora, save_adapter_weights
from ruskin.export_peft import export_peft_lora
from ruskin.third_party.gguf import GGUFReader

H, NK, NV, DK, DV, R, ALPHA = 16, 2, 6, 3, 5, 4, 8.0
N_QKV, N_Z = 2 * NK * DK + NV * DV, NV * DV
N_HEAD, D_HEAD, FF_SH, PLE_D, E, I_EXP = 2, 4, 12, 6, 4, 6

HF_ARCH = {"qwen35moe": "Qwen3_5MoeForCausalLM", "qwen4exp": "Qwen4ExpForCausalLM",
           "qwen3next": "Qwen3NextForCausalLM", "qwen3moe": "Qwen3MoeForCausalLM"}
# (arch, GDN layout): split attn_qkv + attn_gate, fused attn_qkv_gate, legacy ssm_in; "none" = no GDN layer
CASES = [("qwen35moe", "split"), ("qwen35moe", "fused"), ("qwen4exp", "split"), ("qwen4exp", "fused"),
         ("qwen3next", "split"), ("qwen3next", "legacy"), ("qwen3moe", "none")]


# --------------------------------------------------------------------------------------------- synthetic runs


def _base(path: Path, arch: str, layout: str, *, n_k: int = NK, n_v: int = NV) -> Path:
    """Two-layer base holding only what the exporters read: layer 0 GDN (or attention for qwen3moe), layer 1
    attention, a shared expert where the arch has one, PLE on qwen4exp, and routed experts."""
    w = GGUFWriter(str(path), arch)
    if layout != "none":
        for k, v in (("ssm.group_count", n_k), ("ssm.time_step_rank", n_v), ("ssm.state_size", DK),
                     ("ssm.inner_size", n_v * DV)):
            w.add_uint32(f"{arch}.{k}", v)
    w.add_uint32(f"{arch}.expert_count", E)
    w.add_uint32(f"{arch}.expert_used_count", 2)
    z = lambda *s: np.zeros(s, np.float32)  # noqa: E731
    n_qkv, n_z = 2 * n_k * DK + n_v * DV, n_v * DV
    if layout == "split":
        w.add_tensor("blk.0.attn_qkv.weight", z(n_qkv, H))
        w.add_tensor("blk.0.attn_gate.weight", z(n_z, H))
    elif layout == "fused":
        w.add_tensor("blk.0.attn_qkv_gate.weight", z(n_qkv + n_z, H))
    elif layout == "legacy":
        w.add_tensor("blk.0.ssm_in.weight", z(n_qkv + n_z, H))
    if layout != "none":
        w.add_tensor("blk.0.ssm_out.weight", z(H, n_z))
    attn_layers = (0, 1) if layout == "none" else (1,)
    for i in attn_layers:
        q_rows = 2 * N_HEAD * D_HEAD if arch in ("qwen3next", "qwen35moe", "qwen4exp") else N_HEAD * D_HEAD  # + gate
        w.add_tensor(f"blk.{i}.attn_q.weight", z(q_rows, H))
        w.add_tensor(f"blk.{i}.attn_k.weight", z(D_HEAD, H))
        w.add_tensor(f"blk.{i}.attn_v.weight", z(D_HEAD, H))
        w.add_tensor(f"blk.{i}.attn_output.weight", z(H, N_HEAD * D_HEAD))
    for i in (0, 1):
        if arch != "qwen3moe":
            w.add_tensor(f"blk.{i}.ffn_gate_shexp.weight", z(FF_SH, H))
            w.add_tensor(f"blk.{i}.ffn_up_shexp.weight", z(FF_SH, H))
            w.add_tensor(f"blk.{i}.ffn_down_shexp.weight", z(H, FF_SH))
        w.add_tensor(f"blk.{i}.ffn_gate_inp.weight", z(E, H))
        w.add_tensor(f"blk.{i}.ffn_gate_up_exps.weight", z(E, 2 * I_EXP, H))
        w.add_tensor(f"blk.{i}.ffn_down_exps.weight", z(E, H, I_EXP))
    if arch == "qwen4exp":
        w.add_tensor("blk.0.ple_key.weight", z(H, PLE_D))
        w.add_tensor("blk.0.ple_value.weight", z(H, PLE_D))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def _targets(path: Path) -> dict[str, tuple[int, int]]:
    """Ruskin state-dict prefix -> (out, in) for every dense LoRA target the base above offers."""
    shapes = {t.name: [int(x) for x in t.shape][:2] for t in GGUFReader(str(path)).tensors}
    mixer = {"attn_qkv": "qkv", "attn_gate": "z", "attn_qkv_gate": "qkvz", "ssm_in": "qkvz", "ssm_out": "out",
             "attn_q": "q", "attn_k": "k", "attn_v": "v", "attn_output": "o"}
    out = {}
    for name, (k, n) in shapes.items():
        _, i, kind, _ = name.split(".")
        if kind in mixer:
            out[f"layers.{i}.mixer.{mixer[kind]}"] = (n, k)
        elif kind in ("ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"):
            out[f"layers.{i}.mlp.{dict(ffn_gate_shexp='sg', ffn_up_shexp='su', ffn_down_shexp='sd')[kind]}"] = (n, k)
        elif kind in ("ple_key", "ple_value"):
            out[f"layers.{i}.ple.{kind[4:]}_proj"] = (n, k)
    return out


def _run(tmp: Path, base: Path, *, seed: int = 0, ranks: dict[str, int] | None = None, experts: bool = False,
         only: tuple[str, ...] = ()) -> Path:
    g = torch.Generator().manual_seed(seed)
    sd = {}
    for pre, (n, k) in _targets(base).items():
        if only and not any(o in pre for o in only):
            continue
        r = (ranks or {}).get(pre, R)
        sd[pre + ".A"] = torch.randn(r, k, generator=g)
        sd[pre + ".B"] = torch.randn(n, r, generator=g)
    used = [1, 3]
    if experts:
        for i in (0, 1):
            p = f"layers.{i}.mlp.expert_lora."
            sd[p + "A_gu"] = torch.randn(len(used), R, H, generator=g)
            sd[p + "B_gu"] = torch.randn(len(used), 2 * I_EXP, R, generator=g)
            sd[p + "A_d"] = torch.randn(len(used), R, I_EXP, generator=g)
            sd[p + "B_d"] = torch.randn(len(used), H, R, generator=g)
    run = tmp / f"run{seed}"
    run.mkdir(parents=True)
    (run / "args.json").write_text(json.dumps({"model": str(base), "alpha": ALPHA}))
    if experts:
        (run / "expert_lora.json").write_text(json.dumps({"layers": {"0": {"experts": used}, "1": {"experts": used}}}))
    save_adapter_weights(sd, run / "adapter.safetensors")
    return run


def _peft_deltas(out: Path) -> dict[str, np.ndarray]:
    return _peft_deltas_from(load_file(str(out / "adapter_model.safetensors")), out)


def _peft_deltas_from(t: dict[str, torch.Tensor], out: Path) -> dict[str, np.ndarray]:
    cfg = json.loads((out / "adapter_config.json").read_text())
    s = cfg["lora_alpha"] / cfg["r"]
    return {k[: -len(".lora_A.weight")]: s * (t[k[:-len("A.weight")] + "B.weight"].double() @ t[k].double()).numpy()
            for k in t if k.endswith(".lora_A.weight")}


# --------------------------------------------------------------------------------------------- CPU checks


@pytest.mark.parametrize("arch,layout", CASES, ids=[f"{a}-{l}" for a, l in CASES])
def test_config_and_names(tmp_path, arch, layout):
    """A valid PEFT LoRA config, one rank, ``base_model.model.<prefix>.<i>.<module>.lora_{A,B}.weight`` keys."""
    from peft import LoraConfig

    base = _base(tmp_path / "base.gguf", arch, layout)
    out = export_peft_lora(_run(tmp_path, base), base_model_id="org/base-model")
    cfg = LoraConfig.from_pretrained(str(out))
    r = 2 * R if (arch, layout) == ("qwen3next", "split") else R  # two GGUF LoRAs become one in_proj_qkvz
    assert (cfg.r, cfg.lora_alpha, cfg.base_model_name_or_path) == (r, ALPHA, "org/base-model")
    assert not cfg.use_rslora and not cfg.use_dora
    t = load_file(str(out / "adapter_model.safetensors"))
    prefix = "model.language_model.layers" if arch in ("qwen35moe", "qwen4exp") else "model.layers"
    mods = {k.split(".lora_")[0] for k in t}
    assert all(m.startswith(f"base_model.model.{prefix}.") for m in mods)
    assert {m.rsplit(".", 1)[1] for m in mods} == set(cfg.target_modules)
    gdn = {"split": {"in_proj_qkv", "in_proj_z"}, "fused": {"in_proj_qkv", "in_proj_z"}, "none": set()}
    if arch == "qwen3next" and layout != "none":
        gdn = {layout: {"in_proj_qkvz"}}
    want = {"q_proj", "k_proj", "v_proj", "o_proj"} | gdn[layout] | ({"out_proj"} if layout != "none" else set())
    want |= {"gate_proj", "up_proj", "down_proj"} if arch != "qwen3moe" else set()
    want |= {"key_proj", "value_proj"} if arch == "qwen4exp" else set()
    assert set(cfg.target_modules) == want
    for k, v in t.items():
        assert v.dtype == torch.float32 and v.shape[0 if "lora_A" in k else 1] == r, k


def test_mixed_ranks_pad_and_fold_scale(tmp_path):
    """Targets of different rank share the largest rank; zero padding and a B rescale keep every delta."""
    base = _base(tmp_path / "base.gguf", "qwen35moe", "split")
    ranks = {"layers.1.mixer.q": 2, "layers.0.mixer.out": 8}
    run = _run(tmp_path, base, ranks=ranks)
    out = export_peft_lora(run, hf_prefix="x.layers")
    cfg = json.loads((out / "adapter_config.json").read_text())
    assert cfg["r"] == 8
    sd = load_file(str(run / "adapter.safetensors"))
    got = _peft_deltas(out)
    for pre, mod in (("layers.1.mixer.q", "1.self_attn.q_proj"), ("layers.1.mixer.k", "1.self_attn.k_proj")):
        A, B = sd[pre + ".A"].double(), sd[pre + ".B"].double()
        want = (ALPHA / A.shape[0]) * (B @ A).numpy()
        np.testing.assert_allclose(got[f"base_model.model.x.layers.{mod}"], want, rtol=1e-5, atol=1e-6)


def test_expert_lora_refused_unless_skipped(tmp_path):
    base = _base(tmp_path / "base.gguf", "qwen35moe", "split")
    run = _run(tmp_path, base, experts=True)
    with pytest.raises(ValueError, match="routed-expert"):
        export_peft_lora(run)
    out = export_peft_lora(run, skip_experts=True)
    assert not any("expert" in k and "shared" not in k for k in load_file(str(out / "adapter_model.safetensors")))


def test_refusals(tmp_path):
    base = _base(tmp_path / "base.gguf", "qwen35moe", "split")
    run = _run(tmp_path, base)
    with pytest.raises(ValueError, match="dtype"):
        export_peft_lora(run, dtype="q8_0")
    sd = load_file(str(run / "adapter.safetensors"))
    sd["layers.1.mixer.q.B"][0, 0] = float("nan")
    save_adapter_weights(sd, run / "adapter.safetensors")
    with pytest.raises(ValueError, match="NaN"):
        export_peft_lora(run)
    other = tmp_path / "llama.gguf"
    w = GGUFWriter(str(other), "llama")
    w.add_tensor("blk.0.attn_q.weight", np.zeros((8, H), np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    with pytest.raises(ValueError, match="supports"):
        export_peft_lora(run, gguf_path=other)


def test_qwen3next_split_needs_both_halves(tmp_path):
    """in_proj_qkvz is one HF module fed by both GGUF halves; Ruskin trains both, so a lone half is a broken run."""
    base = _base(tmp_path / "base.gguf", "qwen3next", "split")
    run = _run(tmp_path, base, only=("mixer.qkv",))
    with pytest.raises(ValueError, match="attn_gate"):
        export_peft_lora(run)


@pytest.mark.parametrize("dtype,tol", [("f16", 2e-3), ("bf16", 2e-2)])
def test_half_dtypes(tmp_path, dtype, tol):
    base = _base(tmp_path / "base.gguf", "qwen4exp", "fused")
    run = _run(tmp_path, base)
    ref = _peft_deltas(export_peft_lora(run, out_dir=tmp_path / "f32"))
    got = _peft_deltas(export_peft_lora(run, out_dir=tmp_path / dtype, dtype=dtype))
    t = load_file(str(tmp_path / dtype / "adapter_model.safetensors"))
    assert all(v.dtype == {"f16": torch.float16, "bf16": torch.bfloat16}[dtype] for v in t.values())
    for k in ref:
        assert np.abs(got[k] - ref[k]).max() <= tol * np.abs(ref[k]).max(), k


def test_cli_format_peft(tmp_path):
    base = _base(tmp_path / "base.gguf", "qwen3moe", "none")
    run = _run(tmp_path, base)
    p = subprocess.run([sys.executable, "-m", "ruskin", "export", str(run), "--format", "peft",
                        "--base-model-id", "Qwen/Qwen3-30B-A3B", "--dtype", "bf16"],
                       capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1])
    assert p.returncode == 0, p.stderr[-2000:]
    cfg = json.loads((run / "peft" / "adapter_config.json").read_text())
    assert cfg["base_model_name_or_path"] == "Qwen/Qwen3-30B-A3B"


# --------------------------------------------------------------------------------------------- llama.cpp converter


def _llama_root() -> Path:
    root = os.environ.get("RUSKIN_LLAMA_CPP", "")
    if not root:
        pytest.skip("set RUSKIN_LLAMA_CPP to a llama.cpp checkout (convert_lora_to_gguf.py)")
    p = Path(root).expanduser()
    if not (p / "convert_lora_to_gguf.py").exists():
        pytest.fail(f"{p}: no convert_lora_to_gguf.py")
    return p


def _hf_config(dst: Path, arch: str, *, n_layer: int, hidden: int, n_k: int = 0, n_v: int = 0, d_k: int = 0,
               d_v: int = 0, n_exp: int = E) -> Path:
    """Minimal HF config.json: the converter reads only the architecture and the hparams of its layout transforms."""
    dst.mkdir(parents=True, exist_ok=True)
    cfg = {"architectures": [HF_ARCH[arch]], "num_hidden_layers": n_layer, "hidden_size": hidden,
           "num_attention_heads": N_HEAD, "num_key_value_heads": N_HEAD, "vocab_size": 128, "intermediate_size": 32,
           "num_experts": n_exp, "mtp_num_hidden_layers": 1, "full_attention_interval": 2}
    if n_k:
        cfg |= {"linear_num_key_heads": n_k, "linear_num_value_heads": n_v, "linear_key_head_dim": d_k,
                "linear_value_head_dim": d_v}
    (dst / "config.json").write_text(json.dumps(cfg))
    return dst


def convert(root: Path, peft_dir: Path, cfg_dir: Path, out: Path) -> Path:
    env = {**os.environ, "PYTHONPATH": str(root / "gguf-py")}  # the checkout's gguf-py, as its converters expect
    p = subprocess.run([sys.executable, "convert_lora_to_gguf.py", "--base", str(cfg_dir), "--outfile", str(out),
                        str(peft_dir)], cwd=root, env=env, capture_output=True, text=True)
    assert p.returncode == 0, f"convert_lora_to_gguf failed:\n{p.stderr[-3000:]}"
    return out


def split_qkvz_llamacpp(root: Path, delta: np.ndarray, n_k: int, n_v: int) -> tuple[np.ndarray, np.ndarray]:
    """llama.cpp's own ``Qwen3NextModel._split_qkvz`` (convert_hf_to_gguf) applied to a dense HF delta."""
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d) / "in.npy", Path(d) / "out.npz"
        np.save(src, delta)
        code = (
            "import sys, types, numpy as np, torch\n"
            "from conversion.qwen import Qwen3NextModel\n"
            f"hp = dict(linear_key_head_dim={DK}, linear_value_head_dim={DV}, linear_num_value_heads={n_v}, "
            f"linear_num_key_heads={n_k})\n"
            "d = torch.from_numpy(np.load(sys.argv[1]))\n"
            "qkv, z = Qwen3NextModel._split_qkvz(types.SimpleNamespace(hparams=hp), d)\n"
            "np.savez(sys.argv[2], qkv=qkv.numpy(), z=z.numpy())\n"
        )
        env = {**os.environ, "PYTHONPATH": f"{root}:{root / 'gguf-py'}"}
        p = subprocess.run([sys.executable, "-c", code, str(src), str(dst)], cwd=root, env=env,
                           capture_output=True, text=True)
        assert p.returncode == 0, p.stderr[-3000:]
        out = np.load(dst)
        return out["qkv"], out["z"]


def gguf_deltas(path: Path) -> dict[str, np.ndarray]:
    r = GGUFReader(str(path))
    alpha = float(r.fields["adapter.lora.alpha"].parts[-1][0])
    t = {x.name: np.asarray(x.data, np.float64) for x in r.tensors}
    return {n[: -len(".lora_a")]: (alpha / t[n].shape[0]) * t[n[:-1] + "b"] @ t[n] for n in t if n.endswith(".lora_a")}


def split_layout(d: dict[str, np.ndarray], n_k: int, n_v: int) -> dict[str, np.ndarray]:
    """Cut fused / legacy GDN deltas into the attn_qkv + attn_gate pair convert_lora_to_gguf emits for a LoRA."""
    out = {}
    n_qkv = 2 * n_k * DK + n_v * DV
    for name, x in d.items():
        blk = name.rsplit(".", 2)[0]
        if name.endswith(".attn_qkv_gate.weight"):
            out[f"{blk}.attn_qkv.weight"], out[f"{blk}.attn_gate.weight"] = x[:n_qkv], x[n_qkv:]
        elif name.endswith(".ssm_in.weight"):
            # llama.cpp's Qwen3NextModel._split_qkvz, rows in [q, k, v, z] per K head -> [q.., k.., v..] and [z..]
            per = [DK, DK, n_v // n_k * DV, n_v // n_k * DV]
            q, k, v, z = np.split(x.reshape(n_k, sum(per), -1), np.cumsum(per)[:-1], axis=1)
            flat = lambda t: t.reshape(-1, x.shape[1])  # noqa: E731
            out[f"{blk}.attn_qkv.weight"] = np.concatenate([flat(q), flat(k), flat(v)])
            out[f"{blk}.attn_gate.weight"] = flat(z)
        else:
            out[name] = x
    return out


@pytest.mark.llamacpp
@pytest.mark.parametrize("arch,layout", CASES, ids=[f"{a}-{l}" for a, l in CASES])
@pytest.mark.parametrize("heads", [(NK, NV), (NK, NK)], ids=["v3k", "v1k"])
def test_converter_roundtrip(tmp_path, arch, layout, heads):
    """llama.cpp's converter turns the PEFT export back into exactly the deltas of Ruskin's GGUF export."""
    root = _llama_root()
    n_k, n_v = heads
    base = _base(tmp_path / "base.gguf", arch, layout, n_k=n_k, n_v=n_v)
    run = _run(tmp_path, base, experts=True, ranks={"layers.1.mixer.v": 2})
    want_path = export_gguf_lora(run)
    peft_dir = export_peft_lora(run, skip_experts=True)
    cfg = _hf_config(tmp_path / "cfg", arch, n_layer=2, hidden=H, n_k=n_k, n_v=n_v, d_k=DK, d_v=DV)
    qkvz = {}
    if arch == "qwen3next":
        # convert_lora_to_gguf cannot convert an in_proj_qkvz LoRA (LoraTorchTensor refuses _split_qkvz's row
        # reshape: NotImplementedError for any PEFT adapter). Convert the other modules, and run the converter's
        # own _split_qkvz on the dense in_proj_qkvz delta.
        t = load_file(str(peft_dir / "adapter_model.safetensors"))
        rest = {k: v for k, v in t.items() if ".in_proj_qkvz." not in k}
        save_file(rest, str(peft_dir / "adapter_model.safetensors"))
        qkvz = {k: v for k, v in _peft_deltas_from(t, peft_dir).items() if k.endswith(".in_proj_qkvz")}
        assert len(qkvz) == 1
    got = gguf_deltas(convert(root, peft_dir, cfg, tmp_path / "conv.gguf"))
    for k, d in qkvz.items():
        i = int(k.split(".")[-3])
        qkv, z = split_qkvz_llamacpp(root, d, n_k, n_v)
        got[f"blk.{i}.attn_qkv.weight"], got[f"blk.{i}.attn_gate.weight"] = qkv, z
    want = split_layout({k: v for k, v in gguf_deltas(want_path).items() if "_exps" not in k}, n_k, n_v)
    assert sorted(got) == sorted(want)
    for name in want:
        scale = np.abs(want[name]).max()
        assert scale > 1.0, name
        err = np.abs(got[name] - want[name]).max()
        assert err <= 1e-5 * scale, f"{arch}-{layout} {name}: max |diff| {err:.3g} (delta max {scale:.3g})"


# --------------------------------------------------------------------------------------------- llama.cpp runtime


@pytest.mark.llamacpp
@pytest.mark.parametrize("arch,layout", [("qwen4exp", "split"), ("qwen35moe", "split"), ("qwen3moe", "base")],
                         ids=lambda x: x)
def test_converted_peft_runs_in_llamacpp(tmp_path, arch, layout):
    """End to end: PEFT export -> convert_lora_to_gguf -> llama.cpp moves the logits exactly as Ruskin's merged
    weights do (the oracle and tolerance of test_llamacpp_adapter.py), on llama.cpp's own tiny fixtures.

    Qwen3-Next is absent: convert_lora_to_gguf cannot convert any in_proj_qkvz LoRA (see test_converter_roundtrip),
    so no PEFT adapter for it reaches llama.cpp this way; its layout is checked by the round trip above."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import test_llamacpp_adapter as T

    root, bindir = T.llama_cpp(("test-llama-archs", "libllama.so"))
    work = tmp_path / "work"
    work.mkdir()
    tools = {"exe": T.build_dump_logits(root, bindir, work), "models": work, "work": work}
    subprocess.run([str(bindir / "test-llama-archs"), "-a", f"^{arch}$", "-s", str(T.SEED), "-o", str(work)],
                   check=True, capture_output=True)
    model = T.make_variant(work / f"{arch}-moe.gguf", work / f"{arch}-{layout}.gguf", layout)
    base_logits = T.run_logits(tools, model)
    targets = T.RuskinTargets(model, experts=[1])
    groups = sorted(targets.dense)  # dense targets only: routed experts are not in the PEFT export
    run = targets.write_run(tmp_path / "run", groups)
    peft_dir = export_peft_lora(run)

    r = GGUFReader(str(model))
    f = lambda k: int(r.fields[f"{arch}.{k}"].parts[-1][0]) if f"{arch}.{k}" in r.fields else 0  # noqa: E731
    n_k, n_v = f("ssm.group_count"), f("ssm.time_step_rank")
    cfg = _hf_config(tmp_path / "cfg", arch, n_layer=f("block_count"), hidden=f("embedding_length"), n_k=n_k,
                     n_v=n_v, d_k=f("ssm.state_size"), d_v=(f("ssm.inner_size") // n_v) if n_v else 0,
                     n_exp=f("expert_count"))
    adapter = convert(_llama_root(), peft_dir, cfg, tmp_path / "conv.gguf")
    merged = targets.merged(run / "merged.gguf", groups)
    err, effect, _ = T._compare(tools, base_logits, model, merged, adapter)
    print(f"\n{arch}-{layout}: err={err:.2e} effect={effect:.2e}")
    assert effect > T.POWER, f"{arch}: adapter barely moves the logits ({effect:.2e}); the test has no power"
    assert err < T.tolerance(effect), f"{arch}: converted PEFT adapter differs from the merged model: {err:.2e}"
