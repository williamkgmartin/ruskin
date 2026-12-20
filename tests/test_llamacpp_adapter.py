"""Exported ``adapter.gguf`` files load and apply correctly in upstream llama.cpp.

The oracle is LoRA linearity, so no second implementation of any model is needed:

    llama.cpp(base, adapter)  ==  llama.cpp(base with W += scale * B @ A)          (*)

Both sides run the same llama.cpp graph on the CPU in F32, so (*) holds to float rounding. A tensor that llama.cpp
multiplies without going through its LoRA path (``ggml_mul_mat`` instead of ``build_lora_mm``) leaves the left side
equal to the base model, a wrong layout or orientation applies the delta to the wrong rows, and a wrong scale changes
its size: each fails (*) by orders of magnitude more than rounding.

The right side is built from Ruskin's model, never from the exported file, so the export cannot grade itself:

1. Ruskin's ``Model`` is built on the tiny GGUF and lists the LoRA targets it trains.
2. Each ``LoRALinear`` is tied to its GGUF tensor by the bytes of its frozen weight, and its forward pass is checked
   to equal ``x @ (W + scale * B @ A).T``: that is the delta merged into the base.
3. Routed experts merge ``scale * B @ A`` into the selected experts only, gate rows before up rows (the layout
   ``GGUFModel.expert_slices`` reads).

Every target is tested alone (a wiring bug names its tensor), then all targets together in each export dtype.
Each check also asserts the adapter moves the logits far more than the tolerance, so a passing test has power.

The models are llama.cpp's own tiny random fixtures (``test-llama-archs -o``) for every architecture it can save.
Set ``RUSKIN_LLAMA_CPP`` to a llama.cpp checkout built with ``-DLLAMA_BUILD_TESTS=ON`` (CPU is enough), e.g.:

    cmake -B build-cpu -DGGML_CUDA=OFF -DLLAMA_BUILD_TESTS=ON && cmake --build build-cpu --target test-llama-archs
    RUSKIN_LLAMA_CPP=~/src/llama.cpp pytest tests/test_llamacpp_adapter.py
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.llamacpp

ARCHS = ("qwen4exp", "qwen35moe", "qwen3next", "qwen3moe")
# The GDN input projection ships in three layouts; the fixture holds every optional tensor at once, so each case keeps
# exactly one layout that llama.cpp loads for the arch: "split" attn_qkv + attn_gate, "fused" attn_qkv_gate (the
# released Qwen4-35B GGUF), "legacy" ssm_in (older Qwen3-Next conversions).
CASES = [("qwen4exp", "split"), ("qwen4exp", "fused"), ("qwen35moe", "split"), ("qwen35moe", "fused"),
         ("qwen3next", "split"), ("qwen3next", "legacy"), ("qwen3moe", "base")]
SEED = 1234  # fixes the tiny models' random weights (test-llama-archs draws a new seed otherwise)
RANK, ALPHA = 4, 8.0
LORA_STD = 0.25  # adapter weights ~ N(0, LORA_STD^2): a delta of the order of the base weights, so every target moves
N_TOKENS = 24

# Tolerance on nmse(adapter, merged), where effect = nmse(merged, base) is how far the adapter moves the logits.
# - F32: the two graphs differ only in summation order. That noise grows with how far the delta moves the
#   activations (GDN recurrences amplify it): measured <= 2e-9 * effect and <= 2e-11 absolute; REL_F32 and FLOOR
#   leave >= 5x margin. Any wiring error leaves an error of order effect itself, 1e7x above REL_F32.
# - F16/BF16 adapters also make llama.cpp's CPU matmul round the activations they multiply to that dtype, one
#   rounding per element of the LoRA term: nmse of order u^2 * effect (u = unit roundoff), allowed 64x.
FLOOR = 1e-10
REL_F32 = 1e-8
U2 = {"f32": 0.0, "f16": 2.0**-22, "bf16": 2.0**-16}
# Power: the adapter must move the logits >= 1e3x the tolerance, so a missing, misplaced or misscaled delta (which
# leaves an error of the order of the effect itself) can never pass.
POWER = 1e3 * FLOOR


def tolerance(effect: float, dtype: str = "f32") -> float:
    return FLOOR + (REL_F32 + 64.0 * U2[dtype]) * effect
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "llamacpp"))
from llamacpp_build import build_dump_logits, llama_cpp  # noqa: E402


def _view(t) -> np.ndarray:
    """Writable numpy view of a reader tensor in numpy order (``[out, in]`` or ``[E, out, in]``); the vendored
    reader pads ``t.shape`` to 4 dims."""
    dims = [int(x) for x in t.shape]
    while len(dims) > 2 and dims[-1] == 1:
        dims.pop()
    return t.data.reshape(tuple(reversed(dims)))


def make_variant(src: Path, dst: Path, layout: str) -> Path:
    """Rewrite ``src`` keeping one GDN projection layout per layer (see CASES).

    The KV block is copied byte for byte (llama.cpp writes empty arrays that gguf-py refuses to re-encode); only the
    tensor infos and data are serialized here. All tensors are F32 in the fixtures."""
    import struct

    from ruskin.third_party.gguf import GGUFReader

    r = GGUFReader(str(src))
    tensors = {t.name: t for t in r.tensors}
    out: list[tuple[str, np.ndarray]] = []
    changed = 0
    for t in r.tensors:
        assert t.tensor_type.name == "F32", f"{t.name}: fixture tensor is {t.tensor_type.name}, expected F32"
        name = t.name
        blk = name.rsplit(".", 2)[0]
        has_split = f"{blk}.attn_qkv.weight" in tensors and f"{blk}.attn_gate.weight" in tensors
        if layout == "legacy" and has_split and f"{blk}.ssm_in.weight" in tensors \
                and name.endswith((".attn_qkv.weight", ".attn_gate.weight")):
            changed += 1
            continue
        if layout in ("split", "fused") and has_split and name.endswith(".ssm_in.weight"):
            continue
        if layout == "fused" and has_split and name.endswith(".attn_gate.weight"):
            continue
        if layout == "fused" and has_split and name.endswith(".attn_qkv.weight"):
            fused = np.concatenate([_view(t), _view(tensors[f"{blk}.attn_gate.weight"])])  # qkv rows, then z rows
            out.append((f"{blk}.attn_qkv_gate.weight", fused))
            changed += 1
            continue
        dims = [int(x) for x in t.shape]
        while len(dims) > 1 and dims[-1] == 1:
            dims.pop()
        out.append((name, np.asarray(t.data, dtype=np.float32).reshape(tuple(reversed(dims)))))
    if layout in ("fused", "legacy"):
        assert changed, f"{src.name}: no GDN projection to rewrite as {layout!r}"

    raw = np.memmap(src, dtype=np.uint8, mode="r")
    kv_start = 24  # magic, version, tensor_count (u64), kv_count (u64)
    kv_end = min(t.field.offset for t in r.tensors)
    align = int(r.alignment)
    infos, blobs, off = bytearray(), [], 0
    for name, arr in out:
        nb = name.encode()
        shape = list(reversed(arr.shape))  # ggml order: ne[0] = innermost
        infos += struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(shape))
        infos += b"".join(struct.pack("<Q", d) for d in shape) + struct.pack("<IQ", 0, off)  # type 0 = F32
        data = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
        pad = (-len(data)) % align
        blobs.append(data + b"\0" * pad)
        off += len(data) + pad
    with open(dst, "wb") as f:
        f.write(bytes(raw[:8]))  # magic + version
        f.write(struct.pack("<Q", len(out)))
        f.write(bytes(raw[16:24]))  # kv_count
        f.write(bytes(raw[kv_start:kv_end]))
        f.write(infos)
        f.write(b"\0" * ((-f.tell()) % align))
        for b in blobs:
            f.write(b)
    return dst


def _nmse(ref: np.ndarray, x: np.ndarray) -> float:
    """``mse(ref, x) / mse(ref, 0)``, as llama.cpp's test-llama-archs."""
    ref64, x64 = ref.astype(np.float64), x.astype(np.float64)
    return float(((ref64 - x64) ** 2).sum() / (ref64**2).sum())


@pytest.fixture(scope="module")
def tools(tmp_path_factory):
    root, bindir = llama_cpp(("test-llama-archs", "libllama.so"))
    work = tmp_path_factory.mktemp("llamacpp")
    exe = build_dump_logits(root, bindir, work)
    models = work / "models"
    models.mkdir()
    for arch in ARCHS:
        subprocess.run([str(bindir / "test-llama-archs"), "-a", f"^{arch}$", "-s", str(SEED), "-o", str(models)],
                       check=True, capture_output=True)
        if not (models / f"{arch}-moe.gguf").exists():
            pytest.fail(f"test-llama-archs did not save a {arch} MoE model")
    return {"exe": exe, "models": models, "work": work}


def run_logits(tools, model: Path, adapter: Path | None = None, scale: float = 1.0, *, expect_ok: bool = True):
    out = tools["work"] / f"logits-{os.getpid()}.f32"
    rng = np.random.default_rng(7)
    toks = [str(t) for t in rng.integers(1, 128, N_TOKENS)]
    p = subprocess.run([str(tools["exe"]), str(model), str(out), str(adapter or "-"), str(scale), *toks],
                       capture_output=True, text=True)
    if not expect_ok:
        return p
    assert p.returncode == 0, f"dump_logits failed ({p.returncode}): {p.stderr[-2000:]}"
    logits = np.fromfile(out, dtype=np.float32).reshape(N_TOKENS, -1)
    assert np.isfinite(logits).all()
    return logits


# --------------------------------------------------------------------------------------------- Ruskin side


class RuskinTargets:
    """Ruskin's LoRA targets on one tiny GGUF, with random adapter weights and the merged-weight oracle."""

    def __init__(self, gguf_path: Path, experts: list[int]):
        from ruskin.arch.layers import LoRALinear
        from ruskin.arch.model import Model, save_lora_state
        from ruskin.gguf_file import GGUFModel

        self.path = gguf_path
        self.g = GGUFModel(str(gguf_path))
        self.model = Model(self.g, rank=RANK, dtype=torch.float32, head=False, device="cpu")
        for L in self.model.layers:
            L.mlp.add_expert_lora(experts, RANK, ALPHA)
        self.experts = experts
        gen = torch.Generator().manual_seed(SEED)
        with torch.no_grad():
            for _, p in sorted(self.model.named_parameters()):
                p.copy_(torch.randn(p.shape, generator=gen) * LORA_STD)

        by_bytes = {}
        from ruskin.third_party.gguf import GGUFReader

        self.reader = GGUFReader(str(gguf_path))
        for t in self.reader.tensors:
            by_bytes.setdefault(bytes(np.asarray(t.data).tobytes()), []).append(t.name)

        self.dense: dict[str, tuple[str, LoRALinear]] = {}  # sd prefix -> (gguf tensor, module)
        for name, mod in self.model.named_modules():
            if isinstance(mod, LoRALinear) and mod.rank:
                mod.scale = ALPHA / RANK  # Model builds LoRALinear with its default alpha; the run uses ALPHA
                hits = by_bytes.get(bytes(mod.qw.raw.numpy().tobytes()), [])
                assert len(hits) == 1, f"{name}: frozen weight matches GGUF tensors {hits}"
                _, idx, rest = name.split(".", 2)
                prefix = f"layers.{self.model.layers[int(idx)].layer}.{rest}"
                self.dense[prefix] = (hits[0], mod)
        self.expert_layers = [L.layer for L in self.model.layers if L.mlp.expert_lora is not None]
        self.sd = save_lora_state(self.model)

    def check_ruskin_semantics(self):
        """Each LoRALinear computes ``x @ (W + scale * B @ A).T``: the delta the merge adds."""
        gen = torch.Generator().manual_seed(1)
        for prefix, (tname, mod) in self.dense.items():
            W = self.g.dequant(tname, torch.float32, "cpu").reshape(mod.qw.n, mod.qw.k)
            x = torch.randn(5, mod.qw.k, generator=gen)
            with torch.no_grad():
                got = mod(x)
                want = x @ (W + mod.scale * mod.B @ mod.A).t()
            torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5, msg=lambda m: f"{prefix}: {m}")

    def groups(self) -> list[str]:
        """One adapter group per base tensor family: each dense module, and each layer's routed experts."""
        return sorted(self.dense) + [f"layers.{l}.mlp.expert_lora." for l in self.expert_layers]

    def subset(self, groups: list[str]) -> dict[str, torch.Tensor]:
        return {k: v for k, v in self.sd.items() if any(k.startswith(g + ("" if g.endswith(".") else ".")) for g in groups)}

    def write_run(self, run: Path, groups: list[str]) -> Path:
        from ruskin.export import save_adapter_weights

        run.mkdir(parents=True, exist_ok=True)
        (run / "args.json").write_text(json.dumps({"model": str(self.path), "alpha": ALPHA}))
        sd = self.subset(groups)
        layers = sorted({int(k.split(".")[1]) for k in sd if ".expert_lora." in k})
        if layers:
            (run / "expert_lora.json").write_text(json.dumps(
                {"rule": "test", "rank": RANK, "layers": {str(l): {"experts": self.experts} for l in layers}}))
        save_adapter_weights(sd, run / "adapter.safetensors")
        return run

    def merged(self, out: Path, groups: list[str], round_to=None) -> Path:
        """Copy of the base GGUF with ``scale * B @ A`` added to every targeted weight, in place (all F32)."""
        from ruskin.third_party.gguf import GGUFReader

        shutil.copyfile(self.path, out)
        r = GGUFReader(str(out), "r+")
        tensors = {t.name: t for t in r.tensors}
        rnd = (lambda t: t) if round_to is None else (lambda t: t.to(round_to).float())
        s = ALPHA / RANK
        for grp in groups:
            if grp in self.dense:
                tname, mod = self.dense[grp]
                t = tensors[tname]
                assert t.tensor_type.name == "F32", tname
                _view(t)[...] += (s * rnd(mod.B.detach().cpu()) @ rnd(mod.A.detach().cpu())).numpy()
                continue
            layer = int(grp.split(".")[1])
            el = self.model.layers[[L.layer for L in self.model.layers].index(layer)].mlp.expert_lora
            for e in self.experts:
                i = el.slot[e]
                d_gu = (s * rnd(el.B_gu[i].detach().cpu()) @ rnd(el.A_gu[i].detach().cpu())).numpy()
                d_d = (s * rnd(el.B_d[i].detach().cpu()) @ rnd(el.A_d[i].detach().cpu())).numpy()
                I = d_gu.shape[0] // 2
                if f"blk.{layer}.ffn_gate_up_exps.weight" in tensors:
                    _view(tensors[f"blk.{layer}.ffn_gate_up_exps.weight"])[e] += d_gu
                else:
                    _view(tensors[f"blk.{layer}.ffn_gate_exps.weight"])[e] += d_gu[:I]
                    _view(tensors[f"blk.{layer}.ffn_up_exps.weight"])[e] += d_gu[I:]
                _view(tensors[f"blk.{layer}.ffn_down_exps.weight"])[e] += d_d
        r.data.flush()
        del r
        return out


def _compare(tools, base_logits, base_model: Path, merged_path: Path, adapter: Path) -> tuple[float, float, float]:
    merged = run_logits(tools, merged_path)
    adapted = run_logits(tools, base_model, adapter)
    return _nmse(merged, adapted), _nmse(merged, base_logits), _nmse(adapted, base_logits)


@pytest.fixture(scope="module", params=CASES, ids=[f"{a}-{l}" for a, l in CASES])
def arch_case(request, tools):
    arch, layout = request.param
    fixture = tools["models"] / f"{arch}-moe.gguf"
    model = make_variant(fixture, tools["models"] / f"{arch}-{layout}.gguf", layout)
    base = run_logits(tools, model)
    again = run_logits(tools, model)
    assert np.array_equal(base, again), "llama.cpp CPU logits are not deterministic; the tolerance below assumes so"
    if layout in ("base", "split", "fused"):
        # the rewrite only drops a tensor llama.cpp ignores or fuses two it multiplies by the same input
        orig = run_logits(tools, fixture)
        assert _nmse(orig, base) < FLOOR, f"{arch}-{layout}: rewritten model differs from the fixture"
    targets = RuskinTargets(model, experts=[1])  # E=2: expert 0 must stay untouched by the dense scatter
    return f"{arch}-{layout}", model, targets, base


def test_ruskin_lora_semantics_match_merged_weights(arch_case):
    _, _, targets, _ = arch_case
    targets.check_ruskin_semantics()


def test_each_target_applies_in_llamacpp(arch_case, tools, tmp_path):
    """Every tensor Ruskin trains, exported alone, moves llama.cpp's logits exactly as the merged weight does."""
    from ruskin.export import export_gguf_lora

    arch, model, targets, base = arch_case
    rows, bad = [], []
    for grp in targets.groups():
        run = targets.write_run(tmp_path / grp.strip(".").replace(".", "_"), [grp])
        adapter = export_gguf_lora(run)
        merged = targets.merged(run / "merged.gguf", [grp])
        err, effect, moved = _compare(tools, base, model, merged, adapter)
        rows.append(f"{grp:40s} err={err:.2e} effect={effect:.2e} adapter_moved={moved:.2e}")
        if not (err < tolerance(effect) and effect > POWER):
            bad.append(rows[-1])
    print(f"\n{arch}:\n  " + "\n  ".join(rows))
    assert not bad, f"{arch}: adapter does not match the merged weights for:\n  " + "\n  ".join(bad)


@pytest.mark.parametrize("dtype", ["f32", "f16", "bf16"])
def test_full_adapter_applies_in_llamacpp(arch_case, tools, tmp_path, dtype):
    """All targets at once, in each export dtype (the oracle merges the same dtype-rounded A and B)."""
    from ruskin.export import export_gguf_lora

    arch, model, targets, base = arch_case
    groups = targets.groups()
    run = targets.write_run(tmp_path / "run", groups)
    adapter = export_gguf_lora(run, dtype=dtype)
    rnd = {"f32": None, "f16": torch.float16, "bf16": torch.bfloat16}[dtype]
    merged = targets.merged(run / "merged.gguf", groups, round_to=rnd)
    err, effect, _ = _compare(tools, base, model, merged, adapter)
    print(f"\n{arch} {dtype}: err={err:.2e} effect={effect:.2e} size={adapter.stat().st_size}")
    assert effect > POWER, f"{arch}: adapter barely moves the logits ({effect:.2e}); the test has no power"
    tol = tolerance(effect, dtype)
    assert err < tol, f"{arch} {dtype}: llama.cpp with the adapter differs from the merged model: nmse {err:.2e} >= {tol:.2e}"


def test_adapter_scale_is_linear_in_llamacpp(arch_case, tools, tmp_path):
    """``--lora-scaled 0`` is the base model, and alpha is applied once (scale 1 == merged, checked above)."""
    from ruskin.export import export_gguf_lora

    _, model, targets, base = arch_case
    adapter = export_gguf_lora(targets.write_run(tmp_path / "run", targets.groups()))
    assert _nmse(base, run_logits(tools, model, adapter, scale=0.0)) < FLOOR


def test_sparse_adapter_is_refused_by_llamacpp(arch_case, tools, tmp_path):
    """``adapter_sparse.gguf`` is RuskInfer-only: llama.cpp must refuse it loudly, never run it half-applied."""
    from gguf import GGUFReader

    from ruskin.export import LORA_MAP_VERSION, LORA_MAP_VERSION_KEY, export_gguf_lora

    _, model, targets, _ = arch_case
    run = targets.write_run(tmp_path / "run", targets.groups())
    sparse = export_gguf_lora(run, sparse_experts=True)
    r = GGUFReader(str(sparse))
    assert int(r.fields[LORA_MAP_VERSION_KEY].parts[-1][0]) == LORA_MAP_VERSION
    p = run_logits(tools, model, sparse, expect_ok=False)
    assert p.returncode == 5, f"llama.cpp accepted adapter_sparse.gguf (rc={p.returncode}): {p.stderr[-500:]}"
    assert "lora_map" in p.stderr, p.stderr[-1000:]
