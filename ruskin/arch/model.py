"""Model stack, chunked LM-head loss (including optional softcapping), and layer-major training step.

Supports both linear-depth MoEs (Qwen4-35B, Qwen3.5/3.6, Qwen3-Next, Qwen3-MoE) and looped attention-residual
MoEs (Inkling 2 Mini ``inkling2_loop``) with exact layer-major gradient accumulation across loop passes.
"""
from __future__ import annotations

import time
from collections import defaultdict, deque

import numpy as np
import torch
import torch.nn as nn

from .. import ggml, guards
from .._env import env_bool, env_int
from ..gguf_file import GGUFModel
from ..kernels import f16 as f16_mod
from ..kernels.qgemm import tf32_enabled
from ..kernels.act_quant import FORMATS as ACT_FORMATS, pack_act, unpack_act
from ..kernels.f16 import check_fp16_range, mm_scaled, rowscale16, unscale
from ..runtime.dense_offload import DenseOffload
from ..runtime import pinned as pinned_mod
from ..runtime.pinned import PinnedArena, copy_to_pinned
from . import layers as ruskin_layers
from .inkling2 import Inkling2Layer, depth_attention, depth_normalized
from .layers import DecoderLayer, ExpertProvider, QWeight, rms_norm
from .qwen4 import HC_TAPE, GatedResidual, PLETable, Qwen4Layer

ACTIVE_PREFETCH = env_bool("ACTIVE_PREFETCH", True)
ACTIVE_WINDOW = env_int("ACTIVE_WINDOW", 4)
# How many of the last layers keep their experts' gate/up projections in host RAM for the backward (-1: the trainer sets it from
# free RAM: 4 * top_k * expert_dim bytes per token and layer).
GU_KEEP_LAYERS = [env_int("GU_KEEP_LAYERS", -1)]
LIVE_ROWS = env_bool("LIVE_ROWS", True)  # the last FFN runs only on the positions the loss reads
JOIN_ROWS = env_bool("JOIN_ROWS", True)  # micro-batches write into one step-wide tensor instead of being copied together
# When activations are stored as int4/fp8 or mids are recomputed, this many of the last layers still keep the forward's own
# mix results, as fp8, instead of recomputing them from the stored input (-1: the trainer sets it from free RAM).
TAPE_LAYERS = [env_int("TAPE_LAYERS", -1)]
ACT_PREFETCH_EARLY = env_bool("ACT_PREFETCH_EARLY", True)


class Model(nn.Module):
    def __init__(self, g: GGUFModel, layers=None, rank: int = 16, dtype=torch.bfloat16, head: bool = True,
                 dense_offload: bool = False, device="cuda", ple_cache_mb: int | None = None,
                 ple_ram_resident: bool = False):
        super().__init__()
        c = g.config
        self.c, self.dtype, self._device = c, dtype, torch.device(device)
        layers = list(range(c.n_layers)) if layers is None else list(layers)
        self.dense = DenseOffload(device) if dense_offload else None
        if dense_offload:
            ruskin_layers.DEQ_CACHE[0] = 0
            ruskin_layers._DEQ.clear()
        self.act_arena = PinnedArena() if torch.cuda.is_available() and self._device.type == "cuda" else None
        self._act_stream: torch.cuda.Stream | None = None
        self.active_history: dict[int, deque] = {}
        self.allowed_experts: dict[int, list[int]] = {}
        self._ple_table = (
            PLETable(g, cache_mb=ple_cache_mb, ram_resident=ple_ram_resident)
            if c.arch == "qwen4exp" and any(int(l) in c.ple_layers for l in layers)
            else None
        )
        built = []
        for i, l in enumerate(layers):
            if c.arch == "qwen4exp":
                built.append(Qwen4Layer(g, l, rank, dtype, ple_table=self._ple_table, device=device))
            elif c.arch == "inkling2_loop":
                built.append(Inkling2Layer(g, l, rank, dtype, device=device))
            else:
                built.append(DecoderLayer(g, l, rank, dtype, device=device))
            if self.dense is not None:
                self.dense.offload(i, built[-1])
                torch.cuda.empty_cache()
        self.layers = nn.ModuleList(built)
        self._layer_by_id = {L.layer: i for i, L in enumerate(self.layers)}

        emb = g.ref("token_embd")
        self.embed_q, self.embed_k = emb.qtype, emb.k
        # A private copy: as a file mapping it can be evicted, and then every token of a step is a synchronous page fault.
        self.embed_rows = np.array(g.raw_bytes(emb).reshape(c.vocab, -1), copy=True)

        if c.arch == "qwen4exp":
            self.embed_norm = None
            self.final_norm = None
            self.final_query = None
            self.message_queries = None
            self.final_hc = GatedResidual(g, "output_hc", use_combine=False, device=device)
        elif c.arch == "inkling2_loop":
            self.final_hc = None
            self.register_buffer("embed_norm", g.dequant("token_embd_norm", torch.float32, device).reshape(-1), persistent=False)
            self.register_buffer("final_norm", g.dequant("output_norm", torch.float32, device).reshape(-1), persistent=False)
            self.register_buffer("final_query", g.dequant("output_res_query", torch.float32, device).view(1, c.hidden), persistent=False)
            if c.loop_end > c.loop_start and all(g.has(f"blk.{l}.loop_msg_query") for l in range(c.loop_start, c.loop_end)):
                mq = torch.stack([g.dequant(f"blk.{l}.loop_msg_query", torch.float32, device) for l in range(c.loop_start, c.loop_end)]).contiguous()
                self.register_buffer("message_queries", mq, persistent=False)
            else:
                self.message_queries = None
        else:
            self.embed_norm = None
            self.final_hc = None
            self.final_query = None
            self.message_queries = None
            self.register_buffer("final_norm", g.dequant("output_norm", torch.float32, device).reshape(-1), persistent=False)

        self.head = QWeight.load(g, "output", device=device) if head else None

    def close(self) -> None:
        self._act_stream = None
        if self._ple_table is not None:
            self._ple_table.close()

    def final_hidden(self, h: torch.Tensor, blocks: list[torch.Tensor] | None = None) -> torch.Tensor:
        if self.final_hc is not None:
            return self.final_hc.mix(h)[0]
        if self.final_query is not None:
            srcs = (list(blocks) if blocks is not None else []) + [depth_normalized(h)]
            out = depth_attention(srcs, self.final_query)[..., 0, :]
            return rms_norm(out, self.final_norm, self.c.eps).to(h.dtype)
        return rms_norm(h, self.final_norm, self.c.eps)

    def set_experts(self, provider: ExpertProvider):
        for L in self.layers:
            L.mlp.experts = provider

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        raw = torch.from_numpy(self.embed_rows[ids.reshape(-1).cpu().numpy()])
        if self._device.type == "cuda":
            raw = raw.to(self._device, non_blocking=True)
        y = ggml.dequantize(raw, self.embed_q, self.embed_k, self.dtype).view(*ids.shape, -1)
        if self.embed_norm is not None:
            y = rms_norm(y, self.embed_norm, self.c.eps).to(self.dtype)
        if self.c.hc_count > 1:
            y = y.repeat(1, 1, self.c.hc_count)
        return y

    def lora_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def seed_active_experts(self, counts: dict[int, torch.Tensor]) -> None:
        for l, cnt in counts.items():
            if int(cnt.sum()) == 0:
                continue
            used = {int(e) for e in torch.nonzero(cnt > 0, as_tuple=False).reshape(-1).tolist()}
            dq = self.active_history.setdefault(int(l), deque(maxlen=ACTIVE_WINDOW))
            dq.append(used)

    def set_fwd_topm(self, topm: int, scores: dict[int, torch.Tensor]) -> None:
        if topm <= 0 or topm >= self.c.n_experts:
            for layer in self.layers:
                layer.mlp.expert_mask = None
            self.allowed_experts.clear()
            return
        for layer in self.layers:
            s = scores[layer.layer].float().cpu()
            lora_exps = set(layer.mlp.expert_lora.experts) if layer.mlp.expert_lora is not None else set()
            order = torch.argsort(s, descending=True).tolist()
            if lora_exps:
                chosen = list(lora_exps) + [e for e in order if e not in lora_exps]
                allowed = sorted(chosen[:max(topm, len(lora_exps))])
            else:
                allowed = sorted(order[:topm])
            dev = torch.device("cuda") if self.dense is not None else layer.mlp.router.device
            mask = torch.zeros(self.c.n_experts, dtype=torch.bool, device=dev)
            mask[allowed] = True
            layer.mlp.expert_mask = mask
            self.allowed_experts[layer.layer] = allowed

    def prefetch_experts(self, layer_id: int, eval_exact: bool = False):
        if not eval_exact and layer_id in self.allowed_experts:
            return self.allowed_experts[layer_id]
        if not ACTIVE_PREFETCH:
            return range(self.c.n_experts)
        dq = self.active_history.get(layer_id)
        if not dq:
            return range(self.c.n_experts)
        return sorted(set().union(*dq))


def save_lora_state(model: Model) -> dict[str, torch.Tensor]:
    out = {}
    for name, p in model.named_parameters():
        if name.startswith("layers."):
            _, idx_s, rest = name.split(".", 2)
            orig_l = model.layers[int(idx_s)].layer
            name = f"layers.{orig_l}.{rest}"
        out[name] = p.detach().cpu()
    return out


def load_lora_state(model: Model, sd: dict[str, torch.Tensor]) -> None:
    canon_to_param = {}
    for name, p in model.named_parameters():
        cname = name
        if name.startswith("layers."):
            _, idx_s, rest = name.split(".", 2)
            cname = f"layers.{model.layers[int(idx_s)].layer}.{rest}"
        canon_to_param[cname] = p
    extra = set(sd) - set(canon_to_param)
    assert not extra, f"unexpected keys in LoRA checkpoint: {sorted(extra)[:5]}"
    missing = set(canon_to_param) - set(sd)
    if missing:
        missing_layers = {int(k.split(".")[1]) for k in missing if k.startswith("layers.")}
        present_layers = {int(k.split(".")[1]) for k in sd if k.startswith("layers.")}
        assert not (missing_layers & present_layers), f"partial layer mismatch in LoRA checkpoint: {sorted(missing)[:5]}"
    with torch.no_grad():
        for cname, t in sd.items():
            canon_to_param[cname].copy_(t)


# --------------------------------------------------------------------------------------------- loss

HEAD_BF16 = env_bool("HEAD_BF16", True)


def _head_mm(a, W, lp: bool):
    if lp:
        return torch.mm(a.to(W.dtype), W.t(), out_dtype=torch.float32)
    return a @ W.t()


@torch.compile(dynamic=True)
def _lse_step(z, m, s, tgt, targets, v0: int):
    C = z.shape[1]
    cm = torch.maximum(m, z.max(-1).values)
    s = s * torch.exp(m - cm) + torch.exp(z - cm[:, None]).sum(-1)
    t = targets - v0
    inside = (t >= 0) & (t < C)
    tgt = torch.where(inside, z.gather(1, t.clamp(0, C - 1)[:, None])[:, 0], tgt)
    return cm, s, tgt


@torch.compile(dynamic=True)
def _ce_grad(z, lse, targets, weights, v0: int, out_dtype: torch.dtype):
    p = torch.exp(z - lse[:, None])
    hit = torch.arange(z.shape[1], device=z.device)[None, :] == (targets - v0)[:, None]
    return ((p - hit.to(p.dtype)) * weights[:, None]).to(out_dtype)


def _check_head_chunk(head: QWeight, v0: int, chunk: int, W):
    done = head.__dict__.setdefault("_f16_chunks", set())
    if (v0, chunk) not in done:
        check_fp16_range(W, f"LM head rows {v0}..{v0 + W.shape[0]}")
        done.add((v0, chunk))


class HeadLossFn(torch.autograd.Function):
    """Vocab-chunked cross-entropy with optional logit softcapping and unpadded vocab slicing."""

    @staticmethod
    def forward(ctx, h, targets, weights, head: QWeight, chunk: int, tok_out: torch.Tensor | None = None,
                softcap: float = 0.0, unpadded_vocab: int = 0):
        hf = h.float()
        N = hf.shape[0]
        m = torch.full((N,), -float("inf"), device=h.device)
        s = torch.zeros(N, device=h.device)
        tgt = torch.zeros(N, device=h.device)
        rb = ggml.row_bytes(head.qtype, head.k)
        raw = head.raw.view(-1, rb)
        V = unpadded_vocab if (0 < unpadded_vocab < raw.shape[0]) else raw.shape[0]
        f16 = f16_mod.ENABLED and h.is_cuda and h.dtype != torch.float32
        if f16:
            h16, inv = rowscale16(hf)
        lp = HEAD_BF16 and h.dtype in (torch.bfloat16, torch.float16)
        wdt = torch.float16 if f16 else h.dtype if lp else torch.float32
        for v0 in range(0, V, chunk):
            v1 = min(V, v0 + chunk)
            W = ggml.dequantize(raw[v0:v1], head.qtype, head.k, wdt)
            if wdt == torch.float16 and f16:
                _check_head_chunk(head, v0, chunk, W)
            z = unscale(h16 @ W.t(), inv, torch.float32) if f16 else _head_mm(hf, W, lp)
            if softcap > 0.0:
                z = torch.tanh(z / softcap) * softcap
            m, s, tgt = _lse_step(z, m, s, tgt, targets, v0)
        lse = m + torch.log(s)
        if tok_out is not None:
            tok_out.copy_(lse - tgt)
        ctx.save_for_backward(h, targets, weights, lse)
        ctx.head, ctx.chunk, ctx.softcap, ctx.V = head, chunk, softcap, V
        return ((lse - tgt) * weights).sum()

    @staticmethod
    def backward(ctx, go):
        prev = _tf32_enter(ctx.saved_tensors[0].dtype != torch.float32)
        try:
            return HeadLossFn._backward(ctx, go)
        finally:
            torch.backends.cuda.matmul.fp32_precision = prev

    @staticmethod
    def _backward(ctx, go):
        h, targets, weights, lse = ctx.saved_tensors
        head, chunk, softcap, V = ctx.head, ctx.chunk, ctx.softcap, ctx.V
        hf = h.float()
        dh = torch.zeros_like(hf)
        rb = ggml.row_bytes(head.qtype, head.k)
        raw = head.raw.view(-1, rb)
        f16 = f16_mod.ENABLED and h.is_cuda and h.dtype != torch.float32
        if f16:
            h16, inv = rowscale16(hf)
        lp = HEAD_BF16 and h.dtype in (torch.bfloat16, torch.float16)
        wdt = torch.float16 if f16 else h.dtype if lp else torch.float32
        for v0 in range(0, V, chunk):
            v1 = min(V, v0 + chunk)
            W = ggml.dequantize(raw[v0:v1], head.qtype, head.k, wdt)
            z_raw = unscale(h16 @ W.t(), inv, torch.float32) if f16 else _head_mm(hf, W, lp)
            if softcap > 0.0:
                zs = z_raw / softcap
                z = torch.tanh(zs) * softcap
                # 1 - tanh^2 as 1 / cosh^2: no cancellation for saturated logits
                g32 = _ce_grad(z, lse, targets, weights, v0, torch.float32) * torch.cosh(zs).reciprocal().square()
                if f16:
                    dh += mm_scaled(g32, W, False, torch.float32)
                elif lp:
                    dh += torch.mm(g32.to(wdt), W, out_dtype=torch.float32)
                else:
                    dh += g32 @ W
            elif f16:
                g = _ce_grad(z_raw, lse, targets, weights, v0, torch.float32)
                dh += mm_scaled(g, W, False, torch.float32)
            else:
                g = _ce_grad(z_raw, lse, targets, weights, v0, wdt)
                dh += torch.mm(g, W, out_dtype=torch.float32) if lp else g @ W
        return (dh * go).to(h.dtype), None, None, None, None, None, None, None


def _tf32_enter(want: bool) -> str:
    """Enable TF32 if ``want`` (never disables it); returns the previous setting for restoring."""
    prev = torch.backends.cuda.matmul.fp32_precision
    if want and not tf32_enabled():
        torch.backends.cuda.matmul.fp32_precision = "tf32"
    return prev


def head_loss(model: Model, h, targets, weights, chunk=16384, blocks=None):
    prev = _tf32_enter(h.dtype != torch.float32)
    try:
        return HeadLossFn.apply(
            model.final_hidden(h, blocks=blocks), targets, weights, model.head, chunk, None,
            model.c.final_logit_softcap, model.c.unpadded_vocab,
        )
    finally:
        torch.backends.cuda.matmul.fp32_precision = prev


@torch.no_grad()
def row_losses(model: Model, h, ids, weights, chunk=16384, blocks=None) -> torch.Tensor:
    tgt, w = ids[:, 1:].to(h.device), weights[:, 1:].to(h.device)
    mask = w > 0
    tok = torch.zeros(int(mask.sum()), device=h.device)
    b_masked = [b[:, :-1][mask] for b in blocks] if blocks is not None else None
    HeadLossFn.apply(
        model.final_hidden(h[:, :-1][mask], blocks=b_masked), tgt[mask], w[mask], model.head, chunk, tok,
        model.c.final_logit_softcap, model.c.unpadded_vocab,
    )
    per = torch.zeros(mask.shape, device=h.device)
    per[mask] = tok
    return per.sum(1) / mask.sum(1).clamp_min(1)


def loss_rows(weights: torch.Tensor) -> torch.Tensor:
    """[B, T] mask of the positions whose hidden state ``lm_loss`` reads."""
    m = torch.zeros(weights.shape, dtype=torch.bool)
    m[:, :-1] = weights[:, 1:] > 0
    return m


def lm_loss(model: Model, h, ids, weights, grad: bool = True, blocks=None):
    """Next-token loss. For Inkling 2 Mini (``blocks is not None``), returns ``(loss, (dh, [d_blk...]))``."""
    h = h.detach().requires_grad_(grad)
    b_vars = [b.detach().requires_grad_(grad) for b in blocks] if blocks is not None else None
    tgt, w = ids[:, 1:].to(h.device), weights[:, 1:].to(h.device)
    mask = w > 0
    with torch.set_grad_enabled(grad):
        b_masked = [b[:, :-1][mask] for b in b_vars] if b_vars is not None else None
        loss = head_loss(model, h[:, :-1][mask], tgt[mask], w[mask], blocks=b_masked)
        if grad:
            loss.backward()
    if blocks is not None:
        return loss.detach(), ((h.grad, [b.grad for b in b_vars]) if grad else None)
    return loss.detach(), (h.grad if grad else None)


# --------------------------------------------------------------------------------------------- training step

class Timer:
    def __init__(self):
        self.t = defaultdict(float)

    def __call__(self, key):
        timer = self

        class _C:
            def __enter__(self):
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                self.t0 = time.perf_counter()

            def __exit__(self, *a):
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                timer.t[key] += time.perf_counter() - self.t0

        return _C()


def _copy_pinned(t: torch.Tensor, arena: PinnedArena | None) -> torch.Tensor:
    return copy_to_pinned(t, arena)


def _to_host(x, act_device, arena: PinnedArena | None = None, act_quant: str = "bf16"):
    packed = pack_act(x, act_quant)
    if act_device == "cuda" or not x.is_cuda:
        return packed
    if isinstance(packed, tuple):
        return (_copy_pinned(packed[0], arena), _copy_pinned(packed[1], arena))
    return _copy_pinned(packed, arena)


def _dev(x, device):
    return x.to(device, non_blocking=device.type == "cuda")


def _mask_idx(mk: torch.Tensor) -> torch.Tensor:
    """Flat row indices of a [B, T] token mask, computed once per mask (one host sync) and cached on the tensor.
    Boolean-mask indexing (x[mk], dst[mk] = v) runs nonzero -- a hidden host sync -- on every call; the masks are
    fixed for a whole step and reused by every layer and phase, so integer gathers/scatters avoid ~all of them."""
    idx = getattr(mk, "_ruskin_flat_idx", None)
    if idx is None:
        idx = torch.nonzero(mk.reshape(-1), as_tuple=False)[:, 0]
        mk._ruskin_flat_idx = idx
    return idx


def _full(mk: torch.Tensor) -> bool:
    return _mask_idx(mk).numel() == mk.numel()


def _mtake(x: torch.Tensor, mk: torch.Tensor) -> torch.Tensor:
    """== x[mk] for x [B, T, ...] and a [B, T] bool mask, without a host sync."""
    return x.reshape(-1, *x.shape[2:]).index_select(0, _mask_idx(mk))


def _row_slots(M: int, like: torch.Tensor, masks) -> list:
    """Adjacent uninitialized memory, shaped like ``[*mask, width of like]``, for M padding-free micro-batches: results
    written there need no copy in ``_mtake_cat``. ``[None] * M`` where that does not apply."""
    if not JOIN_ROWS or M < 2 or not like.is_cuda or not all(_full(mk) for mk in masks):
        return [None] * M
    ns = [mk.numel() for mk in masks]
    return [b.view(*mk.shape, -1) for b, mk in zip(like.new_empty(sum(ns), like.shape[-1]).split(ns), masks)]


def _joined(xs) -> torch.Tensor | None:
    """The rows of ``xs`` as one tensor without a copy, if they lie next to each other in one storage."""
    end, x0 = None, xs[0]
    for x in xs:
        if not x.is_contiguous() or x.dtype != x0.dtype or x.shape[2:] != x0.shape[2:] or (
                end is not None and (x.data_ptr() != end or x.untyped_storage().data_ptr() != x0.untyped_storage().data_ptr())):
            return None
        end = x.data_ptr() + x.numel() * x.element_size()
    n, w = sum(x.shape[0] * x.shape[1] for x in xs), x0.shape[2:].numel()
    return x0.detach().as_strided((n * w,), (1,)).view(n, *x0.shape[2:])


def _mtake_cat(xs, masks) -> torch.Tensor:
    """== torch.cat([_mtake(x, mk) ...]) for tensors that need no gradient, written once instead of twice; may alias xs."""
    if all(_full(mk) for mk in masks):
        if len(xs) == 1:
            return xs[0].reshape(-1, *xs[0].shape[2:])
        if (y := _joined(xs)) is not None:
            return y
    idx = [_mask_idx(mk) for mk in masks]
    out = xs[0].new_empty(sum(i.numel() for i in idx), *xs[0].shape[2:])
    o = 0
    for x, i in zip(xs, idx):
        torch.index_select(x.reshape(-1, *x.shape[2:]), 0, i, out=out[o:o + i.numel()])
        o += i.numel()
    return out


def _mmerge(old: torch.Tensor, mk: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    """== a clone of ``old`` [B, T, ...] with ``[mk] = src``; only the rows outside the mask are read from ``old``.
    Without any such rows it is ``src`` itself."""
    if _full(mk):
        return src.view(old.shape)
    out = torch.empty_like(old, memory_format=torch.contiguous_format)
    _mput(out, mk, src)
    pad = getattr(mk, "_ruskin_pad_idx", None)
    if pad is None:
        pad = mk._ruskin_pad_idx = torch.nonzero(~mk.reshape(-1), as_tuple=False)[:, 0]
    if pad.numel():
        out.view(-1, *old.shape[2:]).index_copy_(0, pad, old.reshape(-1, *old.shape[2:]).index_select(0, pad))
    return out


def _mput(dst: torch.Tensor, mk: torch.Tensor, src: torch.Tensor) -> None:
    """== dst[mk] = src (in place) for dst [B, T, ...], without a host sync. dst must be contiguous."""
    dst.view(-1, *dst.shape[2:]).index_copy_(0, _mask_idx(mk), src)


def _masks(inputs, pad_id, lengths=None, device="cuda"):
    dev = torch.device(device)
    if lengths is not None:
        return [torch.arange(x[0].shape[1] if isinstance(x, tuple) else x.shape[1], device=dev)[None, :] < ln.to(dev)[:, None]
                for x, ln in zip(inputs, lengths)]
    out = []
    for x in inputs:
        if isinstance(x, tuple):
            out.append(torch.ones(x[0].shape[:2], dtype=torch.bool, device=dev))
        elif x.dtype in (torch.int64, torch.int32) and pad_id is not None:
            out.append((x != pad_id).to(dev))
        else:
            out.append(torch.ones(x.shape[:2], dtype=torch.bool, device=dev))
    return out


def _input_ids(x):
    return x if torch.is_tensor(x) and x.dtype in (torch.int64, torch.int32) else None


# --------------------------------------------------------------------------------------------- Inkling 2 Mini looped driver

def _inkling2_schedule(model: Model) -> list[tuple[int, int]]:
    """Execution schedule ``[(physical_layer_id, pass_idx), ...]`` restricted to layers present in ``model``."""
    present = set(model._layer_by_id)
    return [(l, p) for l, p in model.c.schedule() if l in present]


def _inkling2_forward(model: Model, inputs: list, provider, act_device, timer, keep: bool, batched_ffn: bool,
                      masks, act_quant: str = "bf16"):
    """Layer-major forward pass for Inkling 2 Mini across all logical accesses (incl. 3-pass loop + depth blocks)."""
    c = model.c
    dev = model._device
    M = len(inputs)
    counts = [int(mk.sum()) for mk in masks]
    sched = _inkling2_schedule(model)
    arena = model.act_arena if (keep and act_device != "cuda" and dev.type == "cuda") else None

    cur = [None] * M
    with torch.no_grad(), timer("embed"):
        for m, x in enumerate(inputs):
            if x.dtype in (torch.int64, torch.int32):
                cur[m] = model.embed(x)
            else:
                cur[m] = x.to(model.dtype).to(dev)

    # Immutable normalized block states indexed by b_id
    block_store: list[list] = []  # b_id -> [per-microbatch offloaded tensor]
    block_gpu: dict[int, list[torch.Tensor]] = {}  # live normalized blocks on GPU for current/previous pass

    def new_block(tensors: list[torch.Tensor]) -> int:
        b_id = len(block_store)
        block_gpu[b_id] = tensors
        block_store.append([_to_host(t, act_device, arena, "bf16") for t in tensors] if keep else [None] * M)
        return b_id

    blocks: list[int] = []  # active closed block ids
    pre_h: list[torch.Tensor] | None = None
    pre_blocks: list[int] | None = None
    prev_ids_by_pass: dict[int, list[int]] = {}
    pass_end_block: dict[int, int] = {}  # access_idx -> b_id created from h_out at end of pass p-1

    # Per-access metadata for backward
    h_in_saved = [[None] * M for _ in sched]
    in_block_ids: list[list[int]] = [[] for _ in sched]
    prev_block_ids: list[list[int] | None] = [None] * len(sched)
    closed_block_of: list[int | None] = [None] * len(sched)
    plans_per_access: list[dict | None] = [({} if (keep and batched_ffn) else None) for _ in sched]
    used_per_access: list[set] = [set() for _ in sched]

    with timer("forward"), torch.no_grad():
        for a_idx, (l_id, p_idx) in enumerate(sched):
            li = model._layer_by_id[l_id]
            layer: Inkling2Layer = model.layers[li]

            # Loop transitions
            if c.is_looped and l_id == c.loop_start:
                if p_idx == 0:
                    pre_h = [t.clone() for t in cur]
                    pre_blocks = list(blocks)
                else:
                    # Close previous pass's running sum h into a normalized block for cross-pass message attention
                    end_bid = new_block([depth_normalized(t) for t in cur])
                    pass_end_block[a_idx - 1] = end_bid
                    prev_ids_by_pass[p_idx] = blocks[len(pre_blocks) + 1 :] + [end_bid]
                    cur = [t.clone() for t in pre_h]
                    blocks = list(pre_blocks)

            in_block_ids[a_idx] = list(blocks)
            prev_block_ids[a_idx] = prev_ids_by_pass.get(p_idx) if p_idx > 0 else None
            if keep:
                for m in range(M):
                    h_in_saved[a_idx][m] = _to_host(cur[m], act_device, arena, act_quant)

            if model.dense is not None:
                model.dense.ensure(li)
                if a_idx + 1 < len(sched):
                    nxt_li = model._layer_by_id[sched[a_idx + 1][0]]
                    if nxt_li != li:
                        model.dense.fetch(nxt_li)
            if provider is not None and a_idx + 1 < len(sched):
                nxt_l = sched[a_idx + 1][0]
                nxt_ex = model.prefetch_experts(nxt_l, eval_exact=model.layers[model._layer_by_id[nxt_l]].mlp.eval_exact)
                provider.prefetch(nxt_l, nxt_ex, reserve=c.n_experts)

            layer.mlp.record_used = used_per_access[a_idx]
            layer.mlp.plans = plans_per_access[a_idx]

            # Pre-MoE per microbatch
            residuals, mlp_ins = [], []
            next_blocks_per_m = []
            for m in range(M):
                b_list = [block_gpu[bid][m] for bid in blocks]
                if p_idx > 0 and model.message_queries is not None:
                    prev_list = [block_gpu[bid][m] for bid in prev_block_ids[a_idx]]
                    msgs = depth_attention(prev_list, model.message_queries[l_id - c.loop_start])
                else:
                    msgs = None
                res, mlp_in, nb = layer.pre_moe(cur[m], b_list, msgs)
                residuals.append(res)
                mlp_ins.append(mlp_in)
                next_blocks_per_m.append(nb)

            if layer.is_block_boundary:
                closed_bid = new_block([nb[-1] for nb in next_blocks_per_m])
                closed_block_of[a_idx] = closed_bid
                blocks = blocks + [closed_bid]

            # Batched MoE across real tokens of all microbatches
            if batched_ffn:
                X = torch.cat([_mtake(mi, mk) for mi, mk in zip(mlp_ins, masks)])
                Y = layer.mlp(X)
                o = 0
                for m, (res, mi, mk) in enumerate(zip(residuals, mlp_ins, masks)):
                    n = counts[m]
                    y_full = mi.new_zeros(mi.shape)
                    _mput(y_full, mk, Y[o : o + n])
                    o += n
                    cur[m] = layer.post_moe(res, y_full, model.dtype)
                del X, Y
            else:
                for m, (res, mi) in enumerate(zip(residuals, mlp_ins)):
                    B, T, H = mi.shape
                    y_full = layer.mlp(mi.reshape(-1, H)).view(B, T, H)
                    cur[m] = layer.post_moe(res, y_full, model.dtype)

            layer.mlp.record_used = None
            layer.mlp.plans = None
            if model.dense is not None and a_idx + 1 < len(sched):
                nxt_li = model._layer_by_id[sched[a_idx + 1][0]]
                if nxt_li != li:
                    model.dense.release(li)

    final_blocks = [[block_gpu[bid][m] for bid in blocks] for m in range(M)]
    state = {
        "sched": sched,
        "block_store": block_store,
        "h_in_saved": h_in_saved,
        "in_block_ids": in_block_ids,
        "prev_block_ids": prev_block_ids,
        "closed_block_of": closed_block_of,
        "pass_end_block": pass_end_block,
        "final_block_ids": list(blocks),
        "plans": plans_per_access,
        "used": used_per_access,
    }
    return cur, final_blocks, state


def _inkling2_layer_major_eval(model: Model, inputs: list, loss_fn, provider, act_device, timer, batched_ffn, masks):
    cur, final_blocks, _ = _inkling2_forward(model, inputs, provider, act_device, timer, False, batched_ffn, masks)
    with torch.no_grad():
        outs = []
        for m in range(len(inputs)):
            try:
                outs.append(loss_fn(m, cur[m], final_blocks[m]))
            except TypeError:
                outs.append(loss_fn(m, model.final_hidden(cur[m], blocks=final_blocks[m])))
        return torch.stack(outs).sum()


def _inkling2_layer_major_step(model: Model, inputs: list, loss_grad, provider, act_device, timer, batched_ffn, masks, act_quant):
    c = model.c
    dev = model._device
    M = len(inputs)
    counts = [int(mk.sum()) for mk in masks]
    cur, final_blocks, st = _inkling2_forward(model, inputs, provider, act_device, timer, True, batched_ffn, masks, act_quant)
    sched = st["sched"]
    block_store = st["block_store"]
    h_in_saved = st["h_in_saved"]
    in_block_ids = st["in_block_ids"]
    prev_block_ids = st["prev_block_ids"]
    closed_block_of = st["closed_block_of"]
    pass_end_block = st["pass_end_block"]
    final_block_ids = st["final_block_ids"]
    plans_per_access = st["plans"]
    used_per_access = st["used"]

    # Loss + gradients into final h and final closed blocks
    losses = []
    cur_dh = [None] * M
    grad_block: dict[int, list[torch.Tensor | None]] = defaultdict(lambda: [None] * M)

    def add_block_grad(bid: int, m: int, g: torch.Tensor | None):
        if g is None:
            return
        g_cpu = g.detach() if act_device == "cuda" else g.detach().cpu()
        prev = grad_block[bid][m]
        grad_block[bid][m] = g_cpu if prev is None else (prev + g_cpu)

    with timer("loss"):
        for m in range(M):
            loss, g_pair = loss_grad(m, cur[m], final_blocks[m])
            dh, d_blks = g_pair
            guards.nonfinite("loss", loss)
            guards.nonfinite("dL/dh at the head", dh)
            losses.append(loss)
            cur_dh[m] = dh
            for bid, db in zip(final_block_ids, d_blks):
                add_block_grad(bid, m, db)
        del cur, final_blocks

    grad_pre_h: list[torch.Tensor | None] = [None] * M

    def load_block(bid: int, m: int) -> torch.Tensor:
        item = block_store[bid][m]
        t = item if act_device == "cuda" or not dev.type == "cuda" else _dev(item, dev)
        return t.to(torch.float32)

    def load_h(item) -> torch.Tensor:
        if isinstance(item, tuple):
            return unpack_act((_dev(item[0], dev), _dev(item[1], dev)), act_quant, model.dtype)
        return unpack_act(_dev(item, dev), act_quant, model.dtype)

    with timer("backward"):
        for a_idx in range(len(sched) - 1, -1, -1):
            l_id, p_idx = sched[a_idx]
            li = model._layer_by_id[l_id]
            layer: Inkling2Layer = model.layers[li]

            if model.dense is not None:
                model.dense.ensure(li)
                if a_idx > 0:
                    prev_li = model._layer_by_id[sched[a_idx - 1][0]]
                    if prev_li != li:
                        model.dense.fetch(prev_li)
            if provider is not None and a_idx > 0:
                prev_l = sched[a_idx - 1][0]
                provider.prefetch(prev_l, sorted(used_per_access[a_idx - 1]), reserve=len(used_per_access[a_idx]))

            # If this access ended pass p-1, fold gradient from pass_end_block back into cur_dh!
            end_bid = pass_end_block.get(a_idx)
            end_list = grad_block.pop(end_bid, None) if end_bid is not None else None
            extra_end_grad = [end_list[m] if end_list is not None else None for m in range(M)]
            closed_bid = closed_block_of[a_idx]
            closed_list = grad_block.pop(closed_bid, None) if closed_bid is not None else None
            closed_grads = [closed_list[m] if closed_list is not None else None for m in range(M)]

            # Step 1: Compute detached (res, mlp_in) across microbatches under no_grad so we never hold
            # M simultaneous attention/depth-attention autograd graphs in VRAM during batched MoE.
            res_dets, mi_dets = [], []
            with torch.no_grad():
                for m in range(M):
                    hv = load_h(h_in_saved[a_idx][m])
                    b_vars = [load_block(bid, m) for bid in in_block_ids[a_idx]]
                    if prev_block_ids[a_idx] is not None and model.message_queries is not None:
                        p_vars = [load_block(bid, m) for bid in prev_block_ids[a_idx]]
                        msgs = depth_attention(p_vars, model.message_queries[l_id - c.loop_start])
                    else:
                        msgs = None
                    res_d, mi_d, _ = layer.pre_moe(hv, b_vars, msgs)
                    res_dets.append(res_d.detach())
                    mi_dets.append(mi_d.detach())
                    del hv, b_vars, msgs

            # Step 2: Run batched MoE + post_moe on detached leaves and backprop to get (d_res, d_mi) + MoE LoRA grads
            res_vars = [r.requires_grad_(True) for r in res_dets]
            mi_vars = [mi.requires_grad_(True) for mi in mi_dets]
            layer.mlp.plans = plans_per_access[a_idx]
            layer.mlp.skip_expert_forward = (end_bid is None)  # exact whenever y's value isn't needed for depth_normalized(out)
            if batched_ffn:
                X = torch.cat([_mtake(mi, mk) for mi, mk in zip(mi_vars, masks)])
                Y = layer.mlp(X)
                outs, o = [], 0
                for m, (res, mi, mk) in enumerate(zip(res_vars, mi_vars, masks)):
                    n = counts[m]
                    y_full = mi.new_zeros(mi.shape)
                    _mput(y_full, mk, Y[o : o + n])
                    o += n
                    outs.append(layer.post_moe(res, y_full, model.dtype))
                del X, Y
            else:
                outs = []
                for m, (res, mi) in enumerate(zip(res_vars, mi_vars)):
                    B, T, H = mi.shape
                    y_full = layer.mlp(mi.reshape(-1, H)).view(B, T, H)
                    outs.append(layer.post_moe(res, y_full, model.dtype))

            moe_tensors, moe_grads = [], []
            for m in range(M):
                if cur_dh[m] is not None:
                    moe_tensors.append(outs[m])
                    moe_grads.append(cur_dh[m])
                if extra_end_grad[m] is not None:
                    moe_tensors.append(depth_normalized(outs[m]))
                    moe_grads.append(extra_end_grad[m].to(dev))
            if moe_tensors:
                torch.autograd.backward(moe_tensors, moe_grads)

            layer.mlp.skip_expert_forward = False
            layer.mlp.plans = None
            d_res_list = [r.grad.detach() if r.grad is not None else None for r in res_vars]
            d_mi_list = [mi.grad.detach() if mi.grad is not None else None for mi in mi_vars]
            del outs, moe_tensors, moe_grads, res_vars, mi_vars, res_dets, mi_dets

            # Step 3: Recompute pre_moe and backprop ONE microbatch at a time (bounds peak VRAM to 1/M)
            for m in range(M):
                hv = load_h(h_in_saved[a_idx][m]).detach().requires_grad_(True)
                h_in_saved[a_idx][m] = None
                b_vars = [load_block(bid, m).detach().requires_grad_(True) for bid in in_block_ids[a_idx]]
                if prev_block_ids[a_idx] is not None and model.message_queries is not None:
                    p_vars = [load_block(bid, m).detach().requires_grad_(True) for bid in prev_block_ids[a_idx]]
                    msgs = depth_attention(p_vars, model.message_queries[l_id - c.loop_start])
                else:
                    p_vars = []
                    msgs = None
                res_m, mi_m, nb_m = layer.pre_moe(hv, b_vars, msgs)
                mb_tensors, mb_grads = [], []
                if d_res_list[m] is not None:
                    mb_tensors.append(res_m)
                    mb_grads.append(d_res_list[m])
                if d_mi_list[m] is not None:
                    mb_tensors.append(mi_m)
                    mb_grads.append(d_mi_list[m])
                if closed_grads[m] is not None and layer.is_block_boundary:
                    mb_tensors.append(nb_m[-1])
                    mb_grads.append(closed_grads[m].to(dev))
                if mb_tensors:
                    torch.autograd.backward(mb_tensors, mb_grads)

                for bid, bv in zip(in_block_ids[a_idx], b_vars):
                    add_block_grad(bid, m, bv.grad)
                if prev_block_ids[a_idx] is not None:
                    for bid, pv in zip(prev_block_ids[a_idx], p_vars):
                        add_block_grad(bid, m, pv.grad)
                gh = hv.grad
                if c.is_looped and l_id == c.loop_start:
                    if p_idx > 0:
                        if gh is not None:
                            grad_pre_h[m] = gh if grad_pre_h[m] is None else (grad_pre_h[m] + gh)
                        cur_dh[m] = None  # pass p-1 output feeds pass p via pass_end_block, not direct h
                    else:
                        if grad_pre_h[m] is not None:
                            gh = grad_pre_h[m] if gh is None else (gh + grad_pre_h[m])
                            grad_pre_h[m] = None
                        cur_dh[m] = gh
                else:
                    cur_dh[m] = gh
                guards.nonfinite(f"backward: layer {l_id} pass {p_idx} input gradient", cur_dh[m])
                del res_m, mi_m, nb_m, mb_tensors, mb_grads, hv, b_vars, p_vars, msgs
            del d_res_list, d_mi_list

            if model.dense is not None and a_idx > 0:
                prev_li = model._layer_by_id[sched[a_idx - 1][0]]
                if prev_li != li:
                    model.dense.release(li)

    guards.nonfinite_many("LoRA gradients", [p.grad for p in model.lora_parameters()])
    guards.check()
    return torch.stack(losses).sum()


# --------------------------------------------------------------------------------------------- Standard (Qwen) layer-major driver

def _forward_phase(model: Model, inputs: list, provider, act_device, timer, keep: bool, batched_ffn: bool, masks,
                   keep_mids: bool = True, keep_from: int = 0, act_quant: str = "bf16", update_active: bool = False,
                   last_masks=None):
    counts = [int(mk.sum()) for mk in masks]
    L = model.layers
    M = len(inputs)
    arena = model.act_arena if keep else None
    acts = [[None] * M for _ in range(len(L) + 1)]
    mids = [[None] * M for _ in range(len(L))]
    cur = [None] * M
    with torch.no_grad(), timer("embed"):
        for m, x in enumerate(inputs):
            if isinstance(x, tuple):
                cur[m] = unpack_act((x[0].to(model._device, non_blocking=True), x[1].to(model._device, non_blocking=True)), "fp8", model.dtype)
            elif x.dtype in (torch.int64, torch.int32):
                cur[m] = model.embed(x)
            else:
                cur[m] = x.to(model.dtype).to(model._device)
            if keep and keep_from == 0:
                acts[0][m] = _to_host(cur[m], act_device, arena, act_quant)
    used = [set() for _ in L]
    bwd_raw = [set() for _ in L]
    try:
        _forward_layers(model, L, M, cur, acts, mids, used, bwd_raw, provider, act_device, timer, keep, batched_ffn, masks,
                        counts, arena, keep_mids, keep_from, act_quant, inputs=inputs, last_masks=last_masks)
    finally:
        for layer in L:
            layer.mlp.record_used = None
            layer.mlp.record_bwd_used = None
    for m in range(M):
        guards.nonfinite("forward: last layer output", cur[m])
    if (keep or update_active) and ACTIVE_PREFETCH:
        for i, layer in enumerate(L):
            dq = model.active_history.setdefault(layer.layer, deque(maxlen=ACTIVE_WINDOW))
            dq.append(set(used[i]))
    bwd_used = [
        sorted(bwd_raw[i] & used[i]) if 0 < L[i].mlp.bwd_topk_mass < model.c.n_experts else sorted(used[i])
        for i in range(len(L))
    ]
    return acts, mids, used, cur, bwd_used


def _forward_layers(model, L, M, cur, acts, mids, used, bwd_raw, provider, act_device, timer, keep, batched_ffn, masks,
                    counts, arena, keep_mids, keep_from, act_quant, inputs=None, last_masks=None):
    ids_list = [_input_ids(inputs[m]) if inputs is not None else None for m in range(M)]
    with timer("forward"), torch.no_grad():
        for i, layer in enumerate(L):
            layer.mlp.record_used = used[i]
            layer.mlp.record_bwd_used = bwd_raw[i]
            if i == len(L) - 1 and last_masks is not None:
                masks, counts = last_masks, [_mask_idx(mk).numel() for mk in last_masks]
            if model.dense is not None:
                model.dense.ensure(i)
                if i + 1 < len(L):
                    model.dense.fetch(i + 1)
            if provider is not None:
                if i + 1 < len(L):
                    nxt_ex = model.prefetch_experts(L[i + 1].layer, eval_exact=L[i + 1].mlp.eval_exact)
                    provider.prefetch(L[i + 1].layer, nxt_ex, reserve=model.c.n_experts)
                if i + 2 < len(L) and hasattr(provider, "prefetch_host"):
                    nxt2_ex = model.prefetch_experts(L[i + 2].layer, eval_exact=L[i + 2].mlp.eval_exact)
                    provider.prefetch_host(L[i + 2].layer, nxt2_ex)
                elif i + 1 == len(L) and keep and i >= 1 and hasattr(provider, "prefetch_host"):
                    prev_bwd = (sorted(bwd_raw[i - 1] & used[i - 1])
                                if 0 < L[i - 1].mlp.bwd_topk_mass < model.c.n_experts else sorted(used[i - 1]))
                    provider.prefetch_host(L[i - 1].layer, prev_bwd)
            if batched_ffn:
                if hasattr(layer, "attn_hc"):
                    hs = [layer.mix(cur[m], ids=ids_list[m], into=t) for m, t in enumerate(_row_slots(M, cur[0], masks))]
                else:
                    hs = [layer.mix(cur[m], ids=ids_list[m]) for m in range(M)]
                Y = layer.ffn(_mtake_cat(hs, masks))
                o = 0
                for m, (h, mk) in enumerate(zip(hs, masks)):
                    n = counts[m]
                    y = _mmerge(h, mk, Y[o:o + n])
                    o += n
                    cur[m] = y
                    if keep and keep_from <= i + 1 < len(L):  # the last output goes to the loss, not to a backward
                        acts[i + 1][m] = _to_host(y, act_device, arena, act_quant)
                    if keep and keep_mids and i >= keep_from and not getattr(layer, "rebuilds_mid", False):
                        mids[i][m] = _to_host(h, act_device, arena, act_quant)
                del hs, Y
            else:
                for m in range(M):
                    cur[m] = layer(cur[m], ids=ids_list[m])
                    if keep and keep_from <= i + 1 < len(L):
                        acts[i + 1][m] = _to_host(cur[m], act_device, arena, act_quant)
            layer.mlp.record_used = None
            layer.mlp.record_bwd_used = None
            if provider is not None and hasattr(provider, "retire"):
                provider.retire(layer.layer)
            if model.dense is not None and i + 1 < len(L):
                model.dense.release(i)


def layer_major_eval(model: Model, inputs: list, loss_fn, provider=None, act_device="cuda", timer: Timer | None = None,
                     batched_ffn: bool = True, pad_id: int | None = None, lengths: list | None = None):
    guards.reset()
    if model._device.type == "cuda":
        torch.cuda.synchronize()
    ruskin_layers.small_pin_reset()
    prev_exact = [layer.mlp.eval_exact for layer in model.layers]
    for layer in model.layers:
        layer.mlp.eval_exact = True
    try:
        masks = _masks(inputs, pad_id, lengths, device=model._device)
        if model.c.arch == "inkling2_loop":
            out = _inkling2_layer_major_eval(model, inputs, loss_fn, provider, act_device, timer or Timer(), batched_ffn, masks)
            guards.check()
            return out
        _, _, _, last, _ = _forward_phase(model, inputs, provider, act_device, timer or Timer(), False, batched_ffn, masks)
    finally:
        for layer, prev in zip(model.layers, prev_exact):
            layer.mlp.eval_exact = prev
    with torch.no_grad():
        out = torch.stack([loss_fn(m, last[m]) for m in range(len(inputs))]).sum()
    guards.check()
    return out


def roulette(norms: torch.Tensor, frac: float, gen: torch.Generator | None = None):
    n = norms.numel()
    x = norms.float().clamp_min(0)
    if frac >= 1 or n == 0 or not bool(x.sum() > 0):
        return torch.arange(n, device=norms.device), torch.ones(n, device=norms.device)
    srt = torch.sort(x, descending=True).values
    tail = srt.flip(0).cumsum(0).flip(0)
    j = torch.arange(n, device=x.device, dtype=torch.float32)
    budget = frac * n
    tau_j = tail / (budget - j).clamp_min(1e-9)
    ok = (budget - j > 0) & (srt <= tau_j) & (torch.cat([srt.new_full((1,), float("inf")), srt[:-1]]) >= tau_j)
    tau = tau_j[int(torch.nonzero(ok)[0])] if bool(ok.any()) else srt[0]
    p = (x / tau).clamp(max=1.0)
    keep = torch.nonzero(torch.rand(n, device=x.device, generator=gen) < p)[:, 0]
    return keep, 1.0 / p[keep]


def layer_major_step(model: Model, inputs: list, loss_grad, provider=None, act_device="cpu", timer: Timer | None = None,
                     batched_ffn: bool = True, pad_id: int | None = None, recompute_mids: bool = False,
                     stop_layer: int = 0, select=None, rr_tok: float = 1.0, rr_seq: float = 1.0, rr_stats: dict | None = None,
                     suffix: list | None = None, lengths: list | None = None, act_quant: str = "bf16", live: list | None = None):
    """``live``: per micro-batch, the [B, T] mask of the last layer's outputs that ``loss_grad`` uses (``loss_rows``). The
    others are not computed: ``loss_grad`` sees their value before the last FFN, and must return no gradient for them."""
    assert act_quant in ACT_FORMATS, act_quant
    timer = timer or Timer()
    L = model.layers
    masks = _masks(inputs, pad_id, lengths, device=model._device)
    counts = [int(mk.sum()) for mk in masks]
    if model._device.type == "cuda":
        torch.cuda.synchronize()
    if model.act_arena is not None:
        model.act_arena.reset()
    ruskin_layers.small_pin_reset()  # device is synchronized above: the staging buffer is free again
    guards.reset()
    try:
        if model.c.arch == "inkling2_loop":
            return _inkling2_layer_major_step(model, inputs, loss_grad, provider, act_device, timer, batched_ffn, masks, act_quant)
        return _layer_major_step(model, inputs, loss_grad, provider, act_device, timer, batched_ffn, masks, counts,
                                 recompute_mids, stop_layer, select, rr_tok, rr_seq, rr_stats, suffix, act_quant, live)
    finally:
        for layer in L:
            layer.mlp.skip_expert_forward = False
            layer.mlp.plans = None
            layer.mlp.record_used = None
            layer.host_arena = None
            if hasattr(layer, "set_tape"):
                layer.set_tape(None)
        ruskin_layers.GRAD_ROW_MASK[0] = None
        pinned_mod.D2H_STREAM[0] = None


def _get_act_stream(model: Model, dev: torch.device) -> torch.cuda.Stream:
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    s = getattr(model, "_act_stream", None)
    if s is None or s.device_index != dev_idx:
        s = torch.cuda.Stream(device=dev_idx)
        model._act_stream = s
    return s


def _layer_major_step(model, inputs, loss_grad, provider, act_device, timer, batched_ffn, masks, counts, recompute_mids,
                      stop_layer, select, rr_tok, rr_seq, rr_stats, suffix, act_quant, live=None):
    L = model.layers
    M = len(inputs)
    dev = model._device
    last_masks = None
    if live is not None and LIVE_ROWS and batched_ffn and select is None and rr_tok >= 1.0 and rr_seq >= 1.0:
        last_masks = [mk & lv.to(mk.device) for mk, lv in zip(masks, live)]
        if not any(_mask_idx(mk).numel() for mk in last_masks):
            last_masks = None
    for li, layer in enumerate(L):
        layer.mlp.plans = {} if batched_ffn else None
        # host copies a layer keeps for its backward (Qwen4's _hc_y) go in the step's arena: exact-size, budgeted, and
        # reset with the step (the finally above clears this, so eval forwards never bump the arena)
        layer.host_arena = model.act_arena
        if batched_ffn and select is None and rr_tok >= 1.0 and li >= len(L) - max(0, GU_KEEP_LAYERS[0]):
            layer.mlp.plans["gu_arena"] = model.act_arena
    # The backward replays a layer's hyper-connection mixes only when it runs exactly the forward's rows, once. On
    # activations stored as they were that is exact; on rounded ones it is closer to exact than recomputing from them.
    tape = HC_TAPE and batched_ffn and select is None and rr_tok >= 1.0 and rr_seq >= 1.0
    exact_acts = act_quant == "bf16" and not recompute_mids
    taped = {li for li, layer in enumerate(L) if tape and li >= stop_layer and hasattr(layer, "set_tape")
             and (exact_acts or (li >= len(L) - max(0, TAPE_LAYERS[0]) and layer.ple is None and layer.attn_hc.can_tape))}
    for li in taped:
        L[li].set_tape("record", model.act_arena, "bf16" if exact_acts else "fp8")
    d2h = _get_act_stream(model, dev) if (act_device != "cuda" and dev.type == "cuda") else None
    if model._ple_table is not None:
        model._ple_table.prefetch([_input_ids(x) for x in inputs])
    pinned_mod.D2H_STREAM[0] = d2h  # activation offload copies leave the compute stream (cleared in layer_major_step)
    acts, mids, used, last, bwd_used = _forward_phase(model, inputs, provider, act_device, timer, True, batched_ffn, masks,
                                                      keep_mids=not (batched_ffn and recompute_mids), keep_from=stop_layer,
                                                      act_quant=act_quant, last_masks=last_masks)
    pinned_mod.D2H_STREAM[0] = None
    for li in taped:
        L[li].set_tape("replay")
    if d2h is not None:
        # host copies read back on the compute stream (Qwen4's _hc_y) must follow the offload copies
        torch.cuda.current_stream(dev).wait_stream(d2h)
    if provider is not None and stop_layer < len(L):
        last_i = len(L) - 1
        provider.prefetch(L[last_i].layer, bwd_used[last_i], reserve=0)
        if hasattr(provider, "prefetch_host"):
            if last_i - 1 >= stop_layer:
                provider.prefetch_host(L[last_i - 1].layer, bwd_used[last_i - 1])
            if last_i - 2 >= stop_layer:
                provider.prefetch_host(L[last_i - 2].layer, bwd_used[last_i - 2])

    with timer("loss"):
        rows = select(last) if select is not None else [None] * M
        losses, grads = [], []
        for m in range(M):
            if rows[m] is None:
                loss, g = loss_grad(m, last[m])
            elif len(rows[m]):
                r = rows[m].to(last[m].device)
                loss, g = loss_grad(m, last[m][r], rows[m])
            else:
                loss, g = torch.zeros((), device=last[m].device), None
            guards.nonfinite("loss", loss)
            guards.nonfinite("dL/dh at the head", g)
            losses.append(loss)
            grads.append(g)
        acts[-1] = None
        del last
    rsel = None
    ids_bwd = [_input_ids(inp) for inp in inputs]
    if select is not None:
        tok_sel_parts, tok_off = [], 0
        for m in range(M):
            mk_cpu = masks[m].cpu()
            n_m = int(mk_cpu.sum())
            if rows[m] is None:
                tok_sel_parts.append(torch.arange(tok_off, tok_off + n_m, dtype=torch.long))
            elif len(rows[m]):
                local_idx = torch.full(mk_cpu.shape, -1, dtype=torch.long)
                local_idx[mk_cpu] = torch.arange(tok_off, tok_off + n_m, dtype=torch.long)
                kept_vals = local_idx[rows[m]]
                tok_sel_parts.append(kept_vals[kept_vals >= 0])
            tok_off += n_m
        tok_sel = torch.cat(tok_sel_parts) if tok_sel_parts else torch.empty(0, dtype=torch.long)
        keep_m = [m for m in range(M) if rows[m] is None or len(rows[m])]
        if not keep_m:  # with several GPUs, the step's selected rows can all be on the others
            if provider is not None and hasattr(provider, "retire"):
                provider.retire(L[-1].layer)
            if model.dense is not None and len(L) > 1:
                model.dense.release(len(L) - 1)
            guards.check()
            return torch.stack(losses).sum()
        rsel = [None if rows[m] is None else rows[m].to(dev) for m in keep_m]
        ids_bwd = [ids_bwd[m] if (ids_bwd[m] is None or rows[m] is None) else ids_bwd[m][rows[m]] for m in keep_m]
        for i in range(len(L)):
            acts[i] = [acts[i][m] for m in keep_m]
            mids[i] = [mids[i][m] for m in keep_m]
        masks = [masks[m] if r is None else masks[m][r] for m, r in zip(keep_m, rsel)]
        grads = [grads[m] for m in keep_m]
        counts = [int(mk.sum()) for mk in masks]
        M = len(keep_m)
        for layer in L:
            if layer.mlp.plans is not None and "_hc_y" in layer.mlp.plans:
                hc_y = layer.mlp.plans["_hc_y"]
                layer.mlp.plans = {"_hc_y": hc_y[tok_sel]}
            else:
                layer.mlp.plans = None

    def rows_of(t, m):
        if t is None or rsel is None or rsel[m] is None:
            return t
        if isinstance(t, tuple):
            return (t[0][rsel[m]], t[1][rsel[m]])
        return t[rsel[m]]

    act_stream = _get_act_stream(model, dev) if (act_device != "cuda" and dev.type == "cuda") else None
    comp = torch.cuda.current_stream(dev) if dev.type == "cuda" else None
    if act_stream is not None:
        act_stream.wait_stream(comp)

    def _dev_and_unpack(item, m):
        if item is None:
            return None
        if isinstance(item, tuple):
            q, s = rows_of((_dev(item[0], dev), _dev(item[1], dev)), m)
            return unpack_act((q, s), act_quant, model.dtype)
        return unpack_act(rows_of(_dev(item, dev), m), act_quant, model.dtype)

    def fetch(i):
        if i < 0:
            return None
        if act_stream is None:
            return ([None if acts[i][m] is None else unpack_act(rows_of(acts[i][m], m), act_quant, model.dtype) for m in range(M)],
                    [None if mids[i][m] is None else unpack_act(rows_of(mids[i][m], m), act_quant, model.dtype) for m in range(M)],
                    None)
        with torch.cuda.stream(act_stream):
            a = [_dev_and_unpack(acts[i][m], m) for m in range(M)]
            md = [_dev_and_unpack(mids[i][m], m) for m in range(M)]
            plans = L[i].mlp.plans
            hc_y = plans.get("_hc_y") if plans is not None else None
            if hc_y is not None:
                hc_y = plans["_hc_y"] = hc_y.to(dev, non_blocking=True)
            gus = [k for k in plans or () if isinstance(k, tuple)]
            for k in gus:
                plans[k] = plans[k].to(dev, non_blocking=True)
            gus = [plans[k] for k in gus]
            tapes = L[i].fetch_tape(dev) if i in taped else []
            ev = torch.cuda.Event()
            ev.record(act_stream)
        for t in (*a, *md, hc_y, *gus, *tapes):
            if t is not None:
                t.record_stream(comp)
        return a, md, ev

    with timer("backward"):
        nxt = fetch(len(L) - 1) if stop_layer < len(L) else None
        for i in range(len(L) - 1, stop_layer - 1, -1):
            layer = L[i]
            all_masks, all_counts = masks, counts
            if i == len(L) - 1 and last_masks is not None:
                masks, counts = last_masks, [_mask_idx(mk).numel() for mk in last_masks]
            a_dev, m_dev, ev = nxt
            if ev is not None:
                comp.wait_event(ev)
            nxt = None
            if model.dense is not None:
                model.dense.ensure(i)
                if i > stop_layer:
                    model.dense.fetch(i - 1)
            if provider is not None and i > stop_layer:
                provider.prefetch(L[i - 1].layer, bwd_used[i - 1], reserve=len(bwd_used[i]))
                if i - 1 > stop_layer and hasattr(provider, "prefetch_host"):
                    provider.prefetch_host(L[i - 2].layer, bwd_used[i - 2])
            layer.mlp.skip_expert_forward = hasattr(layer, "post_norm") or (
                batched_ffn and rr_tok >= 1.0 and layer.mlp.plans is not None and "_hc_y" in layer.mlp.plans
            )
            if ACT_PREFETCH_EARLY and act_stream is not None and i > stop_layer:
                nxt = fetch(i - 1)  # overlaps this layer's whole backward, at the cost of one more layer of activations
            if batched_ffn:
                if recompute_mids and not (i in taped and layer.rebuilds_mid):
                    with torch.no_grad():
                        if hasattr(layer, "attn_hc"):
                            slots = _row_slots(M, a_dev[0], masks)
                            X = _mtake_cat([layer.mix(a_dev[m], ids=ids_bwd[m], into=slots[m]) for m in range(M)], masks)
                            del slots
                        else:
                            X = _mtake_cat([layer.mix(a_dev[m], ids=ids_bwd[m]) for m in range(M)], masks)
                else:
                    slots = _row_slots(M, a_dev[0], masks) if m_dev[0] is None else [None] * M
                    X = _mtake_cat([layer.mid(a_dev[m], m, t) if md is None else md for m, (md, t) in enumerate(zip(m_dev, slots))], masks)
                    del slots
                del m_dev
                G = _mtake_cat(grads, masks)
                if rr_tok < 1.0:
                    keep, wgt = roulette(torch.linalg.vector_norm(G.float(), dim=1), rr_tok)
                    Xs = X[keep].requires_grad_()
                    layer.mlp.plans = None
                    if hasattr(layer, "post_norm"):
                        layer.mlp(rms_norm(Xs, layer.post_norm, layer.c.eps)).backward(G[keep] * wgt[:, None].to(G.dtype))
                    else:
                        (layer.ffn(Xs) - Xs).backward(G[keep] * wgt[:, None].to(G.dtype))
                    dX = G.clone()
                    dX[keep] += Xs.grad
                    if rr_stats is not None:
                        rr_stats["tok_kept"] = rr_stats.get("tok_kept", 0) + keep.numel()
                        rr_stats["tok_all"] = rr_stats.get("tok_all", 0) + G.shape[0]
                    del Xs
                else:
                    X.requires_grad_()
                    layer.ffn(X).backward(G)
                    dX = X.grad
                del X, G
                nxt = nxt or (fetch(i - 1) if i > stop_layer else None)
                ghs, o = [], 0
                for m, mk in enumerate(masks):
                    n = counts[m]
                    gh = _mmerge(grads[m], mk, dX[o:o + n])
                    o += n
                    ghs.append(gh)
                del dX
                masks, counts = all_masks, all_counts
                sk = None
                if rr_seq < 1.0:
                    sn = torch.cat([torch.linalg.vector_norm(gh.float().flatten(1), dim=1) for gh in ghs])
                    keep, wgt = roulette(sn, rr_seq)
                    sw = torch.zeros_like(sn)
                    sw[keep] = wgt
                    sk = sw.split([gh.shape[0] for gh in ghs])
                    if rr_stats is not None:
                        rr_stats["seq_kept"] = rr_stats.get("seq_kept", 0) + keep.numel()
                        rr_stats["seq_all"] = rr_stats.get("seq_all", 0) + sn.numel()
                slots = _row_slots(M, ghs[0], masks) if i in taped else [None] * M
                for m, gh in enumerate(ghs):
                    if slots[m] is not None:
                        layer.attn_hc.grad_into, slots[m] = slots[m], None
                    if suffix is not None:
                        sm = suffix[m].to(gh.device)
                        x = a_dev[m].requires_grad_()
                        ruskin_layers.GRAD_ROW_MASK[0] = sm
                        try:
                            layer.mix(x, ids=ids_bwd[m]).backward(gh * sm[..., None].to(gh.dtype))
                        finally:
                            ruskin_layers.GRAD_ROW_MASK[0] = None
                        grads[m] = x.grad * sm[..., None].to(gh.dtype)
                    elif sk is None:
                        x = a_dev[m].requires_grad_()
                        layer.mix(x, ids=ids_bwd[m]).backward(gh)
                        grads[m] = x.grad
                    else:
                        r = torch.nonzero(sk[m])[:, 0]
                        if r.numel():
                            x = a_dev[m][r].requires_grad_()
                            if hasattr(layer, "in_norm"):
                                layer.mixer(rms_norm(x, layer.in_norm, layer.c.eps)).backward(
                                    gh[r] * sk[m][r, None, None].to(gh.dtype))
                            else:
                                ids_r = None if ids_bwd[m] is None else ids_bwd[m][r.cpu()]
                                (layer.mix(x, ids=ids_r) - x).backward(gh[r] * sk[m][r, None, None].to(gh.dtype))
                            gh[r] += x.grad
                        grads[m] = gh
                    acts[i][m] = mids[i][m] = None
                del ghs
            else:
                nxt = nxt or (fetch(i - 1) if i > stop_layer else None)
                for m in range(M):
                    x = a_dev[m].requires_grad_()
                    y = layer(x, ids=ids_bwd[m])
                    y.backward(grads[m])
                    grads[m] = x.grad
                    acts[i][m] = None
            layer.mlp.skip_expert_forward = False
            layer.mlp.plans = None
            if provider is not None and hasattr(provider, "retire"):
                provider.retire(layer.layer)
            for gm in grads:
                guards.nonfinite(f"backward: layer {layer.layer} input gradient", gm)
            if model.dense is not None and i > 0:
                model.dense.release(i)
    for layer in L:
        layer.mlp.plans = None
    guards.nonfinite_many("LoRA gradients", [p.grad for p in model.lora_parameters()])
    guards.check()
    return torch.stack(losses).sum()
