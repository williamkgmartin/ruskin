"""Teacher-forced Ruskin forward on a real Qwen4 GGUF: each half of each layer runs on llama.cpp's own input for it.

usage: python qwen4_teacher.py <base.gguf> <tokens.txt> <llama_dump_dir> <out.npz>

Reads llama.cpp's per-layer states from <llama_dump_dir> (``hc_init``, ``l_last-i``, ``hc_combine-i`` as written by
dump_logits.cpp's DUMP_TENSORS hook), runs Ruskin in fp32 with ggml_cpu_emulation installed, and saves for each
layer i the attention-half output (``mix_out-i``) and the FFN-half output (``ffn_out-i``) as [T, hc*hidden] arrays.
Run it in its own process with TRITON_F32_DEFAULT=ieee.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ggml_cpu_emulation as emulation  # noqa: E402

from ruskin.arch.model import Model, layer_major_eval  # noqa: E402
from ruskin.gguf_file import GGUFModel  # noqa: E402
from ruskin.kernels import f16 as f16_mod  # noqa: E402
from ruskin.runtime.streaming import StreamingExperts  # noqa: E402


def main(base: str, tok_file: str, dump_dir: str, out: str) -> None:
    ids = [int(x) for x in Path(tok_file).read_text().split()]
    T = len(ids)

    def llama(name: str) -> torch.Tensor:
        return torch.from_numpy(np.fromfile(f"{dump_dir}/{name}.f32", dtype=np.float32).reshape(1, T, -1))

    g = GGUFModel(base)
    f16_mod.set_enabled(False)
    model = Model(g, None, rank=0, dtype=torch.float32, head=True)
    emulation.install(model)
    prov = StreamingExperts(g, list(range(g.config.n_layers)), n_slots=1200)
    model.set_experts(prov)
    res: dict[str, np.ndarray] = {}
    for i, layer in enumerate(model.layers):
        def mix(x, *a, _i=i, _orig=layer.mix, **k):
            xin = (llama("hc_init") if _i == 0 else llama(f"l_last-{_i - 1}")).to(x.device, x.dtype)
            y = _orig(xin, *a, **k)
            res[f"mix_out-{_i}"] = y[0].double().cpu().numpy()
            return y

        def ffn(h, *a, _i=i, _orig=layer.ffn, **k):
            y = _orig(llama(f"hc_combine-{_i}").to(h.device, h.dtype).reshape(h.shape), *a, **k)
            res[f"ffn_out-{_i}"] = y.reshape(T, -1).double().cpu().numpy()
            return y

        layer.mix, layer.ffn = mix, ffn
    try:
        layer_major_eval(model, [torch.tensor(ids)[None]], lambda _m, h: torch.zeros((), device=h.device), prov,
                         batched_ffn=True, lengths=[torch.tensor([T])])
    finally:
        prov.close()
        model.close()
    np.savez(out, **res)
    Path(out).with_suffix(".calls.json").write_text(json.dumps({str(k): v for k, v in emulation.CALLS.items()}))


if __name__ == "__main__":
    main(*sys.argv[1:5])
