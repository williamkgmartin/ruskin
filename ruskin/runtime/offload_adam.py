"""AdamW whose moment buffers live in host RAM and stream through the GPU one tensor at a time."""
from __future__ import annotations

import math

import torch


class OffloadAdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        for g in self.param_groups:
            b1, b2 = g["betas"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if not st:
                    st["step"] = 0
                    st["exp_avg"] = torch.zeros(p.shape, dtype=p.dtype, device="cpu")
                    st["exp_avg_sq"] = torch.zeros(p.shape, dtype=p.dtype, device="cpu")
                st["step"] += 1
                t = st["step"]
                m = st["exp_avg"].to(p.device)
                v = st["exp_avg_sq"].to(p.device)
                grad = p.grad
                if g["weight_decay"]:
                    p.mul_(1 - g["lr"] * g["weight_decay"])
                m.lerp_(grad, 1 - b1)
                v.mul_(b2).addcmul_(grad, grad, value=1 - b2)
                step_size = g["lr"] / (1 - b1 ** t)
                denom = (v.sqrt() / math.sqrt(1 - b2 ** t)).add_(g["eps"])
                p.addcdiv_(m, denom, value=-step_size)
                st["exp_avg"].copy_(m)
                st["exp_avg_sq"].copy_(v)
        return None

    def state_dict(self):
        ps = [p for g in self.param_groups for p in g["params"]]
        return {"param_groups": [{k: v for k, v in g.items() if k != "params"} for g in self.param_groups],
                "state": [self.state[p] if self.state[p] else None for p in ps]}

    def load_state_dict(self, sd):
        for g, sg in zip(self.param_groups, sd["param_groups"]):
            g.update(sg)
        ps = [p for g in self.param_groups for p in g["params"]]
        assert len(ps) == len(sd["state"]), "param count mismatch"
        for p, s in zip(ps, sd["state"]):
            if s is not None:
                self.state[p] = {"step": s["step"], "exp_avg": s["exp_avg"].to("cpu", p.dtype),
                                 "exp_avg_sq": s["exp_avg_sq"].to("cpu", p.dtype)}
