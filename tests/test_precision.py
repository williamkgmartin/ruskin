"""BF16 vs FP16-acc decision rule: s > margin * k (ruskin/precision.py) and its planner wiring."""
from __future__ import annotations

import json
import math

import pytest

from ruskin.precision import choose_f16, eval_curve, fit_log_curve, k_at


def _curve(a: float, b: float, tokens):
    return [(t, a - b * math.log(t)) for t in tokens]


TOK = [16_000, 32_000, 64_000, 128_000, 256_000]


def test_fit_recovers_log_curve():
    f = fit_log_curve(_curve(3.0, 0.15, TOK))
    assert f["a"] == pytest.approx(3.0) and f["b"] == pytest.approx(0.15) and f["rmse"] < 1e-9


def test_fit_needs_two_points():
    with pytest.raises(ValueError):
        fit_log_curve([(1000, 1.0)])


def test_k_identical_curves_is_one():
    f = fit_log_curve(_curve(3.0, 0.15, TOK))
    assert k_at(f, f, 200_000) == pytest.approx(1.0)


def test_k_recovers_token_multiplier():
    bf = fit_log_curve(_curve(3.0, 0.15, TOK))
    # FP16 needs exactly 2x the tokens for any loss: L16(t) = Lbf(t / 2)
    f16 = fit_log_curve([(t, 3.0 - 0.15 * math.log(t / 2)) for t in TOK])
    assert k_at(bf, f16, 100_000) == pytest.approx(2.0, rel=1e-6)


def test_k_clamped_and_infinite():
    bf = fit_log_curve(_curve(3.0, 0.15, TOK))
    better = fit_log_curve(_curve(2.9, 0.15, TOK))  # fp16 "better" than bf16 = noise -> k clamps to 1
    assert k_at(bf, better, 100_000) == 1.0
    flat = {"a": 2.5, "b": 0.0}  # fp16 never improves and sits above the target
    assert k_at(bf, flat, 100_000) == math.inf


def test_k_depends_on_horizon_when_slopes_differ():
    bf = fit_log_curve(_curve(3.0, 0.15, TOK))
    f16 = fit_log_curve(_curve(3.0, 0.12, TOK))  # fp16 learns more slowly: gap widens with run length
    assert k_at(bf, f16, 1e6) > k_at(bf, f16, 1e4) > 1.0


@pytest.mark.parametrize("s,k,expect", [
    (1.80, 1.5, True),    # 1.80 > 1.1 * 1.5 = 1.65
    (1.60, 1.5, False),   # speedup exceeds k but not the BF16 bias
    (1.50, 1.5, False),   # wall-clock tie -> BF16
    (1.15, 1.0, True),    # equal sample efficiency, real speedup
    (1.05, 1.0, False),
])
def test_choose_f16_rule(s, k, expect):
    bf = {"a": 3.0, "b": 0.15}
    f16 = {"a": 3.0 + 0.15 * math.log(k), "b": 0.15}  # constant multiplier k
    use, got_k = choose_f16(s, {"bf16": bf, "f16": f16, "horizon_tokens": 1e5}, margin=1.1)
    assert got_k == pytest.approx(k) and use is expect


def test_choose_f16_without_probe_keeps_bf16():
    assert choose_f16(1.9, None) == (False, None)


def test_eval_curve_uses_cumulative_tokens(tmp_path):
    log = tmp_path / "log.jsonl"
    rows = [{"eval_loss": 1.3, "step": 0}, {"step": 1, "tokens": 100}, {"step": 2, "tokens": 150},
            {"eval_loss": 1.0, "step": 2}, {"step": 3, "tokens": 50}, {"eval_loss": 0.9, "step": 3}]
    log.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    assert eval_curve(log) == [(250, 1.0), (300, 0.9)]
