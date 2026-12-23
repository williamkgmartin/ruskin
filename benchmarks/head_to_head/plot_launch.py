#!/usr/bin/env python3
"""Launch-post plots for the head-to-heads (Colab L4, ChemProt): up to two sets of three, 1600x900 @2x PNG + SVG.

  python plot_launch.py {q4,q8} RESULTS_DIR OUT_DIR
RESULTS_DIR/<run>/{t0,log.jsonl,snap_times.json} and RESULTS_DIR/score_<bits>_s<seed>.json, runs <bits>_<engine>_s<seed>.

* Wall clock is real elapsed time since the process started: model load, kernel compilation, every training step and
  the adapter saves (snapshot file times minus t0). No held-out evaluation runs during training on either engine.
* Every adapter is scored afterwards by one evaluator on the same rows and the same GGUF weights.
* Lines are the mean over seeds, bands the lowest and highest seed.
"""
import json
import sys
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PANEL, BORDER, INK, INK2, BASE = "#FFFFFF", "#E2E8F0", "#0F172A", "#475569", "#94A3B8"
ENG = {  # label, line and text color, marker, dash, width
    "standard": ("Ruskin standard", "#2E7D4F", "o", "-", 3.2),
    "fast": ("Ruskin fast", "#C98A1B", "^", (0, (5, 2)), 2.4),
    "unsloth": ("Unsloth", "#64748B", "s", "-", 2.4),
}
SETS = {"with_fast": ("standard", "fast", "unsloth"), "standard_only": ("standard", "unsloth")}
plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "svg.fonttype": "path", "font.size": 15})


def load(root: Path, q: str):
    runs, base = {}, []
    for f in sorted(root.glob(f"score_{q}_s*.json")):
        sc, s = json.loads(f.read_text()), int(f.stem.rsplit("_s", 1)[1])
        n_rows = sc["n"]
        base.append(sc["losses"]["base"])
        for e in ENG:
            name = f"{q}_{e}_s{s}"
            pts = {int(k.split("@")[1]): v for k, v in sc["losses"].items() if k.startswith(name + "@")}
            if not pts:
                continue
            d = root / name
            t0 = float((d / "t0").read_text())
            snap = {int(k): v for k, v in json.loads((d / "snap_times.json").read_text()).items()}
            st = [json.loads(x) for x in (d / "log.jsonl").read_text().splitlines() if x.strip()]
            st = {int(r["step"]): r for r in st if "step_s" in r and "tokens" in r}
            first = min(pts)
            start = snap[first] - sum(st[k]["step_s"] for k in range(1, first + 1)) - t0
            runs.setdefault(e, {})[s] = {
                "start": start / 60, "min": {k: (snap[k] - t0) / 60 for k in pts},
                "tokens": [st[k]["tokens"] for k in sorted(st)],
                "loss": {k: v["eval_loss"] for k, v in pts.items()}, "acc": {k: 100 * v["eval_exact"] for k, v in pts.items()}}
    if not runs:
        raise SystemExit(f"no scored runs in {root}")
    seeds = {tuple(sorted(r)) for r in runs.values()}
    if len(seeds) != 1:
        raise SystemExit(f"engines have different seeds: { {e: sorted(r) for e, r in runs.items()} }")
    for s in seeds.copy().pop():  # the per-step chart is only valid when every engine saw the same tokens each step
        if len({tuple(r[s]["tokens"]) for r in runs.values()}) != 1:
            raise SystemExit(f"token counts per step differ between engines for seed {s}")
    return runs, {"loss": mean(b["eval_loss"] for b in base), "acc": 100 * mean(b["eval_exact"] for b in base)}, n_rows


def curve(runs, y, x):
    seeds, ks = list(runs.values()), sorted(next(iter(runs.values()))[y])
    xs = [mean(r["min"][k] for r in seeds) if x == "min" else k for k in ks]
    ys = [[r[y][k] for r in seeds] for k in ks]
    return xs, [mean(v) for v in ys], [min(v) for v in ys], [max(v) for v in ys]


def draw(ax, runs, base, engines, y, x, scale=1.0, legend=True):
    """One chart on ``ax``: mean line, band from lowest to highest seed, base model as a dotted line, final values."""
    ends = []
    for e in sorted(engines, key=lambda e: e == "standard"):  # Ruskin is drawn on top
        label, c, mk, ls, lw = ENG[e]
        label = "Ruskin" if e == "standard" and "fast" not in engines else label
        xs, m, lo, hi = curve(runs[e], y, x)
        x0 = [0, mean(r["start"] for r in runs[e].values())] if x == "min" else [0]
        X, pad = x0 + xs, [base[y]] * len(x0)
        ax.fill_between(X, pad + lo, pad + hi, color=c, alpha=0.13, lw=0, zorder=2)
        ax.plot(X, pad + m, color=c, lw=lw * scale, ls=ls, zorder=4 if e == "standard" else 3, solid_capstyle="round")
        ax.plot(xs, m, mk, color=c, ms=9 * scale, mec=PANEL, mew=1.6 * scale, zorder=5, ls="none")
        ax.plot([], [], color=c, lw=lw * scale, ls=ls, marker=mk, ms=9 * scale, mec=PANEL, mew=1.4 * scale, label=label)
        ends.append((xs[-1], m[-1], hi[-1], lo[-1]))
    ax.axhline(base[y], color=BASE, lw=1.6 * scale, ls=(0, (1.5, 2.5)), zorder=1, label="Base model")
    ax.set_xlim(0, max(p[0] for p in ends) * 1.03)
    if x == "min":  # the curves end at different times, so each final value fits at its own last point
        for ex, ey, hi, lo in ends:
            up = y == "acc"
            ax.annotate(f"{ey:.1f}%" if up else f"{ey:.3f}", (ex, hi if up else lo), xytext=(0, (9 if up else -9) * scale),
                        textcoords="offset points", ha="center", va="bottom" if up else "top", color=INK, fontsize=15 * scale, weight="semibold", annotation_clip=False)
    ax.grid(axis="y", color=BORDER, lw=1)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors=INK2, length=0, pad=8 * scale, labelsize=15 * scale)
    if y == "acc":
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}%")
        ax.set_ylim(48, 90)
    else:
        ax.set_ylim(0, base[y] * 1.08)
    ax.set_xlabel("Wall-clock time (min)" if x == "min" else "Step", color=INK2, fontsize=15 * scale, labelpad=8 * scale)
    if legend:
        h = dict(zip(*reversed(ax.get_legend_handles_labels())))
        names = [("Ruskin" if e == "standard" and "fast" not in engines else ENG[e][0]) for e in engines] + ["Base model"]
        ax.legend([h[n] for n in names], names, loc="lower right" if y == "acc" else "upper right", frameon=False,
                  fontsize=15 * scale, labelcolor=INK, handlelength=2.4, borderaxespad=0.2,
                  bbox_to_anchor=(1, 0.12) if y == "acc" else (1, 0.9))


TITLES = {("acc", "min"): "Held-out accuracy vs. wall-clock time", ("loss", "min"): "Held-out loss vs. wall-clock time",
          ("loss", "step"): "Held-out loss vs. step"}


def plot(runs, base, engines, y, x, out):
    fig = plt.figure(figsize=(16, 9), facecolor=PANEL)
    ax = fig.add_axes((0.07, 0.12, 0.9, 0.75), facecolor="none")
    draw(ax, runs, base, engines, y, x, scale=1.25)
    fig.text(0.07, 0.935, TITLES[y, x], color=INK, fontsize=27, weight="bold", va="center")
    for ext in ("png", "svg"):
        fig.savefig(out.with_suffix("." + ext), dpi=200, facecolor=PANEL)
    plt.close(fig)


def main():
    q, root, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    runs, base, n = load(root, q)
    for s, eng in SETS.items():
        if any(e not in runs for e in eng):
            print("skipped", s)
            continue
        (out / s).mkdir(parents=True, exist_ok=True)
        for y, x, name in (("acc", "min", "accuracy_vs_time"), ("loss", "min", "loss_vs_time"), ("loss", "step", "loss_vs_step")):
            plot({e: runs[e] for e in eng}, base, eng, y, x, out / s / name)
    print(f"base: loss {base['loss']:.4f}, accuracy {base['acc']:.2f}%, n={n}")
    for e, r in runs.items():
        k = max(next(iter(r.values()))["loss"])
        print(e, {"minutes": [round(v["min"][k], 1) for v in r.values()], "start_min": [round(v["start"], 1) for v in r.values()],
                  "loss": [round(v["loss"][k], 4) for v in r.values()], "acc": [round(v["acc"][k], 2) for v in r.values()]})


if __name__ == "__main__":
    main()
