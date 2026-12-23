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
from matplotlib.patches import FancyBboxPatch  # noqa: E402

BG, PANEL, BORDER, INK, INK2, BASE = "#F8FAFC", "#FFFFFF", "#E2E8F0", "#0F172A", "#475569", "#94A3B8"
ENG = {  # label, line and text color, marker, dash, width
    "standard": ("Ruskin standard", "#D9481E", "o", "-", 3.2),
    "fast": ("Ruskin fast", "#0D9488", "^", (0, (5, 2)), 2.4),
    "unsloth": ("Unsloth", "#475569", "s", "-", 2.4),
}
BITS = {"q4": ("4-bit", "IQ4_XS"), "q8": ("8-bit", "Q8_0")}
UNSLOTH = "Unsloth: GitHub main, Dec 22 2026 (a0175ec), tuned with its own settings"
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


def plot(runs, base, n_rows, engines, y, x, out, q):
    n_seed = len(next(iter(runs.values())))
    fig = plt.figure(figsize=(16, 9), facecolor=BG)
    fig.patches.append(FancyBboxPatch((0.022, 0.075), 0.956, 0.735, boxstyle="round,pad=0,rounding_size=0.012",
                                      transform=fig.transFigure, fc=PANEL, ec=BORDER, lw=1.2, mutation_aspect=16 / 9, zorder=-1))
    ax = fig.add_axes((0.082, 0.185, 0.745, 0.585), facecolor="none")
    ends, last_step = [], 0
    for e in sorted(engines, key=lambda e: e == "standard"):  # standard is drawn on top
        label, c, mk, ls, lw = ENG[e]
        xs, m, lo, hi = curve(runs[e], y, x)
        x0 = [0, mean(r["start"] for r in runs[e].values())] if x == "min" else [0]
        X, pad = x0 + xs, [base[y]] * len(x0)
        ax.fill_between(X, pad + lo, pad + hi, color=c, alpha=0.13, lw=0, zorder=2)
        ax.plot(X, pad + m, color=c, lw=lw, ls=ls, zorder=4 if e == "standard" else 3, solid_capstyle="round")
        ax.plot(xs, m, mk, color=c, ms=10, mec=PANEL, mew=1.8, zorder=5, ls="none")
        ax.plot([], [], color=c, lw=lw, ls=ls, marker=mk, ms=9, mec=PANEL, mew=1.4, label=label)
        ends.append([xs[-1], m[-1], label, c, mk])
        last_step = max(runs[e][next(iter(runs[e]))][y])
    ax.axhline(base[y], color=BASE, lw=1.6, ls=(0, (1.5, 2.5)), zorder=1)
    unit = (lambda v: f"{v:.1f}%") if y == "acc" else (lambda v: f"{v:.3f}")
    xmax = max(p[0] for p in ends)
    ax.set_xlim(0, xmax * 1.012)
    ax.annotate(f"Base model {unit(base[y])}", (xmax, base[y]), xytext=(0, -9 if y == "loss" else 9),
                textcoords="offset points", ha="right", va="top" if y == "loss" else "bottom", color=INK2, fontsize=14)
    ylo, yhi = ax.get_ylim()
    if y == "loss":
        ax.set_ylim(max(0, ylo - 0.02 * (yhi - ylo)), yhi)
    # end labels sit in the right margin, spread so they never overlap
    ylo, yhi = ax.get_ylim()
    gap, ends = 0.105 * (yhi - ylo), sorted(ends, key=lambda p: p[1])
    ty = [p[1] for p in ends]
    for i in range(1, len(ty)):
        ty[i] = max(ty[i], ty[i - 1] + gap)
    shift = max(0, ty[-1] - (yhi - gap / 2))
    shift = shift if shift else min(0, ty[0] - (ylo + gap / 2))
    for (ex, ey, label, c, mk), t in zip(ends, [v - shift for v in ty]):
        if ex > 0.97 * xmax:  # curves that stop earlier are matched by the color and marker of the swatch
            ax.annotate("", (ex, ey), xytext=(xmax * 1.026, t), arrowprops=dict(arrowstyle="-", color=c, lw=1.1, alpha=0.6,
                        shrinkA=0, shrinkB=7), annotation_clip=False)
        ax.plot([xmax * 1.036], [t + 0.021 * (yhi - ylo)], mk, color=c, ms=9, clip_on=False)
        ax.text(xmax * 1.052, t, label, color=INK, fontsize=15.5, weight="semibold", va="bottom", clip_on=False)
        ax.text(xmax * 1.052, t, unit(ey) + (f" at {ex:.0f} min" if x == "min" else ""), color=INK2, fontsize=13.5,
                va="top", clip_on=False)
    ax.grid(axis="y", color=BORDER, lw=1)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors=INK2, length=0, pad=9, labelsize=14.5)
    if y == "acc":
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}%")
    ax.set_xlabel("Wall-clock time in minutes, including model load and warm-up" if x == "min" else
                  "Training step (every engine sees the same examples at each step)", color=INK2, fontsize=15, labelpad=11)
    h = dict(zip(*reversed(ax.get_legend_handles_labels())))
    names = [ENG[e][0] for e in engines]
    ax.legend([h[n] for n in names], names, loc="lower right" if y == "acc" else "upper right", frameon=False, fontsize=14.5, labelcolor=INK,
              handlelength=2.6, borderaxespad=0.4, bbox_to_anchor=(1, 0.15) if y == "acc" else (1, 0.86))
    title = {("acc", "min"): "Held-out accuracy vs. wall-clock time", ("loss", "min"): "Held-out loss vs. wall-clock time",
             ("loss", "step"): "Held-out loss per training step"}[y, x]
    fig.text(0.026, 0.927, title, color=INK, fontsize=30, weight="bold", va="center")
    sub = f"Fine-tuning Qwen4-35B-A3B in {BITS[q][0]} on a Colab L4 (22 GB)"
    if x == "min" and "unsloth" in runs:
        f = lambda e: mean(max(r["min"].values()) for r in runs[e].values())  # noqa: E731
        tr, tu = f("standard"), f("unsloth")
        sub += f"  ·  the same {last_step} steps take {tr:.0f} min with Ruskin standard, {tu:.0f} min with Unsloth"
    fig.text(0.026, 0.858, sub, color=INK2, fontsize=17, va="center")
    fig.text(0.026, 0.038, f"ChemProt relation classification, {n_rows:,} held-out examples. Line: mean of {n_seed} seed{'s' * (n_seed > 1)}, band: "
             "lowest to highest.\nLoRA rank 16. All engines train on the same "
             f"{BITS[q][1]} GGUF. {UNSLOTH}.", color=INK2, fontsize=12.5, va="center", linespacing=1.45)
    for ext in ("png", "svg"):
        fig.savefig(out.with_suffix("." + ext), dpi=200, facecolor=BG)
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
            plot({e: runs[e] for e in eng}, base, n, eng, y, x, out / s / name, q)
    print(f"base: loss {base['loss']:.4f}, accuracy {base['acc']:.2f}%, n={n}")
    for e, r in runs.items():
        k = max(next(iter(r.values()))["loss"])
        print(e, {"minutes": [round(v["min"][k], 1) for v in r.values()], "start_min": [round(v["start"], 1) for v in r.values()],
                  "loss": [round(v["loss"][k], 4) for v in r.values()], "acc": [round(v["acc"][k], 2) for v in r.values()]})


if __name__ == "__main__":
    main()
