"""Training and validation curves of the baseline (frozen encoder) and the end-to-end run (decoder from scratch,
encoder fine-tuned), epoch by epoch, whole history on a log scale.
Training loss = MSE(pressure) + MSE(wall shear stress) in normalized units, as optimized; validation = the same
100 validation cars for both runs, per-car relative L2 averaged.

Usage (TripoSG conda env):
  python -I plot_training.py <baseline_run_dir> <finetune_run_dir> <out.png>
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BASE_C, FT_C = "#257de0", "#f47230"


def read(run_dir):
    rows = list(csv.DictReader(open(os.path.join(run_dir, "metrics.csv"))))
    num = lambda v: float(v) if v not in ("", None) else None
    return [{k: num(v) for k, v in r.items()} for r in rows]


def main(base_dir, ft_dir, out):
    base, ft = read(base_dir), read(ft_dir)
    for r in base + ft:
        r["x"] = r["epoch"]
    loss = lambda r: None if r["loss_pressure"] is None else r["loss_pressure"] + r["loss_wss"]
    panels = [("Training loss (pressure + WSS MSE, normalized)", loss, False, [0.1, 0.2, 0.5, 1]),
              ("Validation pressure error, relative L2 (%)", lambda r: r["rel_l2_pressure"] * 100, True, [15, 20, 25, 30, 35]),
              ("Validation WSS error, relative L2 (%)", lambda r: r["rel_l2_wss"] * 100, True, [22, 25, 30, 40, 50])]

    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9.5, "axes.edgecolor": INK2, "text.color": INK,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), dpi=150)
    for ax, (title, f, is_pct, ticks) in zip(axes, panels):
        for runs, color, name in ((base, BASE_C, "Baseline: frozen TripoSG encoder"),
                                  (ft, FT_C, "Fine-tuned encoder + decoder from scratch")):
            pts = [(r["x"], f(r)) for r in runs if f(r) is not None]
            if pts:
                xs, ys = zip(*pts)
                ax.plot(xs, ys, color=color, linewidth=2, label=name)
        ax.set_yscale("log")
        ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_title(title, loc="left", fontsize=10.5, color=INK, pad=8)
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(length=0)
        ax.set_xlabel("epoch", fontsize=9)
    axes[0].legend(frameon=False, fontsize=9, loc="upper right")
    fig.suptitle("Training curves: frozen TripoSG encoder vs. fine-tuned encoder", x=0.012, y=0.98, ha="left",
                 fontsize=14, fontweight="bold")
    fig.text(0.012, 0.02, "Validation: the same 100 validation cars for both runs. The fine-tuned run draws a new "
             "surface sample every step, so its training loss includes that noise.\nSame recipe otherwise (same "
             "learning-rate schedule for the decoder); the fine-tuned run was stopped at epoch 25 of 50.", fontsize=8.3, color=INK2)
    fig.subplots_adjust(left=0.05, right=0.97, top=0.82, bottom=0.17, wspace=0.22)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, facecolor="white")
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
