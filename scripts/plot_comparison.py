"""Bar chart: pressure accuracy and prediction time per car, our model against published DrivAerNet++ models.

Other models come from one source with one protocol and one GPU: CarBench (arXiv 2512.07847v3), Table 1,
DrivAerNet++ test set (1,154 cars), pressure relative L2 on 10k points per car, mean latency at batch size 1
on an NVIDIA A100-SXM4-80GB. Ours: test_results.json (all vertices) and speed.json (benchmark_speed.py).

Usage (TripoSG conda env):
  python -I plot_comparison.py <run_dir> <out.png>
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# name: (pressure rel L2 %, latency ms), CarBench Table 1
CARBENCH = {
    "AB-UPT (authors' checkpoint)": (13.58, 30.65),
    "Transolver Large": (14.57, 28.41),
    "Transolver": (15.03, 29.84),
    "Transolver++": (15.73, 28.47),
    "TripNet": (16.23, 41.32),
    "PointTransformer": (19.09, 95.68),
    "RegDGCNN": (20.06, 231.98),
}
OURS = "Ours: TripoSG latents + decoder"
INK, INK2, GRID, OTHER = "#191919", "#666666", "#e6e6e6", "#bdbdbd"
BLUE = "#257de0"


def main(run_dir, out):
    res = json.load(open(os.path.join(run_dir, "test_results.json")))
    sp = json.load(open(os.path.join(run_dir, "speed.json")))
    rows = sp["per_car"]
    net = np.median([(r["encode_s"] - r["encode_token_selection_s"]) + r["tokens_s"] + r["query_10k_s"] for r in rows]) * 1000
    sel = np.median([r["encode_token_selection_s"] for r in rows]) * 1000
    allv = np.median([(r["encode_s"] - r["encode_token_selection_s"]) + r["tokens_s"] + r["query_all_s"] for r in rows]) * 1000
    sample = sp["median"]["sample_s"] * 1000
    nverts = sp["median"]["vertices"]

    models = dict(CARBENCH)
    models[OURS] = (res["all"]["rel_l2_pressure"] * 100, net)
    names = sorted(models, key=lambda k: models[k][0])
    y = np.arange(len(names))[::-1]

    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "axes.edgecolor": INK2, "text.color": INK,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 5.6), dpi=150, sharey=True, gridspec_kw={"wspace": 0.08})
    h = 0.42
    for ax in (a1, a2):
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        for s in ("top", "right", "bottom"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="both", length=0)

    # accuracy
    for yi, n in zip(y, names):
        v = models[n][0]
        a1.barh(yi, v, height=h, color=BLUE if n == OURS else OTHER)
        a1.text(v + 0.25, yi, f"{v:.1f}%", va="center", fontsize=9.5, color=INK, fontweight="bold" if n == OURS else None)
    a1.set_yticks(y, names)
    for t in a1.get_yticklabels():
        if t.get_text() == OURS:
            t.set_fontweight("bold")
    a1.set_xlim(0, 23)
    a1.set_title("Pressure error, relative L2 (%), lower is better", loc="left", fontsize=11, color=INK, pad=10)

    # speed
    for yi, n in zip(y, names):
        v = models[n][1]
        a2.barh(yi, v, height=h, color=BLUE if n == OURS else OTHER)
        a2.text(v + 3, yi, f"{v:.0f} ms", va="center", fontsize=9.5, fontweight="bold" if n == OURS else None)
    a2.set_xlim(0, 260)
    a2.set_title("Prediction time per car, batch 1 (ms), lower is better", loc="left", fontsize=11, color=INK, pad=10)

    fig.suptitle("Accuracy and speed on DrivAerNet++ surface pressure, 1,154 unseen test cars", x=0.015, y=0.985,
                 ha="left", fontsize=14, fontweight="bold")
    notes = (
        "Other models: CarBench (arXiv 2512.07847), Table 1: pressure on 10k points per car, time on an NVIDIA A100-80GB. "
        "TripNet's time leaves out its per-shape triplane fitting.\n"
        f"Ours: pressure over all vertices of every test car; time of the network (encoder + decoder) for 10k points on an RTX 5080 "
        f"Laptop GPU (all {nverts / 1000:.0f}k vertices: {allv:.0f} ms).\nLeft out of our time: the encoder's token selection "
        f"({sel:.0f} ms with our plain-PyTorch farthest point sampling, a stand-in for the missing torch_cluster GPU kernel) and "
        f"{sample:.0f} ms surface sampling on the CPU.\n"
        "Wall shear stress, relative L2 (AB-UPT paper, all of DrivAerNet++): AB-UPT 21.5%, Transolver 21.7%, "
        f"ours {res['all']['rel_l2_wss'] * 100:.1f}%, GINO 23.7%. GPUs differ, so read times as orders of magnitude.")
    fig.text(0.015, 0.012, notes, fontsize=8.3, color=INK2, ha="left", va="bottom", linespacing=1.5)
    fig.subplots_adjust(left=0.2, right=0.985, top=0.86, bottom=0.235)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, facecolor="white")
    print("wrote", out, f"| ours: network {net:.1f} ms + token selection {sel:.1f} ms", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
