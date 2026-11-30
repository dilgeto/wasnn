#!/usr/bin/env python3
"""
Macro-figure of the training curves of ALL seeds, one row per task, one column per method
(WANN with classic ANN | WANN+SNN). Each panel overlays the "best so far" fitness of the 11
Phase-3 seeds of the configuration (rank) that won the bootstrap comparison; the seed that
was actually used in the bootstrap is highlighted.

Reads log/full_p3_<run_key>/rank<NN>_seed<NN>_stats.out (this repo for WANN, ../wann-cpp for WANN+SNN).
Writes <out>.png (300 dpi) and <out>.pdf.

Usage:
    python graph_seeds.py
    python graph_seeds.py --out graficos/seeds_macrofigure --wann-cpp ../wann-cpp
"""
from wasnn_paths import REPO as WASNN_REPO, SCRIPTS, WS, EVAL, ensure_workspace, sibling_workspace  # noqa: E402,F401
ensure_workspace()  # relative paths below are relative to runs/wann_ann/
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

HERE = str(WS)

# task -> (row title, (WANN run_key, rank, bootstrap seed), (WANN+SNN run_key, rank, bootstrap seed))
TASKS = [
    ("Acrobot",      ("acrobot", 2, 7),  ("acrobot_small_first_spike", 1, 1)),
    ("Racing Car",   ("car", 2, 7),      ("car_ttfs_first_spike_discrete", 0, 6)),
    ("Mountain Car", ("disc_mc", 0, 2),  ("disc_mc_small_rate_argmax_discrete", 1, 6)),
]
N_SEEDS = 11
COL_FITTOP = 3                      # stats.out: evals, fitMed, fitMax, fitTop(best so far), fitPeak, ...
C_WANN, C_SNN = "#0072B2", "#D55E00"   # same colours as the bootstrap figures

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--wann-cpp", default=str(sibling_workspace("wann_snn")), dest="wann_cpp",
                help="Root of the WANN+SNN repository (default: ../wann-cpp)")
ap.add_argument("--out", default=os.path.join(HERE, "graficos", "seeds_macrofigure"),
                help="Output path without extension")
args = ap.parse_args()

_serif = next((f for f in ("Times New Roman", "Liberation Serif", "DejaVu Serif")
               if any(f == x.name for x in font_manager.fontManager.ttflist)), "serif")
plt.rcParams.update({
    "font.family": "serif", "font.serif": [_serif], "mathtext.fontset": "stix",
    "font.size": 9, "axes.labelsize": 10, "axes.titlesize": 10, "axes.titleweight": "normal",
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "axes.linewidth": 0.8,
    "grid.linewidth": 0.5, "legend.frameon": True, "legend.framealpha": 0.9, "legend.edgecolor": "0.8",
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def load_seeds(root, run_key, rank):
    d = os.path.join(root, "log", f"full_p3_{run_key}")
    curves = {}
    for s in range(N_SEEDS):
        f = os.path.join(d, f"rank{rank:02d}_seed{s:02d}_stats.out")
        if not os.path.exists(f):
            raise SystemExit(f"Not found: {f}")
        curves[s] = np.atleast_2d(np.loadtxt(f, delimiter=","))[:, COL_FITTOP]
    return curves


fig, axes = plt.subplots(len(TASKS), 2, figsize=(7.2, 2.5 * len(TASKS)), sharey="row")
for r, (title, wann, snn) in enumerate(TASKS):
    for c, ((run_key, rank, best_seed), root, color, name) in enumerate(
            ((wann, os.path.join(HERE), C_WANN, "WANN"),
             (snn, args.wann_cpp, C_SNN, "WANN+SNN"))):
        ax = axes[r, c]
        curves = load_seeds(root, run_key, rank)
        for s, y in curves.items():
            if s != best_seed:
                ax.plot(np.arange(len(y)), y, color=color, alpha=0.35, linewidth=0.9)
        y = curves[best_seed]
        ax.plot(np.arange(len(y)), y, color=color, linewidth=1.8, zorder=3)
        ax.plot([], [], color=color, alpha=0.35, linewidth=0.9, label=f"Other seeds ($n$ = {N_SEEDS - 1})")
        ax.plot([], [], color=color, linewidth=1.8, label=f"Bootstrap seed ({best_seed})")
        ax.set_title(f"{title} — {name}")
        ax.set_xlabel("Generation")
        if c == 0:
            ax.set_ylabel("Best fitness so far")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right")
    # the first generations (e.g. -500 in Acrobot) would flatten the rest of the curve
    lo = min(np.percentile(np.concatenate([v[min(5, len(v) - 1):] for v in load_seeds(rt, k, rk).values()]), 1)
             for (k, rk, _), rt in ((wann, HERE), (snn, args.wann_cpp)))
    hi = max(np.max(np.concatenate(list(load_seeds(rt, k, rk).values())))
             for (k, rk, _), rt in ((wann, HERE), (snn, args.wann_cpp)))
    pad = 0.05 * (hi - lo)
    axes[r, 0].set_ylim(lo - pad, hi + pad)

for ax, tag in zip(axes.flat, "abcdefghijkl"):
    ax.text(-0.02, 1.04, f"({tag})", transform=ax.transAxes, fontsize=11, fontweight="bold",
            ha="right", va="bottom")
fig.tight_layout()
os.makedirs(os.path.dirname(args.out), exist_ok=True)
fig.savefig(args.out + ".png")
fig.savefig(args.out + ".pdf")
print(f"Saved: {args.out}.png (+ .pdf)")
