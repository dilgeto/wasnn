#!/usr/bin/env python3
"""
Plots the memristor-noise robustness of a car network already swept with
wann_car_noise (see apps/README.md): mean reward ± standard deviation
across chips, as a function of one of the three intensity axes (--x-col:
prog_noise_scale by default, or read_noise_scale/drift_scale for a
run that ablated THAT specific mechanism — see --prog-noise-scale/
--read-noise-scale/--drift-scale of wann_car_noise), one line per
noise_model. To compare the three models in a common unit (not
noise_scale, which does not mean the same in each one) use
plot_car_noise_rmse.py instead.

Reuses summarize_car_noise.summarize() for the aggregation (same computation as
the text summary of that script), so a change there is reflected here without
duplicating the logic. Plot text in English and publication style
(large fonts, dpi 300, colour-blind-safe palette) via plot_style.py.

Usage:
  python wann_snn/scripts/plot_car_noise.py \
      --csv log/car_ttfs_first_spike_noise_sweep.csv \
      --out "graficos/Racing Car/car_ttfs_first_spike_noise_robustness.png"
"""
from wasnn_paths import REPO as WASNN_REPO, SCRIPTS, WS, EVAL, ensure_workspace, sibling_workspace  # noqa: E402,F401
ensure_workspace()  # relative paths below are relative to runs/wann_snn/
import argparse
import os
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))   # to import summarize_car_noise/plot_style

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from summarize_car_noise import load_rows, summarize
from plot_style import MODEL_COLORS as COLORS, MODEL_LABELS as LABELS, setup_publication_style

X_AXIS_LABELS = {
    "prog_noise_scale": "Programming noise scale (1.0 = IBM/literature default)",
    "read_noise_scale": "Read noise scale (1.0 = IBM/literature default)",
    "drift_scale": "Drift scale (1.0 = IBM/literature default)",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", nargs="+", required=True,
                     help="one or more raw CSVs of wann_car_noise (concatenated)")
    ap.add_argument("--out", required=True, help="path of the output PNG")
    ap.add_argument("--reward", choices=["shaped", "original"], default="shaped")
    ap.add_argument("--x-col", default="prog_noise_scale",
                     choices=["prog_noise_scale", "read_noise_scale", "drift_scale"],
                     help="which intensity axis to plot on X (default: prog_noise_scale)")
    ap.add_argument("--title", default="Reward vs. memristor noise intensity")
    ap.add_argument("--show", action="store_true",
                     help="in addition to saving, open an interactive window")
    args = ap.parse_args()

    setup_publication_style()
    df = load_rows(args.csv)
    summary = summarize(df)
    col = f"reward_{args.reward}"

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for model, group in summary.groupby("noise_model"):
        group = group.sort_values(args.x_col)
        color = COLORS.get(model)
        label = LABELS.get(model, model)
        ax.plot(group[args.x_col], group[f"{col}_mean"], "-o", color=color,
                linewidth=2, markersize=5, label=label)
        ax.fill_between(group[args.x_col],
                         group[f"{col}_mean"] - group[f"{col}_std"],
                         group[f"{col}_mean"] + group[f"{col}_std"],
                         color=color, alpha=0.15, linewidth=0)

    ax.set_xlabel(X_AXIS_LABELS[args.x_col])
    ax.set_ylabel(f"Mean episode reward ({args.reward})")
    ax.set_ylim(bottom=0)
    ax.legend()
    ax.set_title(args.title)
    fig.tight_layout()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    print(f"Saved: {out_path}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
