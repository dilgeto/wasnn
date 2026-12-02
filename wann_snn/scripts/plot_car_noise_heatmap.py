#!/usr/bin/env python3
"""
Heat map of noise scale × time since programming, for ONE noise model
(pcm, reram or reramcmo — "simple" does not depend on time, does not apply).
It shows interactions that two separate 1D curves (plot_car_noise.py,
plot_car_noise_time.py) cannot: for example, whether drift only starts to
matter when the programming noise is already high.

It needs a full-grid CSV (wann_car_noise run with the full list of
--t-inference at each --noise-scale value) — see
run_car_noise_sweeps.py --grid. Plot text in English and publication
style (large fonts, dpi 300) via plot_style.py — viridis is already
colour-blind safe, no need to change it.

Usage:
  python wann_snn/scripts/plot_car_noise_heatmap.py \
      --csv log/car_ttfs_first_spike_grid_sweep.csv --noise-model pcm \
      --out "graficos/Racing Car/car_ttfs_first_spike_heatmap_pcm.png"
"""
from wasnn_paths import REPO as WASNN_REPO, SCRIPTS, WS, EVAL, ensure_workspace, sibling_workspace  # noqa: E402,F401
ensure_workspace()  # relative paths below are relative to runs/wann_snn/
import argparse
import os
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from summarize_car_noise import load_rows, summarize
from plot_style import MODEL_LABELS as LABELS, TIME_TICK_LABELS as TIME_TICKS, setup_publication_style


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", nargs="+", required=True,
                     help="one or more raw CSVs of wann_car_noise with the full grid (concatenated)")
    ap.add_argument("--noise-model", required=True, choices=["pcm", "reram", "reramcmo"])
    ap.add_argument("--out", required=True, help="path of the output PNG")
    ap.add_argument("--reward", choices=["shaped", "original"], default="shaped")
    ap.add_argument("--weight", type=float, default=None,
                     help="if the CSV has several weights (--weight-indices), choose which one to plot; "
                          "by default it uses the first one it finds")
    ap.add_argument("--title", default=None)
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    setup_publication_style()
    df = load_rows(args.csv)
    df = df[df["noise_model"] == args.noise_model]
    if df.empty:
        sys.exit(f"Error: there are no rows with noise_model={args.noise_model} in the CSV.")

    weights = sorted(df["weight"].unique())
    weight = args.weight if args.weight is not None else weights[0]
    if len(weights) > 1 and args.weight is None:
        print(f"Warning: the CSV has several weights {weights}; plotting weight={weight} "
              f"(pass --weight to choose another)", file=sys.stderr)
    df = df[df["weight"] == weight]

    summary = summarize(df)
    col = f"reward_{args.reward}_mean"

    scales = sorted(summary["prog_noise_scale"].unique())
    times = sorted(summary["t_inference"].unique())
    grid = np.full((len(times), len(scales)), np.nan)
    for _, row in summary.iterrows():
        i = times.index(row["t_inference"])
        j = scales.index(row["prog_noise_scale"])
        grid[i, j] = row[col]

    fig, ax = plt.subplots(figsize=(8, 5.5))
    im = ax.pcolormesh(np.arange(len(scales) + 1), np.arange(len(times) + 1), grid,
                       cmap="viridis", shading="flat")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(f"Mean episode reward ({args.reward})")

    ax.set_xticks(np.arange(len(scales)) + 0.5)
    ax.set_xticklabels([f"{s:g}×" for s in scales])
    ax.set_yticks(np.arange(len(times)) + 0.5)
    ax.set_yticklabels([TIME_TICKS.get(t, f"{t:g}s") for t in times])
    ax.set_xlabel("Noise scale")
    ax.set_ylabel("Time since programming")

    label = LABELS[args.noise_model]
    ax.set_title(args.title or f"{label}: reward vs. noise scale and time")
    fig.tight_layout()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    print(f"Saved: {out_path}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
