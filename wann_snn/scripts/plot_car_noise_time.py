#!/usr/bin/env python3
"""
Plots how the reward changes with the TIME elapsed since
programming (--t-inference), at a fixed noise intensity (--noise-scale does not
vary between points — 1.0 by default, the IBM/literature fit). It is the
other possible slice of the wann_car_noise sweep, complementary to
plot_car_noise.py (which fixes t_inference and varies --noise-scale).

The "simple" model (DeviceModel/NoisyCrossbar) is left out on purpose: it
has no drift term at all — its read_weights() ignores t_inference
completely — so a time sweep would give it a flat line with no
meaning (only the re-sampled read noise, unrelated to
time). PCM and ReRAM CMO/HfOx have continuous drift (any t_inference
works, although in ReRAM CMO/HfOx specifically t_inference=0 is a total
bypass: it returns the already programmed value unchanged, no drift and no read
noise — unlike PCM, where even at t=0 there is some baseline read
noise). ReRAM Wan2022 only has 3 measured instants, with no continuous law or
bypass — passing any other value raises an exception.

X axis on a symlog scale (linear near 0, log beyond linthresh) because
typical t_inference values go from 0 to ~10^6-10^7 seconds and "0" has no
logarithm. Plot text in English and publication style (large
fonts, dpi 300, colour-blind-safe palette) via plot_style.py.

Usage:
  python wann_snn/scripts/plot_car_noise_time.py \
      --csv log/car_ttfs_first_spike_time_sweep.csv \
      --out "graficos/Racing Car/car_ttfs_first_spike_time_robustness.png"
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

from summarize_car_noise import load_rows, summarize
from plot_style import (MODEL_COLORS as COLORS, MODEL_LABELS as LABELS,
                        TIME_TICK_LABELS as TIME_TICKS, setup_publication_style)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", nargs="+", required=True,
                     help="one or more raw CSVs of wann_car_noise (concatenated)")
    ap.add_argument("--out", required=True, help="path of the output PNG")
    ap.add_argument("--reward", choices=["shaped", "original"], default="shaped")
    ap.add_argument("--title", default="Reward vs. time since programming")
    ap.add_argument("--show", action="store_true",
                     help="in addition to saving, open an interactive window")
    args = ap.parse_args()

    setup_publication_style()
    df = load_rows(args.csv)
    df = df[df["noise_model"] != "simple"]
    if df.empty:
        sys.exit("Error: no rows left after excluding noise_model=simple "
                  "(did the CSV only have that model?).")

    summary = summarize(df)
    col = f"reward_{args.reward}"

    fig, ax = plt.subplots(figsize=(8, 5.5))
    used_ticks = set()
    for model, group in summary.groupby("noise_model"):
        group = group.sort_values("t_inference")
        color = COLORS.get(model)
        label = LABELS.get(model, model)
        ax.plot(group["t_inference"], group[f"{col}_mean"], "-o", color=color,
                linewidth=2, markersize=6, label=label)
        ax.fill_between(group["t_inference"],
                         group[f"{col}_mean"] - group[f"{col}_std"],
                         group[f"{col}_mean"] + group[f"{col}_std"],
                         color=color, alpha=0.15, linewidth=0)
        used_ticks.update(group["t_inference"].tolist())

    LINTHRESH = 60
    ax.set_xscale("symlog", linthresh=LINTHRESH)

    # Merges ticks that fall at a distance smaller than linthresh (e.g. PCM's t=0 and
    # ReRAM's t=1s): at this scale they are indistinguishable on screen and
    # two labels so close together just overlap. One per group is kept
    # (preference: the value with a known label in TIME_TICKS, otherwise the
    # smallest).
    sorted_ticks = sorted(used_ticks)
    groups, current = [], [sorted_ticks[0]]
    for t in sorted_ticks[1:]:
        if t - current[-1] < LINTHRESH:
            current.append(t)
        else:
            groups.append(current)
            current = [t]
    groups.append(current)

    ticks, labels = [], []
    for g in groups:
        rep = next((t for t in g if t in TIME_TICKS), g[0])
        ticks.append(rep)
        labels.append(TIME_TICKS.get(rep, str(rep)))
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels)
    # "1 day"/"2 days" end up only 0.3 decades apart (86400 vs
    # 172800s) and their texts collide horizontally without this.
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    ax.set_xlabel("Time since programming")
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
