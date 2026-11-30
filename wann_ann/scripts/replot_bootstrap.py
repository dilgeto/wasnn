#!/usr/bin/env python3
"""
replot_bootstrap.py — regenerate the bootstrap figures (English, publication style, PNG + PDF)
from the CSV files already saved by the bootstrap_compare_*.py scripts. Nothing is evaluated or
resampled again: rewards.csv, bootstrap_samples.csv and ci_results.csv are read as they are.

Usage:
  python wann_ann/scripts/replot_bootstrap.py                    # every result directory
  python wann_ann/scripts/replot_bootstrap.py --dir bootstrap_results/car
"""
from wasnn_paths import REPO as WASNN_REPO, SCRIPTS, WS, EVAL, ensure_workspace, sibling_workspace  # noqa: E402,F401
ensure_workspace()  # relative paths below are relative to runs/wann_ann/
import argparse
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bootstrap_compare_lib import make_plots, make_single_plot

# result directory (relative to bootstrap_results/) -> label of the "baseline"/second agent
BASELINE_LABEL = {"car": "PPO", "acrobot": "DQN", "disc_mc": "PPO"}


def replot(d: Path) -> None:
    rewards = pd.read_csv(d / "rewards.csv")
    ci = pd.read_csv(d / "ci_results.csv").iloc[0]
    boot = pd.read_csv(d / "bootstrap_samples.csv")
    pngs = sorted(d.glob("*.png"))
    if not pngs:
        print(f"[skip] {d}: no existing figure to take the file name from")
        return
    out = pngs[0]
    agents = list(dict.fromkeys(rewards["agent"]))
    first = rewards.loc[rewards["agent"] == agents[0], "reward"].to_numpy()

    if len(agents) == 1:
        make_single_plot(first, boot["boot_mean_wann"].to_numpy(), float(ci["ci_lo"]),
                         float(ci["ci_hi"]), float(ci["ci_level"]), out, "WANN")
    else:
        second = rewards.loc[rewards["agent"] == agents[1], "reward"].to_numpy()
        if agents[0] == "wann_snn":
            labels = ("WANN+SNN", "WANN")
        else:
            labels = ("WANN", BASELINE_LABEL.get(d.name, "Baseline"))
        make_plots(first, second, boot["boot_ratio_pct_signed"].to_numpy(),
                   float(ci["ratio_signed_ci_lo_pct"]), float(ci["ratio_signed_ci_hi_pct"]),
                   float(ci["ci_level"]), out, None, ann_label=labels[1], wann_label=labels[0])
    print(f"Saved: {out} (+ .pdf)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", action="append", default=None,
                    help="Result directory (repeatable; default: all under bootstrap_results/)")
    args = ap.parse_args()
    dirs = [Path(x) for x in args.dir] if args.dir else \
        sorted(p.parent for p in (WS / "bootstrap_results").rglob("ci_results.csv"))
    for d in dirs:
        replot(d)


if __name__ == "__main__":
    main()
