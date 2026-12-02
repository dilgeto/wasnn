#!/usr/bin/env python3
"""
Summarises the CSV printed by `wann_car_noise` (see apps/README.md): one row per
(seed, chip, read, t_inference) with the reward averaged over alg_nReps
episodes. This script runs no binary and simulates nothing — it only aggregates
already computed rows.

Groups by (mode, noise_model, weight, t_inference, prog_noise_scale,
read_noise_scale, drift_scale) and reports,
for reward_shaped and reward_original, TWO levels of variance separately
(not a single mixed one):

  - between-chips (`*_between_chip_std`): how much the average reward changes from
    one chip to the average of another — "programming/D2D bad luck", what
    a manufacturer asking about yield performance would care about.
  - within-chip (`*_within_chip_std`): how much the reward varies between
    repeated reads of the SAME chip (same programming/D2D/
    drift draw) — pure read noise + policy variability. It stays
    NaN if the CSV was run with `--reads-per-chip 1` (there is nowhere to
    get it from).

In addition: bootstrap confidence intervals of the mean (resampling at the
CHIP level, not the row level — a repeated read of the same chip is not an
independent observation, resampling individual rows would underestimate the
real uncertainty) and 10/50/90 percentiles of the per-chip averages, to
plot a percentile band instead of assuming normality.

If the same file (or one of those passed) has rows with
noise_model == "none" for the same (mode, weight), it uses them as a baseline and
adds delta_mean / delta_pct with respect to that noise-free baseline.

Usage:
  python wann_snn/scripts/summarize_car_noise.py --csv log/car_noise_pcm.csv
  python wann_snn/scripts/summarize_car_noise.py --csv log/car_noise_none.csv log/car_noise_pcm.csv \
      --out eval_results/car_noise_summary.csv
  python wann_snn/scripts/summarize_car_noise.py --csv log/car_noise_pcm.csv \
      --success-threshold 500   # adds frac_chips_above (over reward_shaped)
"""
from wasnn_paths import REPO as WASNN_REPO, SCRIPTS, WS, EVAL, ensure_workspace, sibling_workspace  # noqa: E402,F401
ensure_workspace()  # relative paths below are relative to runs/wann_snn/
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# CWD = workspace runs/wann_snn/ (see wasnn_paths.py); scripts are imported from this directory.
sys.path.insert(0, str(SCRIPTS))
from bootstrap_compare_lib import percentile_ci  # noqa: E402

GROUP_COLS = ["mode", "noise_model", "weight", "t_inference",
              "prog_noise_scale", "read_noise_scale", "drift_scale"]
REWARD_COLS = ["reward_shaped", "reward_original"]
CHIP_COLS = ["seed", "chip"]  # identity of a chip instance: (seed,chip)


def load_rows(csv_paths: list[str]) -> pd.DataFrame:
    frames = []
    for p in csv_paths:
        if not Path(p).is_file():
            sys.exit(f"Error: does not exist: {p}")
        frames.append(pd.read_csv(p))
    df = pd.concat(frames, ignore_index=True)
    missing = set(GROUP_COLS + REWARD_COLS + CHIP_COLS) - set(df.columns)
    if missing:
        sys.exit(
            f"Error: the CSV does not have the expected columns of wann_car_noise "
            f"(missing: {sorted(missing)}). Is it an old CSV? Regenerate it "
            f"with the current binary."
        )
    return df


def bootstrap_mean_ci(chip_means: np.ndarray, n_resamples: int,
                       rng: np.random.Generator, ci: float = 0.95) -> tuple[float, float]:
    """Percentile CI of the mean, resampling CHIPS (not rows) with
    replacement — it respects that several reads of the same chip are not
    independent of each other."""
    n = len(chip_means)
    if n < 2:
        return float("nan"), float("nan")
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = chip_means[idx].mean(axis=1)
    return percentile_ci(boot_means, ci=ci)


def summarize(df: pd.DataFrame, n_resamples: int = 10000, bootstrap_seed: int = 0,
              success_threshold: float | None = None) -> pd.DataFrame:
    rows = []
    baseline = df[df["noise_model"] == "none"]
    rng = np.random.default_rng(bootstrap_seed)

    for keys, group in df.groupby(GROUP_COLS, dropna=False):
        mode, noise_model, weight, t_inference, prog_scale, read_scale, drift_scale = keys
        row = {
            "mode": mode, "noise_model": noise_model,
            "weight": weight, "t_inference": t_inference,
            "prog_noise_scale": prog_scale, "read_noise_scale": read_scale,
            "drift_scale": drift_scale,
            "n": len(group),
        }
        per_chip_groups = group.groupby(CHIP_COLS)
        row["n_chips"] = per_chip_groups.ngroups
        row["reads_per_chip"] = len(group) / per_chip_groups.ngroups

        for col in REWARD_COLS:
            # "Full row" level (what already existed) — kept so as not to
            # break plot_car_noise.py / plot_car_noise_time.py.
            mean = group[col].mean()
            std = group[col].std(ddof=1) if len(group) > 1 else float("nan")
            sem = std / (len(group) ** 0.5) if len(group) > 1 else float("nan")
            row[f"{col}_mean"] = mean
            row[f"{col}_std"] = std
            row[f"{col}_sem"] = sem

            # Two levels of variance, per chip.
            per_chip_mean = per_chip_groups[col].mean()  # one row per (seed,chip)
            per_chip_std = per_chip_groups[col].std(ddof=1)  # NaN if that chip had only 1 read

            row[f"{col}_between_chip_std"] = (
                per_chip_mean.std(ddof=1) if len(per_chip_mean) > 1 else float("nan")
            )
            row[f"{col}_within_chip_std"] = per_chip_std.mean(skipna=True)

            p10, p50, p90 = per_chip_mean.quantile([0.10, 0.50, 0.90])
            row[f"{col}_p10"] = p10
            row[f"{col}_p50"] = p50
            row[f"{col}_p90"] = p90

            ci_lo, ci_hi = bootstrap_mean_ci(per_chip_mean.to_numpy(), n_resamples, rng)
            row[f"{col}_ci_lo"] = ci_lo
            row[f"{col}_ci_hi"] = ci_hi

            if success_threshold is not None:
                row[f"{col}_frac_chips_above_{success_threshold:g}"] = float(
                    (per_chip_mean >= success_threshold).mean())

            if noise_model != "none":
                base = baseline[(baseline["mode"] == mode) & (baseline["weight"] == weight)]
                if not base.empty:
                    base_mean = base[col].mean()
                    row[f"{col}_delta_mean"] = mean - base_mean
                    row[f"{col}_delta_pct"] = (
                        (mean - base_mean) / base_mean * 100.0 if base_mean != 0 else float("nan")
                    )
        rows.append(row)

    out = pd.DataFrame(rows).sort_values(GROUP_COLS).reset_index(drop=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", nargs="+", required=True,
                     help="one or more CSVs of wann_car_noise (concatenated)")
    ap.add_argument("--out", default=None,
                     help="if given, also saves the summary to this CSV")
    ap.add_argument("--resamples", type=int, default=10000,
                     help="bootstrap resamples of the mean (default: 10000)")
    ap.add_argument("--bootstrap-seed", type=int, default=0)
    ap.add_argument("--success-threshold", type=float, default=None,
                     help="if given, adds frac_chips_above_<threshold> (over reward_shaped and "
                          "reward_original) — fraction of chips whose average ends up above")
    args = ap.parse_args()

    df = load_rows(args.csv)
    summary = summarize(df, n_resamples=args.resamples, bootstrap_seed=args.bootstrap_seed,
                        success_threshold=args.success_threshold)

    with pd.option_context("display.max_rows", None, "display.max_columns", None,
                            "display.width", 200):
        print(summary.to_string(index=False))

    if args.out:
        summary.to_csv(args.out, index=False)
        print(f"\nGuardado en {args.out}")


if __name__ == "__main__":
    main()
