#!/usr/bin/env python3
"""
bootstrap_compare.py - Percentile bootstrap to compare the rewards
of your agent (output of `screening_full.py --mode phase3`, column
original_fitness of p3_validation.csv) against fixed scores published by
other works (ANN, Gymnasium).

No retraining is needed: it uses the N seeds you already ran in phase3.

"Reach at least X% of a benchmark" type target (--pct):
  The threshold is NOT computed by multiplying the score as is, because that
  reverses the meaning in negative-reward tasks (Mountain Car,
  Acrobot: closer to 0 = better). Instead:
      target = benchmark - (1 - pct) * abs(benchmark)
  With benchmark=350 (positive) and pct=0.9  -> target=315 (you need >=315).
  With benchmark=-110 (negative) and pct=0.9 -> target=-121 (you need >=-121,
  that is, up to 10% more penalty magnitude is allowed).

Usage:
  # Direct comparison against the exact reported score
  python wann_snn/scripts/bootstrap_compare.py \
      --csv screening_full/mountain_car_ttfs_rate_argmax/p3_validation.csv \
      --rank 0 --ann -110 --gym -100

  # Target: reach at least 90% of the stable-baselines3 score
  python wann_snn/scripts/bootstrap_compare.py \
      --csv screening_full/mountain_car_ttfs_rate_argmax/p3_validation.csv \
      --rank 0 --ann -110 --pct 0.9

  # Comparison with benchmark uncertainty (--ann-std and --ann-n from SB3,
  # e.g. evaluate_policy with n_eval_episodes=10 -> mean_reward, std_reward):
  # instead of treating the ANN as a constant, its sampling distribution
  # of the mean is simulated ~ Normal(mean_reward, std_reward/sqrt(n_eval_episodes))
  # and the difference (your_agent - ANN) is bootstrapped.
  python wann_snn/scripts/bootstrap_compare.py \
      --csv screening_full/mountain_car_ttfs_rate_argmax/p3_validation.csv \
      --rank 0 --ann -110 --ann-std 25 --ann-n 10
"""

from wasnn_paths import REPO as WASNN_REPO, SCRIPTS, WS, EVAL, ensure_workspace, sibling_workspace  # noqa: E402,F401
ensure_workspace()  # relative paths below are relative to runs/wann_snn/
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

# CWD = workspace runs/wann_snn/ (see wasnn_paths.py); scripts are imported from this directory.


def bootstrap_ci(samples, n_boot=10000, ci=0.95, rng=None):
    rng = rng or np.random.default_rng()
    samples = np.asarray(samples, dtype=float)
    boot_means = rng.choice(samples, size=(n_boot, len(samples)), replace=True).mean(axis=1)
    lo, hi = np.percentile(boot_means, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    return samples.mean(), lo, hi, boot_means


def p_value_vs_benchmark(boot_means, benchmark):
    p_below = np.mean(boot_means < benchmark)
    p_above = np.mean(boot_means > benchmark)
    return 2 * min(p_below, p_above)


def scaled_target(benchmark, pct):
    """Threshold 'at least pct% of the benchmark', sign-aware with respect to the
    reward (larger = always better, regardless of whether it is negative)."""
    return benchmark - (1 - pct) * abs(benchmark)


def diff_bootstrap(boot_means, bench_mean, bench_std, bench_n, rng):
    """Simulates the sampling distribution of the benchmark mean as
    Normal(bench_mean, SE) with SE = bench_std / sqrt(bench_n) (bench_std is
    the episode-to-episode dispersion, not the SE of the mean), and returns the
    bootstrap distribution of the difference (your_agent - benchmark)."""
    se_bench = bench_std / np.sqrt(bench_n)
    bench_boot_means = rng.normal(bench_mean, se_bench, size=len(boot_means))
    return boot_means - bench_boot_means, se_bench


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True, help="p3_validation.csv de screening_full.py")
    ap.add_argument("--rank", type=int, default=0, help="rank of the config (0 = best)")
    ap.add_argument("--col", default="original_fitness",
                     help="column to use as reward (default: original_fitness)")
    ap.add_argument("--ann", type=float, default=None, help="published score of the ANN benchmark (mean_reward)")
    ap.add_argument("--ann-std", type=float, default=None,
                     help="std_reward of the ANN (optional). If given together with --ann-n, "
                          "it propagates the benchmark's uncertainty instead of treating it as a constant")
    ap.add_argument("--ann-n", type=int, default=None,
                     help="n_eval_episodes used for --ann-std (required together with --ann-std)")
    ap.add_argument("--gym", type=float, default=None, help="published score of the Gymnasium benchmark (mean_reward)")
    ap.add_argument("--gym-std", type=float, default=None,
                     help="std_reward of the Gymnasium benchmark (optional, see --ann-std)")
    ap.add_argument("--gym-n", type=int, default=None,
                     help="n_eval_episodes used for --gym-std (required together with --gym-std)")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--ci", type=float, default=0.95)
    ap.add_argument("--pct", type=float, default=None,
                     help="if given (e.g. 0.9), instead of comparing against the "
                          "exact score it evaluates the target 'reach at least pct%% of the benchmark' "
                          "(sign-aware, see docstring)")
    ap.add_argument("--seed", type=int, default=0, help="seed of the bootstrap RNG (reproducibility)")
    args = ap.parse_args()

    if (args.ann_std is None) != (args.ann_n is None):
        raise SystemExit("--ann-std and --ann-n must be given together.")
    if (args.gym_std is None) != (args.gym_n is None):
        raise SystemExit("--gym-std and --gym-n must be given together.")

    df = pd.read_csv(args.csv)
    sub = df[df["rank"] == args.rank].dropna(subset=[args.col])
    samples = sub[args.col].values
    n = len(samples)
    if n < 2:
        raise SystemExit(f"Only {n} samples for rank {args.rank}; at least 2 are needed.")

    rng = np.random.default_rng(args.seed)
    mean, lo, hi, boot_means = bootstrap_ci(samples, n_boot=args.n_boot, ci=args.ci, rng=rng)

    print(f"n = {n} seeds | media = {mean:.2f} | IC{int(args.ci * 100)}% = [{lo:.2f}, {hi:.2f}]")

    # one-sided lower bound (percentile alpha), for the target check
    lo_one_sided = np.percentile(boot_means, (1 - args.ci) * 100)

    for name, bench, bench_std, bench_n in (
        ("ANN", args.ann, args.ann_std, args.ann_n),
        ("Gymnasium", args.gym, args.gym_std, args.gym_n),
    ):
        if bench is None:
            continue

        if args.pct is not None:
            if bench_std is not None:
                print(f"  [note] --{name.lower()}-std is ignored in --pct mode "
                      f"(the target uses the benchmark's point estimate).")
            target = scaled_target(bench, args.pct)
            reaches = lo_one_sided >= target
            estado = "SI" if reaches else "NO"
            # resulting alpha: one-sided significance level at which the
            # target sits just at the edge of the interval (lower = more confidence)
            alpha_result = np.mean(boot_means < target)
            print(f"  target >= {args.pct*100:.0f}% of {name} ({bench:.2f}) "
                  f"-> target={target:.2f}: {estado} is reached "
                  f"(one-sided {int(args.ci*100)}% lower bound = {lo_one_sided:.2f}, "
                  f"resulting alpha={alpha_result:.4f}, alpha<={1 - args.ci:.2f} is required)")
            continue

        if bench_std is not None:
            # Propagates the benchmark's uncertainty: simulates its sampling
            # distribution of the mean and bootstraps the difference (your_agent - benchmark).
            diffs, se_bench = diff_bootstrap(boot_means, bench, bench_std, bench_n, rng)
            diff_mean = mean - bench
            d_lo, d_hi = np.percentile(diffs, [(1 - args.ci) / 2 * 100, (1 + args.ci) / 2 * 100])
            p = 2 * min(np.mean(diffs < 0), np.mean(diffs > 0))
            inside = d_lo <= 0 <= d_hi
            if inside:
                verdict = "no significant difference"
            elif diff_mean > 0:
                verdict = "your agent EXCEEDS"
            else:
                verdict = "your agent BELOW"
            print(f"  vs {name} ({bench:.2f} ± SE={se_bench:.2f}, "
                  f"std={bench_std:.2f}, n={bench_n}): {verdict} "
                  f"(difference={diff_mean:.2f}, CI{int(args.ci*100)}%=[{d_lo:.2f}, {d_hi:.2f}], "
                  f"p={p:.4f}, 0 {'inside' if inside else 'outside'} the CI of the difference)")
            continue

        p = p_value_vs_benchmark(boot_means, bench)
        inside = lo <= bench <= hi
        if inside:
            verdict = "no significant difference"
        elif mean > bench:
            verdict = "your agent EXCEEDS"
        else:
            verdict = "your agent BELOW"
        print(f"  vs {name} ({bench:.2f}): {verdict} "
              f"(p={p:.4f}, benchmark {'inside' if inside else 'outside'} the CI)")


if __name__ == "__main__":
    main()
