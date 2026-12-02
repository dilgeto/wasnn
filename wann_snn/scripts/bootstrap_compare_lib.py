#!/usr/bin/env python3
"""
bootstrap_compare_lib.py — functions shared by the scripts
bootstrap_compare_{acrobot,mountain_car,...}.py: descriptive statistics,
UNPAIRED bootstrap (with and without sign adjustment), percentile confidence
intervals, plots, and saving of results to CSV.

Nothing is trained or evaluated here — each task script provides its own
eval_snn()/eval_ann() functions and calls run_comparison() with the reward
vectors already computed.
"""
from wasnn_paths import REPO as WASNN_REPO, SCRIPTS, WS, EVAL, ensure_workspace, sibling_workspace  # noqa: E402,F401
ensure_workspace()  # relative paths below are relative to runs/wann_snn/
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def describe(rewards: np.ndarray) -> dict:
    return {
        "n_episodes": len(rewards),
        "mean":       float(np.mean(rewards)),
        "std":        float(np.std(rewards, ddof=1)),
        "median":     float(np.median(rewards)),
        "min":        float(np.min(rewards)),
        "max":        float(np.max(rewards)),
    }


def bootstrap_unpaired(rewards_snn: np.ndarray, rewards_ann: np.ndarray,
                       n_resamples: int, rng: np.random.Generator):
    """UNPAIRED bootstrap: each side is resampled with replacement on its
    own (same size as its original sample), independently."""
    n_snn, n_ann = len(rewards_snn), len(rewards_ann)
    idx_snn = rng.integers(0, n_snn, size=(n_resamples, n_snn))
    idx_ann = rng.integers(0, n_ann, size=(n_resamples, n_ann))

    boot_mean_snn = rewards_snn[idx_snn].mean(axis=1)
    boot_mean_ann = rewards_ann[idx_ann].mean(axis=1)
    boot_diff  = boot_mean_snn - boot_mean_ann
    boot_ratio = boot_mean_snn / boot_mean_ann * 100.0
    return boot_mean_snn, boot_mean_ann, boot_diff, boot_ratio


def signed_performance_pct(snn_vals, ann_vals):
    """% of SNN performance relative to ANN, sign-aware: 100%
    when snn==ann, >100% when SNN is better (closer to 0 or larger),
    <100% when it is worse. Valid both for positive rewards (where it
    coincides exactly with the literal ratio 100*snn/ann, since
    abs(ann)==ann when ann>0) and negative ones (Acrobot/Mountain Car: more
    negative=worse), where the literal ratio 100*snn/ann is inverted in
    meaning. Same idea as scaled_target() in bootstrap_compare.py,
    applied to a ratio instead of a threshold."""
    return 100.0 * (1.0 + (snn_vals - ann_vals) / np.abs(ann_vals))


def percentile_ci(x: np.ndarray, ci: float = 0.95) -> tuple[float, float]:
    alpha = 1.0 - ci
    lo, hi = np.percentile(x, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


# Centralised font sizes — raise here if larger text is needed.
FONT_TITLE    = 15
FONT_LABEL    = 13
FONT_LEGEND   = 11
FONT_TICK     = 11
FONT_SUPTITLE = 18


def make_plots(rewards_snn: np.ndarray, rewards_ann: np.ndarray,
              boot_ratio_signed: np.ndarray, ci_lo: float, ci_hi: float, ci: float,
              out_path: Path, suptitle: str, ann_label: str = "ANN",
              snn_label: str = "SNN") -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))

    # Same bin range for both upper histograms, so the X axis
    # is aligned and the bars are directly comparable.
    combined_min = min(rewards_snn.min(), rewards_ann.min())
    combined_max = max(rewards_snn.max(), rewards_ann.max())
    shared_bins = np.linspace(combined_min, combined_max, 21)

    ax = axes[0, 0]
    ax.hist(rewards_snn, bins=shared_bins, color="#d62728", edgecolor="black", alpha=0.85,
            label=f"Individual episodes (n={len(rewards_snn)})")
    ax.set_title(f"Rewards {snn_label} (episodes)", fontsize=FONT_TITLE)
    ax.set_xlabel("Reward", fontsize=FONT_LABEL)
    ax.set_ylabel("Frequency", fontsize=FONT_LABEL)
    ax.axvline(rewards_snn.mean(), color="black", linestyle="--", linewidth=1,
               label=f"media={rewards_snn.mean():.2f}")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.35)
    ax.legend(fontsize=FONT_LEGEND, loc="upper left")

    ax = axes[0, 1]
    ax.hist(rewards_ann, bins=shared_bins, color="#4C72B0", edgecolor="black", alpha=0.85,
            label=f"Individual episodes (n={len(rewards_ann)})")
    ax.set_title(f"Rewards {ann_label} (episodes)", fontsize=FONT_TITLE)
    ax.set_xlabel("Reward", fontsize=FONT_LABEL)
    ax.set_ylabel("Frequency", fontsize=FONT_LABEL)
    ax.axvline(rewards_ann.mean(), color="black", linestyle="--", linewidth=1,
               label=f"media={rewards_ann.mean():.2f}")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.35)
    ax.legend(fontsize=FONT_LEGEND, loc="upper left")

    # Same X and Y axis in both upper histograms so that the
    # SNN vs ANN comparison is visually direct.
    shared_xlim = (combined_min, combined_max)
    shared_ylim = (0, max(axes[0, 0].get_ylim()[1], axes[0, 1].get_ylim()[1]))
    for ax in (axes[0, 0], axes[0, 1]):
        ax.set_xlim(shared_xlim)
        ax.set_ylim(shared_ylim)

    ax = axes[1, 0]
    ax.hist(boot_ratio_signed, bins=40, color="#808080", edgecolor="black", alpha=0.85,
            label="Bootstrap resamples")
    ax.axvline(90.0, color="crimson", linestyle="--", linewidth=1.5,
               label="Minimum target (90%)")
    ax.axvline(ci_lo, color="black", linestyle=":", linewidth=1.3,
               label=f"IC {int(round(ci * 100))}% (percentiles {(1 - ci) / 2 * 100:.1f}/{(1 + ci) / 2 * 100:.1f})")
    ax.axvline(ci_hi, color="black", linestyle=":", linewidth=1.3)
    ax.set_title(f"Bootstrap distribution: % performance {snn_label} vs {ann_label}\n(sign-aware)",
                fontsize=FONT_TITLE)
    ax.set_xlabel("% performance", fontsize=FONT_LABEL)
    ax.set_ylabel("Frequency", fontsize=FONT_LABEL)
    # Space reserved at the top so that the legend does not cover the bars of the
    # histogram, whatever the shape of the distribution.
    ax.set_ylim(0, ax.get_ylim()[1] * 1.35)
    ax.legend(fontsize=FONT_LEGEND, loc="upper left")

    ax = axes[1, 1]
    bp = ax.boxplot([rewards_snn, rewards_ann], tick_labels=[snn_label, ann_label],
                    patch_artist=True, widths=0.6, medianprops=dict(color="black"))
    for patch, color in zip(bp["boxes"], ["#d62728", "#4C72B0"]):
        patch.set_facecolor(color)
        patch.set_edgecolor("black")
        patch.set_alpha(0.85)
    ax.set_title("Episode comparison", fontsize=FONT_TITLE)
    ax.set_ylabel("Reward", fontsize=FONT_LABEL)

    for ax in axes.flat:
        ax.tick_params(axis="both", labelsize=FONT_TICK)

    fig.suptitle(suptitle, fontweight="bold", fontsize=FONT_SUPTITLE)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def build_arg_parser(doc: str, default_out_dir: str | None) -> argparse.ArgumentParser:
    """default_out_dir=None (used by bootstrap_auto_lib.py's *_auto.py scripts,
    which derive the actual default from --run-key after parsing) leaves
    --out-dir defaulting to None instead of a fixed string."""
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=100,
                    help="Episodes to evaluate per agent (default: 100)")
    ap.add_argument("--seed0", type=int, default=0,
                    help="First environment seed (default: 0)")
    ap.add_argument("--resamples", type=int, default=10000,
                    help="Bootstrap resamples (default: 10000, minimum 10000)")
    ap.add_argument("--ci", type=float, default=0.95,
                    help="Confidence level (default: 0.95)")
    ap.add_argument("--rng-seed", type=int, default=0,
                    help="Seed of the bootstrap's random generator (default: 0)")
    ap.add_argument("--omp", type=int, default=None,
                    help="OMP_NUM_THREADS for the SNN binary (default: cpu_count)")
    ap.add_argument("--timeout", type=int, default=None,
                    help="Timeout in seconds per evaluation (default: no limit)")
    out_dir_help = (f"Output directory (default: {default_out_dir}/)" if default_out_dir
                    else "Output directory (default: bootstrap_results/<run_key>/)")
    ap.add_argument("--out-dir", default=default_out_dir, dest="out_dir", help=out_dir_help)
    return ap


def run_comparison(rewards_snn: np.ndarray, rewards_ann: np.ndarray, args: argparse.Namespace,
                   suptitle: str, plot_stem: str, ann_label: str = "ANN",
                   snn_label: str = "SNN") -> None:
    """Computes statistics + bootstrap, prints the summary, saves the CSVs
    and generates the plot — the same for any task."""
    if args.resamples < 10000:
        raise SystemExit("--resamples must be at least 10000.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stats_snn = describe(rewards_snn)
    stats_ann = describe(rewards_ann)
    ratio_point        = stats_snn["mean"] / stats_ann["mean"] * 100.0
    ratio_signed_point = float(signed_performance_pct(stats_snn["mean"], stats_ann["mean"]))

    rng = np.random.default_rng(args.rng_seed)
    boot_mean_snn, boot_mean_ann, boot_diff, boot_ratio = bootstrap_unpaired(
        rewards_snn, rewards_ann, args.resamples, rng)
    boot_ratio_signed = signed_performance_pct(boot_mean_snn, boot_mean_ann)

    diff_ci_lo, diff_ci_hi = percentile_ci(boot_diff, args.ci)
    ratio_ci_lo, ratio_ci_hi = percentile_ci(boot_ratio, args.ci)
    ratio_signed_ci_lo, ratio_signed_ci_hi = percentile_ci(boot_ratio_signed, args.ci)
    prob_ge_90 = float(np.mean(boot_ratio_signed >= 90.0))
    meets_90 = ratio_signed_ci_lo >= 90.0
    # resulting alpha: one-sided significance level at which the target
    # (>=90%) sits just at the edge of the bootstrap interval (lower = more
    # confidence) — same idea as alpha_result in bootstrap_compare.py.
    alpha_result = float(np.mean(boot_ratio_signed < 90.0))

    # ── Console output ───────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"  {suptitle}")
    print(f"{'='*70}")
    print(f"  {snn_label}  (n={stats_snn['n_episodes']}): "
          f"mean={stats_snn['mean']:.4f} ± {stats_snn['std']:.4f}  "
          f"median={stats_snn['median']:.4f}  min={stats_snn['min']:.4f}  max={stats_snn['max']:.4f}")
    print(f"  {ann_label}  (n={stats_ann['n_episodes']}): "
          f"mean={stats_ann['mean']:.4f} ± {stats_ann['std']:.4f}  "
          f"median={stats_ann['median']:.4f}  min={stats_ann['min']:.4f}  max={stats_ann['max']:.4f}")
    print(f"  sign-aware % performance (100%=equal, >100%={snn_label} better) = "
          f"{ratio_signed_point:.2f}%")
    print(f"  {int(args.ci*100)}% bootstrap CI of the % performance (signed) = "
          f"[{ratio_signed_ci_lo:.2f}%, {ratio_signed_ci_hi:.2f}%]")
    print(f"  [ref.] literal % performance (mean {snn_label} / mean {ann_label} × 100, WITHOUT sign "
          f"adjustment — misleading with negative reward) = {ratio_point:.2f}%  "
          f"CI{int(args.ci*100)}%=[{ratio_ci_lo:.2f}%, {ratio_ci_hi:.2f}%]")
    print(f"  {int(args.ci*100)}% bootstrap CI of the difference ({snn_label}-{ann_label}) = "
          f"[{diff_ci_lo:.4f}, {diff_ci_hi:.4f}]")
    print(f"  P(bootstrap) that % performance (signed) >= 90% = {prob_ge_90:.4f}")
    print(f"  Lower bound of the CI of % performance (signed) >= 90%? "
          f"{'YES' if meets_90 else 'NO'} ({ratio_signed_ci_lo:.2f}% {'>=' if meets_90 else '<'} 90%)")
    print(f"  resulting alpha (bootstrap P that % performance < 90%) = {alpha_result:.4f}  "
          f"(alpha<={1 - args.ci:.2f} is required for CI{int(args.ci*100)}%)")
    print(f"{'='*70}")

    # ── Saving results ───────────────────────────────────────────────────
    rewards_df = pd.concat([
        pd.DataFrame({"agent": "snn", "episode": np.arange(len(rewards_snn)),
                     "seed": args.seed0 + np.arange(len(rewards_snn)), "reward": rewards_snn}),
        pd.DataFrame({"agent": "ann", "episode": np.arange(len(rewards_ann)),
                     "seed": args.seed0 + np.arange(len(rewards_ann)), "reward": rewards_ann}),
    ], ignore_index=True)
    rewards_df.to_csv(out_dir / "rewards.csv", index=False)

    boot_df = pd.DataFrame({
        "boot_mean_snn": boot_mean_snn,
        "boot_mean_ann": boot_mean_ann,
        "boot_diff":     boot_diff,
        "boot_ratio_pct_literal": boot_ratio,
        "boot_ratio_pct_signed":  boot_ratio_signed,
    })
    boot_df.to_csv(out_dir / "bootstrap_samples.csv", index=False)

    summary_df = pd.DataFrame([
        {"agent": "snn", **stats_snn},
        {"agent": "ann", **stats_ann},
    ])
    summary_df.to_csv(out_dir / "summary_stats.csv", index=False)

    ci_df = pd.DataFrame([{
        "ratio_literal_point_pct": ratio_point,
        "ratio_literal_ci_lo_pct": ratio_ci_lo,
        "ratio_literal_ci_hi_pct": ratio_ci_hi,
        "ratio_signed_point_pct":  ratio_signed_point,
        "ratio_signed_ci_lo_pct":  ratio_signed_ci_lo,
        "ratio_signed_ci_hi_pct":  ratio_signed_ci_hi,
        "diff_point":        stats_snn["mean"] - stats_ann["mean"],
        "diff_ci_lo":        diff_ci_lo,
        "diff_ci_hi":        diff_ci_hi,
        "prob_ratio_signed_ge_90": prob_ge_90,
        "alpha_result":            alpha_result,
        "meets_90pct_target":      meets_90,
        "ci_level":          args.ci,
        "n_resamples":       args.resamples,
        "n_episodes":        args.n,
    }])
    ci_df.to_csv(out_dir / "ci_results.csv", index=False)

    plot_path = out_dir / f"{plot_stem}.png"
    make_plots(rewards_snn, rewards_ann, boot_ratio_signed,
              ratio_signed_ci_lo, ratio_signed_ci_hi, args.ci,
              plot_path, suptitle, ann_label, snn_label)

    print(f"\nResults saved to {out_dir}/:")
    print("  rewards.csv, bootstrap_samples.csv, summary_stats.csv, ci_results.csv")
    print(f"  {plot_path}")
