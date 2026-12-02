"""Memristor-noise robustness figures (port of wann_snn's `plot_car_noise*.py`).

They start from the CSVs of scripts/noise_eval.py and use `summarize_noise.summarize` to aggregate (same
computation as the text summary). The line is the mean; the dark band, the 95 % bootstrap CI of the
mean (resampling chips); the light one, the 10-90 percentiles of the per-chip means. With rows
`noise_model == none` in the CSV (or `--baseline`) the noise-free return is drawn as a dotted line.

  --kind intensity  return vs noise scale (--x-col: prog/read/drift), one line per model
  --kind time       return vs time since programming (symlog), without the `simple` model
  --kind heatmap    return on the scale×time grid of one model (--noise-model pcm|reram|reramcmo)
  --kind rmse       return vs effective RMS error of the weights: common axis across models
  --kind ablation   return vs scale with ONE mechanism active at a time (CSV with a `tag` column,
                    written by run_noise_sweeps.py --ablation; --noise-model picks the model)

    python scripts/plot_noise.py --kind intensity --csv noise_sweep.csv --out fig.png --title "Pendulum LIF"
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from summarize_noise import load_rows, summarize

COLORS = {"simple": "steelblue", "pcm": "darkorange", "reram": "green", "reramcmo": "purple"}
LABELS = {"simple": "Simple (placeholder)", "pcm": "PCM (Nandakumar et al. 2019)",
          "reram": "ReRAM (Wan et al. 2022)", "reramcmo": "ReRAM CMO/HfOx (Falcone et al.)"}
X_LABELS = {
    "prog_noise_scale": "Programming noise scale (--prog-noise-scale; 1 = default setting)",
    "read_noise_scale": "Read noise scale (--read-noise-scale)",
    "drift_scale": "Drift scale (--drift-scale)",
}
TIME_TICKS = {0: "0", 1: "1 s", 60: "1 min", 300: "5 min", 3600: "1 h", 21600: "6 h", 86400: "1 day",
              172800: "2 days", 604800: "1 week", 2592000: "30 days", 31536000: "1 year"}


def baseline_of(df, override):
    if override is not None:
        return override
    base = df[df["noise_model"] == "none"]
    return float(base["return_mean"].mean()) if not base.empty else None


def band(ax, x, g, color, label, marker="o"):
    ax.plot(x, g["ret_mean"], "-" + marker, color=color, linewidth=1.5, markersize=4, label=label)
    ax.fill_between(x, g["ret_p10"], g["ret_p90"], color=color, alpha=0.10, linewidth=0)
    ax.fill_between(x, g["ret_ci_lo"], g["ret_ci_hi"], color=color, alpha=0.25, linewidth=0)


def finish(ax, fig, args, xlabel, base):
    if base is not None:
        ax.axhline(base, color="gray", linestyle=":", linewidth=1.2, label="no noise")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Mean return")
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_title(args.title)
    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"Saved: {out}")
    if args.show:
        plt.show()


def plot_intensity(df, summary, args, base):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for model, g in summary[summary["noise_model"] != "none"].groupby("noise_model"):
        g = g.sort_values(args.x_col)
        band(ax, g[args.x_col], g, COLORS.get(model), LABELS.get(model, model))
    finish(ax, fig, args, X_LABELS[args.x_col], base)


def plot_time(df, summary, args, base):
    summary = summary[~summary["noise_model"].isin(["none", "simple"])]  # simple has no drift
    if summary.empty:
        sys.exit("Error: no rows left after excluding none/simple.")
    fig, ax = plt.subplots(figsize=(8, 5.5))
    used = set()
    for model, g in summary.groupby("noise_model"):
        g = g.sort_values("t_inference")
        band(ax, g["t_inference"], g, COLORS.get(model), LABELS.get(model, model))
        used.update(g["t_inference"].tolist())
    linthresh = 60
    ax.set_xscale("symlog", linthresh=linthresh)
    # merges ticks below linthresh (e.g. PCM's t=0 and ReRAM's t=1 s): they would overlap
    ticks, cur = [], []
    for t in sorted(used):
        if cur and t - cur[-1] >= linthresh:
            ticks.append(next((x for x in cur if x in TIME_TICKS), cur[0]))
            cur = []
        cur.append(t)
    ticks.append(next((x for x in cur if x in TIME_TICKS), cur[0]))
    ax.set_xticks(ticks)
    ax.set_xticklabels([TIME_TICKS.get(t, f"{t:g}") for t in ticks])
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    finish(ax, fig, args, "Time since programming (--t-inference)", base)


def plot_heatmap(df, summary, args, base):
    if not args.noise_model:
        sys.exit("--kind heatmap needs --noise-model")
    s = summary[summary["noise_model"] == args.noise_model]
    if s.empty:
        sys.exit(f"Error: no rows with noise_model={args.noise_model}.")
    scales, times = sorted(s["prog_noise_scale"].unique()), sorted(s["t_inference"].unique())
    grid = np.full((len(times), len(scales)), np.nan)
    for _, r in s.iterrows():
        grid[times.index(r["t_inference"]), scales.index(r["prog_noise_scale"])] = r["ret_mean"]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    im = ax.pcolormesh(np.arange(len(scales) + 1), np.arange(len(times) + 1), grid, cmap="viridis", shading="flat")
    fig.colorbar(im, ax=ax).set_label("Mean return")
    ax.set_xticks(np.arange(len(scales)) + 0.5)
    ax.set_xticklabels([f"{x:g}×" for x in scales])
    ax.set_yticks(np.arange(len(times)) + 0.5)
    ax.set_yticklabels([TIME_TICKS.get(t, f"{t:g}s") for t in times])
    ax.set_xlabel("Noise scale (--noise-scale)")
    ax.set_ylabel("Time since programming (--t-inference)")
    ax.set_title(args.title if args.title != DEFAULT_TITLE else f"{LABELS[args.noise_model]}: return vs scale×time")
    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"Saved: {out}")
    if args.show:
        plt.show()


def plot_rmse(df, summary, args, base):
    import pandas as pd
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for model, g in df[df["noise_model"] != "none"].groupby("noise_model"):
        color = COLORS.get(model)
        ax.scatter(g["weight_rmse"], g["return_mean"], color=color, alpha=0.08, s=14, linewidths=0)
        try:  # bins by quantile of x: weight_rmse is not uniformly distributed
            bins = pd.qcut(g["weight_rmse"], q=args.bins, duplicates="drop")
        except ValueError:
            continue
        t = (pd.DataFrame({"x": g["weight_rmse"], "y": g["return_mean"], "bin": bins})
             .groupby("bin", observed=True).agg(x=("x", "mean"), y=("y", "mean"), s=("y", lambda v: v.std(ddof=1) if len(v) > 1 else np.nan))
             .sort_values("x"))
        ax.plot(t["x"], t["y"], "-o", color=color, linewidth=1.8, markersize=5, label=LABELS.get(model, model))
        ax.fill_between(t["x"], t["y"] - t["s"], t["y"] + t["s"], color=color, alpha=0.15, linewidth=0)
    finish(ax, fig, args, "Effective RMSE of the realised weights (|w_real − w_nominal| / w_max)", base)


def plot_ablation(df, summary, args, base):
    if "tag" not in summary.columns:
        sys.exit("Error: --kind ablation needs a CSV with a `tag` column (run_noise_sweeps.py --ablation).")
    s = summary[summary["tag"] != ""]
    if args.noise_model:  # the CSV mixes models (tag = "<model>:<mechanism>")
        s = s[s["noise_model"] == args.noise_model]
    if s.empty:
        sys.exit("Error: no ablation rows for that model.")
    fig, ax = plt.subplots(figsize=(8, 5.5))
    cmap = plt.get_cmap("tab10")
    for i, (tag, g) in enumerate(s.groupby("tag")):
        # the isolated mechanism is the only one with scale != 0; the common scale is its maximum
        g = g.assign(scale=g[["prog_noise_scale", "read_noise_scale", "drift_scale"]].max(axis=1)).sort_values("scale")
        band(ax, g["scale"], g, cmap(i), tag)
    finish(ax, fig, args, "Scale of the active mechanism (the other two at 0)", base)


DEFAULT_TITLE = "Robustness to memristor noise"
KINDS = {"intensity": plot_intensity, "time": plot_time, "heatmap": plot_heatmap, "rmse": plot_rmse,
         "ablation": plot_ablation}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", choices=list(KINDS), required=True)
    ap.add_argument("--csv", nargs="+", required=True, help="one or more CSVs from noise_eval.py (concatenated)")
    ap.add_argument("--out", required=True, help="path of the PNG")
    ap.add_argument("--title", default=DEFAULT_TITLE)
    ap.add_argument("--x-col", default="prog_noise_scale", choices=list(X_LABELS), help="X axis of --kind intensity")
    ap.add_argument("--noise-model", default=None, help="model of --kind heatmap and --kind ablation")
    ap.add_argument("--bins", type=int, default=12, help="quantiles of weight_rmse in --kind rmse")
    ap.add_argument("--baseline", type=float, default=None, help="noise-free return (default: rows noise_model=none)")
    ap.add_argument("--resamples", type=int, default=2000, help="bootstrap resamples of the bands")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args(argv)

    df = load_rows(a.csv)
    summary = summarize(df, n_resamples=a.resamples)
    KINDS[a.kind](df, summary, a, baseline_of(df, a.baseline))


if __name__ == "__main__":
    main()
