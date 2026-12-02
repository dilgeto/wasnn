#!/usr/bin/env python3
"""
Pareto front of consumption vs. robustness to noise (drift) over the configurations (shared weight × occupancy).
Reads eval_results/<task>_wmax_check/networks.csv from `wmax_check_all.py --weights all`. It simulates nothing.

Idea: each WANN network can be programmed with any of the 6 shared weights of WEIGHT_VALS, and that weight can be
written at a different fraction of g_max (occupancy). A configuration (weight, occupancy) has
  * theoretical consumption  ∝ occupancy (the conductance of each synapse is occupancy × g_max; all are ± the same
                       weight, so the total conductance is ∝ occupancy × number of synapses; shown relative to 100 %);
  * robustness         = ABSOLUTE performance under noise, normalised by a common reference of the network:
                       perf = (return - floor) / (best noise-free return of that network among its 6 weights - floor) × 100.
    Normalising by the network's reference (and not by the noise-free return of each weight) is what allows comparing
    weights with each other: a bad weight without noise does not look "robust" for losing little.
The front is the set of non-dominated configurations: no other has both less consumption and more perf.

Robustness metric (--metric), at noise scale 1 except `stress`; all up to --horizon (default 1 year):
  mean    mean of perf over the time grid (≈ area under the curve in log t): how well it withstands drift
  end     perf at 1 year
  worst   minimum of perf over the grid (the worst instant)
  stress  perf at 1 year with noise scale 3 (more noise)

It is computed per network (each one's front, faint) and aggregated: mean of perf over the 11 networks per configuration
(the 6 weights mean the same in all the networks of a task), with a 95 % bootstrap CI over networks, and the front of
those means. Outputs: graficos/<Task>/ruido/wmax_check/<task>_wmax_check_pareto_<metric>.png and
eval_results/<task>_wmax_check/pareto_<metric>_<device>.csv (all the configurations, with `on_front`).

Limits: consumption is a proxy (conductance of the weight's branch); it does not count the gain compensation in the
neuron (assumed ideal), nor periphery. In ReRAM-CMO the floor g_min = 1 µS (4 % of g_max) makes occupancies
≲ 4 % unrepresentable: its lower limit may come from the floor and not from the noise.

Usage:
  python wann_snn/scripts/pareto_wmax.py --task all
  python wann_snn/scripts/pareto_wmax.py --task car --metric end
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
import pandas as pd
from matplotlib.lines import Line2D

from plot_style import setup_publication_style, tagged_dir

YEAR = 31536000.0
TASKS = {"car": ("CarTrack", "Racing Car"), "disc_mc": ("Mountain Car (discrete)", "Mountain Car"),
         "acrobot": ("Acrobot", "Acrobot")}
DEVICES = {"pcm": "PCM (g_max 25 µS)", "reramcmo": "ReRAM-CMO, assumed range (1-25 µS)",
           "reramcmo_falcone": "ReRAM-CMO, Falcone et al. range (8-90 µS)"}
METRIC_TITLE = {"mean": "mean over time (0 to {h})", "end": "at {h}", "worst": "worst instant (0 to {h})",
                "stress": "at 1 year, noise scale 3"}
GREENS = ["#FDE725", "#7AD151", "#22A884", "#2A788E", "#414487", "#440154"]     # one colour per weight (viridis)
MARKS = ["o", "s", "^", "D", "v", "P"]


def load(task: str, root: Path) -> pd.DataFrame:
    f = root / f"{task}_wmax_check" / "networks.csv"
    if not f.is_file():
        sys.exit(f"Error [{task}]: {f} does not exist. Run `wmax_check_all.py --weights all` first.")
    df = pd.read_csv(f)
    if df.groupby("seed")["level"].nunique().min() < 2:
        sys.exit(f"Error [{task}]: {f} has a single weight per network; the Pareto needs `--weights all` (the 6 weights).")
    return df


def perf_table(df: pd.DataFrame, metric: str, device: str, horizon: float) -> pd.DataFrame:
    """One row per (network, weight, occupancy): perf [%] of the chosen metric."""
    ref = df[df.model != "none"].drop_duplicates(["seed", "level"]).groupby("seed").base.max()   # best noise-free return
    d = df[(df.model == device)].copy()
    d["ref"] = d.seed.map(ref)
    d["perf"] = np.where(d.ref > d.floor, (d.ret_abs - d.floor) / (d.ref - d.floor) * 100.0, np.nan)
    key = ["seed", "level", "occ"]
    if metric == "stress":
        g = d[np.isclose(d.scale, 3.0) & np.isclose(d.t, YEAR)]
        return g.groupby(key).perf.mean().reset_index()
    d = d[np.isclose(d.scale, 1.0) & (d.t <= horizon + 1e-9)]
    if metric == "end":
        d = d[np.isclose(d.t, horizon)]
        return d.groupby(key).perf.mean().reset_index()
    agg = "mean" if metric == "mean" else "min"
    inner = d.groupby(key + ["t"]).perf.mean().reset_index()
    return inner.groupby(key).perf.agg(agg).reset_index()


def pareto_mask(cost: np.ndarray, perf: np.ndarray) -> np.ndarray:
    """Non-dominated: minimise cost, maximise perf (dominated if another is <= in cost and >= in perf, and better in one)."""
    n = len(cost)
    keep = np.ones(n, bool)
    for i in range(n):
        dom = (cost <= cost[i]) & (perf >= perf[i]) & ((cost < cost[i]) | (perf > perf[i]))
        if dom.any():
            keep[i] = False
    return keep


def boot_ci(x: np.ndarray, rng, n=5000):
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan, np.nan
    idx = rng.integers(0, len(x), size=(n, len(x)))
    return tuple(np.percentile(x[idx].mean(axis=1), [2.5, 97.5]))


def aggregate(pt: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for (lv, oc), g in pt.groupby(["level", "occ"]):
        x = g.perf.to_numpy()
        lo, hi = boot_ci(x, rng)
        rows.append(dict(level=lv, occ=oc, n=int((~np.isnan(x)).sum()), perf=np.nanmean(x), lo=lo, hi=hi))
    ag = pd.DataFrame(rows)
    ag["on_front"] = pareto_mask(ag.occ.to_numpy(), ag.perf.to_numpy())
    return ag.sort_values(["occ", "level"]).reset_index(drop=True)


def draw(ax, pt, ag, levels, show_nets):
    col = {lv: GREENS[round(i * (len(GREENS) - 1) / max(len(levels) - 1, 1))] for i, lv in enumerate(levels)}
    mk = {lv: MARKS[i % len(MARKS)] for i, lv in enumerate(levels)}
    if show_nets:                       # each network's front, faint
        for _, g in pt.groupby("seed"):
            f = g[pareto_mask(g.occ.to_numpy(), g.perf.fillna(-1e9).to_numpy())].sort_values("occ")
            ax.step(f.occ * 100, f.perf, where="post", color="0.55", alpha=0.35, lw=0.9, zorder=1)
    for r in ag.itertuples():
        ax.errorbar(r.occ * 100, r.perf, yerr=[[r.perf - r.lo], [r.hi - r.perf]], fmt="none", ecolor=col[r.level],
                    alpha=0.35, lw=1.1, zorder=2)
        ax.scatter(r.occ * 100, r.perf, s=95 if r.on_front else 55, color=col[r.level], marker=mk[r.level],
                   edgecolor="k" if r.on_front else "none", linewidth=1.4, zorder=4 if r.on_front else 3)
    f = ag[ag.on_front].sort_values("occ")
    ax.step(f.occ * 100, f.perf, where="post", color="k", lw=2.0, zorder=3)
    ax.set_xscale("log", base=2)
    occs = sorted(ag.occ.unique())
    ax.set_xticks([o * 100 for o in occs])
    ax.set_xticklabels([f"{o * 100:g}%" for o in occs])
    ax.minorticks_off()
    ax.set_xlim(min(occs) * 100 * 0.8, 100 * 1.15)
    return col, mk


def fig_pareto(task, label, df, metric, horizon, show_nets, out, csv_dir):
    devs = {k: v for k, v in DEVICES.items() if k in set(df.model)}
    fig, axes = plt.subplots(1, len(devs), figsize=(7 * len(devs), 6.2), sharey=True, squeeze=False)
    axes = axes[0]
    levels = sorted(df.level.unique())
    summ = {}
    for ax, (dev, name) in zip(axes, devs.items()):
        pt = perf_table(df, metric, dev, horizon)
        if pt.empty:
            ax.set_title(f"{name}: no data")
            continue
        ag = aggregate(pt)
        col, mk = draw(ax, pt, ag, levels, show_nets)
        ax.set_title(name, fontsize=12.5)
        ax.set_xlabel("Relative conductance (∝ static power)")
        ax.grid(alpha=0.3)
        summ[dev] = ag
        csv = csv_dir / f"pareto_{metric}_{dev}.csv"
        csv.parent.mkdir(parents=True, exist_ok=True)
        ag.to_csv(csv, index=False)
        f = ag[ag.on_front].sort_values("occ")
        print(f"[{task}] {dev:16s} front ({metric}): "
              + "  ".join(f"w{r.level:g}@{r.occ * 100:g}% → {r.perf:.1f}" for r in f.itertuples()))
    axes[0].set_ylabel(f"Performance under noise, {METRIC_TITLE[metric].format(h='1 year')}\n"
                       "(% of the network's best noise-free return)")
    hs = [Line2D([], [], marker=MARKS[i % len(MARKS)], ls="", color=GREENS[round(i * (len(GREENS) - 1) / max(len(levels) - 1, 1))],
                 ms=9, label=f"shared weight {lv:g}") for i, lv in enumerate(levels)]
    hs += [Line2D([], [], color="k", lw=2, label="Pareto front (non-dominated)")]
    if show_nets:
        hs += [Line2D([], [], color="0.55", lw=1, label="per-network fronts")]
    fig.tight_layout(rect=[0, 0.16, 1, 1])
    fig.legend(handles=hs, loc="lower center", ncol=len(hs) if len(hs) <= 4 else 4, bbox_to_anchor=(0.5, 0.045))
    n = df.seed.nunique()
    fig.text(0.5, 0.0, f"{label}. {n} WANN networks; each point = one (shared weight, occupancy) configuration, mean over networks "
             "(bars: 95% bootstrap CI over networks). Noise scale 1 unless stated; consumption is a proxy (100% = every weight written at g_max; weight-branch "
             "conductance only; neuron gain compensation and periphery not counted).",
             ha="center", va="bottom", fontsize=9, color="0.35", wrap=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved: {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", nargs="+", choices=list(TASKS) + ["all"], default=["all"])
    ap.add_argument("--metric", choices=list(METRIC_TITLE), default="mean")
    ap.add_argument("--horizon", type=float, default=YEAR, help="last time (s) considered (default: 1 year)")
    ap.add_argument("--data-root", default="eval_results")
    ap.add_argument("--out-root", default="graficos")
    ap.add_argument("--show-networks", action="store_true", help="also draws each network's front (faint)")
    ap.add_argument("--flat", action="store_true")
    a = ap.parse_args()
    setup_publication_style()
    for task in (list(TASKS) if "all" in a.task else a.task):
        label, gdir = TASKS[task]
        df = load(task, Path(a.data_root))
        prefix = f"{task}_wmax_check_pareto_{a.metric}"
        out = tagged_dir(Path(a.out_root) / gdir, f"{task}_wmax_check", a.flat) / f"{prefix}.png"
        fig_pareto(task, label, df, a.metric, a.horizon, a.show_networks, out, Path(a.data_root) / f"{task}_wmax_check")


if __name__ == "__main__":
    main()
