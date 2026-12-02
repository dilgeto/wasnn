#!/usr/bin/env python3
"""
Statistical contrast AT THE NETWORK LEVEL for what `run_noise_compare.py --replicas` produces (the 11 revalidation seeds
of each method). Here the replica unit is the TRAINED NETWORK, not the chip: therefore, unlike
stats_noise_compare.py (one model per method, chips as replicas), these contrasts do speak
of METHODS —WANN versus SGRL— and not only of specific models.

Per network and cell (device, mechanism, scale, time): retention = (mean return over chips - floor) /
(noise-free return of THAT network - floor) * 100. Per cell and SGRL method, its vector of 11 retentions is compared with that
of WANN (11 networks, each with its best shared weight):
  - Mann-Whitney U (main test, no normality assumptions with n = 11), Welch's t as a check;
  - effect: difference of medians and of means (method - WANN, in retention points), 95 % CI of the difference
    of means by bootstrap over networks, and probability of superiority P(method > WANN) (0.5 = no difference);
  - Benjamini-Hochberg (FDR) correction over all the cells × methods of the task.
Effect of quantizing: each quantized network against ITS float network (same training seed), paired signed-rank
Wilcoxon test (n = 11) + BH.

Limitations: n = 11 per group gives little power (the minimum exact Mann-Whitney p with 11 vs 11 is ~1e-6, but
moderate differences with high dispersion are not detected); WANN uses for each seed the weight of best
revalidation (selection bias within each network, in favour of WANN); the 11 seeds are of ONE configuration
(the best rank/trial of each family), not of all of them.

Output: <data-dir>/stats_replicas_vs_wann.csv and stats_replicas_quant.csv, and an on-screen summary.
"""
from wasnn_paths import REPO as WASNN_REPO, SCRIPTS, WS, EVAL, ensure_workspace, sibling_workspace  # noqa: E402,F401
ensure_workspace()  # relative paths below are relative to runs/wann_snn/
import argparse
import json
import os
import sys
from pathlib import Path


import numpy as np
import pandas as pd
from scipy import stats

CELL = ["noise_model", "mechanism", "scale", "t_inference"]
SELECT_SEED = 999      # seed reserved to choose WANN's best ODIN level without noise (see run_noise_compare.py)
METHODS = ("sgrl", "sgrl_con", "sgrl_neu", "sgrlq", "sgrlq_con", "sgrlq_neu")
WANN_SRC = ("wann", "wann_fs")     # wann: ODIN level as is (w_max = 7); wann_fs: the same weight at full scale (w_max = level)
FLOAT_OF = {"sgrlq": "sgrl", "sgrlq_con": "sgrl_con", "sgrlq_neu": "sgrl_neu"}


def network_table(data_dir: Path, wann_view: str = "best"):
    """One row per (network, cell): mean return over chips, retention and noise-free return of the network.

    WANN brings several shared weights per network: the integer ODIN levels 1..7 (weight_value in models.csv; default
    mode) or those of WEIGHT_VALS (is_best_weight). WANN view:
      best  ONE weight per seed, chosen WITHOUT noise: with ODIN levels, the one with the highest return in the `none` cell with the
            reserved seed 999 (episodes independent of all the other cells); with WEIGHT_VALS, the one of the
            original revalidation. Fixed before seeing the noise (default);
      mean  the average of each seed's weights: robustness of the network without choosing a weight.
    In both cases there is ONE row per network (seed) and cell: the replica unit is the network."""
    df = pd.read_csv(data_dir / "sweep_all.csv")
    models = pd.read_csv(data_dir / "models.csv")
    sel = df[df.seed == SELECT_SEED].groupby("model_id")["ret"].mean()      # noise-free return to CHOOSE the level
    df = df[df.seed != SELECT_SEED]                                          # the rest of the analysis does not use it
    proto = json.loads((data_dir / "protocol.json").read_text()) if (data_dir / "protocol.json").is_file() else {}
    floor = float(proto.get("ret_floor", 0.0))
    chip = df.groupby(["model_id", "source"] + CELL + ["seed", "chip"], sort=False)["ret"].mean().reset_index()
    net = chip.groupby(["model_id", "source"] + CELL, sort=False)["ret"].agg(["mean", "count"]).reset_index()
    net = net.rename(columns={"mean": "ret_abs", "count": "n_chips"})
    base = net[net.noise_model == "none"].set_index("model_id")["ret_abs"]
    net["base"] = net.model_id.map(base)
    net["ret_pct"] = np.where(net.base > floor, (net.ret_abs - floor) / (net.base - floor) * 100.0, np.nan)
    net = net.merge(models[["model_id"] + [c for c in ("replica_seed", "ref_model_id", "is_best_weight", "weight_value")
                                           if c in models.columns]], on="model_id", how="left")
    is_w = net.source.isin(WANN_SRC)
    odin = "weight_value" in net.columns and net.loc[is_w, "weight_value"].notna().any()
    multi = odin or ("is_best_weight" in net.columns and net.loc[is_w, "is_best_weight"].notna().any())
    if multi:
        w = is_w
        if odin and wann_view == "best":
            if sel.empty:
                raise ValueError("there are no `none` cells with seed 999 to choose WANN's ODIN level")
            pick = (pd.DataFrame({"model_id": sel.index, "sel": sel.values}).merge(models[["model_id", "replica_seed"]])
                    .sort_values("sel", ascending=False).drop_duplicates("replica_seed"))
            levels = {int(r.replica_seed): float(models.set_index("model_id").weight_value[r.model_id])
                      for r in pick.itertuples()}
            # wann_fs uses the SAME level as wann in each seed (the network and its noise-free performance are identical:
            # the mapping only matters with noise), so the choice is made once with wann's `none` cells
            keep = [(int(rs) in levels and float(wv) == levels[int(rs)]) if pd.notna(rs) else False
                    for rs, wv in zip(net.replica_seed, net.weight_value)]
            net = net[~w | pd.Series(keep, index=net.index)]
            net.attrs["wann_levels"] = levels
        elif wann_view == "best":
            net = net[~w | (net.is_best_weight == 1)]
        elif wann_view == "mean":
            agg = (net[w].groupby(["source", "replica_seed"] + CELL, sort=False)
                   .agg(ret_abs=("ret_abs", "mean"), base=("base", "mean"), ret_pct=("ret_pct", "mean"),
                        n_chips=("n_chips", "first")).reset_index())
            agg["model_id"] = [f"{src}_s{int(k):02d}_mean" for src, k in zip(agg.source, agg.replica_seed)]
            net = pd.concat([net[~w], agg], ignore_index=True)
        else:
            raise ValueError("wann_view: best | mean")
    return net[net.noise_model != "none"], net[net.noise_model == "none"], floor


def boot_mean_diff(x, y, rng, n_boot):
    ix = rng.integers(0, len(x), size=(n_boot, len(x)))
    iy = rng.integers(0, len(y), size=(n_boot, len(y)))
    return np.percentile(y[iy].mean(axis=1) - x[ix].mean(axis=1), [2.5, 97.5])


def methods_vs_wann(task, net, a) -> pd.DataFrame:
    rng = np.random.default_rng(a.seed)
    rows = []
    groups = {k: g.sort_values("replica_seed").ret_pct.dropna().to_numpy() for k, g in net.groupby(["source"] + CELL)}
    for cell in net[CELL].drop_duplicates().itertuples(index=False, name=None):
        if cell[2] == 0 and cell[0] in ("pcm", "reram"):
            continue
        for wsrc in WANN_SRC:                          # each method against each WANN scenario
            x = groups.get((wsrc,) + cell)
            if x is None or len(x) < 3:
                continue
            for src in METHODS:
                y = groups.get((src,) + cell)
                if y is None or len(y) < 3:
                    continue
                u = stats.mannwhitneyu(y, x, alternative="two-sided")
                pw = stats.ttest_ind(y, x, equal_var=False).pvalue if (x.std() > 0 or y.std() > 0) else 1.0
                lo, hi = boot_mean_diff(x, y, rng, a.boot)
                rows.append(dict(task=task, noise_model=cell[0], mechanism=cell[1], scale=cell[2], t_inference=cell[3],
                                 wann_source=wsrc, method=src, n_wann=len(x), n_method=len(y),
                                 median_wann=np.median(x), median_method=np.median(y), mean_wann=x.mean(),
                                 mean_method=y.mean(), diff_median_pp=np.median(y) - np.median(x),
                                 diff_mean_pp=y.mean() - x.mean(), ci_lo=lo, ci_hi=hi,
                                 prob_superiority=u.statistic / (len(x) * len(y)), p_mwu=u.pvalue, p_welch=pw))
    out = pd.DataFrame(rows)
    if out.empty:
        sys.exit(f"Error [{task}]: no cell with >= 3 networks per method.")
    out["q_bh"] = stats.false_discovery_control(out.p_mwu.fillna(1.0).to_numpy(), method="bh")
    out["sig"] = out.q_bh < a.alpha
    out["relevant"] = out.sig & (out.diff_mean_pp.abs() >= a.min_effect)
    out["direction"] = np.where(~out.sig, "n.s.", np.where(out.diff_mean_pp > 0, "method > WANN", "WANN > method"))
    return out


def mapping_effect(task, net, a) -> pd.DataFrame | None:
    """Effect of the mapping assumption on WANN: the SAME network (seed) and the same level, at full scale (wann_fs)
    against the ODIN level as is (wann). Wilcoxon signed-rank paired by seed (n = 11) + BH."""
    if not {"wann", "wann_fs"} <= set(net.source):
        return None
    pv = net[net.source.isin(WANN_SRC)].pivot_table(index=["replica_seed"] + CELL, columns="source", values="ret_pct")
    pv = pv.dropna()
    rows = []
    for cell, g in pv.groupby(level=list(range(1, 1 + len(CELL)))):
        if cell[2] == 0 and cell[0] in ("pcm", "reram"):
            continue
        d = (g["wann_fs"] - g["wann"]).to_numpy()
        if len(d) < 3:
            continue
        try:
            p = stats.wilcoxon(d).pvalue if (d != 0).any() else 1.0
        except ValueError:
            p = 1.0
        rows.append(dict(task=task, noise_model=cell[0], mechanism=cell[1], scale=cell[2], t_inference=cell[3], n=len(d),
                         median_wann=float(np.median(g["wann"])), median_fullscale=float(np.median(g["wann_fs"])),
                         mean_diff_pp=float(d.mean()), n_better=int((d > 0).sum()), p_wilcoxon=p))
    out = pd.DataFrame(rows)
    if out.empty:
        return None
    out["q_bh"] = stats.false_discovery_control(out.p_wilcoxon.to_numpy(), method="bh")
    out["sig"] = out.q_bh < a.alpha
    return out


def quant_effect(task, net, base, a) -> pd.DataFrame | None:
    if "ref_model_id" not in net.columns or not net.source.isin(FLOAT_OF).any():
        return None                       # run without quantized models
    ref = net[net.source.isin(FLOAT_OF)][["model_id", "source", "ref_model_id"] + CELL + ["ret_pct"]]
    if ref.empty:
        return None
    flt = net.set_index(["model_id"] + CELL)["ret_pct"]
    rows = []
    for key, g in ref.groupby(["source"] + CELL):
        src, cell = key[0], tuple(key[1:])
        q = g.set_index("ref_model_id")["ret_pct"]
        f = pd.Series({m: flt.get((m,) + cell, np.nan) for m in q.index})
        d = (q - f).dropna()
        if len(d) < 3 or (cell[2] == 0 and cell[0] in ("pcm", "reram")):
            continue
        try:
            pw = stats.wilcoxon(d).pvalue if (d != 0).any() else 1.0
        except ValueError:
            pw = 1.0
        rows.append(dict(task=task, noise_model=cell[0], mechanism=cell[1], scale=cell[2], t_inference=cell[3],
                         method=src, n=len(d), median_diff_pp=d.median(), mean_diff_pp=d.mean(),
                         n_worse=int((d < 0).sum()), p_wilcoxon=pw))
    out = pd.DataFrame(rows)
    if out.empty:
        return None
    out["q_bh"] = stats.false_discovery_control(out.p_wilcoxon.to_numpy(), method="bh")
    out["sig"] = out.q_bh < a.alpha
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, nargs="+", default=[Path(f"eval_results/{t}_replicas") for t in ("car", "disc_mc", "acrobot")])
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--wann-view", choices=["best", "mean"], default="best",
                    help="best = one weight per network chosen without noise (default); mean = average of each network's weights")
    ap.add_argument("--min-effect", type=float, default=5.0, help="minimum |difference of means| (pp) for 'relevant'")
    ap.add_argument("--boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    for d in a.data_dir:
        if not (d / "sweep_all.csv").is_file():
            sys.exit(f"Error: does not exist: {d / 'sweep_all.csv'}")
        task = d.name.replace("_replicas", "")
        net, base, floor = network_table(d, a.wann_view)
        suf = "" if a.wann_view == "best" else f"_{a.wann_view}"
        out = methods_vs_wann(task, net, a)
        out.to_csv(d / f"stats_replicas_vs_wann{suf}.csv", index=False)
        print(f"\n=== {task} (WANN: {a.wann_view}): {len(out)} network contrasts (n=11 vs 11), {out.sig.mean() * 100:.0f} % significant (BH {a.alpha})")
        t = out.groupby(["wann_source", "noise_model", "method"]).apply(lambda g: pd.Series({
            "cells": len(g), "WANN>method": int((g.direction == "WANN > method").sum()),
            "method>WANN": int((g.direction == "method > WANN").sum()), "n.s.": int((g.direction == "n.s.").sum()),
            "relevant": int(g.relevant.sum())}), include_groups=False)
        print(t.to_string())
        me = mapping_effect(task, net, a)
        if me is not None and a.wann_view == "best":
            me.to_csv(d / "stats_replicas_mapping.csv", index=False)
            print(f"    effect of the mapping on WANN (full scale vs ODIN level, paired Wilcoxon): "
                  f"{int(me.sig.sum())}/{len(me)} cells significant, mean improvement "
                  f"{me.mean_diff_pp.mean():+.1f} pp")
        qe = quant_effect(task, net, base, a)
        if qe is not None:
            if a.wann_view == "best":
                qe.to_csv(d / "stats_replicas_quant.csv", index=False)
            print(f"    effect of quantizing (paired Wilcoxon): {int(qe.sig.sum())}/{len(qe)} cells significant")
        print(f"    -> {d / f'stats_replicas_vs_wann{suf}.csv'}")


if __name__ == "__main__":
    main()
