#!/usr/bin/env python3
"""
Statistical contrast, cell by cell, between WANN's main model and that of each SGRL
variant, from what run_noise_compare.py consolidates (sweep_all.csv + models.csv + protocol.json).
It simulates nothing.

What is compared and with what replica unit
  - Metric: the retention of the figures, (return - floor)/(noise-free return of THAT model - floor)*100,
    computed per CHIP (mean of the reads of the same chip: the reads of a chip are not
    independent of each other). The noise-free return of each model is taken as a constant (as in the figures).
  - Replicas: the chips ((seed, chip), 60 per cell with the default protocol), independent
    between models and within a model.
  - A "cell" is (device, mechanism, scale, time). The noise-free cell and those of
    scale 0 of PCM/ReRAM are excluded (100 % retention by construction). The scale 0 one of ReRAM-CMO is kept: the
    g_min floor already perturbs the weights.
  - Difference = method - WANN, in percentage points (same as row 2 of the heatmaps).

Tests
  - Welch's t (unequal variances) on the retention per chip; it is the main test.
  - Mann-Whitney as a robustness check (the retentions per chip may be skewed or bimodal).
  - 95 % CI of the difference by bootstrap resampling the chips of each model separately.
  - Multiple-comparison correction: Benjamini-Hochberg (FDR) over ALL the cells × methods of the
    task (q < --alpha). "Relevant" = significant and |difference| >= --min-effect pp (a chosen threshold, not
    a universal rule).

What this does NOT test: the inferences are about THOSE specific networks (one WANN model with its weight, one SGRL model
per variant) across hardware instances. There is no replication of trained networks, so it does not allow
claiming anything about WANN or SGRL "as methods". (64×64 SGRL brings 5 seeds, but only its main model
enters here.)

Output: <data-dir>/stats_vs_wann.csv (all the cells) and printing of a summary. plot_noise_compare.py uses
it, if it exists, to fade the non-significant cells in the heatmaps.

Usage:
  python wann_snn/scripts/stats_noise_compare.py                       # the three tasks
  python wann_snn/scripts/stats_noise_compare.py --task acrobot --min-effect 3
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

TASKS = ("car", "disc_mc", "acrobot")
METHODS = ("sgrl", "sgrl_con", "sgrl_neu", "sgrlq", "sgrlq_con", "sgrlq_neu")
FLOAT_OF = {"sgrlq": "sgrl", "sgrlq_con": "sgrl_con", "sgrlq_neu": "sgrl_neu"}
CELL = ["noise_model", "mechanism", "scale", "t_inference"]
DEVICES = ("pcm", "reram", "reramcmo")


def retention_by_chip(df: pd.DataFrame, models: pd.DataFrame, floor: float) -> pd.DataFrame:
    main = models[models.main == 1][["model_id", "source"]]
    df = df[df.model_id.isin(main.model_id)]
    cm = (df.groupby(["model_id", "source"] + CELL + ["seed", "chip"], sort=False)["ret"].mean().reset_index())
    base = cm[cm.noise_model == "none"].groupby("model_id")["ret"].mean()
    cm["base"] = cm.model_id.map(base)
    cm["ret_pct"] = np.where(cm.base > floor, (cm["ret"] - floor) / (cm.base - floor) * 100.0, np.nan)
    return cm[cm.noise_model != "none"]


def boot_diff_ci(x, y, rng, n_boot):
    ix = rng.integers(0, len(x), size=(n_boot, len(x)))
    iy = rng.integers(0, len(y), size=(n_boot, len(y)))
    d = y[iy].mean(axis=1) - x[ix].mean(axis=1)
    return np.percentile(d, [2.5, 97.5])


def compare_task(task: str, data_dir: Path, a) -> pd.DataFrame:
    df = pd.read_csv(data_dir / "sweep_all.csv")
    models = pd.read_csv(data_dir / "models.csv")
    proto = json.loads((data_dir / "protocol.json").read_text()) if (data_dir / "protocol.json").is_file() else {}
    floor = float(proto.get("ret_floor", 0.0))
    cm = retention_by_chip(df, models, floor)
    groups = {k: g["ret_pct"].to_numpy() for k, g in cm.groupby(["source"] + CELL, sort=False)}
    rng = np.random.default_rng(a.seed)
    rows = []
    cells = cm[CELL].drop_duplicates().itertuples(index=False, name=None)
    for cell in cells:
        nm, mech, scale, t = cell
        if scale == 0 and nm in ("pcm", "reram"):
            continue
        x = groups.get(("wann",) + cell)
        if x is None:
            continue
        x = x[~np.isnan(x)]
        for src in METHODS:
            y = groups.get((src,) + cell)
            if y is None:
                continue
            y = y[~np.isnan(y)]
            if len(x) < a.min_chips or len(y) < a.min_chips:
                continue
            diff = y.mean() - x.mean()
            if np.ptp(x) == 0 and np.ptp(y) == 0:
                pw = pm = 1.0 if diff == 0 else 0.0
            else:
                pw = stats.ttest_ind(y, x, equal_var=False).pvalue
                try:
                    pm = stats.mannwhitneyu(y, x, alternative="two-sided").pvalue
                except ValueError:
                    pm = 1.0
            lo, hi = boot_diff_ci(x, y, rng, a.boot)
            sp = np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2)
            rows.append(dict(task=task, noise_model=nm, mechanism=mech, scale=scale, t_inference=t, method=src,
                             n_wann=len(x), n_method=len(y), mean_wann=x.mean(), mean_method=y.mean(), diff_pp=diff,
                             ci_lo=lo, ci_hi=hi, cohen_d=(diff / sp if sp > 0 else np.nan), p_welch=pw, p_mwu=pm))
    out = pd.DataFrame(rows)
    if out.empty:
        sys.exit(f"Error [{task}]: no cell with >= {a.min_chips} chips per model; nothing to contrast "
                 f"(protocol with few chips? use --min-chips).")
    out["q_bh"] = stats.false_discovery_control(out.p_welch.fillna(1.0).to_numpy(), method="bh")
    out["q_bh_mwu"] = stats.false_discovery_control(out.p_mwu.fillna(1.0).to_numpy(), method="bh")
    out["sig"] = out.q_bh < a.alpha
    out["relevant"] = out.sig & (out.diff_pp.abs() >= a.min_effect)
    out["direction"] = np.where(~out.sig, "n.s.", np.where(out.diff_pp > 0, "method > WANN", "WANN > method"))
    out.to_csv(data_dir / "stats_vs_wann.csv", index=False)
    return out


def summarize(out: pd.DataFrame, task: str):
    print(f"\n=== {task}: {len(out)} contrasts ({out.noise_model.nunique()} devices × cells × 3 variants), "
          f"FDR {out.q_bh.lt(0.05).mean() * 100:.0f} % significant")
    agree = ((out.q_bh < 0.05) == (out.q_bh_mwu < 0.05)).mean() * 100
    print(f"    agreement Welch vs Mann-Whitney in significance: {agree:.0f} %")
    g = out.groupby(["noise_model", "method"])
    t = g.apply(lambda d: pd.Series({
        "cells": len(d),
        "WANN>method": int((d.direction == "WANN > method").sum()),
        "method>WANN": int((d.direction == "method > WANN").sum()),
        "n.s.": int((d.direction == "n.s.").sum()),
        "relevant": int(d.relevant.sum())}), include_groups=False)
    print(t.to_string())


def quant_effect(task: str, data_dir: Path, a) -> pd.DataFrame | None:
    """Effect of quantizing: each quantized model against ITS float version, cell by cell. In
    noise_eval.py the two networks have the same tensor shapes and therefore the SAME stream of
    random numbers per (seed, chip): the chips are paired, and a paired t + bootstrap of the
    per-chip differences is used. Difference = quantized - float, in retention points (each one relative to its
    own noise-free return: it separates 'how much noise it withstands' from 'how much it loses just by quantizing')."""
    models = pd.read_csv(data_dir / "models.csv")
    if not set(FLOAT_OF) & set(models.source):
        return None
    df = pd.read_csv(data_dir / "sweep_all.csv")
    proto = json.loads((data_dir / "protocol.json").read_text()) if (data_dir / "protocol.json").is_file() else {}
    cm = retention_by_chip(df, models, float(proto.get("ret_floor", 0.0)))
    cm = cm.set_index(["source"] + CELL + ["seed", "chip"])["ret_pct"]
    rng = np.random.default_rng(a.seed)
    rows = []
    cells = cm.reset_index()[CELL].drop_duplicates().itertuples(index=False, name=None)
    for cell in cells:
        if cell[2] == 0 and cell[0] in ("pcm", "reram"):
            continue
        for q, f in FLOAT_OF.items():
            try:
                xq, xf = cm.loc[(q,) + cell], cm.loc[(f,) + cell]
            except KeyError:
                continue
            d = (xq - xf.reindex(xq.index)).dropna().to_numpy()
            if len(d) < a.min_chips:
                continue
            pv = stats.ttest_1samp(d, 0.0).pvalue if d.std() > 0 else (1.0 if d.mean() == 0 else 0.0)
            idx = rng.integers(0, len(d), size=(a.boot, len(d)))
            lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
            rows.append(dict(task=task, noise_model=cell[0], mechanism=cell[1], scale=cell[2], t_inference=cell[3],
                             method=q, n_chips=len(d), diff_pp=d.mean(), ci_lo=lo, ci_hi=hi, p_paired=pv))
    out = pd.DataFrame(rows)
    if out.empty:
        return None
    out["q_bh"] = stats.false_discovery_control(out.p_paired.fillna(1.0).to_numpy(), method="bh")
    out["sig"] = out.q_bh < a.alpha
    out["relevant"] = out.sig & (out.diff_pp.abs() >= a.min_effect)
    out.to_csv(data_dir / "stats_quant_vs_float.csv", index=False)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", nargs="+", choices=TASKS, default=list(TASKS))
    ap.add_argument("--base-dir", type=Path, default=Path("eval_results"))
    ap.add_argument("--alpha", type=float, default=0.05, help="FDR level (Benjamini-Hochberg)")
    ap.add_argument("--min-effect", type=float, default=5.0, help="minimum |difference| (pp) to call it relevant")
    ap.add_argument("--boot", type=int, default=4000)
    ap.add_argument("--min-chips", type=int, default=3, help="minimum chips per model and cell to contrast")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    for task in a.task:
        d = a.base_dir / f"{task}_wann_vs_sgrl"
        if not (d / "sweep_all.csv").is_file():
            sys.exit(f"Error: does not exist: {d / 'sweep_all.csv'}")
        out = compare_task(task, d, a)
        summarize(out, task)
        print(f"    -> {d / 'stats_vs_wann.csv'}")
        qe = quant_effect(task, d, a)
        if qe is not None:
            print(f"    effect of quantizing (paired, {len(qe)} contrasts): "
                  f"{int(qe.relevant.sum())} cells with |diff| >= {a.min_effect:g} pp significant -> {d / 'stats_quant_vs_float.csv'}")


if __name__ == "__main__":
    main()
