#!/usr/bin/env python3
"""
seed_summary_table.py — tabla WANN vs WANN+SNN a partir de bootstrap_snn_vs_wann_allseeds.py:
estadísticos de las 11 seeds de entrenamiento (cada una con su mejor peso compartido), la mejor
seed (la elegida para el bootstrap de bootstrap_compare_snn_vs_wann.py), la peor, la complejidad y
un Mann-Whitney U entre las 11 seeds de cada método.

Escribe bootstrap_results/snn_vs_wann_allseeds/seed_summary_table.csv y lo imprime.
"""
from wasnn_paths import REPO as WASNN_REPO, SCRIPTS, WS, EVAL, ensure_workspace, sibling_workspace  # noqa: E402,F401
ensure_workspace()  # relative paths below are relative to runs/wann_ann/
import json
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import mannwhitneyu

ROOT = WS
SNN_ROOT = sibling_workspace("wann_snn")
OUT = ROOT / "bootstrap_results" / "snn_vs_wann_allseeds"
# tarea: (nombre, seed WANN del bootstrap, run_key SNN, rank SNN, seed SNN del bootstrap, CSV SNN)
TASKS = {
    "acrobot": ("Acrobot", 7, "acrobot_small_first_spike", 1, 1, "eval_results/eval_p3_weights/acrobot_best.csv"),
    "disc_mc": ("Mountain Car", 2, "disc_mc_small_rate_argmax_discrete", 1, 6,
                "eval_results/disc_mc_*_discrete/mountain_car_best.csv"),
    "car":     ("Racing Car", 7, "car_ttfs_first_spike_discrete", 0, 6,
                "eval_results/car_ttfs_first_spike_discrete/car_best.csv"),
}

rows = []
for task, (label, wann_best, rk, rank, snn_best, pattern) in TASKS.items():
    ps = pd.read_csv(OUT / task / "per_seed_summary.csv")
    run_key = json.loads((ROOT / "eval_results" / task / f"{task}_winner.json").read_text())["run_key"]
    wc = pd.read_csv(ROOT / "eval_results" / task / f"{task}_best.csv")
    wc = wc[wc["run_key"] == run_key].set_index("seed_idx")
    sc = pd.concat([pd.read_csv(c) for c in SNN_ROOT.glob(pattern)])
    sc = sc[(sc["run_key"] == rk) & (sc["rank"] == rank)].set_index("seed_idx")
    means = {a: ps[ps["agent"] == a].set_index("train_seed")["mean"] for a in ("wann", "wann_snn")}
    p = mannwhitneyu(means["wann_snn"], means["wann"], alternative="two-sided").pvalue
    for agent, name, best, meta in (("wann", "WANN", wann_best, wc), ("wann_snn", "WANN+SNN", snn_best, sc)):
        m = means[agent]
        rows.append({"task": label, "method": name, "mean": m.mean(), "std": m.std(), "median": m.median(),
                     "q1": m.quantile(.25), "q3": m.quantile(.75), "best_seed": best, "best": m[best],
                     "worst": m.min(), "neurons_median": meta["n_neurons"].median(),
                     "conns_median": meta["n_connections"].median(),
                     "neurons_best": meta.loc[best, "n_neurons"], "conns_best": meta.loc[best, "n_connections"],
                     "mannwhitney_p": p})
df = pd.DataFrame(rows)
df.to_csv(OUT / "seed_summary_table.csv", index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
print(df.round(3).to_string(index=False), file=sys.stdout)


# ── LaTeX (booktabs + multirow) ──────────────────────────────────────────────
def fmt(x, dec):
    s = f"{abs(x):,.{dec}f}".replace(",", "")
    return f"$-{s}$" if x < 0 else f"${s}$"


def pm(m, s, dec):
    ms = f"{abs(m):.{dec}f}"
    return f"${'-' if m < 0 else ''}{ms} \\pm {s:.{dec}f}$"


lines = [
    r"\begin{table*}[t]",
    r"\centering",
    r"\caption{Comparison of WANN and WANN+SNN over the 11 independent training seeds of the best "
    r"configuration of each task. Every seed is evaluated at its own best shared weight over 100 "
    r"episodes with unseen environment seeds (1000--1099); values are environment returns (higher is "
    r"better). ``Best'' is the seed selected for the bootstrap comparison and ``Worst'' the lowest "
    r"seed mean. Nodes include the bias, input, hidden and output nodes; both size columns report the "
    r"median over seeds. $p$ is the two-sided Mann--Whitney $U$ test between the 11 per-seed means "
    r"of the two methods.}",
    r"\label{tab:seed_comparison}",
    r"\small",
    r"\begin{tabular}{llcccccc}",
    r"\toprule",
    r"Task & Method & Mean $\pm$ SD & Median [IQR] & Best & Worst & Nodes / Conn. & $p$ \\",
    r"\midrule",
]
for i, (label, g) in enumerate(df.groupby("task", sort=False)):
    dec = 0 if label == "Racing Car" else 1
    for j, (_, r) in enumerate(g.iterrows()):
        task_cell = f"\\multirow{{2}}{{*}}{{{label}}}" if j == 0 else ""
        p_cell = f"\\multirow{{2}}{{*}}{{${r['mannwhitney_p']:.3f}$}}" if j == 0 else ""
        lines.append(
            f"{task_cell} & {r['method']} & {pm(r['mean'], r['std'], dec)} & "
            f"{fmt(r['median'], dec)} [{fmt(r['q1'], dec)}, {fmt(r['q3'], dec)}] & "
            f"{fmt(r['best'], dec)} & {fmt(r['worst'], dec)} & "
            f"${int(r['neurons_median'])}$ / ${int(r['conns_median'])}$ & {p_cell} \\\\")
    if i < df["task"].nunique() - 1:
        lines.append(r"\midrule")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
(OUT / "seed_summary_table.tex").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
