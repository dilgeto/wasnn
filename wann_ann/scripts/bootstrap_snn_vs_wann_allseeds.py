#!/usr/bin/env python3
"""
bootstrap_snn_vs_wann_allseeds.py — como bootstrap_compare_snn_vs_wann.py, pero en vez de usar solo
el mejor modelo (seed, peso) de cada método usa las 11 seeds de entrenamiento del rank ganador, cada
una con su propio mejor peso compartido (el de su *_best.csv). Los episodios de las 11 seeds se juntan
(--n episodios por seed, las mismas seeds de entorno para todos los modelos) y sobre ese conjunto se
hace el mismo bootstrap no pareado. Después arma una macrofigura con una fila por tarea
(Acrobot, Mountain Car, Racing Car) y 3 paneles por fila (histograma superpuesto, bootstrap sin línea del 90 %, boxplot).

  WANN      eval_results/<tarea>/<tarea>_best.csv  (rank ganador de eval_results/<tarea>/<tarea>_winner.json)
  WANN+SNN  mismo CSV de wann-cpp que bootstrap_compare_snn_vs_wann.py (ver SNN_CSV): run_key y rank
            de la fila de mayor reward, todas sus seeds

Nota: los episodios de una misma seed comparten modelo, así que no son independientes entre sí; el
bootstrap remuestrea episodios sueltos del conjunto junto.

Uso:
  python wann_ann/scripts/bootstrap_snn_vs_wann_allseeds.py                  # evalúa las 3 tareas + figura
  python wann_ann/scripts/bootstrap_snn_vs_wann_allseeds.py --figure-only    # solo rehace la figura
"""
from wasnn_paths import REPO as WASNN_REPO, SCRIPTS, WS, EVAL, ensure_workspace, sibling_workspace  # noqa: E402,F401
ensure_workspace()  # relative paths below are relative to runs/wann_ann/
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_REPO_ROOT = WS
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bootstrap_auto_lib import eval_wann
from bootstrap_compare_lib import (COLOR_A, COLOR_B, COLOR_BOOT, _panel_labels, build_arg_parser,
                                   run_comparison)
from bootstrap_compare_snn_vs_wann import SNN_CSV, TASKS, eval_snn, pick_snn_winner
from eval_p3_weights import TASKS as WANN_TASKS
from eval_p3_weights import model_files

ROW_ORDER = ["acrobot", "disc_mc", "car"]          # Racing Car al final
OUT_ROOT = Path("bootstrap_results/snn_vs_wann_allseeds")


def snn_rows(snn_root: Path, snn_task: str, winner: pd.Series) -> pd.DataFrame:
    pattern = SNN_CSV.get(snn_task) or f"eval_results/eval_p3_weights/{snn_task}_best.csv"
    df = pd.concat([pd.read_csv(c) for c in sorted(snn_root.glob(pattern))], ignore_index=True)
    rows = df[(df["run_key"] == winner["run_key"]) & (df["rank"] == winner["rank"])]
    return rows.sort_values("seed_idx").reset_index(drop=True)


def wann_rows(task: str) -> pd.DataFrame:
    wj = json.loads((_REPO_ROOT / "eval_results" / task / f"{task}_winner.json").read_text())
    df = pd.read_csv(_REPO_ROOT / "eval_results" / task / f"{task}_best.csv")
    rows = df[(df["run_key"] == wj["run_key"]) & (df["rank"] == wj["rank"])]
    return rows.sort_values("seed_idx").reset_index(drop=True)


def run_task(task: str, args) -> None:
    snn_task, label = TASKS[task]
    snn_root = Path(args.wann_cpp).resolve()
    omp = args.omp or (os.cpu_count() or 4)
    print(f"\n=== {label} ===")
    winner = pick_snn_winner(snn_root, snn_task, args.snn_run_key, None)
    srows, wrows = snn_rows(snn_root, snn_task, winner), wann_rows(task)
    print(f"  WANN+SNN: {winner['run_key']} rank {winner['rank']}, {len(srows)} seeds; "
          f"WANN: {wrows.iloc[0]['run_key']} rank {wrows.iloc[0]['rank']}, {len(wrows)} seeds")

    parts = {"wann_snn": [], "wann": []}
    for _, w in srows.iterrows():
        print(f"  WANN+SNN seed {int(w['seed_idx']):2d} (w índice {int(w['weight_index'])}) ...", flush=True)
        parts["wann_snn"].append((int(w["seed_idx"]),
                                  eval_snn(snn_root, task, snn_task, w, args.n, args.seed0, omp, args.timeout)))
    for _, w in wrows.iterrows():
        model, cfg = model_files(w["run_key"], int(w["rank"]), int(w["seed_idx"]))
        print(f"  WANN     seed {int(w['seed_idx']):2d} (w índice {int(w['weight_index'])}) ...", flush=True)
        parts["wann"].append((int(w["seed_idx"]),
                              eval_wann(task, model, WANN_TASKS[task]["base_config"], str(cfg),
                                        int(w["weight_index"]), args.n, args.seed0, omp, args.timeout)))

    r_snn = np.concatenate([r for _, r in parts["wann_snn"]])
    r_ann = np.concatenate([r for _, r in parts["wann"]])
    args.out_dir = str(OUT_ROOT / task)
    run_comparison(r_snn, r_ann, args, suptitle=f"{label} — WANN+SNN vs WANN, {len(srows)} seeds",
                   plot_stem=f"{task}_snn_vs_wann_allseeds", ann_label="WANN", wann_label="WANN+SNN",
                   wann_agent="wann_snn", base_agent="wann")
    # rewards.csv de run_comparison numera episodios corridos; acá se guarda de qué seed es cada uno
    pd.DataFrame([{"agent": agent, "train_seed": ts, "env_seed": args.seed0 + i, "reward": float(x)}
                  for agent, lst in parts.items() for ts, r in lst for i, x in enumerate(r)]
                 ).to_csv(OUT_ROOT / task / "rewards.csv", index=False)
    per_seed = pd.DataFrame([{"agent": agent, "train_seed": ts, "mean": r.mean(), "std": r.std(ddof=1)}
                             for agent, lst in parts.items() for ts, r in lst])
    per_seed.to_csv(OUT_ROOT / task / "per_seed_summary.csv", index=False)


# Versión para la revista (Neural Networks): 190 mm de ancho, texto >= 7 pt, sans-serif (Liberation Sans ~ Arial), fuentes embebidas.
JOURNAL_RC = {
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
    "mathtext.bf": "Liberation Sans:bold",
    "font.size": 7, "axes.labelsize": 7.5, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "grid.linewidth": 0.4,
    "savefig.dpi": 600, "savefig.pad_inches": 0.03, "pdf.fonttype": 42, "ps.fonttype": 42,
}
JOURNAL_W = 7.48       # pulgadas = 190 mm (página completa)


def macro_figure(out: Path, journal: bool = False) -> None:
    """Una fila por tarea (ROW_ORDER), 3 paneles por fila: histograma superpuesto de ambos métodos,
    distribución bootstrap del rendimiento relativo (sin la línea del objetivo 90 %) y boxplot.
    journal=True: mismo contenido y datos, dibujado al tamaño final de la revista (ver JOURNAL_RC)."""
    with plt.rc_context(JOURNAL_RC if journal else {}):
        _macro_figure(out, journal)


def _macro_figure(out: Path, journal: bool) -> None:
    fig, axes = plt.subplots(len(ROW_ORDER), 3,
                             figsize=(JOURNAL_W, 2.45 * len(ROW_ORDER)) if journal else (8.6, 2.9 * len(ROW_ORDER)))
    for r, task in enumerate(ROW_ORDER):
        d = OUT_ROOT / task
        rewards = pd.read_csv(d / "rewards.csv")
        ci = pd.read_csv(d / "ci_results.csv").iloc[0]
        boot = pd.read_csv(d / "bootstrap_samples.csv")
        snn = rewards.loc[rewards["agent"] == "wann_snn", "reward"].to_numpy()
        ann = rewards.loc[rewards["agent"] == "wann", "reward"].to_numpy()
        lo, hi = float(ci["ratio_signed_ci_lo_pct"]), float(ci["ratio_signed_ci_hi_pct"])
        level = int(round(float(ci["ci_level"]) * 100))
        ax_h, ax_b, ax_x = axes[r]

        bins = np.linspace(min(snn.min(), ann.min()), max(snn.max(), ann.max()), 21)
        for x, color, label in ((snn, COLOR_A, "WANN+SNN"), (ann, COLOR_B, "WANN")):
            ax_h.hist(x, bins=bins, color=color, alpha=0.6, edgecolor="black", linewidth=0.4,
                      label=f"{label} ($n$ = {len(x)})")
            ax_h.axvline(x.mean(), color=color, linestyle="--", linewidth=1.4,
                         label=f"{label} mean = {x.mean():.2f}")
        ax_h.set_title("Episode rewards")
        ax_h.set_xlabel("Reward")
        ax_h.set_ylabel("Frequency")
        ax_h.set_xlim(bins[0], bins[-1])
        ax_h.set_ylim(0, ax_h.get_ylim()[1] * 1.9)
        ax_h.legend(loc="upper left", fontsize=7 if journal else 6.5)

        ax_b.hist(boot["boot_ratio_pct_signed"], bins=40, color=COLOR_BOOT, edgecolor="black",
                  linewidth=0.4, alpha=0.85, label="Bootstrap resamples")
        ax_b.axvline(lo, color="black", linestyle=":", linewidth=1.3, label=f"{level}% CI")
        ax_b.axvline(hi, color="black", linestyle=":", linewidth=1.3)
        ax_b.set_title("Bootstrap of relative performance\n(WANN+SNN vs. WANN)")
        ax_b.set_xlabel("Relative performance (%)")
        ax_b.set_ylabel("Frequency")
        ax_b.set_ylim(0, ax_b.get_ylim()[1] * 1.35)
        ax_b.legend(loc="upper left", fontsize=7 if journal else 6.5)

        bp = ax_x.boxplot([snn, ann], tick_labels=["WANN+SNN", "WANN"], patch_artist=True, widths=0.6,
                          medianprops=dict(color="black"), flierprops=dict(markersize=3))
        for patch, color in zip(bp["boxes"], [COLOR_A, COLOR_B]):
            patch.set_facecolor(color)
            patch.set_edgecolor("black")
            patch.set_alpha(0.85)
        ax_x.set_title("Episode reward comparison")
        ax_x.set_ylabel("Reward")
        ax_x.grid(True, axis="y", alpha=0.3)
        ax_h.annotate(TASKS[task][1], xy=(0, 0.5), xytext=(-0.42, 0.5), xycoords="axes fraction",
                      textcoords="axes fraction", rotation=90, va="center", ha="center",
                      fontsize=8 if journal else 11, fontweight="bold")
    _panel_labels(axes)
    if journal:                      # _panel_labels usa 11 pt fijo
        for t in [t for ax in np.ravel(axes) for t in ax.texts if t.get_text().startswith("(")]:
            t.set_fontsize(8)
    fig.tight_layout(h_pad=0.8, w_pad=0.8) if journal else fig.tight_layout()
    fig.savefig(out.with_suffix(".png"))
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    print(f"Figura: {out.with_suffix('.png')} (+ .pdf)")


def main() -> None:
    ap = build_arg_parser(__doc__, None)
    ap.add_argument("--task", choices=ROW_ORDER, nargs="+", default=ROW_ORDER)
    ap.add_argument("--wann-cpp", default=str(sibling_workspace("wann_snn")), dest="wann_cpp")
    ap.add_argument("--snn-run-key", default=None, dest="snn_run_key")
    ap.add_argument("--figure-only", action="store_true", help="No evalúa: rehace solo la macrofigura")
    ap.add_argument("--journal", action="store_true",
                    help="Rehace la macrofigura al tamaño de la revista (190 mm, texto >= 7 pt, sans-serif) y la guarda (png + pdf) en "
                         "--journal-out sin tocar bootstrap_macrofigure.*; implica --figure-only")
    ap.add_argument("--journal-out", type=Path, dest="journal_out",
                    default=sibling_workspace("wann_snn") / "graficos" / "paper" / "send_to_journal" / "figura_01")
    args = ap.parse_args()
    if args.journal:
        macro_figure(args.journal_out, journal=True)
        return
    if not args.figure_only:
        for task in args.task:
            run_task(task, args)
    macro_figure(OUT_ROOT / "bootstrap_macrofigure")


if __name__ == "__main__":
    main()
