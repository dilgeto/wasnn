#!/usr/bin/env python3
"""
bootstrap_compare_lib.py — funciones compartidas por los scripts
bootstrap_compare_{car,acrobot,disc_mc}_auto.py (adaptado de wann-cpp): estadística descriptiva,
bootstrap NO pareado (con y sin ajuste de signo), intervalos de confianza
por percentiles, gráficos, y guardado de resultados a CSV.

No se entrena ni evalúa nada acá — cada script de tarea provee sus propias
funciones de evaluación y llama a run_comparison() con los vectores de reward ya
calculados. "wann" es la red ANN evolucionada por este repo; "ann"/baseline es el
agente de referencia (PPO/DQN). Sin baseline disponible, run_single() da solo el IC
bootstrap de la media del WANN.
"""
from wasnn_paths import REPO as WASNN_REPO, SCRIPTS, WS, EVAL, ensure_workspace, sibling_workspace  # noqa: E402,F401
ensure_workspace()  # relative paths below are relative to runs/wann_ann/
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


def bootstrap_unpaired(rewards_wann: np.ndarray, rewards_base: np.ndarray,
                       n_resamples: int, rng: np.random.Generator):
    """Bootstrap NO pareado: cada lado se remuestrea con reemplazo por su
    cuenta (mismo tamaño que su muestra original), de forma independiente."""
    n_wann, n_base = len(rewards_wann), len(rewards_base)
    idx_wann = rng.integers(0, n_wann, size=(n_resamples, n_wann))
    idx_base = rng.integers(0, n_base, size=(n_resamples, n_base))

    boot_mean_wann = rewards_wann[idx_wann].mean(axis=1)
    boot_mean_base = rewards_base[idx_base].mean(axis=1)
    boot_diff  = boot_mean_wann - boot_mean_base
    boot_ratio = boot_mean_wann / boot_mean_base * 100.0
    return boot_mean_wann, boot_mean_base, boot_diff, boot_ratio


def signed_performance_pct(wbase_vals, base_vals):
    """% de rendimiento de WANN respecto al baseline, consciente del signo: 100%
    cuando wann==base, >100% cuando WANN es mejor (más cercano a 0 o mayor),
    <100% cuando es peor. Válido tanto para recompensas positivas (donde
    coincide exactamente con el ratio literal 100*wann/base, ya que
    abs(base)==base cuando base>0) como negativas (Acrobot/Mountain Car: más
    negativo=peor), donde el ratio literal 100*wann/base se invierte de
    sentido. Misma idea que scaled_target() en bootstrap_compare.py,
    aplicada a un ratio en vez de a un umbral."""
    return 100.0 * (1.0 + (wbase_vals - base_vals) / np.abs(base_vals))


def percentile_ci(x: np.ndarray, ci: float = 0.95) -> tuple[float, float]:
    alpha = 1.0 - ci
    lo, hi = np.percentile(x, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


# ── Publication style (English, serif, colour-blind-safe palette, PNG + vector PDF) ──
from matplotlib import font_manager
_serif = next((f for f in ("Times New Roman", "Liberation Serif", "DejaVu Serif")
               if any(f == x.name for x in font_manager.fontManager.ttflist)), "serif")
plt.rcParams.update({
    "font.family": "serif", "font.serif": [_serif], "mathtext.fontset": "stix",
    "font.size": 9, "axes.labelsize": 10, "axes.titlesize": 10, "axes.titleweight": "normal",
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "figure.titlesize": 11,
    "axes.linewidth": 0.8, "grid.linewidth": 0.5,
    "legend.frameon": True, "legend.framealpha": 0.9, "legend.edgecolor": "0.8",
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
# Okabe-Ito: first agent (WANN / WANN+SNN) vermilion, second (baseline) blue
COLOR_A, COLOR_B, COLOR_BOOT = "#D55E00", "#0072B2", "#999999"


def _save(fig, out_path: Path) -> None:
    fig.tight_layout()
    fig.savefig(out_path)
    fig.savefig(Path(out_path).with_suffix(".pdf"))
    plt.close(fig)


def _panel_labels(axes) -> None:
    for ax, tag in zip(np.ravel(axes), "abcdefghijkl"):
        ax.text(-0.02, 1.04, f"({tag})", transform=ax.transAxes, fontsize=11,
                fontweight="bold", ha="right", va="bottom")


def draw_comparison(axes, rewards_wann: np.ndarray, rewards_base: np.ndarray,
                    boot_ratio_signed: np.ndarray, ci_lo: float, ci_hi: float, ci: float,
                    ann_label: str = "baseline", wann_label: str = "WANN") -> None:
    """Draw the four comparison panels on `axes`, a sequence of 4 axes: histogram of agent 1,
    histogram of agent 2, bootstrap distribution of the relative performance, box plot."""
    ax_a, ax_b, ax_boot, ax_box = axes

    # Same bin range for both top histograms so the x axis is aligned and bars comparable.
    combined_min = min(rewards_wann.min(), rewards_base.min())
    combined_max = max(rewards_wann.max(), rewards_base.max())
    shared_bins = np.linspace(combined_min, combined_max, 21)

    for ax, rewards, color, label in ((ax_a, rewards_wann, COLOR_A, wann_label),
                                      (ax_b, rewards_base, COLOR_B, ann_label)):
        ax.hist(rewards, bins=shared_bins, color=color, edgecolor="black", linewidth=0.5, alpha=0.85,
                label=f"Episodes ($n$ = {len(rewards)})")
        ax.axvline(rewards.mean(), color="black", linestyle="--", linewidth=1,
                   label=f"mean = {rewards.mean():.2f}")
        ax.set_title(f"Episode rewards: {label}")
        ax.set_xlabel("Reward")
        ax.set_ylabel("Frequency")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.35)
        ax.legend(loc="upper left")

    # Same x and y range in both top histograms for a direct comparison.
    shared_ylim = (0, max(ax_a.get_ylim()[1], ax_b.get_ylim()[1]))
    for ax in (ax_a, ax_b):
        ax.set_xlim(combined_min, combined_max)
        ax.set_ylim(shared_ylim)

    ax = ax_boot
    ax.hist(boot_ratio_signed, bins=40, color=COLOR_BOOT, edgecolor="black", linewidth=0.4, alpha=0.85,
            label="Bootstrap resamples")
    ax.axvline(90.0, color="#CC79A7", linestyle="--", linewidth=1.5, label="Minimum target (90%)")
    ax.axvline(ci_lo, color="black", linestyle=":", linewidth=1.3,
               label=f"{int(round(ci * 100))}% CI (percentiles {(1 - ci) / 2 * 100:.1f}/{(1 + ci) / 2 * 100:.1f})")
    ax.axvline(ci_hi, color="black", linestyle=":", linewidth=1.3)
    ax.set_title(f"Bootstrap of relative performance\n({wann_label} vs. {ann_label})")
    ax.set_xlabel("Relative performance (%)")
    ax.set_ylabel("Frequency")
    # Headroom so the legend does not cover the bars, whatever the distribution shape.
    ax.set_ylim(0, ax.get_ylim()[1] * 1.35)
    ax.legend(loc="upper left")

    ax = ax_box
    bp = ax.boxplot([rewards_wann, rewards_base], tick_labels=[wann_label, ann_label],
                    patch_artist=True, widths=0.6, medianprops=dict(color="black"),
                    flierprops=dict(markersize=3))
    for patch, color in zip(bp["boxes"], [COLOR_A, COLOR_B]):
        patch.set_facecolor(color)
        patch.set_edgecolor("black")
        patch.set_alpha(0.85)
    ax.set_title("Episode reward comparison")
    ax.set_ylabel("Reward")
    ax.grid(True, axis="y", alpha=0.3)


def make_plots(rewards_wann: np.ndarray, rewards_base: np.ndarray,
              boot_ratio_signed: np.ndarray, ci_lo: float, ci_hi: float, ci: float,
              out_path: Path, suptitle: str | None = None, ann_label: str = "baseline",
              wann_label: str = "WANN") -> None:
    """Four panels (see draw_comparison) in a 2x2 figure. `suptitle` is ignored (journal
    figures are captioned in the manuscript)."""
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.0))
    draw_comparison(axes.flat, rewards_wann, rewards_base, boot_ratio_signed, ci_lo, ci_hi, ci,
                    ann_label, wann_label)
    _panel_labels(axes)
    _save(fig, out_path)


def make_single_plot(rewards_wann: np.ndarray, boot_mean: np.ndarray, lo: float, hi: float,
                     ci: float, out_path: Path, wann_label: str = "WANN") -> None:
    """No baseline: episode histogram and bootstrap distribution of the mean reward."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    axes[0].hist(rewards_wann, bins=20, color=COLOR_A, edgecolor="black", linewidth=0.5, alpha=0.85,
                 label=f"Episodes ($n$ = {len(rewards_wann)})")
    axes[0].axvline(rewards_wann.mean(), color="black", linestyle="--", linewidth=1,
                    label=f"mean = {rewards_wann.mean():.2f}")
    axes[0].set_title(f"Episode rewards: {wann_label}")
    axes[0].legend(loc="upper left")
    axes[1].hist(boot_mean, bins=40, color=COLOR_BOOT, edgecolor="black", linewidth=0.4, alpha=0.85,
                 label="Bootstrap resamples")
    axes[1].axvline(lo, color="black", linestyle=":", linewidth=1.3,
                    label=f"{int(round(ci * 100))}% CI = [{lo:.1f}, {hi:.1f}]")
    axes[1].axvline(hi, color="black", linestyle=":", linewidth=1.3)
    axes[1].set_title("Bootstrap distribution of the mean reward")
    axes[1].legend(loc="upper left")
    for ax in axes:
        ax.set_xlabel("Reward")
        ax.set_ylabel("Frequency")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
    _panel_labels(axes)
    _save(fig, out_path)


def build_arg_parser(doc: str, default_out_dir: str | None) -> argparse.ArgumentParser:
    """default_out_dir=None (used by bootstrap_auto_lib.py's *_auto.py scripts,
    which derive the actual default from --run-key after parsing) leaves
    --out-dir defaulting to None instead of a fixed string."""
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=100,
                    help="Episodios a evaluar por agente (default: 100)")
    ap.add_argument("--seed0", type=int, default=0,
                    help="Primera seed de entorno (default: 0)")
    ap.add_argument("--resamples", type=int, default=10000,
                    help="Remuestreos bootstrap (default: 10000, mínimo 10000)")
    ap.add_argument("--ci", type=float, default=0.95,
                    help="Nivel de confianza (default: 0.95)")
    ap.add_argument("--rng-seed", type=int, default=0,
                    help="Semilla del generador aleatorio del bootstrap (default: 0)")
    ap.add_argument("--omp", type=int, default=None,
                    help="OMP_NUM_THREADS para el binario WANN (default: cpu_count)")
    ap.add_argument("--timeout", type=int, default=None,
                    help="Timeout en segundos por evaluación (default: sin límite)")
    out_dir_help = (f"Directorio de salida (default: {default_out_dir}/)" if default_out_dir
                    else "Directorio de salida (default: bootstrap_results/<run_key>/)")
    ap.add_argument("--out-dir", default=default_out_dir, dest="out_dir", help=out_dir_help)
    return ap


def run_comparison(rewards_wann: np.ndarray, rewards_base: np.ndarray, args: argparse.Namespace,
                   suptitle: str, plot_stem: str, ann_label: str = "baseline",
                   wann_label: str = "WANN", wann_agent: str = "wann",
                   base_agent: str = "baseline") -> None:
    """Calcula estadísticas + bootstrap, imprime el resumen, guarda los CSV
    y genera el gráfico — igual para cualquier tarea."""
    if args.resamples < 10000:
        raise SystemExit("--resamples debe ser al menos 10000.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stats_wann = describe(rewards_wann)
    stats_base = describe(rewards_base)
    ratio_point        = stats_wann["mean"] / stats_base["mean"] * 100.0
    ratio_signed_point = float(signed_performance_pct(stats_wann["mean"], stats_base["mean"]))

    rng = np.random.default_rng(args.rng_seed)
    boot_mean_wann, boot_mean_base, boot_diff, boot_ratio = bootstrap_unpaired(
        rewards_wann, rewards_base, args.resamples, rng)
    boot_ratio_signed = signed_performance_pct(boot_mean_wann, boot_mean_base)

    diff_ci_lo, diff_ci_hi = percentile_ci(boot_diff, args.ci)
    ratio_ci_lo, ratio_ci_hi = percentile_ci(boot_ratio, args.ci)
    ratio_signed_ci_lo, ratio_signed_ci_hi = percentile_ci(boot_ratio_signed, args.ci)
    prob_ge_90 = float(np.mean(boot_ratio_signed >= 90.0))
    meets_90 = ratio_signed_ci_lo >= 90.0
    # alpha resultante: nivel de significancia de una cola al que el objetivo
    # (>=90%) queda justo en el borde del intervalo bootstrap (menor = más
    # confianza) — misma idea que alpha_result en bootstrap_compare.py.
    alpha_result = float(np.mean(boot_ratio_signed < 90.0))

    # ── Salida por consola ───────────────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"  {suptitle}")
    print(f"{'='*70}")
    print(f"  {wann_label}  (n={stats_wann['n_episodes']}): "
          f"media={stats_wann['mean']:.4f} ± {stats_wann['std']:.4f}  "
          f"mediana={stats_wann['median']:.4f}  min={stats_wann['min']:.4f}  max={stats_wann['max']:.4f}")
    print(f"  {ann_label}  (n={stats_base['n_episodes']}): "
          f"media={stats_base['mean']:.4f} ± {stats_base['std']:.4f}  "
          f"mediana={stats_base['median']:.4f}  min={stats_base['min']:.4f}  max={stats_base['max']:.4f}")
    print(f"  % rendimiento consciente del signo (100%=igual, >100%={wann_label} mejor) = "
          f"{ratio_signed_point:.2f}%")
    print(f"  IC{int(args.ci*100)}% bootstrap del % rendimiento (con signo) = "
          f"[{ratio_signed_ci_lo:.2f}%, {ratio_signed_ci_hi:.2f}%]")
    print(f"  [ref.] % rendimiento literal (mean {wann_label} / mean {ann_label} × 100, SIN ajuste "
          f"de signo — engañoso con reward negativo) = {ratio_point:.2f}%  "
          f"IC{int(args.ci*100)}%=[{ratio_ci_lo:.2f}%, {ratio_ci_hi:.2f}%]")
    print(f"  IC{int(args.ci*100)}% bootstrap de la diferencia ({wann_label}-{ann_label}) = "
          f"[{diff_ci_lo:.4f}, {diff_ci_hi:.4f}]")
    print(f"  P(bootstrap) de que % rendimiento (con signo) >= 90% = {prob_ge_90:.4f}")
    print(f"  ¿Límite inferior del IC del % rendimiento (con signo) >= 90%? "
          f"{'SÍ' if meets_90 else 'NO'} ({ratio_signed_ci_lo:.2f}% {'>=' if meets_90 else '<'} 90%)")
    print(f"  alpha resultante (P bootstrap de que % rendimiento < 90%) = {alpha_result:.4f}  "
          f"(se exige alpha<={1 - args.ci:.2f} para IC{int(args.ci*100)}%)")
    print(f"{'='*70}")

    # ── Guardar resultados ───────────────────────────────────────────────
    rewards_df = pd.concat([
        pd.DataFrame({"agent": wann_agent, "episode": np.arange(len(rewards_wann)),
                     "seed": args.seed0 + np.arange(len(rewards_wann)), "reward": rewards_wann}),
        pd.DataFrame({"agent": base_agent, "episode": np.arange(len(rewards_base)),
                     "seed": args.seed0 + np.arange(len(rewards_base)), "reward": rewards_base}),
    ], ignore_index=True)
    rewards_df.to_csv(out_dir / "rewards.csv", index=False)

    boot_df = pd.DataFrame({
        "boot_mean_wann": boot_mean_wann,
        "boot_mean_base": boot_mean_base,
        "boot_diff":     boot_diff,
        "boot_ratio_pct_literal": boot_ratio,
        "boot_ratio_pct_signed":  boot_ratio_signed,
    })
    boot_df.to_csv(out_dir / "bootstrap_samples.csv", index=False)

    summary_df = pd.DataFrame([
        {"agent": wann_agent, **stats_wann},
        {"agent": base_agent, **stats_base},
    ])
    summary_df.to_csv(out_dir / "summary_stats.csv", index=False)

    ci_df = pd.DataFrame([{
        "ratio_literal_point_pct": ratio_point,
        "ratio_literal_ci_lo_pct": ratio_ci_lo,
        "ratio_literal_ci_hi_pct": ratio_ci_hi,
        "ratio_signed_point_pct":  ratio_signed_point,
        "ratio_signed_ci_lo_pct":  ratio_signed_ci_lo,
        "ratio_signed_ci_hi_pct":  ratio_signed_ci_hi,
        "diff_point":        stats_wann["mean"] - stats_base["mean"],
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
    make_plots(rewards_wann, rewards_base, boot_ratio_signed,
              ratio_signed_ci_lo, ratio_signed_ci_hi, args.ci,
              plot_path, suptitle, ann_label, wann_label)

    print(f"\nResultados guardados en {out_dir}/:")
    print("  rewards.csv, bootstrap_samples.csv, summary_stats.csv, ci_results.csv")
    print(f"  {plot_path}")


def run_single(rewards_wann: np.ndarray, args: argparse.Namespace, suptitle: str,
               plot_stem: str, wann_label: str = "WANN") -> None:
    """Sin baseline disponible: IC bootstrap (percentiles) de la media del WANN, mismos CSV y un
    gráfico con el histograma de episodios y la distribución bootstrap de la media."""
    if args.resamples < 10000:
        raise SystemExit("--resamples debe ser al menos 10000.")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stats = describe(rewards_wann)
    rng = np.random.default_rng(args.rng_seed)
    boot_mean = rewards_wann[rng.integers(0, len(rewards_wann), size=(args.resamples, len(rewards_wann)))].mean(axis=1)
    lo, hi = percentile_ci(boot_mean, args.ci)

    print(f"\n{'='*70}\n  {suptitle}\n{'='*70}")
    print(f"  {wann_label}  (n={stats['n_episodes']}): media={stats['mean']:.4f} ± {stats['std']:.4f}  "
          f"mediana={stats['median']:.4f}  min={stats['min']:.4f}  max={stats['max']:.4f}")
    print(f"  IC{int(args.ci*100)}% bootstrap de la media = [{lo:.4f}, {hi:.4f}]")
    print(f"{'='*70}")

    pd.DataFrame({"agent": "wann", "episode": np.arange(len(rewards_wann)),
                  "seed": args.seed0 + np.arange(len(rewards_wann)), "reward": rewards_wann}
                 ).to_csv(out_dir / "rewards.csv", index=False)
    pd.DataFrame({"boot_mean_wann": boot_mean}).to_csv(out_dir / "bootstrap_samples.csv", index=False)
    pd.DataFrame([{"agent": "wann", **stats}]).to_csv(out_dir / "summary_stats.csv", index=False)
    pd.DataFrame([{"mean": stats["mean"], "ci_lo": lo, "ci_hi": hi, "ci_level": args.ci,
                   "n_resamples": args.resamples, "n_episodes": len(rewards_wann)}]
                 ).to_csv(out_dir / "ci_results.csv", index=False)

    plot_path = out_dir / f"{plot_stem}.png"
    make_single_plot(rewards_wann, boot_mean, lo, hi, args.ci, plot_path, wann_label)
    print(f"\nResultados guardados en {out_dir}/: rewards.csv, bootstrap_samples.csv, "
          f"summary_stats.csv, ci_results.csv, {plot_path.name}")
