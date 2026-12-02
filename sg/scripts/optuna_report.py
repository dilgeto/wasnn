"""Summarises a scripts/optuna_search.py study and, optionally, validates the best ones with more seeds.

    python scripts/optuna_report.py pend-f1                       # top 10 + importances + commands
    python scripts/optuna_report.py pend-f1 --top 5 --plot        # + optuna/<study>.png (matplotlib)
    python scripts/optuna_report.py pend-f1 --validate 3                 # retrains the top 3 with 11 seeds (100-110)
    python scripts/optuna_report.py pend-f1 --validate 3 --jobs 12       # ... 12 runs at a time

Validation is K x 11 independent runs: they are launched in parallel, each in its own process with 1 torch
thread. `--jobs 0` (default) uses the maximum that fits: min(runs, available cores, free RAM / ~1.2 GB
per run on CPU or ~2 GB on CUDA).
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import optuna

COMPLETE = optuna.trial.TrialState.COMPLETE


def auto_jobs(n_runs: int, device: str) -> int:
    """Simultaneous runs that fit: available cores and free RAM (~1.2 GB per run on CPU, ~2 GB on CUDA)."""
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    try:
        kb = next(int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemAvailable"))
        by_ram = int(kb / 1024 / 1024 / (2.0 if device.startswith("cuda") else 1.2))
    except (OSError, StopIteration, ValueError):
        by_ram = cpus
    return max(1, min(n_runs, cpus, by_ram))


def base_device(argv: list[str]) -> str:
    return next((argv[i + 1] for i in range(len(argv) - 1, -1, -1) if argv[i] == "--device"), "auto")


def run_one(argv: list[str], name: str, out: str) -> dict:
    """One sgrl.train run in its own process (1 torch thread); returns its final_eval.json."""
    log = Path(out, "_logs", f"{name}.log")
    log.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    with open(log, "w") as f:
        r = subprocess.run([sys.executable, "-m", "sgrl.train", *argv, "--threads", "1", "--name", name, "--out", out],
                           stdout=f, stderr=subprocess.STDOUT, env=env)
    if r.returncode != 0:
        raise RuntimeError(f"{name} finished with code {r.returncode}; check {log}")
    return json.loads(Path(out, name, "final_eval.json").read_text())

# --- plots (own matplotlib: optuna.visualization.matplotlib draws on new figures and left ours empty) ---
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e3e2de", "#fcfcfb"   # reference palette tokens (light mode)
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#b8b7b0"                      # emphasis, search value, context


def _style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.title.set_color(INK)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)


def plot_study(study, path: str):
    """History (best so far), importance of each parameter and value against the most important parameter."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sign = -1.0 if study.direction == optuna.study.StudyDirection.MAXIMIZE else 1.0
    comp = sorted((t for t in study.trials if t.state == COMPLETE), key=lambda t: t.datetime_complete)
    npruned = sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)
    vals = np.array([t.value for t in comp])
    best = np.maximum.accumulate(vals) if sign < 0 else np.minimum.accumulate(vals)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), facecolor=SURFACE)

    ax = axes[0]
    ax.scatter(np.arange(1, len(vals) + 1), vals, s=14, color=GRAY, edgecolors=SURFACE, linewidths=0.8, zorder=2)
    ax.step(np.arange(1, len(vals) + 1), best, where="post", color=BLUE, linewidth=2, zorder=3)
    ax.annotate(f"best {best[-1]:.4g}", (len(vals), best[-1]), xytext=(-6, 8), textcoords="offset points",
                ha="right", fontsize=9, color=INK)
    ax.set_title(f"{study.study_name}: history ({len(comp)} completed, {npruned} pruned)", fontsize=10)
    ax.set_xlabel("finished trials (in order of finishing)")
    ax.set_ylabel("value (higher = better)" if sign < 0 else "value (lower = better)")
    _style(ax)

    ax = axes[1]
    try:
        imp = optuna.importance.get_param_importances(study, target=lambda t: sign * t.value if t.state == COMPLETE else None)
        names, vs = list(imp)[::-1], list(imp.values())[::-1]
        ax.barh(names, vs, height=0.55, color=BLUE)
        for y, v in enumerate(vs):
            ax.text(v + 0.01, y, f"{v:.2f}", va="center", fontsize=8, color=INK)
        ax.set_xlim(0, max(vs) * 1.18)
        ax.set_xlabel("importance (what explains the good values)")
    except Exception as e:  # few data points or constant parameters
        names = []
        ax.text(0.5, 0.5, f"no importances:\n{e}", ha="center", va="center", fontsize=8, color=MUTED, transform=ax.transAxes)
    ax.set_title("importance of each parameter", fontsize=10)
    _style(ax)
    ax.grid(False, axis="y")

    ax = axes[2]
    if names:
        p = names[-1]  # the most important one
        x = np.array([t.params[p] for t in comp], dtype=float)
        top = vals >= np.quantile(vals, 0.9) if sign < 0 else vals <= np.quantile(vals, 0.1)
        ax.scatter(x[~top], vals[~top], s=18, color=GRAY, edgecolors=SURFACE, linewidths=0.8, zorder=2)
        ax.scatter(x[top], vals[top], s=26, color=BLUE, edgecolors=SURFACE, linewidths=0.8, zorder=3)
        if x.min() > 0 and x.max() / x.min() > 20:
            ax.set_xscale("log")
        ax.set_xlabel(p)
        ax.set_ylabel("value")
        ax.set_title(f"value against {p} (blue = best 10 %)", fontsize=10)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def plot_validation(study_name: str, summary: dict, path: str):
    """Final return of each validation seed per trial, with the mean ± standard error and the search value."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    rows = sorted(summary.items(), key=lambda kv: -kv[1]["mean"])
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(1.6 * len(rows) + 2.5, 4.8), facecolor=SURFACE)
    for i, (t, v) in enumerate(rows):
        f = np.array(v["finals"])
        ax.scatter(i + rng.uniform(-0.17, 0.17, len(f)), f, s=16, color=GRAY, edgecolors=SURFACE, linewidths=0.8, zorder=2)
        se = f.std(ddof=1) / np.sqrt(len(f)) if len(f) > 1 else 0.0
        ax.errorbar(i, f.mean(), yerr=se, color=BLUE, linewidth=1.8, capsize=4, zorder=3)
        ax.scatter(i, f.mean(), s=70, marker="D", color=BLUE, edgecolors=SURFACE, linewidths=1.5, zorder=4)
        ax.scatter(i, v["search_value"], s=70, marker="o", facecolors="none", edgecolors=ORANGE, linewidths=2, zorder=4)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([f"trial {t}\nμ {v['mean']:.1f}" for t, v in rows], fontsize=8)
    ax.set_ylabel("final return (higher = better)")
    n = len(rows[0][1]["finals"])
    ax.set_title(f"{study_name}: validation with {n} new seeds per trial (sorted by mean)", fontsize=10)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=GRAY, markersize=5, label="seed"),
                       Line2D([], [], marker="D", ls="-", color=BLUE, markersize=6, label="mean ± standard error"),
                       Line2D([], [], marker="o", ls="", markerfacecolor="none", markeredgecolor=ORANGE, markeredgewidth=2,
                              markersize=7, label="value in the search (1 seed)")],
              frameon=False, fontsize=8, labelcolor=INK, loc="best")
    _style(ax)
    ax.grid(False, axis="x")
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("study")
    ap.add_argument("--storage", default=None)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--plot", action="store_true", help="history, importances and parallel coordinates")
    ap.add_argument("--validate", type=int, default=0, metavar="K", help="retrain the K best trials")
    ap.add_argument("--seeds", default="100,101,102,103,104,105,106,107,108,109,110",
                    help="validation seeds (default 11, far from the 0, 1, ... of the search)")
    ap.add_argument("--out", default="runs", help="runs folder of the validation")
    ap.add_argument("--jobs", type=int, default=0, help="simultaneous validation runs (0 = as many as fit)")
    ap.add_argument("--device", default=None, help="overrides the base config's --device in the validation (e.g. cpu)")
    a = ap.parse_args()

    storage = a.storage or f"sqlite:///optuna/{a.study}.db"
    study = optuna.load_study(study_name=a.study, storage=storage)
    base = study.user_attrs.get("base_argv", "")
    trials = [t for t in study.trials if t.state == COMPLETE]
    pruned = sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)
    print(f"{a.study}: {len(trials)} completed, {pruned} pruned, {len(study.trials) - len(trials) - pruned} others")
    print(f"base (fixed): {base}\nsearched: {study.user_attrs.get('params')}  ·  seeds/trial: "
          f"{study.user_attrs.get('seeds_per_trial')}  ·  score = "
          f"{'mean of the whole curve' if study.user_attrs.get('score') == 'auc' else 'mean of the last ' + str(study.user_attrs.get('last_k')) + ' evals'}\n")
    if not trials:
        return
    top = sorted(trials, key=lambda t: t.value, reverse=True)[: max(a.top, a.validate)]

    names = list(top[0].params)
    print(f"{'#':>4} {'value':>9}  " + "  ".join(f"{n:>11}" for n in names))
    for t in top[: a.top]:
        print(f"{t.number:>4} {t.value:9.1f}  " + "  ".join(f"{t.params.get(n, float('nan')):>11.4g}" for n in names))

    if len(trials) >= 10:
        try:
            # The default evaluator (PedANOVA) measures what explains the LOW values of the objective: in studies that
            # maximise the sign must be inverted so that it measures what explains the high values.
            sign = -1.0 if study.direction == optuna.study.StudyDirection.MAXIMIZE else 1.0
            imp = optuna.importance.get_param_importances(study, target=lambda t: sign * t.value if t.state == COMPLETE else None)
            print("\nimportance of each parameter (fANOVA):")
            for k, v in imp.items():
                print(f"  {k:<16} {v:.2f}")
        except Exception as e:  # few data points or constant parameters
            print(f"\n(no importances: {e})")

    best = top[0]
    print(f"\nmejor: python -m sgrl.train {base} {best.user_attrs['flags']} --seed 1 --name {a.study}-best")

    if a.plot:
        Path("optuna").mkdir(exist_ok=True)
        plot_study(study, f"optuna/{a.study}.png")
        print(f"figure -> optuna/{a.study}.png")
        vj = Path(a.out, f"{a.study}-validation.json")
        if vj.exists():
            plot_validation(a.study, json.loads(vj.read_text()), f"{a.out}/{a.study}-validation.png")
            print(f"figure -> {a.out}/{a.study}-validation.png")

    if a.validate:
        seeds = [int(x) for x in a.seeds.split(",")]
        device_flag = ["--device", a.device] if a.device else []
        runs = []  # (trial, seed, name, argv): all independent
        for t in top[: a.validate]:
            argv = [*shlex.split(base), *shlex.split(t.user_attrs["flags"]), *device_flag]
            runs += [(t, sd, f"{a.study}-t{t.number}-s{sd}", [*argv, "--seed", str(sd)]) for sd in seeds]
        jobs = a.jobs if a.jobs > 0 else auto_jobs(len(runs), a.device or base_device(shlex.split(base)))
        jobs = max(1, min(jobs, len(runs)))
        print(f"\nvalidation: {len(runs)} runs ({a.validate} trials x {len(seeds)} seeds), {jobs} at a time", flush=True)
        finals = {t.number: {} for t in top[: a.validate]}
        failed = []
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            futs = {pool.submit(run_one, argv, name, a.out): (t, sd, name) for t, sd, name, argv in runs}
            for i, fut in enumerate(as_completed(futs), 1):
                t, sd, name = futs[fut]
                try:
                    finals[t.number][sd] = fut.result()["return_mean"]
                    print(f"  [{i}/{len(runs)}] {name}: {finals[t.number][sd]:.1f}", flush=True)
                except Exception as e:  # noqa: BLE001
                    failed.append(name)
                    print(f"  [{i}/{len(runs)}] {name}: FAILED ({e})", file=sys.stderr, flush=True)
        summary = {}
        for t in top[: a.validate]:
            vals = [finals[t.number][sd] for sd in seeds if sd in finals[t.number]]  # in the order of --seeds
            if not vals:
                continue
            summary[t.number] = dict(search_value=t.value, finals=vals, mean=float(np.mean(vals)), std=float(np.std(vals)))
            print(f"trial {t.number}: search {t.value:.1f} -> validation {np.mean(vals):.1f} ± {np.std(vals):.1f} "
                  f"({len(vals)}/{len(seeds)} seeds)")
        Path(a.out, f"{a.study}-validation.json").write_text(json.dumps(summary, indent=2))
        if failed:
            raise SystemExit(f"{len(failed)} runs failed: {', '.join(failed)}")

if __name__ == "__main__":
    main()
