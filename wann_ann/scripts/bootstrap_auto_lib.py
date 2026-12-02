#!/usr/bin/env python3
"""
bootstrap_auto_lib.py — logic shared by bootstrap_compare_{car,acrobot,disc_mc}_auto.py
(adapted from wann_snn). Given the run_key of an already trained Phase 3 run:

  Step 1  revalidates its models (eval_p3_weights.run_task) and picks the winning (seed, weight)
  Step 2  evaluates N episodes of that model and compares them by bootstrap against the baseline
          (PPO/DQN); without an available baseline it gives only the bootstrap CI of the WANN mean
  Step 3  (optional, --graphs) generates with graph.py the plots of the winning model in
          graficos/<task>/

Nothing is trained: only already trained models are evaluated. Each task script provides its
own eval_baseline() (the baseline differs per task).
"""
from wasnn_paths import REPO as WASNN_REPO, SCRIPTS, WS, EVAL, ensure_workspace, sibling_workspace  # noqa: E402,F401
ensure_workspace()  # relative paths below are relative to runs/wann_ann/
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from bootstrap_compare_lib import build_arg_parser, run_comparison, run_single
from eval_p3_weights import TASKS, model_files, run_task, weight_vals

REPO_ROOT = WS
BaselineFn = Callable[[int, int, "int | None"], np.ndarray]


class BaselineUnavailable(RuntimeError):
    """The baseline cannot be evaluated (binary/model/venv missing): we carry on without it."""


def build_auto_arg_parser(doc: str, task: str) -> argparse.ArgumentParser:
    ap = build_arg_parser(doc, None)
    ap.add_argument("--run-key", default=None, dest="run_key",
                    help=f"run_key of the Phase 3 run (default '{task}'; with --tag in "
                         f"screening_full.py, '{task}_<tag>')")
    ap.add_argument("--model", default=None, dest="model_path",
                    help="A loose *_best.out (trained with wann_<task> -o ...): skips the "
                         "revalidation and bootstraps that model with the weight of its .wi")
    ap.add_argument("--config", default=None, dest="config_path",
                    help="Base config for --model (default: p/<task>_ann.json)")
    ap.add_argument("--override", default=None, dest="override_path",
                    help="JSON override for --model")
    ap.add_argument("--seeds", type=int, default=11, help="Revalidation seeds in step 1 (default: 11)")
    ap.add_argument("--nreps", type=int, default=11, help="Episodes per seed in step 1 (default: 11)")
    ap.add_argument("--eval-jobs", type=int, default=4, dest="eval_jobs",
                    help="Models evaluated in parallel in step 1 (default: 4)")
    ap.add_argument("--eval-omp", type=int, default=None, dest="eval_omp",
                    help="OMP_NUM_THREADS per run in step 1 (default: cpu_count // eval_jobs)")
    ap.add_argument("--eval-timeout", type=int, default=None, dest="eval_timeout")
    ap.add_argument("--eval-out-dir", default=None, dest="eval_out_dir",
                    help="Output of step 1 (default: eval_results/<run_key>/)")
    ap.add_argument("--skip-revalidation", action="store_true", dest="skip_revalidation",
                    help=f"Reuse <eval-out-dir>/{task}_best.csv if it exists and jump to the bootstrap")
    ap.add_argument("--seed-idx", type=int, default=None, dest="seed_idx",
                    help="Pin the bootstrap to this model (training seed of the winning rank) "
                         "instead of choosing the one with the highest reward")
    ap.add_argument("--weight-index", type=int, default=None, dest="weight_index_override",
                    help="With --seed-idx or --model: shared-weight index to evaluate")
    ap.add_argument("--graphs", action=argparse.BooleanOptionalAction, default=True,
                    help="Generate the plots of the winning model with graph.py (default: yes)")
    ap.add_argument("--graphs-dir", default=None, dest="graphs_dir",
                    help="Destination of the plots (default: graficos/<task>/<run_key>/)")
    return ap


def pick_winner(df: pd.DataFrame) -> pd.Series:
    """Row (model/weight) with the highest revalidated reward; warns if the second one is within 1 std."""
    ranked = df.sort_values("reward", ascending=False).reset_index(drop=True)
    w = ranked.iloc[0]
    print(f"\nWinner: run_key={w['run_key']}  rank={w['rank']}  seed_idx={w['seed_idx']}  "
          f"weight={w['weight_value']:g}  reward={w['reward']:.4f} ± {w['reward_std']:.4f}")
    if len(ranked) > 1:
        r2 = ranked.iloc[1]
        gap = w["reward"] - r2["reward"]
        if gap < w["reward_std"]:
            print(f"[WARNING] Technical tie: seed_idx={r2['seed_idx']} (weight={r2['weight_value']:g}) "
                  f"came within {gap:.4f} of the winner (reward={r2['reward']:.4f} ± {r2['reward_std']:.4f}), "
                  f"within 1 std. With more --seeds/--nreps the decision would be less sensitive.")
    return w


def select_model(df: pd.DataFrame, task: str, seed_idx: int, weight_index: int | None) -> pd.Series:
    matches = df[df["seed_idx"] == seed_idx]
    if matches.empty:
        raise SystemExit(f"seed_idx={seed_idx} is not among the revalidated ones ({sorted(df['seed_idx'].unique())}).")
    m = matches.iloc[0].copy()
    print(f"\nPinned model: run_key={m['run_key']}  rank={m['rank']}  seed_idx={m['seed_idx']}  "
          f"weight={m['weight_value']:g}  reward={m['reward']:.4f} ± {m['reward_std']:.4f}")
    if weight_index is not None and weight_index != m["weight_index"]:
        wv = weight_vals(TASKS[task]["base_config"])[weight_index]
        print(f"  weight overridden: index {m['weight_index']} (w={m['weight_value']:g}) → "
              f"index {weight_index} (w={wv:g})")
        m["weight_index"], m["weight_value"] = weight_index, wv
    return m


def eval_wann(task: str, model_path: Path, config_path: str, override_path: str | None,
              weight_index: int, n: int, seed0: int, omp: int, timeout: int | None,
              reward: str | None = None) -> np.ndarray:
    """n episodes of the model (one episode per seed, --nreps 1) with the given weight."""
    td = TASKS[task]
    cmd = [td["executable"], "-f", str(model_path), "-d", str(config_path)]
    if override_path:
        cmd += ["-p", str(override_path)]
    cmd += ["--seeds", ",".join(str(seed0 + i) for i in range(n)),
            "--reward", reward or td["reward"], "--nreps", "1",
            "--episode-detail", "--weight-index", str(weight_index)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                          env={**os.environ, "OMP_NUM_THREADS": str(omp)})
    if proc.returncode != 0:
        print(proc.stderr, file=sys.stderr)
        raise RuntimeError("The WANN evaluation failed")
    from io import StringIO
    return pd.read_csv(StringIO(proc.stdout))["reward"].to_numpy(dtype=float)


def make_graphs(task: str, run_key: str, rank: int, seed_idx: int, out_dir: Path) -> None:
    """graph.py on the winning model (log/full_p3_<run_key>/rank<NN>_seed<NN>)."""
    prefix = Path("log") / f"full_p3_{run_key}" / f"rank{rank:02d}_seed{seed_idx:02d}"
    cmd = [sys.executable, str(SCRIPTS / "graph.py"), "--prefix", str(prefix), "--task", task,
           "--out-dir", str(out_dir)]
    print(f"\n── Plots of the winning model → {out_dir}/ ──")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"[WARNING] graph.py failed (matplotlib/graphviz installed?):\n{proc.stderr}", file=sys.stderr)
    else:
        print(proc.stdout.strip())


def compare(rewards_wann: np.ndarray, eval_baseline: BaselineFn | None, args: argparse.Namespace,
            base_desc: str, base_label: str, title: str, plot_stem: str) -> None:
    rewards_base = None
    if eval_baseline is not None:
        print(f"Evaluating baseline ({base_desc}): {args.n} episodes...")
        try:
            rewards_base = eval_baseline(args.n, args.seed0, args.timeout)
        except BaselineUnavailable as e:
            print(f"[WARNING] baseline not available ({e}); only the WANN bootstrap CI is computed.",
                  file=sys.stderr)
    if rewards_base is None:
        run_single(rewards_wann, args, suptitle=f"{title} — WANN (no baseline)", plot_stem=plot_stem)
    else:
        run_comparison(rewards_wann, rewards_base, args,
                       suptitle=f"{title} — WANN vs {base_label}, unpaired bootstrap",
                       plot_stem=f"{plot_stem}_vs_{base_label.lower()}", ann_label=base_label,
                       wann_label="WANN")


def run_auto_comparison(task: str, args: argparse.Namespace, eval_baseline: BaselineFn | None,
                        base_desc: str, base_label: str, task_label: str) -> None:
    td = TASKS[task]
    if args.model_path is not None and args.run_key is not None:
        raise SystemExit("--run-key and --model are mutually exclusive.")
    if args.weight_index_override is not None and args.seed_idx is None and args.model_path is None:
        raise SystemExit("--weight-index requires --seed-idx (or --model).")
    omp = args.omp or (os.cpu_count() or 4)

    # ── Loose model ──────────────────────────────────────────────────────
    if args.model_path is not None:
        model_path = Path(args.model_path)
        if not model_path.exists():
            raise SystemExit(f"--model does not exist: {model_path}")
        config = args.config_path or td["base_config"]
        wi = args.weight_index_override
        if wi is None:
            wi_path = model_path.with_suffix(".wi")
            if not wi_path.exists():
                raise SystemExit(f"--weight-index required: {wi_path} was not found")
            wi = int(wi_path.read_text().strip())
        wvalue = weight_vals(config)[wi]
        args.out_dir = args.out_dir or f"bootstrap_results/{model_path.stem}"
        print(f"\nLoose model: {model_path}  weight=index {wi} (w={wvalue:g})")
        rewards = eval_wann(task, model_path, config, args.override_path, wi, args.n, args.seed0, omp, args.timeout)
        compare(rewards, eval_baseline, args, base_desc, base_label,
                f"{task_label} ({model_path.stem})", model_path.stem)
        return

    # ── Phase 3 run (run_key) ────────────────────────────────────────────
    run_key = args.run_key or td["screening_prefix"]
    eval_out_dir = Path(args.eval_out_dir or f"eval_results/{run_key}")
    best_csv = eval_out_dir / f"{task}_best.csv"

    if args.skip_revalidation and best_csv.exists():
        print(f"── Step 1/2: --skip-revalidation, reusing {best_csv} ──")
        df = pd.read_csv(best_csv)
    else:
        if not Path(td["executable"]).exists():
            sys.exit(f"ERROR: {td['executable']} does not exist. Build first "
                     f"(cmake --build build --target {Path(td['executable']).name}).")
        eval_omp = args.eval_omp or max(1, (os.cpu_count() or 4) // args.eval_jobs)
        seeds = list(range(args.seed0, args.seed0 + args.seeds))
        print(f"── Step 1/2: revalidating models of {run_key} ({len(seeds)} seeds × {args.nreps} nreps) ──")
        df = run_task(task, seeds, args.nreps, args.eval_jobs, eval_omp, args.eval_timeout,
                      eval_out_dir, None, {run_key})
        if df.empty:
            sys.exit(f"ERROR: no Phase 3 models found for run_key={run_key}.")

    winner = (select_model(df, task, args.seed_idx, args.weight_index_override)
              if args.seed_idx is not None else pick_winner(df))
    rank, seed_idx, wi = int(winner["rank"]), int(winner["seed_idx"]), int(winner["weight_index"])
    model_path, cfg_path = model_files(run_key, rank, seed_idx)

    # The winner is recorded for reuse (generate_graphs.py, reports, ...)
    eval_out_dir.mkdir(parents=True, exist_ok=True)
    (eval_out_dir / f"{task}_winner.json").write_text(json.dumps({
        "task": task, "run_key": run_key, "rank": rank, "seed_idx": seed_idx, "weight_index": wi,
        "weight_value": float(winner["weight_value"]), "reward": float(winner["reward"]),
        "reward_std": float(winner["reward_std"]), "model": str(model_path), "config": str(cfg_path),
    }, indent=2))

    args.out_dir = args.out_dir or f"bootstrap_results/{run_key}"
    print(f"\n── Step 2/2: bootstrap ({args.n} episodes, {args.resamples} resamples) ──")
    print(f"Evaluating WANN ({run_key} rank={rank} seed_idx={seed_idx} w={winner['weight_value']:g} "
          f"[index {wi}]): {args.n} episodes...")
    rewards = eval_wann(task, model_path, td["base_config"], str(cfg_path), wi,
                        args.n, args.seed0, omp, args.timeout)
    compare(rewards, eval_baseline, args, base_desc, base_label,
            f"{task_label} ({run_key})", run_key)

    if args.graphs:
        make_graphs(task, run_key, rank, seed_idx,
                    Path(args.graphs_dir or f"graficos/{task_label.replace(' ', '_')}/{run_key}"))
