#!/usr/bin/env python3
"""
bootstrap_auto_lib.py — logic shared by bootstrap_compare_{car,acrobot,
mountain_car}_auto.py: given the run_key of an already trained phase 3
run, it revalidates its models (reuses eval_p3_weights.run_task), picks the
winning (seed, weight), and evaluates the winning SNN against N episodes for the
bootstrap (bootstrap_compare_lib.run_comparison does the statistics).

Each task script only needs to provide its own eval_ann() (the
ANN baseline differs per task: compiled binary for Car, Stable-Baselines3
DQN/PPO in another venv for Acrobot/Mountain Car) — everything else
(revalidation, winner selection, SNN evaluation, CLI, bootstrap)
is identical across tasks and lives here only once.

Nothing is trained here — it only revalidates and evaluates already trained models.
"""
from wasnn_paths import REPO as WASNN_REPO, SCRIPTS, WS, EVAL, ensure_workspace, sibling_workspace  # noqa: E402,F401
ensure_workspace()  # relative paths below are relative to runs/wann_snn/
import argparse
import concurrent.futures
import io
import os
import re
import subprocess
import sys
import threading
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from bootstrap_compare_lib import build_arg_parser, run_comparison
from eval_p3_weights import TASKS, run_task, weight_vals_for


def build_auto_arg_parser(doc: str, task: str) -> argparse.ArgumentParser:
    """Base parser (bootstrap_compare_lib.build_arg_parser, --out-dir without a
    fixed default) + the flags specific to the revalidation step. Each task script
    adds its ANN flags on top (--ann-*, --dqn-*, etc.)."""
    ap = build_arg_parser(doc, None)
    ap.add_argument("--run-key", default=None, dest="run_key",
                    help="run_key of the phase 3 run to validate (the same one "
                         "used in --tag/run_key of screening_full.py). "
                         "Required unless --model is passed (loose model, "
                         "trained outside the screening_full pipeline).")
    ap.add_argument("--model", default=None, dest="model_path",
                    help="Path to a *_best.out trained outside the "
                         "screening_full pipeline (no rank/seed_idx/p3_configs — e.g. "
                         "a loose run of wann_<task> with some -o "
                         "prefix). Mutually exclusive with --run-key/"
                         "--model-dir; skips the revalidation/selection of the "
                         "winner entirely and bootstraps that "
                         "model directly.")
    ap.add_argument("--model-dir", default=None, dest="model_dir",
                    help="Directory with several loose runs seed<NN>_best.out "
                         "(same pattern as -o log/<dir>/seed<NN> when training "
                         "wann_<task> by hand N times, without going through "
                         "screening_full) — revalidates the ones it finds and "
                         "bootstraps the one with the highest reward, like --run-key "
                         "but without requiring p3_configs. Mutually exclusive "
                         "with --run-key/--model.")
    ap.add_argument("--config", default=None, dest="config_path",
                    help="Base config to evaluate --model (default: the "
                         "task's base config, p/<task>_snn.json). Ignored "
                         "without --model.")
    ap.add_argument("--override", default=None, dest="override_path",
                    help="JSON override (file or inline string) applied on top of "
                         "--config, in case the ad-hoc run used different SNN "
                         "hyperparameters from the base config (window, tau, etc.). "
                         "Ignored without --model.")
    ap.add_argument("--seeds", type=int, default=11,
                    help="Revalidation seeds in step 1 (default: 11)")
    ap.add_argument("--nreps", type=int, default=11,
                    help="Episodes averaged per seed in step 1 (default: 11)")
    ap.add_argument("--eval-jobs", type=int, default=4, dest="eval_jobs",
                    help="Models evaluated in parallel in step 1 (default: 4)")
    ap.add_argument("--eval-omp", type=int, default=None, dest="eval_omp",
                    help="OMP_NUM_THREADS per run in step 1 "
                         "(default: cpu_count // eval_jobs)")
    ap.add_argument("--eval-timeout", type=int, default=None, dest="eval_timeout",
                    help="Timeout per run_key in step 1 (default: no limit)")
    ap.add_argument("--eval-out-dir", default=None, dest="eval_out_dir",
                    help="Output directory of step 1 "
                         "(default: eval_results/<run_key>/)")
    ap.add_argument("--skip-revalidation", action="store_true", dest="skip_revalidation",
                    help=f"If <eval-out-dir>/{task}_best.csv already exists from a previous "
                         f"run, reuse it and jump straight to the bootstrap.")
    ap.add_argument("--seed-idx", type=int, default=None, dest="seed_idx",
                    help="Pins the bootstrap to this specific model (the training seed "
                         "seed_idx within the winning rank of "
                         "--run-key) instead of letting pick_winner() automatically choose "
                         "the row with the highest reward among the "
                         "revalidated ones. Useful to isolate a specific model "
                         "(e.g. to control for its own window/hyperparameters) "
                         "instead of comparing against the one that wins by chance of "
                         "revalidation.")
    ap.add_argument("--weight-index", type=int, default=None, dest="weight_index_override",
                    help="Together with --seed-idx: evaluates that model with this "
                         "shared-weight index instead of the one the revalidation "
                         "recorded as best for that seed. Together with --model: "
                         "weight index to evaluate (default: inferred from "
                         "<model>.wi if it exists, as left by wann_<task>).")
    return ap


def revalidate(task: str, run_key: str, seeds: list[int], nreps: int, jobs: int,
               omp: int, timeout: int | None, out_dir: Path) -> pd.DataFrame:
    """Step 1: reuses eval_p3_weights.run_task() to revalidate all the
    models of the winning rank of run_key. Returns the complete DataFrame
    (one row per training seed)."""
    td = TASKS[task]
    if not Path(td["executable"]).exists():
        print(f"ERROR: {td['executable']} does not exist. Build first "
              f"(cd build && ninja {Path(td['executable']).name}).", file=sys.stderr)
        sys.exit(1)

    print(f"── Step 1/2: revalidating models of {run_key} "
          f"({len(seeds)} seeds × {nreps} nreps) ──")
    df = run_task(task, seeds, nreps, jobs, omp, timeout, out_dir,
                  reward_override=None, run_keys={run_key})
    if df.empty:
        print(f"ERROR: no phase 3 models found for run_key={run_key} "
              f"(did you run 'screening_full.py --mode phase3 --tag ...' for this "
              f"run?).", file=sys.stderr)
        sys.exit(1)
    return df


def pick_winner(df: pd.DataFrame) -> pd.Series:
    """Picks the row (model/weight) with the highest reward; warns if the runner-up
    is within 1 std of the winner (technical tie)."""
    ranked = df.sort_values("reward", ascending=False).reset_index(drop=True)
    winner = ranked.iloc[0]
    print(f"\nWinner: run_key={winner['run_key']}  rank={winner['rank']}  "
          f"seed_idx={winner['seed_idx']}  weight={winner['weight_value']:g}  "
          f"reward={winner['reward']:.4f} ± {winner['reward_std']:.4f}")

    if len(ranked) > 1:
        runner_up = ranked.iloc[1]
        gap = winner["reward"] - runner_up["reward"]
        if gap < winner["reward_std"]:
            print(f"[WARNING] Technical tie: seed_idx={runner_up['seed_idx']} "
                  f"(weight={runner_up['weight_value']:g}) came within {gap:.4f} of the "
                  f"winner — reward={runner_up['reward']:.4f} ± "
                  f"{runner_up['reward_std']:.4f}, within 1 std. Consider "
                  f"running with more --seeds/--nreps if this decision is sensitive.")
    return winner


def select_model(df: pd.DataFrame, seed_idx: int, weight_index: int | None) -> pd.Series:
    """Pins the bootstrap to a specific model (the training seed
    seed_idx within the already revalidated rank) instead of letting pick_winner()
    choose automatically the row with the highest reward. weight_index (optional)
    overrides which shared weight to evaluate for that model — the network
    file is not tied to a weight, so any index is valid, not only
    the one the revalidation recorded as best for that seed."""
    matches = df[df["seed_idx"] == seed_idx]
    if matches.empty:
        raise SystemExit(f"seed_idx={seed_idx} is not among the revalidated ones "
                          f"({sorted(df['seed_idx'].unique())}).")
    model = matches.iloc[0].copy()
    print(f"\nManually pinned model: run_key={model['run_key']}  rank={model['rank']}  "
          f"seed_idx={model['seed_idx']}  weight={model['weight_value']:g}  "
          f"reward={model['reward']:.4f} ± {model['reward_std']:.4f}")

    if weight_index is not None and weight_index != model["weight_index"]:
        td = TASKS[model["task"]]
        cfg_path = (Path("screening_full") / model["run_key"] / "p3_configs"
                    / f"rank{int(model['rank']):02d}_seed{int(model['seed_idx']):02d}.json")
        new_weight_value = weight_vals_for(td, td["base_config"], cfg_path)[weight_index]
        print(f"  weight overridden: index {model['weight_index']} "
              f"(weight={model['weight_value']:g}) → index {weight_index} "
              f"(weight={new_weight_value:g})")
        model["weight_index"] = weight_index
        model["weight_value"] = new_weight_value
    return model


def eval_snn(task: str, winner: pd.Series, n: int, seed0: int, omp: int,
            timeout: int | None) -> np.ndarray:
    """Runs n episodes of the winning model — one episode per seed
    (--nreps 1), with the weight the revalidation recorded as best.
    Identical across tasks: only TASKS[task] changes (executable/config/reward)."""
    td = TASKS[task]
    run_key, rank, seed_idx = winner["run_key"], int(winner["rank"]), int(winner["seed_idx"])
    weight_index = int(winner["weight_index"])
    model_path = Path("log") / f"full_p3_{run_key}" / f"rank{rank:02d}_seed{seed_idx:02d}_best.out"
    cfg_path   = (Path("screening_full") / run_key / "p3_configs"
                  / f"rank{rank:02d}_seed{seed_idx:02d}.json")

    seeds = ",".join(str(seed0 + i) for i in range(n))
    cmd = [td["executable"],
           "-f", str(model_path),
           "-d", td["base_config"],
           "-p", str(cfg_path),
           "--seeds", seeds,
           "--reward", td["reward"],
           "--nreps", "1",
           "--episode-detail", "--weight-index", str(weight_index)]

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(omp)

    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)
    if proc.returncode != 0:
        print(proc.stderr, file=sys.stderr)
        raise RuntimeError("The SNN evaluation failed")

    df = pd.read_csv(io.StringIO(proc.stdout))
    return df["reward"].to_numpy(dtype=float)


def eval_snn_manual(task: str, model_path: Path, config_path: Path,
                    override_path: str | None, weight_index: int, n: int,
                    seed0: int, omp: int, timeout: int | None) -> np.ndarray:
    """Like eval_snn, but for a model trained outside the
    screening_full pipeline (no rank/seed_idx or p3_configs) — e.g. a loose
    run of wann_<task> with some -o prefix (log/<prefix>_best.out)."""
    td = TASKS[task]
    seeds = ",".join(str(seed0 + i) for i in range(n))
    cmd = [td["executable"],
           "-f", str(model_path),
           "-d", str(config_path)]
    if override_path:
        cmd += ["-p", override_path]
    cmd += ["--seeds", seeds,
            "--reward", td["reward"],
            "--nreps", "1",
            "--episode-detail", "--weight-index", str(weight_index)]

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(omp)

    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)
    if proc.returncode != 0:
        print(proc.stderr, file=sys.stderr)
        raise RuntimeError("The SNN evaluation failed")

    df = pd.read_csv(io.StringIO(proc.stdout))
    return df["reward"].to_numpy(dtype=float)


def run_manual_comparison(task: str, args: argparse.Namespace,
                          eval_ann_fn: Callable[[int, int, int | None], np.ndarray],
                          ann_desc: str, ann_label: str, task_label: str,
                          target_label: str, plot_suffix: str) -> None:
    """Direct bootstrap of a loose --model against the ANN, without going through
    revalidation/pick_winner (those assume the structure of screening_full)."""
    td = TASKS[task]
    model_path = Path(args.model_path)
    if not model_path.exists():
        raise SystemExit(f"--model does not exist: {model_path}")
    config_path = Path(args.config_path) if args.config_path else Path(td["base_config"])

    weight_index = args.weight_index_override
    if weight_index is None:
        wi_path = model_path.with_suffix(".wi")
        if not wi_path.exists():
            raise SystemExit(f"--weight-index required: {wi_path} was not found "
                              f"to infer it automatically.")
        weight_index = int(wi_path.read_text().strip())
        print(f"Weight inferred from {wi_path}: index {weight_index}")
    weight_value = weight_vals_for(td, config_path, args.override_path)[weight_index]

    print(f"\nManual model: {model_path}  config={config_path}"
          f"{f'  override={args.override_path}' if args.override_path else ''}"
          f"  weight=index {weight_index} (value={weight_value:g})")

    omp = args.omp or (os.cpu_count() or 4)
    if args.out_dir is None:
        args.out_dir = f"bootstrap_results/{model_path.stem}"

    print(f"\n── Bootstrap {target_label} vs ANN ({args.n} episodes, "
          f"{args.resamples} resamples) ──")
    print(f"Evaluating {target_label} ({model_path.name}, weight={weight_value:g}): "
          f"{args.n} episodes...")
    rewards_target = eval_snn_manual(task, model_path, config_path, args.override_path,
                                     weight_index, args.n, args.seed0, omp, args.timeout)

    print(f"Evaluating ANN ({ann_desc}): {args.n} episodes...")
    rewards_ann = eval_ann_fn(args.n, args.seed0, args.timeout)

    run_comparison(rewards_target, rewards_ann, args,
                  suptitle=f"{task_label} ({model_path.stem}) — {target_label} vs ANN "
                           f"({ann_label}), unpaired bootstrap",
                  plot_stem=f"{model_path.stem}_{plot_suffix}", ann_label=f"ANN ({ann_label})",
                  snn_label=target_label)


DIR_MODEL_RE = re.compile(r"^seed(\d+)_best$")


def find_dir_models(model_dir: Path) -> list[dict]:
    """Finds loose seed<NN>_best.out in model_dir (the pattern left by
    -o <model_dir>/seed<NN> when running wann_<task> by hand N times, without going
    through screening_full), paired with their own seed<NN>_best.wi."""
    models = []
    for out_path in sorted(model_dir.glob("seed*_best.out")):
        m = DIR_MODEL_RE.match(out_path.stem)
        if not m:
            continue
        wi_path = out_path.with_suffix(".wi")
        if not wi_path.exists():
            print(f"  [SKIP] no .wi: {out_path}", file=sys.stderr)
            continue
        models.append({
            "seed_idx":     int(m.group(1)),
            "model_path":   out_path,
            "weight_index": int(wi_path.read_text().strip()),
        })
    return models


def fetch_episode_detail_dir(task: str, model_path: Path, config_path: Path,
                             override_path: str | None, weight_index: int,
                             seeds: list[int], nreps: int, omp: int,
                             timeout: int | None) -> pd.DataFrame | None:
    """Like eval_p3_weights.fetch_episode_detail, but pointing directly at an
    explicit model_path/config_path instead of deriving them from run_key/rank."""
    td = TASKS[task]
    cmd = [td["executable"], "-f", str(model_path), "-d", str(config_path)]
    if override_path:
        cmd += ["-p", str(override_path)]
    cmd += ["--seeds", ",".join(str(s) for s in seeds),
            "--reward", td["reward"], "--nreps", str(nreps),
            "--episode-detail", "--weight-index", str(weight_index)]

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(omp)
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)
    except subprocess.TimeoutExpired:
        print(f"  [TIMEOUT] {model_path}", file=sys.stderr)
        return None
    if proc.returncode != 0:
        print(f"  [FAIL] {model_path}\n{proc.stderr}", file=sys.stderr)
        return None
    return pd.read_csv(io.StringIO(proc.stdout))


def revalidate_dir(task: str, model_dir: Path, config_path: Path, override_path: str | None,
                   seeds: list[int], nreps: int, jobs: int, omp: int,
                   timeout: int | None, out_dir: Path) -> pd.DataFrame:
    """Step 1 for --model-dir: revalidates each seed<NN>_best.out found in
    model_dir against the SAME config/override (they share hyperparameters, unlike
    --run-key where each rank has its own) — equivalent to
    running eval_p3_weights.py by hand for a directory that has no
    p3_configs. Returns a DataFrame with the same columns as
    eval_p3_weights.run_task() so that pick_winner()/select_model() can be reused."""
    td = TASKS[task]
    if not Path(td["executable"]).exists():
        print(f"ERROR: {td['executable']} does not exist. Build first "
              f"(cd build && ninja {Path(td['executable']).name}).", file=sys.stderr)
        sys.exit(1)

    models = find_dir_models(model_dir)
    if not models:
        print(f"ERROR: no seed*_best.out found in {model_dir}.", file=sys.stderr)
        sys.exit(1)

    print(f"── Step 1/2: revalidating {len(models)} models of {model_dir} "
          f"({len(seeds)} seeds × {nreps} nreps) ──")

    rows: list[dict] = []
    lock = threading.Lock()
    done = [0]

    def worker(m: dict) -> dict | None:
        ep_df = fetch_episode_detail_dir(task, m["model_path"], config_path, override_path,
                                         m["weight_index"], seeds, nreps, omp, timeout)
        if ep_df is None:
            return None
        seed_means = ep_df.groupby("seed")["reward"].mean()
        row = {
            "task":          task,
            "run_key":       model_dir.name,
            "rank":          0,
            "seed_idx":      m["seed_idx"],
            "weight_index":  m["weight_index"],
            "weight_value":  weight_vals_for(td, config_path, override_path)[m["weight_index"]],
            "reward_type":   td["reward"],
            "reward":        float(seed_means.mean()),
            "reward_std":    float(seed_means.std()),
        }
        with lock:
            done[0] += 1
            print(f"  [{done[0]:3d}/{len(models)}] seed_idx={m['seed_idx']}  "
                  f"weight={row['weight_value']:g}  "
                  f"reward={row['reward']:.4f}±{row['reward_std']:.4f}")
        return row

    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        for row in pool.map(worker, models):
            if row is not None:
                rows.append(row)

    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / f"{task}_best.csv"
    df.to_csv(best_path, index=False)
    print(f"[{task}] {model_dir} → {best_path}  ({len(df)}/{len(models)} successful)")
    if df.empty:
        print(f"ERROR: no model of {model_dir} could be revalidated.", file=sys.stderr)
        sys.exit(1)
    return df


def eval_snn_dir(task: str, model_dir: Path, config_path: Path, override_path: str | None,
                 winner: pd.Series, n: int, seed0: int, omp: int,
                 timeout: int | None) -> np.ndarray:
    """Step 2 for --model-dir: like eval_snn_manual, but rebuilds
    model_path from model_dir + the winner's seed_idx."""
    model_path = model_dir / f"seed{int(winner['seed_idx']):02d}_best.out"
    return eval_snn_manual(task, model_path, config_path, override_path,
                           int(winner["weight_index"]), n, seed0, omp, timeout)


def run_dir_comparison(task: str, args: argparse.Namespace,
                       eval_ann_fn: Callable[[int, int, int | None], np.ndarray],
                       ann_desc: str, ann_label: str, task_label: str,
                       target_label: str, plot_suffix: str) -> None:
    """--model-dir: revalidates all the seed<NN>_best.out of a loose
    directory, picks the one with the highest reward (or the one fixed by --seed-idx) and bootstraps
    it against the ANN — the equivalent of --run-key for runs that did not
    go through screening_full (no p3_configs)."""
    td = TASKS[task]
    model_dir = Path(args.model_dir)
    if not model_dir.is_dir():
        raise SystemExit(f"--model-dir is not a directory: {model_dir}")
    config_path = Path(args.config_path) if args.config_path else Path(td["base_config"])

    eval_out_dir = Path(args.eval_out_dir or f"eval_results/{model_dir.name}")
    best_csv = eval_out_dir / f"{task}_best.csv"

    if args.skip_revalidation and best_csv.exists():
        print(f"── Step 1/2: --skip-revalidation, reusing {best_csv} ──")
        df = pd.read_csv(best_csv)
    else:
        eval_jobs = args.eval_jobs
        eval_omp  = args.eval_omp or max(1, (os.cpu_count() or 4) // eval_jobs)
        seeds     = list(range(args.seed0, args.seed0 + args.seeds))
        df = revalidate_dir(task, model_dir, config_path, args.override_path, seeds,
                            args.nreps, eval_jobs, eval_omp, args.eval_timeout, eval_out_dir)

    winner = (select_model(df, args.seed_idx, args.weight_index_override)
              if args.seed_idx is not None else pick_winner(df))

    omp = args.omp or (os.cpu_count() or 4)
    if args.out_dir is None:
        args.out_dir = f"bootstrap_results/{model_dir.name}"

    print(f"\n── Step 2/2: bootstrap {target_label} vs ANN ({args.n} episodes, "
          f"{args.resamples} resamples) ──")
    print(f"Evaluating {target_label} ({model_dir.name} seed_idx={int(winner['seed_idx'])} "
          f"weight={winner['weight_value']:g} [index {int(winner['weight_index'])}]): "
          f"{args.n} episodes...")
    rewards_target = eval_snn_dir(task, model_dir, config_path, args.override_path, winner,
                                  args.n, args.seed0, omp, args.timeout)

    print(f"Evaluating ANN ({ann_desc}): {args.n} episodes...")
    rewards_ann = eval_ann_fn(args.n, args.seed0, args.timeout)

    run_comparison(rewards_target, rewards_ann, args,
                  suptitle=f"{task_label} ({model_dir.name}) — {target_label} vs ANN "
                           f"({ann_label}), unpaired bootstrap",
                  plot_stem=f"{model_dir.name}_{plot_suffix}", ann_label=f"ANN ({ann_label})",
                  snn_label=target_label)


def run_auto_comparison(task: str, args: argparse.Namespace,
                        eval_ann_fn: Callable[[int, int, int | None], np.ndarray],
                        ann_desc: str, ann_label: str, task_label: str,
                        eval_target_fn: Callable[[str, "pd.Series", int, int, int, int | None], np.ndarray] | None = None,
                        target_label: str = "SNN",
                        target_desc: str | None = None,
                        plot_suffix: str = "snn_vs_ann") -> None:
    """Orchestrates the 2 complete steps and calls run_comparison(). eval_ann_fn
    receives (n, seed0, timeout) — any other ANN-specific parameter
    (model path, venv, etc.) is already closed over the function via
    functools.partial/lambda in the task script.

    eval_target_fn (default: eval_snn — the software SNN simulator) has
    the same signature as eval_snn: (task, winner, n, seed0, omp, timeout) ->
    rewards. Passing your own (e.g. eval_odin in
    bootstrap_compare_car_odin_auto.py) reuses the same step 1 of
    revalidation/winner selection but evaluates the winning model on another
    backend instead of the software simulator — target_label/target_desc
    adjust the output/plot labels accordingly."""
    modes_given = sum(x is not None for x in (args.run_key, args.model_path, args.model_dir))
    if modes_given > 1:
        raise SystemExit("--run-key, --model and --model-dir are mutually exclusive.")

    if args.model_path is not None or args.model_dir is not None:
        if eval_target_fn is not None:
            raise SystemExit("--model/--model-dir do not support a custom eval_target_fn "
                              "(e.g. ODIN backend) — only the standard "
                              "SNN simulator.")
        if args.model_path is not None:
            run_manual_comparison(task, args, eval_ann_fn, ann_desc, ann_label,
                                  task_label, target_label=target_label,
                                  plot_suffix=plot_suffix)
        else:
            run_dir_comparison(task, args, eval_ann_fn, ann_desc, ann_label,
                               task_label, target_label=target_label,
                               plot_suffix=plot_suffix)
        return
    if args.run_key is None:
        raise SystemExit("--run-key is required (or --model/--model-dir for "
                          "loose models).")
    if args.weight_index_override is not None and args.seed_idx is None:
        raise SystemExit("--weight-index requires --seed-idx (first fix which "
                          "model to evaluate).")

    eval_out_dir = Path(args.eval_out_dir or f"eval_results/{args.run_key}")
    best_csv = eval_out_dir / f"{task}_best.csv"

    if args.skip_revalidation and best_csv.exists():
        print(f"── Step 1/2: --skip-revalidation, reusing {best_csv} ──")
        df = pd.read_csv(best_csv)
    else:
        eval_jobs = args.eval_jobs
        eval_omp  = args.eval_omp or max(1, (os.cpu_count() or 4) // eval_jobs)
        seeds     = list(range(args.seed0, args.seed0 + args.seeds))
        df = revalidate(task, args.run_key, seeds, args.nreps, eval_jobs, eval_omp,
                        args.eval_timeout, eval_out_dir)

    winner = (select_model(df, args.seed_idx, args.weight_index_override)
              if args.seed_idx is not None else pick_winner(df))

    omp = args.omp or (os.cpu_count() or 4)
    if args.out_dir is None:
        args.out_dir = f"bootstrap_results/{args.run_key}"

    target_fn = eval_target_fn or eval_snn
    target_desc = target_desc or target_label

    print(f"\n── Step 2/2: bootstrap {target_label} vs ANN ({args.n} episodes, "
          f"{args.resamples} resamples) ──")
    print(f"Evaluating {target_desc} ({args.run_key} rank={int(winner['rank'])} "
          f"seed_idx={int(winner['seed_idx'])} weight={winner['weight_value']:g} "
          f"[index {int(winner['weight_index'])}]): {args.n} episodes...")
    rewards_target = target_fn(task, winner, args.n, args.seed0, omp, args.timeout)

    print(f"Evaluating ANN ({ann_desc}): {args.n} episodes...")
    rewards_ann = eval_ann_fn(args.n, args.seed0, args.timeout)

    run_comparison(rewards_target, rewards_ann, args,
                  suptitle=f"{task_label} ({args.run_key}) — {target_label} vs ANN ({ann_label}), "
                           f"unpaired bootstrap",
                  plot_stem=f"{args.run_key}_{plot_suffix}", ann_label=f"ANN ({ann_label})",
                  snn_label=target_label)
