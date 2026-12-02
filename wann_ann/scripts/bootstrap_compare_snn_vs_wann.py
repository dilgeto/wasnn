#!/usr/bin/env python3
"""
bootstrap_compare_snn_vs_wann.py — unpaired bootstrap WANN+SNN (red, the `wann_snn` component) vs WANN with
classical ANN (blue, this component), for acrobot, car and disc_mc (= discrete Mountain Car; in
wann_snn the task is called mountain_car). Both are measured with the environment's original reward,
on the same seeds (--seed0 .. --seed0+n-1), one episode per seed.

It trains nothing, it only evaluates already trained models:
  WANN      the already revalidated winner of this component: eval_results/<task>/<task>_winner.json
            (left by bootstrap_compare_<task>_auto.py / run_eval_all.sh)
  WANN+SNN  the (run_key, rank, seed, weight) with the highest reward in the revalidation CSV of wann_snn:
            car      -> eval_results/car_ttfs_first_spike_discrete/car_best.csv (_discrete search)
            disc_mc  -> eval_results/disc_mc_*_discrete/mountain_car_best.csv (all the _discrete ones)
            acrobot  -> eval_results/eval_p3_weights/acrobot_best.csv
            (can be changed with --snn-csv), or the best of a specific --snn-run-key

Usage:
  python wann_ann/scripts/bootstrap_compare_snn_vs_wann.py                       # the 3 tasks
  python wann_ann/scripts/bootstrap_compare_snn_vs_wann.py --task car --snn-run-key car_ttfs_first_spike
  python wann_ann/scripts/bootstrap_compare_snn_vs_wann.py --wann-cpp /path/to/wann-cpp
"""
from wasnn_paths import REPO as WASNN_REPO, SCRIPTS, WS, EVAL, ensure_workspace, sibling_workspace  # noqa: E402,F401
ensure_workspace()  # relative paths below are relative to runs/wann_ann/
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO_ROOT = WS
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bootstrap_auto_lib import eval_wann
from bootstrap_compare_lib import build_arg_parser, run_comparison
from eval_p3_weights import TASKS as WANN_TASKS

# task of this component -> (task name in wann_snn, name for titles)
TASKS = {
    "acrobot": ("acrobot",      "Acrobot"),
    "car":     ("car",          "Racing Car"),
    "disc_mc": ("mountain_car", "Mountain Car"),
}


# Revalidation CSV(s) of wann_snn (relative to its root; wildcards allowed) from which the
# SNN winner comes, per wann_snn task. Car and Mountain Car use the `_discrete` searches; acrobot, the
# `_w8` search (weight table {0.5,1,2,3,5,8} since 2026-11-23; the old general revalidation,
# eval_results/eval_p3_weights/acrobot_best.csv, is for the previous table {0.5..3}).
SNN_CSV = {"car": "eval_results/car_ttfs_first_spike_discrete/car_best.csv",
           "mountain_car": "eval_results/disc_mc_*_discrete/mountain_car_best.csv",
           "acrobot": "eval_results/acrobot_w8/acrobot_best.csv"}


def pick_snn_winner(snn_root: Path, snn_task: str, run_key: str | None,
                    csv_override: str | None = None) -> pd.Series:
    pattern = csv_override or SNN_CSV.get(snn_task) or f"eval_results/eval_p3_weights/{snn_task}_best.csv"
    csvs = sorted(snn_root.glob(pattern))
    if not csvs:
        raise SystemExit(f"{snn_root / pattern} does not exist: the wann_snn revalidation is missing "
                         f"(python wann_ann/scripts/eval_p3_weights.py --task {snn_task}).")
    csv = csvs[0] if len(csvs) == 1 else pattern
    df = pd.concat([pd.read_csv(c) for c in csvs], ignore_index=True)
    if run_key:
        df = df[df["run_key"] == run_key]
        if df.empty:
            raise SystemExit(f"{csv} has no run_key={run_key}.")
    ranked = df.sort_values("reward", ascending=False).reset_index(drop=True)
    w = ranked.iloc[0]
    print(f"  SNN winner: run_key={w['run_key']} rank={w['rank']} seed_idx={w['seed_idx']} "
          f"weight={w['weight_value']:g}  revalidated reward={w['reward']:.2f} ± {w['reward_std']:.2f}")
    if len(ranked) > 1 and w["reward"] - ranked.iloc[1]["reward"] < w["reward_std"]:
        r2 = ranked.iloc[1]
        print(f"  [WARNING] technical tie with run_key={r2['run_key']} seed_idx={r2['seed_idx']} "
              f"(reward={r2['reward']:.2f})")
    return w


def eval_snn(snn_root: Path, task: str, snn_task: str, w: pd.Series, n: int, seed0: int,
             omp: int, timeout: int | None) -> np.ndarray:
    """n episodes of the winning SNN model (one episode per seed) with its shared weight."""
    run_key, rank, seed_idx = w["run_key"], int(w["rank"]), int(w["seed_idx"])
    stem = f"rank{rank:02d}_seed{seed_idx:02d}"
    model = Path("log") / f"full_p3_{run_key}" / f"{stem}_best.out"
    cfg = Path("screening_full") / run_key / "p3_configs" / f"{stem}.json"
    exe = snn_root / "build" / f"wann_eval_weights_{task}"
    for p in (exe, snn_root / model, snn_root / cfg):
        if not p.exists():
            raise SystemExit(f"{p} does not exist")
    base = f"p/{task}_snn.json"
    cmd = [str(exe), "-f", str(model), "-d", base, "-p", str(cfg),
           "--seeds", ",".join(str(seed0 + i) for i in range(n)),
           "--reward", "original", "--nreps", "1",
           "--episode-detail", "--weight-index", str(int(w["weight_index"]))]
    proc = subprocess.run(cmd, cwd=snn_root, capture_output=True, text=True, timeout=timeout,
                          env={**os.environ, "OMP_NUM_THREADS": str(omp)})
    if proc.returncode != 0:
        print(proc.stderr, file=sys.stderr)
        raise RuntimeError("The WANN+SNN evaluation failed")
    return pd.read_csv(io.StringIO(proc.stdout))["reward"].to_numpy(dtype=float)


def eval_ann_wann(task: str, n: int, seed0: int, omp: int, timeout: int | None) -> np.ndarray:
    wj = _REPO_ROOT / "eval_results" / task / f"{task}_winner.json"
    if not wj.exists():
        raise SystemExit(f"{wj} does not exist: first run bootstrap_compare_{task}_auto.py (or run_eval_all.sh).")
    w = json.loads(wj.read_text())
    print(f"  WANN winner: run_key={w['run_key']} rank={w['rank']} seed_idx={w['seed_idx']} "
          f"weight={w['weight_value']:g}  revalidated reward={w['reward']:.2f} ± {w['reward_std']:.2f}")
    return eval_wann(task, Path(w["model"]), WANN_TASKS[task]["base_config"], w["config"],
                     int(w["weight_index"]), n, seed0, omp, timeout)


def main() -> None:
    ap = build_arg_parser(__doc__, None)
    ap.add_argument("--task", choices=list(TASKS), nargs="+", default=list(TASKS),
                    help="Tasks to compare (default: all)")
    ap.add_argument("--wann-cpp", default=str(sibling_workspace("wann_snn")), dest="wann_cpp",
                    help="Root of the WANN+SNN repo (default: ../wann-cpp)")
    ap.add_argument("--snn-csv", default=None, dest="snn_csv",
                    help="Revalidation CSV of wann_snn (relative to its root) from which to choose the SNN winner "
                         "(only with a single --task; default: see SNN_CSV)")
    ap.add_argument("--snn-run-key", default=None, dest="snn_run_key",
                    help="Limit the SNN winner to this run_key (only with a single --task)")
    args = ap.parse_args()
    if (args.snn_run_key or args.snn_csv) and len(args.task) != 1:
        raise SystemExit("--snn-run-key / --snn-csv require exactly one --task.")
    snn_root = Path(args.wann_cpp).resolve()
    omp = args.omp or (os.cpu_count() or 4)
    base_out = args.out_dir
    for task in args.task:
        snn_task, label = TASKS[task]
        print(f"\n=== {label} ===")
        w = pick_snn_winner(snn_root, snn_task, args.snn_run_key, args.snn_csv)
        print(f"Evaluating WANN+SNN: {args.n} episodes...")
        rewards_snn = eval_snn(snn_root, task, snn_task, w, args.n, args.seed0, omp, args.timeout)
        print(f"Evaluating WANN: {args.n} episodes...")
        rewards_ann = eval_ann_wann(task, args.n, args.seed0, omp, args.timeout)
        args.out_dir = str(Path(base_out) / task) if base_out else f"bootstrap_results/snn_vs_wann/{task}"
        # first argument = red (WANN+SNN), second = blue (WANN)
        run_comparison(rewards_snn, rewards_ann, args,
                       suptitle=f"{label} — WANN+SNN vs WANN, unpaired bootstrap",
                       plot_stem=f"{task}_snn_vs_wann", ann_label="WANN", wann_label="WANN+SNN",
                       wann_agent="wann_snn", base_agent="wann")


if __name__ == "__main__":
    main()
