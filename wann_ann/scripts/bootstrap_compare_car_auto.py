#!/usr/bin/env python3
"""
bootstrap_compare_car_auto.py — Racing Car: WANN with classical ANN vs PPO.

Revalidates the Phase 3 models of the run_key, picks the winning (seed, weight), compares it by
bootstrap against the baseline (native rl-tools PPO, ../racing-car-ppo) and generates the winner's plots. All the logic is
shared with the other tasks (bootstrap_auto_lib.py); only the evaluation of the
baseline lives here. Without an available baseline (binary/model/venv missing) only the bootstrap CI
of the WANN mean is computed. Nothing is trained.

Usage:
  python wann_ann/scripts/bootstrap_compare_car_auto.py --run-key car            # default run_key: car
  python wann_ann/scripts/bootstrap_compare_car_auto.py --run-key car_v2 --seeds 21 --nreps 21 --n 200
  python wann_ann/scripts/bootstrap_compare_car_auto.py --skip-revalidation --no-graphs
"""
from wasnn_paths import REPO as WASNN_REPO, SCRIPTS, WS, EVAL, ensure_workspace, sibling_workspace  # noqa: E402,F401
ensure_workspace()  # relative paths below are relative to runs/wann_ann/
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

# CWD = workspace runs/wann_ann/ (see wasnn_paths.py): works from any directory
_REPO_ROOT = WS
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bootstrap_auto_lib import BaselineUnavailable, build_auto_arg_parser, run_auto_comparison

import tempfile

import pandas as pd

PPO_EVAL_BIN = str(WASNN_REPO.parent / "racing-car-ppo" / "build/evaluate")
PPO_MODEL    = str(WASNN_REPO.parent / "racing-car-ppo" / "models/model_seed10.h5")


def make_eval_baseline(ppo_bin: str, ppo_model: str):
    def eval_baseline(n: int, seed0: int, timeout: int | None) -> np.ndarray:
        """n episodes of the native PPO (one binary per seed that writes the trajectory to CSV; the
        return is the sum of the reward column)."""
        if not (Path(ppo_bin).exists() and Path(ppo_model).exists()):
            raise BaselineUnavailable(f"{ppo_bin} or {ppo_model} does not exist")
        rewards = np.empty(n, dtype=float)
        with tempfile.TemporaryDirectory() as tmp:
            for i in range(n):
                csv_path = Path(tmp) / f"eval_{seed0 + i}.csv"
                proc = subprocess.run([ppo_bin, ppo_model, str(csv_path), str(seed0 + i)],
                                      capture_output=True, text=True, timeout=timeout)
                if proc.returncode != 0:
                    print(proc.stderr, file=sys.stderr)
                    raise RuntimeError(f"The PPO evaluation failed (seed {seed0 + i})")
                rewards[i] = pd.read_csv(csv_path)["reward"].sum()
        return rewards
    return eval_baseline


def main() -> None:
    ap = build_auto_arg_parser(__doc__, "car")
    ap.add_argument("--ppo-bin", default=PPO_EVAL_BIN, dest="ppo_bin", help=f"default: {PPO_EVAL_BIN}")
    ap.add_argument("--ppo-model", default=PPO_MODEL, dest="ppo_model", help=f"default: {PPO_MODEL}")
    args = ap.parse_args()
    run_auto_comparison("car", args, make_eval_baseline(args.ppo_bin, args.ppo_model),
                        base_desc=f"native PPO, {args.ppo_model}", base_label="PPO", task_label="Racing Car")


if __name__ == "__main__":
    main()
