#!/usr/bin/env python3
"""
bootstrap_compare_car_auto.py — given the run_key of a phase 3 run of
Racing Car, it revalidates its models, picks the winning (seed, weight), and runs the
bootstrap against the ANN baseline (native rl-tools PPO, racing-car-ppo). All
the logic of revalidation/selection/bootstrap is shared with Acrobot and
Mountain Car — see bootstrap_auto_lib.py. Only what is specific to
Car lives here: how to evaluate the ANN (compiled binary ../racing-car-ppo/build/evaluate,
not a Stable-Baselines3 model like the other two tasks).

Nothing is trained here: only already trained models are evaluated. "shaped" ==
"original" for Car (SnnCarTask.cpp applies no potential-based shaping), so
the comparison is direct.

Usage:
  python wann_snn/scripts/bootstrap_compare_car_auto.py --run-key car_ttfs_first_spike
  python wann_snn/scripts/bootstrap_compare_car_auto.py --run-key car_ttfs_first_spike_pop1024_neuro \\
      --seeds 21 --nreps 21 --n 200 --resamples 20000
  python wann_snn/scripts/bootstrap_compare_car_auto.py --run-key car_ttfs_first_spike_wide \\
      --skip-revalidation
"""
from wasnn_paths import REPO as WASNN_REPO, SCRIPTS, WS, EVAL, ensure_workspace, sibling_workspace  # noqa: E402,F401
ensure_workspace()  # relative paths below are relative to runs/wann_snn/
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

# CWD = workspace runs/wann_snn/ (see wasnn_paths.py); scripts are imported from this directory.
_REPO_ROOT = WS
sys.path.insert(0, str(SCRIPTS))

from bootstrap_auto_lib import build_auto_arg_parser, run_auto_comparison

# ── Reference ANN model (native rl-tools PPO, racing-car-ppo) ────────────────
# Fixed for all the Car variants — same baseline in every comparison.
ANN_EVAL_BIN = str(WASNN_REPO.parent / "racing-car-ppo" / "build/evaluate")
ANN_MODEL    = str(WASNN_REPO.parent / "racing-car-ppo" / "models/model_seed10.h5")


def make_eval_ann(ann_bin: str, ann_model: str):
    def eval_ann(n: int, seed0: int, timeout: int | None) -> np.ndarray:
        """Runs n episodes of the native PPO (rl-tools) via the evaluate binary,
        one per seed: each run writes a trajectory to CSV; the episode's
        return is the sum of its reward column."""
        rewards = np.empty(n, dtype=float)
        with tempfile.TemporaryDirectory() as tmpdir:
            for i in range(n):
                seed = seed0 + i
                csv_path = Path(tmpdir) / f"eval_{seed}.csv"
                proc = subprocess.run([ann_bin, ann_model, str(csv_path), str(seed)],
                                      capture_output=True, text=True, timeout=timeout)
                if proc.returncode != 0:
                    print(proc.stderr, file=sys.stderr)
                    raise RuntimeError(f"The PPO evaluation failed (seed {seed})")
                traj = pd.read_csv(csv_path)
                rewards[i] = traj["reward"].sum()
        return rewards
    return eval_ann


def main() -> None:
    ap = build_auto_arg_parser(__doc__, "car")
    ap.add_argument("--ann-bin", default=ANN_EVAL_BIN, dest="ann_bin",
                    help=f"ANN evaluation binary (default: {ANN_EVAL_BIN})")
    ap.add_argument("--ann-model", default=ANN_MODEL, dest="ann_model",
                    help=f"ANN model (default: {ANN_MODEL})")
    args = ap.parse_args()

    run_auto_comparison("car", args, make_eval_ann(args.ann_bin, args.ann_model),
                        ann_desc=f"native PPO, {args.ann_model}",
                        ann_label="PPO", task_label="Racing Car")


if __name__ == "__main__":
    main()
