#!/usr/bin/env python3
"""
bootstrap_compare_acrobot_auto.py — Acrobot: WANN with classical ANN vs DQN. The environment's original return (no shaping) is compared.

Revalidates the Phase 3 models of the run_key, picks the winning (seed, weight), compares it by
bootstrap against the baseline (DQN, Stable-Baselines3) and generates the winner's plots. All the logic is
shared with the other tasks (bootstrap_auto_lib.py); only the evaluation of the
baseline lives here. Without an available baseline (binary/model/venv missing) only the bootstrap CI
of the WANN mean is computed. Nothing is trained.

Usage:
  python wann_ann/scripts/bootstrap_compare_acrobot_auto.py --run-key acrobot            # default run_key: acrobot
  python wann_ann/scripts/bootstrap_compare_acrobot_auto.py --run-key acrobot_v2 --seeds 21 --nreps 21 --n 200
  python wann_ann/scripts/bootstrap_compare_acrobot_auto.py --skip-revalidation --no-graphs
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

DQN_VENV_PY   = str(WASNN_REPO.parent / "ppo-MountainCar-v0" / ".venv/bin/python3")
DQN_MODEL_ZIP = str(WASNN_REPO.parent / "dqn-Acrobot-v1" / "dqn-Acrobot-v1.zip")
GYM_ENV_ID    = "Acrobot-v1"

# learning_rate/lr_schedule/exploration_schedule of the original run do not load in modern
# Python and are not needed for predict(): they are dropped with custom_objects.
_RUNNER = """
import gymnasium as gym
from stable_baselines3 import DQN
model = DQN.load("{model_zip}", custom_objects={{"learning_rate": 0.0,
    "lr_schedule": lambda _: 0.0, "exploration_schedule": lambda _: 0.0}})
env = gym.make("{env_id}")
rewards = []
for i in range({n}):
    obs, _ = env.reset(seed={seed0} + i)
    done, total = False, 0.0
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = env.step(action)
        total += float(reward)
        done = terminated or truncated
    rewards.append(total)
print(",".join(str(r) for r in rewards))
"""


def make_eval_baseline(venv_py: str, model_zip: str, env_id: str):
    def eval_baseline(n: int, seed0: int, timeout: int | None) -> np.ndarray:
        """n episodes of the baseline (Stable-Baselines3) in a separate venv with sb3+gymnasium+shimmy."""
        needed = [venv_py, model_zip]
        missing = [p for p in needed if not Path(p).exists()]
        if missing:
            raise BaselineUnavailable("does not exist: " + ", ".join(missing))
        script = _RUNNER.format(model_zip=model_zip, env_id=env_id, n=n, seed0=seed0)
        proc = subprocess.run([venv_py, "-c", script], capture_output=True, text=True, timeout=timeout)
        if proc.returncode != 0:
            print(proc.stderr, file=sys.stderr)
            raise RuntimeError("The baseline evaluation failed")
        return np.array([float(x) for x in proc.stdout.strip().splitlines()[-1].split(",")], dtype=float)
    return eval_baseline


def main() -> None:
    ap = build_auto_arg_parser(__doc__, "acrobot")
    ap.add_argument("--dqn-venv-py", default=DQN_VENV_PY, dest="dqn_venv_py", help=f"default: {DQN_VENV_PY}")
    ap.add_argument("--dqn-model", default=DQN_MODEL_ZIP, dest="dqn_model", help=f"default: {DQN_MODEL_ZIP}")
    ap.add_argument("--env-id", default=GYM_ENV_ID, dest="env_id", help=f"default: {GYM_ENV_ID}")
    args = ap.parse_args()
    run_auto_comparison("acrobot", args, make_eval_baseline(args.dqn_venv_py, args.dqn_model, args.env_id),
                        base_desc=f"DQN, {args.dqn_model}", base_label="DQN", task_label="Acrobot")


if __name__ == "__main__":
    main()
