#!/usr/bin/env python3
"""
bootstrap_compare_acrobot_auto.py — given the run_key of a phase 3 run
of Acrobot, it revalidates its models, picks the winning (seed, weight), and runs the
bootstrap against the ANN baseline (DQN, Stable-Baselines3). All the logic of
revalidation/selection/bootstrap is shared with Car and Mountain Car — see
bootstrap_auto_lib.py. Only what is specific to Acrobot lives here: how to evaluate
the DQN (it runs in a separate venv with sb3+gymnasium+shimmy installed, via
subprocess — not this project's venv).

Nothing is trained here: only already trained models are evaluated. Acrobot uses
the "original" reward (without potential-based shaping) for this comparison —
see TASKS["acrobot"] in eval_p3_weights.py.

Usage:
  python wann_snn/scripts/bootstrap_compare_acrobot_auto.py --run-key acrobot_small_first_spike
  python wann_snn/scripts/bootstrap_compare_acrobot_auto.py --run-key acrobot_ttfs_rate_argmax \\
      --seeds 21 --nreps 21 --n 200 --resamples 20000
"""
from wasnn_paths import REPO as WASNN_REPO, SCRIPTS, WS, EVAL, ensure_workspace, sibling_workspace  # noqa: E402,F401
ensure_workspace()  # relative paths below are relative to runs/wann_snn/
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

# CWD = workspace runs/wann_snn/ (see wasnn_paths.py); scripts are imported from this directory.
_REPO_ROOT = WS
sys.path.insert(0, str(SCRIPTS))

from bootstrap_auto_lib import build_auto_arg_parser, run_auto_comparison

# ── Reference ANN model (DQN, Stable-Baselines3) ─────────────────────────────
# The project's venv has no sb3/shimmy — it is run in a separate venv
# (the same one used by bootstrap_compare_mountain_car.py) via subprocess.
DQN_VENV_PY   = str(WASNN_REPO.parent / "ppo-MountainCar-v0" / ".venv/bin/python3")
DQN_MODEL_ZIP = str(WASNN_REPO.parent / "dqn-Acrobot-v1" / "dqn-Acrobot-v1.zip")
GYM_ENV_ID    = "Acrobot-v1"

# Objects of the original run (learning_rate/lr_schedule/exploration_schedule)
# do not load in modern Python (old Python 3.7 bytecode) but are not
# needed for predict() — they are discarded via custom_objects.
_DQN_RUNNER = """
import sys
import gymnasium as gym
from stable_baselines3 import DQN

model = DQN.load(
    "{model_zip}",
    custom_objects={{
        "learning_rate": 0.0,
        "lr_schedule": lambda _: 0.0,
        "exploration_schedule": lambda _: 0.0,
    }},
)
env = gym.make("{env_id}")

rewards = []
for i in range({n}):
    seed = {seed0} + i
    obs, _ = env.reset(seed=seed)
    done = False
    total = 0.0
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = env.step(action)
        total += float(reward)
        done = terminated or truncated
    rewards.append(total)

print(",".join(str(r) for r in rewards))
"""


def make_eval_ann(venv_py: str, model_zip: str, env_id: str):
    def eval_ann(n: int, seed0: int, timeout: int | None) -> np.ndarray:
        """Runs n episodes of the DQN (ANN) via Stable-Baselines3, in the venv
        that has sb3+gymnasium+shimmy installed."""
        script = _DQN_RUNNER.format(model_zip=model_zip, env_id=env_id, n=n, seed0=seed0)
        proc = subprocess.run([venv_py, "-c", script],
                              capture_output=True, text=True, timeout=timeout)
        if proc.returncode != 0:
            print(proc.stderr, file=sys.stderr)
            raise RuntimeError("The DQN evaluation failed")

        last_line = proc.stdout.strip().splitlines()[-1]
        return np.array([float(x) for x in last_line.split(",")], dtype=float)
    return eval_ann


def main() -> None:
    ap = build_auto_arg_parser(__doc__, "acrobot")
    ap.add_argument("--dqn-venv-py", default=DQN_VENV_PY, dest="dqn_venv_py",
                    help=f"Python of the venv with Stable-Baselines3 (default: {DQN_VENV_PY})")
    ap.add_argument("--dqn-model", default=DQN_MODEL_ZIP, dest="dqn_model",
                    help=f"DQN model .zip (default: {DQN_MODEL_ZIP})")
    ap.add_argument("--env-id", default=GYM_ENV_ID, dest="env_id",
                    help=f"Id de Gymnasium (default: {GYM_ENV_ID})")
    args = ap.parse_args()

    run_auto_comparison("acrobot", args,
                        make_eval_ann(args.dqn_venv_py, args.dqn_model, args.env_id),
                        ann_desc=f"DQN, {args.dqn_model}",
                        ann_label="DQN", task_label="Acrobot")


if __name__ == "__main__":
    main()
