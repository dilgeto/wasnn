#!/usr/bin/env python3
"""
bootstrap_compare_mountain_car_auto.py — given the run_key of a phase 3
run of discrete Mountain Car (--task mountain_car in eval_p3_weights.py
maps to the disc_mc executable/config — plain "Mountain Car" is always the
discrete one in this project), it revalidates its models, picks the
winning (seed, weight), and runs the bootstrap against the ANN baseline (PPO +
VecNormalize, Stable-Baselines3). All the logic of
revalidation/selection/bootstrap is shared with Car and Acrobot — see
bootstrap_auto_lib.py. Only what is specific to Mountain Car lives here: how to
evaluate the PPO (separate venv with sb3+gymnasium+shimmy, and VecNormalize because
the PPO was trained with norm_obs=True).

Nothing is trained here: only already trained models are evaluated. Discrete
Mountain Car uses the "original" reward for this comparison — see
TASKS["mountain_car"] in eval_p3_weights.py.

Usage:
  python wann_snn/scripts/bootstrap_compare_mountain_car_auto.py --run-key mountain_car_small_first_spike
  python wann_snn/scripts/bootstrap_compare_mountain_car_auto.py --run-key mountain_car_ttfs_rate_argmax \\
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

# ── Reference ANN model (PPO + VecNormalize, Stable-Baselines3) ──────────────
PPO_VENV_PY      = str(WASNN_REPO.parent / "ppo-MountainCar-v0" / ".venv/bin/python3")
PPO_MODEL_ZIP    = str(WASNN_REPO.parent / "ppo-MountainCar-v0" / "ppo-MountainCar-v0.zip")
PPO_VECNORM_PATH = str(WASNN_REPO.parent / "ppo-MountainCar-v0" / "vec_normalize.pkl")
GYM_ENV_ID       = "MountainCar-v0"

# Unlike Acrobot's DQN, this PPO was trained with VecNormalize
# (norm_obs=True), so the environment must be wrapped the same way in evaluation —
# otherwise the policy receives observations outside the scale it
# was trained with and the result is not representative.
_PPO_RUNNER = """
import sys
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

model = PPO.load(
    "{model_zip}",
    custom_objects={{
        "learning_rate": 0.0,
        "lr_schedule": lambda _: 0.0,
        "clip_range": lambda _: 0.0,
    }},
)

venv = DummyVecEnv([lambda: gym.make("{env_id}")])
venv = VecNormalize.load("{vecnorm_path}", venv)
venv.training = False
venv.norm_reward = False

rewards = []
for i in range({n}):
    seed = {seed0} + i
    venv.seed(seed)
    obs = venv.reset()
    done = False
    total = 0.0
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done_arr, _ = venv.step(action)
        total += float(reward[0])
        done = bool(done_arr[0])
    rewards.append(total)

print(",".join(str(r) for r in rewards))
"""


def make_eval_ann(venv_py: str, model_zip: str, vecnorm_path: str, env_id: str):
    def eval_ann(n: int, seed0: int, timeout: int | None) -> np.ndarray:
        """Runs n episodes of the PPO (ANN) via Stable-Baselines3 + VecNormalize,
        in the venv that has sb3+gymnasium+shimmy installed."""
        script = _PPO_RUNNER.format(model_zip=model_zip, env_id=env_id,
                                    vecnorm_path=vecnorm_path, n=n, seed0=seed0)
        proc = subprocess.run([venv_py, "-c", script],
                              capture_output=True, text=True, timeout=timeout)
        if proc.returncode != 0:
            print(proc.stderr, file=sys.stderr)
            raise RuntimeError("The PPO evaluation failed")

        last_line = proc.stdout.strip().splitlines()[-1]
        return np.array([float(x) for x in last_line.split(",")], dtype=float)
    return eval_ann


def main() -> None:
    ap = build_auto_arg_parser(__doc__, "mountain_car")
    ap.add_argument("--ppo-venv-py", default=PPO_VENV_PY, dest="ppo_venv_py",
                    help=f"Python of the venv with Stable-Baselines3 (default: {PPO_VENV_PY})")
    ap.add_argument("--ppo-model", default=PPO_MODEL_ZIP, dest="ppo_model",
                    help=f"PPO model .zip (default: {PPO_MODEL_ZIP})")
    ap.add_argument("--vecnorm-path", default=PPO_VECNORM_PATH, dest="vecnorm_path",
                    help=f"vec_normalize.pkl (default: {PPO_VECNORM_PATH})")
    ap.add_argument("--env-id", default=GYM_ENV_ID, dest="env_id",
                    help=f"Id de Gymnasium (default: {GYM_ENV_ID})")
    args = ap.parse_args()

    run_auto_comparison("mountain_car", args,
                        make_eval_ann(args.ppo_venv_py, args.ppo_model,
                                     args.vecnorm_path, args.env_id),
                        ann_desc=f"PPO, {args.ppo_model}",
                        ann_label="PPO", task_label="Mountain Car (discrete)")


if __name__ == "__main__":
    main()
