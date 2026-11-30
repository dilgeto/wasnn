#!/usr/bin/env python3
"""
bootstrap_compare_disc_mc_auto.py — Mountain Car discreto: WANN con ANN clásica vs PPO. Se compara el retorno original (−1 por paso, sin shaping).

Revalida los modelos de Fase 3 del run_key, elige el (seed, peso) ganador, lo compara por
bootstrap contra el baseline (PPO + VecNormalize, Stable-Baselines3) y genera los gráficos del ganador. Toda la lógica es
compartida con las otras tareas (bootstrap_auto_lib.py); acá solo vive la evaluación del
baseline. Sin baseline disponible (falta el binario/modelo/venv) se calcula solo el IC bootstrap
de la media del WANN. No se entrena nada.

Uso:
  python wann_ann/scripts/bootstrap_compare_disc_mc_auto.py --run-key disc_mc            # run_key por defecto: disc_mc
  python wann_ann/scripts/bootstrap_compare_disc_mc_auto.py --run-key disc_mc_v2 --seeds 21 --nreps 21 --n 200
  python wann_ann/scripts/bootstrap_compare_disc_mc_auto.py --skip-revalidation --no-graphs
"""
from wasnn_paths import REPO as WASNN_REPO, SCRIPTS, WS, EVAL, ensure_workspace, sibling_workspace  # noqa: E402,F401
ensure_workspace()  # relative paths below are relative to runs/wann_ann/
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

# CWD = workspace runs/wann_ann/ (ver wasnn_paths.py): funciona desde cualquier directorio
_REPO_ROOT = WS
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bootstrap_auto_lib import BaselineUnavailable, build_auto_arg_parser, run_auto_comparison

PPO_VENV_PY      = str(WASNN_REPO.parent / "ppo-MountainCar-v0" / ".venv/bin/python3")
PPO_MODEL_ZIP    = str(WASNN_REPO.parent / "ppo-MountainCar-v0" / "ppo-MountainCar-v0.zip")
PPO_VECNORM_PATH = str(WASNN_REPO.parent / "ppo-MountainCar-v0" / "vec_normalize.pkl")
GYM_ENV_ID       = "MountainCar-v0"

# Este PPO se entrenó con VecNormalize (norm_obs=True): hay que envolver el entorno igual al evaluar.
_RUNNER = """
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
model = PPO.load("{model_zip}", custom_objects={{"learning_rate": 0.0,
    "lr_schedule": lambda _: 0.0, "clip_range": lambda _: 0.0}})
venv = DummyVecEnv([lambda: gym.make("{env_id}")])
venv = VecNormalize.load("{vecnorm_path}", venv)
venv.training = False
venv.norm_reward = False
rewards = []
for i in range({n}):
    venv.seed({seed0} + i)
    obs = venv.reset()
    done, total = False, 0.0
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done_arr, _ = venv.step(action)
        total += float(reward[0])
        done = bool(done_arr[0])
    rewards.append(total)
print(",".join(str(r) for r in rewards))
"""


def make_eval_baseline(venv_py: str, model_zip: str, vecnorm_path: str, env_id: str):
    def eval_baseline(n: int, seed0: int, timeout: int | None) -> np.ndarray:
        """n episodios del baseline (Stable-Baselines3) en un venv aparte con sb3+gymnasium+shimmy."""
        needed = [venv_py, model_zip, vecnorm_path]
        missing = [p for p in needed if not Path(p).exists()]
        if missing:
            raise BaselineUnavailable("no existe " + ", ".join(missing))
        script = _RUNNER.format(model_zip=model_zip, env_id=env_id, n=n, seed0=seed0, vecnorm_path=vecnorm_path)
        proc = subprocess.run([venv_py, "-c", script], capture_output=True, text=True, timeout=timeout)
        if proc.returncode != 0:
            print(proc.stderr, file=sys.stderr)
            raise RuntimeError("Falló la evaluación del baseline")
        return np.array([float(x) for x in proc.stdout.strip().splitlines()[-1].split(",")], dtype=float)
    return eval_baseline


def main() -> None:
    ap = build_auto_arg_parser(__doc__, "disc_mc")
    ap.add_argument("--ppo-venv-py", default=PPO_VENV_PY, dest="ppo_venv_py", help=f"default: {PPO_VENV_PY}")
    ap.add_argument("--ppo-model", default=PPO_MODEL_ZIP, dest="ppo_model", help=f"default: {PPO_MODEL_ZIP}")
    ap.add_argument("--vecnorm-path", default=PPO_VECNORM_PATH, dest="vecnorm_path", help=f"default: {PPO_VECNORM_PATH}")
    ap.add_argument("--env-id", default=GYM_ENV_ID, dest="env_id", help=f"default: {GYM_ENV_ID}")
    args = ap.parse_args()
    run_auto_comparison("disc_mc", args,
                        make_eval_baseline(args.ppo_venv_py, args.ppo_model, args.vecnorm_path, args.env_id),
                        base_desc=f"PPO, {args.ppo_model}", base_label="PPO", task_label="Mountain Car")


if __name__ == "__main__":
    main()
