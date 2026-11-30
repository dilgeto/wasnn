#!/usr/bin/env python3
"""
bootstrap_compare_car_auto.py — Racing Car: WANN con ANN clásica vs PPO.

Revalida los modelos de Fase 3 del run_key, elige el (seed, peso) ganador, lo compara por
bootstrap contra el baseline (PPO nativo rl-tools, ../racing-car-ppo) y genera los gráficos del ganador. Toda la lógica es
compartida con las otras tareas (bootstrap_auto_lib.py); acá solo vive la evaluación del
baseline. Sin baseline disponible (falta el binario/modelo/venv) se calcula solo el IC bootstrap
de la media del WANN. No se entrena nada.

Uso:
  python wann_ann/scripts/bootstrap_compare_car_auto.py --run-key car            # run_key por defecto: car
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

# CWD = workspace runs/wann_ann/ (ver wasnn_paths.py): funciona desde cualquier directorio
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
        """n episodios del PPO nativo (un binario por seed que escribe la trayectoria a CSV; el
        retorno es la suma de la columna reward)."""
        if not (Path(ppo_bin).exists() and Path(ppo_model).exists()):
            raise BaselineUnavailable(f"no existe {ppo_bin} o {ppo_model}")
        rewards = np.empty(n, dtype=float)
        with tempfile.TemporaryDirectory() as tmp:
            for i in range(n):
                csv_path = Path(tmp) / f"eval_{seed0 + i}.csv"
                proc = subprocess.run([ppo_bin, ppo_model, str(csv_path), str(seed0 + i)],
                                      capture_output=True, text=True, timeout=timeout)
                if proc.returncode != 0:
                    print(proc.stderr, file=sys.stderr)
                    raise RuntimeError(f"Falló la evaluación del PPO (seed {seed0 + i})")
                rewards[i] = pd.read_csv(csv_path)["reward"].sum()
        return rewards
    return eval_baseline


def main() -> None:
    ap = build_auto_arg_parser(__doc__, "car")
    ap.add_argument("--ppo-bin", default=PPO_EVAL_BIN, dest="ppo_bin", help=f"default: {PPO_EVAL_BIN}")
    ap.add_argument("--ppo-model", default=PPO_MODEL, dest="ppo_model", help=f"default: {PPO_MODEL}")
    args = ap.parse_args()
    run_auto_comparison("car", args, make_eval_baseline(args.ppo_bin, args.ppo_model),
                        base_desc=f"PPO nativo, {args.ppo_model}", base_label="PPO", task_label="Racing Car")


if __name__ == "__main__":
    main()
