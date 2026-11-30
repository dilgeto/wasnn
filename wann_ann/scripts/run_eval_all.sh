#!/bin/bash
# Evaluación posterior a la Fase 3 de acrobot, disc_mc y car, sin entrenar nada:
#   1. revalida los modelos del mejor rank (wann_ann/scripts/eval_p3_weights.py)
#   2. elige el (seed, peso) ganador y lo compara por bootstrap contra el baseline
#      (PPO/DQN; sin baseline disponible da solo el IC bootstrap del WANN)
#   3. genera con graph.py los gráficos del modelo ganador en graficos/<Tarea>/<run_key>/
#
# USO:   bash run_eval_all.sh [TAG]     (TAG opcional: evalúa screening_full/<tarea>_<TAG>)
# Requiere: ./build.sh (binarios ann_<tarea>_eval_weights) y un python con
#           numpy pandas matplotlib (+ graphviz opcional); la Fase 3 de cada tarea en
#           screening_full/ y log/. Los baselines se buscan en ../racing-car-ppo,
#           ../dqn-Acrobot-v1 y ../ppo-MountainCar-v0 (ver las opciones --ppo-*/--dqn-* de
#           cada bootstrap_compare_*_auto.py).

# ───────────────────────────── CONFIGURACIÓN ─────────────────────────────
TASKS="acrobot disc_mc car"
SEEDS=11            # seeds de revalidación
NREPS=11            # episodios por seed en la revalidación
N=100               # episodios del bootstrap
RESAMPLES=10000
# ──────────────────────────────────────────────────────────────────────────

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/workspace.sh"
TAG="${1:-}"
PYTHON="${PYTHON:-python3}"   # workspace.sh activates the repository .venv if it exists

for task in $TASKS; do
    if [ ! -x "./build/ann_${task}_eval_weights" ]; then
        echo "ERROR: falta ./build/ann_${task}_eval_weights. Compila con ./build.sh" >&2
        exit 1
    fi
done

for task in $TASKS; do
    run_key="$task${TAG:+_$TAG}"
    echo "=== $task (run_key: $run_key) ==="
    "$PYTHON" "$SCRIPTS/bootstrap_compare_${task}_auto.py" --run-key "$run_key" \
        --seeds "$SEEDS" --nreps "$NREPS" --n "$N" --resamples "$RESAMPLES"
done
