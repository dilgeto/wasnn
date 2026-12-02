#!/bin/bash
# Post-Phase-3 evaluation of acrobot, disc_mc and car, without training anything:
#   1. revalidates the models of the best rank (wann_ann/scripts/eval_p3_weights.py)
#   2. picks the winning (seed, weight) and compares it by bootstrap against the baseline
#      (PPO/DQN; without an available baseline it gives only the WANN bootstrap CI)
#   3. generates with graph.py the plots of the winning model in graficos/<Task>/<run_key>/
#
# USAGE: bash run_eval_all.sh [TAG]     (optional TAG: evaluates screening_full/<task>_<TAG>)
# Requires: ./build.sh (ann_<task>_eval_weights binaries) and a python with
#           numpy pandas matplotlib (+ optional graphviz); the Phase 3 of each task in
#           screening_full/ and log/. Baselines are looked up in ../racing-car-ppo,
#           ../dqn-Acrobot-v1 and ../ppo-MountainCar-v0 (see the --ppo-*/--dqn-* options of
#           each bootstrap_compare_*_auto.py).

# ───────────────────────────── CONFIGURATION ─────────────────────────────
TASKS="acrobot disc_mc car"
SEEDS=11            # revalidation seeds
NREPS=11            # episodes per seed in the revalidation
N=100               # bootstrap episodes
RESAMPLES=10000
# ──────────────────────────────────────────────────────────────────────────

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/workspace.sh"
TAG="${1:-}"
PYTHON="${PYTHON:-python3}"   # workspace.sh activates the repository .venv if it exists

for task in $TASKS; do
    if [ ! -x "./build/ann_${task}_eval_weights" ]; then
        echo "ERROR: ./build/ann_${task}_eval_weights is missing. Build with ./build.sh" >&2
        exit 1
    fi
done

for task in $TASKS; do
    run_key="$task${TAG:+_$TAG}"
    echo "=== $task (run_key: $run_key) ==="
    "$PYTHON" "$SCRIPTS/bootstrap_compare_${task}_auto.py" --run-key "$run_key" \
        --seeds "$SEEDS" --nreps "$NREPS" --n "$N" --resamples "$RESAMPLES"
done
