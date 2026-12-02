#!/bin/bash
# Optuna runs (Phase 1 reduce -> Phase 2+3 full) for Acrobot and discrete
# Mountain Car, replicating the configuration of car_ttfs_first_spike_discrete:
#
#   - same search space: INITIAL_SPACE of screening_reduce.py (14
#     hyperparameters with ttfs, 13 with other encoders; 2-decimal grid) — --space-override is not passed
#   - same budgets: Phase 1 = 4 rounds x 30 trials; Phase 2 = 40 trials;
#     Phase 3 = top 3 x 11 seeds
#   - ttfs encoder by default (ENCODERS=small for small); first_spike
#     and rate_argmax decoders (both tasks)
#   - --tag discrete -> run_key `<task>_<encoder>_<decoder>_discrete`, so it neither
#     overwrites nor resumes the previous runs (screening_reduce/<task>_<enc>_<dec>)
#
# When Phase 3 ends, screening_full.py runs by itself the weight evaluation +
# bootstrap vs ANN/PPO (bootstrap_compare_{acrobot,mountain_car}_auto.py).
#
# SNN microparameters (snn_window_ms / snn_tau_exc / snn_tau_inh /
# snn_ttfs_threshold): since 2026-11 they are read by SnnCarTask, SnnBipedalTask,
# SnnDiscMCTask and SnnAcrobotTask (the last two only with
# snn_micro_active=true, which screening_reduce/full activate by themselves). With an
# encoder other than ttfs/ttfs_log (e.g. small) snn_ttfs_threshold is removed
# from the space (13 dimensions instead of 14), because only TTFSEncoder reads it.
# early_stop_patience does not apply either (only main_car).
#
# Configurable environment variables (same names/defaults as run_all.sh):
#   JOBS_REDUCE   parallel processes in Phase 1         (default 8)
#   OMP_REDUCE    OMP threads per process in Phase 1    (default 64)
#   JOBS_FULL     parallel processes in Phase 2+3       (default 3)
#   OMP_FULL      OMP threads per process in Phase 2+3  (default 190)
#   ENCODERS      SNN encoders, separated by spaces     (default "ttfs")
#   DECODERS      SNN decoders, separated by spaces     (default "first_spike rate_argmax")
#   TAG           run_key suffix                        (default discrete)
#   TASKS         tasks to run, separated by spaces     (default "acrobot disc_mc")
#
# Uso:
#   bash run_optuna_discrete.sh
#   TASKS=acrobot bash run_optuna_discrete.sh
#   DECODERS=rate_argmax bash run_optuna_discrete.sh
#   TASKS=acrobot ENCODERS=small DECODERS=rate_argmax bash run_optuna_discrete.sh
#   JOBS_REDUCE=4 OMP_REDUCE=128 bash run_optuna_discrete.sh
#
# It is resumable: screening_reduce.py picks up results.csv/space_log.jsonl of the
# run_key if they exist; relaunching the script continues where it left off.

set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/workspace.sh"

JOBS_REDUCE=${JOBS_REDUCE:-8}
OMP_REDUCE=${OMP_REDUCE:-64}
JOBS_FULL=${JOBS_FULL:-3}
OMP_FULL=${OMP_FULL:-190}
ENCODERS=${ENCODERS:-"ttfs"}
DECODERS=${DECODERS:-"first_spike rate_argmax"}
TAG=${TAG:-discrete}
TASKS=${TASKS:-"acrobot disc_mc"}

run_combo() {
    local task=$1 enc=$2 dec=$3
    echo "=== $task | $enc | $dec | tag=$TAG ==="

    # Phase 1: space reduction (4 rounds x 30 trials)
    python "$SCRIPTS/screening_reduce.py" --task "$task" --encoder "$enc" --decoder "$dec" \
        --tag "$TAG" --rounds 4 --n 30 \
        --jobs "$JOBS_REDUCE" --omp "$OMP_REDUCE"

    # Phase 2+3: 40 trials, top 3 configs, 11 seeds each
    python "$SCRIPTS/screening_full.py" --task "$task" --encoder "$enc" --decoder "$dec" \
        --tag "$TAG" --mode both --n 40 --top 3 --seeds 11 \
        --jobs "$JOBS_FULL" --omp "$OMP_FULL"
}

for task in $TASKS; do
    for enc in $ENCODERS; do
        for dec in $DECODERS; do
            run_combo "$task" "$enc" "$dec"
        done
    done
done
