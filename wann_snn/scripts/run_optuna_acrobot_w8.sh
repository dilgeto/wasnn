#!/bin/bash
# Hyperparameter search for Acrobot (Phase 1 reduce -> Phase 2+3 full) with the
# NEW range of shared weights {0.5, 1, 2, 3, 5, 8} (same as Mountain Car and
# Racing Car; before, Acrobot used {0.5, 1, 1.5, 2, 2.5, 3}, see SnnAcrobotTask.cpp).
# Derived from run_optuna_discrete.sh (which stays untouched).
#
# The 4 default combinations: encoder {ttfs, small} x decoder {first_spike, rate_argmax}.
#
#   - same search space as car_ttfs_first_spike_discrete: INITIAL_SPACE of
#     screening_reduce.py, 2-decimal grid; --space-override is not passed
#   - same budgets: Phase 1 = 4 rounds x 30 trials; Phase 2 = 40 trials;
#     Phase 3 = top 3 x 11 seeds
#   - --tag w8 -> run_key `acrobot_<encoder>_<decoder>_w8`, so it neither overwrites nor resumes
#     the previous runs (acrobot_<enc>_<dec> and acrobot_<enc>_<dec>_discrete),
#     which were trained with the old weight table
#
# SNN microparameters (snn_window_ms / snn_tau_exc / snn_tau_inh / snn_ttfs_threshold):
# SnnAcrobotTask reads them only with snn_micro_active=true, which screening_reduce/full
# activate by themselves for acrobot, and they ARE optimised. snn_ttfs_threshold is only read by the
# TTFSEncoder, so with the small encoder it is removed from the space automatically
# (space_for_task in screening_reduce.py): 14 dimensions with ttfs, 13 with small.
#
# When Phase 3 ends, screening_full.py runs by itself the weight evaluation +
# bootstrap vs ANN/PPO (bootstrap_compare_acrobot_auto.py). That requires
# wann_snn/scripts/eval_p3_weights.py to have the same weight table as the binary
# (already updated).
#
# IMPORTANT: the binaries must be rebuilt with the new table
# (./build.sh) before launching; otherwise they would train with the old range.
#
# Configurable environment variables (same names/defaults as run_all.sh):
#   JOBS_REDUCE   parallel processes in Phase 1         (default 8)
#   OMP_REDUCE    OMP threads per process in Phase 1    (default 64)
#   JOBS_FULL     parallel processes in Phase 2+3       (default 3)
#   OMP_FULL      OMP threads per process in Phase 2+3  (default 190)
#   ENCODERS      SNN encoders, separated by spaces     (default "ttfs small")
#   DECODERS      SNN decoders, separated by spaces     (default "first_spike rate_argmax")
#   TAG           run_key suffix                        (default w8)
#
# Uso:
#   bash run_optuna_acrobot_w8.sh
#   ENCODERS=small DECODERS=first_spike bash run_optuna_acrobot_w8.sh
#   JOBS_REDUCE=4 OMP_REDUCE=128 bash run_optuna_acrobot_w8.sh
#
# It is resumable: screening_reduce.py picks up results.csv/space_log.jsonl of the
# run_key if they exist; relaunching the script continues where it left off.

set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/workspace.sh"

JOBS_REDUCE=${JOBS_REDUCE:-8}
OMP_REDUCE=${OMP_REDUCE:-64}
JOBS_FULL=${JOBS_FULL:-3}
OMP_FULL=${OMP_FULL:-190}
ENCODERS=${ENCODERS:-"ttfs small"}
DECODERS=${DECODERS:-"first_spike rate_argmax"}
TAG=${TAG:-w8}
TASK=acrobot

# Safe against forgetting to rebuild: the new weight table ends in 8.0.
if ! grep -q "0.5, 1.0, 2.0, 3.0, 5.0, 8.0" src/SnnAcrobotTask.cpp; then
    echo "ERROR: src/SnnAcrobotTask.cpp does not have the new weight table." >&2
    exit 1
fi
if [ build/wann_acrobot -ot "$REPO/wann_snn/src/SnnAcrobotTask.cpp" ]; then
    echo "ERROR: build/wann_acrobot is older than src/SnnAcrobotTask.cpp; run ./build.sh first." >&2
    exit 1
fi

run_combo() {
    local enc=$1 dec=$2
    echo "=== $TASK | $enc | $dec | tag=$TAG ==="

    # Phase 1: space reduction (4 rounds x 30 trials)
    python "$SCRIPTS/screening_reduce.py" --task "$TASK" --encoder "$enc" --decoder "$dec" \
        --tag "$TAG" --rounds 4 --n 30 \
        --jobs "$JOBS_REDUCE" --omp "$OMP_REDUCE"

    # Phase 2+3: 40 trials, top 3 configs, 11 seeds each
    python "$SCRIPTS/screening_full.py" --task "$TASK" --encoder "$enc" --decoder "$dec" \
        --tag "$TAG" --mode both --n 40 --top 3 --seeds 11 \
        --jobs "$JOBS_FULL" --omp "$OMP_FULL"
}

for enc in $ENCODERS; do
    for dec in $DECODERS; do
        run_combo "$enc" "$dec"
    done
done
