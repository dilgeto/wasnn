#!/bin/bash
# Hyperparameter search (Phase 1 reduce -> Phase 2+3 full) for Mountain Car
# (discrete, disc_mc) and Racing Car with the REDUCED range of shared weights
# {0.5, 1, 1.5, 2, 2.5, 3}: the table Acrobot used before 2026-11-23, instead
# of the compiled table {0.5, 1, 2, 3, 5, 8} of these two tasks.
#
# Combinations (one per task):
#   disc_mc  small / rate_argmax   -> run_key disc_mc_small_rate_argmax_w3
#   car      ttfs  / first_spike   -> run_key car_ttfs_first_spike_w3
#
# How the range is applied: --weight-vals passes alg_weight_vals as a fixed override
# (see Hyperparams.h). It is recorded in each trial JSON and in each
# screening_full/<run_key>/p3_configs/*.json, and wann_eval_weights_<task> reads it back from
# there (-p), so the post-evaluation + bootstrap that screening_full.py
# runs at the end of Phase 3 uses the same table. The .wi of these runs index
# into {0.5..3}, not into {0.5..8}.
#
# Same as run_optuna_acrobot_w8.sh / run_optuna_discrete.sh:
#   - INITIAL_SPACE search space of screening_reduce.py (without --space-override)
#   - Phase 1 = 4 rounds x 30 trials; Phase 2 = 40 trials; Phase 3 = top 3 x 11 seeds
#   - --tag w3 -> its own run_key, it neither overwrites nor resumes the runs with the table up to 8
#
# IMPORTANT: the binaries must be built with alg_weight_vals support
# (./build.sh); the script checks it before launching.
#
# Configurable environment variables (same names/defaults as run_all.sh):
#   JOBS_REDUCE   parallel processes in Phase 1         (default 8)
#   OMP_REDUCE    OMP threads per process in Phase 1    (default 64)
#   JOBS_FULL     parallel processes in Phase 2+3       (default 3)
#   OMP_FULL      OMP threads per process in Phase 2+3  (default 190)
#   WEIGHT_VALS   table of 6 shared weights             (default 0.5,1,1.5,2,2.5,3)
#   TAG           run_key suffix                        (default w3)
#   COMBOS        task:encoder:decoder combinations     (default
#                 "disc_mc:small:rate_argmax car:ttfs:first_spike")
#
# Usage:
#   bash run_optuna_w3.sh
#   COMBOS="car:ttfs:first_spike" bash run_optuna_w3.sh      # Racing Car only
#   JOBS_REDUCE=4 OMP_REDUCE=128 bash run_optuna_w3.sh
#
# It is resumable: screening_reduce.py picks up results.csv/space_log.jsonl of the
# run_key if they exist; relaunching the script continues where it left off.

set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/workspace.sh"

JOBS_REDUCE=${JOBS_REDUCE:-8}
OMP_REDUCE=${OMP_REDUCE:-64}
JOBS_FULL=${JOBS_FULL:-3}
OMP_FULL=${OMP_FULL:-190}
WEIGHT_VALS=${WEIGHT_VALS:-"0.5,1,1.5,2,2.5,3"}
TAG=${TAG:-w3}
COMBOS=${COMBOS:-"disc_mc:small:rate_argmax car:ttfs:first_spike"}

# Safe against old binaries: without alg_weight_vals support they would silently
# train with the table compiled up to 8.0.
for task in disc_mc car; do
    for bin in "build/wann_${task}" "build/wann_eval_weights_${task}"; do
        if [ ! -x "$bin" ] || ! grep -qa "alg_weight_vals" "$bin"; then
            echo "ERROR: $bin does not exist or does not support alg_weight_vals; run ./build.sh first." >&2
            exit 1
        fi
    done
done

run_combo() {
    local task=$1 enc=$2 dec=$3
    echo "=== $task | $enc | $dec | tag=$TAG | weights={$WEIGHT_VALS} ==="

    # Phase 1: space reduction (4 rounds x 30 trials)
    python "$SCRIPTS/screening_reduce.py" --task "$task" --encoder "$enc" --decoder "$dec" \
        --tag "$TAG" --weight-vals "$WEIGHT_VALS" --rounds 4 --n 30 \
        --jobs "$JOBS_REDUCE" --omp "$OMP_REDUCE"

    # Phase 2+3: 40 trials, top 3 configs, 11 seeds each (+ eval/bootstrap)
    python "$SCRIPTS/screening_full.py" --task "$task" --encoder "$enc" --decoder "$dec" \
        --tag "$TAG" --weight-vals "$WEIGHT_VALS" --mode both --n 40 --top 3 --seeds 11 \
        --jobs "$JOBS_FULL" --omp "$OMP_FULL"
}

for combo in $COMBOS; do
    IFS=: read -r task enc dec <<< "$combo"
    run_combo "$task" "$enc" "$dec"
done
