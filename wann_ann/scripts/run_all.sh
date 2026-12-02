#!/bin/bash
# Hyperparameter screening of the WANN with classical ANN on Acrobot, discrete Mountain Car and Car.
# For each task, in this order:
#   Phase 1   screening_reduce.py  (Optuna TPE + search-space reduction)
#   Phase 2+3 screening_full.py    (full-budget search in the reduced space, and
#                                  re-running the best configurations with several seeds)
#
# Same protocol and same ranges as wann_snn's run_all.sh (SNN). Only the
# hyperparameters that exist in both are searched (alg_probMoo, prob_addConn/addNode/enable/mutAct/initEnable,
# select_cullRatio/eliteRatio/tournSize).
#
# USAGE: bash run_all.sh        (no arguments; the values are changed below)
# NOTE:  TRAINS for hours or days. Requires building first (./build.sh).

# ───────────────────────────── CONFIGURATION ─────────────────────────────
# Parallelism (total threads used ≈ JOBS × OMP; the machine has 576)
JOBS_REDUCE=8        # Phase 1 trials in parallel
OMP_REDUCE=64        # OpenMP threads per trial in Phase 1     -> 8 x 64  = 512
JOBS_FULL=3          # Phase 2+3 runs in parallel
OMP_FULL=190         # OpenMP threads per run in Phase 2+3     -> 3 x 190 = 570

# Budget
ROUNDS=4             # Phase 1: reduction rounds
N_REDUCE=30          # Phase 1: trials per round
N_FULL=20            # Phase 2: trials
TOP=3                # Phase 3: best configurations to validate
SEEDS=11             # Phase 3: seeds per configuration
# ──────────────────────────────────────────────────────────────────────────

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/workspace.sh"

PYTHON="${PYTHON:-python3}"   # workspace.sh activates the repository .venv if it exists

for task in acrobot disc_mc car; do
    if [ ! -x "./build/ann_${task}" ]; then
        echo "ERROR: ./build/ann_${task} is missing. Build first with ./build.sh" >&2
        exit 1
    fi
done

for task in acrobot disc_mc car; do
    echo "=== $task ==="
    "$PYTHON" "$SCRIPTS/screening_reduce.py" --task "$task" \
        --rounds "$ROUNDS" --n "$N_REDUCE" \
        --jobs "$JOBS_REDUCE" --omp "$OMP_REDUCE"
    "$PYTHON" "$SCRIPTS/screening_full.py" --task "$task" \
        --mode both --n "$N_FULL" --top "$TOP" --seeds "$SEEDS" \
        --jobs "$JOBS_FULL" --omp "$OMP_FULL"
done
