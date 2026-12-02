#!/bin/bash
# Repeats Phases 2 and 3 (screening_full.py) of acrobot, disc_mc and car reusing the Phase 1
# already done (screening_reduce/<task>/space_log.jsonl), without overwriting the previous results.
#
# New outputs (with TAG=v2):  screening_full/<task>_v2/   log/full_p2_<task>_v2/   log/full_p3_<task>_v2/
# Those of the previous run (screening_full/<task>/, log/full_p*_<task>/) are not touched.
#
# USAGE: bash run_full_again.sh [TAG]      (default TAG: v2)
# NOTE:  TRAINS for hours or days. Requires ./build.sh and the Phase 1 of each task.

# ───────────────────────────── CONFIGURATION ─────────────────────────────
TASKS="car"
JOBS_FULL=2          # Phase 2+3 runs in parallel
OMP_FULL=265         # OpenMP threads per run                -> 3 x 190 = 570
N_FULL=20            # Phase 2: trials
TOP=3                # Phase 3: best configurations to validate
SEEDS=11             # Phase 3: seeds per configuration
PATIENCE=0           # early stopping (generations without a record); 0 = disabled in car too
SEED=0               # base seed of the search (change it so it does not repeat the same trials)
# ──────────────────────────────────────────────────────────────────────────

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/workspace.sh"

TAG="${1:-v2}"
PYTHON="${PYTHON:-python3}"   # workspace.sh activates the repository .venv if it exists

# Preliminary checks, before starting to train
for task in $TASKS; do
    if [ ! -x "./build/ann_${task}" ]; then
        echo "ERROR: ./build/ann_${task} is missing. Build first with ./build.sh" >&2
        exit 1
    fi
    if [ ! -s "screening_reduce/${task}/space_log.jsonl" ]; then
        echo "ERROR: Phase 1 of ${task} is missing (screening_reduce/${task}/space_log.jsonl)" >&2
        exit 1
    fi
    if [ -e "screening_full/${task}_${TAG}" ]; then
        echo "ERROR: screening_full/${task}_${TAG} already exists; use another TAG" >&2
        exit 1
    fi
done

for task in $TASKS; do
    echo "=== $task (tag: $TAG, Phase 1: screening_reduce/$task) ==="
    "$PYTHON" "$SCRIPTS/screening_full.py" --task "$task" \
        --mode both --n "$N_FULL" --top "$TOP" --seeds "$SEEDS" \
        --jobs "$JOBS_FULL" --omp "$OMP_FULL" --seed "$SEED" \
        --early-stop-patience "$PATIENCE" \
        --tag "$TAG" --reduce-from "$task"
done
