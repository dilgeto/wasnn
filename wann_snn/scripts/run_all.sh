#!/bin/bash
# Runs the complete screening (Phase 1 reduce → Phase 2+3 full) for all
# task/encoder/decoder combinations.
#
# Configurable environment variables:
#   JOBS_REDUCE   parallel threads in Phase 1  (default 8)
#   OMP_REDUCE    OMP threads per process in Phase 1 (default 64)
#   JOBS_FULL     parallel threads in Phase 2+3 (default 3)
#   OMP_FULL      OMP threads per process in Phase 2+3 (default 190)
#
# Uso:
#   bash run_all.sh
#   JOBS_REDUCE=4 OMP_REDUCE=128 bash run_all.sh

set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/workspace.sh"

JOBS_REDUCE=${JOBS_REDUCE:-8}
OMP_REDUCE=${OMP_REDUCE:-64}
JOBS_FULL=${JOBS_FULL:-3}
OMP_FULL=${OMP_FULL:-190}

run_combo() {
    local task=$1 enc=$2 dec=$3
    echo "=== $task | $enc | $dec ==="
    python "$SCRIPTS/screening_reduce.py" --task "$task" --encoder "$enc" --decoder "$dec" \
        --rounds 4 --n 30 \
        --jobs "$JOBS_REDUCE" --omp "$OMP_REDUCE"
    python "$SCRIPTS/screening_full.py" --task "$task" --encoder "$enc" --decoder "$dec" \
        --mode both --n 20 --top 3 --seeds 11 \
        --jobs "$JOBS_FULL" --omp "$OMP_FULL"
}

# ── Acrobot (discrete actions: first_spike, rate_argmax) ────────────────────
for enc in ttfs small; do
    for dec in first_spike rate_argmax; do
        run_combo acrobot "$enc" "$dec"
    done
done

# ── discrete Mountain Car (discrete actions: first_spike, rate_argmax) ──────
for enc in ttfs small; do
    for dec in first_spike rate_argmax; do
        run_combo disc_mc "$enc" "$dec"
    done
done

# ── Racing Car (continuous action: first_spike, rate) ─────────────────────────
for enc in ttfs small; do
    for dec in first_spike rate; do
        run_combo car "$enc" "$dec"
    done
done
