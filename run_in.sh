#!/bin/bash
# Runs a command inside the workspace of a component, where the binaries find their inputs and write their outputs:
# p/ (configs) and build/ (binaries) are linked there, and log/, screening_*/, eval_results/ ... are created on demand.
# The C++ binaries read and write paths relative to the current directory (p/<task>.json, log/<prefix>_*), so run
# them through this script instead of from the repository root, which would create a stray log/ there.
#
#   ./run_in.sh wann_snn ./build/wann_car_eval -f log/full_p3_car_ttfs_first_spike_discrete/rank00_seed00_best.out \
#                         -d p/car_snn.json -p screening_full/car_ttfs_first_spike_discrete/p3_configs/rank00_seed00.json -n 1
#   ./run_in.sh wann_ann  ./build/ann_car_eval_weights ...
#
# The published networks are copied into the workspaces first with:  python stage_data.py
set -euo pipefail
[ $# -ge 2 ] || { sed -n '2,11p' "$0" >&2; exit 2; }
COMP="$1"; shift
case "$COMP" in wann_snn|wann_ann|sg) ;; *) echo "component must be wann_snn, wann_ann or sg (got '$COMP')" >&2; exit 2;; esac
ROOT="$(cd "$(dirname "$0")" && pwd)"
if [ "$COMP" = sg ]; then source "$ROOT/sg/scripts/workspace.sh"; else source "$ROOT/$COMP/scripts/workspace.sh"; fi
exec "$@"
