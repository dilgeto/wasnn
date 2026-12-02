#!/bin/bash
# wann_snn-style search for discrete MountainCar (shaping 10, 500 000 steps at full budget).
#   [JOBS=8 JOBS2=4 JOBS3=0 N2=20 HIDDEN="3 2" SCR_DIR=screening RUNS_DIR=runs] scripts/screening_mountaincar.sh [extra scripts/screening.py flags]
# Results in screening/disc_mc/ and runs/. The terminal output also goes to screening/mountaincar.out.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/workspace.sh"
[ -f .venv/bin/activate ] && . .venv/bin/activate
SCR_DIR="${SCR_DIR:-screening}"; RUNS_DIR="${RUNS_DIR:-runs}"
mkdir -p "$SCR_DIR"
python scripts/screening.py --task disc_mc --mode all --jobs "${JOBS:-8}" --jobs2 "${JOBS2:-4}" --jobs3 "${JOBS3:-0}" --n2 "${N2:-20}" ${HIDDEN:+--hidden $HIDDEN} --dir "$SCR_DIR" --runs-dir "$RUNS_DIR" "$@" 2>&1 | tee "$SCR_DIR/mountaincar.out"
