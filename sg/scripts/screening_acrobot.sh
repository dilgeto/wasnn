#!/bin/bash
# wann_snn-style search for Acrobot: phase 1 (space reduction, 25 % of the steps), phase 2 and phase 3 (top 3 x 11 seeds).
#   [JOBS=8 JOBS2=4 JOBS3=0 N2=20 HIDDEN="3 2" SCR_DIR=screening RUNS_DIR=runs] scripts/screening_acrobot.sh [extra scripts/screening.py flags, e.g. --jobs 12]
# Results in screening/acrobot/ and runs/. The terminal output also goes to screening/acrobot.out.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/workspace.sh"
[ -f .venv/bin/activate ] && . .venv/bin/activate
SCR_DIR="${SCR_DIR:-screening}"; RUNS_DIR="${RUNS_DIR:-runs}"
mkdir -p "$SCR_DIR"
python scripts/screening.py --task acrobot --mode all --jobs "${JOBS:-8}" --jobs2 "${JOBS2:-4}" --jobs3 "${JOBS3:-0}" --n2 "${N2:-20}" ${HIDDEN:+--hidden $HIDDEN} --dir "$SCR_DIR" --runs-dir "$RUNS_DIR" "$@" 2>&1 | tee "$SCR_DIR/acrobot.out"
