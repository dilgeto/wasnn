#!/bin/bash
# Variant of screening_all.sh with the preset's network: fully connected 64x64 (4544 connections in Acrobot, 4800 in
# CarTrack, 4416 in MountainCar), same search procedure as the per-connections and per-neurons variants.
#   scripts/screening_all_64.sh                   # MountainCar, Acrobot and CarTrack, one after another, for a 12-thread PC
#   JOBS=10 JOBS2=10 JOBS3=11 N2=40 scripts/screening_all_64.sh      (default values)
# Results in screening_64x64/ and runs_64x64/ (runs_default/ are the 64x64 networks of the Optuna search: they are not touched).
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/workspace.sh"
source scripts/_screening_nets.sh
[ -f .venv/bin/activate ] && . .venv/bin/activate
python scripts/check_env.py --quiet || { echo "!! the environment is not ready (see above); launching nothing" >&2; exit 1; }
export JOBS="${JOBS:-10}" JOBS2="${JOBS2:-10}" JOBS3="${JOBS3:-11}" N2="${N2:-40}"
export SCR_DIR="${SCR_DIR:-screening_64x64}" RUNS_DIR="${RUNS_DIR:-runs_64x64}"
run() {  # <script> <hidden>
  echo; echo "################ $1  (hidden $2)  $(date '+%F %T')"
  HIDDEN="$2" "scripts/$1" || echo "!! $1 finished with an error; continuing with the next task"
}
run screening_mountaincar.sh "${HID_MC:-$HID_64_MC}"
run screening_acrobot.sh "${HID_ACROBOT:-$HID_64_ACROBOT}"
run screening_carrace.sh "${HID_CAR:-$HID_64_CAR}"
echo; echo "################ finished $(date '+%F %T')"
