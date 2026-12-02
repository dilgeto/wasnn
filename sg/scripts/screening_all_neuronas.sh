#!/bin/bash
# Variant of screening_all.sh with fully connected networks with as many NEURONS as each task's wann_snn network
# (instead of as many connections). Counts as neurons the inputs + hidden + outputs of our actor, i.e. the
# WANN nodes without their bias node: CarTrack 26 (WANN 27 nodes), Acrobot 34 (35), MountainCar 36 (37).
# A dense network with those neurons has many more connections: 142, 279 and 317 (WANN: 35, 44 and 79).
#   scripts/screening_all_neuronas.sh             # MountainCar, Acrobot and CarTrack, one after another, for a 12-thread PC
#   HID_CAR="8 7" HID_ACROBOT="14 13" HID_MC="16 15" JOBS=10 JOBS2=10 JOBS3=11 N2=40 scripts/screening_all_neuronas.sh   (default)
# Results in screening_neuronas/ and runs_neuronas/ so they do not get mixed with those of the per-connections variant.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/workspace.sh"
source scripts/_screening_nets.sh
[ -f .venv/bin/activate ] && . .venv/bin/activate
python scripts/check_env.py --quiet || { echo "!! the environment is not ready (see above); launching nothing" >&2; exit 1; }
export JOBS="${JOBS:-10}" JOBS2="${JOBS2:-10}" JOBS3="${JOBS3:-11}" N2="${N2:-40}"
export SCR_DIR="${SCR_DIR:-screening_neuronas}" RUNS_DIR="${RUNS_DIR:-runs_neuronas}"
run() {  # <script> <hidden>
  echo; echo "################ $1  (hidden $2)  $(date '+%F %T')"
  HIDDEN="$2" "scripts/$1" || echo "!! $1 finished with an error; continuing with the next task"
}
run screening_mountaincar.sh "${HID_MC:-$HID_NEU_MC}"
run screening_acrobot.sh "${HID_ACROBOT:-$HID_NEU_ACROBOT}"
run screening_carrace.sh "${HID_CAR:-$HID_NEU_CAR}"
echo; echo "################ finished $(date '+%F %T')"
