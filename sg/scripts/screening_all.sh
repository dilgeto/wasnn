#!/bin/bash
# The three wann_snn-style searches, ONE AFTER ANOTHER, for a 12-thread PC. Fully connected networks with as many
# CONNECTIONS as each task's wann_snn network (35 in CarTrack, 44 in Acrobot, 79 in MountainCar); phase 2 of 40 trials.
#   scripts/screening_all.sh                      # in this order: MountainCar, Acrobot, CarTrack
#   JOBS=10 JOBS2=10 JOBS3=11 scripts/screening_all.sh   (default values)
# 10 / 10 / 11 simultaneous processes give exact waves (30 trials = 3x10, 40 = 4x10, 33 runs = 3x11) and leave 1 thread
# free for the system; with 12 there would be half-empty waves (12, 12, 6) and it would take the same.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/workspace.sh"
source scripts/_screening_nets.sh
[ -f .venv/bin/activate ] && . .venv/bin/activate
python scripts/check_env.py --quiet || { echo "!! the environment is not ready (see above); launching nothing" >&2; exit 1; }
export JOBS="${JOBS:-10}" JOBS2="${JOBS2:-10}" JOBS3="${JOBS3:-11}" N2="${N2:-40}"
run() {  # <script> <hidden>
  echo; echo "################ $1  (hidden $2)  $(date '+%F %T')"
  HIDDEN="$2" "scripts/$1" || echo "!! $1 finished with an error; continuing with the next task"
}
run screening_mountaincar.sh "${HID_MC:-$HID_CON_MC}"
run screening_acrobot.sh "${HID_ACROBOT:-$HID_CON_ACROBOT}"
run screening_carrace.sh "${HID_CAR:-$HID_CON_CAR}"
echo; echo "################ finished $(date '+%F %T')"
