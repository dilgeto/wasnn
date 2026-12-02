#!/bin/bash
# Launches the wann_snn-style searches IN PARALLEL, each in its own tmux window.
#   scripts/screening_tmux.sh [all|connections|neurons|64x64]     (default: all = the 6 per-connections and per-neurons ones at once)
# Windows: con-mountaincar, con-acrobot, con-carrace (network with wann_snn's connections, results in screening/ and runs/)
#           neu-mountaincar, neu-acrobot, neu-carrace (network with wann_snn's neurons, in screening_neuronas/ and runs_neuronas/)
#           64-mountaincar, 64-acrobot, 64-carrace (preset's 64x64 network, in screening_64x64/ and runs_64x64/; only with `64x64`, not part of `all`)
# Attach: tmux attach -t screening   (Ctrl-b w: window list; Ctrl-b d: detach without stopping anything)
#
# Splits the machine's threads among the launched searches: processes per search = threads / number of searches, capped
# at 10 in phases 1 and 2 (TPE learns worse with more simultaneous trials) and at 33 in phase 3 (there are 33 runs). Before
# launching it checks that it fits in RAM (≈1.5 GB per process) and that no other search is already running.
# Variables: JOBS JOBS2 JOBS3 (processes per phase), N2 (trials of phase 2, default 40), SESSION (default screening),
#            THREADS and MEM_GB (to force the assumed resources), DRY=1 (only shows what it would do), FORCE=1.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/workspace.sh"
source scripts/_screening_nets.sh
VARIANT="${1:-all}"; SESSION="${SESSION:-screening}"; N2="${N2:-40}"
case "$VARIANT" in all|connections|neurons|64x64) ;; *) echo "usage: $0 [all|connections|neurons|64x64]" >&2; exit 1 ;; esac
[ -f .venv/bin/activate ] && . .venv/bin/activate
python scripts/check_env.py --quiet || { echo "!! the environment is not ready (see above); launching nothing" >&2; exit 1; }
[ -n "${DRY:-}" ] || command -v tmux > /dev/null || { echo "!! tmux is not installed" >&2; exit 1; }

entries=()  # label|script|screening folder|runs folder|hidden
add() {  # <prefix> <script> <hidden> <screening> <runs>
  local lab="${2#screening_}"; lab="${lab%.sh}"
  entries+=("$1-$lab|$2|$4|$5|$3")
}
if [ "$VARIANT" = all ] || [ "$VARIANT" = connections ]; then
  add con screening_mountaincar.sh "$HID_CON_MC" screening runs
  add con screening_acrobot.sh "$HID_CON_ACROBOT" screening runs
  add con screening_carrace.sh "$HID_CON_CAR" screening runs
fi
if [ "$VARIANT" = all ] || [ "$VARIANT" = neurons ]; then
  add neu screening_mountaincar.sh "$HID_NEU_MC" screening_neuronas runs_neuronas
  add neu screening_acrobot.sh "$HID_NEU_ACROBOT" screening_neuronas runs_neuronas
  add neu screening_carrace.sh "$HID_NEU_CAR" screening_neuronas runs_neuronas
fi
if [ "$VARIANT" = 64x64 ]; then
  add 64 screening_mountaincar.sh "$HID_64_MC" screening_64x64 runs_64x64
  add 64 screening_acrobot.sh "$HID_64_ACROBOT" screening_64x64 runs_64x64
  add 64 screening_carrace.sh "$HID_64_CAR" screening_64x64 runs_64x64
fi
R=${#entries[@]}

# --- resources ---
T="${THREADS:-$(python -c 'import os; print(len(os.sched_getaffinity(0)))')}"
MEM="${MEM_GB:-$(awk '/MemAvailable/ {printf "%d", $2 / 1048576}' /proc/meminfo)}"
clamp() { local v=$1 lo=$2 hi=$3; [ "$v" -lt "$lo" ] && v=$lo; [ "$v" -gt "$hi" ] && v=$hi; echo "$v"; }
PER=$(( T / R ))
JOBS="${JOBS:-$(clamp "$PER" 1 10)}"; JOBS2="${JOBS2:-$(clamp "$PER" 1 10)}"; JOBS3="${JOBS3:-$(clamp "$PER" 1 33)}"
MAXJ=$JOBS; [ "$JOBS2" -gt "$MAXJ" ] && MAXJ=$JOBS2; [ "$JOBS3" -gt "$MAXJ" ] && MAXJ=$JOBS3
PEAK=$(( R * MAXJ )); NEED=$(( PEAK * 3 / 2 ))
echo "parallel searches: $R | threads: $T | free RAM: ${MEM} GB"
echo "processes per search: phase 1 = $JOBS, phase 2 = $JOBS2, phase 3 = $JOBS3  (peak: up to $PEAK processes, ~${NEED} GB)"
if [ "$NEED" -gt $(( MEM * 9 / 10 )) ]; then
  echo "!! the peak (~${NEED} GB) does not fit in the free RAM (${MEM} GB): you risk the system killing processes for lack of memory." >&2
  echo "   Launch fewer searches at a time (variant 'connections' or 'neurons', or one task with scripts/screening_<task>.sh)," >&2
  echo "   lower JOBS/JOBS2/JOBS3, or force with FORCE=1 if you know what you are doing." >&2
  [ -n "${FORCE:-}" ] || [ -n "${DRY:-}" ] || exit 1
fi
if [ "$PER" -lt 3 ]; then
  echo "WARNING: with $T threads for $R searches that is $PER per search. Launching them all at once does NOT speed up the total (the work" >&2
  echo "         is the same and is limited by the threads): it only makes them all finish at the end. On a large machine it does pay off." >&2
fi
if pgrep -f "scripts/screening.py --task" > /dev/null && [ -z "${FORCE:-}" ]; then
  echo "!! searches are already running (pgrep -af 'scripts/screening.py'); launching again on the same folders would mix them." >&2
  echo "   Stop them first, or use FORCE=1." >&2
  [ -n "${DRY:-}" ] || exit 1
fi
if [ -z "${DRY:-}" ] && tmux has-session -t "$SESSION" 2> /dev/null; then
  echo "!! the tmux session '$SESSION' already exists. Close it (tmux kill-session -t $SESSION) or use SESSION=another_name." >&2
  exit 1
fi

[ -n "${DRY:-}" ] || tmux new-session -d -s "$SESSION" -n info "bash"
for e in "${entries[@]}"; do
  IFS='|' read -r label script scr runs hid <<< "$e"
  cmd="cd '$PWD' && JOBS=$JOBS JOBS2=$JOBS2 JOBS3=$JOBS3 N2=$N2 SCR_DIR=$scr RUNS_DIR=$runs HIDDEN=\"$hid\" scripts/$script; echo; printf 'Finished. Press Enter to close this window... '; read x"
  if [ -n "${DRY:-}" ]; then
    echo; echo "[$label]"; echo "  $cmd"
  else
    tmux new-window -d -t "$SESSION" -n "$label" "$cmd"
    echo "launched: $label  (hidden $hid; results in $scr/ and $runs/)"
  fi
done
if [ -z "${DRY:-}" ]; then
  echo; echo "Attach with:  tmux attach -t $SESSION      (Ctrl-b w: windows, Ctrl-b d: detach without stopping anything)"
fi
