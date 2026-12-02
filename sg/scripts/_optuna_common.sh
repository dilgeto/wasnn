# Common functions of optuna_acrobot.sh, optuna_mountaincar.sh and optuna_carrace.sh (loaded with `source`).
#
# Environment variables (all optional):
#   WORKERS   simultaneous trials (processes sharing the study; default 4, see the note below)
#   TRIALS1   total trials of phase 1 (default 50)      TRIALS2   total trials of phase 2 (default 40)
#   DEVICE    cpu | cuda | cuda:N (default cpu)         THREADS   torch threads per process (default 1)
#   STUDY     prefix of the studies (default: the task's): <STUDY>-f1 and <STUDY>-f2
#   LOGS      what is printed to the terminal (the full logs always go to optuna/logs/): trials (default: the plan at the
#             start of each phase and one line per finished trial, with its time) | full (in addition, everything each
#             process writes, prefixed with [wN]) | off (nothing, only the plan)
#   SEEDS_PER_TRIAL  seeds averaged in each trial (default: the task's: 3 in MountainCar, 1 in the others)
#   VALIDATE  K > 0: at the end, retrain the top K of phase 2 with 11 new seeds (default 0)
#   JOBS      simultaneous validation runs (default 0 = as many as fit: free cores and RAM)
#   AIM_REPO  Aim repository (aim://host:53800 or local path); if omitted Aim is not used. Needs `pip install aim`.
# The script's arguments are appended to the base config (e.g. --steps 300000) and override the presets.

# Note on WORKERS: the search (TPE) and the pruner learn from FINISHED trials, so more simultaneous trials
# = decisions with less information (with 4 at a time, each new trial is chosen without knowing, at most, the 3 in progress).
# Moreover each additional process yields less because it shares cores. The validation, on the other hand, is fully
# independent runs and is worth parallelising as much as possible (JOBS).
WORKERS="${WORKERS:-4}"
TRIALS1="${TRIALS1:-50}"
TRIALS2="${TRIALS2:-40}"
DEVICE="${DEVICE:-cpu}"
THREADS="${THREADS:-1}"
VALIDATE="${VALIDATE:-0}"
JOBS="${JOBS:-0}"
SEEDS_PER_TRIAL="${SEEDS_PER_TRIAL:-}"
LOG_MODE="${LOGS:-trials}"
AIM_REPO="${AIM_REPO:-}"

# One thread per process in ALL libraries: parallelisation is by processes. Without this, on a large server each
# process (numpy/OpenBLAS/MKL/OpenMP) may open as many threads as the machine has cores and they get in each other's way.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
source "$(dirname "${BASH_SOURCE[0]}")/workspace.sh"
[ -f .venv/bin/activate ] && . .venv/bin/activate
mkdir -p optuna/logs

# Fail early and with a clear message, instead of launching 0 processes or dying inside the logs.
if ! [[ "$WORKERS" =~ ^[1-9][0-9]*$ ]]; then
  echo "!! WORKERS must be an integer >= 1 (it is '$WORKERS'). NOTE: nproc obeys OMP_NUM_THREADS; use nproc --all" >&2
  exit 1
fi
python -c "import optuna" 2>/dev/null || { echo "!! cannot import optuna with $(command -v python); run: python -c 'import optuna'" >&2; exit 1; }

# stream <n> <study>: copies process n's output to the terminal (according to LOGS). By default only the lines of
# finished trials, reformatted: "<date time> · <study> · wN · trial K · value V · best: trial B (V*) · {parameters}".
stream() {
  case "$LOG_MODE" in
    off) cat > /dev/null ;;
    full) sed -u "s/^/[w$1] /" ;;
    *) { grep --line-buffered -E 'Trial [0-9]+ finished' || true; } \
         | sed -u -E "s/^\[I ([0-9-]+ [0-9:]+),[0-9]+\] Trial ([0-9]+) finished with value: ([^ ]+) and parameters: (\{.*\})\. Best is trial ([0-9]+) with value: ([^ ]+)\./\1 · $2 · w$1 · trial \2 · value \3 · best: trial \5 (\6) · \4/" ;;
  esac
}

# run_phase <study> <phase> <total trials> <base flags...>
# Launches WORKERS processes with the same study and waits for them to finish. --n-trials is per process.
run_phase() {
  local study=$1 phase=$2 total=$3; shift 3
  local per=$(( (total + WORKERS - 1) / WORKERS )) pids=() i rc=0
  local aim=() seeds=()
  [ -n "$AIM_REPO" ] && aim=(--aim-repo "$AIM_REPO")
  [ -n "$SEEDS_PER_TRIAL" ] && seeds=(--seeds-per-trial "$SEEDS_PER_TRIAL")
  echo
  echo "== $study · phase $phase · $total trials ($WORKERS processes x $per) · full logs: optuna/logs/$study-w*.log =="
  python scripts/optuna_search.py --describe --study "$study" --phase "$phase" "${seeds[@]}" -- "$@" || return 1
  for ((i = 0; i < WORKERS; i++)); do
    { set -o pipefail; PYTHONUNBUFFERED=1 python scripts/optuna_search.py --study "$study" --phase "$phase" --n-trials "$per" \
        "${seeds[@]}" "${aim[@]}" -- "$@" 2>&1 | tee "optuna/logs/$study-w$i.log" | stream "$i" "$study"
      r=$?; [ "$r" -eq 0 ] || echo "!! w$i finished with an error (code $r); see optuna/logs/$study-w$i.log" >&2; exit "$r"; } &
    pids+=($!)
    sleep 5  # prevents the processes from creating the study's SQLite database at the same time
  done
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  [ "$rc" -eq 0 ] || echo "!! some process of $study failed; check optuna/logs/$study-w*.log" >&2
  return "$rc"
}

# best_argv <study>: prints, one per line, the study's base config + the flags of the best trial.
best_argv() {
  python - "$1" <<'PY'
import shlex, sys
import optuna
s = optuna.load_study(study_name=sys.argv[1], storage=f"sqlite:///optuna/{sys.argv[1]}.db")
print("\n".join(shlex.split(s.user_attrs["base_argv"] + " " + s.best_trial.user_attrs["flags"])))
PY
}

# optuna_two_phase <default prefix> <base flags...>
# Phase 1 (PPO + beta) -> fixes the best trial as base -> phase 2 (surrogate, gains, T, ...) -> reports.
optuna_two_phase() {
  local prefix="${STUDY:-$1}"; shift
  local base=(--device "$DEVICE" --threads "$THREADS" "$@")
  local f1="$prefix-f1" f2="$prefix-f2"

  run_phase "$f1" 1 "$TRIALS1" "${base[@]}"
  PYTHONWARNINGS=ignore python scripts/optuna_report.py "$f1" --top 5 --plot

  local best
  mapfile -t best < <(best_argv "$f1")
  run_phase "$f2" 2 "$TRIALS2" "${best[@]}"
  PYTHONWARNINGS=ignore python scripts/optuna_report.py "$f2" --top 5 --plot

  if [ "$VALIDATE" -gt 0 ]; then
    python scripts/optuna_report.py "$f2" --validate "$VALIDATE" --jobs "$JOBS"
  else
    echo ">> to validate the top with 11 new seeds (all runs in parallel): python scripts/optuna_report.py $f2 --validate 3"
  fi
}
