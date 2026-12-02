# Common functions of stab_acrobot.sh, stab_mountaincar.sh and stab_carrace.sh (loaded with `source`).
# They train several seeds IN PARALLEL with a larger budget than the preset's and then run
# scripts/plateau.py to see at which step the evaluation curve stabilises.
#
# Environment variables (all optional):
#   DEVICE    cpu | cuda | cuda:N (default cpu)        SEEDS   seeds separated by spaces (default "0 1 2")
#   STEPS     steps per run (default: the task's)     SHAPING scale of --reward-shaping (default 10 in Acrobot and
#                                                      MountainCar, as in wann_snn; 0 = no shaping)
#   EVAL_EVERY iterations between evaluations (default ~50k steps)   EVAL_EPISODES episodes per evaluation (default 20)
#   OUT       results directory (default runs)      THREADS torch threads per process (default 1)
# The script's arguments are appended to the sgrl.train flags (and override them).

DEVICE="${DEVICE:-cpu}"
SEEDS="${SEEDS:-0 1 2}"
EVAL_EPISODES="${EVAL_EPISODES:-20}"
OUT="${OUT:-runs}"
THREADS="${THREADS:-1}"

# One thread per process in ALL libraries: parallelisation is by processes. Without this, on a large server each
# process (numpy/OpenBLAS/MKL/OpenMP) may open as many threads as the machine has cores and they get in each other's way.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
source "$(dirname "${BASH_SOURCE[0]}")/workspace.sh"
[ -f .venv/bin/activate ] && . .venv/bin/activate

# stab_run <sgrl env> <name prefix> <default steps> <default eval-every> <default shaping, - if not applicable> [flags...]
stab_run() {
  local env=$1 prefix=$2 steps=${STEPS:-$3} every=${EVAL_EVERY:-$4} shaping=${SHAPING:-$5}; shift 5
  local flags=() pids=() rc=0 s
  if [ "$shaping" = "-" ]; then shaping="n/a"  # task without potential (CarTrack)
  elif [ "$shaping" != "0" ]; then flags+=(--reward-shaping "$shaping")
  else prefix="$prefix-ns"; fi
  mkdir -p "$OUT/_logs"
  # fail early if a GPU was requested and torch does not see it (sgrl.train also aborts, but this warns before launching)
  case "$DEVICE" in cuda*) python -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)" \
    || { echo "!! DEVICE=$DEVICE but torch sees no GPU" >&2; return 1; };; esac
  echo ">> $env · $steps steps · seeds: $SEEDS · $DEVICE · shaping ${shaping} · results in $OUT/$prefix-s*"
  for s in $SEEDS; do
    python -m sgrl.train --env "$env" "${flags[@]}" --steps "$steps" --eval-every "$every" \
      --eval-episodes "$EVAL_EPISODES" --device "$DEVICE" --threads "$THREADS" --seed "$s" \
      --name "$prefix-s$s" --out "$OUT" "$@" > "$OUT/_logs/$prefix-s$s.log" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  [ "$rc" -eq 0 ] || { echo "!! some run failed; check $OUT/_logs/$prefix-s*.log" >&2; return 1; }
  python scripts/plateau.py "$OUT/$prefix-s*"
}
