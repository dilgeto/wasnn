# Sourced by the shell scripts of this directory: moves to the workspace runs/wann_ann/ (created on demand),
# which mirrors the legacy layout (log/, screening_*/, eval_results/, ... plus build/ and p/ links).
# Sets SCRIPTS (this directory), REPO (repository root) and WS (workspace). See wasnn_paths.py.
SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPTS/../.." && pwd)"
WS="$REPO/runs/wann_ann"
mkdir -p "$WS"/{log,screening_reduce,screening_full,eval_results,bootstrap_results,graficos}
[ -e "$WS/build" ] || ln -s ../../build "$WS/build"
[ -e "$WS/p" ]     || ln -s ../../p "$WS/p"
# Python environment: the repository's .venv if there is one, otherwise whatever python is on PATH
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f "$REPO/.venv/bin/activate" ]; then source "$REPO/.venv/bin/activate"; fi
cd "$WS"
