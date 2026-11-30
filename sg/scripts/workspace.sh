# Sourced by the shell scripts of this directory: moves to the workspace runs/sg/ (created on demand).
# The workspace mirrors the layout of the original surrogate-gradient project -- runs/, runs_default/, runs_quant/,
# screening*/, optuna/ -- plus links to the code (sgrl/, scripts/, csrc/, tests/), so every relative path in these
# scripts keeps its meaning and new training runs never write into the versioned data/ directory.
# To evaluate the networks that ship with the repository, copy them in first:  python stage_data.py --only sg
SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPTS/../.." && pwd)"
WS="$REPO/runs/sg"
mkdir -p "$WS"
for n in sgrl scripts csrc tests pyproject.toml; do
  [ -e "$WS/$n" ] || ln -s "../../sg/$n" "$WS/$n"
done
# Python environment: runs/sg/.venv or the repository .venv (the sg dependencies are heavy: torch, snntorch)
if [ -z "${VIRTUAL_ENV:-}" ]; then
  for v in "$WS/.venv" "$REPO/.venv"; do
    if [ -f "$v/bin/activate" ]; then . "$v/bin/activate"; break; fi
  done
fi
cd "$WS"
