#!/bin/bash
# Two-phase hyperparameter search for CarTrack, the racing car (no pruning before the 5th evaluation, see TASK_DEFAULTS).
#   scripts/optuna_carrace.sh [extra sgrl.train flags, e.g. --steps 1000000]
# Environment variables: see scripts/_optuna_common.sh
set -euo pipefail
source "$(dirname "$0")/_optuna_common.sh"
optuna_two_phase carrace --env CarTrack "$@"
