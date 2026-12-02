#!/bin/bash
# Two-phase hyperparameter search for MountainCarDiscrete (3 seeds per trial and no pruning, see TASK_DEFAULTS).
#   scripts/optuna_mountaincar.sh [extra sgrl.train flags, e.g. --steps 500000]
# Environment variables: see scripts/_optuna_common.sh
set -euo pipefail
source "$(dirname "$0")/_optuna_common.sh"
optuna_two_phase mountaincar --env MountainCarDiscrete "$@"
