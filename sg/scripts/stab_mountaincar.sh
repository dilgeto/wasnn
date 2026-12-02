#!/bin/bash
# At which step does MountainCar stabilise? 3 seeds in parallel, 3M steps (the preset uses 1M), with shaping 10 as wann_snn.
#   scripts/stab_mountaincar.sh [extra sgrl.train flags]  Variables: see scripts/_stab_common.sh
set -euo pipefail
source "$(dirname "$0")/_stab_common.sh"
stab_run MountainCarDiscrete est-mountaincar 3000000 12 10 "$@"
