#!/bin/bash
# At which step does CarTrack stabilise? 3 seeds in parallel, 6M steps (the preset uses 2M). CarTrack has no shaping.
#   scripts/stab_carrace.sh [extra sgrl.train flags]      Variables: see scripts/_stab_common.sh
set -euo pipefail
source "$(dirname "$0")/_stab_common.sh"
stab_run CarTrack est-carrace 6000000 12 - "$@"
