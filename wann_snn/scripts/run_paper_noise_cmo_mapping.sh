#!/usr/bin/env bash
# ReRAM-CMO sweep with aihwkit's default range (g_max 88.199997, g_min 9.0 uS: those of the SingleDeviceConductanceConverter
# that ReRamCMONoiseModel uses when no values are passed) and with a weight->conductance mapping that does NOT distort the weights at zero noise, at the 5 occupancies,
# for WANN and SG (same connections / same neurons / 64x64). Replaces the CMO data of paper_noise_occ and paper_noise ("legacy"
# mapping), where the clipping to g_min zeroed/shrank the weights even with zero noise (above all in SG).
# The CMO data of 8-90 uS (paper_noise, paper_noise_occ) are NOT reused: another range and legacy mapping.
# ONLY EVALUATES (does not train). Same protocol as run_paper_noise_occupancy.sh (30 chips x 1 read, seed 0). CMO only:
# PCM has no floor and its data do not change.
#
#   MAPPING=pair    differential pair with g_min on both branches (like aihwkit's SinglePairConductanceConverter). At zero noise the
#                   read weight is w. Occupancy = fraction of the range (g_max - g_min): at 100 % the largest |w| ends up at g_max.
#   MAPPING=single  one device per weight, affine in [min W, max W] of each matrix (WANN: of the whole network): min -> g_min,
#                   max -> g_max (SingleDeviceConductanceConverter: the one aihwkit uses for ReRamCMONoiseModel). Occupancy
#                   (our extension) = fraction of the range, centred: at 100 % it is aihwkit's literal mapping.
#
# Requirements (on the cluster, in addition to those of run_paper_noise_occupancy.sh):
#   1. Rebuild the noise binaries (wann_*_noise have --reramcmo-mapping):  ./build.sh
#   2. SGRL: occupancy and CMO mapping in sgrl/noise.py, with an anchor-based script (not a diff, which fails if the
#      mapping is already applied). It applies only what is missing, works in any state and is idempotent:
#        python wann_snn/scripts/apply_sgrl_cmo_mapping.py runs/sg
#   3. eval_results/<task>_replicas/{sweep_all.csv,models.csv} (ODIN level per network, chosen without noise; it does not change).
#
# SGRL is also simulated at 100 % (eval_results/paper_noise cannot be reused: it is the legacy mapping).
# Output: eval_results/paper_noise_occ_<MAPPING>_aihwkit/<task>_replicas/{parts/,sweep_all.csv,models.csv}. Resumable.
#
# Usage (from any directory):
#   MAPPING=pair   DRY=1 bash wann_snn/scripts/run_paper_noise_cmo_mapping.sh   # only the plan, does not simulate
#   MAPPING=pair   bash wann_snn/scripts/run_paper_noise_cmo_mapping.sh         # JOBS=300 JOBS_SGRL=100 (~83 min wall-clock; with 70 threads: JOBS=70 JOBS_SGRL=70, ~130 min)
#   MAPPING=single bash wann_snn/scripts/run_paper_noise_cmo_mapping.sh
#   MAPPING=pair TASKS="acrobot" JOBS=190 bash wann_snn/scripts/run_paper_noise_cmo_mapping.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/workspace.sh"

MAPPING="${MAPPING:?define MAPPING=pair or MAPPING=single}"
case "$MAPPING" in pair|single) ;; *) echo "MAPPING must be pair or single" >&2; exit 1;; esac
G_MAX="${G_MAX:-88.199997}"   # aihwkit's default range for ReRAM-CMO; override only with an explicit reason
G_MIN="${G_MIN:-9.0}"
JOBS="${JOBS:-300}"
JOBS_SGRL="${JOBS_SGRL:-100}"
TASKS="${TASKS:-car disc_mc acrobot}"
EXTRA=()
[[ "${DRY:-0}" == "1" ]] && EXTRA+=(--dry-run)

python "$SCRIPTS/run_noise_compare.py" \
    --replicas --task $TASKS \
    --out-dir "eval_results/paper_noise_occ_${MAPPING}_aihwkit" --levels-from eval_results \
    --occupancies 0.0625 0.125 0.25 0.5 1 \
    --devices reramcmo --reramcmo-g-max "$G_MAX" --reramcmo-g-min "$G_MIN" --reramcmo-mapping "$MAPPING" \
    --sg-variants con neu 64 --sgrl-full-occupancy con neu 64 \
    --jobs "$JOBS" --jobs-sgrl "$JOBS_SGRL" \
    --skip-plots "${EXTRA[@]}"
