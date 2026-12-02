#!/usr/bin/env bash
# Memristor noise sweep at different OCCUPANCIES of g_max (6.25, 12.5, 25, 50, 100 %: the same ones as the occupancy study)
# for the paper figures. PCM (g_max 25 uS) and ReRAM-CMO with Falcone's range (8-90 uS); WANN,
# SGRL with the same connections, SGRL with the same neurons and SGRL 64x64 (new methodology); float32, without quantization.
# ONLY EVALUATES (does not train). Run it where ./build/wann_*_noise, the venv of runs/sg and the
# checkpoints are (e.g. the cluster).
#
# Requirements
#   1. SG occupancy support (adds --occupancy to noise_eval.py; by default 1 = previous behaviour):
#        python wann_snn/scripts/apply_sgrl_cmo_mapping.py runs/sg
#      run_noise_compare.py checks it and stops with a message if it is missing.
#   2. eval_results/<task>_replicas/{sweep_all.csv,models.csv}: from there comes the ODIN level each WANN network chose WITHOUT
#      noise (the sweep only simulates that level per network, not all 7).
#
# 64x64 variant (64x64 SGRL with the new screening methodology: runs/sg/runs_64x64 and screening_64x64;
# NOT those of runs_default/): it is simulated at the 5 occupancies, including 100 % (there is no previous data). If you already ran the
# sweep without the 64, relaunching this same script only computes the missing parts (the others are skipped).
#
# What it simulates (replica protocol: 30 chips x 1 read, seed 0, 22 cells per model and occupancy)
#   * WANN: ITS chosen ODIN level, stored at each occupancy (w_max = level / occupancy), the 5 occupancies.
#   * SGRL con/neu: the largest |w| of each layer at that fraction of g_max, occupancies 6.25-50 %. 100 % is NOT simulated:
#     it is the default behaviour and is already in eval_results/<task>_replicas (PCM) and eval_results/paper_noise (CMO).
#   * Devices pcm and reramcmo (8-90 uS); ReRAM Wan2022 not.
#   * Output: eval_results/paper_noise_occ/<task>_replicas/{parts/,sweep_all.csv,models.csv}. Resumable (relaunching the
#     same command skips what is done; failures in failed_jobs.txt).
#
# Estimate (--dry-run, upper bound): 9438 jobs of 30 rows; ~24 h CPU of WANN + ~135 h CPU of SGRL (almost all
# CarTrack); with JOBS=300 and JOBS_SGRL=100 ≈ 81 min wall-clock; up to 0.5 GB of RAM per SGRL process.
#
# Usage (from any directory):
#   bash wann_snn/scripts/run_paper_noise_occupancy.sh                    # JOBS=300 JOBS_SGRL=100
#   JOBS=190 JOBS_SGRL=60 bash wann_snn/scripts/run_paper_noise_occupancy.sh
#   DRY=1 bash wann_snn/scripts/run_paper_noise_occupancy.sh              # only the plan, does not simulate
#   TASKS="acrobot disc_mc" bash wann_snn/scripts/run_paper_noise_occupancy.sh   # only some tasks
# Then, on any machine with the CSVs:   python wann_snn/scripts/plot_paper_noise_occupancy.py
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/workspace.sh"

JOBS="${JOBS:-300}"
JOBS_SGRL="${JOBS_SGRL:-100}"
TASKS="${TASKS:-car disc_mc acrobot}"
EXTRA=()
[[ "${DRY:-0}" == "1" ]] && EXTRA+=(--dry-run)

python "$SCRIPTS/run_noise_compare.py" \
    --replicas --task $TASKS \
    --out-dir eval_results/paper_noise_occ --levels-from eval_results \
    --occupancies 0.0625 0.125 0.25 0.5 1 \
    --devices pcm reramcmo --reramcmo-g-max 90 --reramcmo-g-min 8 \
    --sg-variants con neu 64 --sgrl-full-occupancy 64 \
    --jobs "$JOBS" --jobs-sgrl "$JOBS_SGRL" \
    --skip-plots "${EXTRA[@]}"
