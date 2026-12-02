#!/usr/bin/env bash
# Memristor noise sweep for the paper figures: ReRAM-CMO with Falcone et al.'s range (8-90 uS),
# 11 networks per method (WANN, SGRL with the same connections, SGRL with the same neurons), WITHOUT quantization and WITHOUT
# the 64x64 SGRL networks. ONLY EVALUATES (does not train). It must be run where ./build/wann_*_noise, the venv of
# runs/sg and the checkpoints are (e.g. the cluster).
#
# What it computes and what it reuses
#   * Simulates only the ReRAM-CMO device (g_max 90, g_min 8 uS) + the noise-free cell (`none`, cheap), with the
#     SAME protocol as the earlier replicas (30 chips x 1 read, seed 0, 12 cells per network).
#   * PCM is NOT recomputed: it does not depend on the CMO range and is already in eval_results/<task>_replicas/sweep_all.csv.
#     plot_paper_noise.py joins both sources.
#   * Output: eval_results/paper_noise/<task>_replicas/{parts/,sweep_all.csv,models.csv}. It does not touch eval_results/
#     <task>_replicas/ (CMO 1-25 uS, earlier assumption).
#   * Resumable: relaunching the same command skips what is already done; failures stay in failed_jobs.txt.
#
# Estimate (--dry-run, upper bound): 3795 jobs of 30 rows; ~20 h CPU of WANN + ~18 h CPU of SGRL;
# with 300 processes ≈ 8 min wall-clock; up to 0.5 GB of RAM per SGRL process (JOBS_SGRL).
#
# Usage (from any directory):
#   bash wann_snn/scripts/run_paper_noise_falcone.sh                    # JOBS=300 JOBS_SGRL=100
#   JOBS=190 JOBS_SGRL=60 bash wann_snn/scripts/run_paper_noise_falcone.sh
#   DRY=1 bash wann_snn/scripts/run_paper_noise_falcone.sh              # only the plan, does not simulate
# Then, on any machine with the CSVs:   python wann_snn/scripts/plot_paper_noise.py
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/workspace.sh"

JOBS="${JOBS:-300}"
JOBS_SGRL="${JOBS_SGRL:-100}"
EXTRA=()
[[ "${DRY:-0}" == "1" ]] && EXTRA+=(--dry-run)

python "$SCRIPTS/run_noise_compare.py" \
    --replicas --task car disc_mc acrobot \
    --out-dir eval_results/paper_noise \
    --devices reramcmo --reramcmo-g-max 90 --reramcmo-g-min 8 \
    --wann-mappings odin --only-methods wann sgrl_con sgrl_neu --sg-variants con neu \
    --jobs "$JOBS" --jobs-sgrl "$JOBS_SGRL" \
    --skip-plots "${EXTRA[@]}"
