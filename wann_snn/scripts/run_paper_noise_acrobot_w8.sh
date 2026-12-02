#!/usr/bin/env bash
# Memristor noise of Acrobot `_w8` for figura_04C / figura_05C: the NEW WANN networks (`_w8` search, weights
# {0.5,1,2,3,5,8}) and the NEW SG "same connections" / "same neurons" networks, retrained at the size of the new WANN
# network (SG 64x64 does not change and is reused). ONLY EVALUATES (does not train). Run it on the cluster, from the repo root,
# where log/full_p3_acrobot_*_w8, ./build/wann_acrobot_noise and the venv + checkpoints of runs/sg are
# (with apply_sgrl_cmo_mapping.py already applied).
#
# New SG networks: by default in runs/sg/{runs_w8,screening_w8} (same connections) and
# {runs_neuronas_w8,screening_neuronas_w8} (same neurons); change with SG_CON_RUNS / SG_CON_SCREENING / SG_NEU_RUNS /
# SG_NEU_SCREENING. From each variant, as always, the rank with the highest mean in <screening>/acrobot/p3_summary.json is taken.
#
# What it does (resumable: relaunching it continues where it left off)
#   1. Revalidation of the 4 run_keys acrobot_*_w8 -> eval_results/acrobot_w8/acrobot_best.csv, ONLY if it does not exist (it is
#      best to copy it from the notebook, where it was already done, so that the winner is exactly the same).
#   2. WANN noise-free cell (ODIN levels 1..7 per network, seeds 0 and 999) -> eval_results/acrobot_w8_noisefree/: from there
#      comes the level each network chooses WITHOUT noise (--levels-from); its models.csv also lists the new SG networks, which is
#      where figure 03 reads them from. `--devices simple` leaves only the `none` cell.
#   3. New directories: the old ones become acrobot_replicas_pre_w8 and ONLY the SG 64x64 parts are copied to the new ones
#      (sgrl_64_*; unchanged and deterministic network). MANDATORY: the model_ids do not distinguish old from new networks
#      (WANN: wann_occ25_s00_L2; SG: sgrl_con_occ25_acrobot-p3-rank0-s101, the same in runs/ as in runs_w8/) and
#      run_noise_compare.py skips any part that already exists. If the directory was already prepared with the previous version of this
#      script (which also copied sgrl_con_* / sgrl_neu_* of the old SG networks), those copies are deleted once
#      (mark .sg_w8); the originals remain in acrobot_replicas_pre_w8.
#   4. PCM (+ ReRAM-CMO legacy 8-90 uS, so that the directory ends up the same as that of the other tasks) at 5 occupancies
#      -> eval_results/paper_noise_occ/acrobot_replicas. Unlike run_paper_noise_occupancy.sh, SG con/neu are
#      also simulated at 100 % (--sgrl-full-occupancy with neu 64): the 100 % of the other tasks comes from
#      eval_results/<task>_replicas, which here has the old SG networks. plot_paper_noise_occupancy.py uses the data
#      at 100 % of this sweep when they exist.
#   5. ReRAM-CMO aihwkit range, `single` mapping (and those of MAPPINGS) -> eval_results/paper_noise_occ_<mapping>_aihwkit/
#      acrobot_replicas  (same flags as run_paper_noise_cmo_mapping.sh)
#   eval_results/acrobot_replicas is NOT touched (for Acrobot it is no longer read from there in figures 04C/05C).
#
# Estimate (--dry-run on the notebook, upper bound): WANN ~8.1 h CPU (step 4) + ~4.4 h (step 5, single); SG con/neu
# ~8.1 h + ~4.4 h (estimated with the old SG networks); SG 64x64 = 0 h (reused). With 176 threads: a few minutes of wall-clock
# per step. Memory: ~0.5 GB per SG process (JOBS_SGRL=60 -> ~30 GB).
#
# Usage:
#   bash wann_snn/scripts/run_paper_noise_acrobot_w8.sh                          # JOBS=176 JOBS_SGRL=60 MAPPINGS=single
#   MAPPINGS="single pair" bash wann_snn/scripts/run_paper_noise_acrobot_w8.sh   # also figura_04B/05B (pair mapping)
#   SG_CON_RUNS=other SG_CON_SCREENING=other_scr bash wann_snn/scripts/run_paper_noise_acrobot_w8.sh
# Figure 03 also needs the 3-bit quantization of the new SG networks (in runs/sg):
#   python scripts/quantize_eval.py --runs-dir runs_w8 runs_neuronas_w8 --task acrobot --jobs 32
# Afterwards (on any machine with the CSVs of the 3 tasks):
#   python wann_snn/scripts/plot_paper_noise_occ_macro.py --journal --zoom \
#       --cmo-aihwkit-dir eval_results/paper_noise_occ_single_aihwkit --cmo-mapping single --journal-suffix C
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/workspace.sh"

JOBS="${JOBS:-176}"
JOBS_SGRL="${JOBS_SGRL:-60}"
MAPPINGS="${MAPPINGS:-single}"
SG_REPO="${SG_REPO:-$REPO/runs/sg}"
SG_CON_RUNS="${SG_CON_RUNS:-runs_w8}"
SG_CON_SCREENING="${SG_CON_SCREENING:-screening_w8}"
SG_NEU_RUNS="${SG_NEU_RUNS:-runs_neuronas_w8}"
SG_NEU_SCREENING="${SG_NEU_SCREENING:-screening_neuronas_w8}"
OCCS=(0.0625 0.125 0.25 0.5 1)
EVAL=eval_results/acrobot_w8/acrobot_best.csv
LEVELS=eval_results/acrobot_w8_noisefree
RUN_KEYS=(acrobot_small_first_spike_w8 acrobot_small_rate_argmax_w8 acrobot_ttfs_first_spike_w8 acrobot_ttfs_rate_argmax_w8)
SG=(--sg-repo "$SG_REPO" --sg-con-runs "$SG_CON_RUNS" --sg-con-screening "$SG_CON_SCREENING"
    --sg-neu-runs "$SG_NEU_RUNS" --sg-neu-screening "$SG_NEU_SCREENING")

die() { echo "ERROR: $*" >&2; exit 1; }

# ── 0. Checks ─────────────────────────────────────────────────────────────────────────────────────────────
grep -q "eval_results/acrobot_w8/acrobot_best.csv" eval_results/run_noise_compare.py \
    || die "eval_results/run_noise_compare.py still chooses Acrobot's WANN network from the old revalidation; sync the repo."
grep -q "full_here" eval_results/plot_paper_noise_occupancy.py \
    || die "eval_results/plot_paper_noise_occupancy.py does not read SG at 100 % from this sweep; sync the repo."
grep -q "0.5, 1.0, 2.0, 3.0, 5.0, 8.0" src/SnnAcrobotTask.cpp || die "src/SnnAcrobotTask.cpp does not have the new weight table."
for b in build/wann_acrobot_noise build/wann_eval_weights_acrobot; do
    [[ "$b" -nt src/SnnAcrobotTask.cpp ]] || die "$b is missing or older than src/SnnAcrobotTask.cpp: run ./build.sh"
done
for rk in "${RUN_KEYS[@]}"; do
    [[ -d "log/full_p3_$rk" && -d "screening_full/$rk/p3_configs" ]] || die "log/full_p3_$rk or screening_full/$rk are missing"
done
for pair in "$SG_CON_SCREENING:$SG_CON_RUNS" "$SG_NEU_SCREENING:$SG_NEU_RUNS"; do
    scr=${pair%%:*}; runs=${pair#*:}
    [[ -f "$SG_REPO/$scr/acrobot/p3_summary.json" ]] \
        || die "$SG_REPO/$scr/acrobot/p3_summary.json does not exist: the new SG networks have yet to be trained (screening)"
    ls "$SG_REPO/$runs"/acrobot-p3-rank*-s*/final.pt >/dev/null 2>&1 || die "there is no $SG_REPO/$runs/acrobot-p3-rank*-s*/final.pt"
    [[ "$runs" != runs && "$runs" != runs_neuronas ]] || die "$runs are the OLD SG networks (size of the old WANN network)"
done

# ── 1. Revalidation (only if missing) ─────────────────────────────────────────────────────────────────────────────
if [[ ! -f "$EVAL" ]]; then
    echo "=== 1. Revalidation of ${RUN_KEYS[*]} ==="
    python "$SCRIPTS/eval_p3_weights.py" --task acrobot $(printf -- "--run-key %s " "${RUN_KEYS[@]}") \
        --seeds 11 --nreps 11 --jobs 16 --omp $(( JOBS / 16 > 0 ? JOBS / 16 : 1 )) --out-dir eval_results/acrobot_w8
fi
python - "$EVAL" <<'EOF'
import sys, pandas as pd
d = pd.read_csv(sys.argv[1])
w = d.sort_values("reward", ascending=False).iloc[0]
print(f"WANN Acrobot winner: {w.run_key} rank{int(w['rank']):02d} (best network seed{int(w.seed_idx):02d}, reward {w.reward:.2f})")
EOF

# ── 2. WANN noise-free cell (chooses each network's ODIN level) ────────────────────────────────────────────────────
echo "=== 2. WANN noise-free cell -> $LEVELS ==="
python "$SCRIPTS/run_noise_compare.py" --replicas --task acrobot --only-methods wann --wann-mappings odin \
    --devices simple --out-dir "$LEVELS" "${SG[@]}" --jobs "$JOBS" --skip-plots

# ── 3. New directories (the old ones stay in acrobot_replicas_pre_w8; only the SG 64x64 parts are copied) ─────────
fresh_dir() {
    local d="$1/acrobot_replicas" bak="$1/acrobot_replicas_pre_w8"
    if [[ ! -d "$bak" && -d "$d" ]]; then
        mv "$d" "$bak"
        mkdir -p "$d/parts"
        cp -a "$bak"/parts/sgrl_64_* "$d/parts/"
        echo "  $d: old -> $bak; copied $(ls -d "$d"/parts/sgrl_64_* | wc -l) SG 64x64 part folders"
    elif [[ -d "$d" && ! -f "$d/.sg_w8" ]]; then     # prepared by the previous version: it had copies of the old SG con/neu
        rm -rf "$d"/parts/sgrl_con_* "$d"/parts/sgrl_neu_*
        echo "  $d: deleted the copies of the old SG con/neu (originals in $bak)"
    else
        echo "  $d: already prepared"
    fi
    mkdir -p "$d"
    touch "$d/.sg_w8"
}
echo "=== 3. Preparing directories ==="
fresh_dir eval_results/paper_noise_occ
for m in $MAPPINGS; do fresh_dir "eval_results/paper_noise_occ_${m}_aihwkit"; done

# ── 4. PCM (+ CMO legacy 8-90 uS) at 5 occupancies; SG con/neu also at 100 % ────────────────────────────────────────
echo "=== 4. PCM a ${OCCS[*]} -> eval_results/paper_noise_occ ==="
python "$SCRIPTS/run_noise_compare.py" \
    --replicas --task acrobot \
    --out-dir eval_results/paper_noise_occ --levels-from "$LEVELS" \
    --occupancies "${OCCS[@]}" \
    --devices pcm reramcmo --reramcmo-g-max 90 --reramcmo-g-min 8 \
    --sg-variants con neu 64 --sgrl-full-occupancy con neu 64 "${SG[@]}" \
    --jobs "$JOBS" --jobs-sgrl "$JOBS_SGRL" --skip-plots

# ── 5. ReRAM-CMO, aihwkit range, per mapping ───────────────────────────────────────────────────────────────────────────
for m in $MAPPINGS; do
    echo "=== 5. ReRAM-CMO mapping $m -> eval_results/paper_noise_occ_${m}_aihwkit ==="
    python "$SCRIPTS/run_noise_compare.py" \
        --replicas --task acrobot \
        --out-dir "eval_results/paper_noise_occ_${m}_aihwkit" --levels-from "$LEVELS" \
        --occupancies "${OCCS[@]}" \
        --devices reramcmo --reramcmo-g-max 88.199997 --reramcmo-g-min 9.0 --reramcmo-mapping "$m" \
        --sg-variants con neu 64 --sgrl-full-occupancy con neu 64 "${SG[@]}" \
        --jobs "$JOBS" --jobs-sgrl "$JOBS_SGRL" --skip-plots
done

echo
echo "Done. Bring to the notebook: eval_results/acrobot_w8_noisefree/, eval_results/paper_noise_occ/acrobot_replicas/ and"
for m in $MAPPINGS; do echo "  eval_results/paper_noise_occ_${m}_aihwkit/acrobot_replicas/"; done
echo "and from $SG_REPO: runs_quant/odin/quantization.csv (after quantize_eval.py, for figure 03)."
echo "Figures: python "$SCRIPTS/plot_paper_noise_occ_macro.py" --journal --zoom \\"
echo "    --cmo-aihwkit-dir eval_results/paper_noise_occ_single_aihwkit --cmo-mapping single --journal-suffix C"
