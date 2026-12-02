#!/usr/bin/env bash
# Memristor noise of the `_w3` WANN networks of Racing Car and Mountain Car (`run_optuna_w3.sh` search, shared
# weights {0.5, 1, 1.5, 2, 2.5, 3}) for the orange line "WANN, weights 0.5–3" of figura_04D / figura_05D
# (plot_paper_noise_occ_single.py), like Acrobot's (acrobot_replicas_pre_w8). ONLY EVALUATES (does not train).
# Run it on the cluster, from the repo root, where log/full_p3_<run_key>, screening_full/<run_key> and
# ./build/wann_{car,disc_mc}_noise are. WANN only (--no-sg): the SG curves of the figures do not change.
#
# Same protocol as the 0.5–8 networks of figures 04C/05C/04D/05D: the 11 seeds of the winning rank of the
# revalidation; integer ODIN level 1..7 of each network chosen WITHOUT noise (seed 999); that level stored at each occupancy
# (w_max = level / occupancy); PCM and ReRAM-CMO aihwkit range (88.2 / 9.0 uS) with the `single` mapping (and those of MAPPINGS).
# The noise uses an explicit --weight <level>, so the binary's weight table does not intervene.
#
# What it does (resumable: relaunching it continues where it left off)
#   1. Revalidation of each run_key -> eval_results/<run_key>/<car|mountain_car>_best.csv, ONLY if it does not exist (it is left by
#      the post-evaluation of screening_full.py; if you copied it from elsewhere, that one is used).
#   2. Noise-free cell (ODIN levels 1..7) -> eval_results/w3_noisefree/<task>_replicas_w3: chooses each network's level.
#   3. PCM at 5 occupancies -> eval_results/paper_noise_occ/<task>_replicas_w3
#   4. ReRAM-CMO per mapping -> eval_results/paper_noise_occ_<mapping>_aihwkit/<task>_replicas_w3
#   Own folders (suffix _w3, --rep-suffix): the WANN model_ids do not carry the run_key and run_noise_compare.py skips
#   the parts that already exist, so in <task>_replicas it would silently reuse the results of the 0.5–8 networks.
#   It does not touch any existing folder.
#
# Estimate (--dry-run, upper bound, per task): noise-free ~1 h CPU, PCM ~4 h, CMO ~4.4 h per mapping -> ~19 h CPU for the
# two tasks with MAPPINGS=single; with 176 threads, on the order of 10-20 min wall-clock in total.
#
# Usage:
#   bash wann_snn/scripts/run_paper_noise_w3.sh                        # JOBS=176 MAPPINGS=single, both tasks
#   TASKS=car bash wann_snn/scripts/run_paper_noise_w3.sh              # Racing Car only
#   MAPPINGS="single pair" bash wann_snn/scripts/run_paper_noise_w3.sh # also the pair mapping (B figures)
#   DRY_RUN=1 bash wann_snn/scripts/run_paper_noise_w3.sh              # only prints plan and estimate (steps 2-4)
# Bring to the notebook: eval_results/<run_key>/ (revalidation), eval_results/w3_noisefree/,
# eval_results/paper_noise_occ/<tarea>_replicas_w3/ y eval_results/paper_noise_occ_single_aihwkit/<tarea>_replicas_w3/.
# Figures (on the notebook):
#   python wann_snn/scripts/plot_paper_noise_occ_single.py --journal --zoom \
#       --cmo-aihwkit-dir eval_results/paper_noise_occ_single_aihwkit --cmo-mapping single --journal-suffix D
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/workspace.sh"

JOBS="${JOBS:-176}"
MAPPINGS="${MAPPINGS:-single}"
TASKS="${TASKS:-car disc_mc}"
SUFFIX=_w3
OCCS=(0.0625 0.125 0.25 0.5 1)
LEVELS=eval_results/w3_noisefree
DRY=()
[[ -n "${DRY_RUN:-}" ]] && DRY=(--dry-run)

declare -A RUN_KEY=([car]=car_ttfs_first_spike_w3 [disc_mc]=disc_mc_small_rate_argmax_w3)
declare -A EVAL_TASK=([car]=car [disc_mc]=mountain_car)          # task name in eval_p3_weights.py

die() { echo "ERROR: $*" >&2; exit 1; }

# ── 0. Checks ─────────────────────────────────────────────────────────────────────────────────────────────
grep -q -- "--rep-suffix" eval_results/run_noise_compare.py \
    || die "eval_results/run_noise_compare.py does not have --rep-suffix/--no-sg/--wann-eval-csv; sync the repo."
grep -q "weight_vals_for" eval_results/eval_p3_weights.py \
    || die "eval_results/eval_p3_weights.py does not read alg_weight_vals from the p3_configs; sync the repo."
for task in $TASKS; do
    rk=${RUN_KEY[$task]:-}; [[ -n "$rk" ]] || die "unknown task: $task (car | disc_mc)"
    [[ -d "log/full_p3_$rk" && -d "screening_full/$rk/p3_configs" ]] || die "log/full_p3_$rk or screening_full/$rk are missing"
    grep -q '"alg_weight_vals"' "screening_full/$rk"/p3_configs/rank00_seed00.json \
        || die "screening_full/$rk/p3_configs does not have alg_weight_vals: is it really the _w3 search?"
    for b in "build/wann_${task}_noise" "build/wann_eval_weights_${task}"; do
        [[ -x "$b" ]] || die "$b does not exist: run ./build.sh"
    done
    grep -qa alg_weight_vals "build/wann_eval_weights_${task}" \
        || die "build/wann_eval_weights_${task} does not support alg_weight_vals (it would revalidate with the weights 0.5..8): ./build.sh"
done

for task in $TASKS; do
    rk=${RUN_KEY[$task]}
    eval_csv="eval_results/$rk/${EVAL_TASK[$task]}_best.csv"

    # ── 1. Revalidation (only if missing) ─────────────────────────────────────────────────────────────────────────────
    if [[ ! -f "$eval_csv" ]]; then
        echo "=== 1. [$task] Revalidation of $rk -> $eval_csv ==="
        python "$SCRIPTS/eval_p3_weights.py" --task "${EVAL_TASK[$task]}" --run-key "$rk" \
            --seeds 11 --nreps 11 --jobs 11 --omp $(( JOBS / 11 > 0 ? JOBS / 11 : 1 )) --out-dir "eval_results/$rk"
    fi
    python - "$eval_csv" <<'EOF'
import sys, pandas as pd
d = pd.read_csv(sys.argv[1])
w = d.sort_values("reward", ascending=False).iloc[0]
print(f"WANN {w.run_key} rank{int(w['rank']):02d}: {len(d)} networks, mean reward {d.reward.mean():.2f} "
      f"(best seed{int(w.seed_idx):02d}: {w.reward:.2f}); winning weights {sorted(d.weight_value.unique())}")
EOF
    COMMON=(--replicas --task "$task" --no-sg --wann-eval-csv "$eval_csv" --rep-suffix "$SUFFIX"
            --jobs "$JOBS" --skip-plots "${DRY[@]}")

    # ── 2. Noise-free cell (chooses each network's ODIN level) ─────────────────────────────────────────────────────
    echo "=== 2. [$task] Noise-free cell -> $LEVELS/${task}_replicas$SUFFIX ==="
    python "$SCRIPTS/run_noise_compare.py" "${COMMON[@]}" --wann-mappings odin --devices simple --out-dir "$LEVELS"
    [[ -n "${DRY_RUN:-}" ]] && { echo "(dry-run: steps 3-4 need the levels of step 2; they are skipped)"; continue; }

    # ── 3. PCM at 5 occupancies ─────────────────────────────────────────────────────────────────────────────────────
    echo "=== 3. [$task] PCM a ${OCCS[*]} -> eval_results/paper_noise_occ/${task}_replicas$SUFFIX ==="
    python "$SCRIPTS/run_noise_compare.py" "${COMMON[@]}" --out-dir eval_results/paper_noise_occ \
        --levels-from "$LEVELS" --occupancies "${OCCS[@]}" --devices pcm

    # ── 4. ReRAM-CMO, aihwkit range, per mapping ────────────────────────────────────────────────────────────────────
    for m in $MAPPINGS; do
        echo "=== 4. [$task] ReRAM-CMO mapping $m -> eval_results/paper_noise_occ_${m}_aihwkit/${task}_replicas$SUFFIX ==="
        python "$SCRIPTS/run_noise_compare.py" "${COMMON[@]}" --out-dir "eval_results/paper_noise_occ_${m}_aihwkit" \
            --levels-from "$LEVELS" --occupancies "${OCCS[@]}" \
            --devices reramcmo --reramcmo-g-max 88.199997 --reramcmo-g-min 9.0 --reramcmo-mapping "$m"
    done
done

echo
echo "Done. Bring to the notebook:"
for task in $TASKS; do
    echo "  eval_results/${RUN_KEY[$task]}/  $LEVELS/${task}_replicas$SUFFIX/  eval_results/paper_noise_occ/${task}_replicas$SUFFIX/"
    for m in $MAPPINGS; do echo "  eval_results/paper_noise_occ_${m}_aihwkit/${task}_replicas$SUFFIX/"; done
done
echo "Figures: python "$SCRIPTS/plot_paper_noise_occ_single.py" --journal --zoom \\"
echo "    --cmo-aihwkit-dir eval_results/paper_noise_occ_single_aihwkit --cmo-mapping single --journal-suffix D"
