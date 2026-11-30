# scripts — pipeline and comparisons of `wann_ann`

The same pipeline as [`wann_snn/scripts`](../../wann_snn/scripts/README.md), for the classical-ANN WANN, plus the
scripts that **compare the SNN and ANN versions**. Run them from anywhere (`python wann_ann/scripts/<script>.py …`): each
creates and enters its workspace `runs/wann_ann/` (`wasnn_paths.py` / `workspace.sh`), which holds `log/`,
`screening_*/`, `eval_results/`, `bootstrap_results/`, `graficos/` and the `build/`, `p/` links.
`python stage_data.py` fills it with the shipped networks. Scripts read the SNN side from the sibling workspace
`runs/wann_snn/`. Binaries are the `ann_<task>*` ones (`make build`).

| Script | Does |
|---|---|
| `screening_reduce.py`, `screening_full.py` | hyperparameter screening (phase 1: search-space reduction; phase 2: full-budget TPE; phase 3: top-K with several seeds). **These train.** Tasks: `car`, `acrobot`, `disc_mc`; the run key is the task (`--tag X` keeps a run apart; `--reduce-from <task>` reuses an existing phase 1) |
| `run_all.sh` | the three tasks in sequence; budget and parallelism are set at the top of the file |
| `run_full_again.sh` | repeats phases 2 and 3 on an existing phase 1 under a new tag, without overwriting anything |
| `eval_p3_weights.py` | **revalidation**: for each run key take the rank with the best mean training `fitPeak` and re-evaluate each of its models with its own `.wi` weight on fresh seeds, plus the sweep over all weights. Reward is the environment's own return. Output `eval_results/<run_key>/<task>_best.csv`, `_best_episodes.csv`, `<task>_winner.json` |
| `bootstrap_compare_{car,acrobot,disc_mc}_auto.py`, `bootstrap_auto_lib.py`, `bootstrap_compare_lib.py` | evaluate the winner and compare it with the baseline by unpaired bootstrap: Racing Car vs. the native PPO of `../racing-car-ppo`, Acrobot vs. the SB3 DQN, Mountain Car vs. the SB3 PPO (they need their venv/model, see `--dqn-*` / `--ppo-*`; without the baseline only the CI of the WANN mean is reported). Output `bootstrap_results/<run_key>/`; plots of the winner via `graph.py` |
| `run_eval_all.sh` | revalidation + bootstrap + plots for the three tasks (`TAG` evaluates `screening_full/<task>_<TAG>`) |
| `graph.py`, `graph_seeds.py` | training curves, Pareto evolution, complexity, best network (Graphviz `dot` optional) of a run; training curves of all seeds of both methods |
| `replot_bootstrap.py` | redraws the bootstrap figures from their CSV |

## SNN vs. ANN

| Script | Does |
|---|---|
| `bootstrap_compare_snn_vs_wann.py` | unpaired bootstrap between the best SNN model (red) and the best ANN model of each task; the SNN winner comes from the revalidation CSV of `runs/wann_snn/eval_results/` (Racing Car and Mountain Car: the `*_discrete` run keys; Acrobot: `acrobot_w8/acrobot_best.csv`) |
| `bootstrap_snn_vs_wann_allseeds.py` | the same with all 11 training seeds of the winning rank of each method, each with its own best weight, plus the macro-figure (one row per task: overlaid histograms, bootstrap, boxplots). `--figure-only` redraws it; `--journal` writes the journal-size figure |
| `seed_summary_table.py` | table of both methods over the 11 seeds (best, worst, complexity, Mann-Whitney U) |

Both sides must have been revalidated first (`eval_p3_weights.py` in each component). Figure text is in English.
